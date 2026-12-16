"""Context queued for a chat's next turn: the ``pending_context`` store, how the base
``Harness.run()`` shows and clears it, and what pushes queue (``inject`` and
``agent_isolated``)."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from telegram.error import TimedOut

from aug.api.interfaces.rest import RestApiInterface
from aug.api.interfaces.telegram.interface import _TG_MAX_LEN, TelegramInterface
from aug.core import dispatch
from aug.core.dispatch import PushTurnFailed, fire_push
from aug.core.harness import (
    Address,
    HarnessError,
    HarnessEvent,
    Message,
    Sender,
    TextDelta,
    TextPart,
    TurnContext,
    TurnEnded,
    error_text,
)
from aug.core.harness import base as base_module
from aug.core.prompts import UNATTENDED_TIMED_OUT_MESSAGE
from aug.core.run import ISOLATED_CONTEXT_PREFIX, run_registry
from aug.storage import pending_context
from aug.storage.pending_context import PENDING_CONTEXT_MAX_ENTRIES, Entry, Pending
from aug.utils import bounded as bounded_module
from tests.fixtures.storage import transcript_records
from tests.harness_fakes import ScriptedHarness

CHAT = "tg-1-0"
TG_CHAT = "tg-12345-0"
TURN = TurnContext(
    reply_to=Address(interface="telegram", conversation_id="tg-1", chat_id="1"), attended=True
)


def _msg(text: str) -> Message:
    return Message(parts=[TextPart(text=text)], sender=Sender(interface="telegram", user_id="1"))


async def _turn(harness: ScriptedHarness, text: str = "hi") -> list[HarnessEvent]:
    return [event async for event in harness.run(_msg(text), CHAT, TURN)]


async def _texts(context_id: str = CHAT) -> list[str]:
    return [entry.text for entry in (await pending_context.pending(context_id)).entries]


@pytest.fixture(autouse=True)
def clean_runs():
    run_registry.clear()
    yield
    run_registry.clear()


@pytest.fixture
async def slow_close(monkeypatch):
    """Set ``.on`` and each database session then takes 0.5 s to close, a close that
    can't be cancelled (SQLAlchemy runs it to completion); the queue's calls are bounded
    at 0.05 s."""
    close = AsyncSession.close
    toggle = MagicMock(on=False)

    async def slow(self: AsyncSession) -> None:
        if toggle.on:
            await asyncio.sleep(0.5)
        await close(self)

    monkeypatch.setattr(AsyncSession, "close", slow)
    monkeypatch.setattr(base_module, "PENDING_CONTEXT_DB_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(dispatch, "PENDING_CONTEXT_DB_TIMEOUT_SECONDS", 0.05)
    yield toggle
    await asyncio.gather(*bounded_module._left_behind, return_exceptions=True)


class Hanging(ScriptedHarness):
    async def _run(self, message, context_id, turn) -> AsyncIterator[HarnessEvent]:
        yield TextDelta(text="Working on it.")
        await asyncio.sleep(3600)


async def _stalled(*_args) -> None:
    await asyncio.sleep(3600)


# -- the store -----------------------------------------------------------------------


async def test_entries_come_back_oldest_first(store) -> None:
    await pending_context.add(CHAT, "external", "first")
    await pending_context.add(CHAT, "agent", "second")
    await pending_context.add("tg-2-0", "external", "elsewhere")

    queued = await pending_context.pending(CHAT)

    assert [(e.author, e.text) for e in queued.entries] == [
        ("external", "first"),
        ("agent", "second"),
    ]
    assert queued.dropped_ids == []
    assert all(e.created_at.tzinfo == UTC for e in queued.entries)


async def test_drops_are_counted_once_even_when_the_queue_overflows_mid_turn(store) -> None:
    for i in range(PENDING_CONTEXT_MAX_ENTRIES + 3):
        await pending_context.add(CHAT, "external", f"n{i}")
    read = await pending_context.pending(CHAT)
    assert [e.text for e in read.entries] == [
        f"n{i}" for i in range(3, PENDING_CONTEXT_MAX_ENTRIES + 3)
    ]
    assert len(read.dropped_ids) == 3
    for i in range(PENDING_CONTEXT_MAX_ENTRIES + 1):  # while the turn runs
        await pending_context.add(CHAT, "external", f"m{i}")

    await pending_context.delete(CHAT, read.ids)

    after = await pending_context.pending(CHAT)
    assert [e.text for e in after.entries] == [
        f"m{i}" for i in range(1, PENDING_CONTEXT_MAX_ENTRIES + 1)
    ]
    assert len(after.dropped_ids) == 1  # m0: never shown, not the 3 nor the 20 already read


async def test_delete_takes_only_the_rows_named_of_that_context(store) -> None:
    await pending_context.add(CHAT, "external", "shown")
    await pending_context.add("tg-2-0", "external", "elsewhere")
    read = await pending_context.pending(CHAT)
    await pending_context.add(CHAT, "external", "later")
    others = (await pending_context.pending("tg-2-0")).ids

    await pending_context.delete(CHAT, others)  # not this context's rows: kept
    await pending_context.delete(CHAT, read.ids)
    await pending_context.delete(CHAT, read.ids)  # gone already: no error

    assert await _texts() == ["later"]
    assert await _texts("tg-2-0") == ["elsewhere"]


async def test_ids_are_never_reused(store) -> None:
    """A repeated (late) delete of rows already gone never hits a newer row."""
    await pending_context.add(CHAT, "external", "old")
    read = await pending_context.pending(CHAT)
    await pending_context.delete(CHAT, read.ids)
    await pending_context.add(CHAT, "external", "new")  # SQLite would reuse the old id

    await pending_context.delete(CHAT, read.ids)

    assert await _texts() == ["new"]


async def test_a_session_keeps_at_most_the_storage_bound(store, monkeypatch) -> None:
    monkeypatch.setattr(pending_context, "PENDING_CONTEXT_MAX_STORED", 25)
    for i in range(30):
        await pending_context.add(CHAT, "external", f"n{i}")

    queued = await pending_context.pending(CHAT)

    assert [e.text for e in queued.entries] == [f"n{i}" for i in range(10, 30)]
    assert len(queued.dropped_ids) == 5


async def test_concurrent_adds_never_break_what_is_shown(store) -> None:
    await asyncio.gather(*(pending_context.add(CHAT, "external", f"n{i}") for i in range(30)))

    queued = await pending_context.pending(CHAT)

    assert len(queued.entries) == PENDING_CONTEXT_MAX_ENTRIES
    assert len(queued.dropped_ids) == 10
    assert len({e.text for e in queued.entries}) == PENDING_CONTEXT_MAX_ENTRIES
    assert [e.id for e in queued.entries] == sorted(e.id for e in queued.entries)


# -- the next turn -------------------------------------------------------------------


async def test_the_block_goes_before_the_message_and_never_into_the_transcript(db) -> None:
    harness = ScriptedHarness([TextDelta(text="ok")])
    await harness.inject_context("Oven is hot", CHAT, author="external")

    await _turn(harness, "hi")

    seen = harness.turns[0][0]
    assert len(seen.parts) == 2
    assert seen.parts[0].text.startswith("[Context posted to this chat at ")
    assert seen.parts[1] == TextPart(text="hi")
    records = await transcript_records("tg-1")
    assert [r["text"] for r in records if r["event"] == "turn_started"] == ["hi"]
    assert "Oven is hot" not in str(records)
    assert await _texts() == []


async def test_entries_are_rendered_by_author_in_order(monkeypatch) -> None:
    queued = Pending(
        entries=[
            Entry(1, "agent", "Rain at five.", datetime(2026, 12, 15, 17, 20, 59, tzinfo=UTC)),
            Entry(2, "external", "Oven is hot", datetime(2026, 12, 15, 18, 0, tzinfo=UTC)),
        ],
        dropped_ids=[7, 8, 9, 10],
    )
    monkeypatch.setattr(pending_context, "pending", AsyncMock(return_value=queued))
    monkeypatch.setattr(pending_context, "delete", AsyncMock())
    harness = ScriptedHarness()

    await _turn(harness, "hi")

    assert harness.turns[0][0].parts[0].text == (
        "(4 earlier entries were dropped)\n\n"
        "[Your message to the user in this chat at 2026-12-15 17:20 UTC, sent by an automatic"
        " run of yours in a separate session]\nRain at five.\n[End of your message]\n\n"
        "[Context posted to this chat at 2026-12-15 18:00 UTC, not typed by the user]\n"
        "Oven is hot\n[End of context]"
    )
    pending_context.delete.assert_awaited_once_with(CHAT, [7, 8, 9, 10, 1, 2])


async def test_a_turn_that_fails_leaves_the_queue_for_the_next(db) -> None:
    harness = ScriptedHarness([TurnEnded(error=HarnessError(kind="unavailable"))])
    await harness.inject_context("Oven is hot", CHAT, author="external")

    await _turn(harness)
    assert await _texts() == ["Oven is hot"]

    harness.events = [TextDelta(text="ok")]
    await _turn(harness)
    assert "Oven is hot" in harness.turns[1][0].parts[0].text
    assert await _texts() == []


async def test_a_cancelled_turn_counts_as_seen(db) -> None:
    harness = ScriptedHarness([TurnEnded(cancelled=True)])
    await harness.inject_context("Oven is hot", CHAT, author="external")

    await _turn(harness)

    assert await _texts() == []


async def test_context_queued_while_the_turn_runs_waits_for_the_next(db) -> None:
    class Queuing(ScriptedHarness):
        async def _run(self, message, context_id, turn) -> AsyncIterator[HarnessEvent]:
            await self.inject_context("during", context_id, author="external")
            async for event in super()._run(message, context_id, turn):
                yield event

    harness = Queuing([TextDelta(text="ok")])
    await harness.inject_context("before", CHAT, author="external")

    await _turn(harness)

    assert await _texts() == ["during"]


async def test_a_turn_shows_the_newest_and_clears_every_row_it_read(db) -> None:
    harness = ScriptedHarness([TextDelta(text="ok")])
    for i in range(PENDING_CONTEXT_MAX_ENTRIES + 3):
        await harness.inject_context(f"n{i}", CHAT, author="external")

    await _turn(harness)

    block = harness.turns[0][0].parts[0].text
    assert block.startswith("(3 earlier entries were dropped)\n\n")
    assert "\nn2\n" not in block and "\nn3\n" in block
    assert await _texts() == []


_FAILING = pytest.mark.parametrize(
    "failing", [AsyncMock(side_effect=OSError("db down")), _stalled], ids=["error", "stall"]
)


@_FAILING
async def test_an_unreadable_queue_never_fails_the_turn(db, monkeypatch, failing) -> None:
    monkeypatch.setattr(pending_context, "pending", failing)
    monkeypatch.setattr(base_module, "PENDING_CONTEXT_DB_TIMEOUT_SECONDS", 0.1)
    harness = ScriptedHarness([TextDelta(text="ok")])

    events = await asyncio.wait_for(_turn(harness, "hi"), 2)

    assert events[-1] == TurnEnded()
    assert harness.turns[0][0] == _msg("hi")


@_FAILING
async def test_a_queue_that_cannot_be_cleared_never_fails_the_turn(
    db, monkeypatch, failing
) -> None:
    harness = ScriptedHarness([TextDelta(text="ok")])
    await harness.inject_context("Oven is hot", CHAT, author="external")
    monkeypatch.setattr(pending_context, "delete", failing)
    monkeypatch.setattr(base_module, "PENDING_CONTEXT_DB_TIMEOUT_SECONDS", 0.1)

    events = await asyncio.wait_for(_turn(harness), 2)

    assert events[-1] == TurnEnded()
    assert await _texts() == ["Oven is hot"]  # shown again next time


async def test_a_session_slow_to_close_never_holds_the_read(db, slow_close) -> None:
    await pending_context.add(CHAT, "external", "Oven is hot")
    harness = ScriptedHarness([TextDelta(text="ok")])
    slow_close.on = True
    loop = asyncio.get_running_loop()
    started = loop.time()

    events = await _turn(harness, "hi")

    assert loop.time() - started < 0.4
    assert events[-1] == TurnEnded()
    assert harness.turns[0][0] == _msg("hi")


async def test_a_session_slow_to_close_never_holds_the_clearing(db, slow_close) -> None:
    class SlowingDown(ScriptedHarness):
        async def _run(self, message, context_id, turn) -> AsyncIterator[HarnessEvent]:
            slow_close.on = True  # the queue was read: its clearing is slow
            async for event in super()._run(message, context_id, turn):
                yield event

    await pending_context.add(CHAT, "external", "Oven is hot")
    harness = SlowingDown([TextDelta(text="ok")])
    loop = asyncio.get_running_loop()
    started = loop.time()

    events = await _turn(harness)

    assert loop.time() - started < 0.4
    assert events[-1] == TurnEnded()
    assert "Oven is hot" in harness.turns[0][0].parts[0].text


# -- pushes --------------------------------------------------------------------------


def _iface() -> MagicMock:
    iface = MagicMock()
    iface.name = "telegram"
    iface.resolve_context = AsyncMock(return_value=CHAT)
    iface.get_agent_version = AsyncMock(return_value="v")
    iface.conversation_id = MagicMock(return_value="tg-1")
    iface.send_proactive = AsyncMock()
    iface.can_post = True
    iface.send_proactive_stream = AsyncMock(side_effect=_deliver)
    return iface


async def _deliver(_context_id: str, stream: AsyncIterator[HarnessEvent]) -> str:
    """What a chat interface sends: the top-level text, once the stream is over."""
    return "".join(
        [e.text async for e in stream if isinstance(e, TextDelta) and e.parent_id is None]
    )


async def _push(harness: ScriptedHarness, iface: MagicMock, message: str, push_type) -> None:
    app = MagicMock()
    app.state.interfaces = {"telegram": iface}
    with patch("aug.core.dispatch.get_harness", return_value=harness):
        await fire_push(
            app, interface="telegram", context_id=CHAT, message=message, push_type=push_type
        )


async def test_an_inject_push_queues_then_shows_it_in_the_chat(db) -> None:
    iface = _iface()
    queued_when_sent: list[list[str]] = []

    async def send(context_id: str, text: str) -> None:
        queued_when_sent.append(await _texts(context_id))

    iface.send_proactive = AsyncMock(side_effect=send)
    harness = ScriptedHarness()

    await _push(harness, iface, "Oven is hot", "inject")

    iface.send_proactive.assert_awaited_once_with(CHAT, "Oven is hot")
    assert queued_when_sent == [["Oven is hot"]]
    entries = (await pending_context.pending(CHAT)).entries
    assert [e.author for e in entries] == ["external"]
    assert harness.turns == []  # no turn


async def test_an_isolated_push_queues_its_reply_for_the_chat(db) -> None:
    harness = ScriptedHarness(
        [
            TextDelta(text="Rain at "),
            TextDelta(text="5.", parent_id=None),
            TextDelta(text="thinking", parent_id="t1"),  # inside a tool call: never sent
        ]
    )

    await _push(harness, _iface(), "check the weather", "agent_isolated")

    assert harness.turns[0][1].startswith(ISOLATED_CONTEXT_PREFIX)
    entries = (await pending_context.pending(CHAT)).entries
    assert [(e.author, e.text) for e in entries] == [
        ("agent", "(Automatic run, prompt: check the weather)\nRain at 5.")
    ]


async def test_an_isolated_push_at_the_step_limit_records_the_notice(db) -> None:
    capped = HarnessError(kind="step_limit")
    harness = ScriptedHarness([TextDelta(text="Partial."), TurnEnded(error=capped)])
    iface = _iface()

    await _push(harness, iface, "check", "agent_isolated")

    iface.send_proactive.assert_awaited_once_with(CHAT, error_text(capped))
    assert await _texts() == [
        f"(Automatic run; failed: step_limit, prompt: check)\nPartial.\n\n{error_text(capped)}"
    ]


async def test_an_isolated_push_that_failed_or_said_nothing_records_nothing(db) -> None:
    failing = ScriptedHarness(
        [TextDelta(text="Partial."), TurnEnded(error=HarnessError(kind="unavailable"))]
    )
    with pytest.raises(PushTurnFailed):
        await _push(failing, _iface(), "check", "agent_isolated")

    await _push(ScriptedHarness([TextDelta(text="  ")]), _iface(), "check", "agent_isolated")

    assert await _texts() == []


async def test_an_isolated_push_keeps_only_the_start_of_a_long_prompt(db) -> None:
    await _push(ScriptedHarness([TextDelta(text="ok")]), _iface(), "x" * 2500, "agent_isolated")

    (text,) = await _texts()
    assert text == f"(Automatic run, prompt: {'x' * 1999}…)\nok"


async def test_an_isolated_push_that_cannot_be_recorded_is_still_delivered(db) -> None:
    iface = _iface()
    with patch.object(pending_context, "add", AsyncMock(side_effect=OSError("db down"))):
        await _push(ScriptedHarness([TextDelta(text="ok")]), iface, "check", "agent_isolated")

    iface.send_proactive_stream.assert_awaited_once()


async def test_an_agent_push_and_a_cross_chat_turn_run_in_the_chat_and_record_nothing(db) -> None:
    harness = ScriptedHarness([TextDelta(text="Rain at 5.")])

    await _push(harness, _iface(), "check the weather", "agent")

    ((message, context_id, turn),) = harness.turns
    assert (message.text, context_id, turn.attended) == ("check the weather", CHAT, False)
    assert await _texts() == []


async def test_a_chat_turn_right_after_an_isolated_reply_sees_it(db) -> None:
    """The user answers the moment the reply shows up: their turn waits for the record."""
    shown = asyncio.Event()

    async def deliver(context_id: str, stream: AsyncIterator[HarnessEvent]) -> str:
        text = await _deliver(context_id, stream)
        shown.set()  # the final message is in the chat
        for _ in range(10):
            await asyncio.sleep(0)
        return text

    iface = _iface()
    iface.send_proactive_stream = AsyncMock(side_effect=deliver)
    chat = ScriptedHarness([TextDelta(text="Done.")])

    async def user_answers() -> None:
        await shown.wait()
        async with run_registry.run_lock(CHAT):
            await _turn(chat, "yes")

    answer = asyncio.create_task(user_answers())
    await _push(ScriptedHarness([TextDelta(text="Book it?")]), iface, "plan", "agent_isolated")
    await asyncio.wait_for(answer, 2)

    assert "Book it?" in chat.turns[0][0].parts[0].text
    assert await _texts() == []


async def test_waiting_for_a_busy_chat_is_not_a_timeout(db) -> None:
    iface = _iface()
    lock = run_registry.run_lock(CHAT)
    await lock.acquire()  # a long user turn in the chat
    asyncio.get_running_loop().call_later(0.5, lock.release)

    with patch("aug.core.dispatch.UNATTENDED_TIMEOUT_SECONDS", 0.2):
        await asyncio.wait_for(
            _push(ScriptedHarness([TextDelta(text="ok")]), iface, "check", "agent_isolated"), 3
        )

    iface.send_proactive.assert_not_awaited()
    assert await _texts() == ["(Automatic run, prompt: check)\nok"]


async def test_a_notice_that_fails_to_send_keeps_the_reply_and_raises_nothing(db) -> None:
    """Raising would make fire_task replay a reply that was already delivered."""
    capped = HarnessError(kind="step_limit")
    harness = ScriptedHarness([TextDelta(text="Partial."), TurnEnded(error=capped)])
    iface = _iface()
    iface.send_proactive = AsyncMock(side_effect=OSError("network down"))

    await _push(harness, iface, "check", "agent_isolated")

    iface.send_proactive_stream.assert_awaited_once()
    assert await _texts() == ["(Automatic run; failed: step_limit, prompt: check)\nPartial."]


async def test_a_turn_that_ends_as_the_timeout_expires_is_timed_out(db) -> None:
    class EndsWhenCancelled(ScriptedHarness):
        """Ends its own turn when cancelled, as an agent CLI that was interrupted does."""

        async def _run(self, message, context_id, turn) -> AsyncIterator[HarnessEvent]:
            yield TextDelta(text="Working on it.")
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                yield TurnEnded(cancelled=True)

    iface = _iface()
    with patch("aug.core.dispatch.UNATTENDED_TIMEOUT_SECONDS", 0.2):
        await _push(EndsWhenCancelled(), iface, "check", "agent_isolated")

    notice = UNATTENDED_TIMED_OUT_MESSAGE.format(minutes=0.2 // 60)
    iface.send_proactive.assert_awaited_once_with(CHAT, notice)
    assert await _texts() == [f"(Automatic run; timed out, prompt: check)\n{notice}"]


async def test_a_stalled_record_releases_the_chat_within_the_bound(db, slow_close) -> None:
    slow_close.on = True
    iface = _iface()
    loop = asyncio.get_running_loop()
    started = loop.time()

    await _push(ScriptedHarness([TextDelta(text="ok")]), iface, "check", "agent_isolated")

    assert loop.time() - started < 0.4
    assert not run_registry.run_lock(CHAT).locked()
    iface.send_proactive_stream.assert_awaited_once()


# -- what reached the chat, through the real interfaces -------------------------------


def _telegram() -> TelegramInterface:
    tg = TelegramInterface()
    tg._bot_app = MagicMock()
    tg._bot_app.bot = AsyncMock()
    return tg


async def _push_via(harness: ScriptedHarness, iface, name: str) -> None:
    app = MagicMock()
    app.state.interfaces = {name: iface}
    with patch("aug.core.dispatch.get_harness", return_value=harness):
        await fire_push(
            app, interface=name, context_id=TG_CHAT, message="check", push_type="agent_isolated"
        )


async def test_telegram_timeout_records_only_the_notice(db) -> None:
    tg = _telegram()
    with patch("aug.core.dispatch.UNATTENDED_TIMEOUT_SECONDS", 0.2):
        await _push_via(Hanging(), tg, "telegram")

    notice = UNATTENDED_TIMED_OUT_MESSAGE.format(minutes=0.2 // 60)
    assert await _texts(TG_CHAT) == [f"(Automatic run; timed out, prompt: check)\n{notice}"]


async def test_telegram_turn_ended_after_the_timeout_never_bypasses_the_chat_lock(db) -> None:
    """A harness that catches the timeout's cancellation and ends its turn: the user's
    next turn gets the chat only once the record is in, and the reply is never sent."""
    ended = asyncio.Event()

    class EndsWhenCancelled(ScriptedHarness):
        async def _run(self, message, context_id, turn) -> AsyncIterator[HarnessEvent]:
            yield TextDelta(text="Working on it.")
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                ended.set()
                yield TurnEnded(cancelled=True)

    seen: list[list[str]] = []

    async def user_turn() -> None:
        await ended.wait()
        async with run_registry.run_lock(TG_CHAT):
            seen.append(await _texts(TG_CHAT))

    async def slow_send(**_kwargs) -> MagicMock:
        await asyncio.sleep(0.01)  # a real send: the user's turn gets to run meanwhile
        return MagicMock()

    tg = _telegram()
    tg._bot_app.bot.send_message.side_effect = slow_send
    user = asyncio.create_task(user_turn())
    with patch("aug.core.dispatch.UNATTENDED_TIMEOUT_SECONDS", 0.2):
        await _push_via(EndsWhenCancelled(), tg, "telegram")
    await asyncio.wait_for(user, 2)

    notice = UNATTENDED_TIMED_OUT_MESSAGE.format(minutes=0.2 // 60)
    assert seen == [[f"(Automatic run; timed out, prompt: check)\n{notice}"]]
    sent = [c.kwargs["text"] for c in tg._bot_app.bot.send_message.await_args_list]
    assert sent == [notice]


async def test_telegram_records_only_the_chunks_that_were_sent(db) -> None:
    first, second = "A" * (_TG_MAX_LEN - 10), "never arrived"
    tg = _telegram()
    tg._bot_app.bot.send_message.side_effect = [MagicMock(), TimedOut()]

    await _push_via(ScriptedHarness([TextDelta(text=f"{first}\n\n{second}")]), tg, "telegram")

    assert tg._bot_app.bot.send_message.await_count == 2
    assert await _texts(TG_CHAT) == [f"(Automatic run, prompt: check)\n{first}"]


@pytest.mark.parametrize(
    "harness",
    [
        ScriptedHarness([TextDelta(text="ok")]),
        ScriptedHarness(
            [TextDelta(text="Partial."), TurnEnded(error=HarnessError(kind="step_limit"))]
        ),
        Hanging(),
    ],
    ids=["reply", "step_limit", "timeout"],
)
async def test_rest_records_nothing(db, harness) -> None:
    with patch("aug.core.dispatch.UNATTENDED_TIMEOUT_SECONDS", 0.2):
        await _push_via(harness, RestApiInterface(), "rest_api")

    assert await _texts(TG_CHAT) == []
