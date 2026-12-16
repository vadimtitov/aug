"""Context queued for a chat's next turn: the ``pending_context`` store, how the base
``Harness.run()`` shows and clears it, and what pushes queue (``inject`` and
``agent_isolated``)."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aug.core.dispatch import PushTurnFailed, fire_push, run_push_turn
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
from aug.core.prompts import UNATTENDED_TIMED_OUT_MESSAGE
from aug.core.run import ISOLATED_CONTEXT_PREFIX, run_registry
from aug.storage import pending_context
from aug.storage.pending_context import PENDING_CONTEXT_MAX_ENTRIES, Entry, Pending
from tests.fixtures.storage import transcript_records
from tests.harness_fakes import ScriptedHarness

CHAT = "tg-1-0"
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
    assert queued.dropped == 0
    assert all(e.created_at.tzinfo == UTC for e in queued.entries)


async def test_past_the_cap_the_oldest_go_and_are_counted(store) -> None:
    for i in range(PENDING_CONTEXT_MAX_ENTRIES + 3):
        await pending_context.add(CHAT, "external", f"n{i}")

    queued = await pending_context.pending(CHAT)

    assert [e.text for e in queued.entries] == [
        f"n{i}" for i in range(3, PENDING_CONTEXT_MAX_ENTRIES + 3)
    ]
    assert queued.dropped == 3


async def test_the_dropped_count_goes_with_the_rows_that_were_shown(store) -> None:
    for i in range(PENDING_CONTEXT_MAX_ENTRIES + 2):
        await pending_context.add(CHAT, "external", f"n{i}")
    shown = await pending_context.pending(CHAT)
    await pending_context.add(CHAT, "external", "while the turn ran")  # drops one more

    await pending_context.delete([e.id for e in shown.entries])

    after = await pending_context.pending(CHAT)
    assert [e.text for e in after.entries] == ["while the turn ran"]
    assert after.dropped == 0


async def test_delete_takes_only_the_rows_named(store) -> None:
    await pending_context.add(CHAT, "external", "shown")
    shown = await pending_context.pending(CHAT)
    await pending_context.add(CHAT, "external", "later")

    await pending_context.delete([e.id for e in shown.entries])
    await pending_context.delete([e.id for e in shown.entries])  # gone already: no error

    assert await _texts() == ["later"]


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


async def test_without_a_queue_the_message_is_seen_as_it_is(db) -> None:
    harness = ScriptedHarness()
    await _turn(harness, "hi")
    assert harness.turns[0][0] == _msg("hi")


async def test_entries_are_rendered_by_author_in_order(monkeypatch) -> None:
    queued = Pending(
        entries=[
            Entry(1, "agent", "Rain at five.", datetime(2026, 12, 15, 17, 20, 59, tzinfo=UTC)),
            Entry(2, "external", "Oven is hot", datetime(2026, 12, 15, 18, 0, tzinfo=UTC)),
        ],
        dropped=4,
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
    pending_context.delete.assert_awaited_once_with([1, 2])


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


async def test_an_unreadable_queue_never_fails_the_turn(db, monkeypatch) -> None:
    monkeypatch.setattr(pending_context, "pending", AsyncMock(side_effect=OSError("db down")))
    harness = ScriptedHarness([TextDelta(text="ok")])

    events = await _turn(harness, "hi")

    assert events[-1] == TurnEnded()
    assert harness.turns[0][0] == _msg("hi")


async def test_a_queue_that_cannot_be_cleared_never_fails_the_turn(db, monkeypatch) -> None:
    harness = ScriptedHarness([TextDelta(text="ok")])
    await harness.inject_context("Oven is hot", CHAT, author="external")
    monkeypatch.setattr(pending_context, "delete", AsyncMock(side_effect=OSError("db down")))

    events = await _turn(harness)

    assert events[-1].error is None
    assert await _texts() == ["Oven is hot"]  # shown again next time


# -- pushes --------------------------------------------------------------------------


def _iface() -> MagicMock:
    iface = MagicMock()
    iface.name = "telegram"
    iface.resolve_context = AsyncMock(return_value=CHAT)
    iface.get_agent_version = AsyncMock(return_value="v")
    iface.conversation_id = MagicMock(return_value="tg-1")
    iface.send_proactive = AsyncMock()

    async def deliver(_context_id: str, stream: AsyncIterator[HarnessEvent]) -> None:
        async for _ in stream:
            pass

    iface.send_proactive_stream = AsyncMock(side_effect=deliver)
    return iface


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
        [TextDelta(text="Rain at "), TextDelta(text="5.", parent_id=None), _sub("thinking")]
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


async def test_an_isolated_push_that_times_out_records_the_notice(db) -> None:
    class Hanging(ScriptedHarness):
        async def _run(self, message, context_id, turn) -> AsyncIterator[HarnessEvent]:
            yield TextDelta(text="Working on it.")
            await asyncio.sleep(3600)

    iface = _iface()
    with patch("aug.core.dispatch.UNATTENDED_TIMEOUT_SECONDS", 0.2):
        await _push(Hanging(), iface, "check", "agent_isolated")

    notice = UNATTENDED_TIMED_OUT_MESSAGE.format(minutes=0.2 // 60)
    iface.send_proactive.assert_awaited_once_with(CHAT, notice)
    assert await _texts() == [
        f"(Automatic run; timed out, prompt: check)\nWorking on it.\n\n{notice}"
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


async def test_an_agent_push_runs_in_the_chat_and_records_nothing(db) -> None:
    harness = ScriptedHarness([TextDelta(text="Rain at 5.")])

    await _push(harness, _iface(), "check the weather", "agent")

    ((message, context_id, turn),) = harness.turns
    assert (message.text, context_id, turn.attended) == ("check the weather", CHAT, False)
    assert await _texts() == []


async def test_a_turn_in_the_chats_own_session_records_nothing(db) -> None:
    """What a cross-chat delivery runs: run_push_turn in the chat's own session."""
    harness = ScriptedHarness([TextDelta(text="Got it.")])

    await run_push_turn(_iface(), harness, context_id=CHAT, run_context_id=CHAT, message="m")

    assert harness.turns[0][1] == CHAT
    assert await _texts() == []


def _sub(text: str) -> TextDelta:
    """Text from inside a tool call: never sent to the chat."""
    return TextDelta(text=text, parent_id="t1")
