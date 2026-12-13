"""Chat metadata: topic titles, the platform message ids a turn came from and went out
as (``turn_started.message_ids``, ``delivered``), and ``conversation_info``."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import (
    Chat,
    ForumTopicCreated,
    ForumTopicEdited,
    Update,
    User,
)
from telegram import Message as TgMessage
from telegram.error import BadRequest, RetryAfter, TimedOut

import aug.api.interfaces.telegram.interface as tg_module
from aug.api.interfaces.base import (
    ConversationInfo,
    IncomingMessage,
    TextContent,
    _preprocess,
)
from aug.api.interfaces.rest import RestApiInterface, _RestContext
from aug.api.interfaces.telegram.interface import TelegramInterface
from aug.api.schemas.chat import ChatRequest
from aug.core.harness import (
    Address,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalRequested,
    ApprovalResolved,
    FileEmitted,
    HarnessError,
    Message,
    Sender,
    TextDelta,
    TextPart,
    ToolEnded,
    ToolStarted,
    TurnContext,
    TurnEnded,
    TurnStarted,
)
from aug.storage import conversations
from tests.fixtures.storage import transcript_records
from tests.harness_fakes import ScriptedHarness

pytestmark = pytest.mark.usefixtures("db")

_GROUP = -1001234567890
_TOPIC = 7
_TOPIC_CONTEXT = f"tg-{_GROUP}-topic-{_TOPIC}"
_USER = 42
_NOT_MODIFIED = BadRequest("Message is not modified")


@pytest.fixture()
def flood_sleep():
    """The waits Telegram's flood control makes the retrying sends and edits take."""
    sleep = AsyncMock()
    with (
        patch.object(tg_module._send_with_retry.retry, "sleep", sleep),
        patch.object(tg_module._edit_with_retry.retry, "sleep", sleep),
        patch.object(tg_module._reply_text_with_retry.retry, "sleep", sleep),
    ):
        yield sleep


@pytest.fixture()
def tg():
    iface = TelegramInterface()
    with (
        patch("aug.api.interfaces.telegram.interface.is_allowed", return_value=True),
        patch("aug.api.interfaces.telegram.utils.is_allowed", return_value=True),
        patch.object(TelegramInterface, "get_agent_version", new=AsyncMock(return_value="v")),
    ):
        yield iface


@pytest.fixture(autouse=True)
def _no_typing_loop():
    with patch("aug.api.interfaces.telegram.interface._typing_loop", new=AsyncMock()):
        yield


# ---------------------------------------------------------------------------
# Topic titles
# ---------------------------------------------------------------------------


async def test_a_topic_created_by_hand_records_its_title_and_starts_no_turn(tg) -> None:
    update = _update(_service(forum_topic_created=ForumTopicCreated("Trip plans", 0x6FB9F0)))

    with (
        patch.object(TelegramInterface, "run", new=AsyncMock()) as run,
        patch.object(TelegramInterface, "handle", new=AsyncMock()) as handle,
    ):
        await tg._handle_topic_title(update, MagicMock())

    assert await _title() == "Trip plans"
    run.assert_not_awaited()
    handle.assert_not_awaited()


async def test_a_rename_overwrites_the_title_and_an_icon_only_edit_changes_nothing(tg) -> None:
    await conversations.set_title(_TOPIC_CONTEXT, "telegram", "Trip plans")

    await tg._handle_topic_title(
        _update(_service(forum_topic_edited=ForumTopicEdited(name="Trip to Rome"))), MagicMock()
    )
    assert await _title() == "Trip to Rome"

    await tg._handle_topic_title(
        _update(_service(forum_topic_edited=ForumTopicEdited(icon_custom_emoji_id="123"))),
        MagicMock(),
    )
    assert await _title() == "Trip to Rome"


async def test_a_topic_service_message_from_someone_not_allowed_is_ignored() -> None:
    update = _update(_service(forum_topic_created=ForumTopicCreated("Trip plans", 0x6FB9F0)))

    with patch("aug.api.interfaces.telegram.utils.is_allowed", return_value=False):
        await TelegramInterface()._handle_topic_title(update, MagicMock())

    assert await conversations.get(_TOPIC_CONTEXT) is None


@pytest.mark.parametrize(
    "service",
    [
        {"forum_topic_created": ForumTopicCreated("Trip plans", 0x6FB9F0)},
        {"forum_topic_edited": ForumTopicEdited(name="Trip to Rome")},
        {"forum_topic_edited": ForumTopicEdited(icon_custom_emoji_id="123")},
    ],
)
def test_topic_service_messages_reach_only_the_title_handler(tg, service) -> None:
    with patch("aug.api.interfaces.telegram.interface.get_settings") as settings:
        settings.return_value.TELEGRAM_BOT_TOKEN = "1:TESTTOKEN"
        settings.return_value.TELEGRAM_BASE_URL = None
        bot_app = tg.build_bot()
    update = _update(_service(**service))

    matching = [
        h.callback.__name__
        for h in bot_app.handlers[0]
        if h.check_update(update) not in (False, None)
    ]

    assert matching == ["_handle_topic_title"]


async def test_a_topic_message_fills_a_missing_title_from_its_opening_message(tg) -> None:
    incoming = await tg.receive_message(_update(_topic_text("hello", opening="Trip plans")))
    await _title_writes(tg)

    assert incoming is not None and incoming.context_id == _TOPIC_CONTEXT
    assert await _title() == "Trip plans"


async def test_a_topic_message_never_overwrites_a_title(tg) -> None:
    """A renamed topic's messages still carry the name it was created with."""
    await conversations.set_title(_TOPIC_CONTEXT, "telegram", "Trip to Rome")

    await tg.receive_message(_update(_topic_text("hello", opening="Trip plans")))
    await _title_writes(tg)

    assert await _title() == "Trip to Rome"


async def test_a_titled_topic_is_not_written_again(tg) -> None:
    await tg.receive_message(_update(_topic_text("one", opening="Trip plans")))
    await _title_writes(tg)

    with patch.object(conversations, "set_title", new=AsyncMock()) as set_title:
        await tg.receive_message(_update(_topic_text("two", opening="Trip plans")))
        await _title_writes(tg)

    set_title.assert_not_awaited()


async def test_a_bot_created_topic_records_its_title(tg) -> None:
    tg._bot_app = MagicMock()
    tg._bot_app.bot.create_forum_topic = AsyncMock(return_value=MagicMock(message_thread_id=_TOPIC))

    context_id = await tg.resolve_context("new", chat_id=_GROUP, topic_name="Weekly report")
    await _title_writes(tg)

    assert context_id == _TOPIC_CONTEXT
    assert await _title() == "Weekly report"


async def test_a_bot_created_topic_never_waits_for_its_title_write(tg) -> None:
    """fire_push waits on resolve_context before delivering anything."""
    stalled = asyncio.Event()
    tg._bot_app = MagicMock()
    tg._bot_app.bot.create_forum_topic = AsyncMock(return_value=MagicMock(message_thread_id=_TOPIC))

    with patch.object(conversations, "set_title", new=AsyncMock(side_effect=stalled.wait)):
        context_id = await asyncio.wait_for(
            tg.resolve_context("new", chat_id=_GROUP, topic_name="Weekly report"), 1
        )
        assert context_id == _TOPIC_CONTEXT
        assert list(tg._title_writes) == [_TOPIC_CONTEXT]  # still pending
        stalled.set()
        await _title_writes(tg)


async def test_a_burst_for_one_topic_starts_a_single_write(tg) -> None:
    stalled = asyncio.Event()

    async def stall(*_, **__) -> None:
        await stalled.wait()

    set_title = AsyncMock(side_effect=stall)

    with patch.object(conversations, "set_title", new=set_title):
        for message_id in range(30, 35):  # an album, or a burst of messages
            await tg.receive_message(
                _update(_topic_text("hi", opening="Trip plans", message_id=message_id))
            )
        await asyncio.sleep(0)
        assert [not t.done() for t in tg._title_writes.values()] == [True]
        stalled.set()
        await _title_writes(tg)

    assert set_title.await_count == 1


async def test_title_writes_in_flight_are_capped(tg, caplog) -> None:
    stalled = asyncio.Event()

    async def stall(*_, **__) -> None:
        await stalled.wait()

    set_title = AsyncMock(side_effect=stall)

    with patch.object(conversations, "set_title", new=set_title):
        for topic in range(1, tg_module._MAX_TITLE_WRITES + 4):
            tg._fill_title_soon(f"tg-{_GROUP}-topic-{topic}", "Trip plans")
        await asyncio.sleep(0)
        assert len(tg._title_writes) == tg_module._MAX_TITLE_WRITES
        assert all(not t.done() for t in tg._title_writes.values())
        stalled.set()
        await _title_writes(tg)
        await asyncio.sleep(0)  # done callbacks

    assert set_title.await_count == tg_module._MAX_TITLE_WRITES
    assert caplog.text.count("too many writes pending") == 3
    assert tg._title_writes == {}


async def test_the_titled_cache_is_bounded(tg) -> None:
    with patch.object(tg_module, "_MAX_TITLED", 2):
        for topic in (1, 2, 3):
            await tg._record_title(f"tg-{_GROUP}-topic-{topic}", "Trip plans")

    assert list(tg._titled) == [f"tg-{_GROUP}-topic-2", f"tg-{_GROUP}-topic-3"]


async def test_a_failing_title_write_never_stops_a_message(tg, caplog) -> None:
    failing = AsyncMock(side_effect=RuntimeError("database down"))
    tg._bot_app = MagicMock()
    tg._bot_app.bot.create_forum_topic = AsyncMock(return_value=MagicMock(message_thread_id=_TOPIC))

    with patch.object(conversations, "set_title", new=failing):
        incoming = await tg.receive_message(_update(_topic_text("hello", opening="Trip plans")))
        await _title_writes(tg)
        await tg._handle_topic_title(
            _update(_service(forum_topic_created=ForumTopicCreated("Trip", 0x6FB9F0))),
            MagicMock(),
        )
        context_id = await tg.resolve_context("new", chat_id=_GROUP, topic_name="Report")
        await _title_writes(tg)

    assert incoming is not None
    assert [p.text for p in incoming.parts if isinstance(p, TextContent)] == ["hello"]
    assert context_id == _TOPIC_CONTEXT
    assert failing.await_count == 3
    assert "title not stored" in caplog.text


# ---------------------------------------------------------------------------
# Incoming message ids → turn_started
# ---------------------------------------------------------------------------


async def test_a_telegram_message_carries_its_id(tg) -> None:
    incoming = await tg.receive_message(_update(_topic_text("hello", message_id=31)))

    assert incoming is not None and incoming.message_ids == ["31"]
    assert (await _preprocess(incoming)).message_ids == ["31"]


async def test_turn_started_records_the_message_ids() -> None:
    """Debounced and album ids reaching the turn: test_debounce, test_telegram_files."""
    message = Message(
        parts=[TextPart(text="hi")],
        sender=Sender(interface="telegram", user_id="1"),
        message_ids=["31", "32"],
    )

    await _drain(ScriptedHarness([TextDelta(text="ok")]).run(message, "tg-1-0", _turn("tg-1")))

    [started] = [r for r in await transcript_records("tg-1") if r["event"] == "turn_started"]
    assert started["message_ids"] == ["31", "32"]


async def test_a_rest_turn_records_no_message_ids() -> None:
    rest = RestApiInterface()
    context = _RestContext(request=ChatRequest(message="hi", context_id="t1"), agent_version="v")
    incoming = await rest.receive_message(context)
    assert incoming is not None
    message = await _preprocess(incoming)

    turn = _turn("rest-t1", interface="rest_api")
    await _drain(ScriptedHarness([TextDelta(text="ok")]).run(message, "t1", turn))

    [started] = [r for r in await transcript_records("rest-t1") if r["event"] == "turn_started"]
    assert started["message_ids"] == []


# ---------------------------------------------------------------------------
# Outgoing message ids → delivered
# ---------------------------------------------------------------------------


async def test_an_interactive_turn_records_its_reply_once(tg, tmp_path) -> None:
    """Streamed by edits (a chat without drafts): the edited message counts once; the
    file counts; tool status and typing don't."""
    context, _bot, msg = _live_chat(chat_id=7)

    async def events():
        yield TurnStarted(context_id="tg-7-0")
        for word in ("Here ", "is ", "your ", "report."):
            yield TextDelta(text=word)
        yield FileEmitted(
            file_id="0123456789abcdef",
            path=_file(tmp_path),
            media_type="application/pdf",
            filename="report.pdf",
        )
        yield TurnEnded()

    with (
        patch.object(tg_module, "_no_draft_chats", {7}),
        patch.object(tg_module, "_ANSWER_EDIT_THROTTLE", 0),
    ):
        await tg.send_stream(events(), context)

    assert msg.reply_text.await_count == 1  # the streamed message, edited in place
    assert msg.reply_text.return_value.edit_text.await_count >= 2
    assert await _delivered("tg-7") == [("tg-7-0", ["100", "200"])]


async def test_tool_status_approvals_and_errors_are_not_the_reply(tg) -> None:
    """Every message is a real send with an id of its own; only the reply's is recorded."""
    context, _bot, msg = _live_chat(chat_id=7)
    sends: list[tuple[str, str]] = []

    async def reply_text(text, **_):
        message_id = str(101 + len(sends))
        sends.append((message_id, text))
        reply = MagicMock(message_id=int(message_id))
        reply.edit_text = AsyncMock()
        return reply

    msg.reply_text = AsyncMock(side_effect=reply_text)
    request = ApprovalRequest(tool_name="run_ssh", resource="musya", operation="uptime")
    harness = ScriptedHarness(
        [
            TextDelta(text="Let me check."),
            ToolStarted(id="t1", name="run_ssh", args={"command": "uptime"}),
            ApprovalRequested(id="a1", request=request),
            ApprovalResolved(id="a1", decision=ApprovalDecision.APPROVED_ONCE),
            ToolEnded(id="t1", name="run_ssh", output="up 3 days"),
            TurnEnded(error=HarnessError(kind="unavailable")),
        ]
    )

    with patch.object(tg_module, "_no_draft_chats", {7}):
        await _converse(tg, harness, context)

    kinds = [_kind(text) for _, text in sends]
    assert kinds == ["reply", "tool status", "approval", "error"]
    assert await _delivered("tg-7") == [("tg-7-0", [sends[0][0]])]


async def test_a_follow_up_turn_records_its_own_reply(tg) -> None:
    context, _bot, msg = _live_chat(chat_id=7)
    ids = iter(range(100, 110))
    msg.reply_text = AsyncMock(side_effect=lambda *a, **k: MagicMock(message_id=next(ids)))
    late = Message(parts=[TextPart(text="and?")], sender=Sender(interface="telegram", user_id="7"))
    harness = _TurnsHarness(
        [TextDelta(text="First."), TurnEnded(unconsumed=[late])],
        [TextDelta(text="Second.")],
    )

    await _converse(tg, harness, context)

    assert await _delivered("tg-7") == [("tg-7-0", ["100"]), ("tg-7-0", ["101"])]


async def test_a_long_drafted_reply_records_every_chunk(tg) -> None:
    context, _bot, msg = _live_chat(chat_id=7)
    ids = iter(range(100, 110))
    msg.reply_text = AsyncMock(side_effect=lambda *a, **k: MagicMock(message_id=next(ids)))

    async def events():
        yield TurnStarted(context_id="tg-7-0")
        yield TextDelta(text="word " * 2000)  # over Telegram's 4096 characters
        yield TurnEnded()

    await tg.send_stream(events(), context)

    [(context_id, message_ids)] = await _delivered("tg-7")
    assert context_id == "tg-7-0"
    assert message_ids == [str(i) for i in range(100, 100 + msg.reply_text.await_count)]
    assert len(message_ids) >= 2


async def test_an_agent_push_records_its_reply(tg, tmp_path) -> None:
    bot = _push_bot()
    tg._bot_app = MagicMock(bot=bot)

    async def events():
        yield TurnStarted(context_id=_TOPIC_CONTEXT)
        yield TextDelta(text="Your weekly report.")
        yield FileEmitted(
            file_id="0123456789abcdef",
            path=_file(tmp_path),
            media_type="application/pdf",
            filename="report.pdf",
        )
        yield TurnEnded()

    await tg.send_proactive_stream(_TOPIC_CONTEXT, events())

    assert await _delivered(_TOPIC_CONTEXT) == [(_TOPIC_CONTEXT, ["300", "200"])]


async def test_an_isolated_push_records_its_reply_in_the_chat_it_went_to(tg) -> None:
    tg._bot_app = MagicMock(bot=_push_bot())

    async def events():
        yield TurnStarted(context_id="push-isolated-0000")
        yield TextDelta(text="Done.")
        yield TurnEnded()

    await tg.send_proactive_stream("tg-7-0", events())

    assert await _delivered("tg-7") == [("push-isolated-0000", ["300"])]


async def test_a_forward_push_records_nothing(tg) -> None:
    tg._bot_app = MagicMock(bot=_push_bot())

    await tg.send_proactive("tg-7-0", "Reminder: stand-up")

    assert await transcript_records("tg-7") == []


async def test_a_failing_delivered_write_never_breaks_delivery(tg, caplog) -> None:
    context, _bot, msg = _live_chat(chat_id=7)
    transcript = MagicMock()
    transcript.return_value.append.side_effect = RuntimeError("queue gone")

    async def events():
        yield TurnStarted(context_id="tg-7-0")
        yield TextDelta(text="hello")
        yield TurnEnded()

    with patch.object(tg_module, "Transcript", transcript):
        await tg.send_stream(events(), context)
        tg._bot_app = MagicMock(bot=_push_bot())
        await tg.send_proactive_stream("tg-7-0", events())

    msg.reply_text.assert_awaited_once()
    tg._bot_app.bot.send_message.assert_awaited_once()
    assert transcript.return_value.append.call_count == 2
    assert "delivered not recorded" in caplog.text


@pytest.mark.parametrize("path", ["interactive", "push"])
async def test_a_reply_already_shown_is_not_sent_again(tg, path) -> None:
    """A short reply's HTML equals its plain preview: Telegram calls the final edit
    "not modified", and the message already shows the text."""
    chat = _NoDraftChat(tg, path, final_edit=_NOT_MODIFIED)

    await chat.stream(_short_reply())

    assert chat.texts == ["Yes."]
    assert await _delivered("tg-7") == [("tg-7-0", ["300"])]


@pytest.mark.parametrize("path", ["interactive", "push"])
async def test_a_reply_whose_preview_is_gone_is_sent_anew(tg, path) -> None:
    chat = _NoDraftChat(tg, path, final_edit=BadRequest("Message to edit not found"))

    await chat.stream(_short_reply())

    assert chat.texts == ["Yes.", "Yes."]  # the preview, then the reply
    assert chat.send.await_args.kwargs["parse_mode"] == "HTML"
    assert await _delivered("tg-7") == [("tg-7-0", ["300", "301"])]


@pytest.mark.parametrize("path", ["interactive", "push"])
async def test_a_final_edit_waits_out_flood_control(tg, flood_sleep, path) -> None:
    chat = _NoDraftChat(tg, path, final_edit=[RetryAfter(13), None])

    await chat.stream(_short_reply())

    flood_sleep.assert_awaited_once_with(13)
    assert chat.preview.edit_text.await_count == 2
    assert chat.texts == ["Yes."]  # the preview, edited into the reply
    assert await _delivered("tg-7") == [("tg-7-0", ["300"])]


@pytest.mark.parametrize("path", ["interactive", "push"])
@pytest.mark.parametrize("failure", [RetryAfter(13), TimedOut()])
async def test_a_failed_final_edit_keeps_a_preview_that_shows_the_whole_reply(
    tg, flood_sleep, path, failure
) -> None:
    chat = _NoDraftChat(tg, path, final_edit=failure)

    await chat.stream(_short_reply())

    assert chat.texts == ["Yes."]  # the preview already shows it all
    assert chat.preview.edit_text.await_count == (3 if isinstance(failure, RetryAfter) else 1)
    assert await _delivered("tg-7") == [("tg-7-0", ["300"])]


@pytest.mark.parametrize("path", ["interactive", "push"])
@pytest.mark.parametrize("failure", [RetryAfter(13), TimedOut()])
async def test_a_failed_final_edit_of_a_stale_preview_sends_the_whole_reply(
    tg, flood_sleep, path, failure
) -> None:
    """The preview was throttled after the first words: it must not stand for the reply."""
    chat = _NoDraftChat(tg, path, final_edit=failure)

    await chat.stream(_reply("Hello", " world, all of it."))

    assert chat.texts == ["Hello", "Hello world, all of it."]
    assert await _delivered("tg-7") == [("tg-7-0", ["300", "301"])]


@pytest.mark.parametrize("path", ["interactive", "push"])
async def test_a_failed_final_edit_of_a_long_reply_sends_every_chunk_once(tg, path) -> None:
    """A long reply's preview holds only its tail: the beginning still goes out."""
    head, tail = "A" * 3000, "B" * 3000
    chat = _NoDraftChat(tg, path, final_edit=TimedOut())

    await chat.stream(_reply(f"{head}\n\n{tail}"))

    preview, *reply = chat.texts
    assert preview.startswith("…") and preview.endswith(tail)
    assert reply == [head, tail]
    assert await _delivered("tg-7") == [("tg-7-0", ["300", "301", "302"])]


async def test_a_push_whose_preview_times_out_still_delivers_the_reply(tg) -> None:
    bot = _push_bot()
    bot.send_message.side_effect = [TimedOut(), MagicMock(message_id=301)]
    tg._bot_app = MagicMock(bot=bot)

    with patch.object(tg_module, "_no_draft_chats", {7}):
        await tg.send_proactive_stream("tg-7-0", _short_reply())

    assert bot.send_message.await_count == 2  # the timed-out preview, then the reply
    assert bot.send_message.await_args.kwargs["parse_mode"] == "HTML"
    assert await _delivered("tg-7") == [("tg-7-0", ["301"])]


async def test_a_push_whose_preview_hits_flood_control_still_delivers_once(tg, flood_sleep) -> None:
    bot = _push_bot()
    bot.send_message.side_effect = [RetryAfter(30), MagicMock(message_id=301)]
    tg._bot_app = MagicMock(bot=bot)

    with patch.object(tg_module, "_no_draft_chats", {7}):
        await tg.send_proactive_stream("tg-7-0", _short_reply())

    assert bot.send_message.await_count == 2  # the refused preview, then the reply
    assert bot.send_message.await_args.kwargs["parse_mode"] == "HTML"
    flood_sleep.assert_not_awaited()  # a preview skips its update rather than waiting
    assert await _delivered("tg-7") == [("tg-7-0", ["301"])]


async def test_a_push_chunk_waits_out_flood_control_without_a_plain_duplicate(
    tg, flood_sleep
) -> None:
    bot = _push_bot()
    bot.send_message.side_effect = [RetryAfter(13), MagicMock(message_id=301)]
    tg._bot_app = MagicMock(bot=bot)

    await tg.send_proactive_stream("tg-7-0", _short_reply())

    flood_sleep.assert_awaited_once_with(13)
    assert bot.send_message.await_count == 2
    assert all(c.kwargs["parse_mode"] == "HTML" for c in bot.send_message.await_args_list)
    assert await _delivered("tg-7") == [("tg-7-0", ["301"])]


async def test_a_push_chunk_still_flood_controlled_is_skipped_after_three_tries(
    tg, flood_sleep, caplog
) -> None:
    bot = _push_bot()
    bot.send_message.side_effect = RetryAfter(13)
    tg._bot_app = MagicMock(bot=bot)

    await tg.send_proactive_stream("tg-7-0", _short_reply())

    assert bot.send_message.await_count == 3  # no plain-text attempt after flood control
    assert flood_sleep.await_args_list == [((13,),), ((13,),)]
    assert any(
        r.levelname == "ERROR" and "chat_id=7" in r.message and "chunk 0 skipped" in r.message
        for r in caplog.records
    )
    assert await _delivered("tg-7") == []


async def test_a_push_chunk_that_timed_out_is_not_resent(tg) -> None:
    bot = _push_bot()
    bot.send_message.side_effect = TimedOut()  # it may have arrived all the same
    tg._bot_app = MagicMock(bot=bot)

    await tg.send_proactive_stream("tg-7-0", _short_reply())

    bot.send_message.assert_awaited_once()


async def test_an_interactive_reply_that_timed_out_is_not_resent(tg, flood_sleep) -> None:
    context, _bot, msg = _live_chat(chat_id=7)
    msg.reply_text.side_effect = TimedOut()

    with pytest.raises(TimedOut):
        await tg.send_stream(_short_reply(), context)

    msg.reply_text.assert_awaited_once()
    flood_sleep.assert_not_awaited()


async def test_an_interactive_reply_refused_is_sent_plain_not_retried(tg, flood_sleep) -> None:
    context, _bot, msg = _live_chat(chat_id=7)
    msg.reply_text.side_effect = [BadRequest("Can't parse entities"), MagicMock(message_id=101)]

    await tg.send_stream(_short_reply(), context)

    assert msg.reply_text.await_count == 2  # the HTML once, then plain
    assert "parse_mode" not in msg.reply_text.await_args.kwargs
    flood_sleep.assert_not_awaited()
    assert await _delivered("tg-7") == [("tg-7-0", ["101"])]


async def test_a_forward_push_waits_out_flood_control(tg, flood_sleep) -> None:
    bot = _push_bot()
    bot.send_message.side_effect = [RetryAfter(13), MagicMock(message_id=301)]
    tg._bot_app = MagicMock(bot=bot)

    await tg.send_proactive("tg-7-0", "Reminder: stand-up")

    flood_sleep.assert_awaited_once_with(13)
    assert bot.send_message.await_count == 2


async def test_a_forward_push_gives_up_after_three_flood_waits(tg, flood_sleep) -> None:
    bot = _push_bot()
    bot.send_message.side_effect = RetryAfter(13)
    tg._bot_app = MagicMock(bot=bot)

    with pytest.raises(RetryAfter):
        await tg.send_proactive("tg-7-0", "Reminder: stand-up")

    assert bot.send_message.await_count == 3
    assert flood_sleep.await_args_list == [((13,),), ((13,),)]


async def test_a_forward_push_does_not_resend_a_timed_out_message(tg) -> None:
    bot = _push_bot()
    bot.send_message.side_effect = TimedOut()
    tg._bot_app = MagicMock(bot=bot)

    with pytest.raises(TimedOut):
        await tg.send_proactive("tg-7-0", "Reminder: stand-up")

    bot.send_message.assert_awaited_once()


# ---------------------------------------------------------------------------
# conversation_info
# ---------------------------------------------------------------------------


async def test_a_topic_has_its_title_and_link(tg) -> None:
    await conversations.set_title(_TOPIC_CONTEXT, "telegram", "Trip plans")

    assert await tg.conversation_info(_TOPIC_CONTEXT) == ConversationInfo(
        title="Trip plans", link="https://t.me/c/1234567890/7", direct=False
    )


async def test_a_topic_without_a_title(tg) -> None:
    info = await tg.conversation_info(_TOPIC_CONTEXT)

    assert info == ConversationInfo(title=None, link="https://t.me/c/1234567890/7", direct=False)


async def test_a_dm_is_direct_and_has_no_link(tg) -> None:
    assert await tg.conversation_info("tg-12345") == ConversationInfo(
        title=None, link=None, direct=True
    )


async def test_a_groups_plain_chat_is_not_direct(tg) -> None:
    assert await tg.conversation_info(f"tg-{_GROUP}") == ConversationInfo(
        title=None, link=None, direct=False
    )


async def test_rest_conversation_info() -> None:
    rest = RestApiInterface()
    assert await rest.conversation_info("rest-t1") == ConversationInfo(
        title=None, link=None, direct=False
    )

    await conversations.set_title("rest-t1", "rest_api", "Named thread")
    assert (await rest.conversation_info("rest-t1")).title == "Named thread"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _chat() -> Chat:
    return Chat(id=_GROUP, type=Chat.SUPERGROUP, is_forum=True)


def _user() -> User:
    return User(id=_USER, first_name="Test", is_bot=False)


def _service(**service) -> TgMessage:
    """A topic's service message, as Telegram sends it."""
    return TgMessage(
        message_id=_TOPIC if "forum_topic_created" in service else 90,
        date=datetime(2026, 12, 1, tzinfo=UTC),
        chat=_chat(),
        from_user=_user(),
        message_thread_id=_TOPIC,
        is_topic_message=True,
        **service,
    )


def _topic_text(text: str, *, opening: str | None = None, message_id: int = 30) -> TgMessage:
    """A text message in the topic, replying to its opening message when *opening*."""
    reply_to = (
        _service(forum_topic_created=ForumTopicCreated(opening, 0x6FB9F0))
        if opening is not None
        else None
    )
    return TgMessage(
        message_id=message_id,
        date=datetime(2026, 12, 1, tzinfo=UTC),
        chat=_chat(),
        from_user=_user(),
        message_thread_id=_TOPIC,
        is_topic_message=True,
        reply_to_message=reply_to,
        text=text,
    )


def _update(message: TgMessage) -> Update:
    return Update(update_id=1, message=message)


def _live_chat(chat_id: int) -> tuple[MagicMock, MagicMock, MagicMock]:
    """An interactive chat: the reply goes out as message 100, a file as 200."""
    bot = MagicMock()
    bot.send_message_draft = AsyncMock()
    bot.send_chat_action = AsyncMock()
    bot.send_document = AsyncMock(return_value=MagicMock(message_id=200))
    msg = MagicMock()
    msg.get_bot.return_value = bot
    msg.chat_id = chat_id
    msg.message_thread_id = None
    reply = MagicMock(message_id=100)
    reply.edit_text = AsyncMock()
    msg.reply_text = AsyncMock(return_value=reply)
    context = MagicMock()
    context.effective_message = msg
    context.effective_chat.id = chat_id
    return context, bot, msg


def _push_bot() -> MagicMock:
    """A bot that sends a push's text as message 300 and a file as 200."""
    bot = MagicMock()
    bot.send_message_draft = AsyncMock()
    bot.send_message = AsyncMock(return_value=MagicMock(message_id=300))
    bot.send_document = AsyncMock(return_value=MagicMock(message_id=200))
    return bot


class _NoDraftChat:
    """A chat without drafts, where a reply streams into a preview (message 300) that
    the final edit (*final_edit*: its side effect) turns into the reply; later messages
    are 301, 302… *path* is the interactive turn or a push."""

    def __init__(self, tg, path: str, *, final_edit) -> None:
        self.preview = MagicMock(message_id=300)
        self.preview.edit_text = AsyncMock(side_effect=final_edit)
        ids = iter(range(301, 400))
        self.send = AsyncMock(
            side_effect=lambda *a, **k: (
                self.preview if self.send.await_count == 1 else MagicMock(message_id=next(ids))
            )
        )
        self._tg, self._path = tg, path

    @property
    def texts(self) -> list[str]:
        """The text of every message sent, in order."""
        return [c.args[0] if c.args else c.kwargs["text"] for c in self.send.await_args_list]

    async def stream(self, events) -> None:
        with patch.object(tg_module, "_no_draft_chats", {7}):
            if self._path == "push":
                self._tg._bot_app = MagicMock(bot=_push_bot())
                self._tg._bot_app.bot.send_message = self.send
                await self._tg.send_proactive_stream("tg-7-0", events)
            else:
                context, _bot, msg = _live_chat(chat_id=7)
                msg.reply_text = self.send
                await self._tg.send_stream(events, context)


async def _reply(*deltas: str):
    yield TurnStarted(context_id="tg-7-0")
    for delta in deltas:
        yield TextDelta(text=delta)
    yield TurnEnded()


async def _short_reply():
    yield TurnStarted(context_id="tg-7-0")
    yield TextDelta(text="Yes.")
    yield TurnEnded()


def _file(tmp_path: Path) -> Path:
    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF")
    return path


def _turn(conversation_id: str, interface: str = "telegram") -> TurnContext:
    return TurnContext(
        reply_to=Address(interface=interface, conversation_id=conversation_id, chat_id="1"),
        attended=True,
    )


async def _drain(stream) -> None:
    async for _ in stream:
        pass


class _TurnsHarness(ScriptedHarness):
    """Plays one list of events per turn."""

    def __init__(self, *turns: list) -> None:
        super().__init__()
        self._turns = list(turns)

    async def _run(self, message, context_id, turn):
        self.turns.append((message, context_id, turn))
        for event in self._turns.pop(0):
            yield event


async def _converse(tg: TelegramInterface, harness, context) -> None:
    """A user's message in chat 7, run as an interactive turn (follow-ups included)."""
    incoming = IncomingMessage(
        parts=[TextContent(text="check musya")],
        interface="telegram",
        sender_id="7",
        context_id="tg-7-0",
        agent_version="v",
        user_id="7",
    )
    with patch("aug.api.interfaces.base._harness_for", return_value=harness):
        await tg._converse(incoming, await _preprocess(incoming), context)


def _kind(text: str) -> str:
    if "Approval required" in text:
        return "approval"
    if "run_ssh" in text or "uptime" in text:
        return "tool status"
    if "Let me check." in text:
        return "reply"
    return "error"


async def _title() -> str | None:
    row = await conversations.get(_TOPIC_CONTEXT)
    return row.title if row is not None else None


async def _title_writes(tg: TelegramInterface) -> None:
    await asyncio.gather(*tg._title_writes.values())


async def _delivered(conversation_id: str) -> list[tuple[str, list[str]]]:
    return [
        (r["context_id"], r["message_ids"])
        for r in await transcript_records(conversation_id)
        if r["event"] == "delivered"
    ]
