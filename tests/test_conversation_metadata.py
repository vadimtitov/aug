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

import aug.api.interfaces.telegram.interface as tg_module
from aug.api.interfaces.base import (
    ConversationInfo,
    IncomingMessage,
    TextContent,
    _merge_messages,
    _preprocess,
)
from aug.api.interfaces.rest import RestApiInterface, _RestContext
from aug.api.interfaces.telegram.interface import TelegramInterface
from aug.api.schemas.chat import ChatRequest
from aug.core.harness import (
    Address,
    FileEmitted,
    Message,
    Sender,
    TextDelta,
    TextPart,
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

    assert context_id == _TOPIC_CONTEXT
    assert await _title() == "Weekly report"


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


async def test_merged_messages_carry_every_id_in_order() -> None:
    sender = Sender(interface="telegram", user_id="1")
    merged = _merge_messages(
        [
            Message(parts=[TextPart(text="a")], sender=sender, message_ids=["31"]),
            Message(parts=[TextPart(text="b")], sender=sender, message_ids=["32", "33"]),
        ]
    )

    assert merged.message_ids == ["31", "32", "33"]


async def test_an_album_carries_every_items_id_in_order(tg) -> None:
    handled: list[IncomingMessage] = []
    items = [_album_item(41), _album_item(42), _album_item(43)]
    with patch.object(
        TelegramInterface, "handle", new=AsyncMock(side_effect=lambda m, c: handled.append(m))
    ):
        await tg._handle_album(items)

    [incoming] = handled
    assert incoming.message_ids == ["41", "42", "43"]


@pytest.mark.parametrize(
    "message_ids",
    [["31"], ["31", "32"], ["41", "42", "43"]],
    ids=["one message", "a debounced pair", "an album"],
)
async def test_turn_started_records_the_message_ids(message_ids) -> None:
    message = Message(
        parts=[TextPart(text="hi")],
        sender=Sender(interface="telegram", user_id="1"),
        message_ids=message_ids,
    )

    await _drain(ScriptedHarness([TextDelta(text="ok")]).run(message, "tg-1-0", _turn("tg-1")))

    [started] = [r for r in await transcript_records("tg-1") if r["event"] == "turn_started"]
    assert started["message_ids"] == message_ids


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


# ---------------------------------------------------------------------------
# conversation_info
# ---------------------------------------------------------------------------


async def test_a_topic_has_its_title_and_link(tg) -> None:
    await conversations.set_title(_TOPIC_CONTEXT, "telegram", "Trip plans")

    assert await tg.conversation_info(_TOPIC_CONTEXT) == ConversationInfo(
        title="Trip plans", link="https://t.me/c/1234567890/7", kind="topic"
    )


async def test_a_topic_without_a_title(tg) -> None:
    info = await tg.conversation_info(_TOPIC_CONTEXT)

    assert info == ConversationInfo(title=None, link="https://t.me/c/1234567890/7", kind="topic")


async def test_a_dm_has_no_link(tg) -> None:
    assert await tg.conversation_info("tg-12345") == ConversationInfo(
        title=None, link=None, kind="dm"
    )


async def test_a_groups_plain_chat_is_other(tg) -> None:
    assert await tg.conversation_info(f"tg-{_GROUP}") == ConversationInfo(
        title=None, link=None, kind="other"
    )


async def test_rest_conversation_info() -> None:
    rest = RestApiInterface()
    assert await rest.conversation_info("rest-t1") == ConversationInfo(
        title=None, link=None, kind="other"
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


def _album_item(message_id: int) -> MagicMock:
    photo = MagicMock()
    tg_file = MagicMock()
    tg_file.download_as_bytearray = AsyncMock(return_value=bytearray(b"jpg"))
    photo.get_file = AsyncMock(return_value=tg_file)
    msg = MagicMock()
    for attr in ("voice", "audio", "video", "video_note", "animation", "sticker", "document"):
        setattr(msg, attr, None)
    msg.photo = [photo]
    msg.location = None
    msg.text = None
    msg.caption = None
    msg.forward_origin = None
    msg.reply_to_message = None
    msg.media_group_id = "g1"
    msg.message_thread_id = None
    msg.message_id = message_id
    update = MagicMock()
    update.message = msg
    update.edited_message = None
    update.effective_chat.id = 111
    update.effective_user.id = 111
    return update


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


async def _title() -> str | None:
    row = await conversations.get(_TOPIC_CONTEXT)
    return row.title if row is not None else None


async def _title_writes(tg: TelegramInterface) -> None:
    await asyncio.gather(*tg._title_writes)


async def _delivered(conversation_id: str) -> list[tuple[str, list[str]]]:
    return [
        (r["context_id"], r["message_ids"])
        for r in await transcript_records(conversation_id)
        if r["event"] == "delivered"
    ]
