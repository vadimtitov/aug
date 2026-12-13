"""new_chat and send_to_chat: where a chat is created, the delivery (a visible message,
then an unattended turn under the target's run lock), and every refusal."""

import asyncio
import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from telegram import (
    ChatMemberAdministrator,
    ChatMemberLeft,
    ChatMemberMember,
    ChatMemberRestricted,
    ChatPermissions,
    User,
)
from telegram.error import BadRequest, Forbidden

from aug.api.interfaces.base import BaseInterface, ChatSpace, ConversationInfo, IncomingMessage
from aug.api.interfaces.rest import RestApiInterface
from aug.api.interfaces.telegram.interface import TelegramInterface
from aug.core import cross_chat as cross_chat_module
from aug.core.cross_chat import CrossChat, NewChat, SentToChat
from aug.core.harness import (
    Address,
    HarnessError,
    HarnessEvent,
    TextDelta,
    TurnContext,
    TurnEnded,
)
from aug.core.harness.tool_context import ToolContext
from aug.core.prompts import (
    CHAT_RELAY_TURN_FAILED,
    CHAT_RELAY_UNATTENDED,
    CHAT_SEND_CANNOT_POST,
    CHAT_SEND_CURRENT,
    CHAT_SEND_EMPTY_TEXT,
    CHAT_SEND_UNKNOWN,
    NEW_CHAT_EMPTY_TITLE,
    NEW_CHAT_NO_SPACE,
)
from aug.core.run import run_registry
from aug.core.tools import chats as chat_tools
from aug.storage import conversations, events
from tests.harness_fakes import ScriptedHarness

pytestmark = pytest.mark.usefixtures("db")

_SOURCE = "fake-source"
_TARGET = "fake-target"
_GROUP_SPACE = "fake-group"


class _Iface(BaseInterface[None]):
    """A platform where a conversation's thread is ``<conversation>/now`` and a chat
    created in a space is ``<space>/topic-<n>``."""

    name = "fake"
    can_post = True

    def __init__(
        self,
        spaces: list[ChatSpace] | None = None,
        direct: set[str] | None = None,
        fail_post: Exception | None = None,
    ) -> None:
        super().__init__()
        self.spaces = spaces or []
        self.direct = direct or set()
        self.fail_post = fail_post
        self.titles: dict[str, str] = {}
        self.posted: list[tuple[str, str]] = []  # (context_id, text), proactive and replies
        self.created: list[tuple[str, str]] = []  # (space_id, title)

    async def receive_message(self, context: None) -> IncomingMessage | None:
        return None

    async def resolve_context(self, context_id: str, **_) -> str:
        return context_id

    def conversation_id(self, context_id: str) -> str:
        return context_id.removesuffix("/now")

    def parent_conversation_id(self, conversation_id: str) -> str | None:
        return conversation_id.split("/topic-")[0] if "/topic-" in conversation_id else None

    async def current_context_id(self, conversation_id: str) -> str:
        return f"{conversation_id}/now"

    async def conversation_info(self, conversation_id: str) -> ConversationInfo:
        return ConversationInfo(
            title=self.titles.get(conversation_id),
            link=f"https://chat.example/{conversation_id}",
            direct=conversation_id in self.direct,
        )

    async def send_proactive(self, context_id: str, text: str) -> None:
        if self.fail_post is not None:
            raise self.fail_post
        self.posted.append((context_id, text))

    async def announcement_threads(self) -> list[str]:
        return []

    async def send_proactive_stream(
        self, context_id: str, stream: AsyncIterator[HarnessEvent]
    ) -> None:
        text = "".join([e.text async for e in stream if isinstance(e, TextDelta)])
        self.posted.append((context_id, text))

    async def chat_spaces(self, conversation_id: str) -> list[ChatSpace]:
        return self.spaces

    async def create_chat(self, space_id: str, title: str) -> str:
        self.created.append((space_id, title))
        return f"{space_id}/topic-{len(self.created)}"


def _space(id: str, *, private: bool = False, can_create: bool = True) -> ChatSpace:
    return ChatSpace(id=id, title=f"title of {id}", private=private, can_create=can_create)


_SOURCE_ADDRESS = Address(interface="fake", conversation_id=_SOURCE)
_TURN = TurnContext(_SOURCE_ADDRESS, True)


async def _settle(cross: CrossChat) -> None:
    """Wait for the turns *cross* started to finish."""
    await asyncio.gather(*cross._turns, return_exceptions=True)


async def _drain(context_id: str, stream: AsyncIterator[HarnessEvent]) -> None:
    async for _ in stream:
        pass


@pytest.fixture(autouse=True)
def _clean_run_registry():
    run_registry.clear()
    yield
    run_registry.clear()


@pytest.fixture()
def harness():
    harness = ScriptedHarness([TextDelta(text="on it"), TurnEnded()])
    with patch.object(cross_chat_module, "get_harness", return_value=harness):
        yield harness


async def _known(conversation_id: str, interface: str = "fake") -> None:
    await conversations.set_title(conversation_id, interface, f"title of {conversation_id}")


# ---------------------------------------------------------------------------
# send_to_chat
# ---------------------------------------------------------------------------


async def test_send_posts_the_text_then_runs_the_target_agent_unattended(harness) -> None:
    iface = _Iface()
    iface.titles[_SOURCE] = "Trip plans"
    await _known(_TARGET)
    cross = CrossChat({"fake": iface})

    result = await cross.send(_TURN, _TARGET, "book the hotel")
    await _settle(cross)

    assert result == SentToChat(
        chat_id=_TARGET, url=f"https://chat.example/{_TARGET}", queued=False
    )
    assert iface.posted == [
        (f"{_TARGET}/now", "📨 From «Trip plans»: book the hotel"),
        (f"{_TARGET}/now", "on it"),
    ]
    [(message, context_id, turn)] = harness.turns
    assert context_id == f"{_TARGET}/now"
    assert turn.attended is False
    assert turn.reply_to.conversation_id == _TARGET
    assert message.sender.user_id == ""
    assert message.text == (
        "[Message from the agent in chat «Trip plans» (chat_id fake-source), not from the "
        "user]\nbook the hotel"
    )


async def test_a_source_without_title_is_named_by_its_chat_id(harness) -> None:
    iface = _Iface()
    await _known(_TARGET)
    cross = CrossChat({"fake": iface})

    await cross.send(_TURN, _TARGET, "hi")
    await _settle(cross)

    assert iface.posted[0] == (f"{_TARGET}/now", f"📨 From «{_SOURCE}»: hi")


async def test_send_without_a_link_after_delivery_still_succeeds(harness) -> None:
    iface = _Iface()
    await _known(_TARGET)
    cross = CrossChat({"fake": iface})
    info = iface.conversation_info

    async def no_target_link(conversation_id: str) -> ConversationInfo:
        if conversation_id == _TARGET:
            raise OSError("database is down")
        return await info(conversation_id)

    with patch.object(iface, "conversation_info", new=no_target_link):
        result = await cross.send(_TURN, _TARGET, "book the hotel")
        await _settle(cross)

    assert result == SentToChat(chat_id=_TARGET, url=None, queued=False)
    assert iface.posted[0] == (f"{_TARGET}/now", f"📨 From «{_SOURCE}»: book the hotel")
    assert len(harness.turns) == 1  # the target's turn still ran


async def test_sending_to_the_current_chat_is_refused(harness) -> None:
    iface = _Iface()
    await _known(_SOURCE)

    result = await CrossChat({"fake": iface}).send(_TURN, _SOURCE, "hi")

    assert result == CHAT_SEND_CURRENT.format(chat_id=_SOURCE)
    assert iface.posted == [] and harness.turns == []


async def test_an_unknown_chat_is_refused(harness) -> None:
    iface = _Iface()

    result = await CrossChat({"fake": iface}).send(_TURN, "fake-nowhere", "hi")

    assert result == CHAT_SEND_UNKNOWN.format(chat_id="fake-nowhere")
    assert iface.posted == []


async def test_a_chat_with_events_but_no_row_is_delivered_to(harness) -> None:
    """An older chat: its events name its interface, it has no conversations row."""
    iface = _Iface()
    await events.append(_TARGET, f"{_TARGET}/now", "turn_started", {"interface": "fake"})
    await events.append(_TARGET, f"{_TARGET}/now", "turn_ended", {"text": "ok"})
    cross = CrossChat({"fake": iface})

    result = await cross.send(_TURN, _TARGET, "hi")
    await _settle(cross)

    assert isinstance(result, SentToChat)
    assert iface.posted[0][0] == f"{_TARGET}/now" and len(harness.turns) == 1


@pytest.mark.parametrize("text", ["", "  \n"])
async def test_empty_text_is_refused(harness, text) -> None:
    await _known(_TARGET)

    result = await CrossChat({"fake": _Iface()}).send(_TURN, _TARGET, text)

    assert result == CHAT_SEND_EMPTY_TEXT


@pytest.mark.parametrize("interface", ["rest_api", "other"])
async def test_a_chat_whose_interface_cannot_post_or_is_not_running_is_refused(
    harness, interface
) -> None:
    await _known("chat-1", interface=interface)
    cross = CrossChat({"fake": _Iface(), "rest_api": RestApiInterface()})

    result = await cross.send(_TURN, "chat-1", "hi")

    assert result == CHAT_SEND_CANNOT_POST.format(chat_id="chat-1", interface=interface)
    assert harness.turns == []


async def test_a_failed_post_is_the_error_and_starts_no_turn(harness) -> None:
    iface = _Iface(fail_post=BadRequest("Message thread not found"))
    await _known(_TARGET)
    cross = CrossChat({"fake": iface})

    result = await cross.send(_TURN, _TARGET, "hi")
    await _settle(cross)

    assert result == (f"Sending to chat {_TARGET!r} failed: BadRequest: Message thread not found")
    assert harness.turns == []


async def test_a_running_turn_queues_ours_until_its_lock_is_released(harness) -> None:
    iface = _Iface()
    await _known(_TARGET)
    cross = CrossChat({"fake": iface})
    lock = run_registry.run_lock(f"{_TARGET}/now")

    await lock.acquire()
    result = await cross.send(_TURN, _TARGET, "hi")
    for _ in range(5):
        await asyncio.sleep(0)
    assert isinstance(result, SentToChat) and result.queued is True
    assert harness.turns == []  # waits; the running turn is not interrupted

    lock.release()
    await asyncio.wait_for(_settle(cross), 1)
    assert len(harness.turns) == 1
    assert iface.posted[-1] == (f"{_TARGET}/now", "on it")


async def test_queued_is_read_before_the_lookups_that_follow(harness) -> None:
    """The running turn ends while the source's title is looked up: queued still says
    it was running when the tool was called."""
    iface = _Iface()
    await _known(_TARGET)
    cross = CrossChat({"fake": iface})
    lock = run_registry.run_lock(f"{_TARGET}/now")
    info = iface.conversation_info

    async def release_on_source_lookup(conversation_id: str) -> ConversationInfo:
        if conversation_id == _SOURCE and lock.locked():
            lock.release()
        return await info(conversation_id)

    await lock.acquire()
    with patch.object(iface, "conversation_info", new=release_on_source_lookup):
        result = await cross.send(_TURN, _TARGET, "hi")
    await asyncio.wait_for(_settle(cross), 1)

    assert not lock.locked()
    assert isinstance(result, SentToChat) and result.queued is True


async def test_stop_is_bounded_when_a_turn_is_slow_to_cancel(harness) -> None:
    iface = _Iface()
    await _known(_TARGET)
    cross = CrossChat({"fake": iface})
    started = asyncio.Event()

    async def slow_to_cancel(*args, **kwargs) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(30)  # cleanup that outlasts shutdown's bound

    with (
        patch.object(cross_chat_module, "run_push_turn", new=slow_to_cancel),
        patch.object(cross_chat_module, "_STOP_SECONDS", 0.05),
    ):
        await cross.send(_TURN, _TARGET, "hi")
        await started.wait()
        await asyncio.wait_for(cross.stop(), 1)

    [task] = cross._turns
    assert not task.done()  # stop() returned anyway
    task.cancel()
    await _settle(cross)


async def test_a_delivery_that_ends_after_stop_starts_no_turn(harness) -> None:
    """Shutdown while the visible message is being sent: its turn is not started."""
    iface = _Iface()
    await _known(_TARGET)
    cross = CrossChat({"fake": iface})
    posting, release = asyncio.Event(), asyncio.Event()

    async def blocked_post(context_id: str, text: str) -> None:
        posting.set()
        await release.wait()

    with patch.object(iface, "send_proactive", new=blocked_post):
        send = asyncio.create_task(cross.send(_TURN, _TARGET, "hi"))
        await posting.wait()
        await cross.stop()
        release.set()
        result = await send

    assert isinstance(result, SentToChat)
    assert cross._turns == set() and harness.turns == []


async def test_a_failed_turn_leaves_a_note_in_the_target(harness) -> None:
    harness.events = [TurnEnded(error=HarnessError(kind="unavailable"))]
    iface = _Iface()
    iface.titles[_SOURCE] = "Trip plans"
    await _known(_TARGET)
    cross = CrossChat({"fake": iface})

    result = await cross.send(_TURN, _TARGET, "hi")
    await _settle(cross)

    assert isinstance(result, SentToChat)
    assert iface.posted[-1] == (
        f"{_TARGET}/now",
        CHAT_RELAY_TURN_FAILED.format(source="Trip plans"),
    )


# ---------------------------------------------------------------------------
# new_chat: where it goes
# ---------------------------------------------------------------------------


async def test_a_chat_in_a_space_creates_there(harness) -> None:
    """A topic of a group the bot can create chats in."""
    topic = f"{_GROUP_SPACE}/topic-9"
    iface = _Iface(spaces=[_space(_GROUP_SPACE)])

    result = await CrossChat({"fake": iface}).create(
        TurnContext(Address(interface="fake", conversation_id=topic), True), "Hotels", None
    )

    assert result == NewChat(
        chat_id=f"{_GROUP_SPACE}/topic-1", url=f"https://chat.example/{_GROUP_SPACE}/topic-1"
    )
    assert iface.created == [(_GROUP_SPACE, "Hotels")]
    assert iface.posted == [] and harness.turns == []  # no text: an empty chat


async def test_a_space_own_chat_creates_there(harness) -> None:
    iface = _Iface(spaces=[_space(_GROUP_SPACE)])

    await CrossChat({"fake": iface}).create(
        TurnContext(Address(interface="fake", conversation_id=_GROUP_SPACE), True), "Hotels", None
    )

    assert iface.created == [(_GROUP_SPACE, "Hotels")]


async def test_a_direct_chat_creates_in_its_one_private_space(harness) -> None:
    iface = _Iface(
        spaces=[
            _space("fake-shared"),
            _space("fake-private", private=True),
            _space("fake-readonly", private=True, can_create=False),
        ],
        direct={_SOURCE},
    )

    result = await CrossChat({"fake": iface}).create(_TURN, "Hotels", None)

    assert isinstance(result, NewChat)
    assert iface.created == [("fake-private", "Hotels")]


async def test_several_private_spaces_are_listed_not_picked(harness) -> None:
    iface = _Iface(
        spaces=[_space("fake-a", private=True), _space("fake-b", private=True)],
        direct={_SOURCE},
    )

    result = await CrossChat({"fake": iface}).create(_TURN, "Hotels", None)

    assert isinstance(result, str)
    assert "- title of fake-a (fake-a)" in result and "- title of fake-b (fake-b)" in result
    assert iface.created == []


async def test_no_private_space_is_an_error(harness) -> None:
    iface = _Iface(spaces=[_space("fake-shared")], direct={_SOURCE})

    result = await CrossChat({"fake": iface}).create(_TURN, "Hotels", None)

    assert result == NEW_CHAT_NO_SPACE
    assert iface.created == []


async def test_a_group_chat_outside_any_space_is_an_error(harness) -> None:
    """Not direct, and its own space (if any) does not let the bot create chats."""
    iface = _Iface(spaces=[_space(_SOURCE, can_create=False), _space("fake-p", private=True)])

    result = await CrossChat({"fake": iface}).create(_TURN, "Hotels", None)

    assert result == NEW_CHAT_NO_SPACE
    assert iface.created == []


async def test_a_platform_that_cannot_post_creates_nothing(harness) -> None:
    result = await CrossChat({"rest_api": RestApiInterface()}).create(
        TurnContext(Address(interface="rest_api", conversation_id="rest-1"), True), "Hotels", None
    )

    assert result == NEW_CHAT_NO_SPACE


@pytest.mark.parametrize("title", ["", "   "])
async def test_an_empty_title_is_refused(harness, title) -> None:
    iface = _Iface(spaces=[_space(_SOURCE)])

    result = await CrossChat({"fake": iface}).create(_TURN, title, "hi")

    assert result == NEW_CHAT_EMPTY_TITLE
    assert iface.created == []


async def test_new_chat_with_text_delivers_it(harness) -> None:
    iface = _Iface(spaces=[_space(_SOURCE)])
    iface.titles[_SOURCE] = "Trip plans"
    cross = CrossChat({"fake": iface})

    result = await cross.create(_TURN, "Hotels", "brief: compare three hotels")
    await _settle(cross)

    new = f"{_SOURCE}/topic-1"
    assert result == NewChat(chat_id=new, url=f"https://chat.example/{new}")
    assert iface.posted == [
        (f"{new}/now", "📨 From «Trip plans»: brief: compare three hotels"),
        (f"{new}/now", "on it"),
    ]
    assert harness.turns[0][1] == f"{new}/now"


async def test_new_chat_whose_text_fails_returns_the_chat_with_an_error(harness) -> None:
    iface = _Iface(spaces=[_space(_SOURCE)], fail_post=Forbidden("not enough rights"))
    cross = CrossChat({"fake": iface})

    result = await cross.create(_TURN, "Hotels", "brief")
    await _settle(cross)

    assert isinstance(result, NewChat)
    assert result.chat_id == f"{_SOURCE}/topic-1"
    assert result.error is not None and "Forbidden: not enough rights" in result.error
    assert "send_to_chat" in result.error
    assert harness.turns == []


async def test_a_failed_creation_is_the_error(harness) -> None:
    iface = _Iface(spaces=[_space(_SOURCE)])
    iface.create_chat = AsyncMock(side_effect=BadRequest("Not enough rights to create a topic"))

    result = await CrossChat({"fake": iface}).create(_TURN, "Hotels", "brief")

    assert result == "Creating the chat failed: BadRequest: Not enough rights to create a topic"


# ---------------------------------------------------------------------------
# The tools
# ---------------------------------------------------------------------------


async def test_the_tools_answer_json_for_the_current_chat(harness) -> None:
    iface = _Iface(spaces=[_space(_SOURCE)])
    cross = CrossChat({"fake": iface})
    await _known(_TARGET)
    ctx = ToolContext(context_id=f"{_SOURCE}/now", turn=TurnContext(_SOURCE_ADDRESS, True))
    app = SimpleNamespace(state=SimpleNamespace(cross_chat=cross))

    with patch.object(chat_tools, "get_app", return_value=app):
        sent = await chat_tools.send_to_chat.ainvoke(
            {"chat_id": _TARGET, "text": "hi"}, config=ctx.runnable_config()
        )
        created = await chat_tools.new_chat.ainvoke({"title": "Hotels"}, ctx.runnable_config())
    await _settle(cross)

    assert json.loads(sent) == {
        "chat_id": _TARGET,
        "url": f"https://chat.example/{_TARGET}",
        "queued": False,
    }
    assert json.loads(created)["chat_id"] == f"{_SOURCE}/topic-1"
    assert json.loads(created)["error"] is None


async def test_an_unattended_turn_can_neither_send_nor_create(harness) -> None:
    """A relay recipient's turn (unattended) cannot start another relay: no loops."""
    iface = _Iface(spaces=[_space(_TARGET)])
    cross = CrossChat({"fake": iface})
    await _known(_SOURCE)
    target = Address(interface="fake", conversation_id=_TARGET)
    ctx = ToolContext(context_id=f"{_TARGET}/now", turn=TurnContext(target, False))
    app = SimpleNamespace(state=SimpleNamespace(cross_chat=cross))

    with patch.object(chat_tools, "get_app", return_value=app):
        sent = await chat_tools.send_to_chat.ainvoke(
            {"chat_id": _SOURCE, "text": "hi back"}, config=ctx.runnable_config()
        )
        created = await chat_tools.new_chat.ainvoke(
            {"title": "Hotels", "text": "brief"}, ctx.runnable_config()
        )
    await _settle(cross)

    assert sent == CHAT_RELAY_UNATTENDED and created == CHAT_RELAY_UNATTENDED
    assert iface.posted == [] and iface.created == [] and harness.turns == []


# ---------------------------------------------------------------------------
# Telegram: spaces, creating a chat, the current thread
# ---------------------------------------------------------------------------

_USER = 4242
_BOT = 9999
_GROUP = -1001000000001
_OTHER_GROUP = -1001000000002
_GONE_GROUP = -1001000000003
_PLAIN_GROUP = -1001000000004


def _admin(can_manage_topics: bool) -> ChatMemberAdministrator:
    return MagicMock(spec=ChatMemberAdministrator, can_manage_topics=can_manage_topics)


def _bot() -> MagicMock:
    """A bot in four groups: a private forum (the user and the bot), a shared forum
    where it may not manage topics, one it was removed from, and a plain group."""
    chats = {
        _GROUP: SimpleNamespace(is_forum=True, title="Private space"),
        _OTHER_GROUP: SimpleNamespace(is_forum=True, title="Family"),
        _PLAIN_GROUP: SimpleNamespace(is_forum=False, title="Plain"),
    }
    counts = {_GROUP: 2, _OTHER_GROUP: 5}

    async def get_chat(chat_id):
        if chat_id == _GONE_GROUP:
            raise Forbidden("bot was kicked from the supergroup chat")
        return chats[chat_id]

    async def get_chat_member(chat_id, user_id):
        if user_id == _BOT:
            return _admin(can_manage_topics=chat_id == _GROUP)
        if chat_id == _GROUP:
            return ChatMemberMember(user=User(user_id, "u", False))
        return ChatMemberLeft(user=User(user_id, "u", False))

    bot = MagicMock()
    bot.id = _BOT
    bot.get_chat = AsyncMock(side_effect=get_chat)
    bot.get_chat_member = AsyncMock(side_effect=get_chat_member)
    bot.get_chat_member_count = AsyncMock(side_effect=lambda chat_id: counts[chat_id])
    bot.create_forum_topic = AsyncMock(return_value=MagicMock(message_thread_id=77))
    return bot


@pytest.fixture()
async def tg() -> TelegramInterface:
    iface = TelegramInterface()
    iface._bot_app = MagicMock()
    iface._bot_app.bot = _bot()
    for group in (_GROUP, _OTHER_GROUP, _GONE_GROUP):
        await conversations.set_title(f"tg-{group}-topic-1", "telegram", "a topic")
    await conversations.set_agent(f"tg-{_PLAIN_GROUP}", "telegram", "v13_kimi")
    await conversations.set_agent(f"tg-{_USER}", "telegram", "v13_kimi")
    return iface


async def test_telegram_spaces_from_a_dm_are_its_known_forums(tg) -> None:
    spaces = await tg.chat_spaces(f"tg-{_USER}")

    assert sorted(spaces, key=lambda s: s.id) == sorted(
        [
            ChatSpace(id=f"tg-{_GROUP}", title="Private space", private=True, can_create=True),
            ChatSpace(id=f"tg-{_OTHER_GROUP}", title="Family", private=False, can_create=False),
        ],
        key=lambda s: s.id,
    )  # the group the bot left and the plain group are left out


async def test_telegram_spaces_from_a_topic_are_its_group(tg) -> None:
    spaces = await tg.chat_spaces(f"tg-{_OTHER_GROUP}-topic-1")

    assert [s.id for s in spaces] == [f"tg-{_OTHER_GROUP}"]
    tg._bot_app.bot.get_chat_member_count.assert_not_awaited()  # no DM user to be private for


async def test_telegram_dm_creates_in_its_private_forum_and_delivers(tg, harness) -> None:
    tg._bot_app.bot.send_message = AsyncMock()
    cross = CrossChat({"telegram": tg})
    source = TurnContext(
        Address(interface="telegram", conversation_id=f"tg-{_USER}", chat_id=str(_USER)), True
    )

    with patch.object(tg, "send_proactive_stream", new=_drain):
        result = await cross.create(source, "x" * 200, "brief")
        await _settle(cross)

    assert isinstance(result, NewChat) and result.error is None
    assert result.chat_id == f"tg-{_GROUP}-topic-77"
    assert result.url == "https://t.me/c/1000000001/77"
    tg._bot_app.bot.create_forum_topic.assert_awaited_once_with(chat_id=_GROUP, name="x" * 128)
    row = await conversations.get(result.chat_id)  # recorded before create returned
    assert row is not None and row.title == "x" * 128 and row.interface == "telegram"
    sent = tg._bot_app.bot.send_message.await_args.kwargs
    assert sent["chat_id"] == _GROUP and sent["message_thread_id"] == 77
    assert sent["text"] == f"📨 From «tg-{_USER}»: brief"
    assert harness.turns[0][1] == f"tg-{_GROUP}-topic-77"


@pytest.mark.parametrize("first_delivery_fails", [False, True])
async def test_telegram_new_chat_takes_send_to_chat_at_once(
    tg, harness, first_delivery_fails
) -> None:
    fail = Forbidden("not enough rights")
    tg._bot_app.bot.send_message = AsyncMock(side_effect=fail if first_delivery_fails else None)
    cross = CrossChat({"telegram": tg})
    source = TurnContext(
        Address(interface="telegram", conversation_id=f"tg-{_USER}", chat_id=str(_USER)), True
    )

    with patch.object(tg, "send_proactive_stream", new=_drain):
        created = await cross.create(source, "Hotels", "brief")
        assert isinstance(created, NewChat)
        assert (created.error is not None) is first_delivery_fails
        tg._bot_app.bot.send_message = AsyncMock()
        sent = await cross.send(source, created.chat_id, "brief")
        await _settle(cross)

    assert isinstance(sent, SentToChat) and sent.chat_id == f"tg-{_GROUP}-topic-77"


async def test_telegram_new_chat_whose_row_is_not_written_fails(tg, harness) -> None:
    source = TurnContext(Address(interface="telegram", conversation_id=f"tg-{_USER}"), True)
    write = AsyncMock(side_effect=OSError("database is down"))

    with patch.object(conversations, "set_title", new=write):
        result = await CrossChat({"telegram": tg}).create(source, "Hotels", "brief")

    assert result == "Creating the chat failed: OSError: database is down"
    tg._bot_app.bot.create_forum_topic.assert_awaited_once()  # the topic exists
    assert harness.turns == []


async def test_telegram_current_context_follows_clear(tg) -> None:
    assert await tg.current_context_id(f"tg-{_USER}") == f"tg-{_USER}-0"
    await conversations.bump_session(f"tg-{_USER}", "telegram")

    assert await tg.current_context_id(f"tg-{_USER}") == f"tg-{_USER}-1"
    assert await tg.current_context_id(f"tg-{_GROUP}-topic-5") == f"tg-{_GROUP}-topic-5"


def _restricted(*, is_member: bool, can_manage_topics: bool = False) -> ChatMemberRestricted:
    flags = dict.fromkeys(
        (
            "can_change_info",
            "can_invite_users",
            "can_pin_messages",
            "can_send_messages",
            "can_send_polls",
            "can_send_other_messages",
            "can_add_web_page_previews",
            "can_send_audios",
            "can_send_documents",
            "can_send_photos",
            "can_send_videos",
            "can_send_video_notes",
            "can_send_voice_notes",
        ),
        True,
    )
    return ChatMemberRestricted(
        user=User(_USER, "u", False),
        is_member=is_member,
        can_manage_topics=can_manage_topics,
        until_date=None,
        **flags,
    )


@pytest.mark.parametrize(
    ("me", "group_allows", "can_create"),
    [
        (ChatMemberMember(user=User(_BOT, "bot", True)), True, True),
        (ChatMemberMember(user=User(_BOT, "bot", True)), False, False),
        (_restricted(is_member=True, can_manage_topics=True), False, True),
        (_restricted(is_member=True, can_manage_topics=False), True, False),
        (_restricted(is_member=False, can_manage_topics=True), True, False),
    ],
)
async def test_telegram_bot_as_a_member_creates_topics_when_allowed(
    tg, me, group_allows, can_create
) -> None:
    bot = tg._bot_app.bot
    bot.get_chat = AsyncMock(
        return_value=SimpleNamespace(
            is_forum=True,
            title="Family",
            permissions=ChatPermissions(can_manage_topics=group_allows),
        )
    )
    bot.get_chat_member = AsyncMock(return_value=me)

    [space] = await tg.chat_spaces(f"tg-{_OTHER_GROUP}-topic-1")

    assert space.can_create is can_create


async def test_telegram_a_restricted_former_member_does_not_make_a_group_private(tg) -> None:
    bot = tg._bot_app.bot
    member_of = bot.get_chat_member.side_effect

    async def get_chat_member(chat_id, user_id):
        if user_id == _USER:
            return _restricted(is_member=False)
        return await member_of(chat_id, user_id)

    bot.get_chat_member = AsyncMock(side_effect=get_chat_member)

    spaces = {s.id: s for s in await tg.chat_spaces(f"tg-{_USER}")}

    assert spaces[f"tg-{_GROUP}"].private is False


async def test_telegram_a_restricted_current_member_keeps_a_group_private(tg) -> None:
    bot = tg._bot_app.bot
    member_of = bot.get_chat_member.side_effect

    async def get_chat_member(chat_id, user_id):
        if user_id == _USER:
            return _restricted(is_member=True)
        return await member_of(chat_id, user_id)

    bot.get_chat_member = AsyncMock(side_effect=get_chat_member)

    spaces = {s.id: s for s in await tg.chat_spaces(f"tg-{_USER}")}

    assert spaces[f"tg-{_GROUP}"].private is True
