"""Tests for Telegram forum topic thread routing, /clear and /version, over a real
(SQLite) database: the conversations table holds the selections and session counters."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aug.api.interfaces.telegram.utils import get_context_id, get_conversation_id
from aug.core.registry import NEW_CONVERSATION_PROFILE, list_agents
from aug.storage import conversations

pytestmark = pytest.mark.usefixtures("db")


def _make_update(chat_id: int, topic_id: int | None) -> MagicMock:
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.message.message_thread_id = topic_id
    update.message.reply_text = AsyncMock()
    return update


@pytest.fixture(autouse=True)
def allow_all_chats():
    """Bypass TELEGRAM_ALLOWED_CHAT_IDS so handlers run in tests."""
    with patch("aug.api.interfaces.telegram.utils.is_allowed", return_value=True):
        yield


async def test_named_topic_produces_topic_thread_id():
    context_id = await get_context_id(chat_id=123, topic_id=42)
    assert context_id == "tg-123-topic-42"


async def test_same_topic_different_chats_are_isolated():
    assert await get_context_id(chat_id=111, topic_id=1) != await get_context_id(
        chat_id=222, topic_id=1
    )


async def test_different_topics_same_chat_are_isolated():
    assert await get_context_id(chat_id=123, topic_id=1) != await get_context_id(
        chat_id=123, topic_id=2
    )


async def test_no_topic_falls_back_to_session_based():
    assert await get_context_id(chat_id=123, topic_id=None) == "tg-123-0"


async def test_no_topic_reflects_non_zero_session():
    for _ in range(5):
        await conversations.bump_session("tg-123", "telegram")
    assert await get_context_id(chat_id=123, topic_id=None) == "tg-123-5"


async def test_a_selection_alone_leaves_the_session_at_zero():
    await conversations.set_agent("tg-123", "telegram", "v13_kimi")
    assert await get_context_id(chat_id=123, topic_id=None) == "tg-123-0"


# ---------------------------------------------------------------------------
# /clear command behaviour
# ---------------------------------------------------------------------------


@pytest.fixture()
def telegram_interface():
    from aug.api.interfaces.telegram.interface import TelegramInterface

    return TelegramInterface()


async def test_clear_in_named_topic_replies_with_explanation(telegram_interface):
    update = _make_update(chat_id=123, topic_id=7)

    await telegram_interface._handle_clear(update, MagicMock())

    reply_text = update.message.reply_text.call_args[0][0]
    assert "topic" in reply_text.lower()
    # Nothing written: neither the topic nor its group got a row.
    assert await conversations.get_many(["tg-123-topic-7", "tg-123"]) == {}


async def test_clear_outside_topic_increments_session(telegram_interface):
    await conversations.bump_session("tg-123", "telegram")
    await conversations.bump_session("tg-123", "telegram")
    update = _make_update(chat_id=123, topic_id=None)

    await telegram_interface._handle_clear(update, MagicMock())

    row = await conversations.get("tg-123")
    assert row is not None
    assert (row.session, row.interface) == (3, "telegram")
    # The next turn runs in the new session's thread.
    assert await get_context_id(chat_id=123, topic_id=None) == "tg-123-3"


async def test_first_clear_of_a_chat_starts_session_one(telegram_interface):
    await telegram_interface._handle_clear(_make_update(chat_id=-100, topic_id=None), MagicMock())

    assert await get_context_id(chat_id=-100, topic_id=None) == "tg--100-1"
    assert await get_context_id(chat_id=-100, topic_id=7) == "tg--100-topic-7"


# ---------------------------------------------------------------------------
# Per-conversation agent version (/version)
# ---------------------------------------------------------------------------


def test_conversation_id_strips_session_from_chat_thread():
    assert get_conversation_id("tg-123-5") == "tg-123"


def test_conversation_id_keeps_topic_thread_intact():
    assert get_conversation_id("tg-123-topic-42") == "tg-123-topic-42"


def test_conversation_id_handles_negative_chat_ids():
    assert get_conversation_id("tg--1003820312204-0") == "tg--1003820312204"


def test_conversation_survives_clear(telegram_interface):
    """A new session (thread ID) must keep the version the user picked."""
    assert telegram_interface.conversation_id("tg-123-0") == telegram_interface.conversation_id(
        "tg-123-9"
    )


def _make_callback_update(chat_id: int, topic_id: int | None, agent: str) -> MagicMock:
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.effective_message.message_thread_id = topic_id
    update.callback_query.data = f"version:{agent}"
    update.callback_query.answer = AsyncMock()
    update.callback_query.edit_message_text = AsyncMock()
    return update


async def test_version_selection_is_scoped_to_one_topic(telegram_interface):
    """Selecting a version in a forum topic must not change its sibling topics."""
    agent = next(a for a in list_agents() if a not in ("fake", NEW_CONVERSATION_PROFILE))

    await telegram_interface._handle_version_callback(
        _make_callback_update(chat_id=-100, topic_id=7, agent=agent), MagicMock()
    )

    assert await telegram_interface.get_agent_version("tg--100-topic-7") == agent
    assert await telegram_interface.get_agent_version("tg--100-topic-8") == NEW_CONVERSATION_PROFILE
    assert await telegram_interface.get_agent_version("tg--100-0") == NEW_CONVERSATION_PROFILE
    row = await conversations.get("tg--100-topic-7")
    assert row is not None
    assert (row.interface, row.agent_version, row.session) == ("telegram", agent, 0)


async def test_a_new_chat_runs_on_the_new_conversation_profile(telegram_interface):
    """A chat nobody has picked a version for, outside any group, starts on Claude Code."""
    assert await telegram_interface.get_agent_version("tg-555-0") == "v15_claude_code"
    assert NEW_CONVERSATION_PROFILE in list_agents()


async def test_no_selection_falls_back(telegram_interface):
    """A row without a selection (a /clear made it, or the selection was cleared)
    counts as none: the topic falls back to its group, the chat to the default."""
    await conversations.set_agent("tg--100", "telegram", "v13_kimi")
    await conversations.set_agent("tg--100-topic-7", "telegram", None)
    await conversations.bump_session("tg-555", "telegram")

    assert await telegram_interface.get_agent_version("tg--100-topic-7") == "v13_kimi"
    assert await telegram_interface.get_agent_version("tg-555-1") == NEW_CONVERSATION_PROFILE


async def test_version_selection_persists_across_clear(telegram_interface):
    """A version picked in a DM stays selected after /clear rotates the thread ID."""
    agent = next(a for a in list_agents() if a != "fake")

    await telegram_interface._handle_version_callback(
        _make_callback_update(chat_id=123, topic_id=None, agent=agent), MagicMock()
    )
    await telegram_interface._handle_clear(_make_update(chat_id=123, topic_id=None), MagicMock())

    context_id = await get_context_id(chat_id=123, topic_id=None)
    assert context_id == "tg-123-1"
    assert await telegram_interface.get_agent_version(context_id) == agent


async def test_version_end_to_end_through_the_database(telegram_interface, tmp_path):
    """Full path with no storage mocking: pick in one topic, read back in both.

    Drives the real callback handler and the real receive_message against a real
    database, so the whole chain — handler, conversation key, row round-trip, agent
    resolution — is exercised as it runs in production; settings.json is not involved.
    """
    agents = [a for a in list_agents() if a != "fake"]
    agent_a, agent_b = agents[0], agents[1]

    def _message_update(chat_id: int, topic_id: int | None) -> MagicMock:
        update = MagicMock()
        update.effective_chat.id = chat_id
        update.effective_user.id = 1
        update.message.message_thread_id = topic_id
        update.message.voice = None
        update.message.photo = []
        update.message.audio = None
        update.message.video = None
        update.message.video_note = None
        update.message.animation = None
        update.message.sticker = None
        update.message.document = None
        update.message.location = None
        update.message.text = "hi"
        update.message.caption = None
        update.message.forward_origin = None
        return update

    with (
        patch("aug.utils.data.DATA_DIR", tmp_path),
        patch("aug.api.interfaces.telegram.interface.is_allowed", return_value=True),
    ):
        # Pick agent_a in topic 7, agent_b in topic 8 — same group chat.
        await telegram_interface._handle_version_callback(
            _make_callback_update(chat_id=-100, topic_id=7, agent=agent_a), MagicMock()
        )
        await telegram_interface._handle_version_callback(
            _make_callback_update(chat_id=-100, topic_id=8, agent=agent_b), MagicMock()
        )

        # Both selections must survive the database round-trip, independently.
        incoming_7 = await telegram_interface.receive_message(_message_update(-100, 7))
        incoming_8 = await telegram_interface.receive_message(_message_update(-100, 8))

        assert incoming_7.agent_version == agent_a
        assert incoming_8.agent_version == agent_b
        assert agent_a != agent_b  # guards against a vacuous pass

    rows = await conversations.get_many(["tg--100-topic-7", "tg--100-topic-8"])
    assert rows["tg--100-topic-7"].agent_version == agent_a
    assert rows["tg--100-topic-8"].agent_version == agent_b
    assert not (tmp_path / "settings.json").exists()


async def test_version_callback_refuses_inaccessible_message(telegram_interface):
    """A button pressed on a message the bot can no longer access (~48h old).

    Built from real python-telegram-bot objects, not MagicMocks: an InaccessibleMessage
    carries no message_thread_id, so the topic is genuinely unknown. The handler must
    refuse rather than guess — guessing writes the selection to the wrong conversation,
    which is the exact leak this feature exists to prevent. edit_message_text is left
    unpatched on purpose: it raises TypeError on an inaccessible message, so if the
    handler still tries to edit, this test fails.
    """
    from telegram import CallbackQuery, Chat, InaccessibleMessage, Update, User

    agent = next(a for a in list_agents() if a != "fake")
    chat = Chat(id=-100, type=Chat.SUPERGROUP)
    query = CallbackQuery(
        id="q1",
        from_user=User(id=1, first_name="V", is_bot=False),
        chat_instance="ci",
        data=f"version:{agent}",
        message=InaccessibleMessage(chat=chat, message_id=5),
    )
    update = Update(update_id=1, callback_query=query)

    with patch.object(CallbackQuery, "answer", new_callable=AsyncMock) as mock_answer:
        await telegram_interface._handle_version_callback(update, MagicMock())

    # Exactly once: Telegram rejects a second answer for the same callback query, so a
    # double-answer would raise in production and swallow the alert.
    mock_answer.assert_awaited_once()
    assert mock_answer.await_args.kwargs.get("show_alert") is True
    assert await conversations.list_ids("telegram") == []  # nothing guessed, nothing written


# ---------------------------------------------------------------------------
# Topic inherits its group's version until one is picked in the topic
# ---------------------------------------------------------------------------


async def test_topic_inherits_group_version(telegram_interface):
    """A topic with no selection of its own uses the group's."""
    await conversations.set_agent("tg--100", "telegram", "v13_kimi")
    assert await telegram_interface.get_agent_version("tg--100-topic-7") == "v13_kimi"


async def test_topic_own_version_wins_over_group(telegram_interface):
    await conversations.set_agent("tg--100", "telegram", "v13_kimi")
    await conversations.set_agent("tg--100-topic-7", "telegram", "v13_glm")

    assert await telegram_interface.get_agent_version("tg--100-topic-7") == "v13_glm"
    assert await telegram_interface.get_agent_version("tg--100-topic-8") == "v13_kimi"


async def test_setting_a_topic_version_does_not_touch_the_group(telegram_interface):
    await conversations.set_agent("tg--100", "telegram", "v13_kimi")

    await telegram_interface.set_agent_version("tg--100-topic-7", "v13_glm")

    rows = await conversations.get_many(["tg--100", "tg--100-topic-7"])
    assert rows["tg--100"].agent_version == "v13_kimi"
    assert rows["tg--100-topic-7"].agent_version == "v13_glm"


def test_chat_conversation_has_no_parent(telegram_interface):
    """Only topics inherit — a plain chat must not fall back to anything."""
    assert telegram_interface.parent_conversation_id("tg--100") is None
    assert telegram_interface.parent_conversation_id("tg-123") is None
    assert telegram_interface.parent_conversation_id("tg--100-topic-7") == "tg--100"
