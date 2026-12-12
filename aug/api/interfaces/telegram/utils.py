"""Shared helpers for Telegram bot handlers."""

import re
from collections.abc import Callable
from functools import wraps

from telegram import Update
from telegram.ext import ContextTypes

from aug.config import get_settings
from aug.storage import conversations

# Matches a non-topic thread ID: tg-{chat_id}-{session}.
_CHAT_THREAD_RE = re.compile(r"^tg-(-?\d+)-(\d+)$")
# Matches a forum-topic conversation key: tg-{chat_id}-topic-{topic_id}.
_TOPIC_CONVERSATION_RE = re.compile(r"^tg-(-?\d+)-topic-(\d+)$")
# Matches a plain-chat conversation key: tg-{chat_id}.
_CHAT_CONVERSATION_RE = re.compile(r"^tg-(-?\d+)$")


def is_allowed(user_id: int) -> bool:
    """Whether *user_id* may use the bot.  An empty allow-list lets nobody in."""
    return user_id in get_settings().allowed_chat_ids


def restricted(handler: Callable) -> Callable:
    """Decorator: silently drop updates from users not on the allow-list.

    Apply to every command/callback handler so auth is enforced at the boundary
    and cannot be accidentally omitted from a new handler.
    """

    @wraps(handler)
    async def wrapper(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if update.effective_user and is_allowed(update.effective_user.id):
            return await handler(self, update, context)

    return wrapper


def escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


async def get_context_id(chat_id: int, topic_id: int | None) -> str:
    """The thread a Telegram chat (or one of its forum topics) is talking in now.

    A topic's thread never changes. A plain chat's ends in its session counter, which
    /clear bumps (``conversations.bump_session``): 0 until the first /clear.
    """
    if topic_id is not None:
        return f"tg-{chat_id}-topic-{topic_id}"
    conversation = await conversations.get(chat_conversation_id(chat_id))
    session = conversation.session if conversation is not None else 0
    return f"tg-{chat_id}-{session}"


def chat_conversation_id(chat_id: int) -> str:
    """The conversation of a plain chat (a DM, or a group outside its topics)."""
    return f"tg-{chat_id}"


def get_conversation_id(context_id: str) -> str:
    """Return the conversation a Telegram *context_id* belongs to.

    A forum topic is its own conversation, so its thread ID is already the key.
    A plain chat gets a fresh thread ID on every /clear (the trailing session
    counter), so the counter is stripped to keep per-chat settings across resets.
    """
    m = _CHAT_THREAD_RE.match(context_id)
    return f"tg-{m.group(1)}" if m else context_id


def get_parent_conversation_id(conversation_id: str) -> str | None:
    """Return the group conversation a forum-topic conversation inherits from.

    A topic nobody has run /version in yet uses its group's selection, so topics that
    predate per-topic settings keep working — including scheduled pushes, which have no
    user present to be told to pick one.  Returns None for keys that have no parent.
    """
    m = _TOPIC_CONVERSATION_RE.match(conversation_id)
    return f"tg-{m.group(1)}" if m else None


def parse_chat_conversation(conversation_id: str) -> int | None:
    """Return the chat_id of a plain-chat conversation key, or None if it isn't one.

    Inverse of get_conversation_id for the non-topic case; keep the two together so the
    key format is defined in exactly one place.
    """
    m = _CHAT_CONVERSATION_RE.match(conversation_id)
    return int(m.group(1)) if m else None


def parse_topic_conversation(conversation_id: str) -> tuple[int, int] | None:
    """Return ``(chat_id, topic_id)`` of a forum-topic conversation key, or None if it
    isn't one."""
    m = _TOPIC_CONVERSATION_RE.match(conversation_id)
    return (int(m.group(1)), int(m.group(2))) if m else None
