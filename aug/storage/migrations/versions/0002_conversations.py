"""Conversations: one row per conversation, replacing three stores.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-09

Creates ``conversations`` and fills it from what held its data before:

1. ``threads`` rows (REST threads) → ``rest-<thread_id>``, interface ``rest_api``,
   their agent version and both timestamps kept;
2. ``settings.json`` → ``conversations.<id>.agent``, plus the legacy
   ``telegram.chats.<chat_id>.agent`` shape that the settings loader used to fold into
   ``tg-<chat_id>`` — only where ``conversations`` has no entry of that id, as the
   loader did;
3. every other ``telegram.chats.<chat_id>`` entry of ``settings.json``;
4. ``state.json`` → ``telegram.chats.<chat_id>.session`` (Telegram's /clear counter)
   → ``tg-<chat_id>``, merged into the row the steps above made, if any.

Every conversation the files knew of gets a row, with or without a selection: the
``"default"`` agent (and an entry without one, ``{}``) meant "no selection", and is
imported as ``agent_version`` NULL — ``"default"`` is never stored, from any source.
The rows keep the conversations' identities, which the legacy ``resolve_context("default")``
fallback scans (the first Telegram DM). It scanned ``settings.json`` ``conversations`` in
file order, with the legacy entries folded in after them; imported rows get
``created_at`` one microsecond apart in the order above, so the scan (oldest first)
finds the DM it found before.

Earlier sources win: a conversation already imported is never overwritten by a later
one (only step 4 adds its session to an existing row), and a row already in
``conversations`` is left alone. Then ``threads`` is dropped.

A session counter is imported as AUG's old state model read it: lax integer
validation of ``state.json`` (``3``, ``3.0``, ``"3"``, ``" 3 "``, ``"3.00"``,
``"1_0"``, ``true`` …; see ``_session_count``). A value that model rejected (it then
failed to load all of state.json) is skipped with a warning, as is one too large for
the column, which no /clear count reaches.

A row's interface comes from its id: ``tg-`` → ``telegram``, ``rest-`` → ``rest_api``.
Any other id (only a hand edit makes one) is kept, with interface ``unknown`` and a
warning: its selection survives, readable by whatever conversation id matches it.

The files are only read, never written (a failed migration leaves them, and the
database, as they were); they keep their stale keys until AUG next saves them, which
drops them. They are read as plain JSON, not through AUG's settings models, which no
longer know these keys. A missing file or key imports nothing; a blank file imports
nothing either, as AUG's loaders read it as empty, but with a warning naming it; a file
that is not valid JSON fails the migration (and the boot) with its name; an entry of the
wrong shape is skipped with a warning naming it.

The whole migration is one transaction, on SQLite too (``migrations/env.py``).

``downgrade()`` (development only) recreates ``threads`` from every ``rest-`` row
(``"default"`` for one without a selection, as ``threads`` stored it), then drops
``conversations``; it never touches the files.
"""

import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from alembic import op

from aug.utils import data

revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

logger = logging.getLogger("aug.storage.migrations.0002")

_TIMESTAMP = sa.DateTime(timezone=True)
_SETTINGS_FILE = "settings.json"
_STATE_FILE = "state.json"
# The agent value that meant "no selection" in settings.json and in threads.
_NO_SELECTION = "default"
# The session column's range (PostgreSQL ``integer``).
_SESSION_MIN, _SESSION_MAX = -(2**31), 2**31 - 1

# How pydantic-core (2.41, behind the old ``TelegramChatState.session: int``) read a
# string as an integer: trimmed of whitespace (Rust's ``str::trim``, Unicode
# White_Space — unlike Python's ``str.strip()``, not U+001C..U+001F), an optional sign,
# ASCII digits with single underscores between them, optionally ``.`` and zeros only.
_RUST_WHITESPACE = "".join(
    chr(code)
    for code in (
        *range(0x09, 0x0E),
        *(0x20, 0x85, 0xA0, 0x1680),
        *range(0x2000, 0x200B),
        *(0x2028, 0x2029, 0x202F, 0x205F, 0x3000),
    )
)
_LAX_INT = re.compile(r"[+-]?[0-9]+(?:_[0-9]+)*(?:\.0+)?", re.ASCII)
# pydantic-core rejects longer integer strings (int_parsing_size), as Python's int()
# does by default.
_MAX_INT_DIGITS = 4300

_conversations = sa.table(
    "conversations",
    sa.column("conversation_id", sa.Text()),
    sa.column("interface", sa.Text()),
    sa.column("agent_version", sa.Text()),
    sa.column("session", sa.Integer()),
    sa.column("created_at", _TIMESTAMP),
    sa.column("updated_at", _TIMESTAMP),
)
_threads = sa.table(
    "threads",
    sa.column("thread_id", sa.Text()),
    sa.column("agent_version", sa.Text()),
    sa.column("created_at", _TIMESTAMP),
    sa.column("updated_at", _TIMESTAMP),
)


@dataclass
class _Row:
    """A conversation to import; no timestamps: it is stamped at import, in order."""

    conversation_id: str
    agent_version: str | None
    session: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None


def upgrade() -> None:
    # Read both files before changing anything: a malformed one fails here.
    settings = _read_json(_SETTINGS_FILE)
    state = _read_json(_STATE_FILE)

    connection = op.get_bind()
    existing = set(sa.inspect(connection).get_table_names())
    if "conversations" not in existing:
        op.create_table(
            "conversations",
            sa.Column("conversation_id", sa.Text(), nullable=False),
            sa.Column("interface", sa.Text(), nullable=False),
            sa.Column("agent_version", sa.Text(), nullable=True),
            sa.Column("session", sa.Integer(), nullable=False, server_default=sa.text("0")),
            sa.Column("created_at", _TIMESTAMP, nullable=False),
            sa.Column("updated_at", _TIMESTAMP, nullable=False),
            sa.PrimaryKeyConstraint("conversation_id", name="conversations_pkey"),
        )

    # In the order the legacy "default" fallback scanned them (see the docstring).
    rows: dict[str, _Row] = {}
    if "threads" in existing:
        _import_threads(connection, rows)
    _import_settings(settings, rows)
    _import_sessions(state, rows)

    present = set(connection.scalars(sa.select(_conversations.c.conversation_id)))
    new = [row for key, row in rows.items() if key not in present]
    now = datetime.now(UTC)
    stamps = (now + timedelta(microseconds=i) for i in range(len(new)))
    values = []
    for row in new:
        stamp = next(stamps)
        values.append(
            {
                "conversation_id": row.conversation_id,
                "interface": _interface_of(row.conversation_id),
                "agent_version": row.agent_version,
                "session": row.session,
                "created_at": row.created_at or stamp,
                "updated_at": row.updated_at or stamp,
            }
        )
    if values:
        connection.execute(_conversations.insert(), values)
    logger.info("Imported %d conversation(s)", len(values))

    if "threads" in existing:
        op.drop_table("threads")


def downgrade() -> None:
    op.create_table(
        "threads",
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("agent_version", sa.Text(), nullable=False),
        sa.Column("created_at", _TIMESTAMP, nullable=False),
        sa.Column("updated_at", _TIMESTAMP, nullable=False),
        sa.PrimaryKeyConstraint("thread_id", name="threads_pkey"),
    )
    connection = op.get_bind()
    rows = connection.execute(
        sa.select(
            _conversations.c.conversation_id,
            _conversations.c.agent_version,
            _conversations.c.created_at,
            _conversations.c.updated_at,
        ).where(_conversations.c.conversation_id.startswith("rest-", autoescape=True))
    ).all()
    if rows:
        connection.execute(
            _threads.insert(),
            [
                {
                    "thread_id": row.conversation_id.removeprefix("rest-"),
                    "agent_version": row.agent_version or _NO_SELECTION,
                    "created_at": _utc(row.created_at),
                    "updated_at": _utc(row.updated_at),
                }
                for row in rows
            ],
        )
    op.drop_table("conversations")


def _import_threads(connection: sa.Connection, rows: dict[str, _Row]) -> None:
    """REST threads, first: they are the only source with real timestamps."""
    for thread in connection.execute(sa.select(_threads)):
        key = f"rest-{thread.thread_id}"
        rows.setdefault(
            key,
            _Row(
                conversation_id=key,
                agent_version=_selection(thread.agent_version),
                created_at=_utc(thread.created_at),
                updated_at=_utc(thread.updated_at),
            ),
        )


def _import_settings(settings: Any, rows: dict[str, _Row]) -> None:
    """``conversations.<id>``, then the legacy ``telegram.chats.<chat_id>`` entries:
    first those the settings loader folded into ``conversations`` (an agent, where
    ``conversations`` had no entry of that id), then the rest."""
    if settings is None:
        return
    if not isinstance(settings, dict):
        logger.warning("%s is not a JSON object — no agent selections imported", _SETTINGS_FILE)
        return

    conversations = settings.get("conversations")
    if conversations is None:
        conversations = {}
    if not isinstance(conversations, dict):
        logger.warning("%s: 'conversations' is not an object — skipped", _SETTINGS_FILE)
        conversations = {}
    for key, entry in conversations.items():
        if not isinstance(entry, dict):
            logger.warning("%s: conversations.%s is not an object — skipped", _SETTINGS_FILE, key)
            continue
        agent = entry.get("agent", _NO_SELECTION)
        if not isinstance(agent, str):
            logger.warning(
                "%s: conversations.%s.agent is not a version name — skipped", _SETTINGS_FILE, key
            )
            continue
        rows.setdefault(key, _Row(key, _selection(agent, f"conversations.{key}.agent")))

    chats = _telegram_chats(settings, _SETTINGS_FILE)
    unfolded: list[str] = []
    for chat_id, chat in chats.items():
        key = f"tg-{chat_id}"
        if not isinstance(chat, dict):
            logger.warning(
                "%s: telegram.chats.%s is not an object — skipped", _SETTINGS_FILE, chat_id
            )
            continue
        agent = chat.get("agent")
        # The loader folded an entry with a (truthy) agent, unless conversations had
        # an entry of that id (even "default"): setdefault.
        if not agent or key in conversations:
            unfolded.append(key)
            continue
        if not isinstance(agent, str):
            logger.warning(
                "%s: telegram.chats.%s.agent is not a version name — skipped",
                _SETTINGS_FILE,
                chat_id,
            )
            continue
        rows.setdefault(key, _Row(key, _selection(agent)))
    for key in unfolded:
        rows.setdefault(key, _Row(key, None))


def _import_sessions(state: Any, rows: dict[str, _Row]) -> None:
    """``telegram.chats.<chat_id>.session``, into the chat's row or a new one."""
    if state is None:
        return
    if not isinstance(state, dict):
        logger.warning("%s is not a JSON object — no /clear counters imported", _STATE_FILE)
        return
    for chat_id, chat in _telegram_chats(state, _STATE_FILE).items():
        if not isinstance(chat, dict):
            logger.warning("%s: telegram.chats.%s is not an object — skipped", _STATE_FILE, chat_id)
            continue
        session = _session_count(chat.get("session", 0))
        if session is None:
            logger.warning(
                "%s: telegram.chats.%s.session is not a count — skipped", _STATE_FILE, chat_id
            )
            continue
        if not _SESSION_MIN <= session <= _SESSION_MAX:
            logger.warning(
                "%s: telegram.chats.%s.session (%d) is out of range — skipped",
                _STATE_FILE,
                chat_id,
                session,
            )
            continue
        key = f"tg-{chat_id}"
        if key in rows:
            rows[key].session = session
        else:
            rows[key] = _Row(key, None, session)


def _session_count(value: Any) -> int | None:
    """``value`` as the old ``TelegramChatState.session: int`` read it from state.json
    (pydantic's lax integer validation, JSON input), or ``None`` where it was rejected:
    an int; a bool (``true`` → 1); a finite float without a fractional part
    (``3.0``, ``1e3``); a string matching ``_LAX_INT`` once trimmed (``" 3 "``, ``"+3"``,
    ``"3.00"``, ``"1_000"``). Not ``null``, ``"3.5"``, ``"1e3"``, ``"0x10"``, ``"true"``,
    lists or objects."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) and value.is_integer() else None
    if isinstance(value, str):
        text = value.strip(_RUST_WHITESPACE)
        if len(text) > _MAX_INT_DIGITS or not _LAX_INT.fullmatch(text):
            return None
        return int(text.partition(".")[0].replace("_", ""))
    return None


def _selection(agent: str | None, where: str | None = None) -> str | None:
    """The stored selection for an old agent value: ``None`` for ``"default"`` (no
    selection) and for an empty name (``where`` says which, for the warning)."""
    if agent == _NO_SELECTION:
        return None
    if not agent:
        if where is not None:
            logger.warning("%s: %s is empty — imported as no selection", _SETTINGS_FILE, where)
        return None
    return agent


def _telegram_chats(document: dict[str, Any], name: str) -> dict[str, Any]:
    """``document["telegram"]["chats"]``; ``{}`` when absent, or (with a warning) when
    either is not an object."""
    telegram = document.get("telegram")
    chats = telegram.get("chats") if isinstance(telegram, dict) else telegram
    if chats is None:
        return {}
    if not isinstance(chats, dict):
        logger.warning("%s: 'telegram.chats' is not an object — skipped", name)
        return {}
    return chats


def _read_json(name: str) -> Any:
    """The parsed contents of ``DATA_DIR/name``; ``None`` if it is missing, or blank
    (AUG's loaders read a blank file as empty; it is imported as such, with a warning)."""
    path: Path = data.DATA_DIR / name
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError as exc:
        raise _not_json(path, exc) from exc
    if not raw.strip():
        logger.warning("%s is blank — nothing imported from it", path)
        return None
    try:
        return json.loads(raw)
    except ValueError as exc:  # JSONDecodeError, or an integer past Python's digit limit
        raise _not_json(path, exc) from exc


def _not_json(path: Path, exc: Exception) -> RuntimeError:
    return RuntimeError(f"{path} is not valid JSON ({exc}); fix or remove it, then start AUG again")


def _interface_of(conversation_id: str) -> str:
    if conversation_id.startswith("tg-"):
        return "telegram"
    if conversation_id.startswith("rest-"):
        return "rest_api"
    logger.warning(
        "Conversation %s belongs to no known interface — imported as 'unknown'", conversation_id
    )
    return "unknown"


def _utc(value: datetime) -> datetime:
    """``value`` as aware UTC; a naive one (SQLite's) is UTC already."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
