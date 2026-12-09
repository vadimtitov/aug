"""Conversations: one row per conversation, replacing three stores.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-09

Creates ``conversations`` and fills it from what held its data before:

1. ``threads`` rows (REST threads) → ``rest-<thread_id>``, interface ``rest_api``,
   their agent version and both timestamps kept;
2. ``settings.json`` → ``conversations.<id>.agent`` (``"default"`` was "no
   selection" and is not imported), plus the legacy ``telegram.chats.<chat_id>.agent``
   shape that the settings loader used to fold into ``tg-<chat_id>`` — only where
   ``conversations`` has no entry of that id, as the loader did;
3. ``state.json`` → ``telegram.chats.<chat_id>.session`` (Telegram's /clear counter)
   → ``tg-<chat_id>``, merged into the row the steps above made, if any.

Earlier sources win: a conversation already imported is never overwritten by a later
one (only step 3 adds its session to an existing row), and a row already in
``conversations`` is left alone. Then ``threads`` is dropped.

A row's interface comes from its id: ``tg-`` → ``telegram``, ``rest-`` → ``rest_api``.
Any other id (only a hand edit makes one) is kept, with interface ``unknown`` and a
warning: its selection survives, readable by whatever conversation id matches it.

The files are only read, never written (a failed migration leaves them, and the
database, as they were); they keep their stale keys until AUG next saves them, which
drops them. They are read as plain JSON, not through AUG's settings models, which no
longer know these keys. A missing file or key imports nothing; a file that is not
valid JSON fails the migration (and the boot) with its name; an entry of the wrong
shape is skipped with a warning naming it.

``downgrade()`` (development only) recreates ``threads`` from the ``rest-`` rows that
have an agent version, then drops ``conversations``; it never touches the files.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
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
# The agent value that meant "no selection" in settings.json.
_NO_SELECTION = "default"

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
    conversation_id: str
    agent_version: str | None
    session: int
    created_at: datetime
    updated_at: datetime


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

    now = datetime.now(UTC)
    rows: dict[str, _Row] = {}
    if "threads" in existing:
        _import_threads(connection, rows)
    _import_settings(settings, rows, now)
    _import_sessions(state, rows, now)

    present = set(connection.scalars(sa.select(_conversations.c.conversation_id)))
    new = [row for key, row in rows.items() if key not in present]
    if new:
        connection.execute(
            _conversations.insert(),
            [
                {
                    "conversation_id": row.conversation_id,
                    "interface": _interface_of(row.conversation_id),
                    "agent_version": row.agent_version,
                    "session": row.session,
                    "created_at": row.created_at,
                    "updated_at": row.updated_at,
                }
                for row in new
            ],
        )
    logger.info("Imported %d conversation(s)", len(new))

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
        ).where(
            _conversations.c.conversation_id.startswith("rest-", autoescape=True),
            _conversations.c.agent_version.is_not(None),
        )
    ).all()
    if rows:
        connection.execute(
            _threads.insert(),
            [
                {
                    "thread_id": row.conversation_id.removeprefix("rest-"),
                    "agent_version": row.agent_version,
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
                agent_version=thread.agent_version,
                session=0,
                created_at=_utc(thread.created_at),
                updated_at=_utc(thread.updated_at),
            ),
        )


def _import_settings(settings: Any, rows: dict[str, _Row], now: datetime) -> None:
    """``conversations.<id>.agent``, then the legacy ``telegram.chats.<chat_id>.agent``."""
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
        if agent == _NO_SELECTION:
            continue
        if not isinstance(agent, str) or not agent:
            logger.warning(
                "%s: conversations.%s.agent is not a version name — skipped", _SETTINGS_FILE, key
            )
            continue
        rows.setdefault(key, _Row(key, agent, 0, now, now))

    # The settings loader folded these into ``conversations`` with setdefault: an id
    # that has any entry there (even "default") kept that entry.
    for chat_id, chat in _telegram_chats(settings, _SETTINGS_FILE).items():
        key = f"tg-{chat_id}"
        agent = chat.get("agent") if isinstance(chat, dict) else None
        if not agent or agent == _NO_SELECTION or key in conversations:
            continue
        if not isinstance(agent, str):
            logger.warning(
                "%s: telegram.chats.%s.agent is not a version name — skipped",
                _SETTINGS_FILE,
                chat_id,
            )
            continue
        rows.setdefault(key, _Row(key, agent, 0, now, now))


def _import_sessions(state: Any, rows: dict[str, _Row], now: datetime) -> None:
    """``telegram.chats.<chat_id>.session``, into the chat's row or a new one."""
    if state is None:
        return
    if not isinstance(state, dict):
        logger.warning("%s is not a JSON object — no /clear counters imported", _STATE_FILE)
        return
    for chat_id, chat in _telegram_chats(state, _STATE_FILE).items():
        session = chat.get("session", 0) if isinstance(chat, dict) else None
        if isinstance(session, bool) or not isinstance(session, int) or session < 0:
            logger.warning(
                "%s: telegram.chats.%s.session is not a count — skipped", _STATE_FILE, chat_id
            )
            continue
        key = f"tg-{chat_id}"
        if key in rows:
            rows[key].session = session
        else:
            rows[key] = _Row(key, None, session, now, now)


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
    """The parsed contents of ``DATA_DIR/name``; ``None`` if it is missing or blank."""
    path: Path = data.DATA_DIR / name
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return None
        return json.loads(raw)
    except FileNotFoundError:
        return None
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"{path} is not valid JSON ({exc}); fix or remove it, then start AUG again"
        ) from exc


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
