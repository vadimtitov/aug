"""Every table AUG owns, in one place.

This file is the schema: each table, column, type, default, key and index AUG keeps in
its database is declared here, as one ORM class per table on ``Base`` (whose
``metadata`` Alembic compares against). A class is both the table and the type of its
rows: ``Mapped[X]`` is a NOT NULL column, ``Mapped[X | None]`` a nullable one. A
change here needs a migration (``make migration m="..."``, see CLAUDE.md → Storage).
Every other table in the database is AUG's too, except the foreign ones named in
``database.FOREIGN_TABLES`` (LangGraph's checkpoint tables), which migrations never
touch: removing a table from this file makes the next migration drop it.

Types are portable (the schema builds on SQLite too); PostgreSQL gets JSONB for JSON
and server defaults only it can evaluate (``postgres_only``); the data modules
(``tasks.py``, …) supply those values themselves, so they work on SQLite too.

No relationships, no ORM events, no Python-side defaults: a row is its columns.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Double,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    PrimaryKeyConstraint,
    Text,
    Uuid,
    false,
    func,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from aug.storage.dialects import postgres_only


class Base(DeclarativeBase):
    """The base of every AUG table class; ``Base.metadata`` is the whole schema."""

    # Constraint and index names follow PostgreSQL's own defaults, so the tables created
    # before migrations existed (by plain CREATE TABLE) already carry these names.
    metadata = MetaData(
        naming_convention={
            "ix": "%(table_name)s_%(column_0_N_name)s_idx",
            "uq": "%(table_name)s_%(column_0_N_name)s_key",
            "ck": "%(table_name)s_%(constraint_name)s_check",
            "fk": "%(table_name)s_%(column_0_N_name)s_fkey",
            "pk": "%(table_name)s_pkey",
        }
    )
    type_annotation_map = {
        str: Text(),
        float: Double(),
        datetime: DateTime(timezone=True),
        dict[str, Any]: JSON().with_variant(JSONB(), "postgresql"),
        uuid.UUID: Uuid(),
        bytes: LargeBinary(),
    }


metadata = Base.metadata


class Conversation(Base):
    """One row per conversation (``BaseInterface.conversation_id``: ``tg-<chat>``,
    ``tg-<chat>-topic-<n>``, ``rest-<thread>``): the interface it belongs to, the agent
    version selected for it (``NULL``: none, so it falls back), Telegram's /clear
    counter (``session``, part of a chat's context id), and the throttle on agent runs
    a shared location starts (``aug/storage/locations.py``): when the last one started
    (``NULL``: never) and the least seconds between two (``NULL``: the default), and its
    name on its platform (``title``, e.g. a Telegram forum topic's; ``NULL``: unknown)."""

    __tablename__ = "conversations"

    conversation_id: Mapped[str] = mapped_column(primary_key=True)
    interface: Mapped[str]
    agent_version: Mapped[str | None]
    session: Mapped[int] = mapped_column(server_default=text("0"))
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]
    location_run_at: Mapped[datetime | None]
    location_throttle_seconds: Mapped[int | None]
    title: Mapped[str | None]


class Location(Base):
    """The latest position each user shared in each conversation
    (``aug/storage/locations.py``): when AUG recorded it (``updated_at``), when the
    platform says it was taken (``reported_at``, ``NULL``: unknown), and until when the
    user shares it live (``live_until``, ``NULL``: not a live share).

    No foreign key to ``conversations``: most conversations have no row there."""

    __tablename__ = "locations"

    conversation_id: Mapped[str]
    user_id: Mapped[str]
    latitude: Mapped[float]
    longitude: Mapped[float]
    updated_at: Mapped[datetime]
    reported_at: Mapped[datetime | None]
    live_until: Mapped[datetime | None]

    __table_args__ = (PrimaryKeyConstraint("conversation_id", "user_id"),)


class ServiceState(Base):
    """Small runtime state the app writes for itself, one row per item
    (``aug/storage/service_state.py``, whose docstring lists the keys): when each
    background job last finished, MCP install/remove operations and install plans, the
    Claude login. ``value`` is a JSON object the item's owner reads and writes."""

    __tablename__ = "service_state"

    key: Mapped[str] = mapped_column(primary_key=True)
    value: Mapped[dict[str, Any]]
    created_at: Mapped[datetime]
    updated_at: Mapped[datetime]


class Event(Base):
    """AUG's append-only record of every turn (``aug/storage/events.py``): one row per
    record — a turn started or ended, a tool started, an approval asked for or
    answered, a file sent, a reflex run — in append order (``id``). ``data`` holds the
    record's own fields (its text, tool, files…), as JSON.

    No foreign key to ``conversations``: most conversations have no row there."""

    __tablename__ = "events"

    # BIGINT on PostgreSQL (a BIGSERIAL: its default is a sequence, it is not an
    # identity column); SQLite autoincrements only an INTEGER PRIMARY KEY.
    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer(), "sqlite"), primary_key=True, autoincrement=True
    )
    conversation_id: Mapped[str]
    context_id: Mapped[str]
    kind: Mapped[str]
    at: Mapped[datetime]
    data: Mapped[dict[str, Any]]

    __table_args__ = (
        # A conversation's events in order, and its last ones (scanned backwards): the
        # window recent_messages picks a session's messages from.
        Index("events_conversation_id_id_idx", "conversation_id", "id"),
    )


class PendingContext(Base):
    """Context queued for a session (``aug/storage/pending_context.py``), shown to the
    model at the start of the session's next turn, then deleted: a message the agent
    sent from another session (``author`` ``"agent"``) or information from outside
    (``"external"``), oldest first (``id``). At most a few rows per ``context_id``;
    ``dropped`` counts the older rows that were deleted to keep it so, before this one
    (only the oldest row's is ever above 0)."""

    __tablename__ = "pending_context"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer(), "sqlite"), primary_key=True, autoincrement=True
    )
    context_id: Mapped[str] = mapped_column(index=True)
    author: Mapped[str]
    text: Mapped[str]
    created_at: Mapped[datetime]
    dropped: Mapped[int] = mapped_column(server_default=text("0"))


class Reminder(Base):
    """Legacy one-shot reminders. Nothing writes here any more (scheduled_tasks
    replaced them); kept so existing databases keep their rows."""

    __tablename__ = "reminders"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, server_default=postgres_only("gen_random_uuid()")
    )
    message: Mapped[str]
    trigger_at: Mapped[datetime]
    fired: Mapped[bool] = mapped_column(server_default=false())
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    notification_interface: Mapped[str] = mapped_column(server_default="")
    notification_target: Mapped[str] = mapped_column(server_default="")
    retry_count: Mapped[int] = mapped_column(server_default=text("0"))
    next_retry_at: Mapped[datetime | None]
    last_error: Mapped[str | None]
    dead_lettered_at: Mapped[datetime | None]

    __table_args__ = (
        Index(
            "reminders_pending_idx",
            "trigger_at",
            postgresql_where=fired == false(),
            sqlite_where=fired == false(),
        ),
    )


class ScheduledTask(Base):
    """Scheduled pushes (APScheduler): a message sent to a thread on a cron, interval
    or date schedule, by the agent ("agent") or verbatim ("forward")."""

    __tablename__ = "scheduled_tasks"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, server_default=postgres_only("gen_random_uuid()")
    )
    name: Mapped[str] = mapped_column(unique=True)
    interface: Mapped[str]
    thread_id: Mapped[str]
    message: Mapped[str]
    schedule_type: Mapped[str]
    schedule_params: Mapped[dict[str, Any]] = mapped_column(server_default="{}")
    enabled: Mapped[bool] = mapped_column(server_default=true())
    push_type: Mapped[str] = mapped_column(server_default="agent")
    fired_at: Mapped[datetime | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class OAuthStartToken(Base):
    """OAuth: one-time tokens behind the links that start an authorization."""

    __tablename__ = "oauth_start_tokens"

    token: Mapped[str] = mapped_column(primary_key=True)
    provider: Mapped[str]
    account: Mapped[str] = mapped_column(server_default="primary")
    expires_at: Mapped[datetime]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    __table_args__ = (Index("oauth_start_tokens_expiry_idx", "expires_at"),)


class OAuthState(Base):
    """OAuth: authorizations in flight — the state parameter and its PKCE verifier."""

    __tablename__ = "oauth_states"

    state: Mapped[str] = mapped_column(primary_key=True)
    provider: Mapped[str]
    account: Mapped[str] = mapped_column(server_default="primary")
    code_verifier: Mapped[str]
    redirect_uri: Mapped[str]
    issuer: Mapped[str | None]
    expires_at: Mapped[datetime]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    __table_args__ = (Index("oauth_states_expiry_idx", "expires_at"),)


class OAuthToken(Base):
    """OAuth: granted tokens per provider and account, encrypted (OAUTH_ENCRYPTION_KEY)."""

    __tablename__ = "oauth_tokens"

    provider: Mapped[str]
    account: Mapped[str] = mapped_column(server_default="primary")
    access_token_enc: Mapped[bytes]
    refresh_token_enc: Mapped[bytes | None]
    token_type: Mapped[str] = mapped_column(server_default="Bearer")
    scopes: Mapped[str] = mapped_column(server_default="")
    issuer: Mapped[str | None]
    expires_at: Mapped[datetime | None]
    needs_reauth: Mapped[bool] = mapped_column(server_default=false())
    last_error: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now())

    __table_args__ = (PrimaryKeyConstraint("provider", "account"),)
