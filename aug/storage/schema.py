"""Every table AUG owns, in one place.

This file is the schema: each table, column, type, default, key and index AUG keeps in
its database is declared here, on the one ``metadata``. A change here needs a migration
(``make migration m="..."``, see CLAUDE.md → Storage). Every other table in the
database is AUG's too, except the foreign ones named in ``database.FOREIGN_TABLES``
(LangGraph's checkpoint tables), which migrations never touch: removing a table from
this file makes the next migration drop it.

Types are portable (the schema builds on SQLite too); PostgreSQL gets JSONB for JSON
and server defaults only it can evaluate (``postgres_only``). The raw-SQL inserts that
predate this module rely on the server defaults, so they stay.
"""

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    PrimaryKeyConstraint,
    Table,
    Text,
    Uuid,
    false,
    func,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB

from aug.storage.dialects import postgres_only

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

_JSON = JSON().with_variant(JSONB(), "postgresql")
_TIMESTAMP = DateTime(timezone=True)


# REST chat threads: which agent version each REST thread runs on.
threads = Table(
    "threads",
    metadata,
    Column("thread_id", Text, primary_key=True),
    Column("agent_version", Text, nullable=False),
    Column("created_at", _TIMESTAMP, nullable=False),
    Column("updated_at", _TIMESTAMP, nullable=False),
)


# Legacy one-shot reminders. Nothing writes here any more (scheduled_tasks replaced
# them); kept so existing databases keep their rows.
reminders = Table(
    "reminders",
    metadata,
    Column("id", Uuid, primary_key=True, server_default=postgres_only("gen_random_uuid()")),
    Column("message", Text, nullable=False),
    Column("trigger_at", _TIMESTAMP, nullable=False),
    Column("fired", Boolean, nullable=False, server_default=false()),
    Column("created_at", _TIMESTAMP, nullable=False, server_default=func.now()),
    Column("notification_interface", Text, nullable=False, server_default=""),
    Column("notification_target", Text, nullable=False, server_default=""),
    Column("retry_count", Integer, nullable=False, server_default=text("0")),
    Column("next_retry_at", _TIMESTAMP),
    Column("last_error", Text),
    Column("dead_lettered_at", _TIMESTAMP),
)
Index(
    "reminders_pending_idx",
    reminders.c.trigger_at,
    postgresql_where=reminders.c.fired == false(),
    sqlite_where=reminders.c.fired == false(),
)


# Scheduled pushes (APScheduler): a message sent to a thread on a cron, interval or
# date schedule, by the agent ("agent") or verbatim ("forward").
scheduled_tasks = Table(
    "scheduled_tasks",
    metadata,
    Column("id", Uuid, primary_key=True, server_default=postgres_only("gen_random_uuid()")),
    Column("name", Text, nullable=False, unique=True),
    Column("interface", Text, nullable=False),
    Column("thread_id", Text, nullable=False),
    Column("message", Text, nullable=False),
    Column("schedule_type", Text, nullable=False),
    Column("schedule_params", _JSON, nullable=False, server_default="{}"),
    Column("enabled", Boolean, nullable=False, server_default=true()),
    Column("push_type", Text, nullable=False, server_default="agent"),
    Column("fired_at", _TIMESTAMP),
    Column("created_at", _TIMESTAMP, nullable=False, server_default=func.now()),
)


# OAuth: one-time tokens behind the links that start an authorization.
oauth_start_tokens = Table(
    "oauth_start_tokens",
    metadata,
    Column("token", Text, primary_key=True),
    Column("provider", Text, nullable=False),
    Column("account", Text, nullable=False, server_default="primary"),
    Column("expires_at", _TIMESTAMP, nullable=False),
    Column("created_at", _TIMESTAMP, nullable=False, server_default=func.now()),
)
Index("oauth_start_tokens_expiry_idx", oauth_start_tokens.c.expires_at)


# OAuth: authorizations in flight — the state parameter and its PKCE verifier.
oauth_states = Table(
    "oauth_states",
    metadata,
    Column("state", Text, primary_key=True),
    Column("provider", Text, nullable=False),
    Column("account", Text, nullable=False, server_default="primary"),
    Column("code_verifier", Text, nullable=False),
    Column("redirect_uri", Text, nullable=False),
    Column("issuer", Text),
    Column("expires_at", _TIMESTAMP, nullable=False),
    Column("created_at", _TIMESTAMP, nullable=False, server_default=func.now()),
)
Index("oauth_states_expiry_idx", oauth_states.c.expires_at)


# OAuth: granted tokens per provider and account, encrypted (OAUTH_ENCRYPTION_KEY).
oauth_tokens = Table(
    "oauth_tokens",
    metadata,
    Column("provider", Text, nullable=False),
    Column("account", Text, nullable=False, server_default="primary"),
    Column("access_token_enc", LargeBinary, nullable=False),
    Column("refresh_token_enc", LargeBinary),
    Column("token_type", Text, nullable=False, server_default="Bearer"),
    Column("scopes", Text, nullable=False, server_default=""),
    Column("issuer", Text),
    Column("expires_at", _TIMESTAMP),
    Column("needs_reauth", Boolean, nullable=False, server_default=false()),
    Column("last_error", Text),
    Column("created_at", _TIMESTAMP, nullable=False, server_default=func.now()),
    Column("updated_at", _TIMESTAMP, nullable=False, server_default=func.now()),
    PrimaryKeyConstraint("provider", "account"),
)
