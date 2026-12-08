"""Baseline: the tables AUG created with CREATE TABLE IF NOT EXISTS before migrations.

Revision ID: 0001
Revises:
Create Date: 2026-12-07

Databases from before migrations already hold these tables (the old startup code
created and extended them on every boot) and have no ``alembic_version``. On those this
migration only adds what is missing — a table, a column added by a later version, an
index — and never touches rows. A fresh database gets everything.

The old boot also copied unfired future ``reminders`` into ``scheduled_tasks``. That
step is gone: nothing has written ``reminders`` since the reminder loop was removed,
and the copy ran (idempotently) on every boot since, so there is nothing left to move.

There is no way back from the baseline: ``downgrade()`` refuses, because on an
adopted install it would drop tables (and rows) this migration never created.

Defined here in full rather than imported from ``schema.py``: a migration describes
the schema as it was at its revision, and ``schema.py`` moves on.
"""

from collections.abc import Callable, Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import SchemaItem

from aug.storage.dialects import postgres_only

revision: str = "0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
_TIMESTAMP = sa.DateTime(timezone=True)


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    existing = set(inspector.get_table_names())
    for name, items in _TABLES.items():
        if name not in existing:
            op.create_table(name, *items())
            continue
        present = {column["name"] for column in inspector.get_columns(name)}
        for item in items():
            if isinstance(item, sa.Column) and item.name not in present:
                op.add_column(name, item)

    for name, table, columns, options in _INDEXES:
        if name not in {index["name"] for index in inspector.get_indexes(table)}:
            op.create_index(name, table, columns, **options)


def downgrade() -> None:
    # Most installs had these tables, and their rows, long before this migration
    # adopted them; dropping them here would destroy production data.
    raise NotImplementedError("0001 is the baseline; to start over drop the database")


def _threads() -> list[SchemaItem]:
    return [
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("agent_version", sa.Text(), nullable=False),
        sa.Column("created_at", _TIMESTAMP, nullable=False),
        sa.Column("updated_at", _TIMESTAMP, nullable=False),
        sa.PrimaryKeyConstraint("thread_id", name="threads_pkey"),
    ]


def _reminders() -> list[SchemaItem]:
    return [
        sa.Column(
            "id", sa.Uuid(), nullable=False, server_default=postgres_only("gen_random_uuid()")
        ),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("trigger_at", _TIMESTAMP, nullable=False),
        sa.Column("fired", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", _TIMESTAMP, nullable=False, server_default=sa.func.now()),
        sa.Column("notification_interface", sa.Text(), nullable=False, server_default=""),
        sa.Column("notification_target", sa.Text(), nullable=False, server_default=""),
        sa.Column("retry_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("next_retry_at", _TIMESTAMP, nullable=True),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("dead_lettered_at", _TIMESTAMP, nullable=True),
        sa.PrimaryKeyConstraint("id", name="reminders_pkey"),
    ]


def _scheduled_tasks() -> list[SchemaItem]:
    return [
        sa.Column(
            "id", sa.Uuid(), nullable=False, server_default=postgres_only("gen_random_uuid()")
        ),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("interface", sa.Text(), nullable=False),
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("schedule_type", sa.Text(), nullable=False),
        sa.Column("schedule_params", _JSON, nullable=False, server_default="{}"),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("push_type", sa.Text(), nullable=False, server_default="agent"),
        sa.Column("fired_at", _TIMESTAMP, nullable=True),
        sa.Column("created_at", _TIMESTAMP, nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("id", name="scheduled_tasks_pkey"),
        sa.UniqueConstraint("name", name="scheduled_tasks_name_key"),
    ]


def _oauth_start_tokens() -> list[SchemaItem]:
    return [
        sa.Column("token", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("account", sa.Text(), nullable=False, server_default="primary"),
        sa.Column("expires_at", _TIMESTAMP, nullable=False),
        sa.Column("created_at", _TIMESTAMP, nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("token", name="oauth_start_tokens_pkey"),
    ]


def _oauth_states() -> list[SchemaItem]:
    return [
        sa.Column("state", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("account", sa.Text(), nullable=False, server_default="primary"),
        sa.Column("code_verifier", sa.Text(), nullable=False),
        sa.Column("redirect_uri", sa.Text(), nullable=False),
        sa.Column("issuer", sa.Text(), nullable=True),
        sa.Column("expires_at", _TIMESTAMP, nullable=False),
        sa.Column("created_at", _TIMESTAMP, nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("state", name="oauth_states_pkey"),
    ]


def _oauth_tokens() -> list[SchemaItem]:
    return [
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("account", sa.Text(), nullable=False, server_default="primary"),
        sa.Column("access_token_enc", sa.LargeBinary(), nullable=False),
        sa.Column("refresh_token_enc", sa.LargeBinary(), nullable=True),
        sa.Column("token_type", sa.Text(), nullable=False, server_default="Bearer"),
        sa.Column("scopes", sa.Text(), nullable=False, server_default=""),
        sa.Column("issuer", sa.Text(), nullable=True),
        sa.Column("expires_at", _TIMESTAMP, nullable=True),
        sa.Column("needs_reauth", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("created_at", _TIMESTAMP, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", _TIMESTAMP, nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("provider", "account", name="oauth_tokens_pkey"),
    ]


# Table name → its columns and constraints (fresh objects per call: a Column belongs
# to one table).
_TABLES: dict[str, Callable[[], list[SchemaItem]]] = {
    "threads": _threads,
    "reminders": _reminders,
    "scheduled_tasks": _scheduled_tasks,
    "oauth_start_tokens": _oauth_start_tokens,
    "oauth_states": _oauth_states,
    "oauth_tokens": _oauth_tokens,
}

# (index, table, columns, dialect options)
_INDEXES: list[tuple[str, str, list[str], dict[str, object]]] = [
    (
        "reminders_pending_idx",
        "reminders",
        ["trigger_at"],
        {
            "postgresql_where": sa.text("fired = false"),
            "sqlite_where": sa.text("fired = 0"),
        },
    ),
    ("oauth_states_expiry_idx", "oauth_states", ["expires_at"], {}),
    ("oauth_start_tokens_expiry_idx", "oauth_start_tokens", ["expires_at"], {}),
]
