"""aug.storage on PostgreSQL: fresh and legacy (pre-migration) databases.

Skipped unless TEST_POSTGRES_URL points at a PostgreSQL server whose user may create
databases, e.g. a throwaway container:

    docker run --rm -e POSTGRES_PASSWORD=x -p 55432:5432 postgres:16-alpine
    TEST_POSTGRES_URL=postgresql+asyncpg://postgres:x@localhost:55432/postgres \
        .venv/bin/pytest -m postgres

Each test runs in a database of its own, dropped afterwards.
"""

import asyncio
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import pytest
from alembic import command
from sqlalchemy import inspect, make_url, text, true
from sqlalchemy.ext.asyncio import AsyncConnection

from aug.storage import Database, MigrationError, open_database
from aug.storage import database as database_module
from aug.storage.database import alembic_config
from aug.storage.schema import metadata
from tests.fixtures.legacy_schema import LEGACY_REMINDERS_IMPORT, LEGACY_SCHEMA_STATEMENTS
from tests.fixtures.storage import (
    PENDING_IDX_PREDICATE,
    index_predicates,
    schema_differences,
    use_temp_migrations,
    with_index_predicate,
    with_widgets,
    without,
)

_SERVER_URL = os.environ.get("TEST_POSTGRES_URL")

# AUG's tables that the baseline already had and no later migration changes.
_TABLES_SINCE_0001 = sorted(
    set(metadata.tables)
    - {"conversations", "events", "locations", "pending_context", "service_state"}
)

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not _SERVER_URL, reason="TEST_POSTGRES_URL not set"),
]


@pytest.fixture
async def database_url() -> AsyncIterator[str]:
    """URL of a new, empty database on the test server; dropped after the test."""
    assert _SERVER_URL
    server = make_url(_SERVER_URL)
    name = f"aug_test_{uuid4().hex[:12]}"
    admin = await asyncpg.connect(_dsn(server.render_as_string(hide_password=False)))
    await admin.execute(f'CREATE DATABASE "{name}"')
    try:
        yield server.set(database=name).render_as_string(hide_password=False)
    finally:
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


async def test_fresh_database_upgrades_to_metadata(database_url: str) -> None:
    db = Database(database_url)
    try:
        await db.migrate()

        async with db.connect() as conn:
            assert await conn.run_sync(schema_differences) == []
            # Rows inserted without these columns get the server defaults.
            row = (
                await conn.exec_driver_sql(
                    "INSERT INTO scheduled_tasks (name, interface, thread_id, message,"
                    " schedule_type) VALUES ('n', 'telegram', 't', 'm', 'cron')"
                    " RETURNING id, schedule_params, enabled, push_type, created_at"
                )
            ).one()
            assert row.id is not None
            assert row.schedule_params == {}
            assert row.enabled is True
            assert row.push_type == "agent"
            assert row.created_at is not None
    finally:
        await db.dispose()


async def test_legacy_database_upgrades_without_touching_rows(database_url: str) -> None:
    conn = await asyncpg.connect(_dsn(database_url))
    try:
        for statement in LEGACY_SCHEMA_STATEMENTS:
            await conn.execute(statement)
        before = await _snapshot_with_rows(conn)
    finally:
        await conn.close()

    db = Database(database_url)
    try:
        await db.migrate()
        async with db.connect() as sa_conn:
            assert await sa_conn.run_sync(schema_differences) == []
    finally:
        await db.dispose()

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        assert await _snapshot(conn) == before
        assert await conn.fetchval("SELECT version_num FROM alembic_version") == "0006"
        # 0002 moved the REST thread into conversations.
        assert [
            tuple(r)
            for r in await conn.fetch(
                "SELECT conversation_id, interface, agent_version, session FROM conversations"
            )
        ] == [("rest-rest-1", "rest_api", "v13_kimi", 0)]
    finally:
        await conn.close()


async def test_legacy_database_missing_later_columns_gets_them(database_url: str) -> None:
    conn = await asyncpg.connect(_dsn(database_url))
    try:
        for statement in LEGACY_SCHEMA_STATEMENTS:
            await conn.execute(statement)
        await conn.execute("ALTER TABLE reminders DROP COLUMN retry_count")
        await conn.execute("ALTER TABLE scheduled_tasks DROP COLUMN fired_at")
        await conn.execute("DROP INDEX oauth_states_expiry_idx")
    finally:
        await conn.close()

    db = Database(database_url)
    try:
        await db.migrate()
        async with db.connect() as sa_conn:
            assert await sa_conn.run_sync(schema_differences) == []
    finally:
        await db.dispose()


async def test_tables_aug_does_not_own_are_untouched(database_url: str) -> None:
    conn = await asyncpg.connect(_dsn(database_url))
    try:
        await conn.execute(
            "CREATE TABLE checkpoints (thread_id TEXT PRIMARY KEY, checkpoint JSONB NOT NULL);"
            "CREATE INDEX checkpoints_thread_id_idx ON checkpoints (thread_id);"
            """INSERT INTO checkpoints VALUES ('t1', '{"v": 1}');"""
        )
    finally:
        await conn.close()

    db = Database(database_url)
    try:
        await db.migrate()
        async with db.connect() as sa_conn:
            assert await sa_conn.run_sync(schema_differences) == []
            columns = await sa_conn.run_sync(
                lambda c: [col["name"] for col in inspect(c).get_columns("checkpoints")]
            )
            assert columns == ["thread_id", "checkpoint"]
    finally:
        await db.dispose()

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        rows = await conn.fetch("SELECT thread_id, checkpoint FROM checkpoints")
        assert [tuple(r) for r in rows] == [("t1", '{"v": 1}')]
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM pg_indexes WHERE indexname = 'checkpoints_thread_id_idx'"
            )
            == 1
        )
    finally:
        await conn.close()


async def test_pending_reminders_index_is_partial(database_url: str) -> None:
    db = Database(database_url)
    try:
        await db.migrate()
        async with db.connect() as conn:
            predicates = await conn.run_sync(index_predicates, "reminders")
    finally:
        await db.dispose()

    assert predicates == {"reminders_pending_idx": PENDING_IDX_PREDICATE["postgresql"]}


async def test_baseline_refuses_downgrade_of_a_legacy_database(database_url: str) -> None:
    conn = await asyncpg.connect(_dsn(database_url))
    try:
        for statement in LEGACY_SCHEMA_STATEMENTS:
            await conn.execute(statement)
        await _snapshot_with_rows(conn)
    finally:
        await conn.close()

    db = Database(database_url)
    try:
        await db.migrate()
        conn = await asyncpg.connect(_dsn(database_url))
        try:
            before = await _snapshot(conn, with_conversations=True)
        finally:
            await conn.close()
        # 0006's to 0002's downgrades run, 0001's refuses: the transaction undoes all.
        async with db.connect() as sa_conn:
            with pytest.raises(NotImplementedError, match="drop the database"):
                await sa_conn.run_sync(lambda c: command.downgrade(alembic_config(c), "base"))
            await sa_conn.rollback()
    finally:
        await db.dispose()

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        assert await _snapshot(conn, with_conversations=True) == before
        assert await conn.fetchval("SELECT version_num FROM alembic_version") == "0006"
    finally:
        await conn.close()


async def test_generated_migration_applies_on_postgres(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_temp_migrations(tmp_path, monkeypatch)
    target = with_widgets()
    db = Database(database_url)
    try:
        await db.migrate()
        monkeypatch.setattr(database_module, "metadata", target)
        path = await db.make_migration("add widgets")
        await db.migrate()

        assert path.name.startswith("0007_")
        async with db.begin() as conn:
            assert await conn.run_sync(schema_differences, target) == []
            row = (
                await conn.execute(
                    text("INSERT INTO widgets (label) VALUES ('w') RETURNING id, created_at")
                )
            ).one()
            assert isinstance(row.id, UUID)
            assert row.created_at is not None
    finally:
        await db.dispose()


async def test_failed_migration_leaves_database_as_it_was(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    versions = use_temp_migrations(tmp_path, monkeypatch)
    db = await open_database(database_url)
    try:
        async with db.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO conversations"
                    " (conversation_id, interface, agent_version, session, created_at,"
                    " updated_at) VALUES ('rest-1', 'rest_api', 'v13_kimi', 0, NOW(), NOW())"
                )
            )
    finally:
        await db.dispose()
    (versions / "0007_broken.py").write_text(_BROKEN_MIGRATION)

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        before = await _snapshot(conn, with_conversations=True)
        tables_before = await _table_names(conn)
    finally:
        await conn.close()

    with pytest.raises(MigrationError, match="0007 failed halfway"):
        await open_database(database_url)

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        assert await _snapshot(conn, with_conversations=True) == before
        assert await _table_names(conn) == tables_before
        assert "widgets" not in tables_before
        assert await conn.fetchval("SELECT version_num FROM alembic_version") == "0006"
    finally:
        await conn.close()


async def test_migration_gives_up_on_a_held_lock(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    versions = use_temp_migrations(tmp_path, monkeypatch)
    db = await open_database(database_url)
    await db.dispose()
    (versions / "0007_add_note.py").write_text(_ADD_COLUMN_MIGRATION)
    monkeypatch.setattr(database_module, "_MIGRATION_LOCK_TIMEOUT_MS", 1000)

    holder = await asyncpg.connect(_dsn(database_url))
    try:
        transaction = holder.transaction()
        await transaction.start()
        # Any open transaction that read the table: ALTER TABLE has to wait for it.
        await holder.execute("LOCK TABLE conversations IN ACCESS SHARE MODE")

        started = time.monotonic()
        with pytest.raises(MigrationError, match="lock timeout"):
            await open_database(database_url)
        assert time.monotonic() - started < 5
        await transaction.rollback()
    finally:
        await holder.close()

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        assert await conn.fetchval("SELECT version_num FROM alembic_version") == "0006"
        columns = await conn.fetch(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'conversations'"
        )
        assert "note" not in {row["column_name"] for row in columns}
        # No lock or connection of the failed migration is left behind.
        assert await conn.fetchval("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory'") == 0
    finally:
        await conn.close()


async def test_migration_past_its_deadline_is_rolled_back(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    versions = use_temp_migrations(tmp_path, monkeypatch)
    db = await open_database(database_url)
    await db.dispose()
    (versions / "0007_slow.py").write_text(_SLOW_MIGRATION)
    monkeypatch.setattr(database_module, "_MIGRATION_DEADLINE_SECONDS", 1.0)

    started = time.monotonic()
    with pytest.raises(MigrationError, match="did not finish within 1s and was rolled back"):
        await open_database(database_url)
    assert time.monotonic() - started < 10

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        assert await conn.fetchval("SELECT version_num FROM alembic_version") == "0006"
        columns = await conn.fetch(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'conversations'"
        )
        assert "note" not in {row["column_name"] for row in columns}
        # The advisory lock is free at once: another boot could migrate now.
        assert await conn.fetchval(
            f"SELECT pg_try_advisory_lock({database_module._MIGRATION_LOCK_KEY})"
        )
        assert (
            await conn.fetchval(
                "SELECT count(*) FROM pg_stat_activity WHERE query LIKE '%pg_sleep(60)%'"
                " AND pid <> pg_backend_pid()"
            )
            == 0
        )
    finally:
        await conn.close()


async def test_deadline_during_commit_does_not_claim_a_rollback(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    versions = use_temp_migrations(tmp_path, monkeypatch)
    db = await open_database(database_url)
    await db.dispose()
    (versions / "0007_add_note.py").write_text(_ADD_COLUMN_MIGRATION)
    monkeypatch.setattr(database_module, "_MIGRATION_DEADLINE_SECONDS", 1.0)

    # The server commits, but its acknowledgement arrives after the deadline.
    commit = AsyncConnection.commit

    async def commit_then_stall(self: AsyncConnection) -> None:
        await commit(self)
        await asyncio.sleep(60)

    monkeypatch.setattr(AsyncConnection, "commit", commit_then_stall)

    with pytest.raises(MigrationError, match="outcome is unknown") as raised:
        await open_database(database_url)
    assert "alembic_version" in str(raised.value)
    assert "rolled back" not in str(raised.value)

    # Indeed it was not rolled back.
    conn = await asyncpg.connect(_dsn(database_url))
    try:
        assert await conn.fetchval("SELECT version_num FROM alembic_version") == "0007"
    finally:
        await conn.close()


async def test_concurrent_boots_migrate_one_after_the_other(database_url: str) -> None:
    conn = await asyncpg.connect(_dsn(database_url))
    try:
        for statement in LEGACY_SCHEMA_STATEMENTS:
            await conn.execute(statement)
        await conn.execute("ALTER TABLE reminders DROP COLUMN retry_count")
        await conn.execute("DROP INDEX oauth_states_expiry_idx")
    finally:
        await conn.close()

    databases = [Database(database_url), Database(database_url)]
    try:
        await asyncio.gather(*(db.migrate() for db in databases))
        async with databases[0].connect() as sa_conn:
            assert await sa_conn.run_sync(schema_differences) == []
    finally:
        for db in databases:
            await db.dispose()

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        assert [tuple(r) for r in await conn.fetch("SELECT version_num FROM alembic_version")] == [
            ("0006",)
        ]
    finally:
        await conn.close()


async def test_pending_reminders_become_scheduled_tasks_as_before(database_url: str) -> None:
    conn = await asyncpg.connect(_dsn(database_url))
    try:
        for statement in LEGACY_SCHEMA_STATEMENTS:
            await conn.execute(statement)
        await conn.execute(
            """
            INSERT INTO reminders (message, trigger_at, notification_interface,
                notification_target)
                VALUES ('call mum', NOW() + INTERVAL '2 days', 'telegram', '82810876');
            INSERT INTO reminders (message, trigger_at, fired)
                VALUES ('done', NOW() + INTERVAL '2 days', TRUE);
            INSERT INTO reminders (message, trigger_at) VALUES ('past', NOW() - INTERVAL '1 day');
            """
        )
        # What the old boot made of these rows: its own statement, rolled back.
        transaction = conn.transaction()
        await transaction.start()
        await conn.execute(LEGACY_REMINDERS_IMPORT)
        expected = await _scheduled_tasks(conn)
        await transaction.rollback()
        assert await _scheduled_tasks(conn) == []
    finally:
        await conn.close()

    # The second run (0001 to 0005 again, as if never stamped) must not add a duplicate.
    for _ in range(2):
        db = Database(database_url)
        try:
            await db.migrate()
        finally:
            await db.dispose()
        conn = await asyncpg.connect(_dsn(database_url))
        try:
            assert await _scheduled_tasks(conn) == expected
            await conn.execute("DELETE FROM alembic_version")
        finally:
            await conn.close()

    [task] = expected
    assert task["name"].startswith("reminder-")
    assert task["thread_id"] == "default:82810876"
    assert task["message"] == "\u23f0 call mum"
    assert task["schedule_type"] == "date"
    assert task["push_type"] == "forward"


async def test_changed_index_predicate_is_reported(database_url: str) -> None:
    db = Database(database_url)
    try:
        await db.migrate()
        target = with_index_predicate(
            "reminders_pending_idx", metadata.tables["reminders"].c.fired == true()
        )
        async with db.connect() as conn:
            assert await conn.run_sync(schema_differences, target) == [
                ("index_predicate", "reminders_pending_idx", "fired = false", "fired = true")
            ]
    finally:
        await db.dispose()


async def test_column_change_generated_on_postgres_applies_on_sqlite(
    database_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_temp_migrations(tmp_path, monkeypatch)
    target = without("conversations", "interface", nullable=True)
    db = Database(database_url)
    try:
        await db.migrate()
        monkeypatch.setattr(database_module, "metadata", target)
        path = await db.make_migration("interface optional")
        await db.migrate()
        async with db.connect() as conn:
            assert await conn.run_sync(schema_differences, target) == []
    finally:
        await db.dispose()

    assert "batch_alter_table" in path.read_text()
    sqlite_db = Database(f"sqlite+aiosqlite:///{tmp_path / 'aug.db'}")
    try:
        # A row from before the change, which SQLite's table copy must carry over.
        async with sqlite_db.connect() as conn:
            await conn.run_sync(lambda c: command.upgrade(alembic_config(c), "0002"))
            await conn.commit()
        async with sqlite_db.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO conversations VALUES"
                    " ('t', 'telegram', 'v13_kimi', 0, '2026-01-01', '2026-01-01')"
                )
            )
        await sqlite_db.migrate()
        async with sqlite_db.begin() as conn:
            assert await conn.run_sync(schema_differences, target) == []
            await conn.execute(
                text(
                    "INSERT INTO conversations"
                    " (conversation_id, interface, agent_version, session, created_at,"
                    " updated_at) VALUES ('u', NULL, NULL, 0, '2026-01-01', '2026-01-01')"
                )
            )
            rows = (
                await conn.execute(text("SELECT conversation_id, interface FROM conversations"))
            ).all()
            assert sorted(tuple(r) for r in rows) == [("t", "telegram"), ("u", None)]
    finally:
        await sqlite_db.dispose()


_ADD_COLUMN_MIGRATION = """
import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column("note", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("conversations", "note")
"""


# Changes the schema, then runs far past any deadline a test sets.
_SLOW_MIGRATION = """
import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column("note", sa.Text(), nullable=True))
    op.execute("SELECT pg_sleep(60)")


def downgrade() -> None:
    op.drop_column("conversations", "note")
"""


# Creates a table, rewrites rows, then fails: none of it may survive.
_BROKEN_MIGRATION = """
import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("widgets", sa.Column("id", sa.Integer(), primary_key=True))
    op.execute("INSERT INTO widgets VALUES (1)")
    op.execute("UPDATE conversations SET agent_version = 'changed'")
    op.execute("DELETE FROM oauth_states")
    raise RuntimeError("0007 failed halfway")


def downgrade() -> None:
    op.drop_table("widgets")
"""


async def _scheduled_tasks(conn: asyncpg.Connection) -> list[dict[str, Any]]:
    rows = await conn.fetch(
        "SELECT name, interface, thread_id, message, schedule_type, schedule_params,"
        " enabled, push_type, fired_at, created_at FROM scheduled_tasks ORDER BY name"
    )
    return [dict(row) for row in rows]


async def _table_names(conn: asyncpg.Connection) -> list[str]:
    rows = await conn.fetch(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
    )
    return [row["tablename"] for row in rows]


async def _snapshot_with_rows(conn: asyncpg.Connection) -> dict[str, list[dict[str, Any]]]:
    """Put a row in every legacy table, then snapshot all of them."""
    await conn.execute(
        """
        INSERT INTO threads VALUES ('rest-1', 'v13_kimi', NOW(), NOW());
        INSERT INTO reminders (message, trigger_at, fired) VALUES ('old', NOW(), TRUE);
        INSERT INTO scheduled_tasks (name, interface, thread_id, message, schedule_type,
            schedule_params) VALUES ('daily', 'telegram', 'default:1', 'hi', 'cron',
            '{"hour": 9}');
        INSERT INTO oauth_start_tokens (token, provider, expires_at)
            VALUES ('tok', 'google', NOW());
        INSERT INTO oauth_states (state, provider, code_verifier, redirect_uri, expires_at)
            VALUES ('st', 'google', 'v', 'https://example.test/cb', NOW());
        INSERT INTO oauth_tokens (provider, access_token_enc) VALUES ('google', '\\x01');
        """
    )
    return await _snapshot(conn)


async def _snapshot(
    conn: asyncpg.Connection, *, with_conversations: bool = False
) -> dict[str, list[dict[str, Any]]]:
    """Every row of AUG's tables that 0001 already had: those no later migration
    changes (``conversations`` replaced ``threads`` in 0002, ``events`` came in 0003,
    ``locations`` and ``service_state`` in 0004, ``pending_context`` in 0006, so they
    are left out unless asked for — a database at 0001 has none of them)."""
    tables = sorted(metadata.tables) if with_conversations else _TABLES_SINCE_0001
    return {
        table: [dict(r) for r in await conn.fetch(f"SELECT * FROM {table} ORDER BY 1")]
        for table in tables
    }


def _dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)
