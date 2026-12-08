"""aug.storage on PostgreSQL: fresh and legacy (pre-migration) databases.

Skipped unless TEST_POSTGRES_URL points at a PostgreSQL server whose user may create
databases, e.g. a throwaway container:

    docker run --rm -e POSTGRES_PASSWORD=x -p 55432:5432 postgres:16-alpine
    TEST_POSTGRES_URL=postgresql+asyncpg://postgres:x@localhost:55432/postgres \
        .venv/bin/pytest -m postgres

Each test runs in a database of its own, dropped afterwards.
"""

import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import pytest
from alembic import command
from sqlalchemy import inspect, make_url, text

from aug.storage import Database, MigrationError, open_database
from aug.storage import database as database_module
from aug.storage.database import alembic_config
from aug.storage.schema import metadata
from tests.fixtures.legacy_schema import LEGACY_SCHEMA_STATEMENTS
from tests.fixtures.storage import (
    PENDING_IDX_PREDICATE,
    index_predicates,
    schema_differences,
    use_temp_migrations,
    with_widgets,
)

_SERVER_URL = os.environ.get("TEST_POSTGRES_URL")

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
            # The raw-SQL inserts rely on these server defaults.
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
        assert await conn.fetchval("SELECT version_num FROM alembic_version") == "0001"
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
        before = await _snapshot_with_rows(conn)
    finally:
        await conn.close()

    db = Database(database_url)
    try:
        await db.migrate()
        async with db.connect() as sa_conn:
            with pytest.raises(NotImplementedError, match="drop the database"):
                await sa_conn.run_sync(lambda c: command.downgrade(alembic_config(c), "base"))
            await sa_conn.rollback()
    finally:
        await db.dispose()

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        assert await _snapshot(conn) == before
        assert await conn.fetchval("SELECT version_num FROM alembic_version") == "0001"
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

        assert path.name.startswith("0002_")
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
                text("INSERT INTO threads VALUES ('rest-1', 'v13_kimi', NOW(), NOW())")
            )
    finally:
        await db.dispose()
    (versions / "0002_broken.py").write_text(_BROKEN_MIGRATION)

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        before = await _snapshot(conn)
        tables_before = await _table_names(conn)
    finally:
        await conn.close()

    with pytest.raises(MigrationError, match="0002 failed halfway"):
        await open_database(database_url)

    conn = await asyncpg.connect(_dsn(database_url))
    try:
        assert await _snapshot(conn) == before
        assert await _table_names(conn) == tables_before
        assert "widgets" not in tables_before
        assert await conn.fetchval("SELECT version_num FROM alembic_version") == "0001"
    finally:
        await conn.close()


# Creates a table, rewrites rows, then fails: none of it may survive.
_BROKEN_MIGRATION = """
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("widgets", sa.Column("id", sa.Integer(), primary_key=True))
    op.execute("INSERT INTO widgets VALUES (1)")
    op.execute("UPDATE threads SET agent_version = 'changed'")
    op.execute("DELETE FROM oauth_states")
    raise RuntimeError("0002 failed halfway")


def downgrade() -> None:
    op.drop_table("widgets")
"""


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


async def _snapshot(conn: asyncpg.Connection) -> dict[str, list[dict[str, Any]]]:
    return {
        table: [dict(r) for r in await conn.fetch(f"SELECT * FROM {table} ORDER BY 1")]
        for table in sorted(metadata.tables)
    }


def _dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)
