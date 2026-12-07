"""aug.storage on PostgreSQL: fresh and legacy (pre-migration) databases.

Skipped unless TEST_POSTGRES_URL points at a PostgreSQL server whose user may create
databases, e.g. a throwaway container:

    docker run --rm -e POSTGRES_PASSWORD=x -p 55432:5432 postgres:16-alpine
    TEST_POSTGRES_URL=postgresql+asyncpg://postgres:x@localhost:55432/postgres \
        .venv/bin/pytest -m postgres

Each test runs in a database of its own, dropped afterwards.
"""

import os
from uuid import uuid4

import asyncpg
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, inspect, make_url

from aug.storage import Database
from aug.storage.database import migration_options
from aug.storage.schema import metadata
from tests.fixtures.legacy_schema import LEGACY_SCHEMA_STATEMENTS

_SERVER_URL = os.environ.get("TEST_POSTGRES_URL")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not _SERVER_URL, reason="TEST_POSTGRES_URL not set"),
]


@pytest.fixture
async def database_url():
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
            assert await conn.run_sync(_diff) == []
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
            assert await sa_conn.run_sync(_diff) == []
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
            assert await sa_conn.run_sync(_diff) == []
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
            assert await sa_conn.run_sync(_diff) == []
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


async def _snapshot_with_rows(conn: asyncpg.Connection) -> dict[str, list]:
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


async def _snapshot(conn: asyncpg.Connection) -> dict[str, list]:
    return {
        table: [dict(r) for r in await conn.fetch(f"SELECT * FROM {table} ORDER BY 1")]
        for table in sorted(metadata.tables)
    }


def _diff(conn: Connection) -> list:
    context = MigrationContext.configure(conn, opts=migration_options(conn))
    return compare_metadata(context, metadata)


def _dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)
