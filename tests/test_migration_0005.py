"""Migration 0005: ``conversations.title`` — on SQLite, and on PostgreSQL when
TEST_POSTGRES_URL is set.

Each test starts from a database at 0004, then migrates to the newest revision as AUG's
boot does.
"""

import os
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import asyncpg
import pytest
import sqlalchemy as sa
from alembic import command
from sqlalchemy import make_url

from aug.storage import Database, conversations
from aug.storage import database as database_module
from aug.storage.database import alembic_config

_SERVER_URL = os.environ.get("TEST_POSTGRES_URL")
_TOPIC = "tg--1001234567890-topic-7"


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgresql",
            marks=[
                pytest.mark.postgres,
                pytest.mark.skipif(not _SERVER_URL, reason="TEST_POSTGRES_URL not set"),
            ],
        ),
    ]
)
async def at_0004(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Database]:
    """A database at revision 0004, the process's database: a fresh SQLite file, or a
    fresh PostgreSQL database dropped afterwards."""
    monkeypatch.setattr("aug.utils.data.DATA_DIR", tmp_path / "data")  # 0004 reads state.json
    if request.param == "sqlite":
        database = Database(f"sqlite+aiosqlite:///{tmp_path / 'aug.db'}")
        try:
            await _upgrade(database, "0004")
            monkeypatch.setattr(database_module, "_database", database)
            yield database
        finally:
            await database.dispose()
        return

    assert _SERVER_URL
    server = make_url(_SERVER_URL)
    name = f"aug_test_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(_dsn(server.render_as_string(hide_password=False)))
    await admin.execute(f'CREATE DATABASE "{name}"')
    database = Database(server.set(database=name).render_as_string(hide_password=False))
    try:
        await _upgrade(database, "0004")
        monkeypatch.setattr(database_module, "_database", database)
        yield database
    finally:
        await database.dispose()
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


async def test_upgrade_adds_an_empty_title_and_keeps_the_rows(at_0004: Database) -> None:
    async with at_0004.connect() as conn:
        await conn.execute(
            sa.text(
                "INSERT INTO conversations"
                " (conversation_id, interface, agent_version, session, created_at, updated_at)"
                " VALUES (:id, 'telegram', 'v13_kimi', 2, :t, :t)"
            ),
            {"id": _TOPIC, "t": datetime(2026, 12, 1, 10, tzinfo=UTC)},
        )
        await conn.commit()
    assert "title" not in await _columns(at_0004)

    await at_0004.migrate()

    assert await _revision(at_0004) == database_module._head_revision()
    assert "title" in await _columns(at_0004)
    row = await conversations.get(_TOPIC)
    assert row is not None
    assert (row.agent_version, row.session, row.title) == ("v13_kimi", 2, None)


async def test_downgrade_drops_the_column_and_upgrade_adds_it_again(at_0004: Database) -> None:
    await at_0004.migrate()
    await conversations.set_title(_TOPIC, "telegram", "Trip plans")
    await conversations.set_agent(_TOPIC, "telegram", "v13_kimi")

    async with at_0004.connect() as conn:
        await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "0004"))
        await conn.commit()

    assert await _revision(at_0004) == "0004"
    assert "title" not in await _columns(at_0004)
    async with at_0004.connect() as conn:
        agent = (
            await conn.execute(
                sa.text("SELECT agent_version FROM conversations WHERE conversation_id = :id"),
                {"id": _TOPIC},
            )
        ).scalar_one()
    assert agent == "v13_kimi"

    await at_0004.migrate()
    assert await _revision(at_0004) == database_module._head_revision()
    assert (await conversations.get(_TOPIC)).title is None  # type: ignore[union-attr]


async def test_upgrade_over_an_existing_title_column_is_a_no_op(at_0004: Database) -> None:
    """Only where missing: a column already there (a rerun) is left as it is."""
    async with at_0004.connect() as conn:
        await conn.execute(sa.text("ALTER TABLE conversations ADD COLUMN title TEXT"))
        await conn.commit()

    await at_0004.migrate()

    assert await _revision(at_0004) == database_module._head_revision()
    assert "title" in await _columns(at_0004)


# ── helpers ──────────────────────────────────────────────────────────────────


async def _upgrade(database: Database, revision: str) -> None:
    async with database.connect() as conn:
        await conn.run_sync(lambda c: command.upgrade(alembic_config(c), revision))
        await conn.commit()


async def _columns(database: Database) -> set[str]:
    async with database.connect() as conn:
        return {
            c["name"]
            for c in await conn.run_sync(lambda c: sa.inspect(c).get_columns("conversations"))
        }


async def _revision(database: Database) -> str:
    async with database.connect() as conn:
        return (await conn.execute(sa.text("SELECT version_num FROM alembic_version"))).scalar_one()


def _dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)
