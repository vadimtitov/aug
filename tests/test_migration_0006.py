"""Migration 0006: ``pending_context`` — on SQLite, and on PostgreSQL when
TEST_POSTGRES_URL is set.

Each test starts from a database at 0005, then migrates to the newest revision as AUG's
boot does.
"""

import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import pytest
import sqlalchemy as sa
from alembic import command
from sqlalchemy import make_url

from aug.storage import Database, pending_context
from aug.storage import database as database_module
from aug.storage.database import alembic_config

_SERVER_URL = os.environ.get("TEST_POSTGRES_URL")
_CONTEXT = "tg-1-0"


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
async def at_0005(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Database]:
    """A database at revision 0005, the process's database: a fresh SQLite file, or a
    fresh PostgreSQL database dropped afterwards."""
    monkeypatch.setattr("aug.utils.data.DATA_DIR", tmp_path / "data")  # 0004 reads state.json
    if request.param == "sqlite":
        database = Database(f"sqlite+aiosqlite:///{tmp_path / 'aug.db'}")
        try:
            await _upgrade(database, "0005")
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
        await _upgrade(database, "0005")
        monkeypatch.setattr(database_module, "_database", database)
        yield database
    finally:
        await database.dispose()
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


async def test_upgrade_creates_the_table_and_its_index(at_0005: Database) -> None:
    assert "pending_context" not in await _tables(at_0005)

    await at_0005.migrate()

    assert await _revision(at_0005) == database_module._head_revision()
    assert "pending_context" in await _tables(at_0005)
    assert "pending_context_context_id_idx" in await _indexes(at_0005)
    if at_0005.url.drivername.startswith("sqlite"):  # ids never reused
        async with at_0005.connect() as conn:
            sql = await conn.scalar(
                sa.text("SELECT sql FROM sqlite_master WHERE name = 'pending_context'")
            )
        assert "AUTOINCREMENT" in sql
    await pending_context.add(_CONTEXT, "external", "Oven is hot")
    assert [e.text for e in (await pending_context.pending(_CONTEXT)).entries] == ["Oven is hot"]


async def test_downgrade_drops_the_table_and_upgrade_creates_it_again(at_0005: Database) -> None:
    await at_0005.migrate()
    await pending_context.add(_CONTEXT, "external", "Oven is hot")

    async with at_0005.connect() as conn:
        await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "0005"))
        await conn.commit()

    assert await _revision(at_0005) == "0005"
    assert "pending_context" not in await _tables(at_0005)

    await at_0005.migrate()
    assert await _revision(at_0005) == database_module._head_revision()
    assert (await pending_context.pending(_CONTEXT)).entries == []


async def test_upgrade_over_an_existing_table_adds_only_what_is_missing(at_0005: Database) -> None:
    """Only where missing: a table already there (a rerun) keeps its rows."""
    await at_0005.migrate()
    await pending_context.add(_CONTEXT, "external", "kept")
    async with at_0005.connect() as conn:
        await conn.execute(sa.text("DROP INDEX pending_context_context_id_idx"))
        await conn.execute(sa.text("UPDATE alembic_version SET version_num = '0005'"))
        await conn.commit()

    await at_0005.migrate()

    assert "pending_context_context_id_idx" in await _indexes(at_0005)
    assert [e.text for e in (await pending_context.pending(_CONTEXT)).entries] == ["kept"]


# ── helpers ──────────────────────────────────────────────────────────────────


async def _upgrade(database: Database, revision: str) -> None:
    async with database.connect() as conn:
        await conn.run_sync(lambda c: command.upgrade(alembic_config(c), revision))
        await conn.commit()


async def _tables(database: Database) -> set[str]:
    async with database.connect() as conn:
        return set(await conn.run_sync(lambda c: sa.inspect(c).get_table_names()))


async def _indexes(database: Database) -> set[str]:
    async with database.connect() as conn:
        return {
            i["name"]
            for i in await conn.run_sync(lambda c: sa.inspect(c).get_indexes("pending_context"))
        }


async def _revision(database: Database) -> str:
    async with database.connect() as conn:
        return (await conn.execute(sa.text("SELECT version_num FROM alembic_version"))).scalar_one()


def _dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)
