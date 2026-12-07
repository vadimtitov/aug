"""aug.storage on SQLite: migrations build schema.metadata exactly, and only it."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, inspect, text
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.schema import CreateTable

from aug.storage import Database, MigrationError, get_database, open_database
from aug.storage import database as database_module
from aug.storage.database import alembic_config, migration_options
from aug.storage.schema import metadata, reminders, scheduled_tasks

_AUG_TABLES = {
    "threads",
    "reminders",
    "scheduled_tasks",
    "oauth_start_tokens",
    "oauth_states",
    "oauth_tokens",
}


@pytest.fixture
async def database(tmp_path: Path):
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'aug.db'}")
    yield db
    await db.dispose()


def test_schema_declares_todays_tables() -> None:
    assert set(metadata.tables) == _AUG_TABLES


def test_uuid_default_is_postgres_only() -> None:
    on_postgres = str(CreateTable(scheduled_tasks).compile(dialect=postgresql.dialect()))
    on_sqlite = str(CreateTable(scheduled_tasks).compile(dialect=sqlite.dialect()))
    assert "DEFAULT gen_random_uuid()" in on_postgres
    assert "schedule_params JSONB DEFAULT '{}'" in on_postgres
    assert "gen_random_uuid" not in on_sqlite


def test_constraint_names_match_postgres_defaults() -> None:
    ddl = str(CreateTable(scheduled_tasks).compile(dialect=postgresql.dialect()))
    assert "CONSTRAINT scheduled_tasks_pkey PRIMARY KEY (id)" in ddl
    assert "CONSTRAINT scheduled_tasks_name_key UNIQUE (name)" in ddl
    assert {index.name for index in reminders.indexes} == {"reminders_pending_idx"}


async def test_upgrade_on_empty_database_matches_metadata(database: Database) -> None:
    await database.migrate()

    async with database.connect() as conn:
        assert await conn.run_sync(_diff) == []
        assert set(await conn.run_sync(_table_names)) == _AUG_TABLES | {"alembic_version"}
        assert (await conn.execute(text("SELECT version_num FROM alembic_version"))).all() == [
            ("0001",)
        ]


async def test_migrate_twice_is_a_no_op(database: Database) -> None:
    await database.migrate()
    await database.migrate()

    async with database.connect() as conn:
        assert await conn.run_sync(_diff) == []


async def test_downgrade_drops_everything_0001_created(database: Database) -> None:
    await database.migrate()

    async with database.connect() as conn:
        await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "base"))
        await conn.commit()
        assert set(await conn.run_sync(_table_names)) == {"alembic_version"}


async def test_tables_aug_does_not_own_are_left_alone(database: Database) -> None:
    async with database.begin() as conn:
        await conn.execute(text("CREATE TABLE checkpoints (thread_id TEXT PRIMARY KEY)"))
        await conn.execute(text("INSERT INTO checkpoints VALUES ('t1')"))

    await database.migrate()

    async with database.connect() as conn:
        assert await conn.run_sync(_diff) == []
        rows = (await conn.execute(text("SELECT thread_id FROM checkpoints"))).all()
        assert rows == [("t1",)]


async def test_failed_migration_raises_migration_error(database: Database, monkeypatch) -> None:
    def broken(connection: Connection) -> None:
        raise ValueError("boom")

    monkeypatch.setattr(database_module, "_upgrade_to_head", broken)

    with pytest.raises(MigrationError, match="boom"):
        await database.migrate()


async def test_open_database_waits_and_migrates(tmp_path: Path) -> None:
    db = await open_database(f"sqlite+aiosqlite:///{tmp_path / 'aug.db'}")
    try:
        async with db.connect() as conn:
            assert _AUG_TABLES <= set(await conn.run_sync(_table_names))
    finally:
        await db.dispose()


async def test_wait_until_ready_gives_up(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'missing' / 'aug.db'}")
    try:
        with pytest.raises(RuntimeError, match="did not become ready"):
            await db.wait_until_ready(max_wait=0.5)
    finally:
        await db.dispose()


async def test_generated_migrations_keep_defaults_portable(database: Database) -> None:
    async with database.connect() as conn:
        render = await conn.run_sync(lambda c: migration_options(c)["render_item"])
    context = SimpleNamespace(imports=set())
    uuid_default = scheduled_tasks.c.id.server_default
    now_default = scheduled_tasks.c.created_at.server_default

    assert render("server_default", uuid_default, context) == ("postgres_only('gen_random_uuid()')")
    assert context.imports == {"from aug.storage.dialects import postgres_only"}
    assert render("server_default", now_default, context) == "sa.func.now()"
    assert render("server_default", scheduled_tasks.c.push_type.server_default, context) is False
    assert render("type", scheduled_tasks.c.id.type, context) is False


def test_plain_postgres_url_uses_asyncpg() -> None:
    db = Database("postgresql://u:p@localhost:5432/aug")
    assert db.url == "postgresql+asyncpg://u:p@localhost:5432/aug"


def test_get_database_before_startup_raises(monkeypatch) -> None:
    monkeypatch.setattr(database_module, "_database", None)

    with pytest.raises(RuntimeError, match="not initialized"):
        get_database()


def _diff(conn: Connection) -> list:
    context = MigrationContext.configure(conn, opts=migration_options(conn))
    return compare_metadata(context, metadata)


def _table_names(conn: Connection) -> list[str]:
    return inspect(conn).get_table_names()
