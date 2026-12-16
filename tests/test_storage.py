"""aug.storage on SQLite: migrations build schema.metadata exactly, and only it."""

import asyncio
import ssl as ssl_module
from collections.abc import AsyncIterator
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse

import certifi
import pytest
from alembic import command
from asyncpg import connect_utils
from fastapi import FastAPI
from sqlalchemy import Connection, inspect, text, true
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.schema import CreateTable, DefaultClause

from aug.app import lifespan
from aug.storage import Database, MigrationError, get_database, open_database
from aug.storage import database as database_module
from aug.storage.database import FOREIGN_TABLES, alembic_config, migration_options
from aug.storage.schema import Conversation, metadata
from tests.fixtures.storage import (
    PENDING_IDX_PREDICATE,
    index_predicates,
    schema_differences,
    use_temp_migrations,
    with_index_predicate,
    with_widgets,
    without,
)

_AUG_TABLES = {
    "conversations",
    "events",
    "locations",
    "reminders",
    "service_state",
    "scheduled_tasks",
    "oauth_start_tokens",
    "oauth_states",
    "oauth_tokens",
    "pending_context",
}

# What 0001 left: today's tables, with REST threads where conversations are now.
_BASELINE_TABLES = (
    _AUG_TABLES - {"conversations", "events", "locations", "pending_context", "service_state"}
) | {"threads"}

reminders = metadata.tables["reminders"]
scheduled_tasks = metadata.tables["scheduled_tasks"]


@pytest.fixture
async def database(tmp_path: Path) -> AsyncIterator[Database]:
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
        assert await conn.run_sync(schema_differences) == []
        assert set(await conn.run_sync(_table_names)) == _AUG_TABLES | {"alembic_version"}
        assert (await conn.execute(text("SELECT version_num FROM alembic_version"))).all() == [
            ("0006",)
        ]


async def test_session_writes_and_reads_rows_through_table_classes(database: Database) -> None:
    await database.migrate()
    at = datetime(2026, 12, 9, 2, 0, tzinfo=UTC)
    conversation = Conversation(
        conversation_id="rest-1",
        interface="rest_api",
        agent_version="v13_kimi",
        session=0,
        created_at=at,
        updated_at=at,
    )

    async with database.session() as session:
        session.add(conversation)
        await session.commit()
    # Still readable after commit and close: expire_on_commit=False.
    assert (conversation.conversation_id, conversation.agent_version) == ("rest-1", "v13_kimi")

    async with database.session() as session:
        row = await session.get(Conversation, "rest-1")
    assert row is not None
    # SQLite keeps no time zone; the stored instant is the one written.
    assert (row.agent_version, row.created_at.replace(tzinfo=UTC)) == ("v13_kimi", at)


async def test_migrate_twice_is_a_no_op(database: Database) -> None:
    await database.migrate()
    await database.migrate()

    async with database.connect() as conn:
        assert await conn.run_sync(schema_differences) == []


async def test_baseline_refuses_downgrade_and_keeps_its_tables(database: Database) -> None:
    await database.migrate()
    async with database.connect() as conn:
        await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "0001"))
        await conn.commit()
    async with database.begin() as conn:
        await conn.execute(text("INSERT INTO threads VALUES ('rest-1', 'v13_kimi', 0, 0)"))

    async with database.connect() as conn:
        with pytest.raises(NotImplementedError, match="drop the database"):
            await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "base"))
        await conn.rollback()

    async with database.connect() as conn:
        assert set(await conn.run_sync(_table_names)) == _BASELINE_TABLES | {"alembic_version"}
        assert (await conn.execute(text("SELECT thread_id FROM threads"))).all() == [("rest-1",)]


async def test_table_removed_from_schema_is_reported(database: Database) -> None:
    async with database.begin() as conn:
        for name in FOREIGN_TABLES - {"alembic_version"}:
            await conn.execute(text(f"CREATE TABLE {name} (id TEXT PRIMARY KEY)"))
    await database.migrate()

    async with database.connect() as conn:
        differences = await conn.run_sync(schema_differences, without("conversations"))

    assert [(d[0], d[1].name) for d in differences] == [("remove_table", "conversations")]


@pytest.mark.parametrize(
    ("table", "column", "default"),
    [
        ("scheduled_tasks", "enabled", None),
        ("oauth_tokens", "created_at", None),
        ("oauth_tokens", "scopes", None),
        ("oauth_tokens", "scopes", "read"),
    ],
)
async def test_changed_server_default_is_reported(
    database: Database, table: str, column: str, default: str | None
) -> None:
    await database.migrate()
    target = without(table, column, server_default=None)
    if default is not None:
        target.tables[table].c[column].server_default = DefaultClause(default)

    async with database.connect() as conn:
        differences = await conn.run_sync(schema_differences, target)

    assert [(d[0][0], d[0][2], d[0][3]) for d in differences] == [("modify_default", table, column)]


async def test_pending_reminders_index_is_partial(database: Database) -> None:
    await database.migrate()

    async with database.connect() as conn:
        predicates = await conn.run_sync(index_predicates, "reminders")

    assert predicates == {"reminders_pending_idx": PENDING_IDX_PREDICATE["sqlite"]}


async def test_full_index_in_place_of_partial_is_reported(database: Database) -> None:
    await database.migrate()
    async with database.begin() as conn:
        await conn.execute(text("DROP INDEX reminders_pending_idx"))
        await conn.execute(text("CREATE INDEX reminders_pending_idx ON reminders (trigger_at)"))

    async with database.connect() as conn:
        assert await conn.run_sync(schema_differences) == [
            ("index_predicate", "reminders_pending_idx", None, "fired = 0")
        ]


async def test_changed_index_predicate_is_reported(database: Database) -> None:
    await database.migrate()
    target = with_index_predicate("reminders_pending_idx", reminders.c.fired == true())

    async with database.connect() as conn:
        assert await conn.run_sync(schema_differences, target) == [
            ("index_predicate", "reminders_pending_idx", "fired = 0", "fired = 1")
        ]


@pytest.mark.parametrize(
    ("in_database", "declared", "reported"),
    [
        ("message = 'A'", "a", True),
        ("message = 'a b'", "a  b", True),
        ("(MESSAGE   =  'a b')", "a b", False),
    ],
)
async def test_predicate_literals_are_compared_exactly(
    database: Database, in_database: str, declared: str, reported: bool
) -> None:
    await database.migrate()
    async with database.begin() as conn:
        await conn.execute(text("DROP INDEX reminders_pending_idx"))
        await conn.execute(
            text(
                f"CREATE INDEX reminders_pending_idx ON reminders (trigger_at) WHERE {in_database}"
            )
        )
    target = with_index_predicate("reminders_pending_idx", reminders.c.message == declared)

    async with database.connect() as conn:
        differences = await conn.run_sync(schema_differences, target)

    assert bool(differences) is reported


async def test_tables_aug_does_not_own_are_left_alone(database: Database) -> None:
    async with database.begin() as conn:
        await conn.execute(text("CREATE TABLE checkpoints (thread_id TEXT PRIMARY KEY)"))
        await conn.execute(text("INSERT INTO checkpoints VALUES ('t1')"))

    await database.migrate()

    async with database.connect() as conn:
        assert await conn.run_sync(schema_differences) == []
        rows = (await conn.execute(text("SELECT thread_id FROM checkpoints"))).all()
        assert rows == [("t1",)]


async def test_failed_migration_raises_migration_error(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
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


async def test_open_database_disposes_engine_when_migration_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(connection: Connection) -> None:
        raise ValueError("boom")

    disposed: list[Database] = []
    original_dispose = Database.dispose

    async def recording_dispose(self: Database) -> None:
        disposed.append(self)
        await original_dispose(self)

    monkeypatch.setattr(database_module, "_upgrade_to_head", broken)
    monkeypatch.setattr(Database, "dispose", recording_dispose)

    with pytest.raises(MigrationError, match="boom"):
        await open_database(f"sqlite+aiosqlite:///{tmp_path / 'aug.db'}")

    assert len(disposed) == 1


async def test_lifespan_disposes_database_when_later_startup_fails() -> None:
    database = MagicMock(dispose=AsyncMock())

    with (
        _lifespan_patches(open_database=AsyncMock(return_value=database)),
        patch("aug.app._checkpointer_context", side_effect=OSError("checkpointer down")),
    ):
        with pytest.raises(OSError, match="checkpointer down"):
            async with lifespan(FastAPI()):
                pass

    database.dispose.assert_awaited_once()


async def test_lifespan_stops_before_anything_else_when_migration_fails() -> None:
    checkpointer = MagicMock()

    with (
        _lifespan_patches(open_database=AsyncMock(side_effect=MigrationError("boom"))),
        patch("aug.app._checkpointer_context", new=checkpointer),
    ):
        with pytest.raises(MigrationError):
            async with lifespan(FastAPI()):
                pass

    checkpointer.assert_not_called()


async def test_generated_migration_applies_on_sqlite(
    database: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    versions = use_temp_migrations(tmp_path, monkeypatch)
    await database.migrate()
    target = with_widgets()
    monkeypatch.setattr(database_module, "metadata", target)

    path = await database.make_migration("add widgets")
    await database.migrate()

    assert path == versions / path.name
    assert path.name.startswith("0007_")
    source = path.read_text()
    assert "postgres_only('gen_random_uuid()')" in source
    assert "sa.func.now()" in source
    async with database.begin() as conn:
        assert await conn.run_sync(schema_differences, target) == []
        await conn.execute(text("INSERT INTO widgets (id, label) VALUES (x'01', 'w')"))
        row = (await conn.execute(text("SELECT label, created_at FROM widgets"))).one()
        assert row.label == "w"
        assert row.created_at is not None


async def test_wait_until_ready_gives_up(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'missing' / 'aug.db'}")
    try:
        with pytest.raises(RuntimeError, match="did not become ready"):
            await db.wait_until_ready(max_wait=0.5)
    finally:
        await db.dispose()


def test_generated_migrations_keep_defaults_portable() -> None:
    render = migration_options()["render_item"]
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
    assert (
        db.url.render_as_string(hide_password=False)
        == "postgresql+asyncpg://u:p@localhost:5432/aug"
    )


async def test_url_without_sslmode_connects_as_asyncpg_would() -> None:
    url = "postgresql://u:p@db.example:5432/aug"

    kwargs = await _asyncpg_connect_kwargs(url)

    assert kwargs == {
        "host": "db.example",
        "port": 5432,
        "user": "u",
        "password": "p",
        "database": "aug",
        "command_timeout": 30.0,
        "server_settings": {"application_name": "aug"},
    }
    assert _ssl_as_asyncpg_sees_it(kwargs) == _ssl_as_asyncpg_sees_it({"dsn": url})


async def test_postgres_engine_keeps_the_old_pools_capacity() -> None:
    """At most 15 connections, as the asyncpg pool it replaced (max_size=15)."""
    db = Database("postgresql://u:p@db.example:5432/aug")
    try:
        assert db.engine.pool.size() == 15  # type: ignore[attr-defined]
        assert db.engine.pool._max_overflow == 0  # type: ignore[attr-defined]
    finally:
        await db.dispose()


async def test_postgres_engine_waits_for_a_free_connection_without_a_time_limit() -> None:
    """As asyncpg's pool.acquire() did: no checkout timeout (SQLAlchemy's default is 30 s)."""
    db = Database("postgresql://u:p@db.example:5432/aug")
    try:
        assert db.engine.pool.timeout() is None  # type: ignore[attr-defined]
    finally:
        await db.dispose()


async def test_dispose_waits_for_a_borrowed_connection_to_come_back(
    database: Database,
) -> None:
    holding = asyncio.Event()
    returned = asyncio.Event()

    async def hold() -> None:
        async with database.connect() as conn:
            await conn.execute(text("SELECT 1"))
            holding.set()
            await asyncio.sleep(0.3)
        returned.set()

    holder = asyncio.create_task(hold())
    await holding.wait()

    await database.dispose(drain_seconds=5)

    assert returned.is_set()
    assert holder.done()


async def test_dispose_gives_up_on_a_stuck_connection_after_its_bound(
    database: Database, caplog: pytest.LogCaptureFixture
) -> None:
    holding = asyncio.Event()
    release = asyncio.Event()

    async def hold() -> None:
        async with database.connect() as conn:
            await conn.execute(text("SELECT 1"))
            holding.set()
            await release.wait()

    holder = asyncio.create_task(hold())
    await holding.wait()
    try:
        started = asyncio.get_running_loop().time()
        await database.dispose(drain_seconds=0.2)
        elapsed = asyncio.get_running_loop().time() - started

        assert 0.2 <= elapsed < 2
        assert not holder.done()
        assert "1 database connection(s) still in use" in caplog.text
    finally:
        release.set()
        await holder


async def test_sslmode_require_reaches_asyncpg_as_a_dsn_option() -> None:
    url = "postgresql://u:p@db.example:5432/aug?sslmode=require"

    kwargs = await _asyncpg_connect_kwargs(url)

    assert kwargs["dsn"] == "postgresql://?sslmode=require"
    assert "sslmode" not in kwargs
    ssl = _ssl_as_asyncpg_sees_it(kwargs)
    assert ssl == _ssl_as_asyncpg_sees_it({"dsn": url})
    # require: encrypted, certificate not verified (libpq's meaning, as before)
    assert ssl == ("require", False, ssl_module.CERT_NONE)


async def test_sslmode_verify_full_keeps_certificate_checks() -> None:
    root = certifi.where()
    url = (
        f"postgres://u:p@db.example/aug?sslmode=verify-full&sslrootcert={root}&application_name=aug"
    )

    kwargs = await _asyncpg_connect_kwargs(url)

    assert parse_qs(urlparse(kwargs["dsn"]).query) == {
        "sslmode": ["verify-full"],
        "sslrootcert": [root],
        "application_name": ["aug"],
    }
    ssl = _ssl_as_asyncpg_sees_it(kwargs)
    assert ssl == _ssl_as_asyncpg_sees_it({"dsn": url})
    assert ssl == ("verify_full", True, ssl_module.CERT_REQUIRED)


def test_get_database_before_startup_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(database_module, "_database", None)

    with pytest.raises(RuntimeError, match="not initialized"):
        get_database()


def _lifespan_patches(open_database: AsyncMock) -> ExitStack:
    """The lifespan up to the database, with everything before it stubbed."""
    stack = ExitStack()
    settings = MagicMock(DEBUG=True, DATABASE_URL="postgresql+asyncpg://t:t@localhost/t")
    stack.enter_context(patch("aug.app.get_settings", return_value=settings))
    stack.enter_context(patch("aug.app.configure_logging"))
    stack.enter_context(patch("aug.app.init_workspace"))
    stack.enter_context(patch("aug.app.set_database"))
    stack.enter_context(patch("aug.app.open_database", new=open_database))
    return stack


def _table_names(conn: Connection) -> list[str]:
    return inspect(conn).get_table_names()


async def _asyncpg_connect_kwargs(url: str) -> dict[str, Any]:
    """The keyword arguments ``Database(url)``'s engine hands ``asyncpg.connect``."""
    connect = AsyncMock(side_effect=ConnectionRefusedError("no server in this test"))
    db = Database(url)
    try:
        with patch("asyncpg.connect", connect), pytest.raises(ConnectionRefusedError):
            async with db.connect():
                pass
    finally:
        await db.dispose()
    connect.assert_awaited_once()
    return dict(connect.await_args.kwargs)


def _ssl_as_asyncpg_sees_it(kwargs: dict[str, Any]) -> tuple[str, bool, ssl_module.VerifyMode]:
    """asyncpg's own reading of these connect arguments: (sslmode, check_hostname,
    verify_mode) of the TLS context it would use."""
    arguments: dict[str, Any] = dict.fromkeys(
        [
            "dsn",
            "host",
            "port",
            "user",
            "password",
            "passfile",
            "database",
            "ssl",
            "service",
            "servicefile",
            "direct_tls",
            "server_settings",
            "target_session_attrs",
            "krbsrvname",
            "gsslib",
        ]
    )
    arguments.update({k: v for k, v in kwargs.items() if k in arguments})
    _, params = connect_utils._parse_connect_dsn_and_args(**arguments)
    return params.sslmode.name, params.ssl.check_hostname, params.ssl.verify_mode
