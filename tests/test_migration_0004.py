"""Migration 0004: ``locations`` and ``service_state`` from data/state.json — on SQLite,
and on PostgreSQL when TEST_POSTGRES_URL is set.

Each test starts from a database at 0003 and a data dir of its own, then migrates to
the newest revision as AUG's boot does.
"""

import json
import logging
import os
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import asyncpg
import pytest
import sqlalchemy as sa
from alembic import command, op
from alembic.runtime.migration import HeadMaintainer
from sqlalchemy import make_url

from aug.core.jobs import _last_run
from aug.core.mcp.install import McpInstallPlan
from aug.core.mcp.manager import MCPManager, McpOperation
from aug.storage import Database, MigrationError, conversations, locations, service_state
from aug.storage import database as database_module
from aug.storage.database import alembic_config
from aug.storage.schema import metadata
from tests.fixtures.storage import schema_differences

_SERVER_URL = os.environ.get("TEST_POSTGRES_URL")
_needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
_LOGGER = "aug.storage.migrations.0004"

_LIGHT = "2026-12-09T03:00:05.123456+00:00"
_LOGIN = "2026-06-01T10:00:00+00:00"
_T = 1765000000.0  # a unix time in December 2025

_PLAN = {
    "id": "p1",
    "thread_id": "tg-111-0",
    "search_index": 2,
    "server_name": "io.github.x/server-postgres",
    "slug": "postgres",
    "version": "1.0.0",
    "transport": "stdio",
    "command": "npx",
    "args": ["-y", "server-postgres@1.0.0", "nul\u0000 here"],
    "credentials": [{"target_name": "PGURL", "secret_name": "PGURL", "bound": False}],
    "literal_inputs": {"MODE": "ro"},
    "created_at": _T,
    "description_we_never_had": "ignored",
}

# What AUG's old writer left: every area, the legacy consolidation keys next to jobs
# (jobs wins), several users per conversation, the 0.0 sentinels, the defaults, an
# unknown key, Telegram's session counters (0002's), and entries of the wrong type.
_STATE: dict[str, Any] = {
    "jobs": {"dream_light": _LIGHT, "dream_deep": "2026-11-08T04:00:05+00:00", "never": ""},
    "consolidation": {"last_light_run": "1999-01-01T00:00:00+00:00"},
    "telegram": {"chats": {"111": {"session": 3}}},
    "locations": {
        "tg-111": {
            "users": {
                "7": {
                    "user_id": "7",
                    "latitude": 51.5,
                    "longitude": -0.12,
                    "updated_at": _T,
                    "reported_at": _T - 30,
                    "live_until": _T + 3600,
                },
                "8": {"latitude": "48.85", "longitude": 2.35, "updated_at": _T + 1},
                "9": {"latitude": "north", "longitude": 1.0, "updated_at": _T},
            },
            "last_run_at": _T + 5,
            "throttle_seconds": 600,
        },
        "tg-222-topic-4": {
            "users": {"7": {"latitude": 1.0, "longitude": 2.0, "updated_at": _T}},
            "last_run_at": 0.0,
            "throttle_seconds": 300,
        },
        "tg-333": {"users": {}, "last_run_at": _T, "throttle_seconds": "soon"},
        "tg-444": "not an object",
    },
    "mcp": {
        "operations": [
            {
                "id": "op2",
                "action": "install",
                "server_name": "postgres",
                "state": "restart_pending",
                "created_at": _T,
                "interface": "telegram",
                "thread_id": "tg-111-0",
            },
            {"id": "op1", "action": "remove", "server_name": "sentry", "state": "active"},
            {"id": "op3", "action": "upgrade", "server_name": "x", "state": "saved"},
            {"id": "op1", "action": "install", "server_name": "dup", "state": "saved"},
        ],
        "install_plans": {"tg-111-0": _PLAN, "tg-999-0": {"id": "broken"}},
    },
    "claude_login": {"issued_at": _LOGIN},
    "something_new": {"x": 1},
}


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
async def at_0003(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Database]:
    """A database at revision 0003, the process's database: a fresh SQLite file, or a
    fresh PostgreSQL database dropped afterwards."""
    if request.param == "sqlite":
        database = Database(f"sqlite+aiosqlite:///{tmp_path / 'aug.db'}")
        try:
            await _upgrade(database, "0003")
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
        await _upgrade(database, "0003")
        monkeypatch.setattr(database_module, "_database", database)
        yield database
    finally:
        await database.dispose()
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setattr("aug.utils.data.DATA_DIR", path)
    return path


@pytest.fixture
def state_file(data_dir: Path) -> Path:
    path = data_dir / "state.json"
    path.write_text(json.dumps(_STATE, indent=2))
    return path


# ── the import ───────────────────────────────────────────────────────────────


async def test_imports_every_area_of_state_json(
    at_0003: Database, state_file: Path, caplog: pytest.LogCaptureFixture
) -> None:
    await conversations.set_agent("tg-111", "telegram", "v13_kimi")
    await conversations.bump_session("tg-111", "telegram")
    before = state_file.read_bytes()

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        await at_0003.migrate()

    assert state_file.read_bytes() == before
    assert await _revision(at_0003) == database_module._head_revision()

    # Jobs: from "jobs" (the legacy consolidation key is ignored next to it).
    assert await _last_run("dream_light") == datetime.fromisoformat(_LIGHT)
    assert await service_state.get("job:dream_deep") == {"finished_at": "2026-11-08T04:00:05+00:00"}
    assert await service_state.get("job:never") is None

    # Locations: several users, unix floats as UTC, 0.0 as NULL, a bad user skipped.
    users = await locations.users("tg-111")
    assert list(users) == ["7", "8"]
    seven = users["7"]
    assert (seven.latitude, seven.longitude) == (51.5, -0.12)
    assert seven.updated_at == datetime.fromtimestamp(_T, UTC)
    assert seven.reported_at == datetime.fromtimestamp(_T - 30, UTC)
    assert seven.live_until == datetime.fromtimestamp(_T + 3600, UTC)
    assert users["8"].latitude == 48.85  # the old model's lax float
    assert (users["8"].reported_at, users["8"].live_until) == (None, None)
    assert list(await locations.users("tg-222-topic-4")) == ["7"]

    # The throttle: merged into the existing row without losing agent or session.
    row = await conversations.get("tg-111")
    assert (row.agent_version, row.session) == ("v13_kimi", 1)
    assert await locations.throttle("tg-111") == 600
    assert await _column(at_0003, "tg-111", "location_run_at") == datetime.fromtimestamp(
        _T + 5, UTC
    )
    # Defaults (0.0, 300) store nothing: no row made for them.
    assert await conversations.get("tg-222-topic-4") is None
    # A bad throttle skipped, the good run stamp kept, in a new row.
    new = await conversations.get("tg-333")
    assert (new.interface, new.agent_version, new.session) == ("telegram", None, 0)
    assert await locations.throttle("tg-333") == 300
    assert await _column(at_0003, "tg-333", "location_run_at") == datetime.fromtimestamp(_T, UTC)

    # MCP operations in list order; the bad one and the repeated id skipped.
    entries = await service_state.entries("mcp_operation:")
    ops_only = [McpOperation.model_validate(e.value) for e in entries]
    assert [(op.id, op.server_name) for op in ops_only] == [("op2", "postgres"), ("op1", "sentry")]
    assert ops_only[0].thread_id == "tg-111-0"
    plan = McpInstallPlan.model_validate(await service_state.get("mcp_install_plan:tg-111-0"))
    assert plan.args[-1] == "nul� here"  # what PostgreSQL can't store, replaced
    assert plan.credentials[0].target_name == "PGURL"
    assert await service_state.get("mcp_install_plan:tg-999-0") is None

    assert await service_state.get("claude_login") == {"issued_at": _LOGIN}

    warnings = [
        r.getMessage() for r in caplog.records if r.name == _LOGGER and r.levelno == logging.WARNING
    ]
    for part in (
        "locations.tg-111.users.9 is not a location",
        "locations.tg-333.throttle_seconds is not a number",
        "locations.tg-444 is not an object",
        "mcp.operations[2] is not an MCP operation",
        "mcp.operations[3] repeats operation id 'op1'",
        "mcp.install_plans.tg-999-0 is not an install plan",
    ):
        assert any(part in w for w in warnings), part
    assert len(warnings) == 6
    [summary] = [
        r.getMessage() for r in caplog.records if r.name == _LOGGER and r.levelno == logging.INFO
    ]
    assert summary == (
        "Imported 6 service state item(s) (2 job, 2 mcp_operation, 1 mcp_install_plan,"
        " 1 claude_login), 3 location(s) and 2 location throttle(s)"
        f" from {state_file}"
    )
    async with at_0003.connect() as conn:
        assert await conn.run_sync(schema_differences) == []


async def test_the_imported_state_works_as_before(at_0003: Database, state_file: Path) -> None:
    """The running code reads what the import wrote: reconcile resolves the pending
    operation, the throttle holds, the plan resolves without a search."""
    await at_0003.migrate()

    outcomes = await MCPManager().reconcile_operations()
    assert [(o.server_name, o.thread_id) for o in outcomes] == [("postgres", "tg-111-0")]
    assert await locations.claim_run("tg-111", "telegram") is True  # _T + 5 is long past
    assert await locations.claim_run("tg-111", "telegram") is False


async def test_legacy_consolidation_keys_become_job_times(
    at_0003: Database, data_dir: Path
) -> None:
    (data_dir / "state.json").write_text(
        json.dumps({"consolidation": {"last_light_run": _LIGHT, "last_deep_run": ""}})
    )

    await at_0003.migrate()

    assert await _last_run("dream_light") == datetime.fromisoformat(_LIGHT)
    assert await service_state.get("job:dream_deep") is None


@pytest.mark.parametrize(
    "edge",
    [
        "0001-01-01T00:00:00+01:00",  # before datetime.min in UTC
        "9999-12-31T23:59:59-01:00",  # after datetime.max in UTC
    ],
)
async def test_a_time_utc_cannot_hold_skips_its_entry_alone(
    at_0003: Database, data_dir: Path, caplog: pytest.LogCaptureFixture, edge: str
) -> None:
    """It parses, then overflows on the way to UTC: that entry is skipped with a
    warning, the rest imports, the file is untouched."""
    path = data_dir / "state.json"
    path.write_text(
        json.dumps(
            {
                "jobs": {"dream_light": _LIGHT, "dream_deep": edge},
                "claude_login": {"issued_at": edge},
                "mcp": {"operations": [_STATE["mcp"]["operations"][0]]},
            }
        )
    )
    before = path.read_bytes()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        await at_0003.migrate()

    assert path.read_bytes() == before
    assert await _revision(at_0003) == database_module._head_revision()
    assert [e.key for e in await service_state.entries("")] == [
        "job:dream_light",
        "mcp_operation:op2",
    ]
    warnings = [r.getMessage() for r in caplog.records if r.name == _LOGGER]
    assert any("jobs → dream_deep" in w for w in warnings)
    assert any("claude_login.issued_at" in w for w in warnings)
    assert len(warnings) == 2


async def test_a_file_from_before_locations_imports_its_jobs_alone(
    at_0003: Database, data_dir: Path
) -> None:
    """The single-location model's per-chat live_location key is unknown: ignored."""
    (data_dir / "state.json").write_text(
        json.dumps(
            {
                "telegram": {"chats": {"123": {"session": 1, "live_location": {"latitude": 5}}}},
                "jobs": {"dream_light": _LIGHT},
            }
        )
    )

    await at_0003.migrate()

    assert [e.key for e in await service_state.entries("")] == ["job:dream_light"]
    assert await locations.users("tg-123") == {}


@pytest.mark.parametrize("content", [None, "", "  \n"])
async def test_a_missing_or_blank_file_imports_nothing(
    at_0003: Database, data_dir: Path, caplog: pytest.LogCaptureFixture, content: str | None
) -> None:
    if content is not None:
        (data_dir / "state.json").write_text(content)

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        await at_0003.migrate()

    assert await service_state.entries("") == []
    messages = [r.getMessage() for r in caplog.records if r.name == _LOGGER]
    assert messages == (
        []
        if content is None
        else [f"{data_dir / 'state.json'} is blank — nothing imported from it"]
    )


async def test_a_file_that_is_not_an_object_imports_nothing_with_a_warning(
    at_0003: Database, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (data_dir / "state.json").write_text("[1, 2]")

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        await at_0003.migrate()

    assert [r.getMessage() for r in caplog.records if r.name == _LOGGER] == [
        f"{data_dir / 'state.json'} is not a JSON object — nothing imported"
    ]


async def test_invalid_json_fails_the_migration_naming_the_file(
    at_0003: Database, data_dir: Path
) -> None:
    path = data_dir / "state.json"
    path.write_text('{"jobs": {')

    with pytest.raises(MigrationError, match=f"{path} is not valid JSON"):
        await at_0003.migrate()

    assert await _revision(at_0003) == "0003"
    assert "service_state" not in await _tables(at_0003)


@_needs_permissions
async def test_an_unreadable_file_fails_the_migration_naming_it(
    at_0003: Database, state_file: Path
) -> None:
    before = state_file.read_bytes()
    state_file.chmod(0)
    try:
        with pytest.raises(MigrationError, match=f"{state_file} cannot be read"):
            await at_0003.migrate()
        assert await _revision(at_0003) == "0003"
    finally:
        state_file.chmod(0o644)

    assert state_file.read_bytes() == before
    await at_0003.migrate()
    assert await service_state.get("claude_login") == {"issued_at": _LOGIN}


# ── reruns, downgrade, failures ─────────────────────────────────────────────


async def test_a_rerun_keeps_what_the_database_holds(at_0003: Database, state_file: Path) -> None:
    """``alembic_version`` set back by hand: 0004 runs again over its own tables and
    leaves every live value alone."""
    await at_0003.migrate()
    await service_state.put("claude_login", {"issued_at": "2027-01-01T00:00:00+00:00"})
    await locations.record("tg-111", "7", 9.0, 9.0)
    await locations.set_throttle("tg-111", "telegram", 900)
    await service_state.delete("job:dream_deep")
    snapshot = await _all(at_0003)
    async with at_0003.begin() as conn:
        await conn.execute(sa.text("UPDATE alembic_version SET version_num = '0003'"))
    async with at_0003.begin() as conn:
        await conn.execute(sa.text("DELETE FROM service_state WHERE key = 'job:dream_light'"))

    await at_0003.migrate()

    after = await _all(at_0003)
    assert after["locations"] == snapshot["locations"]
    assert after["conversations"] == snapshot["conversations"]
    keys = {row[0]: row[1] for row in after["service_state"]}
    assert keys["claude_login"] == {"issued_at": "2027-01-01T00:00:00+00:00"}
    # Missing keys come back from the file: a rerun imports what is not there.
    assert keys["job:dream_light"] == {"finished_at": _LIGHT}
    assert keys["job:dream_deep"] == {"finished_at": "2026-11-08T04:00:05+00:00"}


async def test_downgrade_drops_the_tables_and_columns_and_upgrade_imports_again(
    at_0003: Database, state_file: Path
) -> None:
    before = state_file.read_bytes()
    await conversations.set_agent("tg-111", "telegram", "v13_kimi")
    await at_0003.migrate()
    imported = await _all(at_0003)

    async with at_0003.connect() as conn:
        await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "0003"))
        await conn.commit()
    assert await _revision(at_0003) == "0003"
    tables = await _tables(at_0003)
    assert "locations" not in tables and "service_state" not in tables
    assert not {"location_run_at", "location_throttle_seconds"} & await _columns(at_0003)
    assert await _column(at_0003, "tg-111", "agent_version") == "v13_kimi"
    assert state_file.read_bytes() == before

    await at_0003.migrate()
    again = await _all(at_0003)
    assert again["locations"] == imported["locations"]
    assert [r[:2] for r in again["service_state"]] == [r[:2] for r in imported["service_state"]]
    assert state_file.read_bytes() == before


@pytest.mark.parametrize("failure", ["after_create", "mid_import", "before_stamp"])
async def test_a_failed_upgrade_leaves_the_database_at_0003(
    at_0003: Database, state_file: Path, failure: str
) -> None:
    """One transaction: a failure at any point leaves 0003 exactly, the file as it was —
    and the next boot imports as if nothing had happened."""
    await conversations.set_agent("tg-111", "telegram", "v13_kimi")
    before = state_file.read_bytes()
    tables_before = await _tables(at_0003)
    columns_before = await _columns(at_0003)

    with _injected(failure), pytest.raises(MigrationError, match="injected"):
        await at_0003.migrate()

    assert await _revision(at_0003) == "0003"
    assert await _tables(at_0003) == tables_before
    assert await _columns(at_0003) == columns_before
    assert state_file.read_bytes() == before

    await at_0003.migrate()
    assert await locations.throttle("tg-111") == 600
    assert len(await service_state.entries("")) == 6


async def test_a_failed_downgrade_leaves_the_database_at_its_head(
    at_0003: Database, state_file: Path
) -> None:
    await at_0003.migrate()
    rows = await _all(at_0003)

    with _injected("before_stamp"), pytest.raises(RuntimeError, match="injected"):
        async with at_0003.connect() as conn:
            await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "0003"))
            await conn.commit()

    assert await _revision(at_0003) == database_module._head_revision()
    assert await _all(at_0003) == rows


# ── helpers ──────────────────────────────────────────────────────────────────


async def _all(database: Database) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of the three tables 0004 writes, in key order."""
    out = {}
    async with database.connect() as conn:
        for name in ("locations", "service_state", "conversations"):
            table = metadata.tables[name]
            rows = await conn.execute(sa.select(table).order_by(*table.primary_key.columns))
            out[name] = [tuple(_utc(v) for v in row) for row in rows]
    return out


async def _column(database: Database, conversation_id: str, column: str) -> Any:
    async with database.connect() as conn:
        value = (
            await conn.execute(
                sa.text(f"SELECT {column} FROM conversations WHERE conversation_id = :id"),
                {"id": conversation_id},
            )
        ).scalar_one()
    if column.endswith("_at") and isinstance(value, str):  # SQLite's raw text
        value = datetime.fromisoformat(value)
    return _utc(value)


async def _upgrade(database: Database, revision: str) -> None:
    async with database.connect() as conn:
        await conn.run_sync(lambda c: command.upgrade(alembic_config(c), revision))
        await conn.commit()


async def _tables(database: Database) -> set[str]:
    async with database.connect() as conn:
        return set(await conn.run_sync(lambda c: sa.inspect(c).get_table_names()))


async def _columns(database: Database) -> set[str]:
    async with database.connect() as conn:
        return {
            c["name"]
            for c in await conn.run_sync(lambda c: sa.inspect(c).get_columns("conversations"))
        }


async def _revision(database: Database) -> str:
    async with database.connect() as conn:
        return (await conn.execute(sa.text("SELECT version_num FROM alembic_version"))).scalar_one()


def _utc(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return value


def _dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)


@contextmanager
def _injected(failure: str) -> Iterator[None]:
    """Make migration runs inside the block fail at ``failure``."""

    def boom(*_: object, **__: object) -> None:
        raise RuntimeError(f"injected failure {failure}")

    seen = 0

    def after_first_import(conn: object, cursor: object, statement: str, *_: object) -> None:
        nonlocal seen
        if statement.lstrip().upper().startswith(("INSERT INTO LOCATIONS", "UPDATE CONVERSATIONS")):
            seen += 1
            boom()

    with pytest.MonkeyPatch.context() as patch:
        if failure == "after_create":
            create_table = op.create_table

            def then_fail(*args: Any, **kwargs: Any) -> Any:
                create_table(*args, **kwargs)
                boom()

            patch.setattr(op, "create_table", then_fail)
        elif failure == "mid_import":
            # service_state's rows are in by then: the locations' INSERT fails.
            sa.event.listen(sa.engine.Engine, "before_cursor_execute", after_first_import)
        else:
            patch.setattr(HeadMaintainer, "update_to_step", boom)
        try:
            yield
        finally:
            if failure == "mid_import":
                sa.event.remove(sa.engine.Engine, "before_cursor_execute", after_first_import)
                assert seen >= 1
