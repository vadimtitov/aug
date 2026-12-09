"""Migration 0002: ``conversations`` from the REST ``threads`` table, settings.json and
state.json — on SQLite, and on PostgreSQL when TEST_POSTGRES_URL is set.

Each test starts from a database at 0001 (``threads`` still there) and a data dir of
its own, then migrates to the newest revision as AUG's boot does.
"""

import json
import logging
import os
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import asyncpg
import pytest
import sqlalchemy as sa
from alembic import command
from sqlalchemy import make_url

from aug.api.interfaces.rest import RestApiInterface
from aug.api.interfaces.telegram.interface import TelegramInterface
from aug.api.interfaces.telegram.utils import get_context_id
from aug.core.registry import NEW_CONVERSATION_PROFILE
from aug.storage import Database, MigrationError
from aug.storage import database as database_module
from aug.storage.database import alembic_config
from aug.storage.schema import metadata

_SERVER_URL = os.environ.get("TEST_POSTGRES_URL")

_T1 = datetime(2026, 3, 1, 9, 30, tzinfo=UTC)
_T2 = datetime(2026, 3, 2, 18, 0, tzinfo=UTC)

_threads = sa.table(
    "threads",
    sa.column("thread_id", sa.Text()),
    sa.column("agent_version", sa.Text()),
    sa.column("created_at", sa.DateTime(timezone=True)),
    sa.column("updated_at", sa.DateTime(timezone=True)),
)

# A realistic settings.json from before 0002: selections, "default" (no selection),
# a group and one of its topics, REST chats, entries of the wrong shape, an id of no
# known interface, and the legacy telegram.chats shape.
_SETTINGS = {
    "conversations": {
        "tg-111": {"agent": "v13_kimi"},
        "tg-222": {"agent": "default"},
        "tg--100": {"agent": "v13_glm"},
        "tg--100-topic-7": {"agent": "v15_claude_code"},
        "tg--100-topic-8": {},
        "rest-legacy": {"agent": "v11_kimi"},
        "rest-abc": {"agent": "v13_glm"},  # the threads row wins
        "odd-key": {"agent": "v13_kimi"},
        "tg-bad": "v13_kimi",
        "tg-badagent": {"agent": 5},
    },
    "telegram": {
        "chats": {
            "333": {"agent": "v9_claude"},
            "111": {"agent": "v1"},  # tg-111 has an entry: ignored
            "222": {"agent": "v2"},  # tg-222 has one too, if only "default": ignored
            "444": {"agent": "default"},
            "777": {"session": 4},  # no agent here (sessions are state.json's)
        }
    },
    "tools": {"bash": {"blacklist": ["rm -rf /"]}},
}

_STATE = {
    "telegram": {
        "chats": {
            "111": {"session": 3},
            "555": {"session": 2},
            "666": {"session": "x"},
            "888": {"session": -1},
            "333": {},
        }
    },
    "jobs": {"dream_light": "2999-01-01T00:00:00+00:00"},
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
async def at_0001(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Database]:
    """A database at revision 0001: a fresh SQLite file, or a fresh PostgreSQL
    database dropped afterwards."""
    if request.param == "sqlite":
        database = Database(f"sqlite+aiosqlite:///{tmp_path / 'aug.db'}")
        try:
            await _upgrade(database, "0001")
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
        await _upgrade(database, "0001")
        yield database
    finally:
        await database.dispose()
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The data dir the migration reads settings.json and state.json from."""
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setattr("aug.utils.data.DATA_DIR", path)
    return path


async def test_imports_threads_settings_and_sessions(
    at_0001: Database, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    await _add_threads(at_0001, ("abc", "v13_kimi", _T1, _T2), ("legacy", "v13_kimi", _T1, _T1))
    files = _write(data_dir, settings=_SETTINGS, state=_STATE)
    before = datetime.now(UTC)

    with caplog.at_level(logging.WARNING):
        await at_0001.migrate()

    rows = await _conversations(at_0001)
    assert {key: _shape(row) for key, row in rows.items()} == {
        # threads: interface rest_api, timestamps kept, ahead of settings.json
        "rest-abc": ("rest_api", "v13_kimi", 0),
        "rest-legacy": ("rest_api", "v13_kimi", 0),
        # settings.json conversations ("default", {} and the malformed ones skipped)
        "tg-111": ("telegram", "v13_kimi", 3),
        "tg--100": ("telegram", "v13_glm", 0),
        "tg--100-topic-7": ("telegram", "v15_claude_code", 0),
        "odd-key": ("unknown", "v13_kimi", 0),
        # legacy telegram.chats agent, where conversations had no entry
        "tg-333": ("telegram", "v9_claude", 0),
        # state.json: a chat with only a session
        "tg-555": ("telegram", None, 2),
    }
    assert (rows["rest-abc"]["created_at"], rows["rest-abc"]["updated_at"]) == (_T1, _T2)
    assert all(rows["tg-555"][key] >= before for key in ("created_at", "updated_at"))

    warned = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    for key in ("conversations.tg-bad ", "conversations.tg-badagent.", "chats.666.", "chats.888."):
        assert key in warned
    assert "odd-key" in warned

    # The files were only read, and threads is gone.
    assert _read(data_dir) == files
    assert "threads" not in await _tables(at_0001)
    assert await _revision(at_0001) == "0002"


async def test_no_files_imports_the_threads_alone(at_0001: Database, data_dir: Path) -> None:
    await _add_threads(at_0001, ("abc", "v13_kimi", _T1, _T2))

    await at_0001.migrate()

    assert {k: _shape(r) for k, r in (await _conversations(at_0001)).items()} == {
        "rest-abc": ("rest_api", "v13_kimi", 0)
    }
    assert list(data_dir.iterdir()) == []


async def test_files_without_the_keys_import_nothing(at_0001: Database, data_dir: Path) -> None:
    files = _write(data_dir, settings={"tools": {}}, state={"jobs": {}})

    await at_0001.migrate()

    assert await _conversations(at_0001) == {}
    assert _read(data_dir) == files


async def test_blank_files_import_nothing(at_0001: Database, data_dir: Path) -> None:
    (data_dir / "settings.json").write_text("\n")
    (data_dir / "state.json").write_text("")

    await at_0001.migrate()

    assert await _conversations(at_0001) == {}


@pytest.mark.parametrize("name", ["settings.json", "state.json"])
async def test_malformed_json_fails_naming_the_file(
    at_0001: Database, data_dir: Path, name: str
) -> None:
    await _add_threads(at_0001, ("abc", "v13_kimi", _T1, _T2))
    files = _write(data_dir, settings=_SETTINGS, state=_STATE)
    (data_dir / name).write_text('{"conversations": {')
    files[name] = (data_dir / name).read_bytes()

    with pytest.raises(MigrationError, match=f"{data_dir / name} is not valid JSON"):
        await at_0001.migrate()

    # Nothing changed: still 0001, threads and its row there, no conversations.
    assert await _revision(at_0001) == "0001"
    tables = await _tables(at_0001)
    assert "threads" in tables
    assert "conversations" not in tables
    assert _read(data_dir) == files


async def test_wrong_top_level_shapes_are_skipped(
    at_0001: Database, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(
        data_dir,
        settings={"conversations": ["tg-1"], "telegram": {"chats": "x"}},
        state={"telegram": 7},
    )

    with caplog.at_level(logging.WARNING):
        await at_0001.migrate()

    assert await _conversations(at_0001) == {}
    warned = " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "'conversations' is not an object" in warned
    assert "settings.json: 'telegram.chats' is not an object" in warned
    assert "state.json: 'telegram.chats' is not an object" in warned


async def test_rows_already_in_conversations_are_kept(at_0001: Database, data_dir: Path) -> None:
    """Inspect before create: a conversations table that exists keeps its rows."""
    async with at_0001.begin() as conn:
        await conn.run_sync(metadata.tables["conversations"].create)
        await conn.execute(
            sa.insert(metadata.tables["conversations"]).values(
                conversation_id="tg-111",
                interface="telegram",
                agent_version="mine",
                session=9,
                created_at=_T1,
                updated_at=_T1,
            )
        )
    _write(data_dir, settings=_SETTINGS, state=_STATE)

    await at_0001.migrate()

    rows = await _conversations(at_0001)
    assert _shape(rows["tg-111"]) == ("telegram", "mine", 9)
    assert _shape(rows["tg-555"]) == ("telegram", None, 2)


async def test_downgrade_restores_threads_and_upgrade_imports_again(
    at_0001: Database, data_dir: Path
) -> None:
    await _add_threads(at_0001, ("abc", "v13_kimi", _T1, _T2))
    files = _write(data_dir, settings=_SETTINGS, state=_STATE)
    await at_0001.migrate()
    imported = await _conversations(at_0001)

    async with at_0001.connect() as conn:
        await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "0001"))
        await conn.commit()

    assert await _revision(at_0001) == "0001"
    assert "conversations" not in await _tables(at_0001)
    # The REST rows with an agent version, under their thread ids.
    async with at_0001.connect() as conn:
        threads = (await conn.execute(sa.select(_threads).order_by("thread_id"))).all()
    assert [
        (t.thread_id, t.agent_version, _utc(t.created_at), _utc(t.updated_at)) for t in threads
    ] == [
        ("abc", "v13_kimi", _T1, _T2),
        (
            "legacy",
            "v11_kimi",
            imported["rest-legacy"]["created_at"],
            imported["rest-legacy"]["updated_at"],
        ),
    ]
    assert _read(data_dir) == files

    await at_0001.migrate()

    again = await _conversations(at_0001)
    assert {k: _shape(r) for k, r in again.items()} == {k: _shape(r) for k, r in imported.items()}
    assert (again["rest-abc"]["created_at"], again["rest-abc"]["updated_at"]) == (_T1, _T2)


async def test_imported_files_resolve_as_the_files_did(
    at_0001: Database, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the import, every chat runs where the files had it: "default" means
    NEW_CONVERSATION_PROFILE, a topic without a selection its group's, a /clear-ed DM
    its session's thread, a REST thread its bound agent."""
    await _add_threads(at_0001, ("abc", "v13_kimi", _T1, _T2))
    _write(data_dir, settings=_SETTINGS, state=_STATE)
    await at_0001.migrate()
    monkeypatch.setattr(database_module, "_database", at_0001)
    telegram, rest = TelegramInterface(), RestApiInterface()

    assert await telegram.get_agent_version("tg-222-0") == NEW_CONVERSATION_PROFILE
    assert await telegram.get_agent_version("tg-444-0") == NEW_CONVERSATION_PROFILE
    assert await telegram.get_agent_version("tg--100-topic-8") == "v13_glm"
    assert await telegram.get_agent_version("tg--100-topic-9") == "v13_glm"
    assert await telegram.get_agent_version("tg--100-topic-7") == "v15_claude_code"
    assert await telegram.get_agent_version("tg-333-0") == "v9_claude"
    assert await get_context_id(111, None) == "tg-111-3"
    assert await telegram.get_agent_version(await get_context_id(111, None)) == "v13_kimi"
    assert await get_context_id(555, None) == "tg-555-2"
    assert await get_context_id(666, None) == "tg-666-0"  # its malformed counter was skipped
    assert await rest.get_agent_version("abc") == "v13_kimi"


async def _upgrade(database: Database, revision: str) -> None:
    async with database.connect() as conn:
        await conn.run_sync(lambda c: command.upgrade(alembic_config(c), revision))
        await conn.commit()


async def _add_threads(database: Database, *rows: tuple[str, str, datetime, datetime]) -> None:
    async with database.begin() as conn:
        await conn.execute(
            sa.insert(_threads),
            [
                {"thread_id": t, "agent_version": a, "created_at": c, "updated_at": u}
                for t, a, c, u in rows
            ],
        )


async def _conversations(database: Database) -> dict[str, dict[str, Any]]:
    table = metadata.tables["conversations"]
    async with database.connect() as conn:
        rows = (await conn.execute(sa.select(table))).mappings().all()
    return {
        row["conversation_id"]: {
            **row,
            "created_at": _utc(row["created_at"]),
            "updated_at": _utc(row["updated_at"]),
        }
        for row in rows
    }


def _shape(row: dict[str, Any]) -> tuple[str, str | None, int]:
    return row["interface"], row["agent_version"], row["session"]


async def _tables(database: Database) -> set[str]:
    async with database.connect() as conn:
        return set(await conn.run_sync(lambda c: sa.inspect(c).get_table_names()))


async def _revision(database: Database) -> str:
    async with database.connect() as conn:
        return (await conn.execute(sa.text("SELECT version_num FROM alembic_version"))).scalar_one()


def _write(data_dir: Path, *, settings: object, state: object) -> dict[str, bytes]:
    (data_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    (data_dir / "state.json").write_text(json.dumps(state, indent=2))
    return _read(data_dir)


def _read(data_dir: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)
