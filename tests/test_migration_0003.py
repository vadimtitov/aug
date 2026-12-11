"""Migration 0003: ``events`` from data/transcripts/*.jsonl — on SQLite, and on
PostgreSQL when TEST_POSTGRES_URL is set.

Each test starts from a database at 0002 and a data dir of its own, then migrates to
the newest revision as AUG's boot does.
"""

import json
import logging
import os
import tracemalloc
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import asyncpg
import pytest
import sqlalchemy as sa
from alembic import command, op
from alembic.runtime.migration import HeadMaintainer
from sqlalchemy import make_url

from aug.core.transcript import Transcript
from aug.storage import Database, MigrationError, events
from aug.storage import database as database_module
from aug.storage.database import alembic_config
from aug.storage.schema import metadata
from tests.fixtures.storage import schema_differences, transcript_records
from tests.fixtures.transcripts import as_old_records, old_line, old_recent, without_at

_SERVER_URL = os.environ.get("TEST_POSTGRES_URL")
# chmod cannot keep root out.
_needs_permissions = pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
_LOGGER = "aug.storage.migrations.0003"

_T0 = datetime(2026, 11, 3, 8, 0, tzinfo=UTC)
_FILE = {"path": "/app/data/files/a.jpg", "media_type": "image/jpeg", "filename": "a.jpg"}


def _at(minutes: int) -> datetime:
    return _T0 + timedelta(minutes=minutes)


# A realistic Telegram transcript: every kind of record, two sessions, a push nobody was
# there for, unicode (U+2028 among it, which str.splitlines() would split on), a NUL
# and a lone surrogate as the writer escaped them, and the lines a crash or a hand edit
# leaves: a truncated last line, a non-object, records without a usable at, event or
# context_id, and a line with a byte that is not UTF-8 (skipped, never imported with
# the byte replaced).
_TG_LINES: list[str | bytes] = [
    old_line(
        "turn_started",
        "tg-111-0",
        _at(0),
        interface="telegram",
        attended=True,
        user_id="111",
        text="Привет! turn off the kitchen light 💡",
        files=[{**_FILE, "size": 10, "sha256": "ab" * 32}],
    ),
    old_line("reflexed", "tg-111-0", _at(0), notes=["light.turn_off on light.kitchen"]),
    old_line("tool_started", "tg-111-0", _at(1), tool="run_bash", args={"command": "ls\u2028-la"}),
    old_line("approval_requested", "tg-111-0", _at(1), tool="run_bash", operation="ls -la"),
    old_line("approval_resolved", "tg-111-0", _at(2), decision="approved"),
    old_line("file_sent", "tg-111-0", _at(2), **{**_FILE, "size": None, "sha256": None}),
    old_line(
        "turn_ended",
        "tg-111-0",
        _at(3),
        text="Kitchen is off.\x00 日本",
        error=None,
        cancelled=False,
        unconsumed=0,
    ),
    "[1, 2, 3]",
    old_line("turn_started", "tg-111-0", _at(4), text="Scheduled task: weather", attended=False),
    old_line("turn_ended", "tg-111-0", _at(5), text="Sunny.", error=None),
    json.dumps({"event": "turn_started", "context_id": "tg-111-0", "text": "no at"}),
    json.dumps({"at": "yesterday", "event": "turn_started", "context_id": "tg-111-0"}),
    json.dumps({"at": _at(5).isoformat(), "event": 7, "context_id": "tg-111-0"}),
    json.dumps({"at": _at(5).isoformat(), "event": "turn_ended", "context_id": None}),
    # The writer could not have written a lone surrogate itself (UTF-8 can't encode
    # it): only its escape, e.g. from a hand edit.
    old_line("turn_started", "tg-111-1", _at(6), text="lone SURROGATE", attended=True).replace(
        "SURROGATE", "\\ud800 surrogate"
    ),
    b'{"at": "' + _at(7).isoformat().encode() + b'", "event": "turn_ended", '
    b'"context_id": "tg-111-1", "text": "bad \xff byte"}',
    '{"at": "2026-11-03T08:08:00+00:00", "event": "turn_ended", "context_id": "tg-1',
]
_TG_SKIPPED = [8, 11, 12, 13, 14, 16, 17]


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
async def at_0002(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Database]:
    """A database at revision 0002, the process's database: a fresh SQLite file, or a
    fresh PostgreSQL database dropped afterwards."""
    if request.param == "sqlite":
        database = Database(f"sqlite+aiosqlite:///{tmp_path / 'aug.db'}")
        try:
            await _upgrade(database, "0002")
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
        await _upgrade(database, "0002")
        monkeypatch.setattr(database_module, "_database", database)
        yield database
    finally:
        await database.dispose()
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The data dir whose transcripts/ the migration imports."""
    path = tmp_path / "data"
    path.mkdir()
    monkeypatch.setattr("aug.utils.data.DATA_DIR", path)
    return path


@pytest.fixture
def transcripts(data_dir: Path) -> Path:
    """data/transcripts with the realistic files: the Telegram chat above, a REST
    thread, an empty file, and a stem of no known interface."""
    directory = data_dir / "transcripts"
    directory.mkdir()
    _write(directory / "tg-111.jsonl", _TG_LINES)
    _write(
        directory / f"rest-{_REST_ID}.jsonl",
        [
            old_line("turn_started", "rest-ctx", _at(10), interface="rest_api", text="hello"),
            old_line("turn_ended", "rest-ctx", _at(11), text="hi", error=None),
        ],
    )
    (directory / "tg-222.jsonl").write_bytes(b"")
    _write(
        directory / "odd_name_.jsonl",
        [old_line("turn_started", "odd", _at(12), text="sanitised name")],
    )
    (directory / "notes.txt").write_text("not a transcript")
    return directory


_REST_ID = "6f1c2a7e-0d4b-4c39-9a51-2b8d7e3f4a10"


async def test_imports_every_transcript_in_file_and_line_order(
    at_0002: Database, transcripts: Path, caplog: pytest.LogCaptureFixture
) -> None:
    before = _files(transcripts)

    with caplog.at_level(logging.INFO, logger=_LOGGER):
        await at_0002.migrate()

    assert _files(transcripts) == before
    tg = await transcript_records("tg-111")
    assert [{**r, "at": _utc(r["at"])} for r in tg] == [
        _expected(line) for i, line in enumerate(_TG_LINES, 1) if i not in _TG_SKIPPED
    ]
    assert [r["event"] for r in tg] == [
        "turn_started",
        "reflexed",
        "tool_started",
        "approval_requested",
        "approval_resolved",
        "file_sent",
        "turn_ended",
        "turn_started",
        "turn_ended",
        "turn_started",
    ]
    # Sanitised: the NUL and the lone surrogate. The line with a bad byte is skipped.
    assert tg[6]["text"] == "Kitchen is off.\ufffd 日本"
    assert tg[9]["text"] == "lone \ufffd surrogate"
    assert not any("byte" in str(r.get("text")) for r in tg)
    assert tg[2]["args"] == {"command": "ls\u2028-la"}

    assert [r["text"] for r in await transcript_records(f"rest-{_REST_ID}")] == ["hello", "hi"]
    assert [r["text"] for r in await transcript_records("odd_name_")] == ["sanitised name"]
    assert await transcript_records("tg-222") == []

    # Files in name order, lines in order: id order is the files' order.
    async with at_0002.connect() as conn:
        ids = (await conn.execute(sa.text("SELECT conversation_id FROM events ORDER BY id"))).all()
    order = [conversation for (conversation,) in ids]
    assert order == sorted(order, key=lambda c: (f"{c}.jsonl", 0))
    assert len(order) == 10 + 2 + 1

    messages = [(r.levelno, r.getMessage()) for r in caplog.records if r.name == _LOGGER]
    assert messages == [
        (
            logging.WARNING,
            f"Transcript {transcripts / 'tg-111.jsonl'}: skipped 7 malformed line(s):"
            " 8, 11, 12, 13, 14, 16, 17",
        ),
        (logging.INFO, "Imported 13 event(s) from 4 transcript file(s)"),
    ]


async def test_the_imported_history_reads_as_the_old_reader_read_the_file(
    at_0002: Database, transcripts: Path, tmp_path: Path
) -> None:
    """recent_messages on the import finds what the old reader found in the file — the
    file without the lines the import skips (the old reader also took a record with no
    ``at``, the fixture's "no at" line, and the line with a bad byte, decoded with
    U+FFFD), its strings sanitised as the import does."""
    await at_0002.migrate()

    path = tmp_path / "importable.jsonl"
    _write(path, [line for i, line in enumerate(_TG_LINES, 1) if i not in _TG_SKIPPED])
    for context_id in ("tg-111-0", "tg-111-1", "nobody"):
        for n in (0, 1, 2, 4, 50):
            found = await events.recent_messages("tg-111", context_id, n)
            old = old_recent(path, context_id, n)
            assert as_old_records(found) == _storable(without_at(old))
    # As the reflexes see it, through the transcript.
    recent = await Transcript("tg-111").recent("tg-111-0", 4)
    assert [(e.kind, e.data["text"]) for e in recent] == [
        ("turn_started", "Привет! turn off the kitchen light 💡"),
        ("turn_ended", "Kitchen is off.\ufffd 日本"),
    ]


async def test_no_transcripts_directory_imports_nothing(
    at_0002: Database, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        await at_0002.migrate()

    assert await _count(at_0002) == 0
    assert [r.getMessage() for r in caplog.records if r.name == _LOGGER] == [
        "Imported 0 event(s) from 0 transcript file(s)"
    ]
    async with at_0002.connect() as conn:
        assert await conn.run_sync(schema_differences) == []


async def test_a_long_file_keeps_its_order_across_batches(
    at_0002: Database, data_dir: Path
) -> None:
    directory = data_dir / "transcripts"
    directory.mkdir()
    _write(
        directory / "tg-5.jsonl",
        [old_line("tool_started", "tg-5-0", _at(0), tool=f"t{i}", args={}) for i in range(2500)],
    )

    await at_0002.migrate()

    assert [r["tool"] for r in await transcript_records("tg-5")] == [f"t{i}" for i in range(2500)]


async def test_many_malformed_lines_are_counted_and_the_first_few_listed(
    at_0002: Database, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    directory = data_dir / "transcripts"
    directory.mkdir()
    _write(directory / "tg-6.jsonl", ["not json"] * 15 + [old_line("turn_started", "c", text="x")])

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        await at_0002.migrate()

    [warning] = [r.getMessage() for r in caplog.records if r.name == _LOGGER]
    assert warning.endswith(
        ": skipped 15 malformed line(s): 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 and 5 more"
    )
    assert len(await transcript_records("tg-6")) == 1


@_needs_permissions
async def test_an_unreadable_file_fails_the_migration_naming_it(
    at_0002: Database, transcripts: Path
) -> None:
    broken = transcripts / "tg-222.jsonl"
    before = _files(transcripts)
    broken.chmod(0)
    try:
        with pytest.raises(MigrationError, match=f"Transcript {broken} cannot be read"):
            await at_0002.migrate()

        assert await _revision(at_0002) == "0002"
        assert "events" not in await _tables(at_0002)
    finally:
        broken.chmod(0o644)

    assert _files(transcripts) == before
    await at_0002.migrate()
    assert await _count(at_0002) == 13


@_needs_permissions
async def test_an_unreadable_directory_fails_the_migration_naming_it(
    at_0002: Database, transcripts: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Path.glob() would have listed nothing and the import been skipped for good."""
    before = _files(transcripts)
    transcripts.chmod(0)
    try:
        with pytest.raises(
            MigrationError, match=f"Transcript directory {transcripts} cannot be read"
        ):
            await at_0002.migrate()

        assert await _revision(at_0002) == "0002"
        assert "events" not in await _tables(at_0002)
    finally:
        transcripts.chmod(0o755)

    # Fixed: the next boot imports everything.
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        await at_0002.migrate()
    assert await _revision(at_0002) == database_module._head_revision()
    assert await _count(at_0002) == 13
    assert "Imported 13 event(s) from 4 transcript file(s)" in caplog.messages
    assert _files(transcripts) == before


async def test_a_line_that_is_not_utf8_is_skipped_and_reported(
    at_0002: Database, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A valid record with a stray byte, and a last line a crash cut mid-character:
    both skipped and reported, every other line imported, the file untouched."""
    directory = data_dir / "transcripts"
    directory.mkdir()
    cut = old_line("turn_ended", "c", _at(3), text="日本").encode()
    cut = cut[: cut.index("本".encode()) + 1]  # one byte of a three-byte character
    path = directory / "tg-7.jsonl"
    path.write_bytes(
        old_line("turn_started", "c", _at(0), text="first").encode()
        + b"\n"
        + old_line("turn_ended", "c", _at(1), text="stray").encode().replace(b"stray", b"st\xfeay")
        + b"\n"
        + old_line("turn_started", "c", _at(2), text="third ü").encode()
        + b"\n"
        + cut
    )
    before = path.read_bytes()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        await at_0002.migrate()

    assert [r["text"] for r in await transcript_records("tg-7")] == ["first", "third ü"]
    assert caplog.messages == [f"Transcript {path}: skipped 2 malformed line(s): 2, 4"]
    assert path.read_bytes() == before


async def test_the_import_streams_a_large_file(at_0002: Database, data_dir: Path) -> None:
    """Memory does not grow with the file: ~20 MB of transcript, imported with a peak
    far below the file's size (holding it whole, decoded and parsed, took several
    times it)."""
    directory = data_dir / "transcripts"
    directory.mkdir()
    padding = "x" * 2000
    with (directory / "tg-8.jsonl").open("w", encoding="utf-8") as f:
        for i in range(10_000):
            f.write(old_line("tool_started", "c", _at(0), tool=f"t{i}", args={"p": padding}))
            f.write("\n")
    size = (directory / "tg-8.jsonl").stat().st_size

    tracemalloc.start()
    try:
        await at_0002.migrate()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert await _count(at_0002) == 10_000
    assert peak < size / 2, f"peak {peak} bytes importing a {size}-byte file"


async def test_downgrade_drops_events_and_upgrade_imports_again(
    at_0002: Database, transcripts: Path
) -> None:
    before = _files(transcripts)
    await at_0002.migrate()
    imported = await _all(at_0002)

    async with at_0002.connect() as conn:
        await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "0002"))
        await conn.commit()
    assert await _revision(at_0002) == "0002"
    assert "events" not in await _tables(at_0002)
    assert _files(transcripts) == before

    await at_0002.migrate()
    assert [r[1:] for r in await _all(at_0002)] == [r[1:] for r in imported]
    assert _files(transcripts) == before


async def test_a_rerun_over_existing_events_imports_nothing_again(
    at_0002: Database, transcripts: Path
) -> None:
    """``alembic_version`` set back by hand: 0003 runs again over its own table."""
    await at_0002.migrate()
    await events.append("tg-111", "tg-111-1", "turn_started", {"text": "live"})
    rows = await _all(at_0002)
    async with at_0002.begin() as conn:
        await conn.execute(sa.text("UPDATE alembic_version SET version_num = '0002'"))

    await at_0002.migrate()

    assert await _all(at_0002) == rows
    assert await _revision(at_0002) == database_module._head_revision()


@pytest.mark.parametrize("failure", ["after_create", "mid_import", "before_stamp"])
async def test_a_failed_upgrade_leaves_the_database_at_0002(
    at_0002: Database, transcripts: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """One transaction: a failure at any point leaves 0002, no events, the files as
    they were — and the next boot imports as if nothing had happened."""
    before = _files(transcripts)

    with _injected(failure), pytest.raises(MigrationError, match="injected"):
        await at_0002.migrate()

    assert await _revision(at_0002) == "0002"
    assert "events" not in await _tables(at_0002)
    assert _files(transcripts) == before

    await at_0002.migrate()
    assert await _revision(at_0002) == database_module._head_revision()
    assert await _count(at_0002) == 13


async def test_a_failed_downgrade_leaves_the_database_at_0003(
    at_0002: Database, transcripts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    await at_0002.migrate()
    rows = await _all(at_0002)

    with _injected("before_stamp"), pytest.raises(RuntimeError, match="injected"):
        async with at_0002.connect() as conn:
            await conn.run_sync(lambda c: command.downgrade(alembic_config(c), "0002"))
            await conn.commit()

    assert await _revision(at_0002) == database_module._head_revision()
    assert await _all(at_0002) == rows


# ── helpers ──────────────────────────────────────────────────────────────────


def _write(path: Path, lines: list[str | bytes]) -> None:
    """The file as the old writer left it: each line ending in a newline — except a
    truncated last one, cut mid-write."""
    chunks = [line.encode() if isinstance(line, str) else line for line in lines]
    last_is_cut = not chunks[-1].rstrip().endswith(b"}")
    body = b"".join(chunk + b"\n" for chunk in chunks)
    path.write_bytes(body[:-1] if last_is_cut else body)


def _expected(line: str | bytes) -> dict[str, Any]:
    """What the import stores of a well-formed line, in transcript_records' shape."""
    record = json.loads(line)
    record["at"] = datetime.fromisoformat(record["at"])
    return _storable(record)


def _storable(value: Any) -> Any:
    if isinstance(value, str):
        return "".join("\ufffd" if c == "\x00" or 0xD800 <= ord(c) <= 0xDFFF else c for c in value)
    if isinstance(value, dict):
        return {_storable(k): _storable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_storable(v) for v in value]
    return value


def _files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


async def _all(database: Database) -> list[tuple[Any, ...]]:
    table = metadata.tables["events"]
    async with database.connect() as conn:
        rows = await conn.execute(sa.select(table).order_by(table.c.id))
        return [(r.id, r.conversation_id, r.context_id, r.kind, _utc(r.at), r.data) for r in rows]


async def _count(database: Database) -> int:
    async with database.connect() as conn:
        return (await conn.execute(sa.text("SELECT count(*) FROM events"))).scalar_one()


async def _upgrade(database: Database, revision: str) -> None:
    async with database.connect() as conn:
        await conn.run_sync(lambda c: command.upgrade(alembic_config(c), revision))
        await conn.commit()


async def _tables(database: Database) -> set[str]:
    async with database.connect() as conn:
        return set(await conn.run_sync(lambda c: sa.inspect(c).get_table_names()))


async def _revision(database: Database) -> str:
    async with database.connect() as conn:
        return (await conn.execute(sa.text("SELECT version_num FROM alembic_version"))).scalar_one()


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)


@contextmanager
def _injected(failure: str) -> Iterator[None]:
    """Make migration runs inside the block fail at ``failure``."""

    def boom(*_: object, **__: object) -> None:
        raise RuntimeError(f"injected failure {failure}")

    inserts = 0

    def second_insert(conn: object, cursor: object, statement: str, *_: object) -> None:
        nonlocal inserts
        if statement.lstrip().upper().startswith("INSERT INTO EVENTS"):
            inserts += 1
            if inserts == 2:
                boom()

    with pytest.MonkeyPatch.context() as patch:
        if failure == "after_create":
            create_table = op.create_table

            def then_fail(*args: Any, **kwargs: Any) -> Any:
                create_table(*args, **kwargs)
                boom()

            patch.setattr(op, "create_table", then_fail)
        elif failure == "mid_import":
            # On every engine (PostgreSQL migrates on one of its own): the second
            # INSERT into events — the second file's rows — fails.
            sa.event.listen(sa.engine.Engine, "before_cursor_execute", second_insert)
        else:
            patch.setattr(HeadMaintainer, "update_to_step", boom)
        try:
            yield
        finally:
            if failure == "mid_import":
                sa.event.remove(sa.engine.Engine, "before_cursor_execute", second_insert)
                assert inserts >= 2
