"""Helpers the aug.storage tests share across SQLite and PostgreSQL."""

import asyncio
import re
import shutil
from pathlib import Path
from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import (
    Column,
    ColumnElement,
    Connection,
    DateTime,
    MetaData,
    Table,
    Text,
    Uuid,
    func,
    inspect,
    select,
)
from sqlalchemy.ext.asyncio import AsyncSession

from aug.core.transcript import transcripts
from aug.storage import Database, get_database, schema
from aug.storage import database as database_module
from aug.storage.database import MIGRATIONS_DIR, migration_options
from aug.storage.dialects import postgres_only
from aug.storage.schema import metadata

# reminders_pending_idx's WHERE clause as each database reflects it, normalised by
# _normalise().
PENDING_IDX_PREDICATE = {"sqlite": "fired = 0", "postgresql": "fired = false"}

# A quoted string literal or identifier, doubled quotes included.
_QUOTED = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""")


def schema_differences(conn: Connection, target: MetaData = metadata) -> list[Any]:
    """What the database lacks or has beyond ``target``: Alembic's comparison, plus
    every index of ``target`` whose WHERE clause differs from the database's (Alembic
    does not compare index predicates)."""
    context = MigrationContext.configure(conn, opts=migration_options())
    differences: list[Any] = list(compare_metadata(context, target))
    differences.extend(_predicate_differences(conn, target))
    return differences


def index_predicates(conn: Connection, table: str) -> dict[str, str | None]:
    """Index name → its normalised WHERE clause (``None`` for a full index)."""
    return {
        index["name"]: _normalise(
            index.get("dialect_options", {}).get(f"{conn.dialect.name}_where")
        )
        for index in inspect(conn).get_indexes(table)
        if index["name"]
    }


def without(table: str, column: str | None = None, **changes: object) -> MetaData:
    """A copy of ``schema.metadata`` without ``table`` — or, given ``column``, with that
    column's attributes set to ``changes`` (e.g. ``server_default=None``)."""
    copy = MetaData(naming_convention=metadata.naming_convention)
    for name, original in metadata.tables.items():
        if column is None and name == table:
            continue
        original.to_metadata(copy)
    if column is not None:
        target = copy.tables[table].c[column]
        for attribute, value in changes.items():
            setattr(target, attribute, value)
    return copy


def with_widgets() -> MetaData:
    """``schema.metadata`` plus a ``widgets`` table with portable server defaults."""
    copy = MetaData(naming_convention=metadata.naming_convention)
    for original in metadata.tables.values():
        original.to_metadata(copy)
    Table(
        "widgets",
        copy,
        Column("id", Uuid, primary_key=True, server_default=postgres_only("gen_random_uuid()")),
        Column("label", Text, nullable=False),
        Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    )
    return copy


def use_temp_migrations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point Alembic at a copy of AUG's migrations under ``tmp_path``; returns its
    ``versions`` directory, where a test may write or generate further revisions."""
    location = tmp_path / "migrations"
    shutil.copytree(MIGRATIONS_DIR, location, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(database_module, "MIGRATIONS_DIR", location)
    return location / "versions"


def with_index_predicate(index: str, where: ColumnElement[bool]) -> MetaData:
    """A copy of ``schema.metadata`` whose ``index`` has ``where`` as its predicate on
    every dialect."""
    copy = MetaData(naming_convention=metadata.naming_convention)
    for original in metadata.tables.values():
        original.to_metadata(copy)
    for table in copy.tables.values():
        for candidate in table.indexes:
            if candidate.name == index:
                for dialect in ("postgresql", "sqlite"):
                    candidate.dialect_options[dialect]["where"] = where
    return copy


def _predicate_differences(conn: Connection, target: MetaData) -> list[Any]:
    """``("index_predicate", index, in the database, in target)`` for every index of
    ``target`` in the database whose WHERE clause differs."""
    dialect = conn.dialect
    compiler = dialect.ddl_compiler(dialect, None).sql_compiler
    existing = set(inspect(conn).get_table_names())
    differences: list[Any] = []
    for table in target.tables.values():
        if table.name not in existing:
            continue
        reflected = index_predicates(conn, table.name)
        for index in table.indexes:
            if index.name not in reflected:
                continue  # a missing index is Alembic's to report
            where = index.dialect_options[dialect.name].get("where")
            expected = (
                None
                if where is None
                else _normalise(compiler.process(where, include_table=False, literal_binds=True))
            )
            if reflected[index.name] != expected:
                differences.append(("index_predicate", index.name, reflected[index.name], expected))
    return differences


def _normalise(predicate: object) -> str | None:
    """A WHERE clause as text, without the outer parentheses and spacing PostgreSQL
    adds when it reflects one. Keyword case and whitespace are normalised outside
    quotes only: ``'A'`` and ``'a'``, or ``"Kind"`` and ``"kind"``, stay different."""
    if predicate is None:
        return None
    # split() with one capturing group alternates: unquoted, quoted, unquoted, …
    parts = _QUOTED.split(str(predicate))
    text = "".join(
        part if index % 2 else re.sub(r"\s+", " ", part).lower() for index, part in enumerate(parts)
    ).strip()
    while _wrapped_in_parentheses(text):
        text = text[1:-1].strip()
    return text


def _wrapped_in_parentheses(text: str) -> bool:
    """``(a = 1)`` yes; ``(a = 1) and (b = 2)`` no."""
    if not text.startswith("("):
        return False
    depth = 0
    for position, char in enumerate(text):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if depth == 0:
            return position == len(text) - 1
    return False


def duplicate_name_error(database: Database, name: str) -> str:
    """The driver's text for a second task called ``name``: asyncpg's as AUG's tools
    reported it before SQLAlchemy, or sqlite3's."""
    if database.engine.dialect.name == "postgresql":
        return (
            'duplicate key value violates unique constraint "scheduled_tasks_name_key"\n'
            f"DETAIL:  Key (name)=({name}) already exists."
        )
    return "UNIQUE constraint failed: scheduled_tasks.name"


def missing_tasks_table_error(database: Database) -> str:
    """The driver's text for a query on ``scheduled_tasks`` once the table is gone."""
    if database.engine.dialect.name == "postgresql":
        return 'relation "scheduled_tasks" does not exist'
    return "no such table: scheduled_tasks"


def assert_no_sql_leak(text: str) -> None:
    """``text`` carries none of SQLAlchemy's error dump: statement, parameters, link."""
    for marker in ("[SQL:", "[parameters:", "sqlalche.me", "INSERT INTO", "SELECT "):
        assert marker not in text, f"{marker!r} leaked into {text!r}"


async def drop_tasks_table(database: Database) -> None:
    """Make every task query fail in the database itself (not in AUG)."""
    async with database.begin() as conn:
        await conn.exec_driver_sql("DROP TABLE scheduled_tasks")


def slow_session_close(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Every session takes ``seconds`` to close: SQLAlchemy waits for that even when
    the task closing it is cancelled (``_run_to_completion``), as for a rollback a
    hung database never answers."""
    close = AsyncSession.close

    async def slow_close(self: AsyncSession) -> None:
        await asyncio.sleep(seconds)
        await close(self)

    monkeypatch.setattr(AsyncSession, "close", slow_close)


async def transcript_records(conversation_id: str) -> list[dict[str, Any]]:
    """The conversation's ``events`` rows, in order, each in the shape of the old
    transcript file's line: ``at``, ``event`` (its kind), ``context_id``, then its data.
    Once the transcript writer has written what is queued."""
    assert await transcripts.flush(5), "the transcript writer did not catch up"
    table = schema.Event
    async with get_database().session() as session:
        rows = await session.scalars(
            select(table).where(table.conversation_id == conversation_id).order_by(table.id)
        )
        return [
            {"at": row.at, "event": row.kind, "context_id": row.context_id, **row.data}
            for row in rows
        ]
