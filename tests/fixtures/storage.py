"""Helpers the aug.storage tests share across SQLite and PostgreSQL."""

import shutil
from pathlib import Path
from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Column, Connection, DateTime, MetaData, Table, Text, Uuid, func, inspect

from aug.storage import database as database_module
from aug.storage.database import MIGRATIONS_DIR, migration_options
from aug.storage.dialects import postgres_only
from aug.storage.schema import metadata

# reminders_pending_idx's WHERE clause as each database reflects it, normalised by
# _predicate(). Alembic does not compare index predicates, so the tests do.
PENDING_IDX_PREDICATE = {"sqlite": "fired = 0", "postgresql": "fired = false"}


def schema_differences(conn: Connection, target: MetaData = metadata) -> list[Any]:
    """What the database lacks or has beyond ``target``: Alembic's comparison, plus a
    wrong or missing predicate on ``reminders_pending_idx``."""
    context = MigrationContext.configure(conn, opts=migration_options(conn))
    differences: list[Any] = list(compare_metadata(context, target))
    if "reminders" in target.tables and inspect(conn).has_table("reminders"):
        expected = PENDING_IDX_PREDICATE[conn.dialect.name]
        actual = index_predicates(conn, "reminders").get("reminders_pending_idx")
        if actual != expected:
            differences.append(("index_predicate", "reminders_pending_idx", actual, expected))
    return differences


def index_predicates(conn: Connection, table: str) -> dict[str, str | None]:
    """Index name → its normalised WHERE clause (``None`` for a full index)."""
    return {
        index["name"]: _predicate(index.get("dialect_options", {}), conn.dialect.name)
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


def _predicate(options: dict[str, Any], dialect: str) -> str | None:
    where = options.get(f"{dialect}_where")
    if where is None:
        return None
    return str(where).strip().strip("()").strip().lower()
