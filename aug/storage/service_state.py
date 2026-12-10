"""Service state: small runtime state the app writes for itself (``service_state``).

One row per item, keyed by name, its value a JSON object. Independent items are
separate rows, so writing one never rewrites another. Every key in use, and what its
value holds (owned by the module named; it validates what it reads):

====================================  ==================================================
``job:<name>``                         ``{"finished_at": iso}``: when background job
                                       ``<name>`` last finished (``aug/core/jobs.py``)
``mcp_operation:<id>``                 an MCP install/remove operation, tracked across
                                       the restart it triggers (``McpOperation``,
                                       ``aug/core/mcp/manager.py``)
``mcp_install_plan:<thread_id>``       the install plan awaiting approval in that
                                       conversation (``McpInstallPlan``,
                                       ``aug/core/mcp/install.py``)
``claude_login``                       ``{"issued_at": iso}``: the Claude login made
                                       through /claude_login
                                       (``aug/core/harness/claude_code/login.py``)
====================================  ==================================================

Values are plain JSON dicts in and out, made storable on the way in
(``aug/storage/storable.py``: NUL and lone surrogates as U+FFFD, non-finite floats as
their names); so are keys, in every function, so a key finds its row however it was
spelled. ``created_at`` is when the key was first written: ``entries`` lists in that
order, then by key.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import sqlalchemy as sa

from aug.storage import schema, storable
from aug.storage.database import StorageError, get_database
from aug.storage.dialects import insert_for
from aug.storage.timestamps import now, utc

# How often update() reads again after another writer changed or inserted the key
# between its read and its write. The retry's read happens inside the write lock the
# failed write took (SQLite) or the row lock (PostgreSQL), so it sees the last write.
_UPDATE_ATTEMPTS = 3


@dataclass(frozen=True)
class Entry:
    """One item and its value."""

    key: str
    value: dict[str, Any]
    created_at: datetime
    updated_at: datetime


async def get(key: str) -> dict[str, Any] | None:
    """The value of ``key``, or ``None`` if it has none."""
    async with get_database().session() as session:
        row = await session.get(schema.ServiceState, storable.text(key))
        return row.value if row is not None else None


async def put(key: str, value: dict[str, Any]) -> None:
    """Set ``key`` to ``value``, creating it if it has no row (an upsert; a new key's
    ``created_at`` is now, an existing one keeps its own)."""
    table = schema.ServiceState
    database = get_database()
    async with database.session() as session, session.begin():
        stamp = await now(session)
        statement = insert_for(database.engine.dialect.name)(table).values(
            key=storable.text(key),
            value=storable.json_value(value),
            created_at=stamp,
            updated_at=stamp,
        )
        statement = statement.on_conflict_do_update(
            index_elements=[table.key],
            set_={"value": statement.excluded.value, "updated_at": stamp},
        )
        await session.execute(statement)


async def update(
    key: str, change: Callable[[dict[str, Any] | None], dict[str, Any] | None]
) -> dict[str, Any] | None:
    """Read ``key``, and write what ``change`` makes of its value, as one atomic step:
    ``change(value)`` (``None`` when the key has no row) returns the new value, or
    ``None`` to leave the key as it is. Returns what ``change`` returned, as stored.

    Concurrent updates of one key never lose one another's write: each sees the value
    the previous one wrote. On PostgreSQL the row is locked from the read to the
    commit; on both databases the write only lands if the row is still as read (its
    ``updated_at``, which every write moves strictly forward), else the row is read
    again and ``change`` called again — so ``change`` may run more than once, must be
    quick, and must not await anything.
    """
    table = schema.ServiceState
    stored_key = storable.text(key)
    database = get_database()
    async with database.session() as session, session.begin():
        stamp = await now(session)
        for _ in range(_UPDATE_ATTEMPTS):
            row = (
                await session.execute(
                    sa.select(table.value, table.updated_at)
                    .where(table.key == stored_key)
                    .with_for_update()
                )
            ).first()
            value = change(row.value if row is not None else None)
            if value is None:
                return None
            value = storable.json_value(value)
            if row is not None:
                written = await session.execute(
                    sa.update(table)
                    .where(table.key == stored_key, table.updated_at == row.updated_at)
                    .values(value=value, updated_at=_after(row.updated_at, stamp))
                    .returning(table.key),
                    execution_options={"synchronize_session": False},
                )
            else:
                written = await session.execute(
                    insert_for(database.engine.dialect.name)(table)
                    .values(key=stored_key, value=value, created_at=stamp, updated_at=stamp)
                    .on_conflict_do_nothing(index_elements=[table.key])
                    .returning(table.key)
                )
            if written.first() is not None:
                return value
    raise StorageError(f"service_state {key!r} kept changing under update()")


async def delete(key: str) -> bool:
    """Delete ``key``. ``True`` if it had a row, ``False`` if not."""
    table = schema.ServiceState
    async with get_database().session() as session, session.begin():
        result = await session.execute(
            sa.delete(table).where(table.key == storable.text(key)).returning(table.key),
            execution_options={"synchronize_session": False},
        )
        return result.first() is not None


async def entries(prefix: str) -> list[Entry]:
    """Every item whose key starts with ``prefix`` (case-sensitive, taken literally),
    in the order their keys were first written (``created_at``), then by key."""
    table = schema.ServiceState
    stored_prefix = storable.text(prefix)
    statement = (
        sa.select(table)
        .where(sa.func.substr(table.key, 1, len(stored_prefix)) == stored_prefix)
        .order_by(table.created_at, table.key)
    )
    async with get_database().session() as session:
        rows = await session.scalars(statement)
        return [_entry(row) for row in rows]


def _after(previous: datetime, stamp: datetime) -> datetime:
    """``stamp``, or just after ``previous`` if that is not before it: a row's
    ``updated_at`` only ever moves forward, so it tells whether the row changed."""
    return max(stamp, utc(previous) + timedelta(microseconds=1))


def _entry(row: schema.ServiceState) -> Entry:
    return Entry(
        key=row.key,
        value=row.value,
        created_at=utc(row.created_at),
        updated_at=utc(row.updated_at),
    )
