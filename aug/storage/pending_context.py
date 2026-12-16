"""Pending context: text queued for a session (``pending_context``), shown to the model
at the start of the session's next turn (``Harness.inject_context``).

A turn reads the queue with ``pending``: the newest ``PENDING_CONTEXT_MAX_ENTRIES`` rows
are shown, every older row counts as dropped. Once the turn succeeded, ``delete`` removes
exactly the rows it read (shown and dropped), so rows added while it ran stay for the
next one. ``add`` keeps at most ``PENDING_CONTEXT_MAX_STORED`` rows per session, a
storage bound only (not exact under concurrent adds; never what decides what is shown).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import sqlalchemy as sa

from aug.storage import schema, storable
from aug.storage.database import get_database
from aug.storage.timestamps import now, utc

PENDING_CONTEXT_MAX_ENTRIES = 20
PENDING_CONTEXT_MAX_STORED = 200


@dataclass(frozen=True)
class Entry:
    """One queued piece of context."""

    id: int
    author: str
    text: str
    created_at: datetime


@dataclass(frozen=True)
class Pending:
    """A session's queued context: the entries to show, oldest first, and the ids of
    the older rows that are not shown (dropped)."""

    entries: list[Entry]
    dropped_ids: list[int]

    @property
    def dropped(self) -> int:
        return len(self.dropped_ids)

    @property
    def ids(self) -> list[int]:
        """Every row read: what to delete once the turn that read them succeeded."""
        return [*self.dropped_ids, *(entry.id for entry in self.entries)]


async def add(context_id: str, author: str, text: str) -> None:
    """Queue ``text`` for ``context_id``; past ``PENDING_CONTEXT_MAX_STORED``, the oldest
    rows go."""
    table = schema.PendingContext
    stored_id = storable.text(context_id)
    async with get_database().session() as session, session.begin():
        await session.execute(
            sa.insert(table).values(
                context_id=stored_id,
                author=author,
                text=storable.text(text),
                created_at=await now(session),
            )
        )
        # The oldest row to keep; none (NULL, nothing deleted) while under the bound.
        floor = (
            sa.select(table.id)
            .where(table.context_id == stored_id)
            .order_by(table.id.desc())
            .offset(PENDING_CONTEXT_MAX_STORED - 1)
            .limit(1)
            .scalar_subquery()
        )
        await session.execute(
            sa.delete(table).where(table.context_id == stored_id, table.id < floor),
            execution_options={"synchronize_session": False},
        )


async def pending(context_id: str) -> Pending:
    """What is queued for ``context_id``. Nothing is deleted."""
    table = schema.PendingContext
    statement = (
        sa.select(table).where(table.context_id == storable.text(context_id)).order_by(table.id)
    )
    async with get_database().session() as session:
        rows = list(await session.scalars(statement))
    shown, older = rows[-PENDING_CONTEXT_MAX_ENTRIES:], rows[:-PENDING_CONTEXT_MAX_ENTRIES]
    return Pending(
        entries=[
            Entry(id=r.id, author=r.author, text=r.text, created_at=utc(r.created_at))
            for r in shown
        ],
        dropped_ids=[r.id for r in older],
    )


async def delete(context_id: str, ids: Sequence[int]) -> None:
    """Delete the rows ``ids`` of ``context_id`` (those already gone are skipped)."""
    if not ids:
        return
    table = schema.PendingContext
    async with get_database().session() as session, session.begin():
        await session.execute(
            sa.delete(table).where(
                table.context_id == storable.text(context_id), table.id.in_(list(ids))
            ),
            execution_options={"synchronize_session": False},
        )
