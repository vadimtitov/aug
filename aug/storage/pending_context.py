"""Pending context: text queued for a session (``pending_context``), shown to the model
at the start of the session's next turn (``Harness.inject_context``).

A session keeps at most ``PENDING_CONTEXT_MAX_ENTRIES`` rows: an ``add`` past that
deletes the oldest, and the oldest row left counts them (its ``dropped``), so the next
turn can say how many it never saw. Rows are read with ``pending`` and deleted, once
the turn that showed them succeeded, with ``delete``: only those, so rows added while
the turn ran stay for the next one.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import sqlalchemy as sa

from aug.storage import schema, storable
from aug.storage.database import get_database
from aug.storage.timestamps import now, utc

PENDING_CONTEXT_MAX_ENTRIES = 20


@dataclass(frozen=True)
class Entry:
    """One queued piece of context."""

    id: int
    author: str
    text: str
    created_at: datetime


@dataclass(frozen=True)
class Pending:
    """A session's queued context, oldest first, and how many older entries were
    dropped before it."""

    entries: list[Entry]
    dropped: int


async def add(context_id: str, author: str, text: str) -> None:
    """Queue ``text`` for ``context_id``; past the cap, the oldest rows go."""
    table = schema.PendingContext
    stored_id = storable.text(context_id)
    async with get_database().session() as session, session.begin():
        stamp = await now(session)
        await session.execute(
            sa.insert(table).values(
                context_id=stored_id,
                author=author,
                text=storable.text(text),
                created_at=stamp,
            )
        )
        rows = (
            await session.execute(
                sa.select(table.id, table.dropped)
                .where(table.context_id == stored_id)
                .order_by(table.id)
                .with_for_update()
            )
        ).all()
        excess = len(rows) - PENDING_CONTEXT_MAX_ENTRIES
        if excess <= 0:
            return
        gone, oldest = rows[:excess], rows[excess]
        await session.execute(
            sa.delete(table).where(table.id.in_([r.id for r in gone])),
            execution_options={"synchronize_session": False},
        )
        await session.execute(
            sa.update(table)
            .where(table.id == oldest.id)
            .values(dropped=table.dropped + excess + sum(r.dropped for r in gone)),
            execution_options={"synchronize_session": False},
        )


async def pending(context_id: str) -> Pending:
    """What is queued for ``context_id``, oldest first. Nothing is deleted."""
    table = schema.PendingContext
    statement = (
        sa.select(table).where(table.context_id == storable.text(context_id)).order_by(table.id)
    )
    async with get_database().session() as session:
        rows = list(await session.scalars(statement))
    return Pending(
        entries=[
            Entry(id=r.id, author=r.author, text=r.text, created_at=utc(r.created_at)) for r in rows
        ],
        dropped=sum(r.dropped for r in rows),
    )


async def delete(ids: Sequence[int]) -> None:
    """Delete the rows ``ids`` (those already gone are skipped)."""
    if not ids:
        return
    table = schema.PendingContext
    async with get_database().session() as session, session.begin():
        await session.execute(
            sa.delete(table).where(table.id.in_(list(ids))),
            execution_options={"synchronize_session": False},
        )
