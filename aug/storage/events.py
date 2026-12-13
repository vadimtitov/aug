"""Events: AUG's append-only record of every turn (``events``).

One row per record, in append order (``id``): a turn started (``turn_started``) or
ended (``turn_ended``), a tool started (``tool_started``), an approval asked for
(``approval_requested``) or answered (``approval_resolved``), a file sent
(``file_sent``), what the reflexes did (``reflexed``), a user message that joined the
turn in flight (``injected``). Each belongs to a conversation
(``BaseInterface.conversation_id``) and to the session it happened in (its
``context_id``); everything else the record says is its ``data``.

``data`` is stored exactly as ``json.dumps(..., default=str)`` would have written it
(a ``Path`` or a ``datetime`` becomes its string, a tuple a list), then made storable:
PostgreSQL refuses NUL in text and JSON, and a lone UTF-16 surrogate cannot be encoded,
so both become U+FFFD in every string, keys included; a non-finite float, which JSON
cannot hold, becomes its name (``"NaN"``, ``"Infinity"``, ``"-Infinity"``): see
``aug/storage/storable.py``.
"""

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa

from aug.storage import schema, storable
from aug.storage.database import get_database
from aug.storage.timestamps import utc

# How far back recent_messages looks: the conversation's last this many records, of any
# session and any kind. The old reader took the transcript file's last 256 KB; at the
# ~700 bytes a production record averages, that held about this many records.
RECENT_WINDOW = 400
# The records recent_messages returns.
_MESSAGE_KINDS = ("turn_started", "turn_ended", "injected")

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    """One record of a turn."""

    id: int
    conversation_id: str
    context_id: str
    kind: str
    at: datetime
    data: dict[str, Any]


@dataclass(frozen=True)
class NewEvent:
    """A record not yet stored (``prepare``): storable as it is, and stamped."""

    conversation_id: str
    context_id: str
    kind: str
    at: datetime
    data: dict[str, Any]


def prepare(conversation_id: str, context_id: str, kind: str, data: dict[str, Any]) -> NewEvent:
    """The record, made storable and stamped with the time it was made — not
    ``timestamps.now``: a record queued behind a slow database keeps the time it
    happened.  Raises what ``json.dumps`` raises for ``data`` it cannot serialise."""
    return NewEvent(
        conversation_id=storable_id(conversation_id),
        context_id=storable.text(context_id),
        kind=storable.text(kind),
        at=datetime.now(UTC),
        data=storable.json_value(json.loads(json.dumps(data, ensure_ascii=False, default=str))),
    )


# Called with the events each insert stored, once committed (``add_listener``).
Listener = Callable[[Sequence[Event]], None]
_listeners: list[Listener] = []


def add_listener(listener: Listener) -> None:
    """Call ``listener`` with every batch of events stored from now on, in this
    process, after its commit.  It runs inside the write, so it must only take note
    (never wait or do real work); what it raises is logged, never the write's.  Batches
    of concurrent writes may reach it out of id order."""
    _listeners.append(listener)


def remove_listener(listener: Listener) -> None:
    """Stop calling ``listener``; nothing if it is not registered."""
    if listener in _listeners:
        _listeners.remove(listener)


async def insert(records: Sequence[NewEvent]) -> list[Event]:
    """Store ``records``, in their order, after every event already stored: one
    INSERT, its own short transaction.  Then tells the listeners (``add_listener``).
    The events stored, by id."""
    if not records:
        return []
    rows = [
        {
            "conversation_id": r.conversation_id,
            "context_id": r.context_id,
            "kind": r.kind,
            "at": r.at,
            "data": r.data,
        }
        for r in records
    ]
    # Whole rows back, not just ids: matching ids to records by position would need
    # sort_by_parameter_order, which SQLite runs as one statement per row.
    statement = sa.insert(schema.Event).returning(schema.Event)
    async with get_database().session() as session, session.begin():
        stored = sorted(
            (_record(row) for row in await session.scalars(statement, rows)), key=lambda e: e.id
        )
    for listener in list(_listeners):
        try:
            listener(stored)
        except Exception:
            logger.warning("events listener failed", exc_info=True)
    return stored


async def append(conversation_id: str, context_id: str, kind: str, data: dict[str, Any]) -> None:
    """Record ``kind`` with ``data`` for session ``context_id`` of the conversation, at
    the current time, after every event already recorded."""
    await insert([prepare(conversation_id, context_id, kind, data)])


async def recent_messages(conversation_id: str, context_id: str, n: int) -> list[Event]:
    """The last ``n`` messages of session ``context_id``, oldest first: its
    ``turn_started``, ``injected`` and ``turn_ended`` records with a non-empty
    ``text``, from turns someone was there for (``attended`` of the turn's
    ``turn_started``, true when absent; a turn that began before the window counts as
    attended).  A follow-up turn's ``turn_started`` (``follow_up``) is left out: its
    text is the turn's leftover ``injected`` messages, already there.

    Looks only at the conversation's last ``RECENT_WINDOW`` records, every session's,
    then filters by session — as the old reader took the conversation file's tail, so
    a long history costs no more than a short one (see docs/design/storage.md,
    "Events").  The ids are made storable as ``append`` makes them.
    """
    if n <= 0:
        return []
    table = schema.Event
    window = (
        sa.select(table.id)
        .where(table.conversation_id == storable_id(conversation_id))
        .order_by(table.id.desc())
        .limit(RECENT_WINDOW)
    )
    statement = (
        sa.select(table)
        .where(
            table.id.in_(window.scalar_subquery()),
            table.context_id == storable_id(context_id),
            table.kind.in_(_MESSAGE_KINDS),
        )
        .order_by(table.id)
    )
    async with get_database().session() as session:
        rows = list(await session.scalars(statement))
    found: list[Event] = []
    attended = True  # of the turn the records being read belong to
    for row in rows:
        if row.kind == "turn_started":
            attended = row.data.get("attended", True) is not False
            if row.data.get("follow_up"):
                continue
        if attended and row.data.get("text"):
            found.append(_record(row))
    return found[-n:]


async def batch_after(after_id: int, kinds: Sequence[str], limit: int) -> list[Event]:
    """Up to ``limit`` events of ``kinds``, of every conversation, with an id above
    ``after_id``, oldest first: a whole table read a batch at a time."""
    table = schema.Event
    statement = (
        sa.select(table)
        .where(table.id > after_id, table.kind.in_(kinds))
        .order_by(table.id)
        .limit(limit)
    )
    async with get_database().session() as session:
        return [_record(row) for row in await session.scalars(statement)]


async def get_many(event_ids: Sequence[int]) -> list[Event]:
    """The events among ``event_ids`` that exist, oldest first."""
    if not event_ids:
        return []
    table = schema.Event
    statement = sa.select(table).where(table.id.in_(list(event_ids))).order_by(table.id)
    async with get_database().session() as session:
        return [_record(row) for row in await session.scalars(statement)]


async def conversation_batch(
    conversation_id: str,
    kinds: Sequence[str],
    limit: int,
    *,
    before_id: int | None = None,
    after_id: int | None = None,
) -> list[Event]:
    """Up to ``limit`` of the conversation's events of ``kinds``, every session's, in
    the direction read: with ``before_id`` (or neither) the newest below it first, with
    ``after_id`` the oldest above it first."""
    table = schema.Event
    statement = sa.select(table).where(
        table.conversation_id == storable_id(conversation_id), table.kind.in_(kinds)
    )
    if after_id is not None:
        statement = statement.where(table.id > after_id).order_by(table.id)
    else:
        if before_id is not None:
            statement = statement.where(table.id < before_id)
        statement = statement.order_by(table.id.desc())
    async with get_database().session() as session:
        return [_record(row) for row in await session.scalars(statement.limit(limit))]


async def last_turn_started(conversation_id: str, context_id: str, before_id: int) -> Event | None:
    """Session ``context_id``'s last ``turn_started`` below ``before_id``: the turn an
    event of that session with id ``before_id`` belongs to, if it is not one itself."""
    table = schema.Event
    statement = (
        sa.select(table)
        .where(
            table.conversation_id == storable_id(conversation_id),
            table.context_id == storable_id(context_id),
            table.kind == "turn_started",
            table.id < before_id,
        )
        .order_by(table.id.desc())
        .limit(1)
    )
    async with get_database().session() as session:
        row = await session.scalar(statement)
    return _record(row) if row is not None else None


def storable_id(value: str) -> str:
    """The id ``value`` as it is stored (NUL and lone surrogates as U+FFFD): the one key
    a conversation or a session has, whichever way it was spelled."""
    return storable.text(value)


def _record(row: schema.Event) -> Event:
    return Event(
        id=row.id,
        conversation_id=row.conversation_id,
        context_id=row.context_id,
        kind=row.kind,
        at=utc(row.at),
        data=row.data,
    )
