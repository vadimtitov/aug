"""Events: AUG's append-only record of every turn (``events``).

One row per record, in append order (``id``): a turn started (``turn_started``) or
ended (``turn_ended``), a tool started (``tool_started``), an approval asked for
(``approval_requested``) or answered (``approval_resolved``), a file sent
(``file_sent``), what the reflexes did (``reflexed``). Each belongs to a conversation
(``BaseInterface.conversation_id``) and to the session it happened in (its
``context_id``); everything else the record says is its ``data``.

``data`` is stored exactly as ``json.dumps(..., default=str)`` would have written it
(a ``Path`` or a ``datetime`` becomes its string, a tuple a list), then made storable:
PostgreSQL refuses NUL in text and JSON, and a lone UTF-16 surrogate cannot be encoded,
so both become U+FFFD in every string, keys included; a non-finite float, which JSON
cannot hold, becomes its name (``"NaN"``, ``"Infinity"``, ``"-Infinity"``).
"""

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa

from aug.storage import schema
from aug.storage.database import get_database
from aug.storage.timestamps import utc

# How far back recent_messages looks: the conversation's last this many records, of any
# session and any kind. The old reader took the transcript file's last 256 KB; at the
# ~700 bytes a production record averages, that held about this many records.
RECENT_WINDOW = 400
# The records recent_messages returns.
_MESSAGE_KINDS = ("turn_started", "turn_ended")

# NUL, and any surrogate code point: in a Python str that is always a lone one.
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")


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
    """The record of ``kind`` with ``data`` for session ``context_id`` of the
    conversation, made storable and stamped with the current time: when it happened,
    however long it then waits to be inserted. (Not ``timestamps.now``: nothing compares
    ``at`` with the database's state, and a record queued behind a slow database must
    keep the time it was made.) Raises what ``json.dumps`` raises for ``data`` it
    cannot serialise (``TypeError``, ``ValueError``)."""
    return NewEvent(
        conversation_id=storable_id(conversation_id),
        context_id=_storable(context_id),
        kind=_storable(kind),
        at=datetime.now(UTC),
        data=_storable(json.loads(json.dumps(data, ensure_ascii=False, default=str))),
    )


async def insert(records: Sequence[NewEvent]) -> None:
    """Store ``records``, in their order, after every event already stored: one
    INSERT, its own short transaction."""
    if not records:
        return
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
    async with get_database().session() as session, session.begin():
        await session.execute(sa.insert(schema.Event), rows)


async def append(conversation_id: str, context_id: str, kind: str, data: dict[str, Any]) -> None:
    """Record ``kind`` with ``data`` for session ``context_id`` of the conversation, at
    the current time, after every event already recorded."""
    await insert([prepare(conversation_id, context_id, kind, data)])


async def recent_messages(conversation_id: str, context_id: str, n: int) -> list[Event]:
    """The last ``n`` messages of session ``context_id``, oldest first: its
    ``turn_started`` and ``turn_ended`` records with a non-empty ``text``, from turns
    someone was there for (``attended`` of the turn's ``turn_started``, true when
    absent; a push's or a job's prompt is not something the user said).

    Looks only at the conversation's last ``RECENT_WINDOW`` records — every session's,
    every kind — and then picks the session's messages from them, as the old reader
    took the transcript file's last 256 KB and then filtered it. So a long history
    costs no more than a short one, a session the conversation has long moved on from
    finds nothing, and a turn that began before the window counts as attended. The
    window counts records where the old one counted bytes: about as far back for
    records of average size; further back through big records (long replies, large
    tool arguments), less far through small ones.

    The ids are made storable as ``append`` makes them, so the ids a record was
    appended with find it.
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
        if attended and row.data.get("text"):
            found.append(_record(row))
    return found[-n:]


def storable_id(value: str) -> str:
    """The id ``value`` as it is stored (NUL and lone surrogates as U+FFFD): the one key
    a conversation or a session has, whichever way it was spelled."""
    return _UNSTORABLE.sub("\ufffd", value)


def _storable(value: Any) -> Any:
    """``value`` (JSON-shaped: dicts, lists, strings, numbers…) with every string, keys
    included, cleared of what PostgreSQL cannot store — NUL and lone surrogates become
    U+FFFD — and non-finite floats as their names."""
    if isinstance(value, str):
        return _UNSTORABLE.sub("�", value)
    if isinstance(value, dict):
        return {_storable(key): _storable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_storable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value)
    return value


def _record(row: schema.Event) -> Event:
    return Event(
        id=row.id,
        conversation_id=row.conversation_id,
        context_id=row.context_id,
        kind=row.kind,
        at=utc(row.at),
        data=row.data,
    )
