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
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import sqlalchemy as sa

from aug.storage import schema
from aug.storage.database import get_database
from aug.storage.timestamps import now, utc

# How far back recent_messages looks: the session's last this many records, whatever
# their kind. About what the old transcript file's 256 KB tail held (~700 bytes a record).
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


async def append(conversation_id: str, context_id: str, kind: str, data: dict[str, Any]) -> None:
    """Record ``kind`` with ``data`` for session ``context_id`` of the conversation, at
    the current time, after every event already recorded."""
    values = {
        "conversation_id": _storable(conversation_id),
        "context_id": _storable(context_id),
        "kind": _storable(kind),
        "data": _storable(json.loads(json.dumps(data, ensure_ascii=False, default=str))),
    }
    async with get_database().session() as session, session.begin():
        await session.execute(sa.insert(schema.Event).values(at=await now(session), **values))


async def recent_messages(conversation_id: str, context_id: str, n: int) -> list[Event]:
    """The last ``n`` messages of session ``context_id``, oldest first: its
    ``turn_started`` and ``turn_ended`` records with a non-empty ``text``, from turns
    someone was there for (``attended`` of the turn's ``turn_started``, true when
    absent; a push's or a job's prompt is not something the user said).

    Looks only at the session's last ``RECENT_WINDOW`` records, so a long history costs
    no more than a short one; a turn that began before them counts as attended.
    """
    if n <= 0:
        return []
    table = schema.Event
    window = (
        sa.select(table.id)
        .where(table.conversation_id == conversation_id, table.context_id == context_id)
        .order_by(table.id.desc())
        .limit(RECENT_WINDOW)
    )
    statement = (
        sa.select(table)
        .where(table.id.in_(window.scalar_subquery()), table.kind.in_(_MESSAGE_KINDS))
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
