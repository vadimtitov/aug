"""Conversations: one row per place a user talks to AUG (``conversations``).

A conversation is keyed by ``BaseInterface.conversation_id`` — ``tg-<chat>``,
``tg-<chat>-topic-<n>``, ``rest-<thread>`` — and holds the agent version selected for
it (``None``: no selection of its own, so it falls back), the interface it belongs to,
its ``session``: Telegram's /clear counter, which a chat's context id ends in, and
its ``title``: its name on its platform (a Telegram forum topic's), ``None`` if unknown.

Rows are created on their first write (an agent selected, a /clear, a REST thread
created, a title recorded); a conversation without one reads as ``None`` from ``get``
and is absent from ``get_many``, which callers treat exactly as "nothing selected,
session 0".

``"default"``, which meant "no selection" where selections lived before (settings.json,
REST threads), is never stored: every function that writes an agent version stores
``None`` for it.
"""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime

import sqlalchemy as sa

from aug.storage import schema, storable
from aug.storage.database import get_database
from aug.storage.dialects import insert_for
from aug.storage.timestamps import now, utc

# The old "no selection" value; written as None.
_NO_SELECTION = "default"

logger = logging.getLogger(__name__)

# Called with a conversation's id after a write that may have changed its title, once
# committed (``add_title_listener``).
TitleListener = Callable[[str], None]
_title_listeners: list[TitleListener] = []


@dataclass(frozen=True)
class Conversation:
    """A conversation, its agent selection and its session counter."""

    conversation_id: str
    interface: str
    agent_version: str | None
    session: int
    title: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class Reassignment:
    """A conversation ``reassign_agents`` moved from one agent version to another."""

    conversation_id: str
    old: str
    new: str


async def get(conversation_id: str) -> Conversation | None:
    """The conversation ``conversation_id``, or ``None`` if it has no row."""
    async with get_database().session() as session:
        row = await session.get(schema.Conversation, conversation_id)
        return _record(row) if row is not None else None


async def get_many(conversation_ids: Iterable[str]) -> dict[str, Conversation]:
    """The conversations among ``conversation_ids`` that have a row, by id, in one query."""
    ids = list(dict.fromkeys(conversation_ids))
    if not ids:
        return {}
    table = schema.Conversation
    async with get_database().session() as session:
        rows = await session.scalars(sa.select(table).where(table.conversation_id.in_(ids)))
        return {row.conversation_id: _record(row) for row in rows}


async def titles() -> dict[str, str]:
    """Every conversation that has a title, by id: its title."""
    table = schema.Conversation
    statement = sa.select(table.conversation_id, table.title).where(table.title.is_not(None))
    async with get_database().session() as session:
        return {row.conversation_id: row.title for row in await session.execute(statement)}


def add_title_listener(listener: TitleListener) -> None:
    """Call ``listener`` with the conversation's id after every write that may have
    changed its title, in this process, after its commit.  Concurrent writes may reach
    it in any order, so it says only which title to read again (``get``), never what it
    is.  It runs inside the write, so it must only take note; what it raises is logged,
    never the write's."""
    _title_listeners.append(listener)


def remove_title_listener(listener: TitleListener) -> None:
    """Stop calling ``listener``; nothing if it is not registered."""
    if listener in _title_listeners:
        _title_listeners.remove(listener)


async def list_ids(interface: str) -> list[str]:
    """Every conversation id of ``interface``, oldest first (by ``created_at``, then by
    id for any created at the same instant). Migration 0002 stamped the rows it imported
    one microsecond apart, in the order the old files listed them."""
    table = schema.Conversation
    statement = (
        sa.select(table.conversation_id)
        .where(table.interface == interface)
        .order_by(table.created_at, table.conversation_id)
    )
    async with get_database().session() as session:
        return list(await session.scalars(statement))


async def create(conversation_id: str, interface: str, agent_version: str | None) -> Conversation:
    """Record a new conversation bound to ``agent_version`` (``None`` or ``"default"``:
    no selection), created now.

    Raises StorageError if ``conversation_id`` already has a row.
    """
    async with get_database().session() as session, session.begin():
        stamp = await now(session)
        row = schema.Conversation(
            conversation_id=conversation_id,
            interface=interface,
            agent_version=_selection(agent_version),
            session=0,
            created_at=stamp,
            updated_at=stamp,
        )
        session.add(row)
    return _record(row)


async def set_agent(conversation_id: str, interface: str, agent_version: str | None) -> None:
    """Select ``agent_version`` for the conversation (``None`` or ``"default"``: clear
    its selection), creating its row if it has none. Its session counter is left as it
    is."""
    table = schema.Conversation
    database = get_database()
    async with database.session() as session, session.begin():
        stamp = await now(session)
        statement = insert_for(database.engine.dialect.name)(table).values(
            conversation_id=conversation_id,
            interface=interface,
            agent_version=_selection(agent_version),
            session=0,
            created_at=stamp,
            updated_at=stamp,
        )
        statement = statement.on_conflict_do_update(
            index_elements=[table.conversation_id],
            set_={"agent_version": statement.excluded.agent_version, "updated_at": stamp},
        )
        await session.execute(statement)


async def set_title(
    conversation_id: str, interface: str, title: str, *, overwrite: bool = True
) -> None:
    """Record ``title`` as the conversation's name on its platform, creating its row if
    it has none. With ``overwrite=False`` an existing title is kept: only a row without
    one gets ``title``. NUL and lone surrogates become U+FFFD (``storable``). One
    statement either way, so concurrent writes never race a
    read."""
    table = schema.Conversation
    database = get_database()
    async with database.session() as session, session.begin():
        stamp = await now(session)
        statement = insert_for(database.engine.dialect.name)(table).values(
            conversation_id=conversation_id,
            interface=interface,
            agent_version=None,
            session=0,
            title=storable.text(title),
            created_at=stamp,
            updated_at=stamp,
        )
        statement = statement.on_conflict_do_update(
            index_elements=[table.conversation_id],
            set_={"title": statement.excluded.title, "updated_at": stamp},
            where=None if overwrite else table.title.is_(None),
        ).returning(table.title)
        written = (await session.execute(statement)).first() is not None
    if written:
        _notify_title(conversation_id)


async def bump_session(conversation_id: str, interface: str) -> int:
    """Add one to the conversation's session counter, creating its row (at 1) if it has
    none, and return the new value. One atomic statement: concurrent bumps each count."""
    table = schema.Conversation
    database = get_database()
    async with database.session() as session, session.begin():
        stamp = await now(session)
        statement = insert_for(database.engine.dialect.name)(table).values(
            conversation_id=conversation_id,
            interface=interface,
            agent_version=None,
            session=1,
            created_at=stamp,
            updated_at=stamp,
        )
        statement = statement.on_conflict_do_update(
            index_elements=[table.conversation_id],
            set_={"session": table.session + 1, "updated_at": stamp},
        ).returning(table.session)
        return (await session.execute(statement)).scalar_one()


async def delete(conversation_id: str) -> bool:
    """Delete the conversation's row. ``True`` if it had one, ``False`` if not."""
    table = schema.Conversation
    async with get_database().session() as session, session.begin():
        result = await session.execute(
            sa.delete(table)
            .where(table.conversation_id == conversation_id)
            .returning(table.conversation_id),
            execution_options={"synchronize_session": False},
        )
        deleted = result.first() is not None
    if deleted:
        _notify_title(conversation_id)
    return deleted


async def reassign_agents(target: Callable[[str], str | None]) -> list[Reassignment]:
    """Move every conversation whose agent version ``target`` maps to another one
    (``target(version)`` → the new version, or ``None`` to keep it), in one
    transaction. Returns the moves made, oldest conversation first.

    Each move happens only if the conversation still has the version it was read with:
    a selection another process makes in between is never overwritten, and is not
    reported as a move.
    """
    table = schema.Conversation
    async with get_database().session() as session, session.begin():
        stamp = await now(session)
        rows = await session.execute(
            sa.select(table.conversation_id, table.agent_version)
            .where(table.agent_version.is_not(None))
            .order_by(table.created_at, table.conversation_id)
        )
        planned = [
            Reassignment(conversation_id=row.conversation_id, old=row.agent_version, new=new)
            for row in rows
            if (new := target(row.agent_version)) is not None and new != row.agent_version
        ]
        moves = []
        for move in planned:
            result = await session.execute(
                sa.update(table)
                .where(
                    table.conversation_id == move.conversation_id,
                    table.agent_version == move.old,
                )
                .values(agent_version=_selection(move.new), updated_at=stamp)
                .returning(table.conversation_id),
                execution_options={"synchronize_session": False},
            )
            if result.first() is not None:
                moves.append(move)
    return moves


def _notify_title(conversation_id: str) -> None:
    for listener in list(_title_listeners):
        try:
            listener(conversation_id)
        except Exception:
            logger.warning("title listener failed", exc_info=True)


def _record(row: schema.Conversation) -> Conversation:
    return Conversation(
        conversation_id=row.conversation_id,
        interface=row.interface,
        agent_version=row.agent_version,
        session=row.session,
        title=row.title,
        created_at=utc(row.created_at),
        updated_at=utc(row.updated_at),
    )


def _selection(agent_version: str | None) -> str | None:
    """The stored form of a selection: ``None`` for ``"default"``."""
    return None if agent_version == _NO_SELECTION else agent_version
