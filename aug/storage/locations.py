"""Locations: the latest position each user shared in each conversation (``locations``),
and the throttle on agent runs a shared location starts (two columns of
``conversations``).

A position is keyed by conversation (``BaseInterface.conversation_id``) and user:
several people sharing in one group are tracked side by side, and a /clear (a new
session of the same conversation) keeps them. ``record`` is called for every position
that arrives, the first share as well as each live update, so a reader never sees a
gap between the two.

The throttle is per conversation, not per user: it limits how often positions wake
the agent in that conversation, whoever shares them. It lives in the conversation's
``conversations`` row (``location_run_at``: when the last such run started, ``NULL``
never; ``location_throttle_seconds``: ``NULL`` for ``DEFAULT_THROTTLE_SECONDS``), which
its first write creates, as ``conversations.bump_session`` does.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import sqlalchemy as sa

from aug.storage import schema, storable
from aug.storage.database import StorageError, get_database
from aug.storage.dialects import insert_for
from aug.storage.timestamps import now, utc, utc_or_none

# Least seconds between two location-started agent runs in a conversation, unless
# set_throttle chose otherwise.
DEFAULT_THROTTLE_SECONDS = 300

# How often record() / claim_run() read again after another writer changed the row
# between their read and their write. One retry sees the other's write.
_ATTEMPTS = 3
# What a row's updated_at moves forward by at least, so a write always changes it.
_TICK = timedelta(microseconds=1)


@dataclass(frozen=True)
class Location:
    """The latest position one user shared in one conversation."""

    conversation_id: str
    user_id: str
    latitude: float
    longitude: float
    updated_at: datetime  # when AUG recorded it
    reported_at: datetime | None  # when the platform says it was taken; None: unknown
    live_until: datetime | None  # when the live share ends; None: not a live share

    def age(self, at: datetime | None = None) -> timedelta:
        """How old the position is at ``at`` (default: now): measured from the
        platform's own timestamp where there is one — how stale the position is, not
        how long ago AUG happened to write it down."""
        return (at or datetime.now(UTC)) - (self.reported_at or self.updated_at)

    def is_live(self, at: datetime | None = None) -> bool:
        """True while the sharing period the user granted is still running at ``at``
        (default: now)."""
        return self.live_until is not None and self.live_until > (at or datetime.now(UTC))


async def record(
    conversation_id: str,
    user_id: str,
    latitude: float,
    longitude: float,
    *,
    reported_at: datetime | None = None,
    sent_at: datetime | None = None,
    live_period: float | None = None,
) -> bool:
    """Store a position as ``user_id``'s latest in the conversation, recorded now.
    Returns ``False``, storing nothing, when it is older than the one stored: one the
    platform timestamped (``reported_at``) before the stored position's own timestamp —
    delivery reorders, and a stale position must not displace a fresh one. A position
    without ``reported_at``, or a stored one without it, is always taken.

    ``live_period`` (seconds the user granted, with an active live share) counts from
    ``sent_at``, when the share's message was sent (default: now): every edit of one
    share restates the same period against the same send date, so an update cannot push
    the expiry further out, nor one delivered after it revive the share. Without a
    ``live_period`` the update is either a live edit that omits it — a running expiry
    stands — or a one-off pin, which ends an expired one.

    One atomic step: the stored row is read (locked, on PostgreSQL) and replaced only
    if it is still as read; else it is read and judged again.
    """
    table = schema.Location
    key = (storable.text(conversation_id), storable.text(user_id))
    where = sa.and_(table.conversation_id == key[0], table.user_id == key[1])
    database = get_database()
    async with database.session() as session, session.begin():
        stamp = await now(session)
        for _ in range(_ATTEMPTS):
            previous = (
                await session.execute(
                    sa.select(table.updated_at, table.reported_at, table.live_until)
                    .where(where)
                    .with_for_update()
                )
            ).first()
            if previous is not None:
                stored_reported = utc_or_none(previous.reported_at)
                if reported_at and stored_reported and utc(reported_at) < stored_reported:
                    return False
            values = {
                "latitude": latitude,
                "longitude": longitude,
                "reported_at": utc_or_none(reported_at),
                "live_until": _live_until(previous, stamp, sent_at, live_period),
            }
            if previous is not None:
                # Only if the row is still as read: updated_at moves strictly forward.
                written = await session.execute(
                    sa.update(table)
                    .where(where, table.updated_at == previous.updated_at)
                    .values(
                        **values,
                        updated_at=max(stamp, utc(previous.updated_at) + _TICK),
                    )
                    .returning(table.user_id),
                    execution_options={"synchronize_session": False},
                )
            else:
                written = await session.execute(
                    insert_for(database.engine.dialect.name)(table)
                    .values(conversation_id=key[0], user_id=key[1], updated_at=stamp, **values)
                    .on_conflict_do_nothing(index_elements=[table.conversation_id, table.user_id])
                    .returning(table.user_id)
                )
            if written.first() is not None:
                return True
    raise StorageError(f"location of {user_id!r} in {conversation_id!r} kept changing")


async def users(conversation_id: str) -> dict[str, Location]:
    """The latest position of every user who shared one in the conversation, by user id
    (in user id order). Expired shares included: ``is_live`` and ``age`` tell."""
    table = schema.Location
    statement = (
        sa.select(table)
        .where(table.conversation_id == storable.text(conversation_id))
        .order_by(table.user_id)
    )
    async with get_database().session() as session:
        return {row.user_id: _record(row) for row in await session.scalars(statement)}


async def claim_run(conversation_id: str, interface: str) -> bool:
    """Reserve a location-started agent run in the conversation: ``True``, with the run
    stamped now, if the throttle has passed since the last one (or there was none);
    ``False``, changing nothing, if not.

    Atomic: the stamp is written only if the row still holds what was read, so of
    concurrent claims exactly one wins; the others read the winner's stamp and lose.
    """
    table = schema.Conversation
    stored_id = storable.text(conversation_id)
    database = get_database()
    async with database.session() as session, session.begin():
        stamp = await now(session)
        for _ in range(_ATTEMPTS):
            row = (
                await session.execute(
                    sa.select(table.location_run_at, table.location_throttle_seconds).where(
                        table.conversation_id == stored_id
                    )
                )
            ).first()
            if row is None:
                inserted = await session.execute(
                    insert_for(database.engine.dialect.name)(table)
                    .values(
                        conversation_id=stored_id,
                        interface=interface,
                        agent_version=None,
                        session=0,
                        created_at=stamp,
                        updated_at=stamp,
                        location_run_at=stamp,
                    )
                    .on_conflict_do_nothing(index_elements=[table.conversation_id])
                    .returning(table.conversation_id)
                )
                if inserted.first() is not None:
                    return True
                continue  # created meanwhile (a claim, a /clear …): read it
            last, seconds = utc_or_none(row.location_run_at), row.location_throttle_seconds
            throttle = timedelta(seconds=DEFAULT_THROTTLE_SECONDS if seconds is None else seconds)
            if last is not None and stamp - last < throttle:
                return False
            claimed = await session.execute(
                sa.update(table)
                .where(
                    table.conversation_id == stored_id,
                    table.location_run_at.is_not_distinct_from(row.location_run_at),
                    table.location_throttle_seconds.is_not_distinct_from(seconds),
                )
                .values(location_run_at=stamp, updated_at=stamp)
                .returning(table.conversation_id),
                execution_options={"synchronize_session": False},
            )
            if claimed.first() is not None:
                return True
    return False


async def stamp_run(conversation_id: str, interface: str) -> None:
    """Record that a location-started agent run starts now, throttle or no throttle."""
    await _upsert(conversation_id, interface, "location_run_at", None)


async def throttle(conversation_id: str) -> int:
    """The least seconds between two location-started agent runs in the conversation."""
    table = schema.Conversation
    async with get_database().session() as session:
        seconds = await session.scalar(
            sa.select(table.location_throttle_seconds).where(
                table.conversation_id == storable.text(conversation_id)
            )
        )
    return DEFAULT_THROTTLE_SECONDS if seconds is None else seconds


async def set_throttle(conversation_id: str, interface: str, seconds: int) -> None:
    """Set the least seconds between two location-started agent runs in the
    conversation."""
    await _upsert(conversation_id, interface, "location_throttle_seconds", seconds)


async def _upsert(conversation_id: str, interface: str, column: str, value: object) -> None:
    """Set one throttle column of the conversation's row (``None`` for the run stamp:
    now), creating the row if it has none."""
    table = schema.Conversation
    database = get_database()
    async with database.session() as session, session.begin():
        stamp = await now(session)
        value = stamp if value is None else value
        statement = insert_for(database.engine.dialect.name)(table).values(
            conversation_id=storable.text(conversation_id),
            interface=interface,
            agent_version=None,
            session=0,
            created_at=stamp,
            updated_at=stamp,
            **{column: value},
        )
        statement = statement.on_conflict_do_update(
            index_elements=[table.conversation_id],
            set_={column: value, "updated_at": stamp},
        )
        await session.execute(statement)


def _live_until(
    previous: sa.Row[Any] | None,
    stamp: datetime,
    sent_at: datetime | None,
    live_period: float | None,
) -> datetime | None:
    """When the live share ends, or ``None`` if this position is not live (see
    ``record``)."""
    if live_period:
        return utc(sent_at or stamp) + timedelta(seconds=live_period)
    running = utc_or_none(previous.live_until) if previous is not None else None
    return running if running is not None and running > stamp else None


def _record(row: schema.Location) -> Location:
    return Location(
        conversation_id=row.conversation_id,
        user_id=row.user_id,
        latitude=row.latitude,
        longitude=row.longitude,
        updated_at=utc(row.updated_at),
        reported_at=utc_or_none(row.reported_at),
        live_until=utc_or_none(row.live_until),
    )
