"""Timestamps in and out of the database, the same on PostgreSQL and SQLite.

Storage computes "now" in Python rather than with SQL ``NOW()``, binds every datetime
in UTC, and hands back every datetime timezone-aware in UTC: PostgreSQL returns a
``timestamptz`` aware, SQLite the naive UTC value it stored.

"Now" is only available from a session, taken once the session holds its connection:
a statement may wait for a pooled connection indefinitely, and a time read before
that wait would be stale when the statement runs (an expired claim accepted, a new
expiry shortened) — what ``NOW()`` on the server never was.
"""

from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession


async def now(session: AsyncSession) -> datetime:
    """The current time, timezone-aware UTC, read after ``session`` has its connection.

    Acquires the connection (beginning the session's transaction) if it has none yet;
    build the statement that uses the time after this returns.
    """
    await session.connection()
    return datetime.now(UTC)


def utc(value: datetime) -> datetime:
    """``value`` as timezone-aware UTC — before binding it, and after reading it back.

    A naive datetime is taken to be UTC already (what SQLite stores and returns).
    """
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def utc_or_none(value: datetime | None) -> datetime | None:
    """``utc(value)``, letting ``None`` through."""
    return None if value is None else utc(value)
