"""Timestamps in and out of the database, the same on PostgreSQL and SQLite.

Storage computes "now" in Python rather than with SQL ``NOW()``, binds every datetime
in UTC, and hands back every datetime timezone-aware in UTC: PostgreSQL returns a
``timestamptz`` aware, SQLite the naive UTC value it stored.
"""

from datetime import UTC, datetime


def now() -> datetime:
    """The current time, timezone-aware UTC."""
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
