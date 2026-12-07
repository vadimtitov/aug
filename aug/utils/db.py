"""Postgres connection pool via asyncpg.

The pool is created once at application startup and stored on ``app.state``.
All routers access it via ``request.app.state.db_pool``.

The schema is not created here: ``aug.storage`` declares it and migrates the
database before the pool opens. The queries using this pool move to ``aug.storage``
next, and this module goes away.
"""

import asyncio
import logging
import re

import asyncpg

logger = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None


def set_pool(pool: asyncpg.Pool) -> None:
    """Store the application pool so tools and background jobs can use it."""
    global _pool
    _pool = pool


def get_pool() -> asyncpg.Pool:
    """Return the application pool.  Raises RuntimeError if not yet initialized."""
    if _pool is None:
        raise RuntimeError("DB pool not initialized — call set_pool() at startup")
    return _pool


def strip_driver(url: str) -> str:
    """Convert ``postgresql+asyncpg://...`` → ``postgresql://...`` for asyncpg."""
    return re.sub(r"^postgresql\+asyncpg://", "postgresql://", url)


async def create_pool(database_url: str) -> asyncpg.Pool:
    """Create and return an asyncpg connection pool.

    Waits up to 90 seconds for Postgres to become ready before giving up.

    Args:
        database_url: Full connection URI, e.g.
            ``postgresql+asyncpg://user:password@host:5432/dbname``.
    """
    dsn = strip_driver(database_url)
    await _wait_for_postgres(dsn)
    pool: asyncpg.Pool = await asyncpg.create_pool(
        dsn=dsn,
        min_size=2,
        max_size=15,
        command_timeout=30,
        server_settings={"application_name": "aug"},
    )
    logger.info("Postgres ready — %s", dsn.split("@")[-1])
    return pool


async def _wait_for_postgres(dsn: str) -> None:
    """Probe Postgres with exponential back-off until it accepts connections.

    Gives up after 90 seconds and raises TimeoutError.
    """
    delay = 1.0
    try:
        async with asyncio.timeout(90):
            while True:
                try:
                    conn = await asyncpg.connect(dsn=dsn)
                    await conn.close()
                    return
                except Exception as exc:
                    logger.warning("Postgres not ready — retrying in %.0fs (%s)", delay, exc)
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 10.0)
    except TimeoutError:
        raise RuntimeError("Postgres did not become ready within 90s") from None
