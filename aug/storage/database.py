"""AUG's database: the SQLAlchemy engine, readiness and migrations.

One ``Database`` per process, created in the app's lifespan (``open_database``) and
reached through ``get_database()``. Alembic is configured here, in code — there is no
``alembic.ini`` — with its scripts in ``aug/storage/migrations``.
"""

import asyncio
import logging
import re
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

from alembic import command
from alembic.autogenerate.api import AutogenContext
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import Connection, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine
from sqlalchemy.schema import DefaultClause
from sqlalchemy.sql.functions import FunctionElement

from aug.storage.dialects import PostgresOnly
from aug.storage.schema import metadata

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

_READY_TIMEOUT_SECONDS = 90.0
_MAX_RETRY_DELAY_SECONDS = 10.0


class MigrationError(RuntimeError):
    """The database could not be brought to the schema this code expects."""


class Database:
    """The engine behind AUG's tables, and the migrations that shape them."""

    def __init__(self, url: str) -> None:
        self.url = _async_url(url)
        self.engine: AsyncEngine = create_async_engine(self.url, pool_pre_ping=True)

    async def wait_until_ready(self, max_wait: float = _READY_TIMEOUT_SECONDS) -> None:
        """Probe the database with exponential back-off until it accepts connections.

        Raises RuntimeError if it does not within ``max_wait`` seconds.
        """
        delay = 1.0
        try:
            async with asyncio.timeout(max_wait):
                while True:
                    try:
                        async with self.engine.connect() as conn:
                            await conn.execute(text("SELECT 1"))
                        return
                    except Exception as exc:
                        logger.warning("Database not ready — retrying in %.0fs (%s)", delay, exc)
                        await asyncio.sleep(delay)
                        delay = min(delay * 2, _MAX_RETRY_DELAY_SECONDS)
        except TimeoutError:
            raise RuntimeError(f"Database did not become ready within {max_wait:.0f}s") from None

    async def migrate(self) -> None:
        """Upgrade the schema to the newest migration.

        On PostgreSQL all pending migrations run in one transaction: a failure rolls
        every one of them back and raises MigrationError.
        """
        try:
            async with self.engine.connect() as conn:
                await conn.run_sync(_upgrade_to_head)
                await conn.commit()
        except Exception as exc:
            raise MigrationError(f"Database migration failed: {exc}") from exc
        logger.info("Database schema at %s", _head_revision())

    async def make_migration(self, message: str) -> Path:
        """Write the next numbered migration: what ``schema.metadata`` declares that the
        database (which must be at the newest migration) does not have yet. Returns the
        new file, to review before committing."""
        async with self.engine.connect() as conn:
            return await conn.run_sync(_autogenerate, message)

    def connect(self) -> AbstractAsyncContextManager[AsyncConnection]:
        """A connection; commit explicitly. ``async with db.connect() as conn: ...``"""
        return self.engine.connect()

    def begin(self) -> AbstractAsyncContextManager[AsyncConnection]:
        """A connection in a transaction that commits on success, rolls back on error."""
        return self.engine.begin()

    async def dispose(self) -> None:
        await self.engine.dispose()


async def open_database(url: str) -> Database:
    """Connect to ``url``, wait until it answers and migrate it to the newest schema."""
    database = Database(url)
    await database.wait_until_ready()
    await database.migrate()
    return database


def migration_options(connection: Connection) -> dict[str, Any]:
    """How Alembic sees AUG's schema — shared by ``env.py`` and the schema tests.

    Alembic only ever looks at the tables declared in ``schema.metadata``; other
    tables in the same database (LangGraph's checkpoints) are invisible to it.
    Server defaults are compared on PostgreSQL only: Alembic's SQLite comparison
    misreads an empty-string default as a change. Generated migrations keep
    ``postgres_only`` and SQL function defaults portable (see ``_render_item``).
    """
    return {
        "target_metadata": metadata,
        "include_name": _is_owned,
        "compare_server_default": connection.dialect.name == "postgresql",
        "render_as_batch": connection.dialect.name == "sqlite",
        "render_item": _render_item,
    }


def alembic_config(connection: Connection | None = None) -> Config:
    """Alembic configured for AUG's migrations, on ``connection`` if given."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("path_separator", "os")
    config.attributes["connection"] = connection
    return config


_database: Database | None = None


def set_database(database: Database) -> None:
    """Store the process's database so anything can reach it through get_database()."""
    global _database
    _database = database


def get_database() -> Database:
    """The process's database. Raises RuntimeError before startup has opened it."""
    if _database is None:
        raise RuntimeError("Database not initialized — call set_database() at startup")
    return _database


def _async_url(url: str) -> str:
    """``postgresql://`` / ``postgres://`` → ``postgresql+asyncpg://``; others unchanged."""
    return re.sub(r"^postgres(ql)?://", "postgresql+asyncpg://", url)


def _upgrade_to_head(connection: Connection) -> None:
    command.upgrade(alembic_config(connection), "head")


def _autogenerate(connection: Connection, message: str) -> Path:
    config = alembic_config(connection)
    head = ScriptDirectory.from_config(config).get_current_head()
    rev_id = f"{int(head) + 1:04d}" if head else "0001"
    script = command.revision(config, message, autogenerate=True, rev_id=rev_id)
    if script is None or isinstance(script, list):
        raise RuntimeError(f"Alembic did not write one migration: {script!r}")
    return Path(script.path)


def _head_revision() -> str | None:
    return ScriptDirectory.from_config(alembic_config()).get_current_head()


def _render_item(type_: str, obj: object, autogen_context: AutogenContext) -> str | bool:
    """Write server defaults into generated migrations the way schema.py declares them.

    Left to itself Alembic writes the PostgreSQL rendering (``sa.text("now()")``,
    ``sa.text("gen_random_uuid()")``), which SQLite cannot evaluate.
    """
    if type_ != "server_default" or not isinstance(obj, DefaultClause):
        return False
    if isinstance(obj.arg, PostgresOnly):
        autogen_context.imports.add("from aug.storage.dialects import postgres_only")
        return f"postgres_only({obj.arg.text!r})"
    if isinstance(obj.arg, FunctionElement) and not obj.arg.clauses.clauses:
        return f"sa.func.{obj.arg.name}()"
    return False


def _is_owned(name: str | None, type_: str, parent_names: dict[str, str | None]) -> bool:
    if type_ == "table":
        return name in metadata.tables
    return True
