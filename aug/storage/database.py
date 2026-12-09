"""AUG's database: the SQLAlchemy engine, readiness and migrations.

One ``Database`` per process, created in the app's lifespan (``open_database``) and
reached through ``get_database()``. Alembic is configured here, in code — there is no
``alembic.ini`` — with its scripts in ``aug/storage/migrations``.
"""

import asyncio
import inspect
import logging
import re
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import asyncpg
from alembic import command
from alembic.autogenerate.api import AutogenContext
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import URL, Column, Connection, make_url, text
from sqlalchemy.exc import DBAPIError, StatementError
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool, QueuePool
from sqlalchemy.schema import DefaultClause
from sqlalchemy.sql.functions import FunctionElement

from aug.storage.dialects import PostgresOnly
from aug.storage.schema import metadata

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"

# Tables in AUG's database that AUG does not own, so migrations never create, change
# or drop them: LangGraph's checkpointer tables, and Alembic's own revision table.
# Every other table is AUG's — removing one from schema.py makes autogenerate drop it.
FOREIGN_TABLES = frozenset(
    {
        "checkpoints",
        "checkpoint_blobs",
        "checkpoint_writes",
        "checkpoint_migrations",
        "alembic_version",
    }
)

_READY_TIMEOUT_SECONDS = 90.0
_MAX_RETRY_DELAY_SECONDS = 10.0

# How long a query may run before asyncpg gives up on it (the old asyncpg pool's value).
_COMMAND_TIMEOUT_SECONDS = 30.0
# PostgreSQL connections the engine keeps open at most (the old asyncpg pool's max_size).
_POOL_SIZE = 15
# At shutdown, how long dispose() waits for borrowed connections to come back before
# closing the pool anyway (the old asyncpg pool.close() waited for them), and how often
# it looks.
_DRAIN_TIMEOUT_SECONDS = 10.0
_DRAIN_POLL_SECONDS = 0.05

# PostgreSQL: how long the migration transaction waits for a lock (the boot lock below,
# or a table another connection holds), and how long any one of its statements may run.
# Either running out rolls the migration back and stops the boot.
_MIGRATION_LOCK_TIMEOUT_MS = 10_000
_MIGRATION_STATEMENT_TIMEOUT_MS = 300_000
# The migration connection's client-side limit: past the server's statement timeout,
# so the server's error (and its rollback) arrives first.
_MIGRATION_COMMAND_TIMEOUT_SECONDS = _MIGRATION_STATEMENT_TIMEOUT_MS / 1000 + 30
# The whole PostgreSQL migration, however many statements it runs: past this it is
# cancelled and rolled back (unless it ran out during COMMIT, when the server may
# already have committed and the outcome is unknown). Closing its connection
# afterwards (the rollback, which also frees the advisory lock) gets its own short
# limit, then the connection is dropped.
_MIGRATION_DEADLINE_SECONDS = 600.0
_MIGRATION_CLEANUP_SECONDS = 10.0

# PostgreSQL advisory lock that serialises migrations between AUG processes booting
# at once against one database ("AUGMIGRT" as 8 ASCII bytes).
_MIGRATION_LOCK_KEY = 0x4155474D49475254

# asyncpg.connect()'s keyword arguments. Any other URL query parameter (sslmode,
# sslrootcert, application_name, …) is a libpq DSN option, which asyncpg reads only
# from a DSN; SQLAlchemy would pass it as a keyword asyncpg rejects.
_ASYNCPG_KEYWORDS = frozenset(inspect.signature(asyncpg.connect).parameters) - {"dsn"}
# Query parameters SQLAlchemy's asyncpg dialect consumes itself.
_SQLALCHEMY_ASYNCPG_OPTIONS = frozenset({"prepared_statement_cache_size"})


class MigrationError(RuntimeError):
    """The database could not be brought to the schema this code expects."""


class StorageError(Exception):
    """A database operation failed. Its text is the database driver's own message
    (e.g. ``duplicate key value violates unique constraint "scheduled_tasks_name_key"``),
    without SQLAlchemy's statement, parameters and documentation link; the
    SQLAlchemy error is its ``__cause__``."""


class Database:
    """The engine behind AUG's tables, and the migrations that shape them."""

    def __init__(self, url: str) -> None:
        self.url, self._connect_args = _engine_url_and_connect_args(url)
        pool: dict[str, Any] = {}
        if self.url.drivername == "postgresql+asyncpg":
            # pool_timeout=None: a checkout waits for a free connection however long
            # it takes, as asyncpg's pool.acquire() did, instead of failing after 30 s.
            pool = {"pool_size": _POOL_SIZE, "max_overflow": 0, "pool_timeout": None}
        self.engine: AsyncEngine = create_async_engine(
            self.url, pool_pre_ping=True, connect_args=self._connect_args, **pool
        )
        # Committed rows stay readable: nothing is reloaded lazily after a commit.
        self._sessions = async_sessionmaker(self.engine, expire_on_commit=False)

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

    async def ping(self) -> None:
        """Run ``SELECT 1``; raises if the database does not answer."""
        async with self.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    async def migrate(self) -> None:
        """Upgrade the schema to the newest migration.

        All pending migrations run in one transaction (on SQLite too: the Alembic env
        begins it before the first statement): a failure rolls every one of them back
        and raises MigrationError. On PostgreSQL that transaction first takes an
        advisory lock, so AUG processes booting at once migrate one after the other,
        and it gives up (rolls back, MigrationError) when a lock wait or a statement
        runs past its timeout, or the whole migration past its deadline. A deadline that
        runs out while awaiting COMMIT cannot promise a rollback: the MigrationError
        then says the outcome is unknown (check ``alembic_version`` before retrying).
        """
        try:
            if self.engine.dialect.name == "postgresql":
                await self._migrate_postgres()
            else:
                async with self.engine.connect() as conn:
                    await conn.run_sync(_upgrade_to_head)
                    await conn.commit()
        except MigrationError:
            raise
        except Exception as exc:
            raise MigrationError(f"Database migration failed: {exc}") from exc
        logger.info("Database schema at %s", _head_revision())

    async def make_migration(self, message: str) -> Path:
        """Write the next numbered migration: how the database (which must be at the
        newest migration) differs from ``schema.metadata`` — what it lacks, and AUG
        tables it has that are no longer declared. Returns the new file, to review
        before committing."""
        async with self.engine.connect() as conn:
            return await conn.run_sync(_autogenerate, message)

    def connect(self) -> AbstractAsyncContextManager[AsyncConnection]:
        """A connection; commit explicitly. ``async with db.connect() as conn: ...``"""
        return self.engine.connect()

    def begin(self) -> AbstractAsyncContextManager[AsyncConnection]:
        """A connection in a transaction that commits on success, rolls back on error."""
        return self.engine.begin()

    @asynccontextmanager
    async def session(self) -> AsyncIterator[AsyncSession]:
        """A new ORM session for one operation; commit explicitly, never share it
        between concurrent tasks. ``async with db.session() as session: ...``

        Rows stay readable after commit (``expire_on_commit=False``). A database error
        inside the block (or in closing the session) leaves it as StorageError. A
        statement that fails before it reaches the database (a value its column cannot
        take, e.g. a ``datetime`` in a JSON column) raises the original error itself
        (``TypeError: Object of type datetime is not JSON serializable``), as the
        code before SQLAlchemy did — never SQLAlchemy's wrapper, whose text carries
        the statement and its parameters.
        """
        try:
            async with self._sessions() as session:
                yield session
        except DBAPIError as exc:
            raise StorageError(_driver_message(exc)) from exc
        except StatementError as exc:
            # Not StorageError: nothing failed in the database, and callers (and the
            # agent) saw this exception's own type and text before SQLAlchemy. Raised
            # from None so a logged traceback does not chain the wrapper (SQL and
            # parameters) back in.
            if isinstance(exc.orig, Exception):
                raise exc.orig from None
            raise StorageError(str(exc.args[0]) if exc.args else type(exc).__name__) from None

    async def dispose(self, drain_seconds: float = _DRAIN_TIMEOUT_SECONDS) -> None:
        """Close every connection. Borrowed connections are waited for first, up to
        ``drain_seconds``; past that a warning is logged and the pool closed anyway."""
        pool = self.engine.pool
        if isinstance(pool, QueuePool) and pool.checkedout():
            try:
                async with asyncio.timeout(drain_seconds):
                    # SQLAlchemy's pool offers nothing to await until every borrowed
                    # connection is back, so poll its count.
                    while pool.checkedout():  # noqa: ASYNC110
                        await asyncio.sleep(_DRAIN_POLL_SECONDS)
            except TimeoutError:
                logger.warning(
                    "%d database connection(s) still in use after %.0fs — closing the pool"
                    " without them",
                    pool.checkedout(),
                    drain_seconds,
                )
        await self.engine.dispose()

    async def _migrate_postgres(self) -> None:
        """Migrate on a connection of its own, whose client-side timeout outlasts the
        statement timeout (the pool's 30 s would cut a long migration short), within
        ``_MIGRATION_DEADLINE_SECONDS``."""
        engine = create_async_engine(
            self.url,
            poolclass=NullPool,
            connect_args={
                **self._connect_args,
                "command_timeout": _MIGRATION_COMMAND_TIMEOUT_SECONDS,
            },
        )
        conn: AsyncConnection | None = None
        committing = False
        try:
            async with asyncio.timeout(_MIGRATION_DEADLINE_SECONDS) as deadline:
                conn = await engine.connect()
                await conn.exec_driver_sql(f"SET LOCAL lock_timeout = {_MIGRATION_LOCK_TIMEOUT_MS}")
                await conn.exec_driver_sql(
                    f"SET LOCAL statement_timeout = {_MIGRATION_STATEMENT_TIMEOUT_MS}"
                )
                await conn.exec_driver_sql(f"SELECT pg_advisory_xact_lock({_MIGRATION_LOCK_KEY})")
                await conn.run_sync(_upgrade_to_head)
                committing = True
                await conn.commit()
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            limit = f"Database migration did not finish within {_MIGRATION_DEADLINE_SECONDS:.0f}s"
            if committing:
                raise MigrationError(
                    f"{limit}: it timed out during COMMIT and its outcome is unknown. Check"
                    " alembic_version (and the schema) before retrying or restoring a backup"
                ) from exc
            raise MigrationError(f"{limit} and was rolled back") from exc
        finally:
            if conn is not None:
                await _close_within(conn, _MIGRATION_CLEANUP_SECONDS)
            await engine.dispose()


async def open_database(url: str) -> Database:
    """Connect to ``url``, wait until it answers and migrate it to the newest schema.

    If either step fails the engine is disposed before the error propagates.
    """
    database = Database(url)
    try:
        await database.wait_until_ready()
        await database.migrate()
    except BaseException:
        await database.dispose()
        raise
    return database


def migration_options() -> dict[str, Any]:
    """How Alembic sees AUG's schema — shared by ``env.py`` and the schema tests.

    Every table in the database is AUG's except ``FOREIGN_TABLES``, which Alembic
    never sees: a table dropped from ``schema.py`` shows up as a removal. Server
    defaults are compared on every dialect (see ``_compare_server_default`` for the
    one SQLite quirk). Generated migrations stay portable: column changes are written
    as batch operations, which SQLite runs by copying the table and PostgreSQL as plain
    ALTERs, and ``postgres_only`` and SQL function defaults keep their declared form
    (see ``_render_item``).
    """
    return {
        "target_metadata": metadata,
        "include_name": _is_owned,
        "compare_server_default": _compare_server_default,
        "render_as_batch": True,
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


def _engine_url_and_connect_args(url: str) -> tuple[URL, dict[str, Any]]:
    """The engine's URL and the arguments it passes to every new connection.

    ``postgresql://`` / ``postgres://`` become ``postgresql+asyncpg://``. Its libpq
    query options (``sslmode``, ``sslrootcert``, ``sslcert``, …) move into a DSN of
    their own, given to ``asyncpg.connect(dsn=...)`` next to the host, user and
    database SQLAlchemy passes as keywords, so asyncpg parses them exactly as it did
    when AUG handed it the whole URL — same TLS modes, same certificate checks.
    """
    parsed = make_url(re.sub(r"^postgres(ql)?://", "postgresql+asyncpg://", url))
    if parsed.drivername != "postgresql+asyncpg":
        return parsed, {}
    libpq = {
        key: value
        for key, value in parsed.query.items()
        if key not in _ASYNCPG_KEYWORDS and key not in _SQLALCHEMY_ASYNCPG_OPTIONS
    }
    connect_args: dict[str, Any] = {
        "command_timeout": _COMMAND_TIMEOUT_SECONDS,
        "server_settings": {"application_name": "aug"},
    }
    if libpq:
        connect_args["dsn"] = f"postgresql://?{urlencode(libpq, doseq=True)}"
    return parsed.difference_update_query(libpq), connect_args


def _driver_message(exc: DBAPIError) -> str:
    """The text the database driver gave ``exc`` (asyncpg's, sqlite3's), as AUG's
    tools reported it before SQLAlchemy: ``driver_exception`` unwraps the asyncpg
    dialect's emulated DBAPI error to the asyncpg exception itself. (It exists since
    SQLAlchemy 2.1, hence the minimum in pyproject.toml.)"""
    try:
        return str(exc.driver_exception)
    except ValueError:  # an emulated error built without a driver exception
        return str(exc.orig)


async def _close_within(conn: AsyncConnection, seconds: float) -> None:
    """Close ``conn``, rolling back what it left open; past ``seconds``, or if closing
    fails, drop the connection instead (the server rolls back when it notices)."""
    try:
        async with asyncio.timeout(seconds):
            await conn.close()
    except Exception:
        logger.warning("Closing the migration connection failed — dropping it", exc_info=True)
        await conn.invalidate()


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


def _compare_server_default(
    context: MigrationContext,
    inspected_column: Column[Any],
    metadata_column: Column[Any],
    inspected_default: str | None,
    metadata_default: DefaultClause | None,
    rendered_metadata_default: str | None,
) -> bool | None:
    """Alembic's own comparison (``None``), except one SQLite false positive.

    SQLite reflects an empty-string default as ``('')``, which Alembic reads as
    differing from the declared ``""``; that pair is equal (``False`` = no change).
    """
    if (
        context.dialect.name == "sqlite"
        and inspected_default == "('')"
        and rendered_metadata_default == ""
    ):
        return False
    return None


def _is_owned(name: str | None, type_: str, parent_names: dict[str, str | None]) -> bool:
    if type_ == "table":
        return name not in FOREIGN_TABLES
    return True
