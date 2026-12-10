"""Alembic environment for AUG's migrations.

Migrations run only through ``aug.storage.Database`` (``migrate()`` at startup,
``make migration``), which hands this script an open connection.
There is no ``alembic.ini``: ``Database`` configures Alembic in code, so the same
setup works from the repo and inside the Docker image.

Every migration run — upgrade or downgrade, however many revisions — is one
transaction, which the caller commits. PostgreSQL gives that by itself. Python's sqlite3
(and aiosqlite on top of it), in its default legacy transaction control, opens a
transaction only before INSERT/UPDATE/DELETE: DDL that comes first runs, and stays,
outside any transaction. So on SQLite a ``BEGIN`` goes first, before Alembic runs any
statement, and a failure anywhere rolls back everything, DDL included.
"""

from alembic import context

from aug.storage.database import migration_options

connection = context.config.attributes.get("connection")
if connection is None or context.is_offline_mode():
    raise RuntimeError(
        "AUG's migrations run through aug.storage.Database (at startup, or make migration), "
        "not the alembic command line"
    )

if (
    connection.dialect.name == "sqlite"
    and not connection.connection.driver_connection.in_transaction
):
    connection.exec_driver_sql("BEGIN")

context.configure(connection=connection, **migration_options())
with context.begin_transaction():
    context.run_migrations()
