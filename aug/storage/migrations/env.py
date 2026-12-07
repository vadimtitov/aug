"""Alembic environment for AUG's migrations.

Migrations run only through ``aug.storage.Database`` (``migrate()`` at startup,
``make migrate``, ``make migration``), which hands this script an open connection.
There is no ``alembic.ini``: ``Database`` configures Alembic in code, so the same
setup works from the repo and inside the Docker image.
"""

from alembic import context

from aug.storage.database import migration_options

connection = context.config.attributes.get("connection")
if connection is None or context.is_offline_mode():
    raise RuntimeError(
        "AUG's migrations run through aug.storage.Database (make migrate / make migration), "
        "not the alembic command line"
    )

context.configure(connection=connection, **migration_options(connection))
with context.begin_transaction():
    context.run_migrations()
