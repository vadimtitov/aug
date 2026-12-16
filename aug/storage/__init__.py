"""AUG's storage: one database, its schema (``schema.py``) and its migrations.

``open_database()`` at startup; ``get_database()`` everywhere else. Each data area has
a module of plain async functions over it (``tasks``, ``oauth``, ``conversations``,
``events``, ``locations``, ``service_state``, ``pending_context``), which return
records, never ORM rows:
``from aug.storage import tasks; await tasks.get(id)``.
"""

from aug.storage.database import (
    Database,
    MigrationError,
    StorageError,
    get_database,
    open_database,
    set_database,
)

__all__ = [
    "Database",
    "MigrationError",
    "StorageError",
    "get_database",
    "open_database",
    "set_database",
]
