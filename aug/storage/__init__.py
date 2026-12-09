"""AUG's storage: one database, its schema (``schema.py``) and its migrations.

``open_database()`` at startup; ``get_database()`` everywhere else.
"""

from aug.storage.database import (
    Database,
    MigrationError,
    get_database,
    open_database,
    set_database,
)

__all__ = ["Database", "MigrationError", "get_database", "open_database", "set_database"]
