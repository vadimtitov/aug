"""SQL that only some of the databases AUG's schema builds on understand.

AUG runs on PostgreSQL; the schema also builds on SQLite (tests, and later perhaps a
single-file install). A server default PostgreSQL evaluates, such as
``gen_random_uuid()``, has no SQLite equivalent, so it is scoped to PostgreSQL and
renders as ``NULL`` (no default) everywhere else. An upsert is spelled per dialect
(``insert_for``).
"""

from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.compiler import SQLCompiler
from sqlalchemy.sql.elements import TextClause


class PostgresOnly(TextClause):
    """A SQL expression PostgreSQL gets verbatim; any other database gets ``NULL``."""

    inherit_cache = True


def postgres_only(sql: str) -> PostgresOnly:
    """``sql`` on PostgreSQL, ``NULL`` elsewhere — e.g. ``postgres_only("gen_random_uuid()")``."""
    return PostgresOnly(sql)


def insert_for(dialect: str):
    """The dialect's INSERT, which has ``on_conflict_do_update`` (an upsert); both
    databases AUG's storage runs on have one."""
    if dialect == "postgresql":
        return postgresql.insert
    if dialect == "sqlite":
        return sqlite.insert
    raise RuntimeError(f"No upsert for database dialect {dialect!r}")


@compiles(PostgresOnly)
def _render_elsewhere(element: PostgresOnly, compiler: SQLCompiler, **kw: object) -> str:
    return "NULL"


@compiles(PostgresOnly, "postgresql")
def _render_on_postgres(element: PostgresOnly, compiler: SQLCompiler, **kw: object) -> str:
    return element.text
