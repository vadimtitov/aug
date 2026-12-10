"""Events: AUG's turn record moves from data/transcripts/ into the database.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-10

Creates ``events`` unless present, then imports every ``DATA_DIR/transcripts/*.jsonl``
in file-name order, each in line order (skipped when ``events`` already has rows: a
re-run). One transaction, on SQLite too: a failure rolls everything back. The files
are only read, never changed; they are removed by hand (docs/design/storage.md, Events).
Each is streamed a line at a time; a malformed line (not UTF-8, not a JSON object with a
parseable ``at`` and string ``event`` and ``context_id``) is skipped, with one warning
per file; a directory or file that cannot be read fails the migration, naming it.

The sanitising is a frozen copy of ``aug.storage.events``': a migration must keep doing
what it did when it shipped, whatever the live code becomes.
"""

import json
import logging
import math
import re
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from aug.utils import data

revision: str = "0003"
down_revision: str | Sequence[str] | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

logger = logging.getLogger("aug.storage.migrations.0003")

_TRANSCRIPTS = "transcripts"
# Rows per INSERT.
_BATCH = 1000
# Line numbers a skipped-lines warning lists at most.
_LISTED_LINES = 10
# NUL, and any surrogate code point: in a Python str that is always a lone one.
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")

_TIMESTAMP = sa.DateTime(timezone=True)
_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
_INDEXES = {"events_conversation_id_id_idx": ["conversation_id", "id"]}

_events = sa.table(
    "events",
    sa.column("conversation_id", sa.Text()),
    sa.column("context_id", sa.Text()),
    sa.column("kind", sa.Text()),
    sa.column("at", _TIMESTAMP),
    sa.column("data", _JSON),
)


def upgrade() -> None:
    connection = op.get_bind()
    inspector = sa.inspect(connection)
    if "events" not in inspector.get_table_names():
        op.create_table(
            "events",
            sa.Column(
                "id",
                sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                autoincrement=True,
                nullable=False,
            ),
            sa.Column("conversation_id", sa.Text(), nullable=False),
            sa.Column("context_id", sa.Text(), nullable=False),
            sa.Column("kind", sa.Text(), nullable=False),
            sa.Column("at", _TIMESTAMP, nullable=False),
            sa.Column("data", _JSON, nullable=False),
            sa.PrimaryKeyConstraint("id", name="events_pkey"),
        )
        present: set[str] = set()
    else:
        present = {index["name"] for index in inspector.get_indexes("events")}
    for name, columns in _INDEXES.items():
        if name not in present:
            op.create_index(name, "events", columns)

    if connection.execute(sa.select(_events.c.kind).limit(1)).first() is not None:
        # Only a re-run (alembic_version cleared by hand) finds rows: imported already.
        logger.info("events already has rows — transcripts not imported again")
        return

    files = _transcript_files(data.DATA_DIR / _TRANSCRIPTS)
    imported = sum(_import(connection, path) for path in files)
    logger.info("Imported %d event(s) from %d transcript file(s)", imported, len(files))


def downgrade() -> None:
    op.drop_table("events")


def _transcript_files(directory: Path) -> list[Path]:
    """The transcript files in ``directory``, by name; none if it does not exist. Any
    other error listing it fails the migration (``Path.glob`` would hide it)."""
    try:
        return sorted(p for p in directory.iterdir() if p.name.endswith(".jsonl"))
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise RuntimeError(
            f"Transcript directory {directory} cannot be read ({exc}); fix its permissions,"
            " then start AUG again"
        ) from exc


def _import(connection: sa.Connection, path: Path) -> int:
    """Insert the rows of one transcript file, in line order, a batch at a time; its
    malformed lines skipped, with a warning. Returns how many rows it inserted."""
    conversation_id = _storable(path.stem)
    batch: list[dict[str, Any]] = []
    imported = skipped = 0
    listed: list[int] = []  # the first _LISTED_LINES skipped lines' numbers
    for number, raw in _lines(path):
        try:
            line = raw.decode("utf-8")
        except UnicodeDecodeError:
            row = None
        else:
            if not line.strip():
                continue
            row = _row(conversation_id, line)
        if row is None:
            skipped += 1
            if len(listed) < _LISTED_LINES:
                listed.append(number)
            continue
        batch.append(row)
        if len(batch) == _BATCH:
            connection.execute(_events.insert(), batch)
            imported += len(batch)
            batch = []
    if batch:
        connection.execute(_events.insert(), batch)
        imported += len(batch)
    if skipped:
        more = f" and {skipped - len(listed)} more" if skipped > len(listed) else ""
        logger.warning(
            "Transcript %s: skipped %d malformed line(s): %s%s",
            path,
            skipped,
            ", ".join(map(str, listed)),
            more,
        )
    return imported


def _lines(path: Path) -> Iterator[tuple[int, bytes]]:
    """The file's lines, numbered from 1, as bytes split on ``\\n`` only, read one at
    a time. A file that cannot be read fails the migration, naming it."""
    try:
        with path.open("rb") as f:
            yield from enumerate(f, 1)
    except OSError as exc:
        raise RuntimeError(
            f"Transcript {path} cannot be read ({exc}); fix its permissions or move it out"
            " of the way, then start AUG again"
        ) from exc


def _row(conversation_id: str, line: str) -> dict[str, Any] | None:
    """The row of one line, or ``None`` if it is not a record."""
    try:
        record = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(record, dict):
        return None
    at, kind, context_id = record.get("at"), record.get("event"), record.get("context_id")
    if not (isinstance(at, str) and isinstance(kind, str) and isinstance(context_id, str)):
        return None
    try:
        stamp = datetime.fromisoformat(at)
        stamp = stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)
    except (ValueError, OverflowError):
        return None
    fields = {k: v for k, v in record.items() if k not in ("at", "event", "context_id")}
    return {
        "conversation_id": conversation_id,
        "context_id": _storable(context_id),
        "kind": _storable(kind),
        "at": stamp,
        "data": _storable(fields),
    }


def _storable(value: Any) -> Any:
    """``value`` with every string, keys included, cleared of NUL and lone surrogates
    (U+FFFD instead), and non-finite floats as their names."""
    if isinstance(value, str):
        return _UNSTORABLE.sub("�", value)
    if isinstance(value, dict):
        return {_storable(key): _storable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_storable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value)
    return value
