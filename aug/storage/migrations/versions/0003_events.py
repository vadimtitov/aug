"""Events: AUG's turn record moves from data/transcripts/ into the database.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-10

Creates ``events`` (and its two indexes) unless the database has them, then imports
every ``*.jsonl`` file in ``DATA_DIR/transcripts``, in file-name order, each in line
order, so ``id`` order is the files' order — unless ``events`` already has rows, which
only a re-run finds (``alembic_version`` cleared by hand): they hold the import already.

- the file's stem → ``conversation_id``. That is the conversation id itself for every
  id AUG makes (``tg-…``, ``rest-<uuid>``); the old writer replaced any other
  character with ``_``, which cannot be undone, so such a file is imported under its
  stem as it is;
- each line's ``at`` → ``at`` (an offset-less one is taken as UTC), ``event`` →
  ``kind``, ``context_id`` → ``context_id``, and every other field → ``data``, as the
  line has it.

PostgreSQL refuses NUL in text and JSON, and a lone UTF-16 surrogate cannot be encoded:
both become U+FFFD in every string, keys included, as AUG's live writes do; a
non-finite float (``NaN``…, which ``json.dumps`` writes but JSON cannot hold) becomes
its name.

Lines are split on ``\\n`` only (what the writer ended each with); bytes that are not
UTF-8 become U+FFFD, as the old reader decoded them. A line that is not JSON, not an
object, or lacks a parseable ``at``, a string ``event`` or a string ``context_id`` is
skipped — the old reader skipped such lines silently — with one warning per file
giving their count and (the first few) line numbers. A file that cannot be read fails
the migration, and the boot, naming it. No directory: nothing to import.

The files are only read: never written, moved or deleted. They stay on disk until
removed by hand once the upgrade is verified (docs/design/storage.md → Events).

The whole migration is one transaction, on SQLite too (``migrations/env.py``).
``downgrade()`` (development only) drops ``events``; it never touches the files.
"""

import json
import logging
import math
import re
from collections.abc import Sequence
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
_INDEXES = {
    "events_conversation_id_id_idx": ["conversation_id", "id"],
    "events_conversation_id_context_id_id_idx": ["conversation_id", "context_id", "id"],
}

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

    directory: Path = data.DATA_DIR / _TRANSCRIPTS
    files = sorted(directory.glob("*.jsonl")) if directory.is_dir() else []
    imported = 0
    for path in files:
        rows = _read(path)
        for start in range(0, len(rows), _BATCH):
            connection.execute(_events.insert(), rows[start : start + _BATCH])
        imported += len(rows)
    logger.info("Imported %d event(s) from %d transcript file(s)", imported, len(files))


def downgrade() -> None:
    op.drop_table("events")


def _read(path: Path) -> list[dict[str, Any]]:
    """The rows of one transcript file, in line order; its malformed lines skipped,
    with a warning."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RuntimeError(
            f"Transcript {path} cannot be read ({exc}); fix its permissions or move it out"
            " of the way, then start AUG again"
        ) from exc
    conversation_id = _storable(path.stem)
    rows: list[dict[str, Any]] = []
    skipped: list[int] = []
    for number, line in enumerate(raw.decode("utf-8", errors="replace").split("\n"), 1):
        if not line.strip():
            continue
        row = _row(conversation_id, line)
        if row is None:
            skipped.append(number)
        else:
            rows.append(row)
    if skipped:
        listed = ", ".join(str(n) for n in skipped[:_LISTED_LINES])
        more = f" and {len(skipped) - _LISTED_LINES} more" if len(skipped) > _LISTED_LINES else ""
        logger.warning(
            "Transcript %s: skipped %d malformed line(s): %s%s", path, len(skipped), listed, more
        )
    return rows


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
