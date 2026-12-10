"""The transcript files AUG wrote before the ``events`` table (migration 0003), and
what the old reader made of them — the reference the new code must match."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# How much of a transcript's end the old Transcript.recent() read.
OLD_TAIL_BYTES = 256 * 1024


def old_line(event: str, context_id: str, at: datetime | None = None, **fields: Any) -> str:
    """One line as the old ``Transcript.append`` wrote it (without its newline)."""
    record = {
        "at": (at or datetime.now(tz=UTC)).isoformat(),
        "event": event,
        "context_id": context_id,
        **fields,
    }
    return json.dumps(record, ensure_ascii=False, default=str)


def old_recent(path: Path, context_id: str, n: int, tail_bytes: int = OLD_TAIL_BYTES) -> list:
    """The old ``Transcript.recent(context_id, n)`` on the file at ``path``, verbatim:
    its records as dicts."""
    if not path.exists():
        return []
    with path.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - tail_bytes))
        lines = f.read().decode("utf-8", errors="replace").splitlines()
    found: list[dict[str, Any]] = []
    attended = True
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("context_id") != context_id:
            continue
        if record.get("event") == "turn_started":
            attended = record.get("attended", True) is not False
        if (
            attended
            and record.get("event") in ("turn_started", "turn_ended")
            and record.get("text")
        ):
            found.append(record)
    return found[-n:] if n else []


def as_old_records(events: list) -> list[dict[str, Any]]:
    """``events.Event`` records in the old reader's shape, for comparing with it
    (``at`` left out: the old one is a string)."""
    return [{"event": e.kind, "context_id": e.context_id, **e.data} for e in events]


def without_at(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k != "at"} for r in records]
