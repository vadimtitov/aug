"""aug.storage.events — AUG's turn record — on SQLite, and on PostgreSQL when
TEST_POSTGRES_URL is set (each test in a fresh database at the newest migration)."""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy as sa

from aug.storage import Database, events, schema
from tests.fixtures.storage import transcript_records
from tests.fixtures.transcripts import as_old_records, old_line, old_recent, without_at

# ── append ───────────────────────────────────────────────────────────────────


async def test_records_read_back_in_append_order_with_their_fields(store: Database) -> None:
    before = datetime.now(UTC) - timedelta(seconds=5)
    await events.append("tg-1", "tg-1-0", "turn_started", {"text": "hi", "attended": True})
    await events.append("tg-2", "tg-2-0", "turn_started", {"text": "elsewhere"})
    await events.append("tg-1", "tg-1-0", "tool_started", {"tool": "note", "args": {"x": 1}})
    await events.append("tg-1", "tg-1-1", "turn_ended", {"text": "bye", "error": None})

    records = await transcript_records("tg-1")

    assert [{k: v for k, v in r.items() if k != "at"} for r in records] == [
        {"event": "turn_started", "context_id": "tg-1-0", "text": "hi", "attended": True},
        {"event": "tool_started", "context_id": "tg-1-0", "tool": "note", "args": {"x": 1}},
        {"event": "turn_ended", "context_id": "tg-1-1", "text": "bye", "error": None},
    ]
    stamps = [r["at"].replace(tzinfo=r["at"].tzinfo or UTC) for r in records]
    assert stamps == sorted(stamps)
    assert all(before <= at <= datetime.now(UTC) + timedelta(seconds=5) for at in stamps)


async def test_data_is_stored_as_json_dumps_default_str_wrote_it(store: Database) -> None:
    """Non-JSON values become strings, tuples lists, non-string keys strings: what the
    old ``json.dumps(..., default=str)`` put in the file."""
    when = datetime(2026, 12, 10, 2, 0, tzinfo=UTC)
    fields: dict[str, Any] = {
        "path": Path("/app/data/files/chart.png"),
        "when": when,
        "day": date(2026, 12, 10),
        "pair": (1, "two"),
        "nested": {"list": [1.5, None, True, {"deep": "ü — 日本 🎉"}], 3: "int key"},
        "big": 2**70,
        "empty": {},
    }

    await events.append("tg-1", "c", "tool_started", fields)

    [record] = await transcript_records("tg-1")
    assert {k: v for k, v in record.items() if k not in ("at", "event", "context_id")} == {
        "path": "/app/data/files/chart.png",
        "when": str(when),
        "day": "2026-12-10",
        "pair": [1, "two"],
        "nested": {"list": [1.5, None, True, {"deep": "ü — 日本 🎉"}], "3": "int key"},
        "big": 2**70,
        "empty": {},
    }


async def test_strings_postgres_cannot_store_become_replacement_characters(
    store: Database,
) -> None:
    """NUL and lone surrogates, in keys and values at any depth and in the columns; a
    proper surrogate pair (an emoji) is left alone; non-finite floats keep their names."""
    fields = {
        "text": "a\x00b",
        "lone": "x\ud800y\udfffz",
        "emoji": "\U0001f600",
        "k\x00ey": {"in\ud83dner": ["\x00", {"deep": "\udc00"}]},
        "nan": float("nan"),
        "inf": [float("inf"), float("-inf")],
    }

    await events.append("tg-\x001", "ctx\ud800", "turn\x00started", fields)

    async with store.session() as session:
        row = (await session.scalars(sa.select(schema.Event))).one()
    assert (row.conversation_id, row.context_id, row.kind) == (
        "tg-�1",
        "ctx�",
        "turn�started",
    )
    assert row.data == {
        "text": "a�b",
        "lone": "x�y�z",
        "emoji": "\U0001f600",
        "k�ey": {"in�ner": ["�", {"deep": "�"}]},
        "nan": "NaN",
        "inf": ["Infinity", "-Infinity"],
    }


async def test_an_unserialisable_record_raises_and_writes_nothing(store: Database) -> None:
    with pytest.raises(TypeError):
        await events.append("tg-1", "c", "tool_started", {"args": {(1, 2): "tuple key"}})

    assert await transcript_records("tg-1") == []


# ── recent_messages ──────────────────────────────────────────────────────────


async def test_recent_messages_returns_the_sessions_last_messages_oldest_first(
    store: Database, tmp_path: Path
) -> None:
    lines = []
    for i in range(4):
        lines.append(old_line("turn_started", "s1", text=f"q{i}", attended=True))
        lines.append(old_line("tool_started", "s1", tool="x", args={}))
        lines.append(old_line("turn_ended", "s1", text=f"a{i}", error=None))
    lines.append(old_line("turn_started", "s0", text="other session"))
    lines.append(old_line("turn_ended", "s1", text=""))  # a turn that said nothing

    found = await _parity(tmp_path, lines, "s1", 3)

    assert [r["text"] for r in found] == ["a2", "q3", "a3"]


@pytest.mark.parametrize("n", [0, -1])
async def test_recent_messages_of_none_is_empty(store: Database, n: int) -> None:
    await events.append("tg-1", "s1", "turn_started", {"text": "q"})

    assert await events.recent_messages("tg-1", "s1", n) == []


async def test_recent_messages_leaves_out_unattended_turns(store: Database, tmp_path: Path) -> None:
    lines = [
        old_line("turn_started", "s1", text="turn off the hall light", attended=True),
        old_line("tool_started", "s1", tool="ha", args={}),
        old_line("turn_ended", "s1", text="Done."),
        old_line("turn_started", "s1", text="Scheduled task: weather", attended=False),
        old_line("tool_started", "s1", tool="x", args={}),
        old_line("turn_ended", "s1", text="Synced."),
        # No attended key: attended, as before. Anything but false: attended.
        old_line("turn_started", "s1", text="no key"),
        old_line("turn_ended", "s1", text="answer"),
        old_line("turn_started", "s1", text="odd value", attended="no"),
        old_line("turn_ended", "s1", text="answer 2"),
    ]

    found = await _parity(tmp_path, lines, "s1", 10)

    assert [r["text"] for r in found] == [
        "turn off the hall light",
        "Done.",
        "no key",
        "answer",
        "odd value",
        "answer 2",
    ]


async def test_recent_messages_leaves_out_other_sessions_and_conversations(
    store: Database, tmp_path: Path
) -> None:
    lines = [
        old_line("turn_started", "s1", text="mine"),
        old_line("turn_started", "s2", text="another session", attended=False),
        old_line("turn_ended", "s1", text="my answer"),
        old_line("turn_ended", "s2", text="its answer"),
    ]
    await events.append("tg-other", "s1", "turn_started", {"text": "another chat"})

    found = await _parity(tmp_path, lines, "s1", 10)

    assert [r["text"] for r in found] == ["mine", "my answer"]


async def test_recent_messages_skips_records_without_text(store: Database, tmp_path: Path) -> None:
    lines = [
        old_line("turn_started", "s1", text="photo only", files=[{"path": "/x"}]),
        old_line("turn_ended", "s1", text=""),
        old_line("turn_started", "s1", files=[]),  # no text key at all
        old_line("turn_ended", "s1", text=None, error="internal"),
        old_line("reflexed", "s1", notes=["did it"], text="not a message"),
        old_line("turn_ended", "s1", text="last"),
    ]

    found = await _parity(tmp_path, lines, "s1", 10)

    assert [r["text"] for r in found] == ["photo only", "last"]


async def test_recent_messages_looks_back_a_bounded_window(
    store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(events, "RECENT_WINDOW", 5)
    for i in range(10):
        await events.append("tg-1", "s1", "turn_started", {"text": f"q{i}"})
        await events.append("tg-1", "s1", "tool_started", {"tool": "x"})
    # Other sessions' records do not use up the window.
    for _ in range(10):
        await events.append("tg-1", "s0", "turn_started", {"text": "other"})

    found = await events.recent_messages("tg-1", "s1", 100)

    # The last 5 records of s1: tool, q8, tool, q9, tool.
    assert [e.data["text"] for e in found] == ["q8", "q9"]


async def test_a_window_starting_mid_turn_treats_that_turn_as_attended(
    store: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old reader's tail could cut a turn's turn_started off; it then took the turn
    as attended. The window does the same."""
    lines = [
        old_line("turn_started", "s1", text="a push", attended=False),
        old_line("tool_started", "s1", tool="x", args={}),
        old_line("turn_ended", "s1", text="pushed reply"),
    ]
    tail = len(("\n".join(lines[1:]) + "\n").encode())
    monkeypatch.setattr(events, "RECENT_WINDOW", 2)

    found = await _parity(tmp_path, lines, "s1", 10, tail_bytes=tail)

    assert [r["text"] for r in found] == ["pushed reply"]


async def _parity(
    tmp_path: Path, lines: list[str], context_id: str, n: int, tail_bytes: int | None = None
) -> list[dict[str, Any]]:
    """Write ``lines`` both as the old transcript file of ``tg-1`` and as events,
    assert recent_messages finds what the old reader found, and return that."""
    path = tmp_path / "tg-1.jsonl"
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    for line in lines:
        record = _parse(line)
        await events.append("tg-1", record.pop("context_id"), record.pop("event"), record)
    old = without_at(old_recent(path, context_id, n, *([tail_bytes] if tail_bytes else [])))

    found = as_old_records(await events.recent_messages("tg-1", context_id, n))

    assert found == old
    return found


def _parse(line: str) -> dict[str, Any]:
    record = json.loads(line)
    del record["at"]
    return record
