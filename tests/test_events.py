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


async def test_recent_messages_includes_injected_messages_once(store: Database) -> None:
    """An injected message is the user's; the follow-up turn its leftovers start
    repeats it, so that turn's own record is left out."""
    await events.append("tg-1", "s1", "turn_started", {"text": "q1", "attended": True})
    await events.append("tg-1", "s1", "injected", {"text": "also", "files": []})
    await events.append("tg-1", "s1", "turn_ended", {"text": "a1"})
    await events.append(
        "tg-1", "s1", "turn_started", {"text": "also", "attended": True, "follow_up": True}
    )
    await events.append("tg-1", "s1", "turn_ended", {"text": "a2"})

    found = await events.recent_messages("tg-1", "s1", 10)

    assert [(r.kind, r.data["text"]) for r in found] == [
        ("turn_started", "q1"),
        ("injected", "also"),
        ("turn_ended", "a1"),
        ("turn_ended", "a2"),
    ]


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


async def test_recent_messages_looks_back_a_bounded_window_of_the_conversation(
    store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(events, "RECENT_WINDOW", 5)
    for i in range(10):
        await events.append("tg-1", "s1", "turn_started", {"text": f"q{i}"})
        await events.append("tg-1", "s1", "tool_started", {"tool": "x"})
    await events.append("tg-1", "s0", "turn_started", {"text": "other"})
    await events.append("tg-2", "s1", "turn_started", {"text": "another chat"})

    found = await events.recent_messages("tg-1", "s1", 100)

    # The conversation's last 5 records: q8, tool, q9, tool, other (s0); another
    # conversation's records are not in its window.
    assert [e.data["text"] for e in found] == ["q8", "q9"]


async def test_other_sessions_records_use_up_the_window_as_in_the_old_file(
    store: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old reader took the conversation file's tail, then filtered by session: a
    session the conversation has moved on from far enough finds nothing."""
    old_session = [
        old_line("turn_started", "s1", text="old question"),
        old_line("turn_ended", "s1", text="old answer"),
    ]
    newer = []
    for i in range(3):
        newer.append(old_line("turn_started", "s2", text=f"q{i}"))
        newer.append(old_line("tool_started", "s2", tool="x", args={}))
        newer.append(old_line("turn_ended", "s2", text=f"a{i}"))
    lines = old_session + newer
    monkeypatch.setattr(events, "RECENT_WINDOW", len(newer))

    assert await _parity(tmp_path, lines, "s1", 10, tail_bytes=_tail(newer)) == []
    found = await _parity(tmp_path, lines, "s2", 2, tail_bytes=_tail(newer))
    assert [r["text"] for r in found] == ["q2", "a2"]


async def test_intervening_sessions_inside_the_window_leave_the_session_its_messages(
    store: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = [
        old_line("turn_started", "s1", text="cut off", attended=False),  # outside
        old_line("turn_ended", "s1", text="first"),
        old_line("turn_started", "s2", text="elsewhere"),
        old_line("turn_ended", "s2", text="there"),
        old_line("turn_started", "s1", text="back", attended=True),
        old_line("turn_started", "s3", text="push", attended=False),
        old_line("turn_ended", "s1", text="welcome back"),
        old_line("turn_ended", "s3", text="pushed"),
    ]
    monkeypatch.setattr(events, "RECENT_WINDOW", len(lines) - 1)

    found = await _parity(tmp_path, lines, "s1", 10, tail_bytes=_tail(lines[1:]))

    # The window starts mid-turn: that turn counts as attended, as it did.
    assert [r["text"] for r in found] == ["first", "back", "welcome back"]


async def test_large_records_window_parity(
    store: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Records of ~20 KB (long replies, big tool arguments): where the window covers
    the same records as the old byte tail, the answer is the same — an unattended
    turn's opener cut off included."""
    big = "x" * 20_000
    lines = [
        old_line("turn_started", "s1", text="a push", attended=False),
        old_line("tool_started", "s1", tool="write", args={"content": big}),
        old_line("turn_ended", "s1", text="pushed " + big),
        old_line("turn_started", "s2", text="other " + big),
        old_line("turn_started", "s1", text="hello"),
        old_line("tool_started", "s1", tool="write", args={"content": big}),
        old_line("turn_ended", "s1", text="long reply " + big),
    ]
    for cut in (1, 2, 4):  # the window starts after the opener, mid-turn, after the turn
        monkeypatch.setattr(events, "RECENT_WINDOW", len(lines) - cut)
        await _clear(store)

        found = await _parity(tmp_path, lines, "s1", 10, tail_bytes=_tail(lines[cut:]))

        assert found[-2:] == [
            {"event": "turn_started", "context_id": "s1", "text": "hello"},
            {"event": "turn_ended", "context_id": "s1", "text": "long reply " + big},
        ]
        assert any(r["text"].startswith("pushed") for r in found) == (cut < 4)


async def test_the_window_counts_records_not_bytes(store: Database) -> None:
    """The accepted approximation: through records bigger than average the window
    reaches further back than the old 256 KB tail (through smaller ones, less far)."""
    await events.append("tg-1", "s1", "turn_started", {"text": "still found"})
    for _ in range(20):  # ~400 KB of another session's records, far past 256 KB
        await events.append("tg-1", "s2", "tool_started", {"args": {"content": "x" * 20_000}})

    found = await events.recent_messages("tg-1", "s1", 10)

    assert [e.data["text"] for e in found] == ["still found"]


async def test_recent_messages_finds_records_by_the_ids_they_were_appended_with(
    store: Database,
) -> None:
    """Ids with NUL or a lone surrogate are stored made storable; reading them back by
    the original ids works (and PostgreSQL never sees the unstorable characters)."""
    await events.append("tg-\x001", "ctx\ud800", "turn_started", {"text": "hi"})

    [found] = await events.recent_messages("tg-\x001", "ctx\ud800", 10)

    assert (found.conversation_id, found.context_id, found.data) == (
        "tg-\ufffd1",
        "ctx\ufffd",
        {"text": "hi"},
    )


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


def _tail(lines: list[str]) -> int:
    """How many bytes of the file's end ``lines`` (its last ones) take."""
    return len("".join(line + "\n" for line in lines).encode())


async def _clear(store: Database) -> None:
    async with store.begin() as conn:
        await conn.execute(sa.delete(schema.Event))


def _parse(line: str) -> dict[str, Any]:
    record = json.loads(line)
    del record["at"]
    return record


async def test_insert_returns_each_event_with_its_own_id_in_one_statement(
    store: Database,
) -> None:
    """A batch is one INSERT on either dialect (no row-at-a-time RETURNING), and each
    id comes back with its own row, whatever order the database returns them in."""
    records = [
        events.prepare(f"tg-{n % 3}", f"s{n % 2}", "turn_started", {"text": f"m{n}", "n": n})
        for n in range(100)
    ]
    inserts: list[str] = []

    def count(conn, cursor, statement, parameters, context, executemany) -> None:
        if statement.lstrip().upper().startswith("INSERT"):
            inserts.append(statement)

    engine = store.engine.sync_engine
    sa.event.listen(engine, "before_cursor_execute", count)
    try:
        stored = await events.insert(records)
    finally:
        sa.event.remove(engine, "before_cursor_execute", count)

    assert len(inserts) == 1
    assert [e.data["n"] for e in stored] == list(range(100))
    assert [e.id for e in stored] == sorted(e.id for e in stored)
    by_id = {e.id: e for e in await events.get_many([e.id for e in stored])}
    for event in stored:
        assert by_id[event.id] == event
