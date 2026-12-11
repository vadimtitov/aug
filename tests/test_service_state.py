"""aug.storage.service_state — small keyed runtime state — on SQLite, and on PostgreSQL
when TEST_POSTGRES_URL is set (each test in a fresh database at the newest migration)."""

import asyncio
import threading
from datetime import UTC, datetime, timedelta

import pytest

from aug.storage import Database, StorageError, service_state

# ── get / put / delete ───────────────────────────────────────────────────────


async def test_a_missing_key_reads_as_none(store: Database) -> None:
    assert await service_state.get("job:dream_light") is None


async def test_put_then_get_round_trips_the_value(store: Database) -> None:
    value = {
        "id": "abc123",
        "action": "install",
        "server_name": "postgres",
        "state": "restart_pending",
        "created_at": 1700000000.0,
        "args": ["-y", "ü — 日本 🎉"],
        "credentials": [{"target_name": "X", "bound": False}],
        "literal_inputs": {},
    }

    await service_state.put("mcp_operation:abc123", value)

    assert await service_state.get("mcp_operation:abc123") == value


async def test_put_overwrites_and_keeps_when_the_key_was_first_written(store: Database) -> None:
    before = datetime.now(UTC) - timedelta(seconds=5)
    await service_state.put("job:a", {"finished_at": "1"})
    [first] = await service_state.entries("job:")

    await service_state.put("job:a", {"finished_at": "2"})

    [entry] = await service_state.entries("job:")
    assert entry.value == {"finished_at": "2"}
    assert entry.created_at == first.created_at
    assert before <= entry.created_at <= entry.updated_at <= datetime.now(UTC)
    assert entry.created_at.tzinfo is UTC


async def test_delete_reports_whether_there_was_a_row(store: Database) -> None:
    await service_state.put("mcp_install_plan:t", {"id": "p"})

    assert await service_state.delete("mcp_install_plan:t") is True
    assert await service_state.delete("mcp_install_plan:t") is False
    assert await service_state.get("mcp_install_plan:t") is None


async def test_items_are_independent_rows(store: Database) -> None:
    await service_state.put("job:a", {"finished_at": "1"})
    await service_state.put("job:b", {"finished_at": "2"})

    await service_state.delete("job:a")

    assert await service_state.get("job:b") == {"finished_at": "2"}


# ── entries ──────────────────────────────────────────────────────────────────


async def test_entries_lists_a_prefix_in_the_order_keys_were_first_written(
    store: Database,
) -> None:
    for key in ("mcp_operation:zz", "mcp_operation:aa", "job:x", "mcp_operation:mm"):
        await service_state.put(key, {"key": key})
    await service_state.put("mcp_operation:zz", {"rewritten": True})  # keeps its place

    entries = await service_state.entries("mcp_operation:")

    assert [e.key for e in entries] == ["mcp_operation:zz", "mcp_operation:aa", "mcp_operation:mm"]
    assert entries[0].value == {"rewritten": True}


async def test_entries_takes_the_prefix_literally_and_case_sensitively(store: Database) -> None:
    for key in ("job:a", "JOB:b", "job_c", "job%d", "jobs:e"):
        await service_state.put(key, {})

    assert [e.key for e in await service_state.entries("job:")] == ["job:a"]
    assert [e.key for e in await service_state.entries("job%")] == ["job%d"]
    assert [e.key for e in await service_state.entries("job_")] == ["job_c"]
    assert len(await service_state.entries("")) == 5


# ── update ───────────────────────────────────────────────────────────────────


async def test_update_creates_changes_and_leaves_alone(store: Database) -> None:
    assert await service_state.update("k", lambda v: {"n": 1} if v is None else None) == {"n": 1}
    assert await service_state.update("k", lambda v: {"n": v["n"] + 1}) == {"n": 2}
    assert await service_state.update("k", lambda v: None) is None

    assert await service_state.get("k") == {"n": 2}
    assert await service_state.update("absent", lambda v: None) is None
    assert await service_state.get("absent") is None


async def test_concurrent_updates_of_one_key_each_see_the_last(store: Database) -> None:
    """Read and write are one step: no increment is lost, however they interleave."""
    await service_state.put("counter", {"n": 0})

    await asyncio.gather(
        *(service_state.update("counter", lambda v: {"n": v["n"] + 1}) for _ in range(30))
    )

    assert await service_state.get("counter") == {"n": 30}


async def test_concurrent_first_updates_of_a_new_key_create_it_once(store: Database) -> None:
    results = await asyncio.gather(
        *(
            service_state.update("plan", lambda v, i=i: {"by": i} if v is None else v)
            for i in range(5)
        )
    )

    stored = await service_state.get("plan")
    assert all(result == stored for result in results)


def _freeze_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every write in service_state reads the same "now", as a coarse or stepped-back
    clock would give it."""
    fixed = datetime(2026, 12, 10, 12, tzinfo=UTC)

    async def frozen(session) -> datetime:
        await session.connection()
        return fixed

    monkeypatch.setattr(service_state, "now", frozen)


async def test_every_write_moves_the_version_forward_even_on_a_frozen_clock(
    store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    _freeze_clock(monkeypatch)
    await service_state.put("k", {"n": 0})
    [first] = await service_state.entries("k")
    await service_state.put("k", {"n": 1})
    [second] = await service_state.entries("k")
    await service_state.update("k", lambda v: {"n": 2})
    [third] = await service_state.entries("k")

    assert first.updated_at < second.updated_at < third.updated_at
    assert first.created_at == third.created_at


async def test_a_put_between_an_updates_read_and_its_write_is_not_lost(
    store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another connection's put lands after update() read the row and before it
    writes, on a frozen clock: the update must see it (SQLite: its write misses and it
    reads again) or wait for it (PostgreSQL: the row lock holds the put until the
    update commits). Either way neither write is lost: 100 + 1, or 100 last."""
    _freeze_clock(monkeypatch)
    await service_state.put("counter", {"n": 0})
    url = store.engine.url.render_as_string(hide_password=False)
    local = threading.local()  # the other thread's own Database (an engine per loop)
    monkeypatch.setattr(service_state, "get_database", lambda: getattr(local, "database", store))

    async def put_elsewhere() -> None:
        local.database = Database(url)
        try:
            await service_state.put("counter", {"n": 100})
        finally:
            await local.database.dispose()

    writer = threading.Thread(target=asyncio.run, args=(put_elsewhere(),))
    reads = []

    def increment(value: dict | None) -> dict:
        reads.append(value)
        if len(reads) == 1:
            writer.start()
            writer.join(timeout=2)  # PostgreSQL: still waiting for the row lock
        return {"n": value["n"] + 1}

    written = await service_state.update("counter", increment)
    await asyncio.to_thread(writer.join)
    stored = await service_state.get("counter")

    if store.engine.dialect.name == "sqlite":
        assert reads == [{"n": 0}, {"n": 100}]
        assert written == stored == {"n": 101}
    else:
        assert reads == [{"n": 0}]
        assert written == {"n": 1}
        assert stored == {"n": 100}


# ── what PostgreSQL can't store ──────────────────────────────────────────────


async def test_unstorable_strings_and_floats_are_replaced_keys_included(store: Database) -> None:
    """A NUL, a lone surrogate (registry text an install plan carries) and NaN: stored
    as U+FFFD and the float's name, on PostgreSQL as on SQLite; the key finds its row
    however it was spelled."""
    await service_state.put(
        "mcp_install_plan:t\x00\ud800",
        {"description": "nul\x00 here", "k\ud800": ["\udfff"], "x": float("nan")},
    )

    expected = {"description": "nul� here", "k�": ["�"], "x": "NaN"}
    assert await service_state.get("mcp_install_plan:t\x00\ud800") == expected
    assert await service_state.get("mcp_install_plan:t��") == expected
    [entry] = await service_state.entries("mcp_install_plan:")
    assert entry.key == "mcp_install_plan:t��"
    assert await service_state.update("mcp_install_plan:t\x00\ud800", lambda v: v) == expected
    assert await service_state.delete("mcp_install_plan:t\ud800\x00") is True


async def test_update_many_locks_in_the_order_of_the_stored_keys(
    store: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "k\x00" sorts before "kz", but is stored as "k\ufffd", which sorts after it:
    rows are taken in stored order, so every batch locks them in the same order, and
    results come back under the keys the caller gave."""
    taken: list[str] = []
    update_one = service_state._update_one

    async def recording(session, insert, stored_key, change, stamp):
        taken.append(stored_key)
        return await update_one(session, insert, stored_key, change, stamp)

    monkeypatch.setattr(service_state, "_update_one", recording)
    results = await service_state.update_many({"k\x00": lambda _: {"a": 1}, "kz": lambda _: {}})

    assert taken == ["kz", "k\ufffd"]
    assert results == {"k\x00": {"a": 1}, "kz": {}}
    assert await service_state.get("k\ufffd") == {"a": 1}


async def test_update_many_refuses_two_keys_stored_as_one(store: Database) -> None:
    with pytest.raises(ValueError, match="stored as one key"):
        await service_state.update_many({"k\x00": lambda _: {}, "k\ufffd": lambda _: {}})

    assert await service_state.get("k\ufffd") is None


async def test_a_database_failure_is_a_storage_error(store: Database) -> None:
    async with store.begin() as conn:
        await conn.exec_driver_sql("DROP TABLE service_state")

    with pytest.raises(StorageError):
        await service_state.get("job:a")
    with pytest.raises(StorageError):
        await service_state.put("job:a", {})
