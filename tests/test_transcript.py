"""aug.core.transcript — the background writer and the bounded read — against the
test's SQLite database. (What a turn writes: tests/test_harness.py; the query itself:
tests/test_events.py.)"""

import asyncio
import logging
import time

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from aug.core import transcript as transcript_module
from aug.core.transcript import Transcript, Transcripts, transcripts
from aug.storage import Database, StorageError, events
from tests.fixtures.storage import slow_session_close, transcript_records


@pytest.fixture(autouse=True)
def database(db: Database) -> Database:
    return db


# How long a test waits for something it expects to happen soon, at most.
SOON = 10.0


async def hung(*_: object) -> None:
    await asyncio.sleep(3600)


class Hung:
    """A patched coroutine function that hangs, and says when it has been entered."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()

    async def __call__(self, *_: object) -> None:
        self.entered.set()
        await asyncio.sleep(3600)


class HeldClose:
    """The next session's close is held until ``release`` is set (SQLAlchemy finishes
    a close even when cancelled, as for a hung database's rollback): ``entered`` once
    it is held, ``completed`` once it has really closed.  Every later session closes
    as usual."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.completed = asyncio.Event()
        close = AsyncSession.close
        first = True

        async def held_close(session: AsyncSession) -> None:
            nonlocal first
            if not first:
                await close(session)
                return
            first = False
            self.entered.set()
            try:
                await self.release.wait()
                await close(session)
            finally:
                self.completed.set()

        monkeypatch.setattr(AsyncSession, "close", held_close)

    async def until_entered(self) -> None:
        await asyncio.wait_for(self.entered.wait(), SOON)

    async def finish(self) -> None:
        """Release the held close and wait until it has completed."""
        self.release.set()
        await asyncio.wait_for(self.completed.wait(), SOON)


def write_deadline_passes_when(monkeypatch: pytest.MonkeyPatch, event: asyncio.Event) -> None:
    """The writer's wait for its next INSERT (``_WRITE_SECONDS``) runs out when
    ``event`` is set, not after a time that a loaded host might overrun before the
    INSERT gets where the test wants it; later INSERTs are waited for ``SOON``."""
    marker = 0.0501  # a timeout nothing else waits with; logged as 0.1s
    monkeypatch.setattr(transcript_module, "_WRITE_SECONDS", marker)
    wait = asyncio.wait
    fired = False

    async def wait_for_event(fs, **options):
        nonlocal fired
        if options.get("timeout") != marker:
            return await wait(fs, **options)
        if fired:
            return await wait(fs, **{**options, "timeout": SOON})
        fired = True
        await event.wait()
        return await wait(fs, **{**options, "timeout": 0})

    monkeypatch.setattr(asyncio, "wait", wait_for_event)


async def until(condition, seconds: float = SOON) -> None:
    """Wait until ``condition()`` holds; fail after ``seconds``."""
    async with asyncio.timeout(seconds):
        while not condition():  # noqa: ASYNC110 — no event announces these states
            await asyncio.sleep(0.005)


class Running:
    """How many calls of a patched coroutine function are running, at most."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, owner: object, name: str) -> None:
        self.now = self.most = self.calls = 0
        original = getattr(owner, name)

        async def counted(*args: object, **kwargs: object) -> object:
            self.calls += 1
            self.now += 1
            self.most = max(self.most, self.now)
            try:
                return await original(*args, **kwargs)
            finally:
                self.now -= 1

        monkeypatch.setattr(owner, name, counted)


# ── the writer ───────────────────────────────────────────────────────────────


async def test_append_never_waits_for_a_hung_database(monkeypatch) -> None:
    monkeypatch.setattr(events, "insert", hung)

    started = time.monotonic()
    for i in range(100):
        Transcript("tg-1").append("tool_started", "s1", tool=f"t{i}")

    assert time.monotonic() - started < 0.1


async def test_append_never_waits_for_a_slow_session_close(monkeypatch) -> None:
    close = HeldClose(monkeypatch)
    t = Transcript("tg-1")

    t.append("turn_started", "s1", text="q")
    await close.until_entered()  # the writer is now closing its INSERT's session
    started = time.monotonic()
    t.append("turn_ended", "s1", text="a")

    assert time.monotonic() - started < 0.05
    await close.finish()
    assert [r["text"] for r in await transcript_records("tg-1")] == ["q", "a"]


async def test_a_burst_is_written_in_append_order(monkeypatch) -> None:
    monkeypatch.setattr(transcript_module, "_BATCH", 7)
    inserts: list[int] = []
    insert = events.insert

    async def counting(records) -> None:
        inserts.append(len(records))
        await insert(records)

    monkeypatch.setattr(events, "insert", counting)
    appended: dict[str, list[int]] = {"tg-1": [], "tg-2": [], "tg-3": []}
    for i in range(300):
        conversation = f"tg-{i % 3 + 1}"
        Transcript(conversation).append("tool_started", "s", n=i)
        appended[conversation].append(i)
        if i % 50 == 0:
            await asyncio.sleep(0)  # let the writer in mid-burst

    for conversation, numbers in appended.items():
        assert [r["n"] for r in await transcript_records(conversation)] == numbers
    assert sum(inserts) == 300 and max(inserts) == 7 and len(inserts) < 300


async def test_a_full_queue_drops_records_and_warns_now_and_then(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(transcript_module, "_QUEUE_SIZE", 5)
    monkeypatch.setattr(transcript_module, "_DROPPED_WARNING_SECONDS", 3600)
    insert = Hung()
    monkeypatch.setattr(events, "insert", insert)
    dropped_before = transcripts.dropped
    t = Transcript("tg-1")

    with caplog.at_level(logging.WARNING, logger="aug.core.transcript"):
        for i in range(20):  # the writer has not run yet: 5 queued, 15 dropped
            t.append("tool_started", "s1", n=i)
        # The writer has taken the 5 (and hangs on them).
        await asyncio.wait_for(insert.entered.wait(), SOON)
        monkeypatch.setattr(transcript_module, "_DROPPED_WARNING_SECONDS", 0)
        for i in range(6):  # 5 queued, 1 dropped
            t.append("tool_started", "s1", n=i)

    assert transcripts.dropped - dropped_before == 16
    assert [r.getMessage() for r in caplog.records] == [
        "transcript: 1 record(s) dropped since the last warning: the queue is full",
        "transcript: 15 record(s) dropped since the last warning: the queue is full",
    ]


async def test_the_writer_survives_a_failing_insert(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = 0
    insert = events.insert

    async def failing_once(records) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise StorageError("connection reset")
        await insert(records)

    monkeypatch.setattr(events, "insert", failing_once)
    t = Transcript("tg-1")

    with caplog.at_level(logging.WARNING, logger="aug.core.transcript"):
        t.append("turn_started", "s1", text="lost")
        assert await transcripts.flush(5)
        t.append("turn_started", "s1", text="kept")

        assert [r["text"] for r in await transcript_records("tg-1")] == ["kept"]
    assert [r.getMessage() for r in caplog.records] == [
        "transcript write failed: 1 record(s) dropped, conversations=tg-1"
    ]


async def test_a_timed_out_insert_holds_back_writing_until_it_has_finished(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The INSERT commits, then its session's close is held: the writer gives up on it
    and goes on, dropping what comes while it still runs (so it can never land after
    them), and writes again once it has finished."""
    close = HeldClose(monkeypatch)
    inserts = Running(monkeypatch, events, "insert")
    dropped_before = transcripts.dropped
    t = Transcript("tg-1")

    with caplog.at_level(logging.WARNING, logger="aug.core.transcript"):
        write_deadline_passes_when(monkeypatch, close.entered)
        t.append("turn_started", "s1", text="given up on")
        await close.until_entered()
        assert await transcripts.flush(SOON)  # the writer is past it
        t.append("turn_ended", "s1", text="dropped 1")
        t.append("turn_started", "s1", text="dropped 2")
        assert await transcripts.flush(SOON)
        assert inserts.now == 1  # the one left behind, still closing

        await close.finish()
        await until(lambda: inserts.now == 0)
        t.append("turn_ended", "s1", text="written")

        assert [r["text"] for r in await transcript_records("tg-1")] == [
            "given up on",
            "written",
        ]
    assert transcripts.dropped - dropped_before == 2
    assert inserts.calls == 2 and inserts.most == 1
    assert [r.getMessage() for r in caplog.records] == [
        "transcript write failed: no answer within 0.1s, 1 record(s) given up for lost, "
        "conversations=tg-1",
        "transcript: 2 record(s) dropped since the last warning: "
        "a timed-out INSERT is still running",
    ]


async def test_close_writes_what_is_queued(monkeypatch) -> None:
    slow_session_close(monkeypatch, 0.1)
    t = Transcript("tg-1")
    for i in range(10):
        t.append("tool_started", "s1", n=i)

    await transcripts.close()

    assert [r["n"] for r in await transcript_records("tg-1")] == list(range(10))


async def test_close_is_bounded_when_the_database_hangs(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(transcript_module, "_CLOSE_SECONDS", 0.1)
    monkeypatch.setattr(transcript_module, "_STOP_SECONDS", 0.1)
    entered, release = asyncio.Event(), asyncio.Event()

    async def stubborn(*_: object) -> None:
        """Hangs, and does not stop when cancelled until released (like a session's
        close)."""
        entered.set()
        try:
            await asyncio.sleep(3600)
        finally:
            await asyncio.shield(release.wait())

    monkeypatch.setattr(events, "insert", stubborn)
    inserts = Running(monkeypatch, events, "insert")
    Transcript("tg-1").append("turn_started", "s1", text="q")
    await asyncio.wait_for(entered.wait(), SOON)

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="aug.core.transcript"):
        await transcripts.close()

    assert time.monotonic() - started < 0.4
    assert [r.getMessage() for r in caplog.records] == [
        "transcript: 1 record(s) not written by shutdown, 0 of them dropped from the queue"
    ]
    release.set()  # the cancelled insert finishes before the test's loop closes
    await until(lambda: inserts.now == 0)


async def test_records_appended_during_close_are_dropped(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    close = HeldClose(monkeypatch)
    writers = Running(monkeypatch, Transcripts, "_write")
    dropped_before = transcripts.dropped
    t = Transcript("tg-1")
    t.append("turn_started", "s1", text="queued")
    await close.until_entered()

    with caplog.at_level(logging.WARNING, logger="aug.core.transcript"):
        closing = asyncio.create_task(transcripts.close())
        await until(lambda: transcripts._closing)
        t.append("turn_ended", "s1", text="during close")
        close.release.set()
        await closing

    assert transcripts.dropped - dropped_before == 1
    assert [r.getMessage() for r in caplog.records] == [
        "transcript: 1 record(s) dropped since the last warning: the writer is closing"
    ]
    assert [r["text"] for r in await transcript_records("tg-1")] == ["queued"]
    assert writers.calls == 1


async def test_nothing_is_written_after_a_timed_out_close(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Close gives up on an INSERT whose session's close is held, with batches queued
    behind it: they are dropped, and once the held INSERT finishes nothing starts —
    no INSERT, no writer — until a record is appended again."""
    monkeypatch.setattr(transcript_module, "_BATCH", 1)
    monkeypatch.setattr(transcript_module, "_CLOSE_SECONDS", 0.05)
    monkeypatch.setattr(transcript_module, "_STOP_SECONDS", SOON)
    close = HeldClose(monkeypatch)
    writers = Running(monkeypatch, Transcripts, "_write")
    inserts = Running(monkeypatch, events, "insert")
    dropped_before = transcripts.dropped
    t = Transcript("tg-1")
    for text in ("held", "queued 1", "queued 2", "queued 3"):
        t.append("tool_started", "s1", text=text)
    await close.until_entered()

    with caplog.at_level(logging.WARNING, logger="aug.core.transcript"):
        await transcripts.close()
    assert [r.getMessage() for r in caplog.records] == [
        "transcript: 4 record(s) not written by shutdown, 3 of them dropped from the queue"
    ]
    assert transcripts.dropped - dropped_before == 3
    assert await transcripts.flush(0)  # nobody waits for what was given up
    assert (writers.now, inserts.now) == (0, 1)  # only the INSERT left behind runs

    await close.finish()
    await until(lambda: transcripts._stuck is None)  # its done-callback has run
    assert (writers.now, inserts.now) == (0, 0)
    assert (writers.calls, inserts.calls) == (1, 1)

    t.append("tool_started", "s1", text="after")
    assert [r["text"] for r in await transcript_records("tg-1")] == ["held", "after"]
    assert (writers.calls, inserts.calls) == (2, 2)
    assert writers.most == 1 and inserts.most == 1


async def test_a_close_cancelled_during_its_flush_still_stops_the_writer(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The task awaiting close() is cancelled while it waits for a held INSERT: the
    writer is still stopped and the queue dropped (counted), the cancellation goes
    through, and once the held INSERT finishes nothing more is written."""
    monkeypatch.setattr(transcript_module, "_BATCH", 1)
    monkeypatch.setattr(transcript_module, "_STOP_SECONDS", SOON)
    close = HeldClose(monkeypatch)
    writers = Running(monkeypatch, Transcripts, "_write")
    inserts = Running(monkeypatch, events, "insert")
    dropped_before = transcripts.dropped
    t = Transcript("tg-1")
    for text in ("held", "queued 1", "queued 2"):
        t.append("tool_started", "s1", text=text)
    await close.until_entered()

    with caplog.at_level(logging.WARNING, logger="aug.core.transcript"):
        closing = asyncio.create_task(transcripts.close())
        await until(lambda: transcripts._closing)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await closing

    assert [r.getMessage() for r in caplog.records] == [
        "transcript: 3 record(s) not written by shutdown, 2 of them dropped from the queue"
    ]
    assert transcripts.dropped - dropped_before == 2
    assert transcripts._stopped and not transcripts._closing
    assert await transcripts.flush(0)
    assert (writers.now, inserts.now) == (0, 1)

    await close.finish()
    await until(lambda: transcripts._stuck is None)
    assert (writers.now, inserts.now) == (0, 0)
    assert (writers.calls, inserts.calls) == (1, 1)
    assert [r["text"] for r in await transcript_records("tg-1")] == ["held"]


async def test_an_append_waits_for_the_insert_close_gave_up_on(monkeypatch) -> None:
    """Appended while the INSERT close gave up on still runs: dropped, no writer
    starts; appended once it has finished: written."""
    monkeypatch.setattr(transcript_module, "_CLOSE_SECONDS", 0.05)
    close = HeldClose(monkeypatch)
    writers = Running(monkeypatch, Transcripts, "_write")
    inserts = Running(monkeypatch, events, "insert")
    dropped_before = transcripts.dropped
    t = Transcript("tg-1")
    t.append("turn_started", "s1", text="before")
    await close.until_entered()
    await transcripts.close()

    t.append("turn_ended", "s1", text="while it runs")
    assert transcripts.dropped - dropped_before == 1
    assert (writers.now, inserts.now) == (0, 1)

    await close.finish()
    await until(lambda: transcripts._stuck is None)
    t.append("turn_ended", "s1", text="after")

    assert [r["text"] for r in await transcript_records("tg-1")] == ["before", "after"]
    assert writers.calls == 2 and writers.most == 1
    assert inserts.calls == 2 and inserts.most == 1


async def test_the_writer_starts_again_after_close() -> None:
    t = Transcript("tg-1")
    t.append("turn_started", "s1", text="before")
    await transcripts.close()

    t.append("turn_started", "s1", text="after")

    assert [r["text"] for r in await transcript_records("tg-1")] == ["before", "after"]


# ── recent ───────────────────────────────────────────────────────────────────


async def test_recent_reads_the_records_just_queued() -> None:
    t = Transcript("tg-1")
    t.append("turn_started", "s1", text="q")
    t.append("turn_ended", "s1", text="a")

    assert [e.data["text"] for e in await t.recent("s1", 5)] == ["q", "a"]


async def test_recent_is_bounded_when_the_session_closes_slowly(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The read is left behind, not waited for: its session's close (which SQLAlchemy
    finishes even when cancelled) carries on in the background."""
    await events.append("tg-1", "s1", "turn_started", {"text": "q"})
    close = HeldClose(monkeypatch)
    monkeypatch.setattr(transcript_module, "_READ_SECONDS", 0.1)
    reads = Running(monkeypatch, events, "recent_messages")
    t = Transcript("tg-1")

    started = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="aug.core.transcript"):
        assert await t.recent("s1", 5) == []
        # One abandoned read per conversation: the next does not start another.
        assert await t.recent("s1", 5) == []
    assert time.monotonic() - started < 0.4
    assert [r.getMessage() for r in caplog.records] == [
        "transcript read failed conversation=tg-1: no answer within 0.1s",
        "transcript read skipped conversation=tg-1: the last one has not finished",
    ]

    await close.finish()  # the abandoned read is done: reads work again
    await until(lambda: not transcripts._reads)
    assert reads.calls == 1
    monkeypatch.setattr(transcript_module, "_READ_SECONDS", 3.0)
    assert [e.data["text"] for e in await t.recent("s1", 5)] == ["q"]


async def test_a_cancelled_read_returns_promptly_despite_a_slow_session_close(
    monkeypatch,
) -> None:
    """/stop while a reflex reads the history."""
    await events.append("tg-1", "s1", "turn_started", {"text": "q"})
    close = HeldClose(monkeypatch)
    reader = asyncio.create_task(Transcript("tg-1").recent("s1", 5))
    await close.until_entered()  # inside the read, closing its session

    started = time.monotonic()
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader

    assert time.monotonic() - started < 0.2
    await close.finish()
    await until(lambda: not transcripts._reads)


async def test_one_read_per_conversation_at_a_time(monkeypatch) -> None:
    """Concurrent reads while the first one's session closes slowly: only it runs, the
    others return [] at once, and the slot frees only when it is really done."""
    await events.append("tg-1", "s1", "turn_started", {"text": "q"})
    close = HeldClose(monkeypatch)
    monkeypatch.setattr(transcript_module, "_READ_SECONDS", 0.1)
    reads = Running(monkeypatch, events, "recent_messages")
    t = Transcript("tg-1")

    async def timed() -> tuple[list[events.Event], float]:
        started = time.monotonic()
        return await t.recent("s1", 5), time.monotonic() - started

    results = await asyncio.gather(*(timed() for _ in range(5)))

    assert [found for found, _ in results] == [[]] * 5
    assert sorted(seconds for _, seconds in results)[3] < 0.05  # all but the first
    assert reads.calls == 1
    await close.until_entered()
    assert reads.now == 1  # cancelled, still closing its session: the slot is taken
    assert await t.recent("s1", 5) == [] and reads.calls == 1

    await close.finish()
    await until(lambda: reads.now == 0 and not transcripts._reads)
    monkeypatch.setattr(transcript_module, "_READ_SECONDS", 3.0)
    assert [e.data["text"] for e in await t.recent("s1", 5)] == ["q"]
    assert reads.most == 1


async def test_recent_reads_back_records_just_queued_under_an_unstorable_id(
    monkeypatch,
) -> None:
    """A NUL in the id: the read waits for the records queued under the stored id."""
    insert = events.insert

    async def slow_insert(records) -> None:
        await asyncio.sleep(0.1)
        await insert(records)

    monkeypatch.setattr(events, "insert", slow_insert)
    t = Transcript("tg-\x00x")
    t.append("turn_started", "s\x00", text="q")
    t.append("turn_ended", "s\x00", text="a")

    assert [e.data["text"] for e in await t.recent("s\x00", 5)] == ["q", "a"]


async def test_recent_waits_for_the_writer_no_longer_than_its_bound(monkeypatch) -> None:
    monkeypatch.setattr(events, "insert", hung)
    monkeypatch.setattr(transcript_module, "_READ_SECONDS", 0.2)
    monkeypatch.setattr(transcript_module, "_FLUSH_SECONDS", 0.1)
    t = Transcript("tg-1")
    t.append("turn_started", "s1", text="stuck in the queue")

    started = time.monotonic()
    assert await t.recent("s1", 5) == []

    assert time.monotonic() - started < 0.4


async def test_recent_of_none_reads_nothing(monkeypatch) -> None:
    monkeypatch.setattr(events, "recent_messages", hung)

    assert await Transcript("tg-1").recent("s1", 0) == []
