"""AUG's own append-only record of every turn, kept in the ``events`` table.

Written by ``Harness.run()`` the same way on every harness; never fed back to the agent.
It never costs a turn anything: ``append`` only queues, ``recent`` is bounded in time.
The writer's and the read's contract: ``docs/design/storage.md``, "Events".
"""

import asyncio
import logging
import math
import time
from pathlib import Path
from typing import Any

from aug.storage import events
from aug.storage.events import Event, NewEvent
from aug.utils.storage import file_sha256

# Records waiting to be written at most; past that a new record is dropped.
_QUEUE_SIZE = 10_000
# Records one INSERT writes at most.
_BATCH = 100
# How long the writer waits for one INSERT before it gives its records up for lost.
_WRITE_SECONDS = 30.0
# How long recent() may take in all: the wait for the writer, then the read.
_READ_SECONDS = 3.0
# How much of that recent() gives the writer to write the conversation's queued records.
_FLUSH_SECONDS = 1.0
# How long close() waits for the queue to be written, and then for the writer to stop.
_CLOSE_SECONDS = 5.0
_STOP_SECONDS = 1.0
# How long file_record() may take to read a file's size and hash.  A timed-out read
# keeps its thread until the read returns.
_HASH_SECONDS = 3.0
# How often at most dropped records are logged, for each reason.
_DROPPED_WARNING_SECONDS = 60.0

# Why records are dropped without being tried (the rate-limited warnings).
_QUEUE_FULL = "the queue is full"
_INSERT_STUCK = "a timed-out INSERT is still running"
_CLOSING = "the writer is closing"
_STOPPING = "the last writer has not stopped yet"

logger = logging.getLogger(__name__)


class Transcript:
    """The transcript of one conversation."""

    def __init__(self, conversation_id: str) -> None:
        self.conversation_id = conversation_id

    def append(self, kind: str, context_id: str, **fields: Any) -> None:
        """Queue one record, written after every record queued before it.  Never raises
        or waits: a record that cannot be stored (or written) is logged and dropped."""
        try:
            record = events.prepare(self.conversation_id, context_id, kind, fields)
        except Exception:
            logger.warning(
                "transcript record dropped conversation=%s kind=%s: it cannot be stored",
                self.conversation_id,
                kind,
                exc_info=True,
            )
            return
        transcripts.add(record)

    async def recent(self, context_id: str, n: int) -> list[Event]:
        """``events.recent_messages`` of session ``context_id``; [] when they can't be
        read within ``_READ_SECONDS``."""
        return await transcripts.recent(self.conversation_id, context_id, n)


class Transcripts:
    """Every conversation's transcript, as the harness uses it: records written in the
    background in the order they were queued, reads bounded in time.  One per process
    (``transcripts``); the writer starts on the first record and stops with ``close()``.

    Why tasks of their own: ``asyncio.timeout()`` around a database call does not bound
    it, since SQLAlchemy finishes closing a session even when its task is cancelled.  So
    an INSERT or a read that takes too long is cancelled and left behind, not awaited.
    Invariants: at most one INSERT runs at a time — while one left behind (``_stuck``)
    still runs, the writer drops what it takes rather than start another, so a late
    commit never lands after records queued behind it; only ``add()`` starts a writer,
    and only once the last writer and ``_stuck`` are gone.  Records are numbered as they
    are queued; ``_written`` is the last one the writer is done with (inserted or
    dropped).  Every map is keyed by ``events.storable_id``, however the caller spelled
    the id.
    """

    def __init__(self) -> None:
        self.dropped = 0  # records dropped without being tried, ever
        self._queue: asyncio.Queue[tuple[int, NewEvent]] = asyncio.Queue(_QUEUE_SIZE)
        self._writer: asyncio.Task[None] | None = None
        self._stuck: asyncio.Task[list[Event]] | None = None  # a timed-out INSERT still running
        self._closing = False
        self._stopped = False  # close() cancelled the writer; add() clears it
        self._queued = 0
        self._written = 0
        self._last_of: dict[str, int] = {}  # conversation → its last queued record
        self._progress = asyncio.Event()  # set (and replaced) whenever _written moves
        # conversation → its read, from before it starts until it is done
        self._reads: dict[str, asyncio.Task[list[Event]] | None] = {}
        self._unreported: dict[str, tuple[int, float]] = {}  # reason → (count, last warned)

    def add(self, record: NewEvent) -> None:
        """Queue ``record``, or drop it (counted, warned now and then)."""
        if self._closing:
            self._drop(1, _CLOSING)
            return
        if self._writer is None or self._writer.done():
            if self._stuck is not None:
                self._drop(1, _INSERT_STUCK)
                return
        elif self._stopped:
            self._drop(1, _STOPPING)
            return
        number = self._queued + 1
        try:
            self._queue.put_nowait((number, record))
        except asyncio.QueueFull:
            self._drop(1, _QUEUE_FULL)
            return
        self._queued = number
        self._last_of[record.conversation_id] = number
        self._start_writer()

    async def recent(self, conversation_id: str, context_id: str, n: int) -> list[Event]:
        """``events.recent_messages`` within ``_READ_SECONDS``, or [] — after up to
        ``_FLUSH_SECONDS`` for the conversation's queued records to be written.  One
        read per conversation at a time; while one runs, the others return [] at once."""
        if n <= 0:
            return []
        key = events.storable_id(conversation_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _READ_SECONDS
        last = self._last_of.get(key)
        if last is not None:
            await self._wait_written(last, _FLUSH_SECONDS)
        if key in self._reads:
            logger.warning(
                "transcript read skipped conversation=%s: the last one has not finished", key
            )
            return []
        read = self._start_read(key, context_id, n)
        try:
            done, _ = await asyncio.wait({read}, timeout=max(0.0, deadline - loop.time()))
        except asyncio.CancelledError:
            read.cancel()
            raise
        if not done:
            read.cancel()
            logger.warning(
                "transcript read failed conversation=%s: no answer within %.1fs",
                key,
                _READ_SECONDS,
            )
            return []
        return [] if read.exception() is not None else read.result()

    async def flush(self, seconds: float) -> bool:
        """Whether every record queued so far was written (or dropped) within ``seconds``."""
        return await self._wait_written(self._queued, seconds)

    async def close(self) -> None:
        """Write what is queued (up to ``_CLOSE_SECONDS``), then stop the writer (up to
        ``_STOP_SECONDS``) — before the database is disposed.  No new INSERT starts
        after this returns until a record is appended again; one already running, left
        behind, may still complete.  Records appended meanwhile, and what is still
        queued when it gives up or is cancelled, are dropped (counted)."""
        writer = self._writer
        if writer is None or writer.done():
            return
        self._closing = True
        written = False
        try:
            written = await self._wait_written(self._queued, _CLOSE_SECONDS)
        finally:
            self._stopped = True
            writer.cancel()
            try:
                await asyncio.wait({writer}, timeout=_STOP_SECONDS)
            finally:
                if not written:
                    self._give_up_queue()
                self._closing = False

    def _give_up_queue(self) -> None:
        """Drop (count) what is still queued and settle it as written, so no reader
        waits for it."""
        unwritten = self._queued - self._written
        queued = 0
        while not self._queue.empty():
            self._queue.get_nowait()
            queued += 1
        self.dropped += queued
        logger.warning(
            "transcript: %d record(s) not written by shutdown, %d of them dropped from the queue",
            unwritten,
            queued,
        )
        self._written = self._queued
        self._last_of.clear()
        self._progress.set()
        self._progress = asyncio.Event()

    async def _write(self) -> None:
        """The writer: the queue in order, a batch per INSERT."""
        queue = self._queue
        while True:
            batch = [await queue.get()]
            while len(batch) < _BATCH and not queue.empty():
                batch.append(queue.get_nowait())
            records = [record for _, record in batch]
            if self._stuck is not None:
                self._drop(len(batch), _INSERT_STUCK)
            else:
                await self._insert(records)
            self._written = batch[-1][0]
            for number, record in batch:
                if self._last_of.get(record.conversation_id) == number:
                    del self._last_of[record.conversation_id]
            self._progress.set()
            self._progress = asyncio.Event()

    async def _insert(self, records: list[NewEvent]) -> None:
        """Insert ``records`` in a task of its own, waited for at most ``_WRITE_SECONDS``,
        then left behind as ``_stuck``.  Never raises but ``CancelledError``."""
        insert = asyncio.get_running_loop().create_task(events.insert(records))
        conversations = ",".join(sorted({record.conversation_id for record in records}))
        try:
            done, _ = await asyncio.wait({insert}, timeout=_WRITE_SECONDS)
        except asyncio.CancelledError:
            self._leave_stuck(insert, len(records), conversations)
            raise
        if not done:
            self._leave_stuck(insert, len(records), conversations)
            logger.warning(
                "transcript write failed: no answer within %.1fs, %d record(s) given up "
                "for lost, conversations=%s",
                _WRITE_SECONDS,
                len(records),
                conversations,
            )
        elif insert.exception() is not None:
            logger.warning(
                "transcript write failed: %d record(s) dropped, conversations=%s",
                len(records),
                conversations,
                exc_info=insert.exception(),
            )

    def _leave_stuck(
        self, insert: asyncio.Task[list[Event]], count: int, conversations: str
    ) -> None:
        insert.cancel()
        self._stuck = insert

        def finished(task: asyncio.Task[list[Event]]) -> None:
            self._stuck = None
            if not task.cancelled() and task.exception() is not None:
                logger.warning(
                    "timed-out transcript write failed: %d record(s), conversations=%s",
                    count,
                    conversations,
                    exc_info=task.exception(),
                )

        insert.add_done_callback(finished)

    def _start_writer(self) -> None:
        if (
            self._closing
            or self._stuck is not None
            or (self._writer is not None and not self._writer.done())
        ):
            return
        self._stopped = False
        self._writer = asyncio.get_running_loop().create_task(
            self._write(), name="transcript-writer"
        )

    def _start_read(self, key: str, context_id: str, n: int) -> asyncio.Task[list[Event]]:
        """Take the conversation's read slot and start its read; the slot is freed, and
        what the read failed with logged, once it is done, cleanup included."""
        self._reads[key] = None
        read = asyncio.get_running_loop().create_task(events.recent_messages(key, context_id, n))
        self._reads[key] = read

        def finished(task: asyncio.Task[list[Event]]) -> None:
            del self._reads[key]
            if not task.cancelled() and task.exception() is not None:
                logger.warning(
                    "transcript read failed conversation=%s", key, exc_info=task.exception()
                )

        read.add_done_callback(finished)
        return read

    async def _wait_written(self, number: int, seconds: float) -> bool:
        """Whether record ``number`` was written (or dropped) within ``seconds``."""
        try:
            async with asyncio.timeout(seconds):
                while self._written < number:
                    await self._progress.wait()
        except TimeoutError:
            return False
        return True

    def _drop(self, count: int, why: str) -> None:
        """Count ``count`` records dropped untried because ``why``; warn at most once per
        ``_DROPPED_WARNING_SECONDS`` for each reason."""
        self.dropped += count
        unreported, reported_at = self._unreported.get(why, (0, -math.inf))
        unreported += count
        now = time.monotonic()
        if now - reported_at >= _DROPPED_WARNING_SECONDS:
            logger.warning(
                "transcript: %d record(s) dropped since the last warning: %s", unreported, why
            )
            unreported, reported_at = 0, now
        self._unreported[why] = (unreported, reported_at)


transcripts = Transcripts()


async def file_record(path: Path, media_type: str, filename: str) -> dict[str, Any]:
    """How a file appears in the transcript: never its bytes.  No size or hash when
    the file can't be read within ``_HASH_SECONDS``."""
    try:
        size, sha256 = await asyncio.wait_for(
            asyncio.to_thread(lambda: (path.stat().st_size, file_sha256(path))), _HASH_SECONDS
        )
    except (OSError, TimeoutError):
        size, sha256 = None, None
    return {
        "path": str(path),
        "media_type": media_type,
        "filename": filename,
        "size": size,
        "sha256": sha256,
    }
