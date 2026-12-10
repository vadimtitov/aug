"""AUG's own append-only record of every turn, kept in the ``events`` table.

Written by ``Harness.run()`` whatever the harness, so the record looks the same on
every harness.  It is never fed back to the agent: compaction does not touch it, and
only search, the memory jobs and reflexes (for the last few messages) read it.

The record never costs a turn anything.  ``Transcript.append`` only queues a record:
one background writer (``transcripts``) inserts the queue in order, so a slow, hung or
down database never holds a turn or ``/stop`` up; what it cannot write is logged and
dropped.  ``Transcript.recent`` waits a bounded time, whatever the database does, and
gives up with ``[]``.

asyncio.timeout() around a database call is not such a bound: SQLAlchemy finishes
closing a session even when its task is cancelled (``_run_to_completion``), so the
cancelled call returns only once the database lets it.  Hence the queue, and INSERTs
and reads in tasks of their own that are left behind, not waited for, when they take
too long.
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
        """Queue one record, to be written after every record queued before it.  Never
        raises and never waits: a record that cannot be stored (or, later, written) is
        logged and dropped, never the reason a turn fails or stalls."""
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
        """The last *n* messages of session *context_id*, oldest first: its
        ``turn_started`` and ``turn_ended`` records with text, from turns someone was
        there for (see ``events.recent_messages``).  [] when they can't be read within
        ``_READ_SECONDS``."""
        return await transcripts.recent(self.conversation_id, context_id, n)


class Transcripts:
    """Every conversation's transcript in the database, as the harness uses it: records
    written in the background in the order they were queued, reads bounded in time.
    One per process (``transcripts``); it starts itself on first use and stops with
    ``close()``.

    One writer (``_write``) at a time takes the queue in order and runs one INSERT at a
    time, each in a task of its own that it waits for at most ``_WRITE_SECONDS``.  One
    that takes longer is cancelled and left to finish (``_stuck``): its records count as
    lost, and until it has finished the writer drops what it takes from the queue
    rather than start another INSERT — so at most one INSERT is ever running, and one
    that commits late cannot land after records queued behind it.

    ``close()`` leaves it stopped: the writer cancelled, what is still queued dropped.
    Nothing but ``add()`` starts a writer — never a callback, so no INSERT starts after
    ``close()`` returns until a record is appended again (one it left behind may still
    complete) — and ``add()`` starts one only once the last writer and its stuck INSERT
    are gone; until then it drops the record, so a queued record always has a writer
    that will take it.

    Records are numbered as they are queued; ``_written`` is the number of the last one
    the writer is done with (inserted or dropped), so "has record k been written?" is
    ``_written >= k``.  Every map is keyed by the conversation id as stored
    (``events.storable_id``), however the caller spelled it.
    """

    def __init__(self) -> None:
        self.dropped = 0  # records dropped without being tried, ever
        self._loop: asyncio.AbstractEventLoop | None = None
        self._reset()

    def add(self, record: NewEvent) -> None:
        """Queue ``record``.  Dropped (and said so, now and then) when the queue is full
        or ``close()`` is running."""
        self._bind()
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
        """``events.recent_messages`` within ``_READ_SECONDS``, or [].

        First gives the writer up to ``_FLUSH_SECONDS`` to write the records already
        queued for the conversation (the previous turn's, so they are read back).  One
        read per conversation at a time, in a task of its own: past the deadline it is
        cancelled and left to finish in the background, and until it has (cleanup
        included) the conversation's reads return [] at once."""
        if n <= 0:
            return []
        self._bind()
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
            self._abandon_read(key, read)
            raise
        if not done:
            self._abandon_read(key, read)
            logger.warning(
                "transcript read failed conversation=%s: no answer within %.1fs",
                key,
                _READ_SECONDS,
            )
            return []
        try:
            return read.result()
        except Exception:
            logger.warning("transcript read failed conversation=%s", key, exc_info=True)
            return []

    async def flush(self, seconds: float) -> bool:
        """Wait up to ``seconds`` for every record queued so far to be written
        (or dropped); whether they were."""
        self._bind()
        return await self._wait_written(self._queued, seconds)

    async def close(self) -> None:
        """Write what is queued (up to ``_CLOSE_SECONDS``), then stop the writer —
        before the database is disposed.  No new INSERT starts after this returns
        (until a record is appended again); one already running, cancelled and left
        behind, may still complete.  Records appended meanwhile are dropped (counted).
        Bounded even when the database hangs: a running INSERT is cancelled and left
        behind, what is still queued is dropped, and the writer is waited for at most
        ``_STOP_SECONDS``.  Cancelled during the wait for the queue, it still stops the
        writer and drops the queue, then lets the cancellation through."""
        self._bind()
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
        """Drop (and count) what is still queued once the writer is cancelled, and
        settle it as written, so no reader waits for it: shutdown is giving up."""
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
        """The writer: take the queue, in order, a batch at a time, and insert each
        batch (see the class docstring for when it is dropped instead)."""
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
        """Insert ``records`` in a task of its own, waited for at most
        ``_WRITE_SECONDS``; past that (or when the writer is cancelled) it is cancelled
        and left behind as ``_stuck``.  Logs what fails; never raises but
        ``CancelledError``."""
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

    def _leave_stuck(self, insert: asyncio.Task[None], count: int, conversations: str) -> None:
        """Cancel ``insert`` without waiting for it and remember it until it has
        finished (whatever it then did), then let writing go on."""
        insert.cancel()
        self._stuck = insert

        def finished(task: asyncio.Task[None]) -> None:
            if self._stuck is not task:  # the loop it ran in is gone (tests)
                return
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
        """Start the writer (only ``add()`` calls this) unless one is running, or a
        stuck INSERT, or ``close()``."""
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
        """Take the conversation's read slot and start its read in a task that frees
        the slot when it is done, cleanup included."""
        self._reads[key] = None
        read = asyncio.get_running_loop().create_task(events.recent_messages(key, context_id, n))
        self._reads[key] = read

        def finished(task: asyncio.Task[list[Event]]) -> None:
            if self._reads.get(key) is task:
                del self._reads[key]

        read.add_done_callback(finished)
        return read

    def _abandon_read(self, key: str, read: asyncio.Task[list[Event]]) -> None:
        """Cancel ``read`` without waiting for it; it keeps the conversation's read
        slot until it is done, and what it fails with is logged."""
        read.cancel()

        def finished(task: asyncio.Task[list[Event]]) -> None:
            if not task.cancelled() and task.exception() is not None:
                logger.warning(
                    "abandoned transcript read failed conversation=%s",
                    key,
                    exc_info=task.exception(),
                )

        read.add_done_callback(finished)

    async def _wait_written(self, number: int, seconds: float) -> bool:
        """Wait up to ``seconds`` until record ``number`` is written (or
        dropped); whether it was."""
        try:
            async with asyncio.timeout(seconds):
                while self._written < number:
                    await self._progress.wait()
        except TimeoutError:
            return False
        return True

    def _drop(self, count: int, why: str) -> None:
        """Count ``count`` records dropped untried because ``why``; say so at most once
        per ``_DROPPED_WARNING_SECONDS`` for each reason."""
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

    def _bind(self) -> None:
        """Start afresh when the running event loop is not the one the queue was made
        in (a queue, a task and an event belong to one loop; tests run many)."""
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            self._loop = loop
            self._reset()

    def _reset(self) -> None:
        self._queue: asyncio.Queue[tuple[int, NewEvent]] = asyncio.Queue(_QUEUE_SIZE)
        self._writer: asyncio.Task[None] | None = None
        self._stuck: asyncio.Task[None] | None = None  # a timed-out INSERT still running
        self._closing = False
        self._stopped = False  # close() cancelled the writer; add() clears it
        self._queued = 0
        self._written = 0
        self._last_of: dict[str, int] = {}  # conversation → its last queued record
        self._progress = asyncio.Event()  # set (and replaced) whenever _written moves
        # conversation → its read, from before it starts until it is done
        self._reads: dict[str, asyncio.Task[list[Event]] | None] = {}
        self._unreported: dict[str, tuple[int, float]] = {}  # reason → (count, last warned)


transcripts = Transcripts()


async def file_record(path: Path, media_type: str, filename: str) -> dict[str, Any]:
    """How a file appears in the transcript: never its bytes."""
    try:
        size, sha256 = await asyncio.to_thread(lambda: (path.stat().st_size, file_sha256(path)))
    except OSError:
        size, sha256 = None, None
    return {
        "path": str(path),
        "media_type": media_type,
        "filename": filename,
        "size": size,
        "sha256": sha256,
    }
