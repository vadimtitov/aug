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
cancelled call returns only once the database lets it.  Hence the queue, and reads in
a task of their own that are left behind, not waited for, when they take too long.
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
# How long the writer gives one INSERT before it drops its records and moves on.
_WRITE_SECONDS = 30.0
# How long recent() may take in all: the wait for the writer, then the read.
_READ_SECONDS = 3.0
# How much of that recent() gives the writer to write the conversation's queued records.
_FLUSH_SECONDS = 1.0
# How long close() waits for the queue to be written, and then for the writer to stop.
_CLOSE_SECONDS = 5.0
_STOP_SECONDS = 1.0
# How often at most the queue being full is logged.
_DROPPED_WARNING_SECONDS = 60.0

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

    Records are numbered as they are queued; ``_written`` is the number of the last one
    the writer is done with (inserted or dropped), so "has record k been written?" is
    ``_written >= k``.
    """

    def __init__(self) -> None:
        self.dropped = 0  # records dropped because the queue was full, ever
        self._loop: asyncio.AbstractEventLoop | None = None
        self._reset()

    def add(self, record: NewEvent) -> None:
        """Queue ``record``; when the queue is full, drop it (and say so, now and then)."""
        self._bind()
        if self._writer is None or self._writer.done():
            self._writer = asyncio.get_running_loop().create_task(
                self._write(), name="transcript-writer"
            )
        number = self._queued + 1
        try:
            self._queue.put_nowait((number, record))
        except asyncio.QueueFull:
            self._dropped_full()
            return
        self._queued = number
        self._last_of[record.conversation_id] = number

    async def recent(self, conversation_id: str, context_id: str, n: int) -> list[Event]:
        """``events.recent_messages`` within ``_READ_SECONDS``, or [].

        First gives the writer up to ``_FLUSH_SECONDS`` to write the records already
        queued for the conversation (the previous turn's, so they are read back).  The
        read runs in a task of its own: past the deadline it is cancelled and left to
        finish in the background, at most one per conversation; while one is, the
        conversation's reads return [] at once."""
        if n <= 0:
            return []
        self._bind()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _READ_SECONDS
        last = self._last_of.get(conversation_id)
        if last is not None:
            await self._wait_written(last, _FLUSH_SECONDS)
        if conversation_id in self._abandoned:
            logger.warning(
                "transcript read skipped conversation=%s: the last one has not finished",
                conversation_id,
            )
            return []
        read = loop.create_task(events.recent_messages(conversation_id, context_id, n))
        try:
            done, _ = await asyncio.wait({read}, timeout=max(0.0, deadline - loop.time()))
        except asyncio.CancelledError:
            self._abandon(conversation_id, read)
            raise
        if not done:
            self._abandon(conversation_id, read)
            logger.warning(
                "transcript read failed conversation=%s: no answer within %.1fs",
                conversation_id,
                _READ_SECONDS,
            )
            return []
        try:
            return read.result()
        except Exception:
            logger.warning("transcript read failed conversation=%s", conversation_id, exc_info=True)
            return []

    async def flush(self, seconds: float) -> bool:
        """Wait up to ``seconds`` for every record queued so far to be written
        (or dropped); whether they were."""
        self._bind()
        return await self._wait_written(self._queued, seconds)

    async def close(self) -> None:
        """Write what is queued (up to ``_CLOSE_SECONDS``), then stop the writer —
        before the database is disposed.  Bounded even when the database hangs: the
        writer's last INSERT is cancelled and not waited for past ``_STOP_SECONDS``."""
        self._bind()
        writer, self._writer = self._writer, None
        if writer is None:
            return
        if not await self._wait_written(self._queued, _CLOSE_SECONDS):
            logger.warning(
                "transcript: %d record(s) not written by shutdown",
                self._queued - self._written,
            )
        writer.cancel()
        await asyncio.wait({writer}, timeout=_STOP_SECONDS)

    async def _write(self) -> None:
        """The writer: insert the queue, in order, a batch at a time.  An INSERT that
        fails or takes too long loses its records (logged); the writer goes on."""
        queue = self._queue
        while True:
            batch = [await queue.get()]
            while len(batch) < _BATCH and not queue.empty():
                batch.append(queue.get_nowait())
            try:
                async with asyncio.timeout(_WRITE_SECONDS):
                    await events.insert([record for _, record in batch])
            except Exception:
                logger.warning(
                    "transcript write failed: %d record(s) dropped, conversations=%s",
                    len(batch),
                    ",".join(sorted({record.conversation_id for _, record in batch})),
                    exc_info=True,
                )
            self._written = batch[-1][0]
            for number, record in batch:
                if self._last_of.get(record.conversation_id) == number:
                    del self._last_of[record.conversation_id]
            self._progress.set()
            self._progress = asyncio.Event()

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

    def _abandon(self, conversation_id: str, read: asyncio.Task[list[Event]]) -> None:
        """Cancel ``read`` and let it finish in the background, remembered until then
        (so it is not garbage-collected, and the conversation reads nothing meanwhile)."""
        read.cancel()
        self._abandoned[conversation_id] = read

        def finished(task: asyncio.Task[list[Event]]) -> None:
            if self._abandoned.get(conversation_id) is task:
                del self._abandoned[conversation_id]
            if not task.cancelled() and task.exception() is not None:
                logger.warning(
                    "abandoned transcript read failed conversation=%s",
                    conversation_id,
                    exc_info=task.exception(),
                )

        read.add_done_callback(finished)

    def _dropped_full(self) -> None:
        self.dropped += 1
        self._unreported += 1
        now = time.monotonic()
        if now - self._reported_at >= _DROPPED_WARNING_SECONDS:
            logger.warning(
                "transcript queue full (%d records): %d record(s) dropped since the last warning",
                _QUEUE_SIZE,
                self._unreported,
            )
            self._unreported = 0
            self._reported_at = now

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
        self._queued = 0
        self._written = 0
        self._last_of: dict[str, int] = {}  # conversation → its last queued record
        self._progress = asyncio.Event()  # set (and replaced) whenever _written moves
        self._abandoned: dict[str, asyncio.Task[list[Event]]] = {}
        self._unreported = 0
        self._reported_at = -math.inf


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
