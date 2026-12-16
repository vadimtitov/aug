"""Waiting a bounded time for work that may not stop when cancelled.

A database session's close runs to completion even when cancelled, so
``asyncio.timeout`` around it can wait far past its deadline.  ``bounded`` runs the work
in a task of its own and stops waiting at the deadline, the way the transcript bounds
its reads and inserts (``aug/core/transcript.py``).
"""

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

logger = logging.getLogger(__name__)

# Tasks given up on and still finishing: referenced so they aren't garbage-collected.
_left_behind: set[asyncio.Task[Any]] = set()


async def bounded[T](work: Coroutine[Any, Any, T], seconds: float, what: str) -> T:
    """What *work* returns, waited for at most *seconds* in a task of its own; what it
    raises is raised.  At the deadline the task is cancelled and left to finish in the
    background (a failure there logged), and ``TimeoutError`` is raised.  Cancelling the
    caller cancels the task the same way, without waiting for it."""
    task = asyncio.get_running_loop().create_task(work)
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)
    except asyncio.CancelledError:
        _leave(task, what)
        raise
    if not done:
        _leave(task, what)
        raise TimeoutError(f"{what}: no answer within {seconds}s")
    return task.result()


def _leave(task: asyncio.Task[Any], what: str) -> None:
    task.cancel()
    _left_behind.add(task)

    def finished(task: asyncio.Task[Any]) -> None:
        _left_behind.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.warning("%s failed after it was given up", what, exc_info=task.exception())

    task.add_done_callback(finished)
