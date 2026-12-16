"""bounded(): waiting a bounded time for work whose cleanup can't be cancelled."""

import asyncio

import pytest

from aug.utils import bounded as bounded_module
from aug.utils.bounded import bounded


async def _stubborn(finished: asyncio.Event) -> None:
    """Like a database session's close: once cancelled, it still runs to completion."""
    try:
        await asyncio.sleep(3600)
    finally:
        await asyncio.shield(asyncio.sleep(0.3))
        finished.set()


async def test_the_deadline_holds_and_the_work_finishes_in_the_background() -> None:
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()
    started = loop.time()

    with pytest.raises(TimeoutError):
        await bounded(_stubborn(finished), 0.05, "test")

    assert loop.time() - started < 0.2
    assert not finished.is_set()
    await asyncio.gather(*bounded_module._left_behind, return_exceptions=True)
    assert finished.is_set()


async def test_cancelling_the_caller_propagates_without_waiting_for_the_work() -> None:
    finished = asyncio.Event()
    caller = asyncio.create_task(bounded(_stubborn(finished), 60, "test"))
    await asyncio.sleep(0.05)
    loop = asyncio.get_running_loop()
    started = loop.time()

    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    assert loop.time() - started < 0.2
    await asyncio.gather(*bounded_module._left_behind, return_exceptions=True)
    assert finished.is_set()
