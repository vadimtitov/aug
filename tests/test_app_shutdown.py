"""aug.app's shutdown of storage: the transcript manager in use (the test's own, see
conftest) is closed before the database is disposed, and the database is disposed
however that close ends."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from aug import app as app_module
from aug.core import transcript as transcript_module


@pytest.mark.parametrize("failure", [asyncio.CancelledError, RuntimeError])
async def test_the_database_is_disposed_when_the_transcript_close_fails(
    failure: type[BaseException],
) -> None:
    manager = transcript_module.transcripts
    database = AsyncMock()

    with pytest.MonkeyPatch.context() as patch:  # undone before the fixture closes it
        patch.setattr(manager, "close", AsyncMock(side_effect=failure))
        with pytest.raises(failure):
            await app_module._close_storage(database)
        manager.close.assert_awaited_once()

    database.dispose.assert_awaited_once()


async def test_the_database_is_disposed_after_the_transcript_closes(monkeypatch) -> None:
    order: list[str] = []
    manager = transcript_module.transcripts
    close = manager.close

    async def recorded_close() -> None:
        await close()
        order.append("close")

    monkeypatch.setattr(manager, "close", recorded_close)
    database = AsyncMock()
    database.dispose.side_effect = lambda: order.append("dispose")

    await app_module._close_storage(database)

    assert order == ["close", "dispose"]
