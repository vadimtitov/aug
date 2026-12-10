"""aug.app's shutdown of storage: the database is disposed however the transcript's
close ends."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from aug import app as app_module


@pytest.mark.parametrize("failure", [asyncio.CancelledError, RuntimeError])
async def test_the_database_is_disposed_when_the_transcript_close_fails(
    monkeypatch, failure: type[BaseException]
) -> None:
    monkeypatch.setattr(app_module, "transcripts", AsyncMock(**{"close.side_effect": failure}))
    database = AsyncMock()

    with pytest.raises(failure):
        await app_module._close_storage(database)

    database.dispose.assert_awaited_once()


async def test_the_database_is_disposed_after_the_transcript_closes(monkeypatch) -> None:
    order: list[str] = []
    transcripts = AsyncMock()
    transcripts.close.side_effect = lambda: order.append("close")
    monkeypatch.setattr(app_module, "transcripts", transcripts)
    database = AsyncMock()
    database.dispose.side_effect = lambda: order.append("dispose")

    await app_module._close_storage(database)

    assert order == ["close", "dispose"]
