"""Smoke test — proves pytest wiring works and the health endpoint responds."""

# conftest.py seeds required env vars before aug modules are imported.
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from aug.api.interfaces.telegram import TelegramInterface
from aug.app import create_app
from aug.storage import Database


@asynccontextmanager
async def _async_ctx(value):
    yield value


@pytest.fixture()
def client(db):
    """Return a TestClient with all external dependencies mocked out."""

    mock_checkpointer = MagicMock()

    with (
        patch("aug.app.open_database", new=AsyncMock(return_value=db)),
        patch("aug.app._checkpointer_context", return_value=_async_ctx(mock_checkpointer)),
        patch("aug.app.init_workspace"),
        patch("aug.app.job_runner", new=MagicMock(start=AsyncMock(), stop=AsyncMock())),
        patch("aug.app.start_scheduler", new=AsyncMock(return_value=MagicMock())),
        patch("aug.app.stop_scheduler", new=AsyncMock()),
        patch("aug.app.set_app"),
        patch("aug.app.serve_gateway", new=AsyncMock()),
        patch.object(TelegramInterface, "start_polling", new=AsyncMock()),
        patch.object(TelegramInterface, "stop_polling", new=AsyncMock()),
    ):
        test_app = create_app()
        with TestClient(test_app, raise_server_exceptions=True) as c:
            yield c


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["db"] == "ok"
    assert "version" in body


def test_health_degraded_when_the_database_does_not_answer(client: TestClient) -> None:
    with patch.object(Database, "ping", new=AsyncMock(side_effect=OSError("db gone"))):
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["db"] == "error"
    assert body["status"] == "degraded"
    assert "version" in body
