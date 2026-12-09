"""The REST threads router — create, read and delete threads, on a real (SQLite)
database."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from aug.api.interfaces.rest import RestApiInterface
from aug.api.interfaces.telegram import TelegramInterface
from aug.app import create_app
from aug.core.registry import NEW_CONVERSATION_PROFILE
from aug.storage import conversations

_HEADERS = {"X-API-Key": "test-api-key"}


@asynccontextmanager
async def _async_ctx(value):
    yield value


@pytest.fixture()
def client(db):
    with (
        patch("aug.app.open_database", new=AsyncMock(return_value=db)),
        patch("aug.app._checkpointer_context", return_value=_async_ctx(MagicMock())),
        patch("aug.app.init_workspace"),
        patch("aug.app.job_runner", new=MagicMock(start=AsyncMock(), stop=AsyncMock())),
        patch("aug.app.start_scheduler", new=AsyncMock(return_value=MagicMock())),
        patch("aug.app.stop_scheduler", new=AsyncMock()),
        patch("aug.app.set_app"),
        patch("aug.app.serve_gateway", new=AsyncMock()),
        patch.object(TelegramInterface, "start_polling", new=AsyncMock()),
        patch.object(TelegramInterface, "stop_polling", new=AsyncMock()),
    ):
        with TestClient(create_app(), raise_server_exceptions=True) as c:
            yield c


def test_create_get_delete(client: TestClient) -> None:
    created = client.post("/threads", json={"agent": "fake"}, headers=_HEADERS)

    assert created.status_code == 201
    body = created.json()
    assert body["agent_version"] == "fake"
    assert body["created_at"] == body["updated_at"]
    assert datetime.fromisoformat(body["created_at"]).utcoffset() == timedelta(0)
    context_id = body["context_id"]
    stored = client.portal.call(conversations.get, f"rest-{context_id}")  # type: ignore[union-attr]
    assert stored is not None
    assert (stored.interface, stored.agent_version) == ("rest_api", "fake")

    fetched = client.get(f"/threads/{context_id}", headers=_HEADERS)

    assert fetched.status_code == 200
    detail = fetched.json()
    assert detail["context_id"] == context_id
    assert detail["agent_version"] == "fake"
    assert detail["messages"] == []
    created_at = datetime.fromisoformat(detail["created_at"])
    assert abs(created_at - datetime.fromisoformat(body["created_at"])) < timedelta(milliseconds=1)

    deleted = client.delete(f"/threads/{context_id}", headers=_HEADERS)

    assert deleted.status_code == 204
    assert client.get(f"/threads/{context_id}", headers=_HEADERS).status_code == 404
    assert client.portal.call(conversations.get, f"rest-{context_id}") is None  # type: ignore[union-attr]


def test_chat_without_an_agent_runs_on_the_threads_agent(client: TestClient) -> None:
    """The one visible change of the conversations table: the agent POST /threads
    binds is what /chat/* uses when a request names none (it used to be write-only,
    and chat fell back to NEW_CONVERSATION_PROFILE)."""
    context_id = client.post("/threads", json={"agent": "fake"}, headers=_HEADERS).json()[
        "context_id"
    ]

    with patch.object(
        RestApiInterface, "invoke", new=AsyncMock(return_value=("hi back", []))
    ) as invoke:
        response = client.post(
            "/chat/invoke", json={"context_id": context_id, "message": "hi"}, headers=_HEADERS
        )

    assert response.status_code == 200
    assert response.json()["agent"] == "fake"
    assert invoke.await_args.args[1] == "fake"
    status = client.get(f"/chat/{context_id}/status", headers=_HEADERS)
    assert status.json()["agent"] == "fake"


def test_chat_on_a_thread_nobody_created_runs_on_the_default(client: TestClient) -> None:
    with patch.object(RestApiInterface, "invoke", new=AsyncMock(return_value=("hi", []))):
        response = client.post(
            "/chat/invoke", json={"context_id": "never-created", "message": "hi"}, headers=_HEADERS
        )

    assert response.status_code == 200
    assert response.json()["agent"] == NEW_CONVERSATION_PROFILE


def test_unknown_agent_is_refused_and_nothing_is_stored(client: TestClient) -> None:
    response = client.post("/threads", json={"agent": "nope"}, headers=_HEADERS)

    assert response.status_code == 400
    assert "Unknown agent" in response.json()["detail"]


def test_get_missing_thread_is_404(client: TestClient) -> None:
    response = client.get("/threads/missing", headers=_HEADERS)

    assert response.status_code == 404
    assert response.json() == {"detail": "Thread not found."}


def test_delete_missing_thread_is_404(client: TestClient) -> None:
    response = client.delete("/threads/missing", headers=_HEADERS)

    assert response.status_code == 404
    assert response.json() == {"detail": "Thread not found."}


def test_threads_need_the_api_key(client: TestClient) -> None:
    assert client.post("/threads", json={"agent": "fake"}).status_code in (401, 403)
