"""Tests for the startup announcement.

Two layers: ``dispatch.broadcast`` fans a service-level message out over the
interface registry, and each interface answers ``announcement_threads`` for
itself.  The last test boots the real app to check the two are wired together.
"""

import asyncio
import contextlib
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from aug import __version__
from aug.core.dispatch import broadcast
from aug.core.mcp.manager import record_operation
from aug.storage import Database, conversations, get_database, service_state, set_database
from aug.storage import database as database_module


def _iface(threads: list[str]) -> MagicMock:
    iface = MagicMock()
    iface.announcement_threads = AsyncMock(return_value=threads)
    iface.send_proactive = AsyncMock()
    return iface


# ---------------------------------------------------------------------------
# broadcast
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_broadcast_delivers_to_every_thread_of_every_interface():
    telegram = _iface(["tg-1-0", "tg-2-0"])
    other = _iface(["x-1"])
    app = SimpleNamespace(state=SimpleNamespace(interfaces={"telegram": telegram, "other": other}))

    assert await broadcast(app, "hello") == 3
    telegram.send_proactive.assert_any_await("tg-1-0", "hello")
    telegram.send_proactive.assert_any_await("tg-2-0", "hello")
    other.send_proactive.assert_awaited_once_with("x-1", "hello")


@pytest.mark.asyncio
async def test_broadcast_skips_interfaces_with_no_targets():
    rest = _iface([])
    app = SimpleNamespace(state=SimpleNamespace(interfaces={"rest_api": rest}))

    assert await broadcast(app, "hello") == 0
    rest.send_proactive.assert_not_awaited()


@pytest.mark.asyncio
async def test_broadcast_continues_past_a_failing_thread():
    telegram = _iface(["bad", "good"])
    telegram.send_proactive = AsyncMock(side_effect=[RuntimeError("Chat not found"), None])
    app = SimpleNamespace(state=SimpleNamespace(interfaces={"telegram": telegram}))

    assert await broadcast(app, "hello") == 1


@pytest.mark.asyncio
async def test_broadcast_continues_past_a_failing_interface():
    broken = _iface([])
    broken.announcement_threads = AsyncMock(side_effect=RuntimeError("boom"))
    working = _iface(["x-1"])
    app = SimpleNamespace(state=SimpleNamespace(interfaces={"broken": broken, "working": working}))

    assert await broadcast(app, "hello") == 1


@pytest.mark.asyncio
async def test_broadcast_with_no_interfaces_registered():
    app = SimpleNamespace(state=SimpleNamespace())
    assert await broadcast(app, "hello") == 0


# ---------------------------------------------------------------------------
# Interface targets
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rest_has_no_announcement_threads():
    from aug.api.interfaces.rest import RestApiInterface

    assert await RestApiInterface().announcement_threads() == []


@pytest.mark.asyncio
async def test_telegram_announces_to_allowed_users_dms(db):
    from aug.api.interfaces.telegram.interface import TelegramInterface

    iface = TelegramInterface()
    settings = MagicMock(allowed_chat_ids={222, 111, -1003820312204})

    await conversations.bump_session("tg-222", "telegram")  # 222 ran /clear once

    with patch("aug.api.interfaces.telegram.interface.get_settings", return_value=settings):
        threads = await iface.announcement_threads()

    # Groups (negative IDs) are excluded — announcements go to people, not rooms.
    assert threads == ["tg-111-0", "tg-222-1"]


@pytest.mark.asyncio
async def test_telegram_announces_to_nobody_without_an_allow_list(db):
    from aug.api.interfaces.telegram.interface import TelegramInterface

    iface = TelegramInterface()
    settings = MagicMock(allowed_chat_ids=set())
    # Conversations the bot knows of are no announcement targets by themselves.
    await conversations.set_agent("tg-555", "telegram", "v13_kimi")
    await conversations.set_agent("tg--100123", "telegram", "v13_kimi")  # group
    await conversations.set_agent("tg--100123-topic-7", "telegram", "v13_kimi")  # forum topic
    await conversations.create("rest-my-thread", "rest_api", "v13_kimi")  # other interface

    with patch("aug.api.interfaces.telegram.interface.get_settings", return_value=settings):
        threads = await iface.announcement_threads()

    assert threads == []


@pytest.mark.asyncio
async def test_telegram_has_no_targets_when_nobody_is_known(db):
    from aug.api.interfaces.telegram.interface import TelegramInterface

    iface = TelegramInterface()
    settings = MagicMock(allowed_chat_ids=set())

    with patch("aug.api.interfaces.telegram.interface.get_settings", return_value=settings):
        assert await iface.announcement_threads() == []


# ---------------------------------------------------------------------------
# Wiring — the real FastAPI lifespan
# ---------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def _async_ctx(value):
    yield value


def _boot(announce: bool, database: Database | None = None) -> MagicMock:
    """Boot the real app with a fake interface registered, and return that interface.

    ``start_polling`` is replaced by a stub that registers the fake the way Telegram
    does, so this exercises the whole path — lifespan → background task → broadcast →
    interface — without a bot token or a network call.  Without *database* the
    database is mocked away, and with it the MCP reconcile; with one, the boot opens
    it and reconciles against it for real.
    """
    iface = _iface(["fake-thread"])

    async def _register(self, app) -> None:
        app.state.interfaces["fake"] = iface

    settings = MagicMock(
        STARTUP_ANNOUNCEMENT=announce,
        DEBUG=True,
        DATABASE_URL="postgresql+asyncpg://test:test@localhost:5432/test",
        BROWSER_CDP_URL=None,
    )

    with contextlib.ExitStack() as mocked:
        if database is None:
            mocked.enter_context(
                patch(
                    "aug.app.open_database",
                    new=AsyncMock(return_value=MagicMock(dispose=AsyncMock())),
                )
            )
            mocked.enter_context(patch("aug.app.set_database"))
            # Operations live in the database, which this boot mocks away.
            mocked.enter_context(
                patch(
                    "aug.core.mcp.manager.MCPManager.reconcile_operations",
                    new=AsyncMock(return_value=[]),
                )
            )
        else:
            mocked.enter_context(
                patch("aug.app.open_database", new=AsyncMock(return_value=database))
            )
        _run_app(settings, _register)
    return iface


def _run_app(settings: MagicMock, register) -> None:
    from aug.api.interfaces.telegram.interface import TelegramInterface
    from aug.app import create_app

    with (
        patch("aug.app.get_settings", return_value=settings),
        patch("aug.app._checkpointer_context", return_value=_async_ctx(MagicMock())),
        patch("aug.app.init_workspace"),
        patch("aug.app.job_runner", new=MagicMock(start=AsyncMock(), stop=AsyncMock())),
        patch("aug.app.start_scheduler", new=AsyncMock(return_value=MagicMock())),
        patch("aug.app.stop_scheduler", new=AsyncMock()),
        patch("aug.app.set_app"),
        patch("aug.app.migrate_conversations", new=AsyncMock(return_value=[])),
        patch("aug.app.serve_gateway", new=AsyncMock()),
        patch.object(TelegramInterface, "start_polling", new=register),
        patch.object(TelegramInterface, "stop_polling", new=AsyncMock()),
    ):
        with TestClient(create_app()) as client:
            # The announcement runs as a background task; give it a turn to finish.
            client.portal.call(asyncio.sleep, 0.05)  # type: ignore[union-attr]


def test_lifespan_announces_to_whatever_interface_registered_itself():
    iface = _boot(announce=True)

    iface.send_proactive.assert_awaited_once()
    context_id, message = iface.send_proactive.await_args[0]
    assert context_id == "fake-thread"
    assert message == f"🟢 AUG {__version__} is up."


def test_lifespan_respects_the_opt_out():
    _boot(announce=False).send_proactive.assert_not_awaited()


def test_the_boot_reconciles_mcp_operations_and_announces_their_outcome(
    _migrated_sqlite, tmp_path, monkeypatch
):
    """The real reconcile against a real database: an operation a previous boot left
    mid-restart is resolved, and its outcome (no conversation to answer in) rides on
    the announcement."""
    path = tmp_path / "aug.db"
    shutil.copyfile(_migrated_sqlite, path)
    url = f"sqlite+aiosqlite:///{path}"
    monkeypatch.setattr(database_module, "_database", None)  # restored afterwards

    async def seed() -> None:
        set_database(Database(url))
        try:
            await record_operation("remove", "old-server", "restart_pending")
        finally:
            await get_database().dispose()

    asyncio.run(seed())
    iface = _boot(announce=True, database=Database(url))

    _, message = iface.send_proactive.await_args[0]
    assert message == f"🟢 AUG {__version__} is up.\nMCP server 'old-server' remove succeeded."

    async def stored() -> list[str]:
        set_database(Database(url))
        try:
            return [e.value["state"] for e in await service_state.entries("mcp_operation:")]
        finally:
            await get_database().dispose()

    assert asyncio.run(stored()) == ["active"]
