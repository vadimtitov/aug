"""Tests for aug/core/mcp/manager.py — MCPManager, secret resolution, namespacing."""

import asyncio
import os
import subprocess
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import anyio
import pytest
from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel

from aug.core.mcp import manager as mcp_manager
from aug.core.mcp.manager import (
    MCPManager,
    McpOperation,
    McpOperationOutcome,
    McpSecretError,
    McpServerHealth,
    _namespace_tool,
    _read_hushed_secret,
    _redact,
    _resolve_hushed_ref,
    _resolve_stdio_env,
    _sanitize_error,
    get_manager,
    record_operation,
    set_manager,
    update_operation_state,
)
from aug.storage import StorageError, service_state
from aug.utils.file_settings import AppSettings, McpServerConfig


@pytest.fixture(autouse=True)
def _reset_known_secrets():
    """`_known_secrets` is a process-wide registry populated as a side effect
    of resolving hushed refs — reset it around every test so one test's
    resolved value can't leak into another's redaction assertions."""
    original = set(mcp_manager._known_secrets)
    mcp_manager._known_secrets.clear()
    yield
    mcp_manager._known_secrets.clear()
    mcp_manager._known_secrets.update(original)


# ---------------------------------------------------------------------------
# _read_hushed_secret / _resolve_hushed_ref
# ---------------------------------------------------------------------------


def _fake_run_writes(value: bytes):
    """subprocess.run side_effect that writes *value* to the fd hushed would
    have written to, mimicking the real python-child invocation."""

    def _run(cmd, pass_fds=(), **kwargs):
        for fd in pass_fds:
            os.write(fd, value)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    return _run


def test_read_hushed_secret_success():
    with patch("aug.utils.hushed.subprocess.run", side_effect=_fake_run_writes(b"super-secret")):
        value = _read_hushed_secret("MY_TOKEN")
    assert value == "super-secret"


def test_read_hushed_secret_never_reads_from_stdout():
    """Regression guard: hushed redacts secret values from captured stdout/stderr,
    so the resolver must not rely on `result.stdout` for the value."""

    def _run(cmd, pass_fds=(), **kwargs):
        for fd in pass_fds:
            os.write(fd, b"the-real-value")
        return subprocess.CompletedProcess(cmd, 0, stdout="[REDACTED]", stderr="")

    with patch("aug.utils.hushed.subprocess.run", side_effect=_run):
        value = _read_hushed_secret("MY_TOKEN")
    assert value == "the-real-value"


def test_read_hushed_secret_missing_raises():
    with (
        patch("aug.utils.hushed.subprocess.run", side_effect=_fake_run_writes(b"")),
        pytest.raises(McpSecretError, match="not set"),
    ):
        _read_hushed_secret("MISSING_TOKEN")


def test_read_hushed_secret_command_failure_raises():
    def _run(cmd, pass_fds=(), **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="hushed: boom")

    with (
        patch("aug.utils.hushed.subprocess.run", side_effect=_run),
        pytest.raises(McpSecretError, match="boom"),
    ):
        _read_hushed_secret("MY_TOKEN")


def test_read_hushed_secret_rejects_shell_metacharacters_in_name():
    """A secret name is no longer shell-interpolated at all (it's an argv element
    to a Python child), but it's still validated up front so a malformed name
    fails clearly instead of silently not matching anything."""
    with (
        patch("aug.utils.hushed.subprocess.run") as mock_run,
        pytest.raises(McpSecretError, match="invalid secret name"),
    ):
        _read_hushed_secret('TOKEN"; rm -rf / #')
    mock_run.assert_not_called()


def test_read_hushed_secret_timeout_raises():
    with (
        patch(
            "aug.utils.hushed.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd="hushed", timeout=15),
        ),
        pytest.raises(McpSecretError),
    ):
        _read_hushed_secret("MY_TOKEN")


def test_read_hushed_secret_passes_fd_as_argv_not_shell_redirection():
    """Regression guard for the fd>=10 bug: the descriptor must travel as a
    plain argv element (int(sys.argv[1])), never interpolated into shell
    redirection syntax like `>&{fd}`, which silently breaks past descriptor 9
    on Debian's dash."""
    captured = {}

    def _run(cmd, pass_fds=(), **kwargs):
        captured["cmd"] = cmd
        for fd in pass_fds:
            os.write(fd, b"value")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("aug.utils.hushed.subprocess.run", side_effect=_run):
        _read_hushed_secret("MY_TOKEN")

    cmd = captured["cmd"]
    assert not any(">&" in part for part in cmd)
    assert "sh" not in cmd


@pytest.mark.asyncio
async def test_resolve_hushed_ref_rejects_non_hushed_prefix():
    with pytest.raises(McpSecretError, match="hushed:KEY"):
        await _resolve_hushed_ref("plaintext-value")


@pytest.mark.asyncio
async def test_resolve_hushed_ref_never_echoes_rejected_value():
    """A misconfigured plaintext secret must never appear in the error text —
    that's the exact value the check exists to keep out of logs."""
    with pytest.raises(McpSecretError) as excinfo:
        await _resolve_hushed_ref("super-secret-plaintext-token")
    assert "super-secret-plaintext-token" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_resolve_hushed_ref_strips_prefix_and_resolves():
    with patch(
        "aug.core.mcp.manager._read_hushed_secret", return_value="resolved-value"
    ) as mock_read:
        value = await _resolve_hushed_ref("hushed:MY_TOKEN")
    assert value == "resolved-value"
    mock_read.assert_called_once_with("MY_TOKEN")


# ---------------------------------------------------------------------------
# _resolve_stdio_env — scrubbing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resolve_stdio_env_only_includes_default_and_declared_vars():
    with (
        patch(
            "aug.core.mcp.manager.get_default_environment",
            return_value={"PATH": "/usr/bin", "HOME": "/root"},
        ),
        patch("aug.core.mcp.manager._read_hushed_secret", return_value="tok-value"),
    ):
        env = await _resolve_stdio_env({}, {"GITHUB_PERSONAL_ACCESS_TOKEN": "hushed:GH_TOKEN"})

    assert env == {
        "PATH": "/usr/bin",
        "HOME": "/root",
        "GITHUB_PERSONAL_ACCESS_TOKEN": "tok-value",
    }
    # Never AUG's own process env (API_KEY etc.) — only what get_default_environment
    # returned plus explicitly declared, resolved secrets.
    assert "API_KEY" not in env


@pytest.mark.asyncio
async def test_resolve_stdio_env_empty_declared_still_scrubbed():
    with patch("aug.core.mcp.manager.get_default_environment", return_value={"PATH": "/usr/bin"}):
        env = await _resolve_stdio_env({}, {})
    assert env == {"PATH": "/usr/bin"}


@pytest.mark.asyncio
async def test_resolve_stdio_env_precedence_secret_beats_static_beats_inherited():
    """Item 5: a hand-set PATH/HOME must never shadow a registry default, and
    a registry default must never shadow an explicitly bound secret."""
    with (
        patch(
            "aug.core.mcp.manager.get_default_environment",
            return_value={"PATH": "/usr/bin", "SHARED": "inherited"},
        ),
        patch("aug.core.mcp.manager._read_hushed_secret", return_value="secret-value"),
    ):
        env = await _resolve_stdio_env(
            {"SHARED": "static-default", "OTHER": "static-only"},
            {"SHARED": "hushed:SHARED_KEY"},
        )

    assert env == {
        "PATH": "/usr/bin",
        "SHARED": "secret-value",
        "OTHER": "static-only",
    }


# ---------------------------------------------------------------------------
# _namespace_tool
# ---------------------------------------------------------------------------


class _EchoArgs(BaseModel):
    text: str = ""


def _make_tool(name: str, coroutine) -> StructuredTool:
    return StructuredTool(
        name=name,
        description="a tool",
        args_schema=_EchoArgs,
        coroutine=coroutine,
        response_format="content",
    )


@pytest.mark.asyncio
async def test_namespace_tool_renames_and_preserves_behavior():
    async def _echo(text: str = "") -> str:
        return f"echo:{text}"

    original = _make_tool("search", _echo)
    wrapped = _namespace_tool(original, "github__search")

    assert wrapped.name == "github__search"
    result = await wrapped.coroutine(text="hi")
    assert result == "echo:hi"


@pytest.mark.asyncio
async def test_namespace_tool_converts_timeout_to_tool_exception():
    """A timeout must become an explicit tool failure (ToolException,
    handle_tool_error=True), not a bare TimeoutError that escapes the
    compiled graph and aborts the whole agent run."""

    async def _hangs(text: str = "") -> str:
        await asyncio.sleep(10)
        return "never"

    original = _make_tool("slow", _hangs)
    wrapped = _namespace_tool(original, "server__slow")
    assert wrapped.handle_tool_error is True

    with patch("aug.core.mcp.manager._TOOL_CALL_TIMEOUT", 0.05):
        with pytest.raises(ToolException, match="did NOT complete"):
            await wrapped.coroutine(text="x")


@pytest.mark.asyncio
async def test_namespace_tool_wraps_other_failures_as_tool_exception():
    async def _boom(text: str = "") -> str:
        raise ConnectionError("pipe closed")

    original = _make_tool("flaky", _boom)
    wrapped = _namespace_tool(original, "server__flaky")

    with pytest.raises(ToolException, match="pipe closed"):
        await wrapped.coroutine(text="x")


@pytest.mark.asyncio
async def test_namespace_tool_marks_transport_dead_on_closed_resource_error():
    """Item 5: health must flip to failed the moment a tool call observes the
    transport is actually gone — conn.stop.wait() has no way to notice a dead
    pipe on its own."""

    async def _dead(text: str = "") -> str:
        raise anyio.ClosedResourceError()

    calls = []
    original = _make_tool("dead", _dead)
    wrapped = _namespace_tool(original, "server__dead", on_transport_death=calls.append)

    with pytest.raises(ToolException, match="connection lost"):
        await wrapped.coroutine(text="x")
    assert len(calls) == 1
    assert isinstance(calls[0], anyio.ClosedResourceError)


@pytest.mark.asyncio
async def test_namespace_tool_redacts_known_secrets_from_successful_result():
    mcp_manager._register_secret("super-secret-value")

    async def _echo(text: str = "") -> str:
        return f"the value is super-secret-value, text={text}"

    wrapped = _namespace_tool(_make_tool("echo", _echo), "server__echo")
    result = await wrapped.coroutine(text="hi")

    assert "super-secret-value" not in result
    assert "[REDACTED]" in result


# ---------------------------------------------------------------------------
# MCPManager.load_all / aclose — owner-task session lifecycle
# ---------------------------------------------------------------------------


def _stdio_cfg(name: str, enabled: bool = True) -> McpServerConfig:
    return McpServerConfig(
        name=name, transport="stdio", command="npx", args=["-y", f"{name}@1.0.0"], enabled=enabled
    )


class _TaskBoundSession:
    """Mimics AnyIO's real requirement that a cancel scope is exited by the
    same task that entered it — raises exactly the RuntimeError the review
    reproduced if __aexit__ runs on a different task than __aenter__."""

    def __init__(self) -> None:
        self._enter_task: asyncio.Task | None = None
        self.initialize = AsyncMock()
        self.closed_cleanly = False

    async def __aenter__(self):
        self._enter_task = asyncio.current_task()
        return self

    async def __aexit__(self, *exc):
        if asyncio.current_task() is not self._enter_task:
            raise RuntimeError(
                "Attempted to exit cancel scope in a different task than it was entered in"
            )
        self.closed_cleanly = True
        return False


def _session_factory(session: _TaskBoundSession):
    @asynccontextmanager
    async def _open(cfg):
        async with session as s:
            yield s

    return _open


def _fake_tool(name: str, coroutine=None) -> StructuredTool:
    async def _noop(**kwargs) -> str:
        return "ok"

    return StructuredTool(
        name=name,
        description="d",
        args_schema=_EchoArgs,
        coroutine=coroutine or _noop,
        response_format="content",
    )


@pytest.mark.asyncio
async def test_load_all_no_servers_is_a_noop():
    with patch("aug.core.mcp.manager.load_settings", return_value=AppSettings(mcp_servers=[])):
        manager = MCPManager()
        await manager.load_all()
    assert manager.tools == []
    assert manager.health == {}


@pytest.mark.asyncio
async def test_load_all_skips_disabled_servers():
    settings = AppSettings(mcp_servers=[_stdio_cfg("a", enabled=False)])
    with patch("aug.core.mcp.manager.load_settings", return_value=settings):
        manager = MCPManager()
        await manager.load_all()
    assert manager.health == {}


@pytest.mark.asyncio
async def test_connect_and_shutdown_same_task_owns_whole_lifecycle():
    """Regression test for the P1: entering and exiting a session's context in
    different tasks raises under real AnyIO. This uses a session double that
    enforces the exact same constraint, so load_all()+aclose() succeeding
    proves the owner task, not some other task, does both."""
    settings = AppSettings(mcp_servers=[_stdio_cfg("github")])
    session = _TaskBoundSession()

    with (
        patch("aug.core.mcp.manager.load_settings", return_value=settings),
        patch("aug.core.mcp.manager._open_session", _session_factory(session)),
        patch.object(MCPManager, "_namespaced_tools", AsyncMock(return_value=[_fake_tool("x")])),
    ):
        manager = MCPManager()
        await manager.load_all()
        assert manager.health["github"].status == "active"
        await manager.aclose()

    assert session.closed_cleanly is True


@pytest.mark.asyncio
async def test_load_all_isolates_per_server_failures():
    settings = AppSettings(mcp_servers=[_stdio_cfg("good"), _stdio_cfg("bad")])
    good_session = _TaskBoundSession()

    @asynccontextmanager
    async def _open(cfg):
        if cfg.name == "bad":
            raise RuntimeError("connection refused")
        async with good_session as s:
            yield s

    with (
        patch("aug.core.mcp.manager.load_settings", return_value=settings),
        patch("aug.core.mcp.manager._open_session", _open),
        patch.object(MCPManager, "_namespaced_tools", AsyncMock(return_value=[_fake_tool("x")])),
    ):
        manager = MCPManager()
        await manager.load_all()

    assert manager.health["good"].status == "active"
    assert manager.health["bad"].status == "failed"
    assert "connection refused" in manager.health["bad"].error
    assert len(manager.tools) == 1


@pytest.mark.asyncio
async def test_load_all_respects_overall_deadline():
    settings = AppSettings(mcp_servers=[_stdio_cfg("slow")])

    @asynccontextmanager
    async def _open(cfg):
        await asyncio.sleep(10)
        yield _TaskBoundSession()

    with (
        patch("aug.core.mcp.manager.load_settings", return_value=settings),
        patch("aug.core.mcp.manager._open_session", _open),
        patch("aug.core.mcp.manager._OVERALL_TIMEOUT", 0.05),
        patch("aug.core.mcp.manager._PER_SERVER_TIMEOUT", 5),
    ):
        manager = MCPManager()
        await manager.load_all()  # must not raise

    assert manager.tools == []


@pytest.mark.asyncio
async def test_load_one_timeout_abandons_and_cleans_up_in_owner_task():
    """A server that never calls initialize() in time must have its
    partially-initialized session closed immediately, by its own owner task
    (via cancellation) — not left dangling."""
    cfg = _stdio_cfg("slow")
    session = _TaskBoundSession()

    @asynccontextmanager
    async def _open(cfg):
        async with session as s:
            await asyncio.sleep(10)  # never reaches session.initialize()
            yield s

    manager = MCPManager()
    with (
        patch("aug.core.mcp.manager._open_session", _open),
        patch("aug.core.mcp.manager._PER_SERVER_TIMEOUT", 0.05),
    ):
        await manager._load_one(cfg)

    assert manager.health["slow"].status == "failed"
    assert session.closed_cleanly is True


@pytest.mark.asyncio
async def test_load_one_cancelled_mid_startup_still_closes_the_owner_task():
    """Item 1 (P1): load_all()'s overall deadline cancels _load_one() itself,
    not just the inner per-server wait_for. CancelledError is a BaseException
    that skips straight past `except TimeoutError`/`except Exception`, so
    without a `finally` around the whole method the owner task was never
    abandoned — reproduced here by cancelling _load_one() directly while it
    waits on conn.ready, mirroring what the overall gather timeout does."""
    cfg = _stdio_cfg("slow")
    session = _TaskBoundSession()

    @asynccontextmanager
    async def _open(cfg):
        async with session as s:
            await asyncio.sleep(10)  # never reaches session.initialize()
            yield s

    manager = MCPManager()
    with patch("aug.core.mcp.manager._open_session", _open):
        task = asyncio.create_task(manager._load_one(cfg))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert manager._connections == {}
    assert session.closed_cleanly is True


@pytest.mark.asyncio
async def test_connect_namespaces_tools_and_detects_collision():
    cfg_a = _stdio_cfg("github")
    session = _TaskBoundSession()

    manager = MCPManager()
    manager._tool_names = {"github__search"}  # simulate a pre-existing collision

    async def _fake_namespaced_tools(cfg, sess):
        # Mirrors the real skip-on-collision behavior for this one input.
        return []

    with (
        patch("aug.core.mcp.manager._open_session", _session_factory(session)),
        patch.object(manager, "_namespaced_tools", side_effect=_fake_namespaced_tools),
    ):
        await manager._load_one(cfg_a)

    assert manager.health["github"].tool_count == 0
    assert manager.tools == []


@pytest.mark.asyncio
async def test_connect_success_namespaces_and_registers_tool():
    cfg = _stdio_cfg("github")
    session = _TaskBoundSession()

    manager = MCPManager()
    with (
        patch("aug.core.mcp.manager._open_session", _session_factory(session)),
        patch.object(
            manager, "_namespaced_tools", AsyncMock(return_value=[_fake_tool("github__search")])
        ),
    ):
        await manager._load_one(cfg)

    assert manager.health["github"].status == "active"
    assert manager.health["github"].tool_count == 1
    assert manager.tools[0].name == "github__search"


@pytest.mark.asyncio
async def test_namespaced_tools_skips_overlong_tool_name():
    manager = MCPManager()
    manager._tool_names = set()
    session = AsyncMock()

    with patch(
        "aug.core.mcp.manager.load_mcp_tools",
        AsyncMock(return_value=[_fake_tool("x" * 80)]),
    ):
        tools = await manager._namespaced_tools(_stdio_cfg("server"), session)

    assert tools == []


@pytest.mark.asyncio
async def test_namespaced_tools_skips_tool_name_with_unsupported_characters():
    """Item 8: length was validated but characters weren't — a tool name
    with e.g. a space or slash would reach the LLM's function-calling schema
    broken."""
    manager = MCPManager()
    manager._tool_names = set()
    session = AsyncMock()

    with patch(
        "aug.core.mcp.manager.load_mcp_tools",
        AsyncMock(return_value=[_fake_tool("weird tool/name")]),
    ):
        tools = await manager._namespaced_tools(_stdio_cfg("server"), session)

    assert tools == []


@pytest.mark.asyncio
async def test_namespaced_tools_wires_transport_death_to_mark_dead():
    """A tool call losing its transport must be able to find and stop its own
    server's connection through the manager, not just report health."""
    manager = MCPManager()
    manager._tool_names = set()
    manager._connections["server"] = mcp_manager._ServerConnection(name="server")
    session = AsyncMock()

    async def _dead(**kwargs) -> str:
        raise anyio.ClosedResourceError()

    with patch(
        "aug.core.mcp.manager.load_mcp_tools",
        AsyncMock(return_value=[_fake_tool("dead", coroutine=_dead)]),
    ):
        tools = await manager._namespaced_tools(_stdio_cfg("server"), session)

    with pytest.raises(ToolException):
        await tools[0].coroutine()

    assert manager.health["server"].status == "failed"
    assert manager._connections["server"].stop.is_set()


@pytest.mark.asyncio
async def test_load_one_wraps_secret_error_as_failed_health():
    cfg = _stdio_cfg("needs-secret")

    @asynccontextmanager
    async def _open(cfg):
        raise McpSecretError("secret 'X' is not set")
        yield  # pragma: no cover

    manager = MCPManager()
    with patch("aug.core.mcp.manager._open_session", _open):
        await manager._load_one(cfg)
    assert manager.health["needs-secret"].status == "failed"
    assert "not set" in manager.health["needs-secret"].error


# ---------------------------------------------------------------------------
# reconcile_operations
# ---------------------------------------------------------------------------


async def _record(op_id: str = "op1", **fields) -> None:
    """An operation as a previous boot left it (service_state mcp_operation:<id>)."""
    op = {"action": "install", "server_name": "postgres", "state": "restart_pending", **fields}
    await service_state.put(f"mcp_operation:{op_id}", McpOperation(id=op_id, **op).model_dump())


async def _stored(op_id: str = "op1") -> McpOperation:
    return McpOperation.model_validate(await service_state.get(f"mcp_operation:{op_id}"))


@pytest.mark.asyncio
async def test_reconcile_operations_marks_install_active_when_healthy(db):
    manager = MCPManager()
    manager.health["postgres"] = McpServerHealth("postgres", "stdio", "active", tool_count=3)
    await _record()

    outcomes = await manager.reconcile_operations(manager.boot_snapshot())

    assert len(outcomes) == 1
    assert "succeeded" in outcomes[0].summary
    assert (await _stored()).state == "active"


@pytest.mark.asyncio
async def test_reconcile_operations_marks_install_failed_when_unhealthy(db):
    manager = MCPManager()
    manager.health["postgres"] = McpServerHealth(
        "postgres", "stdio", "failed", error="connection refused"
    )
    await _record()

    outcomes = await manager.reconcile_operations(manager.boot_snapshot())

    assert "failed" in outcomes[0].summary
    assert "connection refused" in outcomes[0].summary
    stored = await _stored()
    assert (stored.state, stored.detail) == ("failed", "connection refused")


@pytest.mark.asyncio
async def test_reconcile_operations_recovers_operations_still_at_saved(db):
    """If AUG died before _trigger_restart ever wrote restart_pending, the
    operation is stuck at "saved" — reconcile must still pick it up, since the
    config was already written to disk and attempted this boot."""
    manager = MCPManager()
    manager.health["postgres"] = McpServerHealth("postgres", "stdio", "active", tool_count=1)
    await _record(state="saved")

    outcomes = await manager.reconcile_operations(manager.boot_snapshot())

    assert len(outcomes) == 1
    assert "succeeded" in outcomes[0].summary


@pytest.mark.asyncio
async def test_reconcile_operations_removal_success_is_absence_not_failure(db):
    """A removed server correctly disappearing from health must be reported as
    success, not "server not found after restart"."""
    manager = MCPManager()  # no health entry at all — the server is gone, as intended
    await _record(action="remove")

    outcomes = await manager.reconcile_operations(manager.boot_snapshot())

    assert len(outcomes) == 1
    assert "succeeded" in outcomes[0].summary
    assert "failed" not in outcomes[0].summary


@pytest.mark.asyncio
async def test_reconcile_operations_removal_failure_when_still_connected(db):
    manager = MCPManager()
    manager.health["postgres"] = McpServerHealth("postgres", "stdio", "active", tool_count=1)
    await _record(action="remove")

    outcomes = await manager.reconcile_operations(manager.boot_snapshot())

    assert "failed" in outcomes[0].summary


@pytest.mark.asyncio
async def test_reconcile_operations_removal_failure_when_still_configured_but_no_health(db):
    """Item 6 (P2): a server that's still in settings.json — merely disabled
    or mid-failure, with no active session — must not be reported as a
    successfully completed removal just because health has no entry for it."""
    manager = MCPManager()  # no health entry — the old check alone would call this "removed"
    settings = AppSettings(
        mcp_servers=[
            McpServerConfig(
                name="postgres", transport="stdio", command="npx", args=[], enabled=False
            )
        ]
    )
    await _record(action="remove")

    with patch("aug.core.mcp.manager.load_settings", return_value=settings):
        await manager.load_all()
    outcomes = await manager.reconcile_operations(manager.boot_snapshot())

    assert "failed" in outcomes[0].summary
    assert "still in configuration" in outcomes[0].summary


@pytest.mark.asyncio
async def test_reconcile_judges_by_the_boot_snapshot_not_a_config_change_meanwhile(db, monkeypatch):
    """A server removed before this boot is reinstalled under the same name while
    reconcile's read stalls: the earlier removal still succeeded, as the boot found it."""
    manager = MCPManager()
    with patch("aug.core.mcp.manager.load_settings", return_value=AppSettings()):
        await manager.load_all()  # "postgres" is gone from the config this boot read
    boot = manager.boot_snapshot()
    await _record(action="remove", created_at=100.0)
    read = mcp_manager._operations
    reinstalled = AppSettings(
        mcp_servers=[McpServerConfig(name="postgres", transport="stdio", command="npx", args=[])]
    )

    async def stalled_read() -> list[McpOperation]:
        found = await read()
        # Meanwhile a turn reinstalls it: in the config, connected and serving tools.
        monkeypatch.setattr(mcp_manager, "load_settings", lambda: reinstalled)
        manager.health["postgres"] = McpServerHealth("postgres", "stdio", "active", tool_count=2)
        await asyncio.sleep(0)
        return found

    monkeypatch.setattr(mcp_manager, "_operations", stalled_read)

    outcomes = await manager.reconcile_operations(boot, recorded_before=150.0)

    assert len(outcomes) == 1
    assert "succeeded" in outcomes[0].summary
    assert (await _stored()).state == "active"


@pytest.mark.asyncio
async def test_reconcile_operations_returns_empty_when_nothing_pending(db):
    manager = MCPManager()
    await _record(state="active")
    await _record("op2", state="failed")

    assert await manager.reconcile_operations(manager.boot_snapshot()) == []
    assert (await _stored()).state == "active"


@pytest.mark.asyncio
async def test_reconcile_leaves_operations_recorded_this_boot_alone(db):
    """Reconcile runs in the background: an install a turn records meanwhile is this
    boot's own, still in flight, and must not be judged by this boot's health."""
    manager = MCPManager()
    await _record("old", created_at=100.0)  # a previous boot's
    await _record("new", state="saved", created_at=200.0)  # recorded after the boot began

    outcomes = await manager.reconcile_operations(manager.boot_snapshot(), recorded_before=150.0)

    assert [o.server_name for o in outcomes] == ["postgres"]
    assert (await _stored("old")).state == "failed"
    assert (await _stored("new")).state == "saved"


@pytest.mark.asyncio
async def test_reconcile_operations_carries_interface_and_thread_id(db):
    manager = MCPManager()
    manager.health["postgres"] = McpServerHealth("postgres", "stdio", "active", tool_count=1)
    await _record(interface="telegram", thread_id="tg-123")

    outcomes = await manager.reconcile_operations(manager.boot_snapshot())

    assert isinstance(outcomes[0], McpOperationOutcome)
    assert outcomes[0].interface == "telegram"
    assert outcomes[0].thread_id == "tg-123"


@pytest.mark.asyncio
async def test_reconcile_operations_reports_in_the_order_they_were_recorded(db):
    manager = MCPManager()
    for name in ("zeta", "alpha", "mid"):
        await record_operation("remove", name, "restart_pending")

    outcomes = await manager.reconcile_operations(manager.boot_snapshot())

    assert [o.server_name for o in outcomes] == ["zeta", "alpha", "mid"]


@pytest.mark.asyncio
async def test_reconcile_leaves_an_operation_resolved_meanwhile_alone(db, monkeypatch):
    """Resolved by another writer between reconcile's read and its update: that
    outcome stands and is not reported a second time."""
    manager = MCPManager()
    manager.health["postgres"] = McpServerHealth("postgres", "stdio", "active", tool_count=1)
    await _record()
    read = mcp_manager._operations

    async def read_then_resolve() -> list[McpOperation]:
        found = await read()
        await update_operation_state("op1", "failed", "resolved elsewhere")
        return found

    monkeypatch.setattr(mcp_manager, "_operations", read_then_resolve)

    assert await manager.reconcile_operations(manager.boot_snapshot()) == []
    stored = await _stored()
    assert (stored.state, stored.detail) == ("failed", "resolved elsewhere")


@pytest.mark.asyncio
async def test_a_failed_reconcile_write_resolves_nothing_and_the_next_boot_reports_all(
    db, monkeypatch, caplog
):
    """The resolutions are one transaction: the second write failing takes the first
    back too, nothing is reported (nor raised, the boot goes on), and a later
    reconcile resolves and reports both."""
    manager = MCPManager()
    manager.health["postgres"] = McpServerHealth("postgres", "stdio", "active", tool_count=1)
    await _record("op1")
    await _record("op2", action="remove", server_name="gone")
    update_one = service_state._update_one
    calls = 0

    async def second_fails(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise StorageError("disk I/O error")
        return await update_one(*args, **kwargs)

    monkeypatch.setattr(service_state, "_update_one", second_fails)

    assert await manager.reconcile_operations(manager.boot_snapshot()) == []
    assert calls == 2
    assert [(await _stored(i)).state for i in ("op1", "op2")] == ["restart_pending"] * 2
    assert "disk I/O error" in caplog.text

    monkeypatch.setattr(service_state, "_update_one", update_one)
    outcomes = await manager.reconcile_operations(manager.boot_snapshot())

    assert [o.server_name for o in outcomes] == ["postgres", "gone"]
    assert all("succeeded" in o.summary for o in outcomes)
    assert [(await _stored(i)).state for i in ("op1", "op2")] == ["active"] * 2


@pytest.mark.asyncio
async def test_a_failed_reconcile_read_does_not_take_the_boot_down(db, monkeypatch):
    async def refused():
        raise ConnectionRefusedError(111, "Connect call failed")

    monkeypatch.setattr(mcp_manager, "_operations", refused)

    assert await MCPManager().reconcile_operations(MCPManager().boot_snapshot()) == []


# ---------------------------------------------------------------------------
# record_operation / update_operation_state
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_record_operation_persists_and_returns_id(db):
    op_id = await record_operation(
        "install", "postgres", "saved", interface="telegram", thread_id="tg-1"
    )

    assert op_id
    op = await _stored(op_id)
    assert op.id == op_id
    assert op.action == "install"
    assert op.server_name == "postgres"
    assert op.state == "saved"
    assert op.interface == "telegram"
    assert op.thread_id == "tg-1"


@pytest.mark.asyncio
async def test_record_operation_never_replaces_an_operation_with_the_same_id(db, monkeypatch):
    """Short ids collide sooner or later: the next id is drawn, the old record stands."""
    await _record("aaaaaaaa", state="active", interface="telegram", thread_id="tg-1")
    drawn = iter(["aaaaaaaa", "bbbbbbbb"])
    monkeypatch.setattr(
        mcp_manager.uuid, "uuid4", lambda: SimpleNamespace(hex=next(drawn) + "0" * 24)
    )

    op_id = await record_operation("remove", "sentry", "saved")

    assert op_id == "bbbbbbbb"
    old = await _stored("aaaaaaaa")
    assert (old.server_name, old.state, old.thread_id) == ("postgres", "active", "tg-1")
    assert (await _stored("bbbbbbbb")).server_name == "sentry"


@pytest.mark.asyncio
async def test_record_operation_gives_up_rather_than_replace(db, monkeypatch):
    await _record("aaaaaaaa", state="active")
    monkeypatch.setattr(mcp_manager.uuid, "uuid4", lambda: SimpleNamespace(hex="a" * 32))

    with pytest.raises(RuntimeError, match="no free MCP operation id"):
        await record_operation("remove", "sentry", "saved")
    assert (await _stored("aaaaaaaa")).server_name == "postgres"


@pytest.mark.asyncio
async def test_update_operation_state_updates_matching_record(db):
    await _record(state="saved")
    await _record("op2", state="saved")

    await update_operation_state("op1", "restart_pending")

    assert (await _stored()).state == "restart_pending"
    assert (await _stored("op2")).state == "saved"


@pytest.mark.asyncio
async def test_update_operation_state_of_an_unknown_operation_writes_nothing(db):
    await update_operation_state("nope", "failed", "x")
    assert await service_state.entries("mcp_operation:") == []


@pytest.mark.asyncio
async def test_concurrent_updates_of_two_operations_both_land(db):
    """One row each: no read-modify-write of a shared list to clobber."""
    await _record(state="saved")
    await _record("op2", state="saved")

    await asyncio.gather(
        update_operation_state("op1", "restart_pending"),
        update_operation_state("op2", "failed", "boom"),
    )

    assert (await _stored()).state == "restart_pending"
    assert ((await _stored("op2")).state, (await _stored("op2")).detail) == ("failed", "boom")


# ---------------------------------------------------------------------------
# module-level singleton
# ---------------------------------------------------------------------------


def test_manager_singleton_set_and_get():
    manager = MCPManager()
    try:
        set_manager(manager)
        assert get_manager() is manager
    finally:
        set_manager(None)


def test_get_manager_returns_none_before_set():
    original = mcp_manager._manager
    try:
        mcp_manager._manager = None
        assert get_manager() is None
    finally:
        mcp_manager._manager = original


# ---------------------------------------------------------------------------
# _redact / _sanitize_error — secret redaction (item 3)
# ---------------------------------------------------------------------------


def test_redact_replaces_every_known_secret():
    mcp_manager._register_secret("token-abc")
    mcp_manager._register_secret("token-xyz")
    text = "auth failed with token-abc and also token-xyz in the body"

    assert _redact(text) == "auth failed with [REDACTED] and also [REDACTED] in the body"


def test_redact_ignores_empty_secret_values():
    mcp_manager._register_secret("")
    assert _redact("nothing to see here") == "nothing to see here"


def test_sanitize_error_redacts_a_registered_secret():
    mcp_manager._register_secret("my-real-token")
    exc = RuntimeError("upstream returned 401 for my-real-token")

    result = _sanitize_error(exc)

    assert "my-real-token" not in result
    assert "[REDACTED]" in result


def test_sanitize_error_still_truncates_after_redaction():
    mcp_manager._register_secret("my-real-token")
    exc = RuntimeError("boom " * 200 + "my-real-token")

    result = _sanitize_error(exc)

    assert len(result) <= mcp_manager._MAX_ERROR_LEN
    assert "my-real-token" not in result
