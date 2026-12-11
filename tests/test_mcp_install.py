"""Tests for aug/core/mcp/install.py — MCP install-plan resolution/building."""

import asyncio
from unittest.mock import patch

import pytest

from aug.core.mcp import install as mcp_install
from aug.core.mcp.install import McpCredentialBinding, McpInstallPlan
from aug.storage import service_state
from aug.utils.mcp_registry import McpRegistryServer

# Plans are stored in the database (service_state mcp_install_plan:<thread_id>).
pytestmark = pytest.mark.usefixtures("db")


def _server(
    name="io.github.x/server-postgres", transport="stdio", required_inputs=None
) -> McpRegistryServer:
    return McpRegistryServer(
        name=name,
        namespace="io.github.x",
        description="A test server",
        version="1.0.0",
        transport=transport,
        command="npx",
        args=["-y", "server-postgres@1.0.0"],
        url="https://example.com/mcp" if transport == "http" else "",
        required_inputs=required_inputs or [],
    )


# ---------------------------------------------------------------------------
# get_or_build_plan — approval interrupt/resume persistence
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_or_build_plan_reuses_persisted_plan_across_a_different_search():
    """An in-progress install must not be resolved against a different, later
    search snapshot — a persisted plan takes priority over whatever snapshot
    the current call is passed."""
    snapshot_a = [_server(name="io.github.x/server-postgres")]

    with patch("aug.core.mcp.install.list_secret_names", return_value=set()):
        plan = await mcp_install.get_or_build_plan("thread-a", 1, snapshot_a)
        assert plan is not None
        assert plan.slug == "postgres-0650d2"

        # A later, different snapshot for the same thread (LangGraph replaying
        # the node on resume) must not shadow the already-persisted plan.
        snapshot_b = [_server(name="io.github.x/server-mysql")]
        again = await mcp_install.get_or_build_plan("thread-a", 1, snapshot_b)
    assert again == plan


@pytest.mark.asyncio
async def test_get_or_build_plan_survives_missing_live_snapshot():
    """Simulates a process restart while approval was pending: the in-memory
    search cache is gone, but the persisted plan (in the database) is not."""
    plan = McpInstallPlan(
        id="p1",
        thread_id="thread-a",
        search_index=1,
        server_name="io.github.x/server-postgres",
        slug="postgres",
        version="1.0.0",
        transport="stdio",
        command="npx",
        args=["-y", "server-postgres@1.0.0"],
        credentials=[McpCredentialBinding(target_name="X", secret_name="X", bound=True)],
    )
    await service_state.put("mcp_install_plan:thread-a", plan.model_dump())

    with patch("aug.core.mcp.install.list_secret_names", return_value={"X"}):
        resolved = await mcp_install.get_or_build_plan("thread-a", 1, [])

    assert resolved == plan


@pytest.mark.asyncio
async def test_get_or_build_plan_revalidates_bound_status_on_retry():
    """A plan built while a secret was missing must notice once the user adds
    it and retries the same index, rather than reusing the stale persisted
    plan forever."""
    plan = McpInstallPlan(
        id="p1",
        thread_id="thread-a",
        search_index=1,
        server_name="io.github.x/server-github",
        slug="github",
        version="1.0.0",
        transport="stdio",
        command="npx",
        args=["-y", "server-github@1.0.0"],
        credentials=[
            McpCredentialBinding(
                target_name="GITHUB_TOKEN", secret_name="GITHUB_TOKEN", bound=False
            )
        ],
    )
    await service_state.put("mcp_install_plan:thread-a", plan.model_dump())

    with patch("aug.core.mcp.install.list_secret_names", return_value={"GITHUB_TOKEN"}):
        resolved = await mcp_install.get_or_build_plan("thread-a", 1, [])

    assert resolved.credentials[0].bound is True
    stored = McpInstallPlan.model_validate(await service_state.get("mcp_install_plan:thread-a"))
    assert stored.credentials[0].bound is True


@pytest.mark.asyncio
async def test_an_out_of_range_index_without_a_plan_builds_nothing():
    with patch("aug.core.mcp.install.list_secret_names", return_value=set()):
        assert await mcp_install.get_or_build_plan("thread-a", 2, [_server()]) is None
    assert await service_state.get("mcp_install_plan:thread-a") is None


@pytest.mark.asyncio
async def test_plans_of_two_conversations_never_touch_each_other():
    """Each conversation's plan is its own row: building, revalidating and clearing
    one leaves the other exactly as it was — what the old process-wide lock was for."""
    with patch("aug.core.mcp.install.list_secret_names", return_value=set()):
        a = await mcp_install.get_or_build_plan("thread-a", 1, [_server()])
        b = await mcp_install.get_or_build_plan(
            "thread-b", 1, [_server(name="io.github.x/server-mysql")]
        )
        await mcp_install.clear_plan("thread-a")

        assert await service_state.get("mcp_install_plan:thread-a") is None
        assert await mcp_install.get_or_build_plan("thread-b", 1, []) == b
    assert a.slug != b.slug


@pytest.mark.asyncio
async def test_concurrent_lookups_in_one_conversation_agree_on_one_plan():
    """Concurrent first lookups of one index: one builds the plan, the others find it."""
    with patch("aug.core.mcp.install.list_secret_names", return_value=set()):
        plans = await asyncio.gather(
            *(mcp_install.get_or_build_plan("thread-a", 1, [_server()]) for _ in range(5))
        )
    assert len({plan.id for plan in plans}) == 1


@pytest.mark.asyncio
async def test_clear_plan_without_a_plan_is_a_no_op():
    await mcp_install.clear_plan("nobody")
    assert await service_state.entries("mcp_install_plan:") == []


@pytest.mark.asyncio
async def test_registry_text_postgres_cannot_store_is_replaced():
    """A NUL or a lone surrogate from the registry is stored as U+FFFD, not refused."""
    server = _server()
    server = server.model_copy(update={"command": "np\x00x", "args": ["\ud800"]})
    with patch("aug.core.mcp.install.list_secret_names", return_value=set()):
        plan = await mcp_install.get_or_build_plan("thread-a", 1, [server])
    assert (plan.command, plan.args) == ("np\ufffdx", ["\ufffd"])


# ---------------------------------------------------------------------------
# build_plan / plan_to_config / secret_name_for
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_build_plan_preserves_literal_inputs():
    """Registry-declared literal/default values must survive into the
    persisted plan (and from there into the saved config's env_static)."""
    server = _server(name="io.github.x/server-simple")
    server = server.model_copy(update={"literal_inputs": {"LOG_LEVEL": "info"}})

    plan = mcp_install.build_plan("thread-a", 1, server, known_secrets=set())

    assert plan.literal_inputs == {"LOG_LEVEL": "info"}
    cfg = mcp_install.plan_to_config(plan, bindings={})
    assert cfg.env_static == {"LOG_LEVEL": "info"}


@pytest.mark.parametrize(
    "target_name,expected",
    [
        ("DATABASE_URL", "DATABASE_URL"),
        ("X-API-Key", "X_API_KEY"),
        ("Authorization", "AUTHORIZATION"),
    ],
)
def test_secret_name_for_sanitizes(target_name, expected):
    assert mcp_install.secret_name_for(target_name) == expected
