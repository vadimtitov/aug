"""The registry: the profiles, their tools, tiers, and the move off deleted versions."""

import ast
import inspect
import logging
import re
from unittest.mock import patch

import pytest
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from aug.core import registry
from aug.core.agents.chat_agent import AugAgent
from aug.core.harness.claude_code.harness import ClaudeCodeHarness, ClaudeCodeProfile
from aug.core.harness.codex.harness import CodexHarness, CodexProfile
from aug.core.harness.types import ModelTier
from aug.core.reflexes.homeassistant import HomeAssistantReflex
from aug.core.registry import (
    base_tool_names,
    configure_harnesses,
    configure_mcp_tools,
    get_agent,
    get_harness,
    list_agents,
    migrate_conversations,
)
from aug.storage import conversations

PROFILES = ["v13_kimi", "v13_glm"]


@tool
def _fake_mcp_tool() -> str:
    """A fake MCP-sourced tool for tests."""
    return "ok"


@pytest.fixture(autouse=True)
def _no_mcp_tools():
    configure_mcp_tools([])
    yield
    configure_mcp_tools([])


@pytest.fixture(autouse=True)
def _fresh_harnesses(monkeypatch):
    """configure() keeps Claude Code and Codex harnesses: each test starts with none."""
    monkeypatch.setattr(registry, "_harnesses", registry._Harnesses())


def test_only_the_current_profiles_are_registered():
    assert list_agents() == [
        "fake",
        *PROFILES,
        "v14_claude_code",
        "v14_codex",
        "v15_kimi",
        "v15_glm",
        "v15_claude_code",
        "v15_codex",
    ]


@pytest.mark.parametrize(
    ("name", "base"),
    [
        ("v15_kimi", "v13_kimi"),
        ("v15_glm", "v13_glm"),
        ("v15_claude_code", "v14_claude_code"),
        ("v15_codex", "v14_codex"),
    ],
)
def test_v15_is_its_base_profile_plus_the_home_assistant_reflex(name, base):
    configure_harnesses(MemorySaver())
    v15, earlier = get_agent(name), get_agent(base)
    assert [type(r) for r in v15.reflexes] == [HomeAssistantReflex]
    assert not earlier.reflexes
    assert get_harness(name).reflexes == v15.reflexes
    assert _tool_names(name) == _tool_names(base)


def test_profile_models():
    assert get_agent("v13_kimi")._model_name == "accounts/fireworks/models/kimi-k3"
    assert get_agent("v13_glm")._model_name == "accounts/fireworks/models/glm-5p3"


@pytest.mark.parametrize("name", PROFILES)
def test_profiles_browse_through_mcp_not_the_browser_tool(name):
    names = _tool_names(name)
    assert "browser" not in names
    assert {"respond_with_file", "run_subagent", "search_mcp_servers", "install_mcp_server"} <= (
        names
    )


def test_describe_image_is_only_on_the_profile_without_vision():
    assert "describe_image" in _tool_names("v13_glm")
    assert "describe_image" not in _tool_names("v13_kimi")


def test_both_profiles_share_one_tool_list_apart_from_describe_image():
    assert _tool_names("v13_kimi") == _tool_names("v13_glm") - {"describe_image"}


@pytest.mark.parametrize("name", PROFILES)
def test_mcp_tools_reach_the_profile_and_its_subagent(name):
    configure_mcp_tools([_fake_mcp_tool])
    agent = get_agent(name)

    assert "_fake_mcp_tool" in _tool_names(name)
    subagent = _subagent_of(agent)
    assert "_fake_mcp_tool" in {t.name for t in subagent.tools}
    assert "run_subagent" not in {t.name for t in subagent.tools}
    assert subagent._model_name == agent._model_name


@pytest.mark.parametrize("name", PROFILES)
def test_reconfiguring_replaces_the_mcp_tools(name):
    configure_mcp_tools([_fake_mcp_tool])
    configure_mcp_tools([])

    assert "_fake_mcp_tool" not in _tool_names(name)
    assert "_fake_mcp_tool" not in {t.name for t in _subagent_of(get_agent(name)).tools}


def test_base_tool_names_cover_every_native_tool_and_no_mcp_one():
    configure_mcp_tools([_fake_mcp_tool])
    names = base_tool_names()

    for profile in PROFILES:
        assert _tool_names(profile) - {"_fake_mcp_tool"} <= names
    assert "_fake_mcp_tool" not in names


def test_scenario_tools_are_added_only_on_the_scenario_stack():
    with patch("aug.core.registry.get_settings") as settings:
        settings.return_value.SCRIPTED_AGENT = True
        configure_mcp_tools([])
        assert "dev_guarded" in _tool_names("v13_kimi")
        assert "scripted" in list_agents()
    configure_mcp_tools([])
    assert "dev_guarded" not in _tool_names("v13_kimi")


# ---------------------------------------------------------------------------
# oneshot() tiers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "strong"),
    [
        ("v13_kimi", "accounts/fireworks/models/kimi-k3"),
        ("v13_glm", "accounts/fireworks/models/glm-5p3"),
    ],
)
def test_oneshot_tiers(name, strong):
    configure_harnesses(MemorySaver())
    harness = get_harness(name)

    assert harness.model_for(ModelTier.STRONG) == strong
    assert harness.model_for(ModelTier.MEDIUM) == strong
    assert harness.model_for(ModelTier.FAST) == "accounts/fireworks/models/glm-5p3-flash"


def test_every_profile_maps_every_tier():
    configure_harnesses(MemorySaver())
    for name in list_agents():
        if name == "fake":
            continue
        profile = get_agent(name)
        if isinstance(profile, ClaudeCodeProfile | CodexProfile):
            models = profile.models
        else:
            models = registry._TIER_MODELS[name]
        assert set(models) == set(ModelTier), name


def test_claude_code_tiers_are_the_cli_aliases():
    profile = get_agent("v15_claude_code")
    assert profile.model == "opus"
    assert dict(profile.models) == {
        ModelTier.STRONG: "opus",
        ModelTier.MEDIUM: "sonnet",
        ModelTier.FAST: "haiku",
    }


def test_codex_tiers_are_model_families():
    profile = get_agent("v15_codex")
    assert profile.model == "sol"
    assert dict(profile.models) == {
        ModelTier.STRONG: "sol",
        ModelTier.MEDIUM: "terra",
        ModelTier.FAST: "luna",
    }


def test_no_versioned_model_id_in_the_agent_cli_profiles():
    """The Claude Code and Codex model constants and profile builders in registry.py
    name aliases and families, never a versioned model."""
    tree = ast.parse(inspect.getsource(registry))
    definitions = [
        node
        for node in ast.walk(tree)
        if (isinstance(node, ast.FunctionDef) and node.name in ("claude_code", "codex"))
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id.startswith(("_CLAUDE_", "_CODEX_"))
                for t in node.targets
            )
        )
    ]
    assert len(definitions) >= 8  # the two builders and six constants
    literals = [
        node.value
        for definition in definitions
        for node in ast.walk(definition)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    versioned = re.compile(r"claude-\w+-\d+-\d+|gpt-\d")
    assert not [s for s in literals if versioned.search(s)]


# ---------------------------------------------------------------------------
# Chats on deleted versions
# ---------------------------------------------------------------------------


async def test_chats_on_deleted_versions_move_to_a_current_profile(
    db, caplog: pytest.LogCaptureFixture
) -> None:
    await conversations.set_agent("tg-1", "telegram", "v11_kimi")
    await conversations.set_agent("tg-2", "telegram", "v12_glm5_fast")
    await conversations.create("rest-3", "rest_api", "v9_claude")  # a REST thread too
    await conversations.set_agent("tg-4", "telegram", "v13_glm")
    await conversations.bump_session("tg-5", "telegram")  # no selection

    with caplog.at_level(logging.INFO, logger="aug.core.registry"):
        moved = await migrate_conversations()

    assert sorted(moved) == ["rest-3", "tg-1", "tg-2"]
    rows = await conversations.get_many(["tg-1", "tg-2", "rest-3", "tg-4", "tg-5"])
    assert {k: r.agent_version for k, r in rows.items()} == {
        "tg-1": "v13_kimi",
        "tg-2": "v13_glm",
        "rest-3": "v13_kimi",
        "tg-4": "v13_glm",
        "tg-5": None,
    }
    assert "agent version v11_kimi is gone: tg-1 moves to v13_kimi" in caplog.text


async def test_nothing_moves_when_no_chat_is_on_a_deleted_version(db) -> None:
    await conversations.set_agent("tg-1", "telegram", "v13_kimi")
    before = await conversations.get("tg-1")

    assert await migrate_conversations() == []
    assert await conversations.get("tg-1") == before


def _tool_names(name: str) -> set[str]:
    return {t.name for t in get_agent(name).tools}


def _subagent_of(agent: AugAgent) -> AugAgent:
    """The subagent behind *agent*'s run_subagent tool."""
    run_subagent = next(t for t in agent.tools if t.name == "run_subagent")
    return inspect.getclosurevars(run_subagent.coroutine).nonlocals["subagent"]


def test_every_profile_and_subagent_can_search_and_read_chats():
    configure_mcp_tools([])
    names = base_tool_names()
    chat_tools = {"search_chats", "read_chat", "new_chat", "send_to_chat"}

    for profile in registry.list_agents():
        agent = get_agent(profile)
        tools = {t.name for t in agent.tools} if hasattr(agent, "tools") else set()
        if not tools:
            continue
        assert chat_tools <= tools, profile
        if isinstance(agent, (ClaudeCodeProfile, CodexProfile)):
            assert "search_chats" not in agent.always_loaded, profile  # a rare need
            assert not {"new_chat", "send_to_chat"} & agent.always_loaded, profile
    for profile in PROFILES:
        assert chat_tools <= {t.name for t in _subagent_of(get_agent(profile)).tools}
    assert chat_tools <= names  # no MCP server may shadow them


def test_the_claude_code_profile_runs_on_claude_code_with_its_own_tools():
    configure_harnesses(MemorySaver())
    harness = get_harness("v14_claude_code")
    profile = get_agent("v14_claude_code")

    assert isinstance(harness, ClaudeCodeHarness)
    assert profile.model == "opus" and profile.effort == "high"
    names = {t.name for t in profile.tools}
    # Claude has its own shell, search and skill loading; AUG's web_fetch replaces WebFetch.
    assert not names & {"run_bash", "brave_search", "get_skill", "browser", "fetch_page"}
    assert "web_fetch" in names and "web_fetch" in profile.always_loaded
    assert "WebFetch" not in profile.builtin_tools
    assert {"respond_with_file", "generate_image", "save_skill", "install_mcp_server"} <= names
    blocked = {"CronCreate", "ScheduleWakeup", "RemoteTrigger", "SendMessage", "ListAgents"}
    assert not blocked & set(profile.builtin_tools)


def test_mcp_tools_reach_the_same_claude_code_harness():
    configure_harnesses(MemorySaver())
    harness = get_harness("v14_claude_code")
    configure_mcp_tools([_fake_mcp_tool])

    assert get_harness("v14_claude_code") is harness  # its warm processes stay owned
    assert "_fake_mcp_tool" in {t.name for t in harness.profile.tools}


def test_the_codex_profile_runs_on_codex_with_its_own_tools():
    configure_harnesses(MemorySaver())
    harness = get_harness("v14_codex")
    profile = get_agent("v14_codex")

    assert isinstance(harness, CodexHarness)
    assert profile.model == "sol"
    assert not profile.reflexes
    names = {t.name for t in profile.tools}
    # Codex has its own shell, search and skill loading; no fetch tool of its own.
    assert not names & {
        "run_bash",
        "brave_search",
        "get_skill",
        "fetch_page",
        "browser",
        "run_subagent",
    }
    assert {"respond_with_file", "web_fetch", "generate_image", "install_mcp_server"} <= names
    assert profile.always_loaded <= names


def test_mcp_tools_reach_the_same_codex_harness():
    configure_harnesses(MemorySaver())
    harness = get_harness("v15_codex")
    configure_mcp_tools([_fake_mcp_tool])

    assert get_harness("v15_codex") is harness  # its threads stay owned
    assert "_fake_mcp_tool" in {t.name for t in harness.profile.tools}


def test_every_codex_harness_shares_one_runtime_across_rebuilds():
    """One app-server for all Codex profiles: their rotating refresh tokens would sign
    each other out.  A profile rebuild or a new configure() keeps it."""
    configure_harnesses(MemorySaver())
    shared = registry.codex_shared_runtime()
    v14, v15 = get_harness("v14_codex"), get_harness("v15_codex")
    assert v14._runtime is shared and v15._runtime is shared

    configure_mcp_tools([_fake_mcp_tool])
    assert get_harness("v14_codex")._runtime is shared

    configure_harnesses(MemorySaver())
    assert get_harness("v15_codex") is v15  # its threads stay owned
    assert registry.codex_shared_runtime() is shared


def test_configure_keeps_claude_code_harnesses_and_rebuilds_langgraph_ones():
    """A warm process must keep getting login renewals whatever reconfigures."""
    configure_harnesses(MemorySaver())
    claude, kimi = get_harness("v15_claude_code"), get_harness("v13_kimi")

    configure_harnesses(MemorySaver())
    assert get_harness("v15_claude_code") is claude
    assert registry.claude_code_harnesses() == [claude]
    assert get_harness("v13_kimi") is not kimi  # it holds the old checkpointer


def test_claude_code_harnesses_are_the_built_ones_and_builds_none():
    configure_harnesses(MemorySaver())
    assert registry.claude_code_harnesses() == []

    v15 = get_harness("v15_claude_code")
    get_harness("v15_codex")
    get_harness("v13_kimi")
    assert registry.claude_code_harnesses() == [v15]
    assert len(registry._harnesses._built) == 3
