"""Agent registry: one entry per profile (agent version).

``v13_kimi`` (kimi-k3) and ``v13_glm`` (glm-5.3) run on LangGraph; ``v14_claude_code``
(Claude's ``opus``) runs on Claude Code and ``v14_codex`` (the ``sol`` family) on Codex.
``v15_kimi``, ``v15_glm``, ``v15_claude_code`` and ``v15_codex`` are the same four
with the Home Assistant reflex.  All are built
by ``_build_profiles()``, since their tool lists include whichever MCP servers
connected at startup.  The ``browser`` tool's code stays but no profile exposes it.
"""

import logging

from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver

from aug.config import get_settings
from aug.core.agents.base_agent import BaseAgent
from aug.core.agents.chat_agent import AugAgent
from aug.core.agents.fake_agent import FakeAgent
from aug.core.harness.base import Harness
from aug.core.harness.claude_code.harness import ClaudeCodeHarness, ClaudeCodeProfile
from aug.core.harness.codex.harness import CodexHarness, CodexProfile
from aug.core.harness.codex.runtime import CodexRuntime
from aug.core.harness.langgraph.harness import LangGraphHarness
from aug.core.harness.types import ModelTier
from aug.core.reflexes import Reflex
from aug.core.reflexes.homeassistant import HomeAssistantReflex
from aug.core.tools.brave_search import brave_search
from aug.core.tools.chats import new_chat, read_chat, search_chats, send_to_chat
from aug.core.tools.fetch_page import fetch_page
from aug.core.tools.gmail import gmail_draft, gmail_read_thread, gmail_search, gmail_send
from aug.core.tools.image_gen import edit_image, generate_image
from aug.core.tools.mcp import (
    install_mcp_server,
    list_mcp_servers,
    remove_mcp_server,
    search_mcp_servers,
)
from aug.core.tools.note import note
from aug.core.tools.portainer import (
    portainer_container_action,
    portainer_container_logs,
    portainer_deploy_stack,
    portainer_list_containers,
    portainer_list_stacks,
    portainer_stack_action,
)
from aug.core.tools.respond_with_file import respond_with_file
from aug.core.tools.run_bash import run_bash
from aug.core.tools.run_ssh import download_ssh_file, list_ssh_targets, run_ssh, upload_ssh_file
from aug.core.tools.skills import delete_skill, get_skill, save_skill, write_skill_file
from aug.core.tools.subagent import make_run_subagent_tool
from aug.core.tools.tasks import create_task, delete_task, list_tasks, update_task
from aug.core.tools.web_fetch import web_fetch
from aug.dev.scripted import SCRIPTED_TOOLS, build_scripted_agent
from aug.storage import conversations

logger = logging.getLogger(__name__)

_KIMI = "accounts/fireworks/models/kimi-k3"
_GLM = "accounts/fireworks/models/glm-5p3"
# oneshot()'s FAST tier on both profiles: what jobs (the dream) run on.
_FAST = "accounts/fireworks/models/glm-5p3-flash"
# Describes images for v13_glm, whose model has no vision (describe_image).
_VISION_DESCRIPTION_MODEL = _KIMI

# The Claude Code CLI's aliases: always its newest model of each.
_CLAUDE_STRONG = "opus"
_CLAUDE_MEDIUM = "sonnet"
_CLAUDE_FAST = "haiku"

# Codex model families: the Codex runtime resolves each to its newest model.
_CODEX_STRONG = "sol"
_CODEX_MEDIUM = "terra"
_CODEX_FAST = "luna"

# What a conversation with no agent selected (and no parent conversation's to inherit)
# runs on, and what the background jobs run on: the newest Claude Code version.
NEW_CONVERSATION_PROFILE = "v15_claude_code"

# Profiles a chat on a deleted agent version is moved to: glm versions to v13_glm,
# every other one to v13_kimi.
DEFAULT_PROFILE = "v13_kimi"
_GLM_PROFILE = "v13_glm"

_TOOLS = [
    brave_search,
    fetch_page,
    run_bash,
    note,
    gmail_search,
    gmail_read_thread,
    gmail_send,
    gmail_draft,
    respond_with_file,
    generate_image,
    edit_image,
    portainer_list_containers,
    portainer_container_logs,
    portainer_container_action,
    portainer_list_stacks,
    portainer_deploy_stack,
    portainer_stack_action,
    get_skill,
    save_skill,
    write_skill_file,
    delete_skill,
    create_task,
    list_tasks,
    update_task,
    delete_task,
    run_ssh,
    list_ssh_targets,
    download_ssh_file,
    upload_ssh_file,
    search_chats,
    read_chat,
    new_chat,
    send_to_chat,
]
# The agent CLIs' profiles (Claude Code, Codex): AUG's tools except those the CLI has
# its own of (run_bash: its shell, brave_search: its web search, get_skill: its skills).
# web_fetch reads pages, in place of Claude's WebFetch (the same contract, on fetching
# that gets past bot protection); Codex has no fetch tool of its own.
_AGENT_CLI_TOOLS = [
    web_fetch if t is fetch_page else t
    for t in _TOOLS
    if t not in (run_bash, brave_search, get_skill)
]
# AUG's tools the agent CLIs keep loaded; the rest they look up when needed (Claude
# through ToolSearch, Codex in its "aug" namespace).
_ALWAYS_LOADED = frozenset({"respond_with_file", "note", "create_task", "list_tasks", "web_fetch"})
# Claude's own tools a profile may use.  Anything else, including a tool a new CLI
# version adds, stays blocked: Claude's cron and wake-ups (scheduling is AUG's), remote
# triggers, peer messaging (it could carry text between chats), worktrees, and WebFetch
# (AUG's web_fetch reads pages instead).
_CLAUDE_BUILTIN_TOOLS = (
    "Bash",
    "Read",
    "Write",
    "Edit",
    "WebSearch",
    "Task",
    "TaskStop",
    "Monitor",
    "Skill",
    "ToolSearch",
)

_MCP_MANAGEMENT_TOOLS = [
    search_mcp_servers,
    install_mcp_server,
    list_mcp_servers,
    remove_mcp_server,
]

# A profile's subagent: the same model and tools (plus the MCP servers'), without
# run_subagent, so it cannot nest.
_subagent_kimi = AugAgent(
    model=_KIMI,
    tools=_TOOLS,
    temperature=0.0,
    recursion_limit=50,
    compaction_model=_KIMI,
    compaction_threshold=0.8,
    context_window=200_000,
    max_summary_tokens=2000,
)
_subagent_glm = AugAgent(
    model=_GLM,
    tools=_TOOLS,
    temperature=0.0,
    recursion_limit=50,
    vision_description_model=_VISION_DESCRIPTION_MODEL,
    compaction_model=_GLM,
    compaction_threshold=0.8,
    context_window=200_000,
    max_summary_tokens=2000,
)

# oneshot()'s model per tier, per profile.  A profile not listed calls its own model.
_TIER_MODELS: dict[str, dict[ModelTier, str]] = {
    "v13_kimi": {ModelTier.STRONG: _KIMI, ModelTier.MEDIUM: _KIMI, ModelTier.FAST: _FAST},
    "v13_glm": {ModelTier.STRONG: _GLM, ModelTier.MEDIUM: _GLM, ModelTier.FAST: _FAST},
    "v15_kimi": {ModelTier.STRONG: _KIMI, ModelTier.MEDIUM: _KIMI, ModelTier.FAST: _FAST},
    "v15_glm": {ModelTier.STRONG: _GLM, ModelTier.MEDIUM: _GLM, ModelTier.FAST: _FAST},
}

# One instance for every profile that has it, so they share its HTTP clients.
_HA_REFLEX = HomeAssistantReflex()


def base_tool_names() -> set[str]:
    """Names of the profiles' non-MCP tools: seeds MCPManager's collision check so a
    server can never shadow a native AUG tool."""
    return {t.name for t in [*_TOOLS, web_fetch, *_MCP_MANAGEMENT_TOOLS, *SCRIPTED_TOOLS]} | {
        "run_subagent",
        "describe_image",
    }


def configure_mcp_tools(tools: list[BaseTool]) -> None:
    """Rebuild the profiles with the MCP tools MCPManager actually connected.

    Called once from aug/app.py's lifespan(), after MCPManager.load_all() resolves which
    configured servers are reachable.  Until then (in tests, say) the profiles have no
    MCP tools, the same as every server failing to connect.
    """
    _REGISTRY.update(_build_profiles(tools))
    if get_settings().SCRIPTED_AGENT:
        _REGISTRY["scripted"] = build_scripted_agent()
    else:
        _REGISTRY.pop("scripted", None)


async def migrate_conversations() -> list[str]:
    """Move every conversation set to an agent version that no longer exists onto a
    current profile (glm versions to v13_glm, the rest to v13_kimi).  Returns the moved
    conversation ids, oldest conversation first.  Called once at startup, before any
    message is taken."""

    def target(agent: str) -> str | None:
        if agent in _REGISTRY:
            return None
        return _GLM_PROFILE if "glm" in agent else DEFAULT_PROFILE

    moved = await conversations.reassign_agents(target)
    for move in moved:
        logger.info(
            "agent version %s is gone: %s moves to %s", move.old, move.conversation_id, move.new
        )
    return [move.conversation_id for move in moved]


# A profile: a LangGraph agent, a Claude Code profile or a Codex profile.
Profile = BaseAgent | ClaudeCodeProfile | CodexProfile

_REGISTRY: dict[str, Profile] = {
    "fake": FakeAgent(),
}


def list_agents() -> list[str]:
    """Return all registered agent names."""
    return list(_REGISTRY.keys())


def get_agent(name: str) -> Profile:
    """Return the profile for *name*.

    Raises:
        ValueError: if *name* is not in the registry.
    """
    if name not in _REGISTRY:
        registered = ", ".join(_REGISTRY)
        raise ValueError(f"Unknown agent '{name}'. Registered agents: {registered}")
    return _REGISTRY[name]


def configure_harnesses(checkpointer: BaseCheckpointSaver) -> None:
    """Give every agent version's harness the app's checkpointer.  Called once from
    aug/app.py's lifespan(), before any turn runs."""
    _harnesses.configure(checkpointer)


def get_harness(name: str) -> Harness:
    """Return the harness that runs agent version *name*.

    Raises:
        ValueError: if *name* is not in the registry.
    """
    return _harnesses.get(name)


def harnesses() -> list[Harness]:
    """Every agent version's harness, for the lifespan to enter."""
    return [_harnesses.get(name) for name in _REGISTRY]


def claude_code_harnesses() -> list[ClaudeCodeHarness]:
    """The Claude Code harnesses built so far: only these can hold warm processes.
    Builds none."""
    return _harnesses.claude_code_harnesses()


def codex_shared_runtime() -> CodexRuntime:
    """The one Codex app-server every Codex harness runs on, for the Codex login."""
    return _harnesses.shared_runtime


class _Harnesses:
    """One harness per agent version, built on first use.

    Keyed by the agent object too: configure_mcp_tools() rebuilds the profiles, and a
    LangGraph harness must never keep running the version it replaced.  A Claude Code or
    Codex harness is kept and given the new profile instead: it was entered into
    running() and holds warm processes or threads, which must never be orphaned.  For
    the same reason configure() drops only the LangGraph harnesses (they hold the old
    checkpointer).

    The shared Codex runtime survives configure() and profile rebuilds.
    """

    def __init__(self) -> None:
        self._checkpointer: BaseCheckpointSaver | None = None
        self._built: dict[str, tuple[Profile, Harness]] = {}
        self._shared_runtime: CodexRuntime | None = None

    @property
    def shared_runtime(self) -> CodexRuntime:
        if self._shared_runtime is None:
            self._shared_runtime = CodexRuntime()
        return self._shared_runtime

    def configure(self, checkpointer: BaseCheckpointSaver) -> None:
        self._checkpointer = checkpointer
        self._built = {
            name: built
            for name, built in self._built.items()
            if isinstance(built[1], ClaudeCodeHarness | CodexHarness)
        }

    def claude_code_harnesses(self) -> list[ClaudeCodeHarness]:
        return [h for _, h in self._built.values() if isinstance(h, ClaudeCodeHarness)]

    def get(self, name: str) -> Harness:
        agent = get_agent(name)
        built = self._built.get(name)
        if built is not None and built[0] is agent:
            return built[1]
        harness: Harness
        if isinstance(agent, ClaudeCodeProfile | CodexProfile) and built is not None:
            # The same harness takes the new profile: it was entered into running()
            # and holds warm processes or threads, which must never be orphaned.
            harness = built[1]
            assert isinstance(harness, ClaudeCodeHarness | CodexHarness)
            harness.profile = agent
        elif isinstance(agent, ClaudeCodeProfile):
            harness = ClaudeCodeHarness(agent)
        elif isinstance(agent, CodexProfile):
            harness = CodexHarness(agent, runtime=self.shared_runtime)
        elif self._checkpointer is None:
            raise RuntimeError("configure_harnesses() has not run yet")
        else:
            harness = LangGraphHarness(agent, self._checkpointer, models=_TIER_MODELS.get(name))
        self._built[name] = (agent, harness)
        return harness


_harnesses = _Harnesses()


def _build_profiles(mcp_tools: list[BaseTool]) -> dict[str, Profile]:
    # Dev only: the scenario stack runs its scripts on the real profiles too.
    dev_tools = SCRIPTED_TOOLS if get_settings().SCRIPTED_AGENT else []

    def kimi(reflexes: list[Reflex]) -> AugAgent:
        return AugAgent(
            model=_KIMI,
            tools=[
                *_TOOLS,
                *_MCP_MANAGEMENT_TOOLS,
                make_run_subagent_tool(_subagent_kimi.with_extra_tools(mcp_tools)),
                *mcp_tools,
                *dev_tools,
            ],
            temperature=0.0,
            recursion_limit=100,
            compaction_model=_KIMI,
            compaction_threshold=0.8,
            context_window=200_000,
            max_summary_tokens=2000,
            reflexes=reflexes,
        )

    def glm(reflexes: list[Reflex]) -> AugAgent:
        return AugAgent(
            model=_GLM,
            tools=[
                *_TOOLS,
                *_MCP_MANAGEMENT_TOOLS,
                make_run_subagent_tool(_subagent_glm.with_extra_tools(mcp_tools)),
                *mcp_tools,
                *dev_tools,
            ],
            temperature=0.0,
            recursion_limit=100,
            vision_description_model=_VISION_DESCRIPTION_MODEL,
            compaction_model=_GLM,
            compaction_threshold=0.8,
            context_window=200_000,
            max_summary_tokens=2000,
            reflexes=reflexes,
        )

    def claude_code(reflexes: list[Reflex]) -> ClaudeCodeProfile:
        return ClaudeCodeProfile(
            model=_CLAUDE_STRONG,
            effort="high",
            builtin_tools=_CLAUDE_BUILTIN_TOOLS,
            tools=[*_AGENT_CLI_TOOLS, *_MCP_MANAGEMENT_TOOLS, *mcp_tools, *dev_tools],
            always_loaded=_ALWAYS_LOADED,
            models={
                ModelTier.STRONG: _CLAUDE_STRONG,
                ModelTier.MEDIUM: _CLAUDE_MEDIUM,
                ModelTier.FAST: _CLAUDE_FAST,
            },
            reflexes=tuple(reflexes),
        )

    def codex(reflexes: list[Reflex]) -> CodexProfile:
        return CodexProfile(
            model=_CODEX_STRONG,
            effort="medium",
            tools=[*_AGENT_CLI_TOOLS, *_MCP_MANAGEMENT_TOOLS, *mcp_tools, *dev_tools],
            always_loaded=_ALWAYS_LOADED,
            models={
                ModelTier.STRONG: _CODEX_STRONG,
                ModelTier.MEDIUM: _CODEX_MEDIUM,
                ModelTier.FAST: _CODEX_FAST,
            },
            reflexes=tuple(reflexes),
        )

    return {
        "v13_kimi": kimi([]),
        "v13_glm": glm([]),
        "v14_claude_code": claude_code([]),
        "v14_codex": codex([]),
        "v15_kimi": kimi([_HA_REFLEX]),
        "v15_glm": glm([_HA_REFLEX]),
        "v15_claude_code": claude_code([_HA_REFLEX]),
        "v15_codex": codex([_HA_REFLEX]),
    }


# Seeds the profiles with no MCP tools until aug/app.py's lifespan() calls
# configure_mcp_tools() again with whatever MCPManager actually connected.
configure_mcp_tools([])
