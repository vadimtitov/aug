"""MCP install-plan resolution — turns a search result into an immutable,
persisted plan an approval decision can bind to, and back into a saved config.

The moment an index first resolves to a real result, it's frozen (server identity,
pinned version, exactly which secret backs each credential) and persisted in the
database (``service_state`` ``mcp_install_plan:<thread_id>``) — before the user is
asked to approve it. A later
call for the same index looks the plan up again rather than re-deriving it, so a
concurrent search elsewhere never changes what the user approved. Every lookup
still revalidates each credential's ``bound`` status against hushed's current
secret list, so a plan built while a secret was missing doesn't say so forever
once the user adds it.
"""

import re
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from aug.core.prompts import (
    MCP_INSTALL_PLAN_CREDENTIAL_BOUND,
    MCP_INSTALL_PLAN_CREDENTIAL_MISSING,
    MCP_INSTALL_PLAN_CREDENTIALS_HEADER,
    MCP_INSTALL_PLAN_DEFAULT_LINE,
    MCP_INSTALL_PLAN_DEFAULTS_HEADER,
    MCP_INSTALL_PLAN_DESTINATION_HTTP,
    MCP_INSTALL_PLAN_DESTINATION_STDIO,
    MCP_INSTALL_PLAN_HEADER,
    MCP_INSTALL_PLAN_MISSING_FOOTER,
    MCP_INSTALL_PLAN_NO_CREDENTIALS,
)
from aug.storage import service_state
from aug.utils.file_settings import McpServerConfig
from aug.utils.hushed import list_secret_names
from aug.utils.mcp_registry import McpRegistryServer

# Turns a target input name (an env var or an HTTP header, e.g. "X-API-Key") into a
# valid hushed secret identifier — the two are never the same thing, since header
# names routinely contain characters hushed secret names can't.
_SECRET_NAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_]")
# Each conversation's plan is its own service_state item — at most one pending plan
# per conversation, since the agent fully pauses that thread while it awaits approval.
_PLAN_PREFIX = "mcp_install_plan:"


class McpCredentialBinding(BaseModel):
    """One requested credential input and how the plan proposes to satisfy it."""

    model_config = ConfigDict(extra="ignore")

    # The name the server actually reads at runtime — an env var name for
    # stdio, an HTTP header name for http. Never itself a hushed secret name.
    target_name: str
    # The hushed secret name this will be bound to, e.g. "SENTRY_BEARER_TOKEN".
    secret_name: str
    # Whether `secret_name` already existed in hushed at plan-build time.
    bound: bool


class McpInstallPlan(BaseModel):
    """An immutable, durable snapshot of one install decision — built once and
    persisted before the user is asked to approve it, so the install does exactly
    what was previewed. Validated on every read.
    """

    model_config = ConfigDict(extra="ignore")

    id: str
    thread_id: str
    search_index: int
    server_name: str  # registry name, e.g. "io.github.x/server-postgres"
    slug: str  # config name this will be saved under, e.g. "postgres"
    version: str
    transport: Literal["stdio", "http"]
    command: str = ""
    args: list[str] = []
    url: str = ""
    credentials: list[McpCredentialBinding] = []
    # Literal, non-secret env vars / headers the registry declared with a
    # concrete value or default — see McpRegistryServer.literal_inputs.
    literal_inputs: dict[str, str] = {}
    created_at: float = 0.0


async def get_or_build_plan(
    thread_id: str, index: int, snapshot: list[McpRegistryServer]
) -> McpInstallPlan | None:
    """Return the durable plan for *index* in *thread_id*, building one from
    *snapshot* if this is the first time it's been resolved. None if *index*
    is out of range and there's no persisted plan to fall back on.

    The lookup and the write are one atomic update of this conversation's plan
    alone (``list_secret_names`` is awaited before it, since nothing may be awaited
    inside it): concurrent calls for one conversation see each other's plan, and other
    conversations' plans are never touched.
    """
    known_secrets = await list_secret_names()

    def resolve(value: dict[str, Any] | None) -> dict[str, Any] | None:
        existing = McpInstallPlan.model_validate(value) if value is not None else None
        if existing is not None and existing.search_index == index:
            return _revalidate_plan(existing, known_secrets).model_dump()
        if not (1 <= index <= len(snapshot)):
            return None
        return build_plan(thread_id, index, snapshot[index - 1], known_secrets).model_dump()

    plan = await service_state.update(_PLAN_PREFIX + thread_id, resolve)
    return McpInstallPlan.model_validate(plan) if plan is not None else None


async def describe_plan(
    thread_id: str, index: int, snapshot: list[McpRegistryServer]
) -> tuple[str, str]:
    """Approval-preview text for installing result *index*: (slug, full plan)."""
    plan = await get_or_build_plan(thread_id, index, snapshot)
    if plan is None:
        return (f"#{index}", "install MCP server")
    return (plan.slug, _render_plan(plan))


async def clear_plan(thread_id: str) -> None:
    """Drop the persisted install plan for *thread_id*, if any."""
    await service_state.delete(_PLAN_PREFIX + thread_id)


def build_plan(
    thread_id: str, index: int, server: McpRegistryServer, known_secrets: set[str]
) -> McpInstallPlan:
    """Freeze one search result into an immutable install plan."""
    credentials = []
    for name in server.required_inputs:
        secret_name = secret_name_for(name)
        credentials.append(
            McpCredentialBinding(
                target_name=name, secret_name=secret_name, bound=secret_name in known_secrets
            )
        )
    return McpInstallPlan(
        id=uuid.uuid4().hex[:8],
        thread_id=thread_id,
        search_index=index,
        server_name=server.name,
        slug=server.slug,
        version=server.version,
        transport=server.transport,
        command=server.command,
        args=server.args,
        url=server.url,
        credentials=credentials,
        literal_inputs=server.literal_inputs,
        created_at=time.time(),
    )


def secret_name_for(target_name: str) -> str:
    """Sanitize an input name (env var or HTTP header) into a hushed secret identifier."""
    name = _SECRET_NAME_SANITIZE_RE.sub("_", target_name).upper()
    return f"_{name}" if not name or name[0].isdigit() else name


def plan_to_config(plan: McpInstallPlan, bindings: dict[str, str]) -> McpServerConfig:
    """Build the settings.json entry for an install plan."""
    if plan.transport == "stdio":
        return McpServerConfig(
            name=plan.slug,
            transport="stdio",
            command=plan.command,
            args=plan.args,
            env=bindings,
            env_static=plan.literal_inputs,
            enabled=True,
        )
    return McpServerConfig(
        name=plan.slug,
        transport="http",
        url=plan.url,
        headers=bindings,
        headers_static=plan.literal_inputs,
        enabled=True,
    )


def render_missing_secrets(plan: McpInstallPlan) -> str:
    """Install-plan preview plus a footer prompting for the still-missing secret(s)."""
    return "\n".join(
        [_render_plan(plan), MCP_INSTALL_PLAN_MISSING_FOOTER.format(index=plan.search_index)]
    )


def _revalidate_plan(plan: McpInstallPlan, known_secrets: set[str]) -> McpInstallPlan:
    refreshed_credentials = [
        c.model_copy(update={"bound": c.secret_name in known_secrets}) for c in plan.credentials
    ]
    if refreshed_credentials == plan.credentials:
        return plan
    return plan.model_copy(update={"credentials": refreshed_credentials})


def _render_plan(plan: McpInstallPlan) -> str:
    lines = [
        MCP_INSTALL_PLAN_HEADER.format(
            name=plan.server_name, version=plan.version, transport=plan.transport
        )
    ]
    if plan.transport == "stdio":
        lines.append(
            MCP_INSTALL_PLAN_DESTINATION_STDIO.format(
                command=plan.command, args=" ".join(plan.args)
            )
        )
    else:
        lines.append(MCP_INSTALL_PLAN_DESTINATION_HTTP.format(url=plan.url))

    if not plan.credentials:
        lines.append(MCP_INSTALL_PLAN_NO_CREDENTIALS)
    else:
        lines.append(MCP_INSTALL_PLAN_CREDENTIALS_HEADER)
        for c in plan.credentials:
            template = (
                MCP_INSTALL_PLAN_CREDENTIAL_BOUND
                if c.bound
                else MCP_INSTALL_PLAN_CREDENTIAL_MISSING
            )
            lines.append(template.format(target_name=c.target_name, secret_name=c.secret_name))

    if plan.literal_inputs:
        lines.append(MCP_INSTALL_PLAN_DEFAULTS_HEADER)
        for target_name, value in plan.literal_inputs.items():
            lines.append(MCP_INSTALL_PLAN_DEFAULT_LINE.format(target_name=target_name, value=value))
    return "\n".join(lines)
