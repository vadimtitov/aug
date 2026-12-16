"""Webhook endpoint for external systems to push messages to the agent.

POST /hooks/push

Supports four delivery types:

  type="forward"
      The message is relayed to the target thread as plain text — no agent
      processing.  Returns 200 when delivery is confirmed.

  type="inject"
      The message is shown in the chat and added to the chat's context; the agent
      sees it on its next turn; no reply.  Returns 200 when delivery is confirmed.

  type="agent"
      An agent run is launched in a background task with a constrained
      recursion limit.  Returns 202 immediately; the result is delivered to
      the target thread when the run completes.

  type="agent_isolated"
      As "agent", but the run has a throwaway session of its own (no history
      shared); what it sent is then added to the chat's context.

Authentication: standard X-API-Key / Bearer JWT (same as all other routes).

Thread routing:
  context_id="default" → each interface resolves its own default target
                         (Telegram: the DM with the bot).
  context_id="new"      → create a new thread (Telegram: forum topic).
                         Requires chat_id and optional topic_name in payload.
  context_id="tg-…"     → deliver to that specific thread.
"""

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import AliasChoices, BaseModel, Field

from aug.api.security import require_api_key
from aug.core.dispatch import InterfaceName, fire_push

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/hooks", tags=["hooks"])


class PushRequest(BaseModel):
    """Payload for POST /hooks/push."""

    interface: InterfaceName
    """Interface name, e.g. ``"telegram"``."""

    context_id: str = Field(
        default="default", validation_alias=AliasChoices("context_id", "thread_id")
    )
    """Target chat.  ``"default"`` resolves per-interface, ``"new"`` creates a thread.
    ``thread_id`` is still accepted, for callers written before the rename."""

    message: str
    """Text to forward or use as the agent prompt."""

    type: Literal["forward", "agent", "agent_isolated", "inject"] = "forward"
    """Delivery mode.
    ``"forward"``        — relay message as-is, no agent run.
    ``"agent"``          — agent run in the thread's existing history.
    ``"agent_isolated"`` — agent run in a throwaway session (no history shared).
    ``"inject"``         — shown in the chat and added to the chat's context; the
                           agent sees it on its next turn; no reply.
    """

    topic_name: str | None = None
    """Topic name when ``context_id="new"`` and the interface supports topic creation."""

    chat_id: int | None = None
    """Group chat ID when ``context_id="new"`` (required for Telegram forum topics)."""


@router.post("/push", status_code=200)
async def push(
    payload: PushRequest,
    request: Request,
    _: None = Depends(require_api_key),
):
    """Deliver a message to a target thread via the specified interface.

    Returns 200 for ``type="forward"`` and ``"inject"`` (synchronous delivery) and 202
    for ``type="agent"`` and ``"agent_isolated"`` (async, fire-and-forget).
    """
    interfaces = getattr(request.app.state, "interfaces", {})
    if payload.interface not in interfaces:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Interface '{payload.interface}' is not registered or not running.",
        )

    if payload.type in ("forward", "inject"):
        await fire_push(
            request.app,
            interface=payload.interface,
            context_id=payload.context_id,
            message=payload.message,
            push_type=payload.type,
            topic_name=payload.topic_name,
            chat_id=payload.chat_id,
        )
        return {"status": "delivered"}

    # type == "agent" or "agent_isolated" — fire and forget
    asyncio.create_task(  # noqa: RUF006 — intentional fire-and-forget
        _guarded_push(request.app, payload),
        name=f"push-agent-{payload.interface}",
    )
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"status": "queued"})


async def _guarded_push(app, payload: PushRequest) -> None:
    """Fire fire_push and log any exception rather than silently dropping it."""
    try:
        await fire_push(
            app,
            interface=payload.interface,
            context_id=payload.context_id,
            message=payload.message,
            push_type=payload.type,
            topic_name=payload.topic_name,
            chat_id=payload.chat_id,
        )
    except Exception:
        logger.exception(
            "push-agent failed interface=%s context_id=%s",
            payload.interface,
            payload.context_id,
        )
