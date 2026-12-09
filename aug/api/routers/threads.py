"""Threads router — create, retrieve, and delete REST conversation threads.

A thread is a REST conversation (``conversations`` row ``rest-<context_id>``).

Thread–agent binding:
    When a thread is created the chosen agent version is stored as the thread's
    selection: a /chat/* request on the thread that names no agent runs on it.
"""

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, status

from aug.api.interfaces.rest import RestApiInterface
from aug.api.schemas.threads import CreateThreadRequest, ThreadDetail, ThreadMetadata
from aug.api.security import require_api_key
from aug.core.registry import NEW_CONVERSATION_PROFILE, list_agents
from aug.storage import conversations

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/threads",
    tags=["threads"],
    dependencies=[Depends(require_api_key)],
)

_REST = RestApiInterface()


@router.post("", response_model=ThreadMetadata, status_code=status.HTTP_201_CREATED)
async def create_thread(body: CreateThreadRequest) -> ThreadMetadata:
    """Create a new thread bound to *body.agent*."""
    if body.agent not in list_agents():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown agent '{body.agent}'. Available: {list_agents()}",
        )

    context_id = str(uuid.uuid4())
    thread = await conversations.create(_REST.conversation_id(context_id), _REST.name, body.agent)
    logger.info("created thread=%s agent=%s", context_id, body.agent)
    return ThreadMetadata(
        context_id=context_id,
        agent_version=body.agent,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
    )


@router.get("/{context_id}", response_model=ThreadDetail)
async def get_thread(context_id: str) -> ThreadDetail:
    """Return thread metadata and message history."""
    thread = await conversations.get(_REST.conversation_id(context_id))
    if thread is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found.")

    return ThreadDetail(
        context_id=context_id,
        # A thread always has one; never None but for a hand-edited row.
        agent_version=thread.agent_version or NEW_CONVERSATION_PROFILE,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
        messages=[],  # TODO: hydrate from LangGraph checkpoint
    )


@router.delete("/{context_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread(context_id: str) -> None:
    """Delete a thread and its associated checkpoint data."""
    if not await conversations.delete(_REST.conversation_id(context_id)):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found.")
    logger.info("deleted thread=%s", context_id)
