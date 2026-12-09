"""Threads router — create, retrieve, and delete conversation threads.

Thread–agent binding:
    When a thread is created the chosen agent version is stored.  Every
    subsequent request on the same thread must use the same agent version —
    if they differ, HTTP 400 is returned.  This prevents subtle bugs where
    different agents share the same checkpoint state.
"""

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, status

from aug.api.schemas.threads import CreateThreadRequest, ThreadDetail, ThreadMetadata
from aug.api.security import require_api_key
from aug.core.registry import list_agents
from aug.storage import threads

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/threads",
    tags=["threads"],
    dependencies=[Depends(require_api_key)],
)


@router.post("", response_model=ThreadMetadata, status_code=status.HTTP_201_CREATED)
async def create_thread(body: CreateThreadRequest) -> ThreadMetadata:
    """Create a new thread bound to *body.agent*."""
    if body.agent not in list_agents():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown agent '{body.agent}'. Available: {list_agents()}",
        )

    thread = await threads.create(str(uuid.uuid4()), body.agent)
    logger.info("created thread=%s agent=%s", thread.thread_id, body.agent)
    return ThreadMetadata(
        context_id=thread.thread_id,
        agent_version=thread.agent_version,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
    )


@router.get("/{context_id}", response_model=ThreadDetail)
async def get_thread(context_id: str) -> ThreadDetail:
    """Return thread metadata and message history."""
    thread = await threads.get(context_id)
    if thread is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found.")

    return ThreadDetail(
        context_id=thread.thread_id,
        agent_version=thread.agent_version,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
        messages=[],  # TODO: hydrate from LangGraph checkpoint
    )


@router.delete("/{context_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread(context_id: str) -> None:
    """Delete a thread and its associated checkpoint data."""
    if not await threads.delete(context_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found.")
    logger.info("deleted thread=%s", context_id)
