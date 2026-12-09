"""REST chat threads: which agent version each REST thread runs on (``threads``)."""

from dataclasses import dataclass
from datetime import datetime

import sqlalchemy as sa

from aug.storage import schema
from aug.storage.database import get_database
from aug.storage.timestamps import now, utc


@dataclass(frozen=True)
class Thread:
    """A REST thread and the agent version it is bound to."""

    thread_id: str
    agent_version: str
    created_at: datetime
    updated_at: datetime


async def create(thread_id: str, agent_version: str) -> Thread:
    """Record a new thread bound to ``agent_version``, created now."""
    async with get_database().session() as session, session.begin():
        stamp = await now(session)
        session.add(
            schema.Thread(
                thread_id=thread_id,
                agent_version=agent_version,
                created_at=stamp,
                updated_at=stamp,
            )
        )
    return Thread(
        thread_id=thread_id, agent_version=agent_version, created_at=stamp, updated_at=stamp
    )


async def get(thread_id: str) -> Thread | None:
    """The thread ``thread_id``, or ``None`` if there is none."""
    async with get_database().session() as session:
        row = await session.get(schema.Thread, thread_id)
        if row is None:
            return None
        return Thread(
            thread_id=row.thread_id,
            agent_version=row.agent_version,
            created_at=utc(row.created_at),
            updated_at=utc(row.updated_at),
        )


async def delete(thread_id: str) -> bool:
    """Delete the thread ``thread_id``. ``True`` if it existed, ``False`` if not."""
    table = schema.Thread
    async with get_database().session() as session, session.begin():
        result = await session.execute(
            sa.delete(table).where(table.thread_id == thread_id).returning(table.thread_id),
            execution_options={"synchronize_session": False},
        )
        return result.first() is not None
