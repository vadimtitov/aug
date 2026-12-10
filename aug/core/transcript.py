"""AUG's own append-only record of every turn, kept in the ``events`` table.

Written by ``Harness.run()`` whatever the harness, so the record looks the same on
every harness.  It is never fed back to the agent: compaction does not touch it, and
only search, the memory jobs and reflexes (for the last few messages) read it.

The record never costs a turn anything: a write or a read that fails, or that the
database does not answer within a few seconds, is logged and given up on.
"""

import asyncio
import logging
from pathlib import Path
from typing import Any

from aug.storage import events
from aug.storage.events import Event
from aug.utils.storage import file_sha256

# How long one write or read may hold a turn up (a pooled connection can be waited for
# without limit, and a hung database never answers).
_DATABASE_SECONDS = 3.0

logger = logging.getLogger(__name__)


class Transcript:
    """The transcript of one conversation."""

    def __init__(self, conversation_id: str) -> None:
        self.conversation_id = conversation_id

    async def append(self, kind: str, context_id: str, **fields: Any) -> None:
        """Append one record.  Never raises (but a cancelled turn stays cancelled) and
        never waits longer than ``_DATABASE_SECONDS``: a record that could not be
        written is logged and dropped, never the reason a turn fails or stalls."""
        try:
            async with asyncio.timeout(_DATABASE_SECONDS):
                await events.append(self.conversation_id, context_id, kind, fields)
        except Exception:  # TimeoutError included; CancelledError is not an Exception
            logger.warning(
                "transcript write failed conversation=%s kind=%s",
                self.conversation_id,
                kind,
                exc_info=True,
            )

    async def recent(self, context_id: str, n: int) -> list[Event]:
        """The last *n* messages of session *context_id*, oldest first: its
        ``turn_started`` and ``turn_ended`` records with text, from turns someone was
        there for (see ``events.recent_messages``).  [] when they can't be read within
        ``_DATABASE_SECONDS``."""
        try:
            async with asyncio.timeout(_DATABASE_SECONDS):
                return await events.recent_messages(self.conversation_id, context_id, n)
        except Exception:
            logger.warning(
                "transcript read failed conversation=%s", self.conversation_id, exc_info=True
            )
            return []


async def file_record(path: Path, media_type: str, filename: str) -> dict[str, Any]:
    """How a file appears in the transcript: never its bytes."""
    try:
        size, sha256 = await asyncio.to_thread(lambda: (path.stat().st_size, file_sha256(path)))
    except OSError:
        size, sha256 = None, None
    return {
        "path": str(path),
        "media_type": media_type,
        "filename": filename,
        "size": size,
        "sha256": sha256,
    }
