"""Cross-chat delivery: what new_chat and send_to_chat do.  Delivering is a visible bot
message in the target chat, then an unattended turn there in the background; where
new_chat creates a chat is decided here, the same for every platform.  One
``CrossChat`` lives on ``app.state.cross_chat``."""

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING

from pydantic import BaseModel

from aug.core.dispatch import run_push_turn
from aug.core.harness import Address, TurnContext
from aug.core.prompts import (
    CHAT_RELAY_PROMPT,
    CHAT_RELAY_TURN_FAILED,
    CHAT_RELAY_UNATTENDED,
    CHAT_RELAY_VISIBLE,
    CHAT_SEND_CANNOT_POST,
    CHAT_SEND_CURRENT,
    CHAT_SEND_EMPTY_TEXT,
    CHAT_SEND_FAILED,
    CHAT_SEND_UNKNOWN,
    NEW_CHAT_EMPTY_TITLE,
    NEW_CHAT_FAILED,
    NEW_CHAT_NO_SPACE,
    NEW_CHAT_NOT_DELIVERED,
    NEW_CHAT_SEVERAL_SPACES,
)
from aug.core.registry import get_harness
from aug.core.run import run_registry
from aug.storage import conversations, events

if TYPE_CHECKING:
    from aug.api.interfaces.base import BaseInterface, ChatSpace

logger = logging.getLogger(__name__)

# How long shutdown waits for the cancelled relay turns to end.
_STOP_SECONDS = 3.0


class NewChat(BaseModel):
    """new_chat's answer.  error: the chat WAS created but text was not delivered."""

    chat_id: str
    url: str | None
    error: str | None = None


class SentToChat(BaseModel):
    """send_to_chat's answer.  queued: a turn was running in that chat; ours runs after."""

    chat_id: str
    url: str | None
    queued: bool


class CrossChat:
    """Creates chats and delivers text to them; holds the turns it started in the
    background until they finish."""

    def __init__(self, interfaces: dict[str, "BaseInterface"]) -> None:
        # The app's interface registry: interfaces register in it as they start.
        self._interfaces = interfaces
        self._turns: set[asyncio.Task[None]] = set()
        self._stopped = False

    async def send(self, turn: TurnContext, chat_id: str, text: str) -> SentToChat | str:
        """Deliver *text* from *turn*'s chat to the chat *chat_id*; an error text when it
        can't be (or when nobody is attending *turn*)."""
        source = turn.reply_to
        chat_id = chat_id.strip()
        if not turn.attended:
            return CHAT_RELAY_UNATTENDED
        if not text.strip():
            return CHAT_SEND_EMPTY_TEXT
        if chat_id == source.conversation_id:
            return CHAT_SEND_CURRENT.format(chat_id=chat_id)
        try:
            interface = await _interface_of(chat_id)
            if interface is None:
                return CHAT_SEND_UNKNOWN.format(chat_id=chat_id)
            iface = self._interfaces.get(interface)
            if iface is None or not iface.can_post:
                return CHAT_SEND_CANNOT_POST.format(chat_id=chat_id, interface=interface)
            queued = await self._deliver(source, iface, chat_id, text)
        except Exception as e:
            logger.warning("send_to_chat failed target=%s: %r", chat_id, e)
            return CHAT_SEND_FAILED.format(chat_id=chat_id, error=_error(e))
        url: str | None = None
        try:
            url = (await iface.conversation_info(chat_id)).link
        except Exception as e:
            logger.warning("send_to_chat: no link for chat=%s: %r", chat_id, e)
        return SentToChat(chat_id=chat_id, url=url, queued=queued)

    async def create(self, turn: TurnContext, title: str, text: str | None) -> NewChat | str:
        """Create a chat titled *title* next to *turn*'s chat and, with *text*, deliver it
        there; an error text when no chat was created."""
        source = turn.reply_to
        title = title.strip()
        if not turn.attended:
            return CHAT_RELAY_UNATTENDED
        if not title:
            return NEW_CHAT_EMPTY_TITLE
        iface = self._interfaces.get(source.interface)
        if iface is None:
            return NEW_CHAT_NO_SPACE
        try:
            space = await self._space(iface, source.conversation_id)
            if isinstance(space, str):
                return space
            chat_id = await iface.create_chat(space.id, title)
        except Exception as e:
            logger.warning("new_chat failed source=%s: %r", source.conversation_id, e)
            return NEW_CHAT_FAILED.format(error=_error(e))
        logger.info("new_chat created chat=%s space=%s", chat_id, space.id)
        url: str | None = None
        try:
            url = (await iface.conversation_info(chat_id)).link
        except Exception as e:
            logger.warning("new_chat: no link for chat=%s: %r", chat_id, e)
        if text is None or not text.strip():
            return NewChat(chat_id=chat_id, url=url)
        try:
            await self._deliver(source, iface, chat_id, text)
        except Exception as e:
            logger.warning("new_chat: text not delivered to chat=%s: %r", chat_id, e)
            return NewChat(
                chat_id=chat_id, url=url, error=NEW_CHAT_NOT_DELIVERED.format(error=_error(e))
            )
        return NewChat(chat_id=chat_id, url=url)

    async def stop(self) -> None:
        """Start no more turns; cancel those running or queued and wait (briefly) for
        them to end."""
        self._stopped = True
        tasks = set(self._turns)
        for task in tasks:
            task.cancel()
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=_STOP_SECONDS)
            if pending:
                logger.warning("cross-chat: %d relay turns did not end at shutdown", len(pending))

    async def _space(self, iface: "BaseInterface", conversation_id: str) -> "ChatSpace | str":
        """Where a chat created from *conversation_id* goes, or why nowhere."""
        spaces = await iface.chat_spaces(conversation_id)
        own = {conversation_id, iface.parent_conversation_id(conversation_id)}
        for space in spaces:
            if space.id in own and space.can_create:
                return space
        if not (await iface.conversation_info(conversation_id)).direct:
            return NEW_CHAT_NO_SPACE
        candidates = [space for space in spaces if space.private and space.can_create]
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            return NEW_CHAT_NO_SPACE
        listing = "\n".join(f"- {space.title or '(no title)'} ({space.id})" for space in candidates)
        return NEW_CHAT_SEVERAL_SPACES.format(spaces=listing)

    async def _deliver(
        self, source: Address, iface: "BaseInterface", chat_id: str, text: str
    ) -> bool:
        """Post *text* visibly in *chat_id*'s current thread, then start its agent's turn
        on it; whether a turn was running there (ours waits for it).  Raises when the
        post fails."""
        context_id = await iface.current_context_id(chat_id)
        queued = run_registry.run_lock(context_id).locked()  # before any other await
        source_title = await self._title(source)
        await iface.send_proactive(
            context_id, CHAT_RELAY_VISIBLE.format(source=source_title, text=text)
        )
        if self._stopped:
            logger.warning("cross-chat: shutting down, no turn started target=%s", chat_id)
            return queued
        prompt = CHAT_RELAY_PROMPT.format(
            source=source_title, chat_id=source.conversation_id, text=text
        )
        task = asyncio.create_task(self._run_turn(iface, chat_id, context_id, prompt, source_title))
        self._turns.add(task)
        task.add_done_callback(self._turns.discard)
        logger.info("cross-chat %s -> %s queued=%s", source.conversation_id, chat_id, queued)
        return queued

    async def _run_turn(
        self,
        iface: "BaseInterface",
        chat_id: str,
        context_id: str,
        prompt: str,
        source_title: str,
    ) -> None:
        """The target agent's turn on a delivered message; a failure is logged and the
        target chat told, never raised.  Not retried."""
        try:
            harness = get_harness(await iface.get_agent_version(context_id))
            await run_push_turn(
                iface, harness, context_id=context_id, run_context_id=context_id, message=prompt
            )
        except Exception:
            logger.exception("cross-chat turn failed target=%s context=%s", chat_id, context_id)
            with contextlib.suppress(Exception):
                await iface.send_proactive(
                    context_id, CHAT_RELAY_TURN_FAILED.format(source=source_title)
                )

    async def _title(self, source: Address) -> str:
        """The source chat's title, or its chat_id when it has none (or can't be read)."""
        try:
            info = await self._interfaces[source.interface].conversation_info(
                source.conversation_id
            )
        except Exception as e:
            logger.warning("no title for chat=%s: %r", source.conversation_id, e)
            return source.conversation_id
        return info.title or source.conversation_id


async def _interface_of(chat_id: str) -> str | None:
    """The interface of the chat *chat_id*: its ``conversations`` row's, else its newest
    ``turn_started`` event's; None when neither names one."""
    row = await conversations.get(chat_id)
    if row is not None:
        return row.interface
    started = next(iter(await events.conversation_batch(chat_id, ("turn_started",), 1)), None)
    return str(started.data["interface"]) if started and started.data.get("interface") else None


def _error(e: Exception) -> str:
    return f"{type(e).__name__}: {e}"
