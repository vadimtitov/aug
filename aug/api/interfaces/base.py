"""Base interface protocol and shared types for all AUG frontends.

Each frontend (Telegram, REST API, etc.) subclasses BaseInterface[ContextT] and implements:
  - receive_message: translate platform input into IncomingMessage
  - send_stream: consume the agent event stream and deliver progressively (optional)
  - send_message: deliver a complete response in one shot

The base class owns the full pipeline: preprocess → agent → deliver.
"""

from __future__ import annotations

import asyncio
import io
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Literal
from uuid import uuid4

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel

from aug.config import get_settings
from aug.core.harness import (
    Address,
    ApprovalDecision,
    ContextUsage,
    FilePart,
    Harness,
    HarnessError,
    HarnessEvent,
    Message,
    Sender,
    SessionStatus,
    TextDelta,
    TextPart,
    TurnContext,
    TurnEnded,
    error_text,
    pending_approvals,
)
from aug.core.prompts import (
    APPROVAL_PENDING_COMPACT_MESSAGE,
    CONTEXT_COMPACTS_AT_SUFFIX,
    CONTEXT_FULL_WARNING,
    HARNESS_STOPPED_MESSAGE,
    LOCATION_SHARE_TEMPLATE,
    LOCATION_SHARE_UNKNOWN_SENDER,
    VOICE_TRANSCRIPT_TEMPLATE,
)
from aug.core.registry import NEW_CONVERSATION_PROFILE, get_harness, harnesses
from aug.core.run import run_registry
from aug.storage import conversations, locations
from aug.storage.locations import Location
from aug.utils.logging import set_context_id, set_correlation_id
from aug.utils.storage import file_store

logger = logging.getLogger(__name__)

# How far towards full (or towards where it compacts itself) a context may get before
# the user is told; each level is announced once, on the way up.
CONTEXT_WARNING_LEVELS = (0.7, 0.9)


# ---------------------------------------------------------------------------
# Content types
# ---------------------------------------------------------------------------


class TextContent(BaseModel):
    text: str


class FileContent(BaseModel):
    """A file received from any interface, already in the workspace inbox.

    Attributes:
        path:       Where the file is stored (see ``store_file``).
        mime_type:  MIME type of the file (e.g. ``"image/jpeg"``).
        filename:   The name the user gave it, or one the interface made up.
        transcribe: If True, ``_preprocess`` adds a transcript of the audio next to it
                    (intended for voice notes, not music/general audio files).
    """

    path: str
    mime_type: str
    filename: str
    transcribe: bool = False

    async def read(self) -> bytes:
        """Read file bytes from disk.

        Raises:
            FileNotFoundError: if the file is not on disk.
        """
        return await asyncio.to_thread(Path(self.path).read_bytes)


class LocationContent(BaseModel):
    """A position shared from any interface.

    Attributes:
        live_period: Seconds the sharer granted for live updates, if this is a live
                     share.  None for a one-off pin, and for a live update that does
                     not restate the period.
        sent_at:     Unix time the message was sent, which is what ``live_period``
                     counts from.  An edit of a live share keeps the original send
                     date, so this anchors the expiry instead of letting each update
                     push it further out.
        reported_at: Unix time the platform stamped on this particular position (an
                     edit date, where there is one).  Orders updates against each
                     other so a late delivery cannot replace a newer position.
        sender_name: Display name of the person sharing, for the text the agent reads.
                     Without it two group members' positions are indistinguishable.

    Both timestamps are None on interfaces that do not supply them; the receipt time
    is used instead.
    """

    latitude: float
    longitude: float
    live_period: int | None = None
    sent_at: float | None = None
    reported_at: float | None = None
    sender_name: str | None = None


ContentPart = TextContent | FileContent | LocationContent


class ConversationInfo(BaseModel, frozen=True):
    """A conversation on its platform: its title, a link, direct (one-to-one with the bot)."""

    title: str | None
    link: str | None
    direct: bool


class ChatSpace(BaseModel, frozen=True):
    """A place on a platform where chats can be created (a Telegram forum group).

    id:         its conversation id.
    private:    only the user of the direct chat asked about and the bot are in it.
    can_create: the bot may create chats there.
    """

    id: str
    title: str | None
    private: bool
    can_create: bool


class IncomingMessage(BaseModel):
    """Incoming message after translation from platform-specific input."""

    parts: list[ContentPart]
    interface: Literal["telegram", "rest_api"]
    sender_id: str  # delivery target — the chat a reply goes back to
    context_id: str
    agent_version: str
    # Platform id of the person who sent this.  Distinct from sender_id, which addresses
    # a place: in a group chat many user_ids share one sender_id.
    user_id: str = ""
    # Platform ids of the messages this was translated from, in order (an album's every
    # message).  Strings, so the field stays platform-neutral; empty where there are none.
    message_ids: list[str] = []


async def store_file(
    data: bytes | bytearray, filename: str, mime_type: str, *, transcribe: bool = False
) -> FileContent:
    """Save a file the user sent to the workspace inbox (images normalised on the way)."""
    stored = await file_store.save_inbound(data, filename, mime_type)
    return FileContent(
        path=str(stored.path),
        mime_type=stored.media_type,
        filename=stored.filename,
        transcribe=transcribe,
    )


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------


class BaseInterface[ContextT](ABC):
    # Subclasses may override to buffer rapid-fire messages before starting a run.
    # 0.0 = disabled (start immediately).
    _debounce_window: float = 0.0
    # The interface's name ("telegram", "rest_api"), as in IncomingMessage.interface:
    # what its conversations are stored under.
    name: ClassVar[str]
    # Whether to tell the user in the chat when the context crosses a warning level.
    # An interface whose clients read the context themselves turns it off.
    _warns_context: bool = True
    # Whether send_proactive reaches the user: the interface can post into a chat on
    # its own, with nobody waiting on a request.
    can_post: ClassVar[bool] = False

    def __init__(self) -> None:
        self._debounce_buf: dict[str, list[tuple[IncomingMessage, Message]]] = {}
        self._debounce_tasks: dict[str, asyncio.Task[None]] = {}
        self._context_warned: dict[str, float] = {}  # context_id → last level announced

    @abstractmethod
    async def receive_message(self, context: ContextT) -> IncomingMessage | None:
        """Translate platform-specific input into a message.

        Return None to silently ignore the input (e.g. unauthorized sender).
        """

    @abstractmethod
    async def resolve_context(
        self,
        context_id: str,
        *,
        topic_name: str | None = None,
        chat_id: int | None = None,
    ) -> str:
        """Resolve a logical context_id to a concrete thread ID for this interface.

        Accepts:
          ``"default"``    — the interface's canonical default delivery target
                            (e.g. the DM chat for Telegram).
          ``"new"``        — create a new thread (e.g. a Telegram forum topic).
                            Requires ``chat_id`` for group-based interfaces and
                            accepts an optional ``topic_name``.
          any other value  — returned as-is (assumed to be a valid thread ID).

        Raises:
            ValueError: if the thread cannot be resolved (e.g. no default chat).
        """

    @abstractmethod
    def conversation_id(self, context_id: str) -> str:
        """Return the stable conversation key that *context_id* belongs to.

        Thread IDs may rotate — Telegram's /clear starts a new session and thus a
        new thread ID — but per-conversation settings must survive that.  The
        conversation key is the identity of the place the user is talking in
        (a DM, a forum topic, a REST thread), and must be unique across
        interfaces so keys from different frontends never collide.
        """

    @abstractmethod
    async def conversation_info(self, conversation_id: str) -> ConversationInfo:
        """Return the name, link and kind of the conversation *conversation_id* (a key
        from ``conversation_id``) on this interface's platform."""

    @abstractmethod
    async def send_proactive(self, context_id: str, text: str) -> None:
        """Send a plain-text message to *context_id* without an agent turn.

        Used for ``type="forward"`` pushes.  Must raise on failure.
        """

    @abstractmethod
    async def announcement_threads(self) -> list[str]:
        """Return the threads that should receive service-level announcements.

        An announcement belongs to the service rather than to a conversation — a
        startup notice, for example — so the core broadcasts it without naming a
        frontend.  Each interface answers for itself: none (no push channel at
        all), one, or one per owner.
        """

    @abstractmethod
    async def send_proactive_stream(
        self, context_id: str, stream: AsyncIterator[HarnessEvent]
    ) -> str:
        """Consume an agent event stream and deliver the final response to *context_id*.

        Only the accumulated final text and any tool output attachments are
        sent — intermediate streaming updates and tool call messages are
        suppressed.  Used for ``type="agent"`` pushes and scheduled tasks.

        Returns the text that reached the chat: only what the platform confirmed, ``""``
        for an interface that has no chat to send to.
        """

    async def send_stream(self, stream: AsyncIterator[HarnessEvent], context: ContextT) -> None:
        """Consume the agent event stream and deliver the response.

        An ApprovalRequested in the stream is a tool waiting: show the user the request
        and answer it with ``pending_approvals.resolve()`` when they decide.

        Default: collect the full response then call send_message.
        Override for platforms that support live streaming (e.g. Telegram).
        """
        full = await _collect(stream)
        await self.send_message(full, context)

    async def send_message(self, message: str, context: ContextT) -> None:
        """Deliver a complete response in one shot.

        Must be implemented if send_stream is not overridden.
        """
        raise NotImplementedError

    async def current_context_id(self, conversation_id: str) -> str:
        """The thread *conversation_id* talks in now (a reset may change it)."""
        raise NotImplementedError

    async def chat_spaces(self, conversation_id: str) -> list[ChatSpace]:
        """Where a chat created from *conversation_id* could go; default: nowhere."""
        return []

    async def create_chat(self, space_id: str, title: str) -> str:
        """Create a chat titled *title* in *space_id*; its conversation id."""
        raise NotImplementedError

    def parent_conversation_id(self, conversation_id: str) -> str | None:
        """Return the broader conversation *conversation_id* inherits settings from.

        Default: none — every conversation stands alone.  Telegram overrides this so a
        forum topic falls back to its group's selection until one is picked in the topic
        itself.  A conversation with neither selection runs on ``NEW_CONVERSATION_PROFILE``.
        """
        return None

    async def get_agent_version(self, context_id: str) -> str:
        """Return the agent version selected for *context_id*'s conversation.

        Falls back to the parent conversation when this one has no selection of its own,
        and to ``NEW_CONVERSATION_PROFILE`` when neither has one.
        """
        conversation = self.conversation_id(context_id)
        parent = self.parent_conversation_id(conversation)
        keys = [conversation] if parent is None else [conversation, parent]
        rows = await conversations.get_many(keys)
        for key in keys:
            row = rows.get(key)
            if row is not None and row.agent_version is not None:
                return row.agent_version
        return NEW_CONVERSATION_PROFILE

    async def session_prompt(self, context_id: str, interface: str) -> str | None:
        """The system prompt *context_id*'s session runs with (or will start with), or
        None when its agent version is not registered."""
        harness = _harness_for(await self.get_agent_version(context_id))
        return await harness.session_prompt(context_id, interface) if harness else None

    async def session_status(self, context_id: str) -> SessionStatus | None:
        """What the selected agent's harness knows about *context_id*'s session; None
        when no agent is selected."""
        harness = _harness_for(await self.get_agent_version(context_id))
        return await harness.session_status(context_id) if harness is not None else None

    async def set_agent_version(self, context_id: str, agent: str) -> None:
        """Select *agent* for *context_id*'s conversation, leaving other conversations alone."""
        await conversations.set_agent(self.conversation_id(context_id), self.name, agent)

    async def live_locations(self, context_id: str) -> dict[str, Location]:
        """Latest location per user for *context_id*'s conversation, keyed by user id.

        Includes users whose sharing period has already expired — callers decide what
        counts as stale via ``Location.is_live`` / ``age``.
        """
        return await locations.users(self.conversation_id(context_id))

    async def record_location(
        self, context_id: str, user_id: str, location: LocationContent
    ) -> bool:
        """Persist *location* as *user_id*'s latest position in *context_id*'s conversation.

        Called for every location that arrives, whoever sent it, so several people in
        one group are tracked side by side.  An update the platform timestamped before
        the one already stored is dropped: delivery reorders, and a stale position must
        not displace a fresh one.

        Returns False when the position was dropped as stale, so the caller can leave
        the agent out of it too — showing it coordinates that are known to be outdated
        is worse than saying nothing.  When the database fails (any error: a refused
        connection, a timeout, a StorageError) the position is not stored, but it is
        not known to be stale either: a warning is logged and True returned, so the
        user's message still reaches the agent.

        Like the reads that already precede it on every incoming message (the context
        id, the agent version), it waits for the database without a limit and holds no
        lock meanwhile: a stalled database stalls this message, as those reads would.
        """
        try:
            return await locations.record(
                self.conversation_id(context_id),
                user_id,
                location.latitude,
                location.longitude,
                reported_at=_from_unix(location.reported_at),
                sent_at=_from_unix(location.sent_at),
                live_period=location.live_period,
            )
        except Exception as e:  # never CancelledError: a BaseException
            logger.warning("location not stored for %s in %s: %r", user_id, context_id, e)
            return True

    async def claim_location_run(self, context_id: str) -> bool:
        """Reserve a location-triggered agent run for *context_id*'s conversation.

        Returns True and stamps the throttle if enough time has passed since the last
        such run, False if the update should be recorded but not woken on.  Applies
        whether or not a run is going: an injection wakes the agent as a new turn does.
        Atomic: of concurrent claims exactly one wins.  When the database fails (any
        error) a warning is logged and False returned: a missed wake is cheaper than one
        per update.  Holds no lock while it waits, like ``record_location``.
        """
        try:
            return await locations.claim_run(self.conversation_id(context_id), self.name)
        except Exception as e:  # never CancelledError: a BaseException
            logger.warning("location run not claimed for %s: %r", context_id, e)
            return False

    async def stamp_location_run(self, context_id: str) -> None:
        """Record that a location is starting an agent run now, throttle or no throttle.

        New turns stamp here, first shares included.  Injections are not stamped here;
        an edited live update was already stamped by its claim.  When the database fails
        (any error) a warning is logged and the run goes ahead unstamped.  Called after
        the routing lock is released, so a slow database never holds up routing.
        """
        try:
            await locations.stamp_run(self.conversation_id(context_id), self.name)
        except Exception as e:  # never CancelledError: a BaseException
            logger.warning("location run not stamped for %s: %r", context_id, e)

    async def location_throttle(self, context_id: str) -> int:
        """Minimum seconds between location-triggered agent runs in this conversation."""
        return await locations.throttle(self.conversation_id(context_id))

    async def set_location_throttle(self, context_id: str, seconds: int) -> None:
        """Set the minimum seconds between location-triggered runs in this conversation."""
        await locations.set_throttle(self.conversation_id(context_id), self.name, seconds)

    async def run(self, context: ContextT) -> None:
        """Receive one platform input and handle it."""
        incoming = await self.receive_message(context)
        if incoming is not None:
            await self.handle(incoming, context)

    async def handle(self, incoming: IncomingMessage, context: ContextT) -> None:
        """Route: inject into the turn in flight, or start a new one."""
        set_correlation_id(str(uuid4())[:8])

        # Record before preprocessing: the very first share must land in the state too,
        # not only the live updates that follow it, or a reader sees an empty gap.
        # Fall back to the sender when an interface has no per-user id, so locations
        # from different places cannot pile up under one empty key.
        located = False
        for part in incoming.parts:
            if isinstance(part, LocationContent):
                accepted = await self.record_location(
                    incoming.context_id, incoming.user_id or incoming.sender_id, part
                )
                located = located or accepted

        # Preprocess before the lock — may be slow (Whisper, geocoding).
        message = await _preprocess(incoming)

        fire_inline = False
        stamp = False
        async with run_registry.routing_lock(incoming.context_id):
            # A message typed while a tool waits for approval answers it: no.  The
            # message itself then joins the turn.  A live-location update is not a reply.
            if not all(isinstance(p, LocationContent) for p in incoming.parts):
                pending_approvals.deny_all(incoming.context_id, ApprovalDecision.REPLIED)
            # To the harness running the turn, even if /version picked another since.
            run = run_registry.get(incoming.context_id)
            if (
                run is not None
                and run.owner is not None
                and await run.owner.inject_user_message(message, incoming.context_id)
            ):
                self._routed()
                return

            # New turns stamp here, first shares included; injections returned above,
            # and edited live updates were already stamped by their claim.  Stamped
            # after the lock is released: the database may be slow.
            stamp = located

            # No turn in flight — buffer for the debounce window (or fire at once).
            self._debounce_buf.setdefault(incoming.context_id, []).append((incoming, message))
            task = self._debounce_tasks.get(incoming.context_id)
            if task is None or task.done():
                if self._debounce_window == 0:
                    fire_inline = True  # await _debounce_fire after releasing the lock
                else:
                    self._debounce_tasks[incoming.context_id] = asyncio.create_task(
                        self._debounce_fire(incoming.context_id, context)
                    )
            self._routed()

        if stamp:
            await self.stamp_location_run(incoming.context_id)
        if fire_inline:
            await self._debounce_fire(incoming.context_id, context)

    async def _debounce_fire(self, context_id: str, context: ContextT) -> None:
        """Wait out the debounce window, then start a single merged turn."""
        if self._debounce_window > 0:
            await asyncio.sleep(self._debounce_window)
        await self._before_turn(context_id)

        entries = self._debounce_buf.pop(context_id, [])
        self._debounce_tasks.pop(context_id, None)
        if not entries:
            return
        await self._converse(entries[0][0], _merge_messages([m for _, m in entries]), context)

    def _routed(self) -> None:
        """handle() has injected or buffered its input; what follows (the location
        stamp, an inline fire) is not part of receiving it.  Default: nothing."""
        return

    async def _before_turn(self, context_id: str) -> None:
        """Wait for anything that should join the next turn in *context_id* before it
        starts.  Messages that arrive meanwhile join the buffered ones.  Default: none."""
        return

    async def _converse(
        self, incoming: IncomingMessage, message: Message, context: ContextT
    ) -> None:
        """Run *message* as a turn, then a follow-up turn for anything injected too late."""
        set_context_id(incoming.context_id)
        harness = _harness_for(incoming.agent_version)
        if harness is None:
            await self.send_message(
                "No agent selected. Use /version to pick one before chatting.", context
            )
            return

        context_id = incoming.context_id
        turn = self._turn_context(incoming.interface, context_id, incoming.sender_id)
        async with run_registry.run_lock(context_id):
            ended = await self._deliver(harness, message, context_id, turn, context)
            follow_up = replace(turn, follow_up=True)
            while ended and ended.unconsumed and _may_follow_up(ended):
                # Arrived during the final streaming phase, or as the turn hit its
                # tool-round cap, with no pause left to take it: it gets a turn of its
                # own, straight away.
                logger.info("leftover_injection context=%s", context_id)
                leftover = _merge_messages(ended.unconsumed)
                ended = await self._deliver(harness, leftover, context_id, follow_up, context)

    async def _deliver(
        self,
        harness: Harness,
        message: Message,
        context_id: str,
        turn: TurnContext,
        context: ContextT,
    ) -> TurnEnded | None:
        """Stream one turn to the user, then report its error.

        The turn is started under the routing lock and held there until TurnStarted,
        so a message arriving in between is injected rather than queued behind it.
        Returns the TurnEnded, or None when delivering the stream itself failed.
        The caller holds the run lock.
        """
        async with run_registry.routing_lock(context_id):
            stream = harness.run(message, context_id, turn)
            first = await anext(stream)
        ended: TurnEnded | None = None

        async def events() -> AsyncIterator[HarnessEvent]:
            nonlocal ended
            yield first
            async for event in stream:
                if isinstance(event, TurnEnded):
                    ended = event
                yield event

        async with aclosing(stream):
            try:
                await self.send_stream(events(), context)
            except Exception as e:
                logger.exception("turn delivery failed: %s: %s", type(e).__name__, e)
                await self._send_quietly(error_text(HarnessError(kind="internal")), context)
                return None
        if ended is not None and ended.error is not None:
            await self._send_quietly(error_text(ended.error), context)
        elif ended is not None and ended.cancelled:
            await self._send_quietly(HARNESS_STOPPED_MESSAGE, context)
        if self._warns_context and ended is not None and ended.context is not None:
            await self._warn_context(context_id, ended.context, context)
        return ended

    async def _warn_context(self, context_id: str, usage: ContextUsage, context: ContextT) -> None:
        """Tell the user once the context crosses a warning level.  A level dropped
        below (after a compaction) is announced again when crossed again."""
        level = _context_level(usage)
        warned = self._context_warned.get(context_id, 0.0)
        self._context_warned[context_id] = level
        if level > warned:
            await self._send_quietly(_context_warning(usage), context)

    async def _send_quietly(self, text: str, context: ContextT) -> None:
        try:
            await self.send_message(text, context)
        except Exception:
            logger.warning("failed to deliver error message to user")

    def _turn_context(self, interface: str, context_id: str, chat_id: str) -> TurnContext:
        return TurnContext(
            reply_to=Address(
                interface=interface,
                conversation_id=self.conversation_id(context_id),
                chat_id=chat_id,
            ),
            attended=True,
        )

    async def stop_run(self, context_id: str) -> bool:
        """Stop the turn in flight for *context_id*.  Returns True if there was one.

        The harness that started the turn stops it, whichever agent is selected now: the
        turn may have been started with an explicit agent (REST) or before a /version
        switch.  A turn no AgentRun owns (one the agent CLI started by itself, a
        /compact) is stopped by whichever harness has it open.
        """
        run = run_registry.get(context_id)
        if run is not None and run.active and run.owner is not None:
            return await run.owner.cancel(context_id)
        for harness in harnesses():
            if await harness.cancel(context_id):
                return True
        return False

    async def _execute_compact(self, context_id: str, agent_version: str) -> bool:
        """Compact the message history for *context_id*, waiting for any turn in flight.

        Returns True if compaction ran, False if there was nothing to compact.
        Raises ValueError if the agent has no compaction_model configured, if a tool
        is waiting for approval (the turn holds the run lock until it is answered), or
        if the compaction was stopped; its message is what to tell the user.
        """
        if pending_approvals.for_context(context_id):
            raise ValueError(APPROVAL_PENDING_COMPACT_MESSAGE)
        harness = get_harness(agent_version)
        async with run_registry.run_lock(context_id):
            return await harness.compact(context_id)


# ---------------------------------------------------------------------------
# Private: pipeline internals
# ---------------------------------------------------------------------------


def _harness_for(agent_version: str) -> Harness | None:
    """The harness for *agent_version*, or None when no such version is registered."""
    try:
        return get_harness(agent_version)
    except ValueError:
        return None


def _context_level(usage: ContextUsage) -> float:
    limit = usage.compacts_at or usage.window
    if not limit:
        return 0.0
    full = usage.used / limit
    return max((level for level in CONTEXT_WARNING_LEVELS if full >= level), default=0.0)


def _context_warning(usage: ContextUsage) -> str:
    text = CONTEXT_FULL_WARNING.format(percent=usage.percent)
    if usage.compacts_at is not None and usage.window:
        text += CONTEXT_COMPACTS_AT_SUFFIX.format(
            percent=round(100 * usage.compacts_at / usage.window)
        )
    return text


def _merge_messages(messages: list[Message]) -> Message:
    """Merge messages that arrived together into one, keeping the first sender."""
    if len(messages) == 1:
        return messages[0]
    parts = [part for m in messages for part in m.parts]
    message_ids = [message_id for m in messages for message_id in m.message_ids]
    return Message(parts=parts, sender=messages[0].sender, message_ids=message_ids)


async def _collect(stream: AsyncIterator[HarnessEvent]) -> str:
    text = ""
    async for event in stream:
        match event:
            case TextDelta(text=delta, parent_id=None) if delta:
                text += delta
    return text


# ---------------------------------------------------------------------------
# Private: preprocessing utilities
# ---------------------------------------------------------------------------


def _from_unix(timestamp: float | None) -> datetime | None:
    """A platform's unix time as an aware UTC datetime; None (or 0) for none."""
    return datetime.fromtimestamp(timestamp, UTC) if timestamp else None


async def _preprocess(incoming: IncomingMessage) -> Message:
    """Turn what an interface received into the harness Message: files stay files,
    voice notes get their transcript next to them, locations become an address."""
    parts: list[TextPart | FilePart] = []
    for part in incoming.parts:
        if isinstance(part, TextContent):
            parts.append(TextPart(text=part.text))
        elif isinstance(part, FileContent):
            if part.transcribe:
                transcript = await _transcribe(await part.read(), part.mime_type)
                parts.append(TextPart(text=VOICE_TRANSCRIPT_TEMPLATE.format(transcript=transcript)))
            parts.append(
                FilePart(path=Path(part.path), media_type=part.mime_type, filename=part.filename)
            )
        elif isinstance(part, LocationContent):
            text = await _geocode(part.latitude, part.longitude, part.sender_name)
            parts.append(TextPart(text=text))
    return Message(
        parts=parts,
        sender=Sender(interface=incoming.interface, user_id=incoming.user_id),
        message_ids=list(incoming.message_ids),
    )


async def _transcribe(data: bytes, mime_type: str) -> str:
    settings = get_settings()
    client = AsyncOpenAI(api_key=settings.LLM_API_KEY, base_url=settings.LLM_BASE_URL)
    result = await client.audio.transcriptions.create(
        model="whisper-1",
        file=("audio.ogg", io.BytesIO(data), mime_type),
    )
    return result.text


async def _geocode(latitude: float, longitude: float, sender_name: str | None = None) -> str:
    async with httpx.AsyncClient() as client:
        response = await client.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": latitude, "lon": longitude, "format": "json"},
            headers={"User-Agent": "aug-assistant/1.0"},
            timeout=10.0,
        )
        response.raise_for_status()
        data = response.json()
    display = data.get("display_name", f"{latitude}, {longitude}")
    return LOCATION_SHARE_TEMPLATE.format(
        sender=sender_name or LOCATION_SHARE_UNKNOWN_SENDER,
        address=display,
        latitude=latitude,
        longitude=longitude,
    )


def _may_follow_up(ended: TurnEnded) -> bool:
    """Whether a message left over from *ended* gets a turn of its own.  A turn stopped
    at the tool-round cap still did not fail: what the user sent meanwhile is kept."""
    return ended.error is None or ended.error.kind == "step_limit"
