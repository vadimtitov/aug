"""The Harness base class: one agent turn in, a stream of events out.

Every harness implements every abstract method; Python refuses to instantiate one that
doesn't, so a gap fails at boot rather than mid-conversation.
"""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
from typing import Any

from aug.core.harness.types import (
    Address,
    ApprovalRequested,
    ApprovalResolved,
    ContextAuthor,
    ContextUsage,
    FileEmitted,
    FilePart,
    HarnessError,
    HarnessEvent,
    Message,
    ModelTier,
    Sender,
    SessionStatus,
    StatusUpdate,
    TextDelta,
    TextPart,
    ToolEnded,
    ToolStarted,
    TurnContext,
    TurnEnded,
    TurnStarted,
    UnsolicitedSink,
)
from aug.core.prompts import (
    HARNESS_BACKGROUND_TURN,
    HARNESS_ERROR_MESSAGES,
    HARNESS_LOGIN_MESSAGES,
    HARNESS_RETRY_AT_SUFFIX,
    PENDING_CONTEXT_AGENT,
    PENDING_CONTEXT_DROPPED,
    PENDING_CONTEXT_EXTERNAL,
    REFLEX_NOTE,
)
from aug.core.reflexes import Exchange, Reflex, ReflexOutput, run_reflexes
from aug.core.run import AgentRun, run_registry
from aug.core.transcript import Transcript, file_record
from aug.storage import pending_context
from aug.utils.bounded import bounded

logger = logging.getLogger(__name__)

# How long a turn waits to read or clear its queued context, and an isolated push to
# queue its record, before going on without.
PENDING_CONTEXT_DB_TIMEOUT_SECONDS = 5

# How long reading the context after a turn may hold the turn's end back.
CONTEXT_AFTER_TURN_SECONDS = 10
# Earlier messages a reflex is shown, for follow-ups like "now turn it off".
REFLEX_HISTORY = 4


class Harness(ABC):
    """Runs agent turns, keyed by context_id (a chat's current session).

    The caller makes sure two turns never share a context_id at once by holding
    ``run_registry.run_lock(context_id)`` for the whole turn.
    """

    # Where turns the agent starts by itself go: set by running() in a harness whose
    # agent starts them.
    _sink: UnsolicitedSink | None = None

    async def run(
        self, message: Message, context_id: str, turn: TurnContext
    ) -> AsyncIterator[HarnessEvent]:
        """One agent turn.  Never raises.

        The first event is TurnStarted, yielded once the turn can take
        inject_user_message(); the last is always TurnEnded, carrying any error and how
        full the context now is.
        The turn is logged and written to AUG's transcript here, so every harness
        records it the same way.  A tool whose approval was not granted ends with
        ``ToolEnded(error=True)``.

        The profile's reflexes run first, on a turn someone is there for (not a push,
        a job or a follow-up of leftover messages): what they did is added to the
        message the harness's agent sees, and their display text follows TurnStarted.

        The context queued for *context_id* (inject_context) goes before the message's
        own parts in the message the agent sees, never in the transcript; it is deleted
        once the turn ends without an error, and shown again by the next turn otherwise.
        """
        transcript = Transcript(turn.reply_to.conversation_id)
        reflexed = await self._run_reflexes(message, context_id, turn, transcript)
        queued = await _queued_context(context_id)
        seen = message
        if queued.entries:
            seen = replace(seen, parts=[TextPart(text=_render_queued(queued)), *seen.parts])
        if reflexed:
            notes = [TextPart(text=REFLEX_NOTE.format(note=r.note)) for r in reflexed]
            seen = replace(seen, parts=[*seen.parts, *notes])
        async for event in self._turn(
            message, context_id, turn, self._run(seen, context_id, turn), reflexed=reflexed
        ):
            if isinstance(event, TurnEnded) and event.error is None and queued.ids:
                # Before TurnEnded is yielded: the caller may stop reading at it.
                await _forget_queued(context_id, queued)
            yield event

    @property
    def reflexes(self) -> Sequence[Reflex]:
        """Run on each message before the turn (see run()).  Default: none."""
        return ()

    @abstractmethod
    def _run(
        self, message: Message, context_id: str, turn: TurnContext
    ) -> AsyncIterator[HarnessEvent]:
        """The harness's own turn.  May raise; may end with its own TurnEnded."""

    async def inject_user_message(self, message: Message, context_id: str) -> bool:
        """Add the user's *message* to the turn in flight in *context_id*.  False if
        nothing is running (or the turn does not accept injection); the caller then
        starts a new turn.  Once it joined, the transcript records it (``injected``) in
        the turn's conversation."""
        run = self._active_run(context_id)
        fields = await _message_fields(message)
        # Benign races, accepted: _inject_user_message() awaits delivery, so the turn may
        # end meanwhile and this record land after its turn_ended; and a cancellation
        # while it waits may lose the record of a message that did join.
        if not await self._inject_user_message(message, context_id):
            return False
        if run is not None and run.conversation_id:
            Transcript(run.conversation_id).append("injected", context_id, **fields)
        return True

    @abstractmethod
    async def _inject_user_message(self, message: Message, context_id: str) -> bool:
        """The harness's own inject_user_message(): add *message* to the turn in
        flight.  False if nothing is running."""

    async def inject_context(self, text: str, context_id: str, *, author: ContextAuthor) -> None:
        """Queue *text* for *context_id*: it starts no turn; the model sees it at the
        start of the next turn that runs in *context_id* (whoever starts it), inside
        that turn's user-role message, labelled by *author*.  Raises only if storage
        fails."""
        await pending_context.add(context_id, author, text)

    @abstractmethod
    async def cancel(self, context_id: str) -> bool:
        """Stop the turn and its running tool; it ends with TurnEnded(cancelled=True).
        False if this harness has nothing running there (another harness may)."""

    @abstractmethod
    async def compact(self, context_id: str) -> bool:
        """Summarise the session's history.  False if there was nothing to compact.
        Raises ValueError with what to tell the user when the compaction was stopped
        (/stop, or a time limit).  The caller holds the run lock."""

    @abstractmethod
    async def session_prompt(self, context_id: str, interface: str) -> str:
        """The system prompt the session runs with, or the one it will start with if it
        has not started yet."""

    @abstractmethod
    async def session_status(self, context_id: str) -> SessionStatus:
        """What the harness knows about the session: its model, how full its context is,
        the plan's usage limits, background work.  Never starts a session."""

    @abstractmethod
    async def oneshot(
        self, prompt: str, tier: ModelTier = ModelTier.STRONG, *, system: str = ""
    ) -> str:
        """A plain model call: no tools, no history.  Returns the text.  Used by jobs.

        *tier* picks the harness's model for the call; callers never name a model."""

    @asynccontextmanager
    async def running(self, on_unsolicited: UnsolicitedSink) -> AsyncIterator[None]:
        """The harness's whole life, entered once from the FastAPI lifespan.

        Default: nothing to start or stop.
        """
        yield

    async def _context_after_turn(self, context_id: str) -> ContextUsage | None:
        """The session's context once a turn whose TurnEnded didn't carry it is over.
        Default: session_status's.  Bounded by CONTEXT_AFTER_TURN_SECONDS."""
        return (await self.session_status(context_id)).context

    async def _safe_context(self, context_id: str) -> ContextUsage | None:
        """_context_after_turn, never failing or stalling the turn: None instead."""
        try:
            return await asyncio.wait_for(
                self._context_after_turn(context_id), CONTEXT_AFTER_TURN_SECONDS
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # TimeoutError included
            logger.warning("context after turn failed context=%s: %r", context_id, e)
            return None

    async def _run_reflexes(
        self, message: Message, context_id: str, turn: TurnContext, transcript: Transcript
    ) -> list[ReflexOutput]:
        if not self.reflexes or not turn.attended or turn.follow_up or not message.text:
            return []
        records = await transcript.recent(context_id, REFLEX_HISTORY)
        history = [
            Exchange(role="assistant" if r.kind == "turn_ended" else "user", text=r.data["text"])
            for r in records
        ]
        return await run_reflexes(self.reflexes, message.text, history)

    def _open_turn(self, context_id: str, turn: TurnContext) -> None:  # noqa: B027 — optional hook
        """Called before TurnStarted, once the turn's AgentRun is registered: from here
        on inject_user_message() must reach this turn.  Not called for an unsolicited turn."""

    def _close_turn(self, context_id: str) -> None:  # noqa: B027 — optional hook
        """Called once the turn is over, however it ended, before its AgentRun goes."""

    def _reply_to(self, context_id: str) -> Address | None:
        """Where the chat *context_id* replies now, for a turn the agent started by
        itself; None when the harness has no such chat open.  Default: None."""
        return None

    async def _deliver_unsolicited(
        self, context_id: str, events: AsyncIterator[HarnessEvent]
    ) -> None:
        """Deliver a turn the agent started by itself through ``_sink``, to where the
        chat replies (``_reply_to``) once it has begun, logged like any other.  One that
        ended before anything happened (a user's turn took it over) is not sent."""
        first = await anext(events)
        if isinstance(first, TurnEnded):
            return
        events = _prepend(first, events)
        address = self._reply_to(context_id)
        sink = self._sink
        if address is None or sink is None:
            async for _ in events:
                pass
            logger.warning("self-started turn dropped context=%s: nowhere to send it", context_id)
            return
        message = Message(
            parts=[TextPart(text=HARNESS_BACKGROUND_TURN)],
            sender=Sender(interface=address.interface, user_id=""),
        )
        turn = TurnContext(reply_to=address, attended=False)
        await sink(
            address, context_id, self._turn(message, context_id, turn, events, unsolicited=True)
        )

    def _active_run(self, context_id: str) -> AgentRun | None:
        """The AgentRun of this harness's turn in flight for *context_id*, if any: the
        registry holds every harness's turns, and one never acts on another's."""
        run = run_registry.get(context_id)
        return run if run is not None and run.active and run.owner is self else None

    async def _turn(
        self,
        message: Message,
        context_id: str,
        turn: TurnContext,
        inner: AsyncIterator[HarnessEvent],
        *,
        reflexed: Sequence[ReflexOutput] = (),
        unsolicited: bool = False,
    ) -> AsyncIterator[HarnessEvent]:
        """Wrap a harness's own event stream in the run() contract.  *reflexed*: what
        the reflexes did before the turn, shown and recorded once it starts.

        The turn registers an AgentRun for its context (what /stop and
        inject_user_message() find), unless *unsolicited*: a turn the agent started by
        itself, which nobody asked for and nobody can inject into."""
        transcript = Transcript(turn.reply_to.conversation_id)
        started = time.monotonic()
        tool_started: dict[str, float] = {}
        not_granted: set[str] = set()  # tool ids whose approval was not granted
        text = ""
        ended: TurnEnded | None = None
        run = None if unsolicited else _register_run(context_id, turn, self)
        try:
            if run is not None:
                self._open_turn(context_id, turn)
            logger.info(
                "turn_start context=%s interface=%s attended=%s",
                context_id,
                turn.reply_to.interface,
                turn.attended,
            )
            # Queued before TurnStarted: from there on a message may be injected, and
            # its record comes after the turn's.
            transcript.append(
                "turn_started",
                context_id,
                interface=turn.reply_to.interface,
                attended=turn.attended,
                follow_up=turn.follow_up,
                **await _message_fields(message),
            )
            yield TurnStarted(context_id=context_id)
            if reflexed:
                transcript.append("reflexed", context_id, notes=[r.note for r in reflexed])
            for r in reflexed:
                if r.display:
                    yield StatusUpdate(text=r.display)
            try:
                async with aclosing(inner) as events:
                    async for event in events:
                        match event:
                            case TurnEnded():
                                ended = event
                                break
                            case TextDelta(text=delta, parent_id=None):
                                text += delta
                            case ToolStarted(id=tool_id, name=name, args=args):
                                tool_started[tool_id] = time.monotonic()
                                logger.info("tool_start tool=%s args=%.120r", name, args)
                                transcript.append("tool_started", context_id, tool=name, args=args)
                            case ApprovalRequested(request=request):
                                transcript.append(
                                    "approval_requested",
                                    context_id,
                                    tool=request.tool_name,
                                    operation=request.description,
                                )
                            case ApprovalResolved(decision=decision, parent_id=parent_id):
                                if not decision.approved and parent_id is not None:
                                    not_granted.add(parent_id)
                                transcript.append(
                                    "approval_resolved", context_id, decision=decision.value
                                )
                            case FileEmitted(path=path, media_type=media_type, filename=name):
                                transcript.append(
                                    "file_sent",
                                    context_id,
                                    **await file_record(path, media_type, name),
                                )
                            case ToolEnded(id=tool_id, name=name) if tool_id in not_granted:
                                event = replace(event, error=True)
                                _log_tool_end(name, True, tool_started.pop(tool_id, None))
                            case ToolEnded(id=tool_id, name=name, error=error):
                                _log_tool_end(name, error, tool_started.pop(tool_id, None))
                        yield event
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.exception("turn crashed context=%s: %s: %s", context_id, type(e).__name__, e)
                ended = TurnEnded(error=HarnessError(kind="internal"))

            ended = ended or TurnEnded()
            if ended.context is None:
                ended = replace(ended, context=await self._safe_context(context_id))
            transcript.append(
                "turn_ended",
                context_id,
                text=text,
                error=ended.error.kind if ended.error else None,
                cancelled=ended.cancelled,
                unconsumed=len(ended.unconsumed),
            )
            logger.info(
                "turn_end context=%s duration=%.2fs error=%s cancelled=%s",
                context_id,
                time.monotonic() - started,
                ended.error.kind if ended.error else None,
                ended.cancelled,
            )
            yield ended
        finally:
            if run is not None:
                try:
                    self._close_turn(context_id)
                finally:
                    _release_run(context_id, run)


def error_text(error: HarnessError) -> str:
    """What the user is told about *error*."""
    text = HARNESS_ERROR_MESSAGES[error.kind]
    if error.kind == "login":
        text = HARNESS_LOGIN_MESSAGES.get(error.login_with or "", text)
    if error.retry_at is not None:
        text += HARNESS_RETRY_AT_SUFFIX.format(time=error.retry_at.strftime("%H:%M"))
    return text


async def _prepend(
    first: HarnessEvent, rest: AsyncIterator[HarnessEvent]
) -> AsyncIterator[HarnessEvent]:
    yield first
    async for event in rest:
        yield event


async def _queued_context(context_id: str) -> pending_context.Pending:
    """The context queued for *context_id*; none if it can't be read (logged)."""
    try:
        return await bounded(
            pending_context.pending(context_id),
            PENDING_CONTEXT_DB_TIMEOUT_SECONDS,
            f"reading queued context context={context_id}",
        )
    except Exception as e:  # TimeoutError too
        logger.warning("queued context unreadable context=%s: %r", context_id, e)
        return pending_context.Pending(entries=[], dropped_ids=[])


async def _forget_queued(context_id: str, queued: pending_context.Pending) -> None:
    """Delete the rows *queued* came from (shown and dropped); a failure is logged and
    they stay."""
    try:
        await bounded(
            pending_context.delete(context_id, queued.ids),
            PENDING_CONTEXT_DB_TIMEOUT_SECONDS,
            f"deleting queued context context={context_id}",
        )
    except Exception as e:  # TimeoutError too
        logger.warning("queued context not deleted context=%s: %r", context_id, e)


def _render_queued(queued: pending_context.Pending) -> str:
    """The block a turn's message starts with: each entry labelled by its author."""
    dropped = len(queued.dropped_ids)
    blocks = [PENDING_CONTEXT_DROPPED.format(count=dropped)] if dropped else []
    for entry in queued.entries:
        template = PENDING_CONTEXT_AGENT if entry.author == "agent" else PENDING_CONTEXT_EXTERNAL
        time = entry.created_at.strftime("%Y-%m-%d %H:%M UTC")
        blocks.append(template.format(time=time, text=entry.text))
    return "\n\n".join(blocks)


def _log_tool_end(name: str, error: bool, started: float | None) -> None:
    elapsed = time.monotonic() - started if started is not None else 0.0
    if error:
        logger.warning("tool_end tool=%s duration=%.2fs error=True", name, elapsed)
    else:
        logger.info("tool_end tool=%s duration=%.2fs", name, elapsed)


async def _message_fields(message: Message) -> dict[str, Any]:
    """What the transcript records of a user's message (``turn_started``,
    ``injected``): who sent it, its text, its platform ids, its files (never their
    bytes)."""
    return {
        "user_id": message.sender.user_id,
        "text": message.text,
        "message_ids": message.message_ids,
        "files": [
            await file_record(p.path, p.media_type, p.filename)
            for p in message.parts
            if isinstance(p, FilePart)
        ],
    }


def _register_run(context_id: str, turn: TurnContext, owner: Harness) -> AgentRun:
    existing = run_registry.get(context_id)
    if existing is not None and existing.active:
        existing.request_stop()  # the run lock should rule this out; never leave two
    run = AgentRun(
        accepts_injection=turn.attended,
        owner=owner,
        conversation_id=turn.reply_to.conversation_id,
    )
    run_registry.set(context_id, run)
    return run


def _release_run(context_id: str, run: AgentRun) -> None:
    run.active = False
    if run_registry.get(context_id) is run:  # never drop a turn this one didn't open
        run_registry.pop(context_id)
