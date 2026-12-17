"""Telegram bot — polling mode.

Telegram is treated as just another frontend via TelegramInterface(BaseInterface[Update]).

Polling runs as a background task started during FastAPI lifespan — no public
URL or webhook registration needed. If TELEGRAM_BOT_TOKEN is not set the bot
is silently disabled.

Supported input types: text, voice (transcribed), audio, photos and albums, video, video
notes, animations, stickers, documents, location.
"""

import asyncio
import contextlib
import io
import logging
import re
import subprocess
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import timedelta
from html.parser import HTMLParser
from typing import Any

import markdown as md
from telegram import (
    ChatMember,
    ChatMemberAdministrator,
    ChatMemberOwner,
    ChatMemberRestricted,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    LinkPreviewOptions,
    Message,
    MessageOriginChannel,
    MessageOriginChat,
    MessageOriginHiddenUser,
    MessageOriginUser,
    Update,
)
from telegram.constants import ChatAction, ChatMemberStatus, ForumTopicLimit, MessageLimit
from telegram.error import BadRequest, NetworkError, RetryAfter, TimedOut
from telegram.ext import (
    Application,
    ApplicationHandlerStop,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    ConversationHandler,
    MessageHandler,
    TypeHandler,
    filters,
)
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception_type,
    retry_if_not_exception_type,
    stop_after_attempt,
)

from aug.api.interfaces.base import (
    BaseInterface,
    ChatSpace,
    ContentPart,
    ConversationInfo,
    IncomingMessage,
    LocationContent,
    TextContent,
    store_file,
)
from aug.api.interfaces.telegram.claude_login import _ClaudeLoginMixin
from aug.api.interfaces.telegram.codex_login import _CodexLoginMixin
from aug.api.interfaces.telegram.ssh import _SshMixin
from aug.api.interfaces.telegram.status import _StatusMixin
from aug.api.interfaces.telegram.utils import (
    chat_conversation_id,
    escape,
    get_context_id,
    get_conversation_id,
    get_parent_conversation_id,
    is_allowed,
    parse_chat_conversation,
    parse_topic_conversation,
    restricted,
)
from aug.config import get_settings
from aug.core.harness import (
    ApprovalDecision,
    ApprovalRequest,
    ApprovalRequested,
    ApprovalResolved,
    FileEmitted,
    HarnessEvent,
    StatusUpdate,
    TextDelta,
    ToolEnded,
    ToolProgress,
    ToolStarted,
    TurnEnded,
    TurnStarted,
    pending_approvals,
)
from aug.core.jobs import job_runner
from aug.core.prompts import USER_FILE_FAILED, USER_FILE_TOO_LARGE
from aug.core.registry import list_agents
from aug.core.tools.approval import list_approvals, revoke_approval
from aug.core.tools.display import format_tool
from aug.core.transcript import Transcript
from aug.storage import conversations
from aug.utils.media import guess_media_type
from aug.utils.skills import SKILLS_DIR, load_skills

logger = logging.getLogger(__name__)

_SPINNER = ["🌑", "🌘", "🌗", "🌖", "🌕", "🌔", "🌓", "🌒"]
_NO_PREVIEW = LinkPreviewOptions(is_disabled=True)
_MAX_TOOL_ENTRIES = 2  # max top-level tool entries shown before "…" truncation
_MAX_SUBLINES = 1  # max nested sub-tool lines shown per subagent block
# Tools with no status line: the file they send is the sign they ran.
_SILENT_TOOLS = {"respond_with_file"}
# In chats without draft support each update is a real editMessageText (rate-limited),
# unlike the free sendMessageDraft previews used in DMs.  Tool status refreshes slightly
# slower than the answer text since they may compete for the chat's edit budget.
_TOOL_EDIT_THROTTLE = 3.0
_ANSWER_EDIT_THROTTLE = 2.0
_MAX_TITLE_WRITES = 16  # title writes in flight at once; more are dropped
_MAX_TITLED = 1024  # topic conversations remembered as titled

# Approval buttons carry ap:{request id}:{code}; the request itself stays server-side.
_APPROVAL_CODES = {
    "o": ApprovalDecision.APPROVED_ONCE,
    "a": ApprovalDecision.APPROVED_ALWAYS,
    "d": ApprovalDecision.DENIED,
}
# What an approval prompt becomes once it is answered, by decision.
_APPROVAL_OUTCOMES = {
    ApprovalDecision.APPROVED_ONCE: "✅ Approved for this run.",
    ApprovalDecision.APPROVED_ALWAYS: "✅ Approved — rule saved.",
    ApprovalDecision.DENIED: "❌ Command denied.",
    ApprovalDecision.REPLIED: "❌ Not run — you replied instead.",
    ApprovalDecision.TIMED_OUT: "⌛ Not run — the approval timed out.",
    ApprovalDecision.NO_USER: "❌ Not run — nobody was there to approve it.",
}
_APPROVAL_STOPPED = "⏹ Not run — stopped."
_FILE_SEND_FAILED = "⚠️ Couldn't send {filename}."
_PHOTO_TYPES = {"image/jpeg", "image/png", "image/webp"}
_APPROVAL_GONE = "⚠️ This approval has already been resolved."


@dataclass
class _ToolEntry:
    run_id: str
    label: str
    args_preview: str
    is_subagent: bool = False
    sub_lines: list[str] = field(default_factory=list)
    done: bool = False
    error: bool = False
    stopped: bool = False  # cut short by /stop


@dataclass(eq=False)
class _Album:
    context_id: str
    items: list[Update] = field(default_factory=list)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    timer: asyncio.Task[None] | None = None


class _AlbumCollector:
    """Holds an album's items until the album is complete.

    Telegram delivers an album as one update per item, sharing a media_group_id, with
    no marker on the last one.  Each new item restarts a short wait; once it passes
    with nothing new, the items go to *on_album* together, in the order they were sent.
    An item that arrives after that starts a new batch of its own.
    ``settled(context_id)`` waits until no album in that chat is still being collected
    or handed on, so a message sent with the album (a forward's text, "what's this?")
    can join it.
    """

    def __init__(
        self, on_album: Callable[[list[Update]], Awaitable[None]], wait: float = 1.0
    ) -> None:
        self._on_album = on_album
        self._wait = wait
        self._collecting: dict[str, _Album] = {}  # group → the batch still open
        self._handing: set[_Album] = set()  # batches closed, being handed on
        self._running: set[asyncio.Task[None]] = set()

    def add(self, update: Update, context_id: str) -> None:
        group = str(update.message.media_group_id)  # type: ignore[union-attr]
        album = self._collecting.get(group)
        if album is None:
            album = self._collecting[group] = _Album(context_id)
        album.items.append(update)
        if album.timer is not None:
            album.timer.cancel()
        album.timer = asyncio.create_task(self._fire(group, album))
        self._running.add(album.timer)
        album.timer.add_done_callback(self._running.discard)

    async def settled(self, context_id: str) -> None:
        """Return once every album in *context_id* has been handed on."""
        while pending := self._pending(context_id):
            await pending[0].done.wait()

    def pending(self, context_id: str) -> bool:
        return bool(self._pending(context_id))

    def _pending(self, context_id: str) -> list[_Album]:
        return [
            album
            for album in (*self._collecting.values(), *self._handing)
            if album.context_id == context_id
        ]

    async def _fire(self, group: str, album: _Album) -> None:
        await asyncio.sleep(self._wait)
        # From here on this batch is closed: a straggler starts a new one.
        if self._collecting.get(group) is album:
            del self._collecting[group]
        self._handing.add(album)
        try:
            await self._on_album(sorted(album.items, key=lambda u: u.message.message_id))  # type: ignore[union-attr]
        except Exception:
            logger.exception("album handling failed group=%s", group)
        finally:
            self._handing.discard(album)
            album.done.set()


class _Arrivals:
    """Single inputs (a photo, a voice note, a file) still being received in each chat.

    Telegram delivers a text and a photo sent together as separate updates, and the
    photo's download (and transcription, for a voice note) outlasts the debounce
    window.  ``settled(context_id, deadline)`` lets a turn about to start there wait for
    them, up to *cap* seconds in total, so they join it rather than arrive as an
    injection.  An input stops arriving once routed (``routed()``) or on leaving
    ``arriving()``, whichever comes first.
    """

    def __init__(self, cap: float = 10.0) -> None:
        self.cap = cap
        self._pending: dict[str, set[asyncio.Event]] = {}
        self._end: ContextVar[Callable[[], None] | None] = ContextVar("arrival", default=None)

    @contextlib.asynccontextmanager
    async def arriving(self, context_id: str) -> AsyncIterator[None]:
        done = asyncio.Event()
        pending = self._pending.setdefault(context_id, set())
        pending.add(done)

        def end() -> None:
            pending.discard(done)
            if not pending and self._pending.get(context_id) is pending:
                del self._pending[context_id]
            done.set()

        token = self._end.set(end)
        try:
            yield
        finally:
            self._end.reset(token)
            end()

    def routed(self) -> None:
        """The input this task is receiving has been buffered or injected."""
        if (end := self._end.get()) is not None:
            end()

    async def settled(self, context_id: str, deadline: float) -> bool:
        """Return once no input in *context_id* is arriving: True, or False (logged)
        if *deadline* (loop time) passed first."""
        try:
            async with asyncio.timeout_at(deadline):
                while pending := self._pending.get(context_id):
                    await next(iter(pending)).wait()
        except TimeoutError:
            logger.info(
                "arrivals_cap context=%s still_arriving=%d",
                context_id,
                len(self._pending.get(context_id, ())),
            )
            return False
        return True


class _SentMessages:
    """The ids of the messages a turn's reply went out as, in the order sent; a message
    edited in place (a streamed answer) counts once."""

    def __init__(self) -> None:
        self.ids: list[str] = []

    def add(self, message: Message | None) -> None:
        if message is None:
            return
        message_id = str(message.message_id)
        if message_id not in self.ids:
            self.ids.append(message_id)


_TG_MAX_LEN = MessageLimit.MAX_TEXT_LENGTH
_SECRET_NAME, _SECRET_VALUE = range(2)
# Chats where sendMessageDraft is not supported — learned at runtime, reset on restart
_no_draft_chats: set[int] = set()


class TelegramInterface(
    _SshMixin, _ClaudeLoginMixin, _CodexLoginMixin, _StatusMixin, BaseInterface[Update]
):
    name = "telegram"
    can_post = True
    _debounce_window = 0.1  # 100ms — collects rapid-fire forwarded messages into one run

    def __init__(self) -> None:
        super().__init__()
        self._bot_app = None
        self._albums = _AlbumCollector(self._handle_album)
        self._arrivals = _Arrivals()
        # Topic conversations known to have a title, most recent last: the backfill
        # skips them.  Forgetting one only costs a write the database ignores.
        self._titled: OrderedDict[str, None] = OrderedDict()
        # Title writes in flight, one per conversation, held so they are not
        # garbage-collected.
        self._title_writes: dict[str, asyncio.Task[None]] = {}

    # ------------------------------------------------------------------
    # BaseInterface implementation
    # ------------------------------------------------------------------

    async def receive_message(self, context: Update) -> IncomingMessage | None:
        # edited_message only reaches here from _handle_live_location — edited text
        # messages match no handler and are dropped before this point.
        msg = context.message or context.edited_message
        if not msg:
            return None
        chat_id = context.effective_chat.id  # type: ignore[union-attr]
        user_id = context.effective_user.id  # type: ignore[union-attr]
        if not is_allowed(user_id):
            return None

        context_id = await get_context_id(chat_id, topic_id=msg.message_thread_id)
        # A topic's messages reply to its opening service message, which names it: fill
        # in the title of a topic created before titles were recorded.
        opening = msg.reply_to_message
        if opening is not None and opening.forum_topic_created is not None:
            self._fill_title_soon(context_id, opening.forum_topic_created.name)

        parts: list[ContentPart] = []
        if media := _media_of(msg):
            parts.append(await _download(media))
            if msg.sticker and msg.sticker.emoji:
                parts.append(TextContent(text=f"[sticker: {msg.sticker.emoji}]"))
            if msg.caption:
                parts.append(TextContent(text=msg.caption))
        elif msg.location:
            parts.append(_location_content(msg))
            if msg.caption:
                parts.append(TextContent(text=msg.caption))
        elif msg.text:
            parts.append(TextContent(text=msg.text))

        if not parts:
            return None

        sender = _forward_sender(msg)
        if sender:
            parts.insert(0, TextContent(text=f"[Forwarded from {sender}]"))

        return IncomingMessage(
            parts=parts,
            interface="telegram",
            sender_id=str(chat_id),
            context_id=context_id,
            agent_version=await self.get_agent_version(context_id),
            user_id=str(user_id),
            message_ids=[str(msg.message_id)],
        )

    async def send_stream(self, stream: AsyncIterator[HarnessEvent], context: Update) -> None:
        msg = context.effective_message
        chat_id = context.effective_chat.id  # type: ignore[union-attr]
        bot = msg.get_bot()  # type: ignore[union-attr]

        stop_typing = asyncio.Event()
        approval_prompts: dict[str, Message] = {}  # request id → its prompt, until answered
        typing_task = asyncio.create_task(
            _typing_loop(context, stop_typing, paused=lambda: bool(approval_prompts))
        )

        # Rolling tool-status draft state
        tool_entries: list[_ToolEntry] = []
        run_id_to_entry: dict[str, _ToolEntry] = {}
        spin_tick = 0
        tool_status_msg = None  # editMessageText fallback (chats without draft support)
        last_tool_edit = 0.0

        # Text streaming state
        accumulated_text = ""
        use_draft = chat_id not in _no_draft_chats
        last_text_draft_time = 0.0
        stream_msg = None  # non-None only in editMessageText fallback mode
        preview_text = ""  # what stream_msg was last confirmed to show
        last_stream_edit = 0.0

        stream_completed_normally = False
        turn_failed = False
        spinner_stop = asyncio.Event()
        # What the turn's reply is: the session it ran in, the messages its text and
        # files went out as (recorded as ``delivered`` once it is over).
        turn_context_id: str | None = None
        sent = _SentMessages()

        async def _push_tool_draft() -> None:
            nonlocal spin_tick, use_draft, tool_status_msg, last_tool_edit
            if not tool_entries:
                return
            spin_tick += 1
            text = _render_tool_lines(tool_entries, spin_tick)
            if use_draft:
                try:
                    await bot.send_message_draft(
                        chat_id=chat_id,
                        draft_id=1,
                        text=text,
                        message_thread_id=msg.message_thread_id,  # type: ignore[union-attr]
                    )
                    return
                except Exception as e:
                    if isinstance(e, BadRequest) and "peer_invalid" in str(e).lower():
                        if chat_id not in _no_draft_chats:
                            logger.info(
                                "sendMessageDraft not supported in chat %d (peer_invalid)"
                                " — using editMessageText for tool status",
                                chat_id,
                            )
                        _no_draft_chats.add(chat_id)
                        use_draft = False
                        # fall through to the editMessageText fallback below
                    else:
                        logger.debug("tool draft push failed", exc_info=True)
                        return
            # No-draft fallback: maintain one tool-status message, edited in place.
            now = asyncio.get_running_loop().time()
            if tool_status_msg is not None and now - last_tool_edit < _TOOL_EDIT_THROTTLE:
                return  # throttle edits to avoid flood limits
            try:
                if tool_status_msg is None:
                    tool_status_msg = await _reply_text_with_retry(
                        msg,  # type: ignore[arg-type]
                        text,
                        link_preview_options=_NO_PREVIEW,
                        disable_notification=True,
                    )
                else:
                    await tool_status_msg.edit_text(text, link_preview_options=_NO_PREVIEW)
                last_tool_edit = now
            except RetryAfter as e:
                last_tool_edit = now + e.retry_after
            except Exception:
                logger.debug("tool status edit failed", exc_info=True)

        async def _finalize_tool_draft() -> None:
            nonlocal tool_entries, run_id_to_entry, tool_status_msg, last_tool_edit
            if not tool_entries:
                return
            text = _render_tool_lines(tool_entries, spin_tick)
            tool_entries = []
            run_id_to_entry = {}
            if tool_status_msg is not None:
                # No-draft mode: freeze the live tool-status message at its final state.
                try:
                    await tool_status_msg.edit_text(text, link_preview_options=_NO_PREVIEW)
                except Exception:
                    logger.debug("tool status finalize edit failed", exc_info=True)
                tool_status_msg = None
                last_tool_edit = 0.0
                return
            try:
                await _reply_text_with_retry(
                    msg,  # type: ignore[arg-type]
                    text,
                    link_preview_options=_NO_PREVIEW,
                    disable_notification=True,
                )
            except Exception:
                logger.debug("tool draft finalize failed", exc_info=True)

        async def _spinner_loop() -> None:
            while not spinner_stop.is_set():
                # Animate every second for free drafts; in no-draft chats each tick
                # is a real editMessageText, so refresh slower to avoid flood limits.
                await asyncio.sleep(1.0 if use_draft else _TOOL_EDIT_THROTTLE)
                if spinner_stop.is_set():
                    break
                # Waiting on the user can take minutes: no animation (and no edits
                # against the chat's rate limit) until they answer.
                if any(not e.done for e in tool_entries) and not approval_prompts:
                    await _push_tool_draft()

        spinner_task = asyncio.create_task(_spinner_loop())

        try:
            async for event in stream:
                match event:
                    case TurnStarted(context_id=started):
                        turn_context_id = started

                    case TextDelta(text=delta, parent_id=None) if delta:
                        if tool_entries:
                            await _finalize_tool_draft()

                        accumulated_text += delta
                        now = asyncio.get_running_loop().time()
                        if use_draft:
                            if now - last_text_draft_time >= 0.3:
                                try:
                                    await bot.send_message_draft(
                                        chat_id=chat_id,
                                        draft_id=1,
                                        text=_draft_preview(accumulated_text),
                                        message_thread_id=msg.message_thread_id,  # type: ignore[union-attr]
                                    )
                                    last_text_draft_time = now
                                except Exception as e:
                                    if (
                                        isinstance(e, BadRequest)
                                        and "peer_invalid" in str(e).lower()
                                    ):
                                        logger.info(
                                            "sendMessageDraft not supported in chat %d"
                                            " (peer_invalid) — falling back to editMessageText",
                                            chat_id,
                                        )
                                        _no_draft_chats.add(chat_id)
                                    else:
                                        logger.warning(
                                            "sendMessageDraft failed,"
                                            " falling back to editMessageText",
                                            exc_info=True,
                                        )
                                    use_draft = False
                                    preview_text = _draft_preview(accumulated_text)
                                    stream_msg = await _reply_text_with_retry(
                                        msg,  # type: ignore[arg-type]
                                        preview_text,
                                        link_preview_options=_NO_PREVIEW,
                                        disable_notification=True,
                                    )
                                    sent.add(stream_msg)
                                    last_stream_edit = asyncio.get_running_loop().time()
                        else:
                            # No-draft chats: stream the answer via editMessageText, but at
                            # the same slow cadence as the tool status (group rate limit is
                            # ~1 msg/3s).  On RetryAfter we back off, so a truly flooded chat
                            # naturally falls back to showing the full answer at the end.
                            if stream_msg is None:
                                preview_text = _draft_preview(accumulated_text)
                                stream_msg = await _reply_text_with_retry(
                                    msg,  # type: ignore[arg-type]
                                    preview_text,
                                    link_preview_options=_NO_PREVIEW,
                                    disable_notification=True,
                                )
                                sent.add(stream_msg)
                                last_stream_edit = now
                            elif now - last_stream_edit >= _ANSWER_EDIT_THROTTLE:
                                try:
                                    await stream_msg.edit_text(
                                        _draft_preview(accumulated_text),
                                        link_preview_options=_NO_PREVIEW,
                                    )
                                    preview_text = _draft_preview(accumulated_text)
                                    last_stream_edit = now
                                except RetryAfter as e:
                                    last_stream_edit = now + e.retry_after
                                except Exception:
                                    logger.debug("stream edit failed", exc_info=True)

                    case ToolStarted(name=sub_tool, args=sub_args, parent_id=parent_id) if (
                        parent_id is not None
                    ):
                        # A subagent's tool call: a line nested under the subagent's entry.
                        parent_entry = run_id_to_entry.get(parent_id)
                        if parent_entry and sub_tool not in _SILENT_TOOLS:
                            sub_label, sub_preview = format_tool(sub_tool, sub_args)
                            inner = f"({sub_preview})" if sub_preview else "()"
                            parent_entry.sub_lines.append(f"{sub_label}{inner}")
                            await _push_tool_draft()

                    case ToolStarted(id=run_id, name=tool_name, args=args):
                        # Commit the text so far first: it must land before any file.
                        if accumulated_text:
                            if stream_msg is not None:
                                try:
                                    await stream_msg.edit_text(
                                        _to_html(accumulated_text),
                                        parse_mode="HTML",
                                        link_preview_options=_NO_PREVIEW,
                                    )
                                except Exception:
                                    logger.debug(
                                        "stream msg edit on tool start failed", exc_info=True
                                    )
                            else:
                                try:
                                    sent.add(
                                        await _reply_text_with_retry(
                                            msg,  # type: ignore[arg-type]
                                            _to_html(accumulated_text),
                                            parse_mode="HTML",
                                            link_preview_options=_NO_PREVIEW,
                                            disable_notification=True,
                                        )
                                    )
                                except Exception:
                                    logger.debug("pre-tool commit failed", exc_info=True)
                            accumulated_text = ""
                            stream_msg = None
                        if tool_name in _SILENT_TOOLS:
                            continue

                        label, args_preview = format_tool(tool_name, args)
                        entry = _ToolEntry(
                            run_id=run_id,
                            label=label,
                            args_preview=args_preview,
                            is_subagent=(tool_name == "run_subagent"),
                        )
                        tool_entries.append(entry)
                        run_id_to_entry[run_id] = entry
                        await _push_tool_draft()

                    case ToolProgress(text=step, parent_id=parent_id) if step:
                        parent_entry = run_id_to_entry.get(parent_id) if parent_id else None
                        if parent_entry:
                            line = step.split("\n", 1)[0].strip()
                            if len(line) > 60:
                                line = line[:60] + "…"
                            parent_entry.sub_lines.append(line)
                            await _push_tool_draft()

                    case ToolEnded(parent_id=parent_id) if parent_id is not None:
                        pass  # a subagent's tool: its line stays as it is

                    case ToolEnded(id=run_id, error=error):
                        entry = run_id_to_entry.get(run_id)
                        if entry:
                            entry.done = True
                            entry.error = error
                            await _push_tool_draft()

                    case FileEmitted() as file:
                        # Sent as soon as it is made, a subagent's included.
                        topic_id = msg.message_thread_id  # type: ignore[union-attr]
                        sent.add(await _deliver_file(bot, chat_id, topic_id, file, silent=True))

                    case ApprovalRequested(id=approval_id, request=request):
                        prompt = await self._send_approval_prompt(msg, approval_id, request)  # type: ignore[arg-type]
                        if prompt is not None:
                            approval_prompts[approval_id] = prompt

                    case ApprovalResolved(id=approval_id, decision=decision):
                        prompt = approval_prompts.pop(approval_id, None)
                        if prompt is not None:
                            await _close_approval_prompt(prompt, _APPROVAL_OUTCOMES[decision])

                    case StatusUpdate(text=text) if text:
                        try:
                            await msg.reply_text(  # type: ignore[union-attr]
                                text,
                                disable_notification=True,
                                do_quote=False,
                            )
                        except Exception:
                            logger.debug("status event send failed", exc_info=True)

                    case TurnEnded(error=error) if error is not None:
                        turn_failed = True

                    case TurnEnded(cancelled=True):
                        for entry in tool_entries:
                            if not entry.done:
                                entry.done = entry.stopped = True

            if turn_failed:
                return  # the caller reports the error; `finally` marks open tools failed

            if tool_entries:
                await _finalize_tool_draft()

            if accumulated_text:
                chunks = _chunk(accumulated_text)
                for i, chunk in enumerate(chunks):
                    html = _to_html(chunk)
                    is_last = i == len(chunks) - 1
                    if i == 0 and stream_msg is not None:
                        shown = await _finish_preview(
                            stream_msg, html, chunk, shows_all=preview_text == accumulated_text
                        )
                        stream_msg = None
                        if shown:
                            continue
                    try:
                        sent.add(
                            await _reply_text_with_retry(
                                msg,  # type: ignore[arg-type]
                                html,
                                parse_mode="HTML",
                                link_preview_options=_NO_PREVIEW,
                                disable_notification=not is_last,
                            )
                        )
                    except BadRequest:
                        logger.warning("Failed to send HTML, falling back to plain", exc_info=True)
                        sent.add(
                            await _reply_text_with_retry(
                                msg,  # type: ignore[arg-type]
                                chunk,
                                link_preview_options=_NO_PREVIEW,
                                disable_notification=not is_last,
                            )
                        )

            stream_completed_normally = True

        finally:
            stop_typing.set()
            typing_task.cancel()
            spinner_stop.set()
            spinner_task.cancel()
            # Requests the turn never answered (/stop, an error): no buttons left to tap.
            for prompt in approval_prompts.values():
                await _close_approval_prompt(prompt, _APPROVAL_STOPPED)
            if not stream_completed_normally and tool_entries:
                for entry in tool_entries:
                    if not entry.done:
                        entry.error = True
                        entry.done = True
                try:
                    await _finalize_tool_draft()
                except Exception:
                    logger.debug("error tool draft finalize failed", exc_info=True)
            if turn_context_id is not None:
                self._record_delivered(turn_context_id, turn_context_id, sent)

    async def send_message(self, message: str, context: Update) -> None:
        for chunk in _chunk(message):
            await _reply_text_with_retry(context.effective_message, chunk)  # type: ignore[arg-type]

    async def resolve_context(
        self,
        context_id: str,
        *,
        topic_name: str | None = None,
        chat_id: int | None = None,
    ) -> str:
        """Resolve a logical thread ID to a concrete Telegram thread ID.

        ``"default"`` resolves to the current DM session for *chat_id* (if
        provided) or for the oldest known Telegram DM.
        ``"new"`` creates a Telegram forum topic in *chat_id* and returns its
        thread ID.  Any other value is returned unchanged.
        """
        if context_id == "default" or context_id.startswith("default:"):
            if context_id.startswith("default:"):
                cid = int(context_id.split(":", 1)[1])
                return await get_context_id(cid, None)
            if chat_id is not None:
                return await get_context_id(chat_id, None)
            # Legacy fallback: tasks stored before the "default:{chat_id}" encoding. The
            # oldest Telegram DM wins (created_at, then id). Migration 0002 stamped the
            # rows it imported in settings.json's order, so this picks the DM the old
            # scan of settings.json picked.
            for conversation in await conversations.list_ids(self.name):
                cid = parse_chat_conversation(conversation)
                if cid is not None and cid > 0:
                    logger.warning(
                        "resolve_context: using first known chat_id %d as 'default' — "
                        "tasks should store 'default:{chat_id}' for deterministic routing",
                        cid,
                    )
                    return await get_context_id(cid, None)
            raise ValueError("No default Telegram DM chat found")

        if context_id == "new":
            if chat_id is None:
                raise ValueError("chat_id is required when context_id='new'")
            name = topic_name or "New Topic"
            context_id = await self._create_topic(chat_id, name)
            self._write_title_soon(context_id, name)
            return context_id

        return context_id

    def conversation_id(self, context_id: str) -> str:
        return get_conversation_id(context_id)

    async def current_context_id(self, conversation_id: str) -> str:
        """A topic's thread never changes; a plain chat's ends in its session counter."""
        topic = parse_topic_conversation(conversation_id)
        if topic is not None:
            return await get_context_id(*topic)
        chat_id = parse_chat_conversation(conversation_id)
        if chat_id is None:
            raise ValueError(f"Not a Telegram conversation: {conversation_id!r}")
        return await get_context_id(chat_id, None)

    async def chat_spaces(self, conversation_id: str) -> list[ChatSpace]:
        """Forum groups: from a group or one of its topics, that group; from a DM, every
        group the bot knows of (it has a conversation there), ``private`` when the DM's
        user and the bot are its only members.  The bot has no API to list its chats.
        A group whose API calls fail (the bot left it, no access) is left out."""
        if not self._bot_app:
            return []
        chat_id = parse_chat_conversation(
            get_parent_conversation_id(conversation_id) or conversation_id
        )
        if chat_id is None:
            return []
        if chat_id < 0:
            groups, user = {chat_id}, None
        else:  # a DM: its chat id is its user's id
            groups, user = await self._known_groups(), chat_id
        spaces = await asyncio.gather(*(self._chat_space(group, user) for group in groups))
        return [space for space in spaces if space is not None]

    async def create_chat(self, space_id: str, title: str) -> str:
        """Create a forum topic in the group *space_id*; the title is cut to Telegram's
        limit."""
        chat_id = parse_chat_conversation(space_id)
        if chat_id is None:
            raise ValueError(f"Not a Telegram group: {space_id!r}")
        title = title[: ForumTopicLimit.MAX_NAME_LENGTH]
        conversation_id = self.conversation_id(await self._create_topic(chat_id, title))
        # Its row, so send_to_chat knows it; a failed write raises.
        await conversations.set_title(conversation_id, self.name, title)
        return conversation_id

    def parent_conversation_id(self, conversation_id: str) -> str | None:
        return get_parent_conversation_id(conversation_id)

    async def conversation_info(self, conversation_id: str) -> ConversationInfo:
        """A forum topic links to ``https://t.me/c/<chat>/<topic>``; a DM and a group's
        plain chat have no link of their own."""
        row = await conversations.get(conversation_id)
        title = row.title if row is not None else None
        topic = parse_topic_conversation(conversation_id)
        if topic is not None:
            chat_id, topic_id = topic
            return ConversationInfo(title=title, link=_topic_link(chat_id, topic_id), direct=False)
        chat_id = parse_chat_conversation(conversation_id)
        direct = chat_id is not None and chat_id > 0
        return ConversationInfo(title=title, link=None, direct=direct)

    async def send_proactive(self, context_id: str, text: str) -> None:
        """Send *text* to *context_id* without an agent turn.

        Used for ``type="forward"`` external pushes that relay a message
        verbatim (e.g. a Home Assistant notification).
        """
        if not self._bot_app:
            raise RuntimeError("Telegram bot is not running")
        chat_id, topic_id = _parse_context_id(context_id)
        for chunk in _chunk(text):
            await _send_with_retry(
                self._bot_app.bot,
                chat_id=chat_id,
                text=chunk,
                message_thread_id=topic_id,
            )

    async def announcement_threads(self) -> list[str]:
        """Return the current DM thread of every user allowed to use the bot.

        Service announcements go to people rather than to rooms: the allow-list is
        the set of owners, and a Telegram user ID is also their DM chat ID.  Group
        and forum chats — negative IDs — are never announced to.
        """
        chat_ids = {cid for cid in get_settings().allowed_chat_ids if cid > 0}
        return [await get_context_id(cid, None) for cid in sorted(chat_ids)]

    async def send_proactive_stream(
        self, context_id: str, stream: AsyncIterator[HarnessEvent]
    ) -> str:
        """Stream the agent response to *context_id* using draft updates, then send final message.

        Uses sendMessageDraft to show tokens as they arrive (same as interactive chat).
        Falls back to send-then-edit if drafts are unsupported. Tool call messages are
        suppressed; only the final text and attachments are delivered.
        Used for ``type="agent"`` pushes and scheduled tasks.

        Returns the text of the chunks Telegram confirmed, in order (a cancelled stream
        returns nothing).
        """
        if not self._bot_app:
            raise RuntimeError("Telegram bot is not running")
        chat_id, topic_id = _parse_context_id(context_id)
        bot = self._bot_app.bot

        accumulated_text = ""
        files: list[FileEmitted] = []
        use_draft = chat_id not in _no_draft_chats
        last_draft_time = 0.0
        stream_msg = None
        preview_text = ""  # what stream_msg was last confirmed to show
        last_stream_edit = 0.0
        # The session the turn ran in (an isolated push runs in one of its own) and the
        # messages its reply went out as.
        turn_context_id = context_id
        sent = _SentMessages()
        delivered: list[str] = []

        try:
            async for event in stream:
                match event:
                    case TurnStarted(context_id=started):
                        turn_context_id = started
                    case TextDelta(text=delta, parent_id=None) if delta:
                        accumulated_text += delta
                        now = asyncio.get_running_loop().time()
                        if use_draft:
                            if now - last_draft_time >= 0.3:
                                try:
                                    await bot.send_message_draft(
                                        chat_id=chat_id,
                                        draft_id=1,
                                        text=_draft_preview(accumulated_text),
                                        message_thread_id=topic_id,
                                    )
                                    last_draft_time = now
                                except Exception as e:
                                    if (
                                        isinstance(e, BadRequest)
                                        and "peer_invalid" in str(e).lower()
                                    ):
                                        _no_draft_chats.add(chat_id)
                                    else:
                                        logger.warning(
                                            "proactive sendMessageDraft failed chat_id=%d,"
                                            " falling back to editMessageText",
                                            chat_id,
                                            exc_info=True,
                                        )
                                    use_draft = False
                        if not use_draft:
                            if stream_msg is None:
                                if now >= last_stream_edit:
                                    try:
                                        preview = _draft_preview(accumulated_text)
                                        stream_msg = await bot.send_message(
                                            chat_id=chat_id,
                                            text=preview,
                                            message_thread_id=topic_id,
                                            disable_notification=True,
                                            link_preview_options=_NO_PREVIEW,
                                        )
                                        sent.add(stream_msg)
                                        preview_text = preview
                                        last_stream_edit = now
                                    except RetryAfter as e:
                                        # No preview for now; the final text still goes out.
                                        last_stream_edit = now + e.retry_after
                                    except NetworkError:  # TimedOut too: skip this update
                                        logger.warning(
                                            "proactive preview send failed chat_id=%d",
                                            chat_id,
                                            exc_info=True,
                                        )
                                        last_stream_edit = now + _ANSWER_EDIT_THROTTLE
                            elif now - last_stream_edit >= _ANSWER_EDIT_THROTTLE:
                                try:
                                    preview = _draft_preview(accumulated_text)
                                    await stream_msg.edit_text(
                                        preview, link_preview_options=_NO_PREVIEW
                                    )
                                    preview_text = preview
                                    last_stream_edit = now
                                except RetryAfter as e:
                                    last_stream_edit = now + e.retry_after
                                except Exception:
                                    logger.debug("proactive stream edit failed", exc_info=True)
                    case FileEmitted() as file:
                        files.append(file)

            if accumulated_text:
                for i, chunk in enumerate(_chunk(accumulated_text)):
                    html = _to_html(chunk)
                    if i == 0 and stream_msg is not None:
                        shown = await _finish_preview(
                            stream_msg, html, chunk, shows_all=preview_text == accumulated_text
                        )
                        stream_msg = None
                        if shown:
                            delivered.append(chunk)
                            continue
                    try:
                        sent.add(
                            await _send_with_retry(
                                bot,
                                chat_id=chat_id,
                                text=html,
                                parse_mode="HTML",
                                message_thread_id=topic_id,
                                link_preview_options=_NO_PREVIEW,
                            )
                        )
                        delivered.append(chunk)
                    except RetryAfter:
                        logger.exception(
                            "send_proactive_stream still flood-controlled chat_id=%d,"
                            " chunk %d skipped",
                            chat_id,
                            i,
                        )
                    except BadRequest:  # refused, e.g. the HTML: nothing arrived
                        logger.warning(
                            "send_proactive_stream HTML failed chat_id=%d, retrying plain",
                            chat_id,
                            exc_info=True,
                        )
                        try:
                            sent.add(
                                await _send_with_retry(
                                    bot,
                                    chat_id=chat_id,
                                    text=chunk,
                                    message_thread_id=topic_id,
                                )
                            )
                            delivered.append(chunk)
                        except Exception:
                            logger.exception(
                                "send_proactive_stream plain fallback failed chat_id=%d,"
                                " chunk %d skipped",
                                chat_id,
                                i,
                            )
                    except Exception:  # timed out, network: it may have arrived, not resent
                        logger.warning(
                            "send_proactive_stream send failed chat_id=%d chunk %d, not resent",
                            chat_id,
                            i,
                            exc_info=True,
                        )

            # After the text: a push reads as a message with its files attached.
            for file in files:
                sent.add(await _deliver_file(bot, chat_id, topic_id, file, silent=False))
        finally:
            self._record_delivered(context_id, turn_context_id, sent)
        return "\n\n".join(delivered)

    async def _send_approval_prompt(
        self, msg: Message, approval_id: str, request: ApprovalRequest
    ) -> Message | None:
        """Ask the user to approve *request*, with buttons that answer *approval_id*."""
        buttons = InlineKeyboardMarkup(
            [
                [InlineKeyboardButton("✅ Run Once", callback_data=f"ap:{approval_id}:o")],
                [InlineKeyboardButton("✅✅ Allow Always", callback_data=f"ap:{approval_id}:a")],
                [InlineKeyboardButton("❌ Deny", callback_data=f"ap:{approval_id}:d")],
            ]
        )
        resource_line = (
            f"<b>Target:</b> <code>{escape(request.resource)}</code>\n" if request.resource else ""
        )
        text = (
            f"⚠️ <b>Approval required</b>\n\n"
            f"<b>Tool:</b> <code>{escape(request.tool_name)}</code>\n"
            f"{resource_line}"
            f"<b>Operation:</b>\n<pre>{escape(request.operation)}</pre>"
        )
        try:
            return await msg.reply_text(
                text,
                parse_mode="HTML",
                reply_markup=buttons,
                link_preview_options=_NO_PREVIEW,
                do_quote=False,
            )
        except Exception:
            logger.warning("approval_prompt_html_failed, retrying plain", exc_info=True)
        try:
            return await msg.reply_text(
                f"⚠️ Approval required\n{request.description}",
                reply_markup=buttons,
                do_quote=False,
            )
        except Exception:
            # Nobody can answer it now; the tool gets TIMED_OUT in the end.
            logger.exception("approval_prompt_failed id=%s", approval_id)
            return None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def build_bot(self) -> Application:
        builder = Application.builder().token(get_settings().TELEGRAM_BOT_TOKEN)  # type: ignore[arg-type]
        base_url = get_settings().TELEGRAM_BASE_URL
        if base_url:
            builder = builder.base_url(f"{base_url}/bot").base_file_url(f"{base_url}/file/bot")
        bot_app = builder.concurrent_updates(True).build()
        # Ahead of every other handler: with no allow-list, a message gets only its IDs.
        bot_app.add_handler(
            MessageHandler(filters.UpdateType.MESSAGE, self._handle_unconfigured), group=-1
        )
        bot_app.add_handler(CommandHandler("clear", self._handle_clear))
        bot_app.add_handler(CommandHandler("stop", self._handle_stop))
        bot_app.add_handler(CommandHandler("context_id", self._handle_context_id))
        bot_app.add_handler(CommandHandler("throttle", self._handle_throttle))
        bot_app.add_handler(
            ConversationHandler(
                entry_points=[CommandHandler("secret", self._secret_start)],
                states={
                    _SECRET_NAME: [
                        MessageHandler(filters.TEXT & ~filters.COMMAND, self._secret_got_name)
                    ],
                    _SECRET_VALUE: [
                        MessageHandler(filters.TEXT & ~filters.COMMAND, self._secret_got_value)
                    ],
                    ConversationHandler.TIMEOUT: [TypeHandler(object, self._secret_timeout)],
                },
                fallbacks=[CommandHandler("cancel", self._secret_cancel)],
                conversation_timeout=300,
            )
        )
        bot_app.add_handler(CommandHandler("version", self._handle_version))
        bot_app.add_handler(CommandHandler("skills", self._handle_skills))
        bot_app.add_handler(CommandHandler("prompt", self._handle_prompt))
        bot_app.add_handler(CommandHandler("consolidate", self._handle_consolidate))
        bot_app.add_handler(
            CallbackQueryHandler(self._handle_version_callback, pattern=r"^version:")
        )
        bot_app.add_handler(CallbackQueryHandler(self._handle_skills_callback, pattern=r"^skill:"))
        bot_app.add_handler(
            CallbackQueryHandler(self._handle_approval_callback, pattern=r"^(ap|approval):")
        )
        bot_app.add_handler(
            CallbackQueryHandler(
                self._handle_approvals_revoke_callback, pattern=r"^approval_revoke:"
            )
        )
        bot_app.add_handler(CommandHandler("approvals", self._handle_approvals))
        self.build_ssh_handlers(bot_app)
        self.build_status_handlers(bot_app)
        self.build_claude_login_handlers(bot_app)
        self.build_codex_login_handlers(bot_app)
        bot_app.add_handler(
            CommandHandler(
                "cancel",
                self._cancel_sign_ins,
                filters=self.claude_login_waiting | self.codex_login_waiting,
            )
        )
        # Topic service messages carry no text or media: no handler below takes them.
        bot_app.add_handler(
            MessageHandler(
                filters.StatusUpdate.FORUM_TOPIC_CREATED | filters.StatusUpdate.FORUM_TOPIC_EDITED,
                self._handle_topic_title,
            )
        )
        bot_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self._handle_text))
        bot_app.add_handler(MessageHandler(filters.VOICE, self._handle_input))
        bot_app.add_handler(MessageHandler(filters.AUDIO, self._handle_input))
        bot_app.add_handler(MessageHandler(filters.PHOTO, self._handle_input))
        bot_app.add_handler(MessageHandler(filters.VIDEO, self._handle_input))
        bot_app.add_handler(MessageHandler(filters.VIDEO_NOTE, self._handle_input))
        # Before documents: an animation message carries a document too.
        bot_app.add_handler(MessageHandler(filters.ANIMATION, self._handle_input))
        bot_app.add_handler(MessageHandler(filters.Document.ALL, self._handle_input))
        bot_app.add_handler(
            MessageHandler(
                filters.LOCATION & filters.UpdateType.EDITED_MESSAGE, self._handle_live_location
            )
        )
        bot_app.add_handler(
            MessageHandler(
                filters.LOCATION & ~filters.UpdateType.EDITED_MESSAGE, self._handle_input
            )
        )
        bot_app.add_handler(MessageHandler(filters.Sticker.ALL, self._handle_input))
        return bot_app

    async def start_polling(self, app) -> None:
        """Start the bot and begin polling. Called from FastAPI lifespan."""
        if not get_settings().TELEGRAM_BOT_TOKEN:
            logger.info("TELEGRAM_BOT_TOKEN not set — Telegram bot disabled.")
            return
        self._bot_app = self.build_bot()
        app.state.interfaces["telegram"] = self
        await self._bot_app.initialize()
        await self._bot_app.bot.set_my_commands(
            [
                ("clear", "Start a new conversation"),
                ("stop", "Stop the current run"),
                ("status", "Show the session: model, context, usage limits"),
                ("compact", "Summarise conversation history to free up context"),
                ("version", "Switch agent version"),
                ("skills", "Inspect skill files"),
                ("secret", "Store a secret"),
                ("claude_login", "Sign in to Claude for the Claude agents"),
                ("codex_login", "Sign in to ChatGPT for the Codex agents"),
                ("prompt", "Export current system prompt as a file"),
                ("consolidate", "Run memory consolidation now"),
                ("approvals", "List and revoke saved SSH command approvals"),
                ("ssh", "Manage SSH targets"),
                ("context_id", "Show the context ID (current session) of this chat"),
                ("throttle", "Set live location update throttle (seconds)"),
            ]
        )
        await self._bot_app.start()
        await self._bot_app.updater.start_polling()
        logger.info("Telegram bot started (polling).")

    async def stop_polling(self, app) -> None:
        """Gracefully stop the bot. Called from FastAPI lifespan shutdown."""
        if not self._bot_app:
            return
        await self._bot_app.updater.stop()
        await self._bot_app.stop()
        await self.end_claude_logins()  # after stop(): no handler can start one now
        await self.end_codex_logins()
        await self._bot_app.shutdown()
        logger.info("Telegram bot stopped.")

    # ------------------------------------------------------------------
    # Message handlers
    # ------------------------------------------------------------------

    async def _handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text:
            return
        if await self.decline_stray_login_code(update.message):
            return
        await self.run(update)

    async def _handle_input(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message:
            return
        context_id = await get_context_id(
            update.effective_chat.id,  # type: ignore[union-attr]
            topic_id=update.message.message_thread_id,
        )
        if update.message.media_group_id:
            self._albums.add(update, context_id)
            return
        # A turn about to start in this chat waits for it until handle() has buffered
        # (its own debounce fires later) or injected it, so it never waits for itself.
        async with self._arrivals.arriving(context_id):
            await self.run(update)

    async def _handle_album(self, updates: list[Update]) -> None:
        """An album's items, received together, become one message and one turn.

        An item that fails to download becomes a note; the rest still arrive.
        """
        received = await asyncio.gather(
            *(self.receive_message(u) for u in updates), return_exceptions=True
        )
        incoming = [m for m in received if isinstance(m, IncomingMessage)]
        if not incoming:
            for error in (r for r in received if isinstance(r, BaseException)):
                logger.error("album item failed", exc_info=error)
            return
        parts: list[ContentPart] = []
        for update, result in zip(updates, received, strict=True):
            if isinstance(result, BaseException):
                logger.warning("album item failed", exc_info=result)
                media = _media_of(update.message)  # type: ignore[arg-type]
                name = media.filename if media else "a file"
                parts.append(TextContent(text=USER_FILE_FAILED.format(filename=name)))
            elif result is not None:
                # Each item repeats a forward's "[Forwarded from …]"; keep it once.
                parts.extend(p for p in result.parts if p not in parts)
        # Every item's id, failed ones included: the turn was built from all of them.
        message_ids = [str(u.message.message_id) for u in updates]  # type: ignore[union-attr]
        await self.handle(
            incoming[0].model_copy(update={"parts": parts, "message_ids": message_ids}),
            updates[0],
        )

    @restricted
    async def _handle_topic_title(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """A forum topic created or renamed (by hand or by anyone allowed): record its
        name, and nothing else.  An edit that only changed the icon has no name."""
        msg = update.effective_message
        if msg is None or update.effective_chat is None:
            return
        if msg.forum_topic_created is not None:
            name: str | None = msg.forum_topic_created.name
            topic_id = msg.message_thread_id or msg.message_id
        elif msg.forum_topic_edited is not None:
            name = msg.forum_topic_edited.name
            topic_id = msg.message_thread_id
        else:
            return
        if not name or topic_id is None:
            return
        context_id = await get_context_id(update.effective_chat.id, topic_id=topic_id)
        await self._record_title(context_id, name)

    async def _create_topic(self, chat_id: int, name: str) -> str:
        """Create a forum topic named *name* in *chat_id*; its thread ID.  The caller
        records its title."""
        if not self._bot_app:
            raise RuntimeError("Telegram bot is not running")
        topic = await self._bot_app.bot.create_forum_topic(chat_id=chat_id, name=name)
        return await get_context_id(chat_id, topic_id=topic.message_thread_id)

    async def _known_groups(self) -> set[int]:
        """Group chat ids the bot has a conversation in (the group's or a topic's)."""
        chat_ids = {
            parse_chat_conversation(get_parent_conversation_id(c) or c)
            for c in await conversations.list_ids(self.name)
        }
        return {chat_id for chat_id in chat_ids if chat_id is not None and chat_id < 0}

    async def _chat_space(self, chat_id: int, user: int | None) -> ChatSpace | None:
        """The forum group *chat_id* as a space (``private`` for *user*), or None when
        it is not a forum or the API fails for it."""
        bot = self._bot_app.bot  # type: ignore[union-attr]
        try:
            chat = await bot.get_chat(chat_id)
            if not chat.is_forum:
                return None
            me = await bot.get_chat_member(chat_id, bot.id)
            can_create = _can_create_topics(me)
            private = user is not None and await self._only_members(chat_id, user)
        except Exception as e:
            logger.warning("chat space dropped chat=%s: %r", chat_id, e)
            return None
        return ChatSpace(
            id=chat_conversation_id(chat_id),
            title=chat.title,
            private=private,
            can_create=can_create,
        )

    async def _only_members(self, chat_id: int, user: int) -> bool:
        """Whether *user* and the bot are the only members of *chat_id*."""
        bot = self._bot_app.bot  # type: ignore[union-attr]
        if await bot.get_chat_member_count(chat_id) != 2:
            return False
        return _is_member(await bot.get_chat_member(chat_id, user))

    async def _record_title(self, context_id: str, title: str, *, overwrite: bool = True) -> None:
        """Store *title* as the name of *context_id*'s conversation (with
        ``overwrite=False`` only if it has none).  Never raises: a failed write is logged
        and dropped."""
        conversation_id = self.conversation_id(context_id)
        try:
            await conversations.set_title(conversation_id, self.name, title, overwrite=overwrite)
        except Exception as e:  # never CancelledError: a BaseException
            logger.warning("title not stored for %s: %r", conversation_id, e)
            return
        self._titled[conversation_id] = None
        self._titled.move_to_end(conversation_id)
        if len(self._titled) > _MAX_TITLED:
            self._titled.popitem(last=False)

    def _fill_title_soon(self, context_id: str, title: str) -> None:
        """Fill in *context_id*'s title in the background, unless it has one: the
        message that named it is on its way to a turn and must not wait for the write."""
        if title and self.conversation_id(context_id) not in self._titled:
            self._write_title_soon(context_id, title, overwrite=False)

    def _write_title_soon(self, context_id: str, title: str, *, overwrite: bool = True) -> None:
        """Run ``_record_title`` in the background.  Dropped when a write for the same
        conversation is already pending, or (with a warning) when too many are."""
        conversation_id = self.conversation_id(context_id)
        if conversation_id in self._title_writes:
            return
        if len(self._title_writes) >= _MAX_TITLE_WRITES:
            logger.warning("title not stored for %s: too many writes pending", conversation_id)
            return
        task = asyncio.create_task(self._record_title(context_id, title, overwrite=overwrite))
        self._title_writes[conversation_id] = task
        task.add_done_callback(lambda t: self._title_write_done(conversation_id, t))

    def _title_write_done(self, conversation_id: str, task: asyncio.Task[None]) -> None:
        self._title_writes.pop(conversation_id, None)
        if not task.cancelled() and (e := task.exception()) is not None:
            logger.warning("title not stored for %s: %r", conversation_id, e)

    def _record_delivered(
        self, delivered_to: str, turn_context_id: str, sent: _SentMessages
    ) -> None:
        """Record the ids a turn's reply went out as, in *delivered_to*'s conversation
        under the turn's own session.  Never raises or waits."""
        if not sent.ids:
            return
        try:
            Transcript(self.conversation_id(delivered_to)).append(
                "delivered", turn_context_id, message_ids=list(sent.ids)
            )
        except Exception as e:
            logger.warning("delivered not recorded for %s: %r", turn_context_id, e)

    def _routed(self) -> None:
        # Buffered or injected: a turn waiting for this input may start now, not after
        # the post-routing I/O (a location's stamp).
        self._arrivals.routed()

    async def _before_turn(self, context_id: str) -> None:
        # A message sent with an album or a photo waits for it, so both make one turn.
        # Either may start arriving while the other is awaited: check both again.
        deadline = asyncio.get_running_loop().time() + self._arrivals.cap
        capped = False
        while True:
            await self._albums.settled(context_id)
            if not capped:
                capped = not await self._arrivals.settled(context_id, deadline)
            if not self._albums.pending(context_id):
                return

    async def _handle_unconfigured(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """With TELEGRAM_ALLOWED_CHAT_IDS empty, answer a message with the IDs to put
        there and stop it.  Otherwise let it through to the other handlers."""
        if get_settings().allowed_chat_ids:
            return
        msg, user, chat = update.effective_message, update.effective_user, update.effective_chat
        if msg and user and chat:
            ids = f"{user.id}" if chat.id == user.id else f"{user.id} (this chat: {chat.id})"
            logger.warning("telegram_unconfigured user_id=%s chat_id=%s", user.id, chat.id)
            await msg.reply_text(
                f"Your Telegram ID: {ids}. Add it to TELEGRAM_ALLOWED_CHAT_IDS and restart AUG."
            )
        raise ApplicationHandlerStop

    async def _handle_live_location(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Live location update — an edited_message carrying a new position.

        Telegram edits the original message roughly once a minute for the whole
        live_period. The coordinates are persisted unless they arrive out of order;
        the agent hears of them only when the conversation's throttle has elapsed,
        whether a run is going or not: an update injected into a running turn is a new
        user message the agent answers, so letting every one through would keep the
        turn going for as long as the share lasts.  Best-effort: a claim spent on an
        update that then fails preprocessing is not retried.
        """
        msg = update.edited_message
        if not msg or not msg.location:
            return
        if not update.effective_user or not is_allowed(update.effective_user.id):
            return

        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        context_id = await get_context_id(chat_id, topic_id=msg.message_thread_id)
        if not await self.record_location(
            context_id, str(update.effective_user.id), _location_content(msg)
        ):
            return  # delivered out of order — we already hold a newer position

        # The claim stamps the throttle: at most one update per period goes further.
        if not await self.claim_location_run(context_id):
            logger.debug("live location throttled for %s", context_id)
            return

        # run() injects into the active run if there is one, else starts a new one.
        await self.run(update)

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------

    @restricted
    async def _handle_stop(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        topic_id = update.effective_message.message_thread_id  # type: ignore[union-attr]
        stopped = await self.stop_run(await get_context_id(chat_id, topic_id))
        msg = "Stopping..." if stopped else "Nothing is running."
        await update.message.reply_text(msg)  # type: ignore[union-attr]

    @restricted
    async def _handle_clear(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        topic_id = update.message.message_thread_id  # type: ignore[union-attr]
        if topic_id is not None:
            await update.message.reply_text(  # type: ignore[union-attr]
                "Each topic is its own thread. Create a new topic to start a fresh conversation."
            )
            return
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        await conversations.bump_session(chat_conversation_id(chat_id), self.name)
        await update.message.reply_text("Context cleared. Starting fresh.")  # type: ignore[union-attr]

    @restricted
    async def _handle_version(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        topic_id = update.effective_message.message_thread_id  # type: ignore[union-attr]
        current = await self.get_agent_version(await get_context_id(chat_id, topic_id))
        current_label = current if current in list_agents() else "none selected"
        agents = [a for a in list_agents() if a != "fake"]
        buttons = [
            [
                InlineKeyboardButton(
                    f"{'✅ ' if a == current else ''}{a}", callback_data=f"version:{a}"
                )
            ]
            for a in agents
        ]
        await update.message.reply_text(  # type: ignore[union-attr]
            f"Current version: <code>{escape(current_label)}</code>\nChoose a version:",
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup(buttons),
        )

    @restricted
    async def _handle_version_callback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        query = update.callback_query
        if query is None:
            return
        # An inaccessible message (older than ~48h) carries no message_thread_id, so we
        # cannot tell which topic the button belongs to.  Guessing would write the
        # selection to the wrong conversation — exactly the leak this feature prevents —
        # and edit_message_text would raise on it anyway.  Answer exactly once on every
        # path: Telegram rejects a second answer for the same callback query.
        msg = update.effective_message
        if msg is None or update.effective_chat is None:
            await query.answer("That menu is too old — run /version again.", show_alert=True)
            return
        await query.answer()
        chat_id = update.effective_chat.id
        agent_name = query.data.split(":", 1)[1]  # type: ignore[union-attr]
        if agent_name not in list_agents():
            await query.edit_message_text("Unknown version.")
            return
        await self.set_agent_version(
            await get_context_id(chat_id, msg.message_thread_id), agent_name
        )
        await query.edit_message_text(
            f"Switched to <code>{escape(agent_name)}</code>.", parse_mode="HTML"
        )

    @restricted
    async def _handle_skills(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        all_skills = await asyncio.to_thread(load_skills)
        if not all_skills:
            await update.message.reply_text("No skills found.")  # type: ignore[union-attr]
            return
        buttons = [
            [InlineKeyboardButton(s.name, callback_data=f"skill:{s.name}")] for s in all_skills
        ]
        await update.message.reply_text(  # type: ignore[union-attr]
            "Choose a skill to inspect:",
            reply_markup=InlineKeyboardMarkup(buttons),
        )

    @restricted
    async def _handle_skills_callback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        query = update.callback_query
        if query is None:
            return
        await query.answer()
        skill_name = query.data.split(":", 1)[1]  # type: ignore[union-attr]
        skill_dir = SKILLS_DIR / skill_name
        if not skill_dir.exists():
            await query.edit_message_text(f"Skill '{skill_name}' not found.")
            return
        files = sorted(f for f in skill_dir.rglob("*") if f.is_file())
        if not files:
            await query.edit_message_text(f"Skill '{skill_name}' has no files.")
            return
        await query.edit_message_text(
            f"Sending {len(files)} file(s) for skill <code>{escape(skill_name)}</code>:",
            parse_mode="HTML",
        )
        msg = update.effective_message
        for f in files:
            file_bytes = await asyncio.to_thread(f.read_bytes)
            rel = f.relative_to(skill_dir)
            await msg.reply_document(  # type: ignore[union-attr]
                document=io.BytesIO(file_bytes), filename=str(rel)
            )

    @restricted
    async def _handle_prompt(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        context_id = await get_context_id(chat_id, update.effective_message.message_thread_id)  # type: ignore[union-attr]
        prompt_text = await self.session_prompt(context_id, "telegram")
        if not prompt_text:
            await update.message.reply_text("This chat's agent has no system prompt.")  # type: ignore[union-attr]
            return
        file = io.BytesIO(prompt_text.encode())
        file.name = "system_prompt.txt"
        await update.message.reply_document(document=file, filename="system_prompt.txt")  # type: ignore[union-attr]

    @restricted
    async def _handle_context_id(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        topic_id = update.message.message_thread_id  # type: ignore[union-attr]
        context_id = await get_context_id(chat_id, topic_id)
        await update.message.reply_text(  # type: ignore[union-attr]
            f"<code>{escape(context_id)}</code>",
            parse_mode="HTML",
        )

    @restricted
    async def _handle_throttle(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        topic_id = update.effective_message.message_thread_id  # type: ignore[union-attr]
        context_id = await get_context_id(chat_id, topic_id)
        reply = update.effective_message.reply_text  # type: ignore[union-attr]

        if not context.args:
            await reply(f"Live location throttle: {await self.location_throttle(context_id)}s")
            return

        try:
            seconds = int(context.args[0])
        except ValueError:
            await reply("Usage: /throttle <seconds>")
            return
        if seconds < 60:
            await reply("Minimum throttle is 60 seconds.")
            return

        await self.set_location_throttle(context_id, seconds)
        await reply(f"Live location throttle set to {seconds}s.")

    @restricted
    async def _handle_consolidate(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text("Running memory consolidation...")  # type: ignore[union-attr]
        try:
            ran = await job_runner.run("dream_light")
            msg = "Done." if ran else "Nothing to consolidate — no notes."
            await update.message.reply_text(msg)  # type: ignore[union-attr]
        except Exception:
            logger.exception("Manual consolidation failed")
            await update.message.reply_text("Consolidation failed — check logs.")  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Approval handlers (Slices 4 & 5)
    # ------------------------------------------------------------------

    @restricted
    async def _handle_approval_callback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle user tapping Run Once / Allow Always / Deny on an approval prompt.

        The turn's own stream rewrites the prompt once the waiting tool has the answer.
        """
        query = update.callback_query
        if query is None:
            return
        await query.answer()
        chat_id = update.effective_chat.id  # type: ignore[union-attr]

        # callback_data: "ap:{approval id}:{o|a|d}"
        parts = (query.data or "").split(":")
        decision = _APPROVAL_CODES.get(parts[2]) if len(parts) == 3 else None
        pending = pending_approvals.get(parts[1]) if decision is not None else None
        if pending is None:
            # Already answered, timed out, stopped, or asked before a restart.
            await query.edit_message_text(_APPROVAL_GONE)
            return
        if not pending.context_id.startswith(f"tg-{chat_id}-"):
            await query.edit_message_text("❌ Unauthorized.")
            return
        if not pending_approvals.resolve(pending.id, decision):  # type: ignore[arg-type]
            await query.edit_message_text(_APPROVAL_GONE)

    @restricted
    async def _handle_approvals(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """List saved approval rules with per-rule Revoke buttons."""
        rules = list_approvals()
        if not rules:
            await update.message.reply_text("No saved approval rules.")  # type: ignore[union-attr]
            return
        lines = []
        buttons = []
        for i, rule in enumerate(rules, start=1):
            tool = rule.tool
            target = rule.target
            pattern = rule.pattern
            lines.append(
                f"{i}. <code>{escape(tool)}</code> @ <code>{escape(target)}</code>"
                f": <code>{escape(pattern)}</code>"
            )
            buttons.append(
                [InlineKeyboardButton(f"Revoke #{i}", callback_data=f"approval_revoke:{i - 1}")]
            )
        text = "Saved approval rules:\n\n" + "\n".join(lines)
        await update.message.reply_text(  # type: ignore[union-attr]
            text,
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup(buttons),
            link_preview_options=_NO_PREVIEW,
        )

    @restricted
    async def _handle_approvals_revoke_callback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle user tapping Revoke on an approval rule."""
        query = update.callback_query
        if query is None:
            return
        await query.answer()
        parts = (query.data or "").split(":", 1)
        if len(parts) != 2:
            return
        try:
            index = int(parts[1])
            revoke_approval(index)
            await query.edit_message_text(f"Rule #{index + 1} revoked.")
        except (ValueError, IndexError):
            await query.edit_message_text(
                "Could not revoke rule — it may have already been removed."
            )

    @restricted
    async def _secret_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        msg = await update.message.reply_text("Enter secret name:")  # type: ignore[union-attr]
        context.user_data["secret_msgs"] = [update.message.message_id, msg.message_id]  # type: ignore[union-attr]
        return _SECRET_NAME

    async def _secret_got_name(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        context.user_data["secret_name"] = update.message.text  # type: ignore[union-attr]
        context.user_data["secret_msgs"].append(update.message.message_id)  # type: ignore[union-attr]
        msg = await update.message.reply_text("Enter secret value:")  # type: ignore[union-attr]
        context.user_data["secret_msgs"].append(msg.message_id)
        return _SECRET_VALUE

    async def _secret_got_value(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        context.user_data["secret_msgs"].append(update.message.message_id)  # type: ignore[union-attr]
        name = context.user_data["secret_name"]
        value = update.message.text  # type: ignore[union-attr]
        result = await asyncio.to_thread(
            subprocess.run, ["hushed", "add", name, value], capture_output=True, text=True
        )
        chat_id = update.effective_chat.id  # type: ignore[union-attr]
        for msg_id in context.user_data.pop("secret_msgs", []):
            try:
                await context.bot.delete_message(chat_id=chat_id, message_id=msg_id)
            except Exception:
                pass
        if result.returncode == 0:
            await update.effective_chat.send_message(f"Secret {name} stored.")  # type: ignore[union-attr]
        else:
            logger.error("hushed add failed: %s", result.stderr)
            await update.effective_chat.send_message(f"Failed to store secret {name}.")  # type: ignore[union-attr]
        return ConversationHandler.END

    @restricted
    async def _cancel_sign_ins(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """/cancel from a user signing in there: ends the Claude and Codex sign-ins."""
        if update.message is not None:
            await self.cancel_claude_login(update.message)
            await self.cancel_codex_login(update.message)

    async def _secret_cancel(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> int:
        context.user_data.pop("secret_name", None)
        context.user_data.pop("secret_msgs", None)
        await update.message.reply_text("Cancelled.")  # type: ignore[union-attr]
        return ConversationHandler.END

    async def _secret_timeout(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> int:
        context.user_data.pop("secret_name", None)
        context.user_data.pop("secret_msgs", None)
        return ConversationHandler.END


# ---------------------------------------------------------------------------
# Module-level helpers called from FastAPI lifespan
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Private utilities
# ---------------------------------------------------------------------------


def _render_tool_lines(entries: list[_ToolEntry], spin_tick: int) -> str:
    """Render the rolling tool list as plain text.

    Truncates oldest *entries* (keeping each subagent header attached to its
    children) and caps the nested sub-lines per subagent block so a busy
    subagent can never push its own ``Agent()`` header out of view.
    """
    spinner = _SPINNER[spin_tick % len(_SPINNER)]
    visible = entries
    hidden = 0
    if len(entries) > _MAX_TOOL_ENTRIES:
        hidden = len(entries) - _MAX_TOOL_ENTRIES
        visible = entries[-_MAX_TOOL_ENTRIES:]

    lines: list[str] = [f"…+{hidden} more"] if hidden else []
    for entry in visible:
        args_part = f"({entry.args_preview})" if entry.args_preview else "()"
        if entry.stopped:
            icon = "⏹"
        elif entry.done:
            icon = "🔴" if entry.error else "🟢"
        else:
            icon = spinner
        lines.append(f"{icon} {entry.label}{args_part}")
        if entry.sub_lines:
            subs = entry.sub_lines
            if len(subs) > _MAX_SUBLINES:
                lines.append(f"   ↳ …+{len(subs) - _MAX_SUBLINES} more")
                subs = subs[-_MAX_SUBLINES:]
            lines.extend(f"   ↳ {s}" for s in subs)
    return "\n".join(lines)


def _flood_wait(retry_state: RetryCallState) -> float:
    exc = retry_state.outcome.exception()
    return exc.retry_after if isinstance(exc, RetryAfter) else 2.0 * retry_state.attempt_number


@retry(
    # As _upload: never resend what Telegram refused, nor what timed out (it may have arrived).
    retry=retry_if_exception_type((RetryAfter, NetworkError))
    & retry_if_not_exception_type((BadRequest, TimedOut)),
    stop=stop_after_attempt(3),
    wait=_flood_wait,
    reraise=True,
)
async def _reply_text_with_retry(msg: Message, text: str, **kwargs) -> Message:
    """Send a reply with automatic retry on transient Telegram errors."""
    return await msg.reply_text(text, do_quote=False, **kwargs)


@retry(
    # Flood control only: a timed-out send may have arrived, and resending duplicates it.
    retry=retry_if_exception_type(RetryAfter),
    stop=stop_after_attempt(3),
    wait=_flood_wait,
    reraise=True,
)
async def _send_with_retry(bot, **kwargs) -> Message:
    """``bot.send_message``, waiting out the flood control Telegram asks for."""
    return await bot.send_message(**kwargs)


@retry(
    retry=retry_if_exception_type(RetryAfter),
    stop=stop_after_attempt(3),
    wait=_flood_wait,
    reraise=True,
)
async def _edit_with_retry(message: Message, text: str, **kwargs) -> None:
    """``message.edit_text``, waiting out the flood control Telegram asks for."""
    await message.edit_text(text, **kwargs)


async def _finish_preview(preview: Message, html: str, plain: str, *, shows_all: bool) -> bool:
    """Edit the streamed *preview* into its final *html* (*plain* if Telegram refuses the
    formatting). True when the preview now holds that text: the edit went through, or
    Telegram calls it "not modified". After any other failure the preview may be stale
    (a throttled one holds the beginning, a long one only the tail), so the text must be
    sent anew, unless the preview already shows the whole reply (*shows_all*)."""
    for text, formatting in ((html, {"parse_mode": "HTML"}), (plain, {})):
        try:
            await _edit_with_retry(preview, text, link_preview_options=_NO_PREVIEW, **formatting)
            return True
        except BadRequest as e:
            if "message is not modified" in str(e).lower():  # it already shows this text
                return True
            logger.warning("Final edit refused", exc_info=True)
        except Exception:  # timed out, network, flood control outlasting the retries
            logger.warning("Final edit failed, preview shows all: %s", shows_all, exc_info=True)
            return shows_all
    return False


async def _close_approval_prompt(prompt: Message, text: str) -> None:
    """Replace an approval prompt (and its buttons) with how it ended."""
    try:
        await prompt.edit_text(text)
    except Exception:
        logger.debug("approval prompt edit failed", exc_info=True)


async def _deliver_file(
    bot, chat_id: int, topic_id: int | None, file: FileEmitted, *, silent: bool
) -> Message | None:
    """Send *file* and return the message it went out as; if that fails, tell the chat
    instead of dropping it silently, and return None."""
    try:
        return await _send_file(bot, chat_id, topic_id, file, silent=silent)
    except Exception:
        logger.warning(
            "file send failed id=%s type=%s", file.file_id, file.media_type, exc_info=True
        )
        with contextlib.suppress(Exception):
            await bot.send_message(
                chat_id=chat_id,
                text=_FILE_SEND_FAILED.format(filename=file.filename),
                message_thread_id=topic_id,
            )
        return None


async def _send_file(
    bot, chat_id: int, topic_id: int | None, file: FileEmitted, *, silent: bool
) -> Message:
    """Send *file* the way its media type shows best: as a photo, voice note, audio,
    video, animation or document.  A file Telegram refuses in that form (a photo too
    large, say) goes again as a document."""
    data = await asyncio.to_thread(file.path.read_bytes)
    method, field = _send_method(file.media_type)
    kwargs = {
        "chat_id": chat_id,
        "caption": file.caption[: MessageLimit.CAPTION_LENGTH] or None,
        "message_thread_id": topic_id,
        "disable_notification": silent,
        "filename": file.filename,
    }
    try:
        return await _upload(getattr(bot, method), **{field: data}, **kwargs)
    except BadRequest:
        if method == "send_document":
            raise
        logger.info("%s refused id=%s, sending as a document", method, file.file_id)
        return await _upload(bot.send_document, document=data, **kwargs)


@retry(
    # BadRequest is a NetworkError too, but resending what Telegram refused never helps;
    # nor is a timed-out upload retried, as Telegram may have received it all the same.
    retry=retry_if_exception_type((RetryAfter, NetworkError))
    & retry_if_not_exception_type((BadRequest, TimedOut)),
    stop=stop_after_attempt(3),
    wait=_flood_wait,
    reraise=True,
)
async def _upload(send: Callable[..., Awaitable[Message]], **kwargs) -> Message:
    return await send(**kwargs)


def _send_method(media_type: str) -> tuple[str, str]:
    """The Bot API method for *media_type*, and its file parameter."""
    if media_type in _PHOTO_TYPES:
        return "send_photo", "photo"
    if media_type == "image/gif":
        return "send_animation", "animation"
    if media_type in ("audio/ogg", "audio/opus"):
        return "send_voice", "voice"
    if media_type.startswith("audio/"):
        return "send_audio", "audio"
    if media_type in ("video/mp4", "video/quicktime"):
        return "send_video", "video"
    return "send_document", "document"


async def _typing_loop(
    update: Update, stop_event: asyncio.Event, paused: Callable[[], bool] = lambda: False
) -> None:
    chat_id = update.effective_chat.id  # type: ignore[union-attr]
    topic_id = update.effective_message.message_thread_id  # type: ignore[union-attr]
    while not stop_event.is_set():
        if not paused():
            await update.get_bot().send_chat_action(
                chat_id=chat_id, action=ChatAction.TYPING, message_thread_id=topic_id
            )
        try:
            await asyncio.wait_for(asyncio.shield(stop_event.wait()), timeout=4.0)
        except TimeoutError:
            pass


_TELEGRAM_TAGS = {"b", "strong", "i", "em", "code", "pre", "a", "s", "u", "span", "blockquote"}
_BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "td", "th"}


class _TelegramSanitizer(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._out: list[str] = []
        self._open: list[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in _TELEGRAM_TAGS:
            attr_str = ""
            if tag == "a":
                href = next((v for k, v in attrs if k == "href"), None)
                if href:
                    attr_str = f' href="{href}"'
            elif tag == "span":
                cls = next((v for k, v in attrs if k == "class"), None)
                if cls:
                    attr_str = f' class="{cls}"'
            self._out.append(f"<{tag}{attr_str}>")
            self._open.append(tag)
        elif tag in _BLOCK_TAGS or tag == "br":
            self._out.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _TELEGRAM_TAGS:
            if self._open and self._open[-1] == tag:
                self._out.append(f"</{tag}>")
                self._open.pop()
        elif tag in _BLOCK_TAGS:
            self._out.append("\n")

    def handle_data(self, data: str) -> None:
        self._out.append(escape(data))

    def handle_entityref(self, name: str) -> None:
        self._out.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._out.append(f"&#{name};")

    def result(self) -> str:
        for tag in reversed(self._open):
            self._out.append(f"</{tag}>")
        return re.sub(r"\n{3,}", "\n\n", "".join(self._out)).strip()


def _table_to_pre(match: re.Match) -> str:
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", match.group(0), re.DOTALL)
    parsed = []
    for row in rows:
        cells = re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.DOTALL)
        parsed.append([re.sub(r"<[^>]+>", "", c).strip() for c in cells])
    if not parsed or not parsed[0]:
        return ""
    col_count = len(parsed[0])
    widths = [max(len(r[i]) if i < len(r) else 0 for r in parsed) for i in range(col_count)]
    lines = []
    for i, row in enumerate(parsed):
        cells = row[:col_count] + [""] * (col_count - len(row))
        lines.append("  ".join(cell.ljust(widths[j]) for j, cell in enumerate(cells)))
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "<pre>" + "\n".join(lines) + "</pre>"


def _to_html(text: str) -> str:
    html = md.markdown(text, extensions=["fenced_code", "tables"])
    html = re.sub(r"<table[^>]*>.*?</table>", _table_to_pre, html, flags=re.DOTALL)
    sanitizer = _TelegramSanitizer()
    sanitizer.feed(html)
    return sanitizer.result()


def _draft_preview(text: str) -> str:
    """Return *text* trimmed to fit a single Telegram message, keeping the tail.

    Streaming previews (sendMessageDraft and live editMessageText) must never
    exceed the message length limit.  The final response is chunked separately
    via ``_chunk``, so showing only the most recent characters here is fine.
    """
    if len(text) <= _TG_MAX_LEN:
        return text
    return "…" + text[-(_TG_MAX_LEN - 1) :]


def _chunk(text: str) -> list[str]:
    """Split text into chunks that fit within Telegram's message length limit.

    Prefers splitting at paragraph boundaries, then line boundaries, then
    hard-cuts at the limit as a last resort.
    """
    if len(text) <= _TG_MAX_LEN:
        return [text]
    chunks: list[str] = []
    remaining = text
    while len(remaining) > _TG_MAX_LEN:
        split = remaining.rfind("\n\n", 0, _TG_MAX_LEN)
        if split == -1:
            split = remaining.rfind("\n", 0, _TG_MAX_LEN)
        if split == -1:
            split = _TG_MAX_LEN
        chunks.append(remaining[:split].strip())
        remaining = remaining[split:].strip()
    if remaining:
        chunks.append(remaining)
    return [c for c in chunks if c]


_TG_THREAD_RE = re.compile(r"^tg-(-?\d+)-(?:topic-(\d+)|\d+)$")


def _parse_context_id(context_id: str) -> tuple[int, int | None]:
    """Parse a Telegram thread ID into ``(chat_id, topic_id | None)``.

    Accepts both DM format ``tg-{chat_id}-{session}`` and topic format
    ``tg-{chat_id}-topic-{topic_id}``.  Raises ValueError for unrecognised formats.
    """
    m = _TG_THREAD_RE.match(context_id)
    if not m:
        raise ValueError(f"Unparseable Telegram thread ID: {context_id!r}")
    chat_id = int(m.group(1))
    topic_id = int(m.group(2)) if m.group(2) is not None else None
    return chat_id, topic_id


def _topic_link(chat_id: int, topic_id: int) -> str:
    """The t.me link of a forum topic: its supergroup's id without the ``-100``."""
    return f"https://t.me/c/{str(chat_id).removeprefix('-100')}/{topic_id}"


def _forward_sender(msg: Message) -> str | None:
    """Return a human-readable sender name for a forwarded message, or None."""
    match msg.forward_origin:
        case None:
            return None
        case MessageOriginUser(sender_user=user):
            return user.full_name
        case MessageOriginHiddenUser(sender_user_name=name):
            return name
        case MessageOriginChat(sender_chat=chat):
            return chat.title or chat.username
        case MessageOriginChannel(chat=chat):
            return chat.title or chat.username
        case _:
            return None


def _location_content(msg: Message) -> LocationContent:
    """Translate a Telegram location message into the interface-agnostic LocationContent."""
    location = msg.location
    # live_period is int seconds today, timedelta under PTB_TIMEDELTA=true.
    period = location.live_period  # type: ignore[union-attr]
    if isinstance(period, timedelta):
        period = int(period.total_seconds())
    # date stays at the original send time across edits, so it anchors the expiry;
    # edit_date advances with each update, so it orders them.
    reported = msg.edit_date or msg.date
    return LocationContent(
        latitude=location.latitude,  # type: ignore[union-attr]
        longitude=location.longitude,  # type: ignore[union-attr]
        live_period=period,
        sent_at=msg.date.timestamp() if msg.date else None,
        reported_at=reported.timestamp() if reported else None,
        sender_name=msg.from_user.full_name if msg.from_user else None,
    )


@dataclass(frozen=True)
class _Media:
    """A file in a Telegram message: the object to download it from, and what it is."""

    source: Any  # PhotoSize, Voice, Audio, Video, VideoNote, Animation, Sticker, Document
    filename: str
    mime_type: str
    transcribe: bool = False


def _media_of(msg: Message) -> _Media | None:
    """The file *msg* carries, if any.  Animation comes before document: an animation
    message carries both."""
    if msg.voice:
        return _Media(msg.voice, "voice.ogg", msg.voice.mime_type or "audio/ogg", transcribe=True)
    if msg.audio:
        return _Media(
            msg.audio, msg.audio.file_name or "audio.mp3", msg.audio.mime_type or "audio/mpeg"
        )
    if msg.photo:
        return _Media(msg.photo[-1], "photo.jpg", "image/jpeg")
    if msg.video:
        return _Media(
            msg.video, msg.video.file_name or "video.mp4", msg.video.mime_type or "video/mp4"
        )
    if msg.video_note:
        return _Media(msg.video_note, "video_note.mp4", "video/mp4")
    if msg.animation:
        name = msg.animation.file_name or "animation.mp4"
        return _Media(msg.animation, name, msg.animation.mime_type or "video/mp4")
    if msg.sticker:
        if msg.sticker.is_video:
            return _Media(msg.sticker, "sticker.webm", "video/webm")
        if msg.sticker.is_animated:
            return _Media(msg.sticker, "sticker.tgs", "application/x-tgsticker")
        return _Media(msg.sticker, "sticker.webp", "image/webp")
    if msg.document:
        name = msg.document.file_name or "document"
        mime = msg.document.mime_type
        if not mime or mime == "application/octet-stream":
            mime = guess_media_type(name)
        return _Media(msg.document, name, mime)
    return None


async def _download(media: _Media) -> ContentPart:
    """Download *media* into the inbox.  A file over the Bot API's download limit
    becomes a note saying so, so the agent can tell the user."""
    try:
        tg_file = await media.source.get_file()
    except BadRequest as e:
        if "too big" not in str(e).lower():
            raise
        logger.info("telegram file too big to download name=%s", media.filename)
        return TextContent(text=USER_FILE_TOO_LARGE.format(filename=media.filename))
    data = await tg_file.download_as_bytearray()  # bytes-like; no second copy
    return await store_file(data, media.filename, media.mime_type, transcribe=media.transcribe)


def _can_create_topics(me: ChatMember) -> bool:
    """Whether the bot, as *me* in a forum, may create topics there: createForumTopic
    needs its owner or an admin with the right, whatever members may do."""
    if isinstance(me, ChatMemberOwner):
        return True
    if isinstance(me, ChatMemberAdministrator):
        return bool(me.can_manage_topics)
    return False


def _is_member(member: ChatMember) -> bool:
    """Whether *member* is in the chat now: a restricted user only while ``is_member``."""
    if isinstance(member, ChatMemberRestricted):
        return member.is_member
    return member.status in (
        ChatMemberStatus.OWNER,
        ChatMemberStatus.ADMINISTRATOR,
        ChatMemberStatus.MEMBER,
    )
