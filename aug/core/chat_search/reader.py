"""Reading a chat page by page, straight from the database (no index needed).

A page is consecutive messages up to ``PAGE_CHARS``; its tokens continue from its first
and last message, so pages never overlap.  A token is ``<direction><event id>.<tag>``:
``b`` the page ending just before that event, ``a`` the one starting just after it,
``c`` the one around it; the tag is the first 8 hex digits of the chat id's SHA-256.
On every read the tag must be the chat's and the event one of its messages.
"""

import hashlib
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass

from aug.core.chat_search.messages import MESSAGE_KINDS, Line, TurnTracker, line_of
from aug.core.chat_search.types import BadPageToken, ChatNotFound, ChatPage, Message
from aug.core.prompts import CHAT_MESSAGE_TRUNCATED
from aug.storage import events
from aug.storage.events import Event

PAGE_CHARS = 32_000  # about 8k tokens
READ_BATCH = 200  # events read at a time while filling a page

_TOKEN = re.compile(r"^([abc])(\d{1,19})\.([0-9a-f]{8})$")
_MAX_ID = 2**63 - 1  # the largest event id (a signed BIGINT)


async def read_conversation(conversation_id: str, page_token: str | None = None) -> ChatPage:
    """The page ``page_token`` names, else the chat's last.  Raises ChatNotFound for a
    chat with no messages, BadPageToken for a bad token."""
    if page_token is None:
        last = await _take(conversation_id, before_id=None)
        if not last.lines:
            raise ChatNotFound(conversation_id)
        return await _page(conversation_id, last, backward=True, at_end=True)
    direction, event_id = _decode(conversation_id, page_token)
    found = await events.get_many([event_id])
    anchor = line_of(found[0]) if found else None
    if anchor is None or anchor.conversation_id != events.storable_id(conversation_id):
        raise BadPageToken("its message is not in this chat")
    if direction == "b":
        side = await _take(conversation_id, before_id=event_id)
        return await _page(conversation_id, side, backward=True)
    if direction == "a":
        side = await _take(conversation_id, after_id=event_id)
        return await _page(conversation_id, side, backward=False)
    return await _around(conversation_id, anchor, found)


def page_token(conversation_id: str, direction: str, event_id: int) -> str:
    """The token of the page ``direction`` (``b``, ``a``, ``c``) of event ``event_id``."""
    return f"{direction}{event_id}.{_tag(conversation_id)}"


def to_message(line: Line, automatic: bool, text: str | None = None) -> Message:
    return Message(
        message_id=str(line.event_id),
        page_token=page_token(line.conversation_id, "c", line.event_id),
        role=line.role,
        sent_at=line.sent_at,
        text=line.text if text is None else text,
        automatic=automatic,
    )


@dataclass
class _Side:
    """Lines read one way from an anchor, the events read for them, and whether a line
    is left beyond them."""

    lines: list[Line]
    events: list[Event]
    more: bool


async def _around(conversation_id: str, anchor: Line, found: list[Event]) -> ChatPage:
    """``anchor`` (``found``: its event), then lines either side in turn while they fit."""
    event_id = anchor.event_id
    used = len(anchor.text)
    before = _Side([], [], False)
    after = _Side([], [], False)
    scans = {
        "b": _scan(conversation_id, before_id=event_id),
        "a": _scan(conversation_id, after_id=event_id),
    }
    sides = {"b": before, "a": after}
    open_sides = ["a", "b"]
    while open_sides:
        for key in list(open_sides):
            side = sides[key]
            line = await _next_line(scans[key], side)
            if line is None:
                open_sides.remove(key)
            elif used + len(line.text) > PAGE_CHARS:
                side.more = True
                open_sides.remove(key)
            else:
                side.lines.append(line)
                used += len(line.text)
    page = _Side(
        [*before.lines[::-1], anchor, *after.lines], [*before.events, *found, *after.events], False
    )
    return await _assemble(conversation_id, page, before.more, after.more)


async def _page(
    conversation_id: str, side: _Side, *, backward: bool, at_end: bool = False
) -> ChatPage:
    """A page read one way from its anchor; whether lines lie on its other side is
    asked of the database, unless ``at_end`` says it is the chat's last page."""
    if not side.lines:
        # Past the chat's start or end (a token from a page that was the last one).
        return ChatPage(messages=[], previous_page_token=None, next_page_token=None)
    if backward:
        side = _Side(side.lines[::-1], side.events, side.more)
        more_before = side.more
        more_after = not at_end and await _exists(conversation_id, after_id=side.lines[-1].event_id)
    else:
        more_after = side.more
        more_before = await _exists(conversation_id, before_id=side.lines[0].event_id)
    return await _assemble(conversation_id, side, more_before, more_after)


async def _assemble(
    conversation_id: str, page: _Side, more_before: bool, more_after: bool
) -> ChatPage:
    automatic = await _automatic(conversation_id, page)
    messages = [
        to_message(
            line,
            automatic[line.event_id],
            line.text
            if len(line.text) <= PAGE_CHARS
            else line.text[: PAGE_CHARS - len(CHAT_MESSAGE_TRUNCATED)] + CHAT_MESSAGE_TRUNCATED,
        )
        for line in page.lines
    ]
    first, last = page.lines[0].event_id, page.lines[-1].event_id
    return ChatPage(
        messages=messages,
        previous_page_token=page_token(conversation_id, "b", first) if more_before else None,
        next_page_token=page_token(conversation_id, "a", last) if more_after else None,
    )


async def _automatic(conversation_id: str, page: _Side) -> dict[int, bool]:
    """Each line's ``automatic``, from the events read for the page (in id order) and,
    for a session whose turn began before them, its last ``turn_started``."""
    tracker = TurnTracker()
    flags: dict[int, bool] = {}
    for event in sorted({e.id: e for e in page.events}.values(), key=lambda e: e.id):
        if event.kind != "turn_started" and not tracker.knows(
            event.conversation_id, event.context_id
        ):
            started = await events.last_turn_started(conversation_id, event.context_id, event.id)
            tracker.seed(started, event.conversation_id, event.context_id)
        flags[event.id] = tracker.automatic(event)
    return flags


async def _take(
    conversation_id: str, *, before_id: int | None = None, after_id: int | None = None
) -> _Side:
    """Lines from the anchor on, one way, while they fit in a page (the first always
    does)."""
    side = _Side([], [], False)
    used = 0
    scan = _scan(conversation_id, before_id=before_id, after_id=after_id)
    while (line := await _next_line(scan, side)) is not None:
        if side.lines and used + len(line.text) > PAGE_CHARS:
            side.more = True
            break
        side.lines.append(line)
        used += len(line.text)
    return side


async def _exists(
    conversation_id: str, *, before_id: int | None = None, after_id: int | None = None
) -> bool:
    scan = _scan(conversation_id, before_id=before_id, after_id=after_id)
    return await _next_line(scan, _Side([], [], False)) is not None


async def _next_line(scan: AsyncIterator[Event], side: _Side) -> Line | None:
    """The next line; every event read for it goes to ``side.events``."""
    async for event in scan:
        side.events.append(event)
        line = line_of(event)
        if line is not None:
            return line
    return None


async def _scan(
    conversation_id: str, *, before_id: int | None = None, after_id: int | None = None
) -> AsyncIterator[Event]:
    """The chat's message events from the anchor on, one way, a batch at a time."""
    while True:
        batch = await events.conversation_batch(
            conversation_id, MESSAGE_KINDS, READ_BATCH, before_id=before_id, after_id=after_id
        )
        for event in batch:
            yield event
        if len(batch) < READ_BATCH:
            return
        if after_id is not None:
            after_id = batch[-1].id
        else:
            before_id = batch[-1].id


def _decode(conversation_id: str, token: str) -> tuple[str, int]:
    match = _TOKEN.match(token.strip())
    if match is None:
        raise BadPageToken("it is malformed")
    direction, event_id, tag = match.groups()
    if tag != _tag(conversation_id):
        raise BadPageToken("it belongs to another chat")
    if not 1 <= int(event_id) <= _MAX_ID:
        raise BadPageToken("it names no message")
    return direction, int(event_id)


def _tag(conversation_id: str) -> str:
    return hashlib.sha256(events.storable_id(conversation_id).encode()).hexdigest()[:8]
