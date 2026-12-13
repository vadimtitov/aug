"""What searching and reading chats returns, and how it fails."""

from datetime import date, datetime
from typing import Literal, Protocol

from pydantic import BaseModel

Role = Literal["user", "agent"]


class Message(BaseModel, frozen=True):
    """One message of a chat: what the user said or the agent answered."""

    message_id: str  # the event's id
    page_token: str  # opens read_chat on the page around this message
    role: Role
    sent_at: datetime
    text: str  # in search results: an excerpt around the match
    automatic: bool  # a scheduled or unattended run: nobody typed this turn


class ChatHit(BaseModel, frozen=True):
    """A chat a search found."""

    chat_id: str
    title: str
    url: str | None  # where this chat lives; None if the platform has no link
    last_active: datetime
    message_count: int  # user and agent messages
    matches: list[Message]  # ≤3 best matches; with no query: the latest in the period


class ChatPage(BaseModel, frozen=True):
    """Consecutive messages of a chat, about a page's worth."""

    messages: list[Message]
    previous_page_token: str | None  # None: this is the start of the chat
    next_page_token: str | None  # None: this is the end of the chat


class ChatSearch(Protocol):
    """Finds chats.  Raises ChatIndexBuilding while it cannot answer yet."""

    async def search(
        self, query: str, start_date: date | None, end_date: date | None, limit: int
    ) -> list[ChatHit]:
        """The ``limit`` chats best matching ``query`` (all words and their variants in
        one string; empty: every chat, most recently active first), best first.
        ``start_date``/``end_date`` (inclusive) restrict the messages searched."""
        ...


class ChatIndexBuilding(Exception):
    """The index is still being built."""


class ChatNotFound(Exception):
    """No chat has this id."""


class BadPageToken(Exception):
    """A page token that is malformed or belongs to another chat."""
