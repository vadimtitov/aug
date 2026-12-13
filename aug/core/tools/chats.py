"""search_chats and read_chat: thin wrappers over ``aug/core/chat_search`` (the
search is ``app.state.chat_search``).  Both answer JSON, or a short error."""

import json
import logging
from datetime import date

from langchain_core.tools import tool

from aug.core.chat_search.reader import read_conversation
from aug.core.chat_search.types import BadPageToken, ChatIndexBuilding, ChatNotFound, ChatSearch
from aug.core.prompts import (
    CHAT_READ_BAD_TOKEN,
    CHAT_READ_FAILED,
    CHAT_READ_UNKNOWN,
    CHAT_SEARCH_BAD_DATE,
    CHAT_SEARCH_BUILDING,
    CHAT_SEARCH_DATES_REVERSED,
    CHAT_SEARCH_FAILED,
    CHAT_SEARCH_UNAVAILABLE,
)
from aug.utils.app_ref import get_app

logger = logging.getLogger(__name__)

# Chats one search returns at most.
MAX_CHATS = 5


@tool
async def search_chats(
    query: str = "", start_date: str | None = None, end_date: str | None = None
) -> str:
    """Search all your chats with the user (this one included) for what was said.

    Search first, then call read_chat with a match's page_token to read the
    conversation around it.

    Args:
        query: The meaningful words, plus their variants in one string: synonyms,
            other languages, names, e.g. "insurance insure policy bike bicycle".
            Plain words only, no boolean syntax or quotes. Empty: every chat, most
            recently active first.
        start_date: "YYYY-MM-DD", inclusive. The dates filter messages, not chats:
            only messages sent in the period are searched or listed.
        end_date: "YYYY-MM-DD", inclusive.

    Returns JSON: up to 5 chats, best first, each with chat_id, title, url,
    last_active, message_count and up to 3 matches (message_id, page_token, role,
    sent_at, text: an excerpt, automatic). automatic=true marks scheduled runs
    nobody typed.
    """
    try:
        start = _date("start_date", start_date)
        end = _date("end_date", end_date)
    except ValueError as e:
        return str(e)
    if start is not None and end is not None and start > end:
        return CHAT_SEARCH_DATES_REVERSED.format(start=start, end=end)
    search = _search()
    if search is None:
        return CHAT_SEARCH_UNAVAILABLE
    try:
        hits = await search.search(query, start, end, MAX_CHATS)
    except ChatIndexBuilding:
        return CHAT_SEARCH_BUILDING
    except Exception as e:
        logger.exception("search_chats failed")
        return CHAT_SEARCH_FAILED.format(error=f"{type(e).__name__}: {e}")
    return json.dumps([hit.model_dump(mode="json") for hit in hits], ensure_ascii=False)


@tool
async def read_chat(chat_id: str, page_token: str | None = None) -> str:
    """Read a page (about 8k tokens) of consecutive messages from one chat.

    Args:
        chat_id: A chat_id from search_chats.
        page_token: A match's page_token from search_chats (the page around that
            message), or previous_page_token / next_page_token from an earlier page.
            None: the chat's last page.

    Returns JSON: messages (role user or agent; automatic=true: a scheduled run
    nobody typed), previous_page_token (None: the start of the chat) and
    next_page_token (None: its end). Pages never overlap. To
    read a whole chat, start with read_chat(chat_id) and follow previous_page_token
    until it is None; for a big chat, prefer handing that to a subagent.
    """
    try:
        page = await read_conversation(chat_id, page_token or None)
    except ChatNotFound:
        return CHAT_READ_UNKNOWN.format(chat_id=chat_id)
    except BadPageToken as e:
        return CHAT_READ_BAD_TOKEN.format(reason=e)
    except Exception as e:
        logger.exception("read_chat failed")
        return CHAT_READ_FAILED.format(error=f"{type(e).__name__}: {e}")
    return page.model_dump_json()


def _search() -> ChatSearch | None:
    app = get_app()
    return getattr(app.state, "chat_search", None) if app is not None else None


def _date(name: str, value: str | None) -> date | None:
    if value is None or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(CHAT_SEARCH_BAD_DATE.format(name=name, value=value)) from None
