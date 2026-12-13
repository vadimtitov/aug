"""Chat search over an in-memory BM25 index (tantivy), rebuilt from ``events`` at
startup (docs/design/chat-search.md).  Invariants:

- The listeners only enqueue.  One worker task owns the index: it builds it (in a
  thread; nothing else touches the index until then), then applies the queue on the
  event loop, at most ``STEP_EVENTS`` a step, each committed, so a search (on the loop
  too) never sees a step half done and never waits for the queue.
- Each event is ingested once (``_seen``: every id fed, document or not), however and
  in whatever order it arrives; one that fails to index is logged, never marked seen.
- Nothing derived rewinds for a late event: each ``_Chat`` field is an extreme, and
  ``automatic`` the session's turn at the event's id.
- A title notification only names the chat: the worker reads its title again.
"""

import asyncio
import logging
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import tantivy

from aug.core.chat_search.analysis import Analyzer, normalize, words
from aug.core.chat_search.messages import MESSAGE_KINDS, TurnTracker, line_of
from aug.core.chat_search.reader import to_message
from aug.core.chat_search.types import ChatHit, ChatIndexBuilding
from aug.storage import conversations, events
from aug.storage.events import Event

logger = logging.getLogger(__name__)

# The chat's URL on its platform: (interface name, conversation id) → link or None.
LinkResolver = Callable[[str, str], Awaitable[str | None]]

TITLE_WEIGHT = 2.0  # a title's score counts this much against a message's
AUTOMATIC_FACTOR = 0.5  # an automatic message counts this much of its score
# A chat scores its best message + this * its second + this**2 * its third.
MATCH_DECAY = 0.5
MATCHES_PER_CHAT = 3
MESSAGE_HITS = 200  # best messages a search groups into chats
TITLE_HITS = 100  # best titles a search looks at
EXCERPT_CHARS = 300  # about, of which about EXCERPT_LEAD before the match
EXCERPT_LEAD = 100
FALLBACK_TITLE_CHARS = 60  # a title made from the first user message
BUILD_BATCH = 500  # events the build reads at a time
STEP_EVENTS = 100  # events the worker applies before letting the loop run
LINK_SECONDS = 3.0

_MESSAGE = "m"
_TITLE = "t"
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass
class _Chat:
    """A chat besides its documents, each field the extreme of what was fed.  A chat
    a search shows has messages, so its ``last_active`` is one's."""

    message_count: int = 0
    last_active: datetime = _EPOCH
    first_user: tuple[int, str] | None = None  # (event id, text): its lowest-id user message
    interface: tuple[int, str] | None = None  # (event id, name): its newest turn_started's


@dataclass(frozen=True)
class _View:
    title: str
    last_active: datetime
    message_count: int
    interface: str | None


@dataclass(frozen=True)
class _Hit:
    event_id: int
    conversation_id: str
    automatic: bool
    at: int  # microseconds since the epoch
    score: float


# What the worker is given: events stored, or a chat whose title may have changed.
_Item = list[Event] | str
_Chosen = list[tuple[str, list[_Hit]]]


class BM25ChatSearch:
    """``start()`` once the database is open; ``close()`` before it goes."""

    def __init__(self, languages: Iterable[str], link: LinkResolver | None = None) -> None:
        self._analyzer = Analyzer(languages)
        self._link = link
        builder = tantivy.SchemaBuilder()
        builder.add_text_field("kind", stored=True, tokenizer_name="raw", index_option="basic")
        builder.add_text_field(
            "conversation_id", stored=True, tokenizer_name="raw", index_option="basic"
        )
        builder.add_integer_field("event_id", stored=True, indexed=True, fast=True)
        builder.add_integer_field("at", stored=True, indexed=True, fast=True)
        builder.add_integer_field("automatic", stored=True)
        builder.add_text_field("text", tokenizer_name="whitespace", index_option="freq")
        builder.add_text_field("title", tokenizer_name="whitespace", index_option="freq")
        self._schema = builder.build()
        self._index = tantivy.Index(self._schema)
        # Reloaded by hand after each commit: tantivy's own reload on commit makes a
        # reload() wait for it now and then, ~100 ms with the event loop blocked.
        self._index.config_reader(reload_policy="manual")
        self._writer = self._index.writer(heap_size=32_000_000, num_threads=1)
        self._queue: asyncio.Queue[_Item] = asyncio.Queue()
        self._built = asyncio.Event()  # set once the build is over, done or failed
        self._thread: asyncio.Future[None] | None = None  # the build's work in its thread
        self._ready = False
        self._failed = False
        self._closed = False
        self._seen: set[int] = set()
        self._tracker = TurnTracker()
        self._chats: dict[str, _Chat] = defaultdict(_Chat)
        self._titles: dict[str, str] = {}
        self._worker: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Listen to the writes, then build the index in the background."""
        events.add_listener(self._heard_events)
        conversations.add_title_listener(self._heard_title)
        self._worker = asyncio.get_running_loop().create_task(self._work(), name="chat-index")

    async def close(self) -> None:
        self._closed = True
        self._stop_listening()
        if self._worker is not None and not self._worker.done():
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)
        if self._thread is not None:
            await asyncio.gather(self._thread, return_exceptions=True)

    async def search(
        self, query: str, start_date: date | None, end_date: date | None, limit: int
    ) -> list[ChatHit]:
        # TODO(multi-user): restrict to the chats of the user asking.
        if self._closed or (self._ready and (self._worker is None or self._worker.done())):
            raise RuntimeError("the chat index is not running")
        if self._failed:
            raise RuntimeError("the chat index failed to build at startup (see the log)")
        if not self._ready:
            raise ChatIndexBuilding()
        terms = list(dict.fromkeys(self._analyzer.terms(query)))
        period = (
            self._period(start_date, end_date)
            if start_date is not None or end_date is not None
            else None
        )
        searcher = self._index.searcher()
        if terms:
            chosen = self._best_chats(searcher, terms, period, limit)
        else:
            chosen = self._latest_chats(searcher, period, limit)
        # Taken before the await: the chats may change while their texts are read.
        views = {chat: self._view(chat) for chat, _ in chosen}
        return await self._hits(chosen, views, set(terms))

    # -- searching ------------------------------------------------------------------------

    def _best_chats(
        self,
        searcher: tantivy.Searcher,
        terms: list[str],
        period: tantivy.Query | None,
        limit: int,
    ) -> _Chosen:
        query = self._query(_MESSAGE, "text", terms, period)
        by_chat: dict[str, list[_Hit]] = defaultdict(list)
        for score, address in searcher.search(query, MESSAGE_HITS).hits:
            hit = self._hit(searcher, address, score)
            by_chat[hit.conversation_id].append(hit)
        scores: dict[str, float] = {}
        for chat, hits in by_chat.items():
            hits.sort(key=lambda h: h.score, reverse=True)
            scores[chat] = sum(h.score * MATCH_DECAY**i for i, h in enumerate(hits[:3]))
        title_query = self._query(_TITLE, "title", terms, None)
        for score, address in searcher.search(title_query, TITLE_HITS).hits:
            chat = searcher.doc(address).get_first("conversation_id")
            if chat in scores:
                scores[chat] += TITLE_WEIGHT * score
            elif period is None and self._chats.get(chat, _Chat()).message_count:
                # A title alone finds a chat only when no period restricts the messages.
                scores[chat] = TITLE_WEIGHT * score
        best = sorted(scores, key=lambda c: scores[c], reverse=True)[:limit]
        return [
            (chat, by_chat[chat][:MATCHES_PER_CHAT] or self._latest(searcher, chat, None)[::-1])
            for chat in best
        ]

    def _latest_chats(
        self, searcher: tantivy.Searcher, period: tantivy.Query | None, limit: int
    ) -> _Chosen:
        found = [(chat, self._latest(searcher, chat, period)) for chat in self._chats]
        found = [(chat, hits) for chat, hits in found if hits]
        found.sort(key=lambda item: (item[1][0].at, item[1][0].event_id), reverse=True)
        return [(chat, hits[::-1]) for chat, hits in found[:limit]]

    def _latest(
        self, searcher: tantivy.Searcher, chat: str, period: tantivy.Query | None
    ) -> list[_Hit]:
        """The chat's latest messages (in the period), newest by ``at`` then id: all
        tied with the oldest of the first few are read before sorting."""
        filters = [self._term("kind", _MESSAGE), self._term("conversation_id", chat)]
        if period is not None:
            filters.append(period)
        query = tantivy.Query.boolean_query([(tantivy.Occur.Must, f) for f in filters])
        result = searcher.search(query, MATCHES_PER_CHAT, order_by_field="at")
        if result.count > len(result.hits):
            oldest = searcher.doc(result.hits[-1][1]).get_first("at")
            newer = tantivy.Query.range_query(
                self._schema, "at", tantivy.FieldType.Integer, oldest, None
            )
            query = tantivy.Query.boolean_query(
                [(tantivy.Occur.Must, f) for f in [*filters, newer]]
            )
            result = searcher.search(query, searcher.search(query, 1).count)
        hits = [self._hit(searcher, address, 0.0) for _, address in result.hits]
        hits.sort(key=lambda h: (h.at, h.event_id), reverse=True)
        return hits[:MATCHES_PER_CHAT]

    def _query(
        self, kind: str, field: str, terms: list[str], period: tantivy.Query | None
    ) -> tantivy.Query:
        """Documents of ``kind`` with any of ``terms`` in ``field``, BM25-scored, and in
        ``period`` if given.  The filters score nothing."""
        anyterm = tantivy.Query.boolean_query(
            [(tantivy.Occur.Should, self._term(field, term, "freq")) for term in terms]
        )
        clauses = [(tantivy.Occur.Must, anyterm)]
        filters = [self._term("kind", kind), *([period] if period is not None else [])]
        clauses += [(tantivy.Occur.Must, tantivy.Query.const_score_query(f, 0.0)) for f in filters]
        return tantivy.Query.boolean_query(clauses)

    def _period(self, start_date: date | None, end_date: date | None) -> tantivy.Query:
        """Messages sent from ``start_date`` to ``end_date``, both whole days included.
        Days are UTC calendar days: the index keeps no time zone per message."""
        lower = _micros(start_date) if start_date is not None else None
        upper = _micros(end_date + timedelta(days=1)) - 1 if end_date is not None else None
        return tantivy.Query.range_query(
            self._schema, "at", tantivy.FieldType.Integer, lower, upper
        )

    def _hit(self, searcher: tantivy.Searcher, address: tantivy.DocAddress, score: float) -> _Hit:
        doc = searcher.doc(address)
        automatic = bool(doc.get_first("automatic"))
        return _Hit(
            event_id=doc.get_first("event_id"),
            conversation_id=doc.get_first("conversation_id"),
            automatic=automatic,
            at=doc.get_first("at"),
            score=score * AUTOMATIC_FACTOR if automatic else score,
        )

    def _term(self, field: str, value: object, option: str = "basic") -> tantivy.Query:
        """``option``: ``freq`` scores (BM25), ``basic`` only filters."""
        return tantivy.Query.term_query(self._schema, field, value, index_option=option)

    def _view(self, chat: str) -> _View:
        state = self._chats[chat]
        return _View(
            title=self._title(chat, state),
            last_active=state.last_active,
            message_count=state.message_count,
            interface=state.interface[1] if state.interface else None,
        )

    def _title(self, chat: str, state: _Chat) -> str:
        """Its title on its platform, else the start of its first user message, else its
        id.  The made-up title is never stored."""
        if title := self._titles.get(chat):
            return title
        if state.first_user is None or not state.first_user[1].strip():
            return chat
        flat = " ".join(state.first_user[1].split())
        if len(flat) <= FALLBACK_TITLE_CHARS:
            return flat
        return flat[: FALLBACK_TITLE_CHARS - 1].rstrip() + "…"

    # -- results (on the event loop) ----------------------------------------------------

    async def _hits(
        self, chosen: _Chosen, views: dict[str, _View], terms: set[str]
    ) -> list[ChatHit]:
        wanted = [hit.event_id for _, hits in chosen for hit in hits]
        found_lines = ((e.id, line_of(e)) for e in await events.get_many(wanted))
        lines = {event_id: line for event_id, line in found_lines if line is not None}
        links = await asyncio.gather(*(self._chat_link(chat, views[chat]) for chat, _ in chosen))
        return [
            ChatHit(
                chat_id=chat,
                title=views[chat].title,
                url=url,
                last_active=views[chat].last_active,
                message_count=views[chat].message_count,
                matches=[
                    to_message(line, h.automatic, self._excerpt(line.text, terms))
                    for h in hits
                    if (line := lines.get(h.event_id)) is not None
                ],
            )
            for (chat, hits), url in zip(chosen, links, strict=True)
        ]

    def _excerpt(self, text: str, terms: set[str]) -> str:
        """About ``EXCERPT_CHARS`` of ``text`` around the first word matching
        ``terms`` (its start if none does), ``…`` where it was cut."""
        text = normalize(text)
        if len(text) <= EXCERPT_CHARS:
            return text
        at = next(
            (pos for pos, word in words(text) if terms.intersection(self._analyzer.terms(word))),
            0,
        )
        start = max(0, min(at - EXCERPT_LEAD, len(text) - EXCERPT_CHARS))
        if start > 0:
            space = text.rfind(" ", start - 20, start + 1)
            start = space + 1 if space > 0 else start
        end = min(len(text), start + EXCERPT_CHARS)
        if end < len(text):
            space = text.rfind(" ", end - 20, end)
            end = space if space > start else end
        return (
            ("…" if start > 0 else "") + text[start:end].strip() + ("…" if end < len(text) else "")
        )

    async def _chat_link(self, chat: str, view: _View) -> str | None:
        if self._link is None or view.interface is None:
            return None
        try:
            return await asyncio.wait_for(self._link(view.interface, chat), LINK_SECONDS)
        except Exception as e:
            logger.debug("chat search: no link for %s: %r", chat, e)
            return None

    # -- the worker ---------------------------------------------------------------------

    def _heard_events(self, stored: Sequence[Event]) -> None:
        wanted = [event for event in stored if event.kind in MESSAGE_KINDS]
        if wanted:
            self._queue.put_nowait(wanted)

    def _heard_title(self, chat: str) -> None:
        self._queue.put_nowait(chat)

    async def _work(self) -> None:
        """Build the index, then apply what the listeners heard, a step at a time."""
        try:
            await self._build()
        except Exception:
            self._failed = True
            self._stop_listening()
            while not self._queue.empty():
                self._queue.get_nowait()
                self._queue.task_done()
            logger.exception("chat index build failed: search_chats stays unavailable")
            return
        finally:
            self._built.set()
        rest: list[_Item] = []  # what is left of an item split by the last step
        while True:
            if not rest:
                rest.append(await self._queue.get())
            items: list[_Item] = []
            room, finished = STEP_EVENTS, 0
            while room > 0 and (rest or not self._queue.empty()):
                item = rest.pop() if rest else self._queue.get_nowait()
                if not isinstance(item, str) and len(item) > room:
                    item, left = item[:room], item[room:]
                    rest.append(left)
                else:
                    finished += 1
                items.append(item)
                room -= 1 if isinstance(item, str) else len(item)
            try:
                self._apply(*await self._read(items))
            except Exception:
                logger.warning("chat index: %d update(s) not applied", len(items), exc_info=True)
            finally:
                for _ in range(finished):
                    self._queue.task_done()
            await asyncio.sleep(0)

    async def _build(self) -> None:
        """Every title, then every event, a batch at a time, each applied in a thread;
        what the listeners hear meanwhile waits in the queue."""
        started = asyncio.get_running_loop().time()
        await self._in_thread([], dict(await conversations.titles()))
        after = 0
        count = 0
        while batch := await events.batch_after(after, MESSAGE_KINDS, BUILD_BATCH):
            await self._in_thread(batch, {}, commit=False)
            after = batch[-1].id
            count += len(batch)
        await self._in_thread([], {})
        self._ready = True
        logger.info(
            "chat index built: %d events, %d chats in %.2fs",
            count,
            len(self._chats),
            asyncio.get_running_loop().time() - started,
        )

    async def _in_thread(
        self, stored: Sequence[Event], titles: dict[str, str | None], *, commit: bool = True
    ) -> None:
        """``_apply`` in a thread; ``close()`` waits for it even if this is cancelled."""
        self._thread = asyncio.ensure_future(
            asyncio.to_thread(self._apply, stored, titles, commit=commit)
        )
        await asyncio.shield(self._thread)

    async def _read(self, items: list[_Item]) -> tuple[list[Event], dict[str, str | None]]:
        """The events of ``items`` by id, and the committed titles of the chats named."""
        stored = sorted(
            (event for item in items if not isinstance(item, str) for event in item),
            key=lambda e: e.id,
        )
        titles: dict[str, str | None] = {}
        for chat in dict.fromkeys(item for item in items if isinstance(item, str)):
            try:
                found = await conversations.get(chat)
            except Exception:
                logger.warning("chat index: title of %s not read", chat, exc_info=True)
                continue
            titles[chat] = found.title if found is not None else None
        return stored, titles

    def _apply(
        self, stored: Sequence[Event], titles: dict[str, str | None], *, commit: bool = True
    ) -> None:
        """Index ``stored`` (in id order) and ``titles``, each failure logged and skipped."""
        for chat, title in titles.items():
            try:
                self._set_title(chat, title)
            except Exception:
                logger.warning("chat index: title of %s not indexed", chat, exc_info=True)
        for event in stored:
            try:
                self._add(event)
            except Exception:
                logger.warning("chat index: event %d not indexed", event.id, exc_info=True)
        if commit:
            self._writer.commit()
            self._index.reload()

    def _add(self, event: Event) -> None:
        """Index ``event``: its document is made before anything is marked, so a
        failure leaves it to a later delivery."""
        if event.id in self._seen:
            return
        automatic = self._tracker.automatic(event)  # the same answer however often fed
        line = line_of(event)
        if line is not None:
            doc = tantivy.Document()
            doc.add_text("kind", _MESSAGE)
            doc.add_text("conversation_id", event.conversation_id)
            doc.add_integer("event_id", event.id)
            doc.add_integer("at", _micros_of(line.sent_at))
            doc.add_integer("automatic", int(automatic))
            doc.add_text("text", " ".join(self._analyzer.terms(line.text)))
            self._writer.add_document(doc)
        self._seen.add(event.id)
        chat = self._chats[event.conversation_id]
        if event.kind == "turn_started" and event.data.get("interface"):
            if chat.interface is None or chat.interface[0] < event.id:
                chat.interface = (event.id, str(event.data["interface"]))
        if line is None:
            return
        chat.message_count += 1
        chat.last_active = max(chat.last_active, line.sent_at)
        if line.role == "user" and (chat.first_user is None or event.id < chat.first_user[0]):
            chat.first_user = (event.id, line.text)

    def _set_title(self, chat: str, title: str | None) -> None:
        if self._titles.get(chat) == (title or None):
            return
        terms = self._analyzer.terms(title) if title else []
        self._writer.delete_documents_by_query(
            tantivy.Query.boolean_query(
                [
                    (tantivy.Occur.Must, self._term("kind", _TITLE)),
                    (tantivy.Occur.Must, self._term("conversation_id", chat)),
                ]
            )
        )
        if title:
            self._titles[chat] = title
            doc = tantivy.Document()
            doc.add_text("kind", _TITLE)
            doc.add_text("conversation_id", chat)
            doc.add_text("title", " ".join(terms))
            self._writer.add_document(doc)
        else:
            self._titles.pop(chat, None)

    def _stop_listening(self) -> None:
        events.remove_listener(self._heard_events)
        conversations.remove_title_listener(self._heard_title)


def _micros(day: date) -> int:
    return _micros_of(datetime.combine(day, time(), tzinfo=UTC))


def _micros_of(at: datetime) -> int:
    return (at - _EPOCH) // timedelta(microseconds=1)
