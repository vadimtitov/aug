"""aug.core.chat_search — searching and reading past chats — and the search_chats /
read_chat tools, on SQLite and, when TEST_POSTGRES_URL is set, PostgreSQL.

Every chat id, user id and text here is invented."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest

from aug.core.chat_search import analysis as analysis_module
from aug.core.chat_search import bm25 as bm25_module
from aug.core.chat_search import reader as reader_module
from aug.core.chat_search.analysis import Analyzer
from aug.core.chat_search.bm25 import BM25ChatSearch
from aug.core.chat_search.reader import read_conversation
from aug.core.chat_search.types import BadPageToken, ChatIndexBuilding, ChatNotFound
from aug.core.prompts import CHAT_MESSAGE_TRUNCATED, CHAT_SEARCH_BUILDING
from aug.core.tools import chats as chats_tools
from aug.storage import Database, conversations, events

A = "tg--1001234567890-topic-7"
B = "tg--1001234567890-topic-8"
C = "rest-0f0f0f0f"
T0 = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)


async def put(
    chat: str, kind: str, text: str = "", *, ctx: str | None = None, at: datetime = T0, **data: Any
) -> int:
    """Store one event, stamped ``at``; its id."""
    fields = {"text": text, **data} if kind != "tool_started" else data
    if kind == "turn_started":
        fields.setdefault("interface", "telegram")
        fields.setdefault("attended", True)
    [stored] = await events.insert(
        [
            events.NewEvent(
                conversation_id=chat, context_id=ctx or f"{chat}-0", kind=kind, at=at, data=fields
            )
        ]
    )
    return stored.id


async def turn(chat: str, said: str, answer: str, *, at: datetime = T0, **started: Any) -> int:
    """A user message and its answer; the user message's id."""
    ctx = started.pop("ctx", None)
    first = await put(chat, "turn_started", said, ctx=ctx, at=at, **started)
    await put(chat, "turn_ended", answer, ctx=ctx, at=at + timedelta(seconds=5))
    return first


@pytest.fixture
async def search(store: Database) -> AsyncIterator[BM25ChatSearch]:
    found = BM25ChatSearch(["english", "russian"])
    yield found
    await found.close()


async def started(search: BM25ChatSearch) -> BM25ChatSearch:
    await search.start()
    await search._built.wait()
    assert search._ready
    return search


async def settled(search: BM25ChatSearch) -> None:
    """Wait for the worker to apply what the listeners heard (a search doesn't)."""
    await asyncio.wait_for(search._queue.join(), 5)


def chat_ids(hits) -> list[str]:
    return [h.chat_id for h in hits]


# ── analysis ─────────────────────────────────────────────────────────────────


def test_casefold_and_diacritics_are_ignored() -> None:
    analyzer = Analyzer([])
    assert set(analyzer.terms("Ёлка")) == set(analyzer.terms("елка"))
    assert set(analyzer.terms("Café")) == set(analyzer.terms("cafe"))
    assert set(analyzer.terms("ÜBER")) == set(analyzer.terms("uber"))


def test_inflected_forms_share_a_stem_in_every_configured_language() -> None:
    analyzer = Analyzer(["english", "german"])
    assert set(analyzer.terms("insurances")) & set(analyzer.terms("insured"))
    assert set(analyzer.terms("Versicherungen")) & set(analyzer.terms("Versicherung"))


def test_a_word_of_an_unconfigured_language_matches_itself_only() -> None:
    analyzer = Analyzer(["english"])
    assert "versicherungen" in analyzer.terms("Versicherungen")
    assert not set(analyzer.terms("Versicherungen")) & set(analyzer.terms("Versicherung"))


def test_an_unknown_language_is_skipped_with_a_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        analyzer = Analyzer(["klingonese", "english"])
    assert "klingonese" in caplog.text
    assert "run" in analyzer.terms("running")


def test_overlong_words_are_not_indexed() -> None:
    assert Analyzer([]).terms("short " + "x" * 65) == ["short"]


# ── search ───────────────────────────────────────────────────────────────────


async def test_the_chat_that_said_it_comes_first(search: BM25ChatSearch) -> None:
    await turn(A, "what should the garden fence cost", "about two hundred")
    await turn(B, "my bicycle insurance renews in march", "noted, the bicycle insurance")
    await turn(C, "the weather today", "sunny")
    await started(search)

    hits = await search.search("bicycle insured", None, None, 5)

    assert chat_ids(hits)[0] == B
    assert hits[0].matches and all(m.role in ("user", "agent") for m in hits[0].matches)
    assert hits[0].message_count == 2


async def test_query_syntax_is_searched_as_words(search: BM25ChatSearch) -> None:
    await turn(A, "the plan AND the budget", "ok")
    await started(search)

    for query in ['"plan', "title:plan", "(plan", "-plan", "plan*", "AND", 'a:b "(c) -d* OR']:
        await search.search(query, None, None, 5)
    assert chat_ids(await search.search('"plan:"*', None, None, 5)) == [A]


async def test_a_title_match_boosts_and_finds_a_chat_alone(search: BM25ChatSearch) -> None:
    await turn(A, "the trip to the coast", "booked")
    await turn(B, "the trip itinerary", "done")
    await turn(C, "groceries for the week", "listed")
    await conversations.set_title(B, "telegram", "Coast holiday")
    await conversations.set_title(C, "telegram", "Pantry planning")
    await started(search)

    assert chat_ids(await search.search("trip coast", None, None, 5))[0] == B
    [hit] = await search.search("pantry", None, None, 5)
    assert hit.chat_id == C and hit.title == "Pantry planning"
    assert [m.text for m in hit.matches] == ["groceries for the week", "listed"]


async def test_automatic_messages_rank_below_typed_ones(search: BM25ChatSearch) -> None:
    await turn(A, "remember the dentist appointment", "ok", attended=False)
    await turn(B, "remember the dentist appointment", "ok")
    await started(search)

    hits = await search.search("dentist", None, None, 5)

    assert chat_ids(hits) == [B, A]
    assert hits[1].matches[0].automatic and not hits[0].matches[0].automatic


async def test_at_most_five_chats_with_three_matches_each(search: BM25ChatSearch) -> None:
    for n in range(7):
        chat = f"rest-{n:08x}"
        for k in range(5):
            await turn(chat, f"lantern number {k}", "lantern lit")
    await started(search)

    hits = await search.search("lantern", None, None, 5)

    assert len(hits) == 5
    assert all(len(h.matches) == 3 for h in hits)


async def test_an_excerpt_is_cut_around_the_match(search: BM25ChatSearch) -> None:
    long = "filler words here " * 60 + "the zeppelin landed safely " + "more filler text " * 60
    await turn(A, long, "ok")
    await started(search)

    [hit] = await search.search("zeppelin", None, None, 5)

    text = hit.matches[0].text
    assert "zeppelin" in text
    assert text.startswith("…") and text.endswith("…")
    assert len(text) <= bm25_module.EXCERPT_CHARS + 2


async def test_dates_filter_messages_inclusively(search: BM25ChatSearch) -> None:
    await turn(A, "the orchard harvest", "ok", at=datetime(2026, 11, 1, 23, 59, tzinfo=UTC))
    await turn(B, "the orchard harvest", "ok", at=datetime(2026, 11, 3, 0, 0, tzinfo=UTC))
    await turn(C, "the orchard harvest", "ok", at=datetime(2026, 11, 4, 0, 0, tzinfo=UTC))
    await started(search)

    hits = await search.search("orchard", date(2026, 11, 1), date(2026, 11, 3), 5)
    assert sorted(chat_ids(hits)) == sorted([A, B])
    hits = await search.search("orchard", date(2026, 11, 2), None, 5)
    assert sorted(chat_ids(hits)) == sorted([B, C])
    assert chat_ids(await search.search("orchard", None, date(2026, 11, 1), 5)) == [A]


async def test_with_dates_a_title_alone_does_not_find_a_chat(search: BM25ChatSearch) -> None:
    await turn(A, "nothing relevant", "ok")
    await conversations.set_title(A, "telegram", "Violin lessons")
    await started(search)

    assert chat_ids(await search.search("violin", None, None, 5)) == [A]
    assert await search.search("violin", date(2026, 1, 1), date(2026, 12, 31), 5) == []


async def test_an_empty_query_lists_chats_by_recency_in_the_period(
    search: BM25ChatSearch,
) -> None:
    await turn(A, "first chat", "ok", at=T0)
    await turn(B, "second chat", "ok", at=T0 + timedelta(days=2))
    await turn(C, "third chat", "ok", at=T0 + timedelta(days=4))
    await turn(A, "first again", "ok", at=T0 + timedelta(days=6))
    await started(search)

    assert chat_ids(await search.search("", None, None, 5)) == [A, C, B]
    hits = await search.search("", T0.date(), (T0 + timedelta(days=3)).date(), 5)
    assert chat_ids(hits) == [B, A]
    assert [m.text for m in hits[1].matches] == ["first chat", "ok"]
    assert hits[1].last_active == T0 + timedelta(days=6, seconds=5)


async def test_a_new_event_is_searchable_after_it_is_written(search: BM25ChatSearch) -> None:
    await started(search)
    assert await search.search("harpsichord", None, None, 5) == []

    await turn(A, "tuning the harpsichord", "ok")
    await settled(search)

    assert chat_ids(await search.search("harpsichord", None, None, 5)) == [A]


async def test_an_event_written_during_the_build_is_found_once(
    search: BM25ChatSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    await turn(A, "early marmalade", "ok")
    read = events.batch_after
    calls = 0

    async def slow_batch(after_id: int, kinds, limit: int):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Written while the build runs: heard by the listener and, being committed
            # before the build reads it, read by the build too.
            await turn(A, "late marmalade", "ok")
        return await read(after_id, kinds, limit)

    monkeypatch.setattr(events, "batch_after", slow_batch)
    await started(search)
    await settled(search)

    [hit] = await search.search("marmalade", None, None, 5)
    assert sorted(m.text for m in hit.matches) == ["early marmalade", "late marmalade"]
    assert hit.message_count == 4


async def test_the_building_index_says_so(search: BM25ChatSearch, monkeypatch) -> None:
    gate = asyncio.Event()
    read = events.batch_after

    async def held(*args):
        await gate.wait()
        return await read(*args)

    monkeypatch.setattr(events, "batch_after", held)
    await search.start()
    with pytest.raises(ChatIndexBuilding):
        await search.search("anything", None, None, 5)
    monkeypatch.setattr(chats_tools, "_search", lambda: search)
    assert await chats_tools.search_chats.ainvoke({"query": "anything"}) == CHAT_SEARCH_BUILDING
    gate.set()
    await search._built.wait()
    assert await search.search("anything", None, None, 5) == []


async def test_a_failed_build_is_reported_and_keeps_nothing(
    search: BM25ChatSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*args):
        raise RuntimeError("database is down")

    monkeypatch.setattr(events, "batch_after", broken)
    await search.start()
    await search._built.wait()
    monkeypatch.setattr(chats_tools, "_search", lambda: search)

    answer = await chats_tools.search_chats.ainvoke({"query": "anything"})

    assert answer.startswith("search_chats failed:") and "failed to build" in answer
    await turn(A, "after the failure", "ok")
    await conversations.set_title(A, "telegram", "Still named")
    assert search._queue.empty()
    assert search._heard_events not in events._listeners
    assert search._heard_title not in conversations._title_listeners


async def test_a_title_change_replaces_the_old_title(search: BM25ChatSearch) -> None:
    await turn(A, "unrelated", "ok")
    await conversations.set_title(A, "telegram", "Kayak repairs")
    await started(search)

    await conversations.set_title(A, "telegram", "Canoe club")
    await settled(search)

    assert await search.search("kayak", None, None, 5) == []
    [hit] = await search.search("canoe", None, None, 5)
    assert hit.title == "Canoe club"
    await conversations.set_title(A, "telegram", "Ignored", overwrite=False)
    await settled(search)
    assert (await search.search("canoe", None, None, 5))[0].title == "Canoe club"


async def test_title_falls_back_to_the_first_user_message(search: BM25ChatSearch) -> None:
    await turn(
        A, "  Please   help me plan a long weekend away somewhere warm and sunny, ideally", "ok"
    )
    await turn(A, "a later message", "ok")
    await turn(B, "an automatic reminder text", "ok", attended=False)  # automatic counts too
    await turn(B, "typed later", "ok")
    await started(search)

    titles = {h.chat_id: h.title for h in await search.search("", None, None, 5)}

    assert titles[A] == "Please help me plan a long weekend away somewhere warm and…"
    assert len(titles[A]) <= bm25_module.FALLBACK_TITLE_CHARS
    assert titles[B] == "an automatic reminder text"


async def test_url_comes_from_the_chats_interface(store: Database) -> None:
    async def link(interface: str, chat: str) -> str | None:
        if chat == B:
            raise RuntimeError("platform down")
        return f"https://chat.example/{interface}/{chat}"

    search = BM25ChatSearch(["english"], link=link)
    try:
        await turn(A, "pottery class", "ok")
        await turn(B, "pottery wheel", "ok")
        await put(C, "turn_ended", "pottery glaze")  # no turn_started: no interface
        await started(search)
        urls = {h.chat_id: h.url for h in await search.search("pottery", None, None, 5)}
    finally:
        await search.close()

    assert urls == {A: f"https://chat.example/telegram/{A}", B: None, C: None}


# ── ingestion: late, doubled and out-of-order notifications ─────────────────


async def unheard(search: BM25ChatSearch, *writes: Any) -> list[events.Event]:
    """Run the writes (coroutines) with the search not listening; what they stored,
    for the test to deliver as late notifications."""
    stored: list[events.Event] = []
    events.remove_listener(search._heard_events)
    events.add_listener(stored.extend)
    try:
        for write in writes:
            await write
    finally:
        events.remove_listener(stored.extend)
        events.add_listener(search._heard_events)
    return stored


async def test_a_notification_after_the_build_read_the_event_is_ignored(
    search: BM25ChatSearch,
) -> None:
    late = await unheard(search, turn(A, "the walnut desk", "sanded the walnut"))
    await started(search)  # the build reads both events

    search._heard_events(late)  # their notification comes only now
    search._heard_events(late)  # and again
    await settled(search)

    [hit] = await search.search("walnut", None, None, 5)
    assert hit.message_count == 2
    assert sorted(m.text for m in hit.matches) == ["sanded the walnut", "the walnut desk"]


async def test_events_heard_in_any_order_are_indexed_once_each(search: BM25ChatSearch) -> None:
    await started(search)
    stored = await unheard(search, *(turn(A, f"quince number {n}", "ok") for n in range(3)))

    for event in reversed(stored):  # commits notified out of id order
        search._heard_events([event])
    search._heard_events(stored)
    await settled(search)

    [hit] = await search.search("quince", None, None, 5)
    assert hit.message_count == 6
    assert hit.title == "quince number 0"


async def test_a_late_lower_id_event_rewinds_nothing(search: BM25ChatSearch) -> None:
    await started(search)
    ctx = f"{A}-0"
    stored = await unheard(
        search,
        put(A, "turn_started", "scheduled fig check", ctx=ctx, attended=False, at=T0),
        put(A, "turn_ended", "figs ripe", ctx=ctx, at=T0 + timedelta(seconds=1)),
        put(A, "turn_started", "typed fig question", ctx=ctx, at=T0 + timedelta(hours=1)),
        put(A, "turn_ended", "typed fig answer", ctx=ctx, at=T0 + timedelta(hours=1, seconds=1)),
    )
    early_start, early_end, typed_start, typed_end = stored

    search._heard_events([typed_start])
    search._heard_events([early_start, early_end])  # late, lower ids, older times
    search._heard_events([typed_end])
    await settled(search)

    [hit] = await search.search("fig", None, None, 5)
    automatic = {m.text: m.automatic for m in hit.matches}
    assert hit.message_count == 4
    assert hit.last_active == T0 + timedelta(hours=1, seconds=1)
    assert hit.title == "scheduled fig check"  # the first user message, by id
    flags = {m.text: m.automatic for m in (await read_conversation(A)).messages}
    assert flags == {
        "scheduled fig check": True,
        "figs ripe": True,
        "typed fig question": False,
        "typed fig answer": False,
    }
    assert all(flags[text] == flag for text, flag in automatic.items())


async def test_reversed_title_notifications_keep_the_committed_title(
    search: BM25ChatSearch,
) -> None:
    await turn(A, "unrelated", "ok")
    await started(search)
    conversations.remove_title_listener(search._heard_title)
    await conversations.set_title(A, "telegram", "Old marquee")
    await conversations.set_title(A, "telegram", "New lantern")
    conversations.add_title_listener(search._heard_title)

    search._heard_title(A)  # the newer write's notification first
    search._heard_title(A)  # then the older one's
    await settled(search)

    assert await search.search("marquee", None, None, 5) == []
    [hit] = await search.search("lantern", None, None, 5)
    assert hit.title == "New lantern"


async def test_a_title_read_stale_by_the_build_is_read_again(
    search: BM25ChatSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    await turn(A, "unrelated", "ok")
    await conversations.set_title(A, "telegram", "Old marquee")
    read = conversations.titles

    async def stale() -> dict[str, str]:
        found = await read()
        await conversations.set_title(A, "telegram", "New lantern")  # lands after the read
        return found

    monkeypatch.setattr(conversations, "titles", stale)
    await started(search)
    await settled(search)

    [hit] = await search.search("lantern", None, None, 5)
    assert hit.title == "New lantern"
    assert await search.search("marquee", None, None, 5) == []


async def test_a_write_never_waits_for_the_index(
    search: BM25ChatSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The listener only queues: no analysis and no index work in the write."""
    await started(search)
    [stored] = await unheard(search, put(A, "turn_started", "the slow tangerine"))

    def stuck(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("indexed in the write")

    with monkeypatch.context() as patched:
        patched.setattr(search, "_apply", stuck)
        patched.setattr(search._analyzer, "terms", stuck)
        search._heard_events([stored])
        assert search._queue.qsize() == 1
    await settled(search)
    assert chat_ids(await search.search("tangerine", None, None, 5)) == [A]


async def test_a_bad_event_stops_neither_the_build_nor_the_worker(
    search: BM25ChatSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    line_of = bm25_module.line_of

    def poisoned(event: events.Event):
        if "poison" in str(event.data.get("text")):
            raise ValueError("unreadable event")
        return line_of(event)

    monkeypatch.setattr(bm25_module, "line_of", poisoned)
    await turn(A, "poison before the build", "ok")
    await turn(A, "apricot before the build", "ok")
    await started(search)
    [late_poison] = await unheard(search, put(B, "turn_started", "poison apricot after"))
    search._heard_events([late_poison])
    await turn(B, "apricot after the build", "ok")
    await turn(C, "poison heard after the build", "ok")
    await settled(search)

    assert sorted(chat_ids(await search.search("apricot", None, None, 5))) == [A, B]
    assert [e.data["text"] for e in await events.conversation_batch(C, ["turn_started"], 5)] == [
        "poison heard after the build"
    ]  # the write is stored however its indexing went
    assert not search._worker.done()
    monkeypatch.setattr(bm25_module, "line_of", line_of)
    search._heard_events([late_poison])  # delivered again, it is indexed now
    await settled(search)
    assert chat_ids(await search.search("poison", None, None, 5)) == [B]


async def test_a_search_after_close_says_so_without_waiting(
    search: BM25ChatSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    await started(search)
    await search.close()
    await turn(A, "written after close", "ok")
    monkeypatch.setattr(chats_tools, "_search", lambda: search)

    answer = await asyncio.wait_for(chats_tools.search_chats.ainvoke({"query": "close"}), 1)

    assert answer.startswith("search_chats failed:") and "not running" in answer


async def test_a_search_after_closing_mid_build_says_not_running(
    search: BM25ChatSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = asyncio.Event()

    async def held(*args):
        await gate.wait()
        return []

    monkeypatch.setattr(events, "batch_after", held)
    await search.start()
    await asyncio.sleep(0.05)
    await search.close()

    with pytest.raises(RuntimeError, match="not running"):
        await search.search("anything", None, None, 5)


async def test_a_big_notification_is_applied_a_step_at_a_time(
    search: BM25ChatSearch, monkeypatch: pytest.MonkeyPatch
) -> None:
    await started(search)
    stored = await unheard(
        search,
        events.insert(
            [
                events.NewEvent(
                    conversation_id=A,
                    context_id=f"{A}-0",
                    kind="turn_started",
                    at=T0,
                    data={"text": f"walnut number {i}"},
                )
                for i in range(2_000)
            ]
        ),
    )
    apply = search._apply
    steps: list[int] = []

    def counted(stored_events, titles, **kwargs) -> None:
        steps.append(len(stored_events))
        apply(stored_events, titles, **kwargs)

    monkeypatch.setattr(search, "_apply", counted)
    search._heard_events(stored)
    await settled(search)

    assert steps == [bm25_module.STEP_EVENTS] * 20
    [hit] = await search.search("walnut", None, None, 5)
    assert hit.message_count == 2_000


def test_a_full_word_cache_starts_over_and_still_knows_every_word(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(analysis_module, "WORD_CACHE", 3)
    analyzer = Analyzer(["english"])
    analyzer.terms("w0 w1 w2")

    assert analyzer.terms("w0 unseen running") == Analyzer(["english"]).terms("w0 unseen running")
    assert analyzer.terms("one two three four five") == ["one", "two", "three", "four", "five"]
    assert len(analyzer._known) <= 3  # a text longer than the cache leaves it bounded
    assert analyzer.terms("w1") == ["w1"]


async def test_term_frequency_counts(search: BM25ChatSearch) -> None:
    await put(A, "turn_started", "kiwi alpha bravo charlie")
    await put(B, "turn_started", "kiwi kiwi kiwi delta echo foxtrot golf")
    await started(search)

    assert chat_ids(await search.search("kiwi", None, None, 5)) == [B, A]


async def test_recency_follows_time_not_ids(search: BM25ChatSearch) -> None:
    """Ids run A, B, C, C; times run A newest, then B, then C's two backwards."""
    await put(A, "turn_started", "sent last", at=T0 + timedelta(days=2))
    await put(B, "turn_started", "sent before", at=T0 + timedelta(days=1))
    await put(C, "turn_started", "sent earlier", at=T0 - timedelta(days=1))
    await put(C, "turn_ended", "sent earliest", at=T0 - timedelta(days=2))
    await started(search)

    hits = await search.search("", None, None, 5)

    assert chat_ids(hits) == [A, B, C]
    assert [m.text for m in hits[2].matches] == ["sent earliest", "sent earlier"]
    assert hits[2].last_active == T0 - timedelta(days=1)


async def test_a_chats_latest_messages_break_time_ties_by_id(search: BM25ChatSearch) -> None:
    for n in range(20):
        await put(A, "turn_started", f"same moment {n}")
    await started(search)

    [hit] = await search.search("", None, None, 5)

    assert [m.text for m in hit.matches] == ["same moment 17", "same moment 18", "same moment 19"]


# ── read_chat ────────────────────────────────────────────────────────────────


@pytest.fixture
def small_pages(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(reader_module, "PAGE_CHARS", 100)
    monkeypatch.setattr(reader_module, "READ_BATCH", 3)
    return 100


async def _numbered_chat(count: int) -> list[int]:
    """``count`` user/agent messages of 30 characters, across two sessions, with a
    tool call in each turn (never shown); the ids of the messages."""
    ids = []
    for n in range(count // 2):
        ctx = f"{A}-{0 if n < count // 4 else 1}"
        ids.append(await put(A, "turn_started", f"user message number {n:03d} ..", ctx=ctx))
        await put(A, "tool_started", ctx=ctx, tool="note", args={"n": n})
        ids.append(await put(A, "turn_ended", f"agent answer number {n:03d} ...", ctx=ctx))
        await put(A, "delivered", ctx=ctx)  # never shown
    return ids


async def test_pages_walk_the_whole_chat_once_in_order(store: Database, small_pages) -> None:
    ids = await _numbered_chat(20)

    last = await read_conversation(A)
    assert last.next_page_token is None
    walked = [last]
    while walked[0].previous_page_token is not None:
        walked.insert(0, await read_conversation(A, walked[0].previous_page_token))
    backwards = [int(m.message_id) for p in walked for m in p.messages]
    assert backwards == ids

    first = walked[0]
    forward = [first]
    while forward[-1].next_page_token is not None:
        forward.append(await read_conversation(A, forward[-1].next_page_token))
    assert [int(m.message_id) for p in forward for m in p.messages] == ids
    assert all(sum(len(m.text) for m in p.messages) <= small_pages for p in forward)
    assert {m.role for p in forward for m in p.messages} == {"user", "agent"}


async def test_a_matchs_page_holds_it(store: Database, small_pages) -> None:
    ids = await _numbered_chat(20)
    middle = ids[len(ids) // 2]

    page = await read_conversation(A, reader_module.page_token(A, "c", middle))

    got = [int(m.message_id) for m in page.messages]
    assert middle in got and got[0] < middle < got[-1]
    assert got == ids[ids.index(got[0]) : ids.index(got[-1]) + 1]
    before = await read_conversation(A, page.previous_page_token)
    after = await read_conversation(A, page.next_page_token)
    assert int(before.messages[-1].message_id) == ids[ids.index(got[0]) - 1]
    assert int(after.messages[0].message_id) == ids[ids.index(got[-1]) + 1]


async def test_a_message_longer_than_a_page_is_truncated(store: Database, small_pages) -> None:
    await put(A, "turn_started", "short")
    await put(A, "turn_ended", "z" * 500)
    await put(A, "turn_started", "after")

    page = await read_conversation(A)
    while page.previous_page_token is not None:
        assert page.messages
        page = await read_conversation(A, page.previous_page_token)
    page = await read_conversation(A, page.next_page_token)

    [long] = page.messages
    assert long.text.endswith(CHAT_MESSAGE_TRUNCATED) and len(long.text) == small_pages


async def test_automatic_flags_and_files(store: Database) -> None:
    await put(A, "turn_started", "scheduled nudge", attended=False)
    await put(A, "tool_started", tool="note", args={"content": "x"})
    await put(A, "turn_ended", "nudged")
    await put(A, "turn_started", "see this", files=[{"filename": "plan.pdf", "size": 3}])
    await put(A, "injected", "and this too", files=[])
    await put(A, "turn_ended", "")  # an empty answer: not a message
    await put(A, "turn_started", "and this too", follow_up=True)  # the injected leftover
    await put(A, "turn_ended", "seen")

    page = await read_conversation(A)

    assert [(m.role, m.text, m.automatic) for m in page.messages] == [
        ("user", "scheduled nudge", True),
        ("agent", "nudged", True),
        ("user", "see this\n[files: plan.pdf]", False),
        ("user", "and this too", False),
        ("agent", "seen", False),
    ]


async def test_automatic_holds_for_a_page_that_starts_mid_turn(
    store: Database, small_pages
) -> None:
    await put(A, "turn_started", "pushed reminder " + "." * 60, attended=False)
    await put(A, "tool_started", tool="run", args={"step": 1})
    await put(A, "turn_ended", "done " + "." * 60)

    page = await read_conversation(A)

    assert page.previous_page_token is not None
    assert [(m.role, m.automatic) for m in page.messages] == [("agent", True)]


async def test_bad_reads_raise(store: Database) -> None:
    await put(A, "turn_started", "hello")
    await put(B, "turn_started", "other")
    other = int((await read_conversation(B)).messages[0].message_id)

    with pytest.raises(ChatNotFound):
        await read_conversation("tg-404")
    for token in ("garbage", "x1.00000000", "c1.zzzzzzzz"):
        with pytest.raises(BadPageToken):
            await read_conversation(A, token)
    with pytest.raises(BadPageToken):
        await read_conversation(A, reader_module.page_token(B, "c", other))
    for direction in "abc":
        with pytest.raises(BadPageToken):  # another chat's message, this chat's tag
            await read_conversation(A, reader_module.page_token(A, direction, other))
        with pytest.raises(BadPageToken):  # no such message
            await read_conversation(A, reader_module.page_token(A, direction, other + 1000))
        for beyond in (0, 9_999_999_999_999_999_999):  # outside a BIGINT id
            with pytest.raises(BadPageToken):
                await read_conversation(A, reader_module.page_token(A, direction, beyond))


# ── the tools ────────────────────────────────────────────────────────────────


async def test_search_chats_returns_the_frozen_json_shape(
    search: BM25ChatSearch, monkeypatch
) -> None:
    await turn(A, "the greenhouse heater", "fixed the greenhouse heater")
    await started(search)
    monkeypatch.setattr(chats_tools, "_search", lambda: search)

    [hit] = json.loads(await chats_tools.search_chats.ainvoke({"query": "greenhouse"}))

    assert set(hit) == {"chat_id", "title", "url", "last_active", "message_count", "matches"}
    assert set(hit["matches"][0]) == {
        "message_id",
        "page_token",
        "role",
        "sent_at",
        "text",
        "automatic",
    }
    assert datetime.fromisoformat(hit["last_active"]).tzinfo is not None
    page = json.loads(
        await chats_tools.read_chat.ainvoke(
            {"chat_id": A, "page_token": hit["matches"][0]["page_token"]}
        )
    )
    assert set(page) == {"messages", "previous_page_token", "next_page_token"}
    assert hit["matches"][0]["message_id"] in [m["message_id"] for m in page["messages"]]


async def test_tool_errors_are_short_strings(search: BM25ChatSearch, monkeypatch) -> None:
    await started(search)
    monkeypatch.setattr(chats_tools, "_search", lambda: search)

    bad_date = await chats_tools.search_chats.ainvoke({"start_date": "Dec 1"})
    reversed_ = await chats_tools.search_chats.ainvoke(
        {"start_date": "2026-12-02", "end_date": "2026-12-01"}
    )
    unknown = await chats_tools.read_chat.ainvoke({"chat_id": "tg-404"})
    await put(A, "turn_started", "hello")
    bad_token = await chats_tools.read_chat.ainvoke({"chat_id": A, "page_token": "nope"})

    assert bad_date.startswith("Bad start_date")
    assert "after end_date" in reversed_
    assert unknown.startswith("No chat has id")
    assert bad_token.startswith("Bad page_token")
    monkeypatch.setattr(chats_tools, "_search", lambda: None)
    assert "not available" in await chats_tools.search_chats.ainvoke({"query": "x"})
