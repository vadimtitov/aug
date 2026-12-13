# Chat search

`search_chats` finds the chats (and the messages in them) matching a query; `read_chat`
reads a chat page by page, around a match or from either end. Code:
`aug/core/chat_search/`, the tools in `aug/core/tools/chats.py`.

## Source of truth

`events` is the only source (`messages.py`): `turn_started` and `injected` are the
user's messages, `turn_ended` the agent's (if it said anything); tool calls are not
part of a chat. A follow-up turn's `turn_started` is skipped: it repeats its
`injected` records. A message is `automatic` when its turn's `turn_started` has
`attended: false`. The index is derived, in memory, rebuilt at every start, behind
the `ChatSearch` protocol so other backends (summaries, embeddings) can take its place.

## Index and ranking

`BM25ChatSearch` (`bm25.py`, tantivy in RAM): a document per message and per chat
title (`conversations.title`); no text stored, excerpts are cut from the events read
back by id. Documents and queries get the same analysis (`analysis.py`): Unicode
words, casefolded, each as itself plus its stem in every language of `settings.json`
`chat_search.languages` (default `["english"]`), diacritics stripped; no language
detection, no stopwords, no query syntax. The 200 best message hits (an automatic one
at half its score) are grouped by chat, scored best + 0.5 × second + 0.25 × third,
plus 2 × the title's score. Without dates a title alone can find a chat; dates (UTC
days, inclusive) restrict the messages. An empty query lists the chats most recently
active in the period. Five chats, three matches each.

## Concurrency

The storage listeners (`docs/design/storage.md`, "Events") only enqueue. One worker
task owns the index: it builds it (titles, then the events by id; the build's work in
a thread, nothing else touching the index meanwhile), then applies the queue on the
event loop at most 100 events a step, each step committed. Searches run on the loop
and never wait for the queue; until the build is over `search_chats` says it is
building, after a failed build or `close()` that it is unavailable. Each event is
indexed once however often and in whatever order it arrives; derived state (last
active, fallback title, interface, `automatic`) never rewinds for a late event; a title
notification makes the worker reread the committed title. An event that fails to index
is logged and skipped.

## Reading

`read_conversation` (`reader.py`) reads `events` directly, so it works while the index
builds. A page is consecutive messages up to 32k characters (a longer message is
truncated); tokens `<b|a|c><event id>.<tag>` name the page before, after or around an
event, checked against the chat. Pages never overlap; followed to either end they give
every message once.

Measured on a copy of a production database (3.9k events, 67 chats): build about
1.0 s and 45 MB, searches 4–12 ms, a 2,000-message backlog applied in 0.3 s with the
loop blocked at most about 20 ms per step. All chats are searched (`TODO(multi-user)`).
