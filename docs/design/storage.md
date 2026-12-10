# Storage design

**Goal:** every piece of AUG's runtime state lives in one database, behind one module
(`aug/storage`), with an explicit schema and numbered migrations. `settings.json` is
pure configuration; `state.json` and `data/transcripts/` disappear.

## The module

- `aug/storage/schema.py` — every AUG table, declared once as a SQLAlchemy ORM class
  (`Conversation`, `ScheduledTask`, …) on `Base`, whose one `MetaData` is the schema. A class
  is both the table and its typed row. Constraint and index names follow PostgreSQL's
  defaults.
- `aug/storage/database.py` — `Database`: the async engine, wait-for-ready, `migrate()`,
  `connect()` / `begin()` (migrations), `session()` (ORM), `ping()` (`/health`). One
  per process (`open_database()` in the lifespan, `get_database()` elsewhere).
- One module per data area — `tasks.py`, `oauth.py`, `conversations.py`, `events.py` — of plain async
  functions, each its own short transaction (never held across network I/O), that
  return frozen dataclasses rather than ORM rows. There is no SQL anywhere else.
  An operation that must change several tables atomically is one storage function
  owning one session; never compose separately committed public functions for it.
  A database error leaves these functions as `StorageError`, whose text is the
  driver's own message (what the agent's tools report), not SQLAlchemy's dump.
- ORM rules: no relationships, no lazy loading; sessions use `expire_on_commit=False`,
  one short-lived session per operation, never shared across concurrent tasks; rows
  are modified only inside `aug/storage`.
- `aug/storage/migrations/` — Alembic, configured in code (no `alembic.ini`), so it runs
  the same from the repo and inside the image. `versions/0001_baseline.py` onwards,
  numbered `0001`, `0002`, …
- Types are portable; PostgreSQL gets JSONB and the server defaults only it evaluates
  (`postgres_only`). AUG runs on PostgreSQL; the schema and the data
  modules also run on SQLite (the tests use it): uuids and "now" are computed in
  Python, upserts are spelled per dialect (`dialects.insert_for`), and every datetime is bound as UTC and returned timezone-aware (SQLite
  stores it naive). **"Now" comes only from `timestamps.now(session)`**, which takes the
  session's connection first: a call may wait for a pooled connection without limit,
  and a time read before that wait would let an expired claim through. One deliberate
  exception: an event's `at` is when the record was appended, taken before it is
  queued for the background writer, so the queue's wait doesn't shift it (nothing
  compares `at` with the database's state; see "Events").
- Every table in the database is AUG's except a fixed, named set of foreign ones
  (`FOREIGN_TABLES` in `database.py`: LangGraph's `checkpoints`, `checkpoint_blobs`,
  `checkpoint_writes`, `checkpoint_migrations`, and `alembic_version`), which no
  migration ever creates, changes or drops. So a table removed from `schema.py` shows
  up in `make migration` as a drop. A new non-AUG table sharing the database must be
  added to that set first.

## End state

| Table | Holds | Today |
|---|---|---|
| `conversations` | one row per conversation: agent version, interface, current session (Telegram's /clear counter), timestamps | done (A2); was `settings.json` → `conversations`, REST `threads`, `state.json` → `telegram.chats` |
| `events` | AUG's append-only record of every turn, per conversation | done (A3); was `data/transcripts/<conversation>.jsonl` |
| `locations` | latest shared location per conversation and user, live-until, location-run throttle | `state.json` → live locations |
| `service_state` | small keyed runtime state written by the app (job timestamps, MCP operations and install plans, login records) | `state.json` → everything else |
| `scheduled_tasks` | scheduled pushes | unchanged |
| `reminders` | legacy reminders, read by nothing | unchanged (kept for its rows) |
| `oauth_start_tokens`, `oauth_states`, `oauth_tokens` | OAuth flow and encrypted tokens | unchanged |

What disappears: `data/state.json`, `data/transcripts/`, the `conversations` block of
`settings.json` (agent selection becomes a column), and the `threads` table (merged
into `conversations`). LangGraph's checkpoint tables stay LangGraph's.

## Sequence

1. **A1** — `aug/storage`: engine, schema, Alembic; the tables that existed become
   migration `0001`. No behaviour change.
2. **A5** (done) — the raw-asyncpg queries (scheduled tasks, reminders, OAuth, REST threads)
   move behind `aug/storage`; the asyncpg pool in `aug/utils/db.py` goes away. From
   here on there is no SQL outside `aug/storage`.
3. **A2** (done) — `conversations`: agent selection from `settings.json`, REST `threads`,
   Telegram's session counter from `state.json`. See "Conversations" below.
4. **A3** (done) — `events`, replacing the transcript files. See "Events" below.
5. **A4** — `locations` and `service_state`; `state.json` is deleted.

Each step that moves data ships its import as a data migration in the same PR.

## Conversations

`conversations` (`aug/storage/conversations.py`) has one row per conversation id —
`BaseInterface.conversation_id`: `tg-<chat>`, `tg-<chat>-topic-<n>`, `rest-<thread>`:

| Column | |
|---|---|
| `conversation_id` | primary key |
| `interface` | `telegram`, `rest_api` (`unknown` for an imported id of neither prefix) |
| `agent_version` | the selected version; `NULL` = no selection (falls back to the parent conversation, then `NEW_CONVERSATION_PROFILE`) |
| `session` | Telegram's /clear counter, the last part of a chat's context id; 0 until the first /clear |
| `created_at`, `updated_at` | |

A row is created by its first write — an agent selected (`set_agent`, an upsert), a
/clear (`bump_session`: one atomic upsert, so concurrent bumps each count), a REST
thread created (`create`) — and reads treat a missing row as "no selection, session 0".
A REST thread is just its conversation: `POST /threads` creates `rest-<uuid>` bound to
an agent, which `/chat/*` then runs on when a request names none; `DELETE` removes the
row. `"default"`, the old "no selection" value, is never stored: every write turns it
into `NULL`. `migrate_conversations()` moves rows on deleted versions in one transaction
(`reassign_agents`), each only if it still has the version it was read with, so a
selection made meanwhile by another process stands. The legacy `"default"` push target
picks the oldest Telegram DM (`list_ids`: by `created_at`, then id).

Migration `0002` created it and imported, without overwriting within the import:
the `threads` rows (timestamps kept), then every `settings.json`
`conversations.<id>` and legacy `telegram.chats.<chat_id>` entry (`"default"` or no
agent → `NULL`: every conversation the files knew keeps its row), then `state.json`
`telegram.chats.*.session`, read as the old state model's lax integer did (`"3"`,
`3.0`, `true` …); then it dropped `threads`. Imported rows are stamped a microsecond
apart in the files' order, so the legacy `"default"` target finds the DM it found
before. It only reads the files (a blank one imports nothing, with a warning): their
stale keys go at the next save (both models ignore unknown keys). Like every
migration it is one transaction, on SQLite too (`migrations/env.py` opens it with
`BEGIN`, since Python's sqlite3 would run DDL outside any transaction).

## Events

`events` (`aug/storage/events.py`) is AUG's append-only record of every turn, written
by `Harness.run()` through `aug/core/transcript.py` — one row per record:

| Column | |
|---|---|
| `id` | big integer, autoincrement primary key: append order |
| `conversation_id` | `BaseInterface.conversation_id`; no foreign key (most conversations have no `conversations` row) |
| `context_id` | the session the record belongs to |
| `kind` | `turn_started`, `turn_ended`, `tool_started`, `approval_requested`, `approval_resolved`, `file_sent`, `reflexed` |
| `at` | when the record was made (appended, not inserted: see below) |
| `data` | the record's other fields, JSON (JSONB on PostgreSQL), as `json.dumps(..., default=str)` writes them |

One index, `(conversation_id, id)`: a conversation's events in order, and its last
ones (the B-tree scanned backwards). That is all the reflexes' read needs:
`recent_messages` takes the conversation's last `RECENT_WINDOW` (400) records — every
session's, every kind — and picks from them the session's last *n* messages of turns
someone was there for, as the old reader took the conversation file's last 256 KB and
then filtered it by session. So a long history costs no more than a short one, and a
session the conversation has long moved on from finds nothing, as before. The window
counts records where the old one counted bytes: 400 records is about what 256 KB held
at the ~700 bytes a production record averages; through bigger records it reaches
further back, through smaller ones less far. A turn that began before the window
counts as attended, as one whose `turn_started` the tail cut off did.

PostgreSQL refuses NUL in text and JSON and cannot encode a lone UTF-16 surrogate:
both become U+FFFD in every string (keys too), on live writes and on import, and in
the ids `recent_messages` is asked for (so the ids a record was appended with find
it); `events.storable_id` is that one key, and `aug/core/transcript.py` keys all its
per-conversation bookkeeping by it too. A non-finite float becomes its name (`"NaN"`).

The transcript never costs a turn anything. `Transcript.append` builds the record
(a record that can't be serialised is logged and dropped there) and queues it; one
background writer in `aug/core/transcript.py` inserts the queue in order, a batch per
INSERT, so a slow, hung or down database holds up neither a turn nor `/stop`. `at`
is therefore the exception to the "now from `timestamps.now(session)`" rule: it is
taken when the record is appended, before it is queued, so the time it waits in the
queue doesn't shift it.

How the writer fails: a full queue (10,000 records) drops new records. One INSERT runs
at a time, in a task of its own; one that fails loses its records, and one with no
answer in 30 s is cancelled and left to finish (its records count as lost, though they
may still land) — until it has, the writer drops the batches it takes from the queue
rather than start another INSERT, so a late commit never lands out of order. At
shutdown the writer gets up to 5 s to write what is queued (records appended meanwhile
are dropped), then up to 1 s to stop, before the engine is disposed: no new INSERT
starts after that until a record is appended again, though one left behind may still
complete; no new writer starts while the old one or its INSERT still runs. Every drop
is counted and logged (the untried ones at most once a minute per reason).

A read (`Transcript.recent`) first gives the writer up to 1 s to write the
conversation's queued records, then runs in a task of its own and is given up on at
3 s in all — left to finish in the background — and returns no history. A
conversation has one read at a time: while one runs (a left-behind one until its
cleanup is done), its other reads return no history at once. Tasks of their own,
because `asyncio.timeout` around the call would not bound it: SQLAlchemy finishes
closing a session even when its task is cancelled.

Migration `0003` created it and imported every `data/transcripts/*.jsonl`, in
file-name order and each file in line order (so `id` order is the files' order): the
file stem became `conversation_id` (the id itself for every id AUG makes — `tg-…`,
`rest-<uuid>`; the old writer replaced other characters with `_`, which can't be
undone, so such a file is imported under its stem), each line's `at`, `event` and
`context_id` became the columns and the rest `data`. Each file is streamed, line by
line, its rows inserted a batch at a time, so memory doesn't grow with a file's size.
A line that isn't valid UTF-8 (a crash mid-write can cut a multibyte character on the
last line), or isn't a JSON object with a parseable `at` and string `event` and
`context_id`, is skipped with one warning per file (count and first line numbers): the
old reader skipped such lines silently, and no line is imported with characters
replaced. A directory or file that can't be read (permissions, I/O error) fails the
migration naming it; the transaction rolls back, so the boot after the fix imports
everything.

The migration only reads the files. They stay in `data/transcripts/`, which nothing
reads or writes any more: **remove the directory by hand once the upgrade is verified**
(the log's `Imported N event(s) from M transcript file(s)` line, and a recent chat's
rows in `events`).

## Migration policy

- Every schema change is a migration; `schema.py` and the newest migration always agree
  (a test compares them on SQLite and PostgreSQL).
- AUG migrates at boot, before anything uses the database. A failed migration stops the
  boot; all pending migrations run in one transaction (on SQLite too: `env.py` begins
  it explicitly), so a failure leaves the database as it was. On PostgreSQL that
  transaction holds an advisory lock (processes booting
  at once migrate one after the other) and gives up when a lock wait passes 10 s or a
  statement 5 min, rather than hang the boot behind a long-running transaction.
- Migrations are idempotent on existing installs: they inspect before they create, so
  a database that already has (part of) the schema — every install from before
  migrations — is brought up to date without changing its rows. (`0001` also repeats
  the old boot's idempotent copy of pending `reminders` into `scheduled_tasks`, for
  installs upgraded straight from a version that still wrote reminders.)
- Upgrading an install: **back up** the database (and `data/`) → **migrate** (start the
  new version; it migrates at boot) → **verify** (`/health`, the logs' "Database schema
  at …" line, a quick look at the moved data).
- Rolling back A1: deploy the previous image. A1 is additive and the image before it
  ignores `alembic_version` (it re-runs its own `CREATE … IF NOT EXISTS`), so every
  write since is kept. This holds for A1 only.
- Rolling back from `0002` on: the older image does not know the newer revision and
  refuses to boot, even on a compatible schema. Restore the backup taken before the
  upgrade: stop AUG so nothing writes, restore, start the previous image — and say
  which backup is the recovery point, since everything written after it is lost.
- Downgrades exist for development (`0002` onwards). The baseline `0001` has none: it
  adopted tables that installs already had, so its `downgrade()` refuses rather than
  drop them — to start over, drop the database.
