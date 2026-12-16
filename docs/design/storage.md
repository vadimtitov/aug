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
- One module per data area — `tasks.py`, `oauth.py`, `conversations.py`, `events.py`,
  `locations.py`, `service_state.py`, `pending_context.py` — of plain async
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
| `conversations` | one row per conversation: agent version, interface, current session (Telegram's /clear counter), location-run throttle, title, timestamps | done (A2, A4); was `settings.json` → `conversations`, REST `threads`, `state.json` → `telegram.chats` and `locations.*.last_run_at` / `throttle_seconds` |
| `events` | AUG's append-only record of every turn, per conversation | done (A3); was `data/transcripts/<conversation>.jsonl` |
| `locations` | latest shared location per conversation and user, live-until | done (A4); was `state.json` → `locations.*.users` |
| `service_state` | small keyed runtime state written by the app (job timestamps, MCP operations and install plans, the Claude login) | done (A4); was `state.json` → `jobs`, `mcp`, `claude_login` |
| `pending_context` | context queued for a session (inject pushes, what isolated pushes sent), shown at the start of its next turn, at most 20 shown per turn (older ones are counted as dropped), at most 200 kept per session | new (0006) |
| `scheduled_tasks` | scheduled pushes | unchanged |
| `reminders` | legacy reminders, read by nothing | unchanged (kept for its rows) |
| `oauth_start_tokens`, `oauth_states`, `oauth_tokens` | OAuth flow and encrypted tokens | unchanged |

What disappears: `data/state.json` (and `aug/utils/state.py`), `data/transcripts/`, the
`conversations` block of `settings.json` (agent selection becomes a column), and the
`threads` table (merged into `conversations`). The two directories' files are only read
by their imports and left on disk, to be removed by hand once the upgrade is verified. LangGraph's checkpoint tables stay LangGraph's.

## Sequence

1. **A1** — `aug/storage`: engine, schema, Alembic; the tables that existed become
   migration `0001`. No behaviour change.
2. **A5** (done) — the raw-asyncpg queries (scheduled tasks, reminders, OAuth, REST threads)
   move behind `aug/storage`; the asyncpg pool in `aug/utils/db.py` goes away. From
   here on there is no SQL outside `aug/storage`.
3. **A2** (done) — `conversations`: agent selection from `settings.json`, REST `threads`,
   Telegram's session counter from `state.json`. See "Conversations" below.
4. **A3** (done) — `events`, replacing the transcript files. See "Events" below.
5. **A4** (done) — `locations` and `service_state`; nothing reads or writes
   `state.json` any more. See "Locations" and "Service state" below.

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
| `title` | the conversation's name on its platform (a Telegram forum topic's); `NULL` = unknown. Added by `0005` |
| `created_at`, `updated_at` | |

A row is created by its first write — an agent selected (`set_agent`, an upsert), a
/clear (`bump_session`: one atomic upsert, so concurrent bumps each count), a REST
thread created (`create`), a title recorded (`set_title`) — and reads treat a missing
row as "no selection, session 0, no title".
A REST thread is just its conversation: `POST /threads` creates `rest-<uuid>` bound to
an agent, which `/chat/*` then runs on when a request names none; `DELETE` removes the
row. `"default"`, the old "no selection" value, is never stored: every write turns it
into `NULL`. `migrate_conversations()` moves rows on deleted versions in one transaction
(`reassign_agents`), each only if it still has the version it was read with, so a
selection made meanwhile by another process stands. The legacy `"default"` push target
picks the oldest Telegram DM (`list_ids`: by `created_at`, then id).

`set_title` is one upsert, like `set_agent`: it creates the row or overwrites its title;
with `overwrite=False` it fills only a `NULL` title (the `ON CONFLICT` update has a
`WHERE title IS NULL`), so there is no read-then-write race either way. Telegram writes
it when the bot creates a topic (`resolve_context("new", topic_name=…)`), on the
`forum_topic_created` and `forum_topic_edited` service messages (a rename; an
icon-only edit has no name and is ignored), and — fill-only, in the background — from
`reply_to_message.forum_topic_created` of a topic's messages, which names a topic
created before titles were recorded (with its original name: a rename is never
undone). A failed write is logged and dropped. `BaseInterface.conversation_info` reads
it, with the conversation's link and whether it is direct (one-to-one with the bot). Migration `0005`
added the column (where missing), with no data import.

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
| `kind` | `turn_started`, `turn_ended`, `tool_started`, `injected`, `approval_requested`, `approval_resolved`, `file_sent`, `reflexed`, `delivered` |
| `at` | when the record was made (appended, not inserted: see below) |
| `data` | the record's other fields, JSON (JSONB on PostgreSQL), as `json.dumps(..., default=str)` writes them |

Platform message ids, as strings: `turn_started` has `message_ids`, the ids of the
platform messages the turn was built from, in order (a merged or debounced batch's and
an album's every one; `[]` on REST and for pushes and follow-ups without any; absent in
records from before it). `delivered`, written by the Telegram interface (not the
harness) once a turn's reply has been sent — interactive turns, agent pushes and
scheduled tasks, unsolicited turns — has `message_ids`: the messages the reply went
out as, text chunks and files, a message streamed by edits once; not typing, tool
status, approval prompts or error notes. It is recorded under the session the turn ran
in, in the conversation it was delivered to (an isolated push's session is its own).
A forward push (no turn) writes none.

A message the user sends while a turn is running joins that turn (`Harness.inject_user_message`)
and is then recorded as `injected` under the running turn's conversation and session,
with a `turn_started` message's fields: `text`, `user_id`, `message_ids`, `files`.
Injected messages a turn left unconsumed get a follow-up turn whose `turn_started` has
`follow_up: true`: it repeats those `injected` records, so readers of messages skip it.
Older records have neither: there the leftovers are the follow-up's `turn_started` and
consumed injections are not recorded. `injected` is queued once the harness has taken
the message, so it may land after the turn's `turn_ended`, or be lost if its caller is
cancelled meanwhile: both accepted. Files' size and SHA-256 are given up on after 3 s.

`events.add_listener` and `conversations.add_title_listener` register in-process
callbacks run after a write commits (the stored rows; a conversation whose title may
have changed). The chat search index (`docs/design/chat-search.md`) keeps up through
them. What a listener raises is logged, never the write's.

One index, `(conversation_id, id)`: a conversation's events in order, and its last
ones (the B-tree scanned backwards). That is all the reflexes' read needs:
`recent_messages` takes the conversation's last `RECENT_WINDOW` (400) records — every
session's, every kind — and picks from them the session's last *n* messages
(`turn_started`, `injected`, `turn_ended`) of turns someone was there for, as the old
reader took the conversation file's last 256 KB and then filtered it by session. So a
long history costs no more than a short one, and a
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

## Locations

`locations` (`aug/storage/locations.py`) holds the latest position each user shared in
each conversation — one row per (`conversation_id`, `user_id`), written by
`BaseInterface.record_location` for every position that arrives (first share and each
live update):

| Column | |
|---|---|
| `conversation_id`, `user_id` | composite primary key; no foreign key (most conversations have no `conversations` row) |
| `latitude`, `longitude` | double precision |
| `updated_at` | when AUG recorded it |
| `reported_at` | when the platform says it was taken; `NULL`: unknown |
| `live_until` | when the live share ends; `NULL`: not a live share |

`record` is one conditional upsert (`INSERT … ON CONFLICT DO UPDATE … WHERE`, the same
SQLAlchemy expression on both databases), so the database judges the row it actually
updates: a position the platform timestamped before the stored one is not written
(`record` returns `False`, so the agent isn't told either; an equal timestamp is
taken); `live_until` is a `live_period` counted from the share's send date (so edits
never extend it), else the stored expiry while it is still running (an edit without a
period), else `NULL` (a pin ends an expired share).

The throttle on agent runs a location starts is per conversation, not per user, so it
is two columns of `conversations`, not of `locations`: `location_run_at` (when the last
such run started; `NULL` never) and `location_throttle_seconds` (`NULL`: the default
300). Their first write creates the conversation's row, as a /clear does. `claim_run`
is atomic: it reads both columns, decides against `timestamps.now(session)`, and stamps
only if the row still holds what it read (or inserts the row if none, `ON CONFLICT DO
NOTHING`); a lost race re-reads, finds the winner's stamp and loses. Of concurrent
claims exactly one wins (the old load/save let several through).

A database failure while recording a position, claiming or stamping a run (any error:
a `StorageError`, a refused connection, a timeout; never a cancellation) is logged and
never costs the user's turn: an unrecorded position still reaches the agent (it is not
known to be stale), a failed claim does not wake it (a missed wake is cheaper than one
per update), a failed stamp lets the run go ahead. None of them holds a lock while it
waits for the database: recording and claiming come before routing, next to the reads
every incoming message already makes (its context id, its agent version), and the stamp
is decided under the routing lock but written once it is released. Reading or setting
the throttle (/throttle) raises, as a file error did.

## Service state

`service_state` (`aug/storage/service_state.py`) is small keyed runtime state the app
writes for itself: one row per item — `key` (primary key), `value` (a JSON object, JSONB
on PostgreSQL), `created_at` (when the key was first written) and `updated_at`. Items
are separate rows, so writing one never rewrites another: the process-wide lock the old
file needed for its read-modify-writes is gone. The keys, listed in the module's
docstring:

| Key | Value | Owner |
|---|---|---|
| `job:<name>` | `{"finished_at": iso}` | `aug/core/jobs.py` |
| `mcp_operation:<id>` | an `McpOperation` | `aug/core/mcp/manager.py` |
| `mcp_install_plan:<thread_id>` | an `McpInstallPlan` | `aug/core/mcp/install.py` |
| `claude_login` | `{"issued_at": iso}` | `aug/core/harness/claude_code/login.py` (written by a completed `/claude_login`, read for its status line) |

Values are plain JSON in and out; the owners validate them with their own pydantic
models. `get`, `put` (an upsert), `delete`, `entries(prefix)` (in `created_at` order,
then key: MCP operations are reconciled in the order they were recorded),
`update(key, change)`, the read-modify-write, and `update_many({key: change})`, several
of them in one transaction (all land or none), rows taken in the sorted order of their
stored keys so two batches never lock in a cycle (two keys stored as one are a
`ValueError`). `change` maps the current value to the
new one (or `None` to leave it), atomically: the row locked on PostgreSQL, and written
only if its `updated_at` is still as read, else read and changed again. Every write
moves `updated_at` strictly forward, at least a microsecond past the last, whatever the
clock says: `put` goes through `update`, so an `update` that read the row before a
`put` never overwrites it. Install plans (`get_or_build_plan`), operation state changes
(`update_operation_state`) and new operations (`record_operation`: written only where
no operation has that id yet, else another id is drawn) go through `update`;
`reconcile_operations` decides every pending operation's outcome first, then writes
them all with one `update_many`, each only if it is still unresolved (one resolved
meanwhile is neither overwritten nor reported twice). If that write fails, nothing is
resolved or reported: the next boot resolves and reports them. It runs in the startup
announcement's background task, not in the boot itself, judged by a snapshot the boot
takes once the MCP servers have connected (the config `load_all()` read and the health
it left), so a config change made while it waits never decides an earlier outcome: a statement stops at `command_timeout`, but asyncpg's wait for the server to
confirm the cancel has no deadline, so only the announcement may wait on it.
Strings are made storable as events' are (`aug/storage/storable.py`, shared): install
plans carry registry text.

`entries(prefix)` scans the table (`substr` on the key, then a sort), with no index for
it: the table is deliberately small, a few dozen rows. The MCP operations history is not
pruned, as it was not in the file; if it ever grows large, the prefix becomes a
namespace column indexed with `created_at`.

## Migration 0004

Migration `0004` added the two `conversations` columns, created `locations` and
`service_state` (each only where missing) and imported `data/state.json`, read as the
old state model read it — copies of its pydantic models in the migration, applied one
entry at a time (lax, unknown keys ignored): `jobs` (or, in a file without it, the
legacy `consolidation.last_light_run` / `last_deep_run` as `dream_light` / `dream_deep`),
every `locations.<conversation>.users.<user>` (unix floats as UTC; `reported_at` and
`live_until` 0 as `NULL`), each conversation's `last_run_at` (0: `NULL`) and
`throttle_seconds` (300: `NULL`) merged into its `conversations` row where those columns
are `NULL`, else into a new row (interface from the id's prefix, as in 0002; only when
there is something to store), `mcp.operations` in list order (`created_at` a
microsecond apart), `mcp.install_plans` and `claude_login.issued_at`. Empty times meant
"never" and import as nothing.

Where the old model would have rejected an entry — and with it the whole file, which
then broke every read of the state — only that entry is skipped, with a warning naming
it; so is one it accepted that can't be stored (a timestamp out of range, in the file
or once converted to UTC — `0001-01-01T00:00:00+01:00` parses but overflows — a non-finite
coordinate) and a repeated operation id. A missing file imports nothing; a blank one
too, with a warning; one that can't be read, or isn't valid JSON (the old loader failed
on it, as 0002 does), fails the migration naming it. A rerun leaves every key, location
and throttle column the database already holds alone. The summary line:
`Imported N service state item(s), M location(s) and K location throttle(s) from
…/state.json`.

The migration only reads the file. **Remove `data/state.json` by hand once the upgrade
is verified** (that log line, and `SELECT key FROM service_state`).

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
