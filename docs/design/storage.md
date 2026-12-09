# Storage design

**Goal:** every piece of AUG's runtime state lives in one database, behind one module
(`aug/storage`), with an explicit schema and numbered migrations. `settings.json` is
pure configuration; `state.json` and `data/transcripts/` disappear.

## The module

- `aug/storage/schema.py` — every AUG table, declared once as a SQLAlchemy ORM class
  (`Thread`, `ScheduledTask`, …) on `Base`, whose one `MetaData` is the schema. A class
  is both the table and its typed row. Constraint and index names follow PostgreSQL's
  defaults.
- `aug/storage/database.py` — `Database`: the async engine, wait-for-ready, `migrate()`,
  `connect()` / `begin()` (migrations), `session()` (ORM). One per process
  (`open_database()` in the lifespan, `get_database()` elsewhere).
- ORM rules: no relationships, no lazy loading; sessions use `expire_on_commit=False`,
  one short-lived session per operation, never shared across concurrent tasks; rows
  are modified only inside `aug/storage`.
- `aug/storage/migrations/` — Alembic, configured in code (no `alembic.ini`), so it runs
  the same from the repo and inside the image. `versions/0001_baseline.py` onwards,
  numbered `0001`, `0002`, …
- Types are portable; PostgreSQL gets JSONB and the server defaults only it evaluates
  (`postgres_only`). AUG runs on PostgreSQL; the schema also builds on SQLite.
  SQLite support is schema portability only for now, not runtime parity: uuid values
  must be given explicitly (no server default) and timestamps lose their time zone.
- Every table in the database is AUG's except a fixed, named set of foreign ones
  (`FOREIGN_TABLES` in `database.py`: LangGraph's `checkpoints`, `checkpoint_blobs`,
  `checkpoint_writes`, `checkpoint_migrations`, and `alembic_version`), which no
  migration ever creates, changes or drops. So a table removed from `schema.py` shows
  up in `make migration` as a drop. A new non-AUG table sharing the database must be
  added to that set first.

## End state

| Table | Holds | Today |
|---|---|---|
| `conversations` | one row per conversation: agent version, interface, current session (Telegram's /clear counter), timestamps | `settings.json` → `conversations`, REST `threads`, `state.json` → `telegram.chats` |
| `events` | AUG's append-only record of every turn, per conversation | `data/transcripts/<conversation>.jsonl` |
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
2. **A5** — the raw-asyncpg queries (scheduled tasks, reminders, OAuth, REST threads)
   move behind `aug/storage`; the asyncpg pool in `aug/utils/db.py` goes away. From
   here on there is no SQL outside `aug/storage`.
3. **A2** — `conversations`: agent selection from `settings.json`, REST `threads`,
   Telegram's session counter from `state.json`.
4. **A3** — `events`, replacing the transcript files.
5. **A4** — `locations` and `service_state`; `state.json` is deleted.

Each step that moves data ships its import as a data migration in the same PR.

## Migration policy

- Every schema change is a migration; `schema.py` and the newest migration always agree
  (a test compares them on SQLite and PostgreSQL).
- AUG migrates at boot, before anything uses the database. A failed migration stops the
  boot; on PostgreSQL all pending migrations run in one transaction, so a failure leaves
  the database as it was. That transaction holds an advisory lock (processes booting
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
- Rolling back: an additive migration (new tables, nullable or defaulted columns,
  indexes) needs no restore — deploy the previous image, which still works on the
  newer schema. A1 is additive: the image before it ignores `alembic_version` and
  re-runs its own `CREATE … IF NOT EXISTS`, so rolling back A1 is just the previous
  image, with every write since kept.
- Restoring the backup is for an incompatible migration (dropped or renamed columns,
  moved data) only: stop AUG first so nothing writes, restore, then start the previous
  image — and say which backup is the recovery point, since everything written after
  it is lost.
- Downgrades exist for development (`0002` onwards). The baseline `0001` has none: it
  adopted tables that installs already had, so its `downgrade()` refuses rather than
  drop them — to start over, drop the database.
