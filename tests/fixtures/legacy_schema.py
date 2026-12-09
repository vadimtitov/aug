"""The schema SQL AUG ran on every boot before aug.storage (``aug/utils/db.py``'s
``_ensure_schema``, removed in 1.10.0), verbatim, in the order it ran.

Builds a "legacy" database — what production had before migrations — for the
PostgreSQL migration tests.
"""

_CREATE_THREADS_TABLE = """
CREATE TABLE IF NOT EXISTS threads (
    thread_id    TEXT PRIMARY KEY,
    agent_version TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL,
    updated_at   TIMESTAMPTZ NOT NULL
);
"""

_CREATE_REMINDERS_TABLE = """
CREATE TABLE IF NOT EXISTS reminders (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message           TEXT NOT NULL,
    trigger_at        TIMESTAMPTZ NOT NULL,
    fired             BOOLEAN NOT NULL DEFAULT FALSE,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    notification_interface  TEXT NOT NULL DEFAULT '',
    notification_target     TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS reminders_pending_idx
    ON reminders (trigger_at) WHERE fired = FALSE;
"""

_CREATE_SCHEDULED_TASKS_TABLE = """
CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            TEXT NOT NULL UNIQUE,
    interface       TEXT NOT NULL,
    thread_id       TEXT NOT NULL,
    message         TEXT NOT NULL,
    schedule_type   TEXT NOT NULL,
    schedule_params JSONB NOT NULL DEFAULT '{}',
    enabled         BOOLEAN NOT NULL DEFAULT TRUE,
    push_type       TEXT NOT NULL DEFAULT 'agent',
    fired_at        TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

_MIGRATE_REMINDERS_COLUMNS = """
ALTER TABLE reminders ADD COLUMN IF NOT EXISTS notification_interface TEXT NOT NULL DEFAULT '';
ALTER TABLE reminders ADD COLUMN IF NOT EXISTS notification_target     TEXT NOT NULL DEFAULT '';
ALTER TABLE reminders ADD COLUMN IF NOT EXISTS retry_count      INTEGER     NOT NULL DEFAULT 0;
ALTER TABLE reminders ADD COLUMN IF NOT EXISTS next_retry_at    TIMESTAMPTZ;
ALTER TABLE reminders ADD COLUMN IF NOT EXISTS last_error       TEXT;
ALTER TABLE reminders ADD COLUMN IF NOT EXISTS dead_lettered_at TIMESTAMPTZ;
"""

_MIGRATE_SCHEDULED_TASKS_COLUMNS = """
ALTER TABLE scheduled_tasks ADD COLUMN IF NOT EXISTS push_type TEXT NOT NULL DEFAULT 'agent';
ALTER TABLE scheduled_tasks ADD COLUMN IF NOT EXISTS fired_at  TIMESTAMPTZ;
"""

_MIGRATE_REMINDERS_TO_TASKS = """
INSERT INTO scheduled_tasks
    (name, interface, thread_id, message, schedule_type, schedule_params, push_type, created_at)
SELECT
    'reminder-' || substr(id::text, 1, 8) AS name,
    notification_interface                 AS interface,
    CASE
        WHEN notification_interface = 'telegram' AND notification_target <> ''
            THEN 'default:' || notification_target
        ELSE 'default'
    END                                    AS thread_id,
    chr(9200) || ' ' || message            AS message,
    'date'                                 AS schedule_type,
    jsonb_build_object(
        'run_date',
        to_char(trigger_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"')
    )                                          AS schedule_params,
    'forward'                              AS push_type,
    created_at
FROM reminders
WHERE fired = FALSE
  AND dead_lettered_at IS NULL
  AND trigger_at > NOW()
ON CONFLICT (name) DO NOTHING;
"""

_CREATE_OAUTH_TABLES = """
CREATE TABLE IF NOT EXISTS oauth_start_tokens (
    token       TEXT PRIMARY KEY,
    provider    TEXT NOT NULL,
    account     TEXT NOT NULL DEFAULT 'primary',
    expires_at  TIMESTAMPTZ NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS oauth_states (
    state         TEXT PRIMARY KEY,
    provider      TEXT NOT NULL,
    account       TEXT NOT NULL DEFAULT 'primary',
    code_verifier TEXT NOT NULL,
    redirect_uri  TEXT NOT NULL,
    issuer        TEXT,
    expires_at    TIMESTAMPTZ NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS oauth_tokens (
    provider          TEXT NOT NULL,
    account           TEXT NOT NULL DEFAULT 'primary',
    access_token_enc  BYTEA NOT NULL,
    refresh_token_enc BYTEA,
    token_type        TEXT NOT NULL DEFAULT 'Bearer',
    scopes            TEXT NOT NULL DEFAULT '',
    issuer            TEXT,
    expires_at        TIMESTAMPTZ,
    needs_reauth      BOOLEAN NOT NULL DEFAULT FALSE,
    last_error        TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (provider, account)
);

CREATE INDEX IF NOT EXISTS oauth_states_expiry_idx       ON oauth_states (expires_at);
CREATE INDEX IF NOT EXISTS oauth_start_tokens_expiry_idx ON oauth_start_tokens (expires_at);
"""

# The step that copied pending reminders into scheduled_tasks, on its own.
LEGACY_REMINDERS_IMPORT = _MIGRATE_REMINDERS_TO_TASKS

# _ensure_schema(): each statement in this order, on every boot.
LEGACY_SCHEMA_STATEMENTS: list[str] = [
    _CREATE_THREADS_TABLE,
    _CREATE_REMINDERS_TABLE,
    _MIGRATE_REMINDERS_COLUMNS,
    _CREATE_SCHEDULED_TASKS_TABLE,
    _MIGRATE_SCHEDULED_TASKS_COLUMNS,
    _MIGRATE_REMINDERS_TO_TASKS,
    _CREATE_OAUTH_TABLES,
]
