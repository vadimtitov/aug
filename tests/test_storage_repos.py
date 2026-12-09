"""aug.storage's data modules — tasks, oauth, threads — against a real database.

Every test runs on SQLite, and on PostgreSQL too when TEST_POSTGRES_URL is set (see
tests/test_storage_postgres.py), each in a fresh database at the newest migration.
"""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import asyncpg
import pytest
import sqlalchemy as sa
from sqlalchemy import make_url
from sqlalchemy.exc import IntegrityError

from aug.storage import Database, oauth, schema, tasks, threads
from aug.storage import database as database_module
from aug.storage.tasks import ScheduledTask, TaskNameTaken

_SERVER_URL = os.environ.get("TEST_POSTGRES_URL")

_CRON_PARAMS = {"hour": 10, "minute": 0, "timezone": "Europe/Berlin"}


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param(
            "postgresql",
            marks=[
                pytest.mark.postgres,
                pytest.mark.skipif(not _SERVER_URL, reason="TEST_POSTGRES_URL not set"),
            ],
        ),
    ]
)
async def store(
    request: pytest.FixtureRequest, _migrated_sqlite: Path, tmp_path: Path, monkeypatch
) -> AsyncIterator[Database]:
    """The process's database at the newest migration: SQLite, or a fresh PostgreSQL
    database dropped afterwards."""
    if request.param == "sqlite":
        path = tmp_path / "aug.db"
        path.write_bytes(_migrated_sqlite.read_bytes())
        database = Database(f"sqlite+aiosqlite:///{path}")
        monkeypatch.setattr(database_module, "_database", database)
        yield database
        await database.dispose()
        return

    assert _SERVER_URL
    server = make_url(_SERVER_URL)
    name = f"aug_test_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(_dsn(server.render_as_string(hide_password=False)))
    await admin.execute(f'CREATE DATABASE "{name}"')
    database = Database(server.set(database=name).render_as_string(hide_password=False))
    try:
        await database.migrate()
        monkeypatch.setattr(database_module, "_database", database)
        yield database
    finally:
        await database.dispose()
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


# ── tasks ─────────────────────────────────────────────────────────────────────


async def test_create_returns_a_uuid_and_get_reads_the_row_back(store: Database) -> None:
    task_id = await _create_task("morning-news")

    assert uuid.UUID(task_id)
    task = await tasks.get(task_id)
    assert task == ScheduledTask(
        id=task_id,
        name="morning-news",
        interface="telegram",
        thread_id="default:123",
        message="search for news",
        schedule_type="cron",
        schedule_params=_CRON_PARAMS,
        enabled=True,
        fired_at=None,
        push_type="agent",
        created_at=task.created_at,  # type: ignore[union-attr]
    )


async def test_create_applies_the_server_defaults(store: Database) -> None:
    before = datetime.now(UTC) - timedelta(seconds=5)
    task = await tasks.get(await _create_task("t"))

    assert task is not None
    assert task.enabled is True
    assert task.push_type == "agent"
    assert task.created_at.tzinfo is not None
    assert task.created_at.utcoffset() == timedelta(0)
    assert before <= task.created_at <= datetime.now(UTC) + timedelta(seconds=5)


async def test_schedule_params_round_trip_as_a_dict(store: Database) -> None:
    params = {"run_date": "2026-06-01T09:00:00+00:00", "nested": {"a": [1, 2]}, "flag": True}
    task_id = await _create_task("once", schedule_type="date", schedule_params=params)

    task = await tasks.get(task_id)

    assert task is not None
    assert isinstance(task.schedule_params, dict)
    assert task.schedule_params == params


async def test_create_with_a_taken_name_raises(store: Database) -> None:
    await _create_task("dup")

    with pytest.raises(TaskNameTaken, match="'dup' already exists"):
        await _create_task("dup")
    assert [t.name for t in await tasks.list_all()] == ["dup"]


async def test_create_with_a_missing_column_is_not_reported_as_a_taken_name(
    store: Database,
) -> None:
    with pytest.raises(IntegrityError) as raised:
        await tasks.create(
            name="t",
            interface="telegram",
            thread_id="default",
            message=None,  # type: ignore[arg-type]
            schedule_type="cron",
            schedule_params={},
        )
    assert not isinstance(raised.value, TaskNameTaken)


async def test_get_and_get_by_name_miss_with_none(store: Database) -> None:
    assert await tasks.get(str(uuid.uuid4())) is None
    assert await tasks.get_by_name("missing") is None


async def test_get_by_name(store: Database) -> None:
    task_id = await _create_task("evening")

    task = await tasks.get_by_name("evening")

    assert task is not None and task.id == task_id


async def test_list_all_is_oldest_first(store: Database) -> None:
    ids = [await _create_task(name) for name in ("b", "c", "a")]
    # created_at has one-second resolution on SQLite: give each task its own.
    base = datetime(2026, 1, 1, tzinfo=UTC)
    async with store.session() as session, session.begin():
        for offset, task_id in zip((2, 0, 1), ids, strict=True):
            await session.execute(
                sa.update(schema.ScheduledTask)
                .where(schema.ScheduledTask.id == uuid.UUID(task_id))
                .values(created_at=base + timedelta(minutes=offset))
            )

    assert [t.name for t in await tasks.list_all()] == ["c", "a", "b"]


async def test_list_all_empty(store: Database) -> None:
    assert await tasks.list_all() == []


async def test_update_changes_the_given_fields(store: Database) -> None:
    task_id = await _create_task("t")

    updated = await tasks.update(
        task_id,
        name="renamed",
        message="new text",
        enabled=False,
        thread_id="tg-1-topic-2",
        push_type="forward",
    )

    assert updated is True
    task = await tasks.get(task_id)
    assert task is not None
    assert (task.name, task.message, task.enabled, task.thread_id, task.push_type) == (
        "renamed",
        "new text",
        False,
        "tg-1-topic-2",
        "forward",
    )


async def test_update_misses_with_false(store: Database) -> None:
    assert await tasks.update(str(uuid.uuid4()), message="x") is False


async def test_update_rejects_fields_outside_the_allow_list(store: Database) -> None:
    task_id = await _create_task("t")

    for field in ("id", "interface", "fired_at", "created_at"):
        with pytest.raises(ValueError, match="Cannot update fields"):
            await tasks.update(task_id, **{field: None})


async def test_update_with_no_fields_returns_false_and_changes_nothing(store: Database) -> None:
    task_id = await _create_task("t")
    before = await tasks.get(task_id)

    assert await tasks.update(task_id) is False
    assert await tasks.get(task_id) == before


async def test_update_to_a_taken_name_raises(store: Database) -> None:
    await _create_task("a")
    task_id = await _create_task("b")

    with pytest.raises(TaskNameTaken):
        await tasks.update(task_id, name="a")


@pytest.mark.parametrize(
    "change",
    [
        {"schedule_params": {"run_date": "2099-01-01T00:00:00+00:00"}},
        {"schedule_type": "interval"},
    ],
)
async def test_a_new_schedule_clears_fired_at(store: Database, change: dict) -> None:
    """A new schedule means a new run — otherwise a moved one-shot never fires again."""
    task_id = await _create_task("once", schedule_type="date")
    await tasks.mark_fired(task_id)

    await tasks.update(task_id, **change)

    task = await tasks.get(task_id)
    assert task is not None and task.fired_at is None


async def test_editing_the_message_leaves_fired_at_alone(store: Database) -> None:
    task_id = await _create_task("once", schedule_type="date")
    await tasks.mark_fired(task_id)

    await tasks.update(task_id, message="new text", enabled=False)

    task = await tasks.get(task_id)
    assert task is not None and task.fired_at is not None


async def test_mark_fired_stamps_now_in_utc(store: Database) -> None:
    task_id = await _create_task("once", schedule_type="date")
    before = datetime.now(UTC)

    assert await tasks.mark_fired(task_id) is True

    task = await tasks.get(task_id)
    assert task is not None and task.fired_at is not None
    assert task.fired_at.utcoffset() == timedelta(0)
    assert before - timedelta(seconds=1) <= task.fired_at <= datetime.now(UTC)


async def test_mark_fired_misses_with_false(store: Database) -> None:
    assert await tasks.mark_fired(str(uuid.uuid4())) is False


async def test_delete(store: Database) -> None:
    task_id = await _create_task("t")
    other = await _create_task("u")

    assert await tasks.delete(task_id) is True
    assert await tasks.delete(task_id) is False
    assert [t.id for t in await tasks.list_all()] == [other]


@pytest.mark.parametrize(
    "call",
    [
        lambda: tasks.get("not-a-uuid"),
        lambda: tasks.update("not-a-uuid", message="x"),
        lambda: tasks.mark_fired("not-a-uuid"),
        lambda: tasks.delete("not-a-uuid"),
    ],
)
async def test_a_task_id_that_is_not_a_uuid_raises(store: Database, call) -> None:
    """As asyncpg did (DataError: invalid input for query argument): an error, not a
    silent miss — fire_task lets it propagate to APScheduler's log."""
    await _create_task("t")

    with pytest.raises(ValueError, match="not a UUID"):
        await call()
    assert len(await tasks.list_all()) == 1


# ── oauth: start tokens and states ───────────────────────────────────────────


async def test_start_token_is_claimed_once(store: Database) -> None:
    await oauth.create_start_token("tok", "spotify", "work")

    assert await oauth.claim_start_token("tok") == oauth.ClaimedStartToken("spotify", "work")
    assert await oauth.claim_start_token("tok") is None
    assert await oauth.claim_start_token("never-minted") is None


async def test_start_token_expires_after_ten_minutes(store: Database) -> None:
    await oauth.create_start_token("tok", "spotify", "primary")
    expires_at = await _expires_at(store, schema.OAuthStartToken, "tok")
    assert timedelta(minutes=9) < expires_at - datetime.now(UTC) <= timedelta(minutes=10)

    await _expire(store, schema.OAuthStartToken, "tok")

    assert await oauth.claim_start_token("tok") is None


async def test_state_is_claimed_once(store: Database) -> None:
    await oauth.create_state("st", "spotify", "primary", "verifier", "https://x/cb", "https://iss")

    claimed = await oauth.claim_state("st")

    assert claimed == oauth.ClaimedState(
        provider="spotify",
        account="primary",
        code_verifier="verifier",
        redirect_uri="https://x/cb",
        issuer="https://iss",
    )
    assert await oauth.claim_state("st") is None


async def test_state_without_issuer(store: Database) -> None:
    await oauth.create_state("st", "strava", "primary", "v", "https://x/cb", None)

    claimed = await oauth.claim_state("st")

    assert claimed is not None and claimed.issuer is None


async def test_expired_state_cannot_be_claimed(store: Database) -> None:
    await oauth.create_state("st", "spotify", "primary", "v", "https://x/cb", None)
    expires_at = await _expires_at(store, schema.OAuthState, "st")
    assert timedelta(minutes=9) < expires_at - datetime.now(UTC) <= timedelta(minutes=10)

    await _expire(store, schema.OAuthState, "st")

    assert await oauth.claim_state("st") is None


@pytest.mark.postgres
@pytest.mark.skipif(not _SERVER_URL, reason="TEST_POSTGRES_URL not set")
@pytest.mark.parametrize("store", ["postgresql"], indirect=True)
async def test_concurrent_claims_of_one_state_have_exactly_one_winner(store: Database) -> None:
    await oauth.create_state("st", "spotify", "primary", "v", "https://x/cb", None)

    results = await asyncio.gather(*(oauth.claim_state("st") for _ in range(10)))

    assert sum(result is not None for result in results) == 1


# ── oauth: tokens ────────────────────────────────────────────────────────────


async def test_save_token_inserts_a_healthy_row(store: Database) -> None:
    expires_at = datetime(2026, 7, 1, 12, 0, tzinfo=timezone(timedelta(hours=2)))

    await _save("spotify", "primary", b"at", b"rt", expires_at=expires_at)

    token = await oauth.load_token("spotify", "primary")
    assert token == oauth.EncryptedToken(
        provider="spotify",
        account="primary",
        access_token_enc=b"at",
        refresh_token_enc=b"rt",
        token_type="Bearer",
        scopes="read",
        expires_at=datetime(2026, 7, 1, 10, 0, tzinfo=UTC),
        needs_reauth=False,
        last_error=None,
    )
    assert token.expires_at is not None and token.expires_at.tzinfo is UTC


async def test_save_token_replaces_and_keeps_the_refresh_token_when_none(
    store: Database,
) -> None:
    await _save("spotify", "primary", b"at1", b"rt1")
    await oauth.mark_needs_reauth("spotify", "primary", "invalid_grant")
    updated_before = await _updated_at(store, "spotify", "primary")

    await _save("spotify", "primary", b"at2", None, token_type="bearer", scopes="read write")

    token = await oauth.load_token("spotify", "primary")
    assert token is not None
    assert token.access_token_enc == b"at2"
    assert token.refresh_token_enc == b"rt1"  # COALESCE(new, stored)
    assert (token.token_type, token.scopes, token.expires_at) == ("bearer", "read write", None)
    assert token.needs_reauth is False
    assert token.last_error is None
    assert await _updated_at(store, "spotify", "primary") >= updated_before


async def test_save_token_rotates_the_refresh_token(store: Database) -> None:
    await _save("spotify", "primary", b"at1", b"rt1")

    await _save("spotify", "primary", b"at2", b"rt2")

    token = await oauth.load_token("spotify", "primary")
    assert token is not None and token.refresh_token_enc == b"rt2"


async def test_tokens_are_per_provider_and_account(store: Database) -> None:
    await _save("spotify", "primary", b"a", b"r")
    await _save("spotify", "work", b"b", None)

    work = await oauth.load_token("spotify", "work")
    primary = await oauth.load_token("spotify", "primary")
    assert work is not None and work.access_token_enc == b"b"
    assert primary is not None and primary.access_token_enc == b"a"
    assert await oauth.load_token("strava", "primary") is None


async def test_mark_needs_reauth_keeps_the_row(store: Database) -> None:
    await _save("spotify", "primary", b"at", b"rt")
    updated_before = await _updated_at(store, "spotify", "primary")

    await oauth.mark_needs_reauth("spotify", "primary", "invalid_grant")

    token = await oauth.load_token("spotify", "primary")
    assert token is not None
    assert token.needs_reauth is True
    assert token.last_error == "invalid_grant"
    assert token.access_token_enc == b"at"
    assert await _updated_at(store, "spotify", "primary") >= updated_before


async def test_mark_needs_reauth_of_a_missing_token_does_nothing(store: Database) -> None:
    await oauth.mark_needs_reauth("spotify", "primary", "x")

    assert await oauth.load_token("spotify", "primary") is None


async def test_delete_token(store: Database) -> None:
    await _save("spotify", "primary", b"at", b"rt")
    await _save("spotify", "work", b"at", b"rt")

    await oauth.delete_token("spotify", "primary")
    await oauth.delete_token("spotify", "primary")  # already gone: no error

    assert await oauth.load_token("spotify", "primary") is None
    assert await oauth.load_token("spotify", "work") is not None


async def test_count_and_list_connections(store: Database) -> None:
    assert await oauth.count_connections("spotify") == 0
    assert await oauth.list_connections() == []

    await _save("strava", "primary", b"a", None)
    await _save("spotify", "work", b"a", None)
    await _save("spotify", "primary", b"a", None)
    await oauth.mark_needs_reauth("spotify", "work", "dead")

    assert await oauth.count_connections("spotify") == 2
    assert await oauth.count_connections("strava") == 1
    assert await oauth.list_connections() == [
        oauth.Connection("spotify", "primary", needs_reauth=False),
        oauth.Connection("spotify", "work", needs_reauth=True),
        oauth.Connection("strava", "primary", needs_reauth=False),
    ]


# ── threads ──────────────────────────────────────────────────────────────────


async def test_thread_create_get_delete(store: Database) -> None:
    created = await threads.create("rest-1", "v13_kimi")

    assert created.created_at == created.updated_at
    assert created.created_at.tzinfo is not None
    fetched = await threads.get("rest-1")
    assert fetched is not None
    assert fetched.thread_id == "rest-1"
    assert fetched.agent_version == "v13_kimi"
    assert fetched.created_at.utcoffset() == timedelta(0)
    assert abs(fetched.created_at - created.created_at) < timedelta(milliseconds=1)

    assert await threads.delete("rest-1") is True
    assert await threads.get("rest-1") is None
    assert await threads.delete("rest-1") is False


async def test_thread_get_missing(store: Database) -> None:
    assert await threads.get("nope") is None


async def _create_task(
    name: str, schedule_type: str = "cron", schedule_params: dict | None = None
) -> str:
    return await tasks.create(
        name=name,
        interface="telegram",
        thread_id="default:123",
        message="search for news",
        schedule_type=schedule_type,  # type: ignore[arg-type]
        schedule_params=_CRON_PARAMS if schedule_params is None else schedule_params,
    )


async def _save(
    provider: str,
    account: str,
    access: bytes,
    refresh: bytes | None,
    *,
    token_type: str = "Bearer",
    scopes: str = "read",
    expires_at: datetime | None = None,
) -> None:
    await oauth.save_token(
        provider,
        account,
        access_token_enc=access,
        refresh_token_enc=refresh,
        token_type=token_type,
        scopes=scopes,
        expires_at=expires_at,
    )


async def _expires_at(store: Database, table, key: str) -> datetime:
    pk = table.token if table is schema.OAuthStartToken else table.state
    async with store.session() as session:
        value = await session.scalar(sa.select(table.expires_at).where(pk == key))
    assert value is not None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


async def _expire(store: Database, table, key: str) -> None:
    """Move a row's expiry one second into the past, as the clock would."""
    pk = table.token if table is schema.OAuthStartToken else table.state
    async with store.session() as session, session.begin():
        await session.execute(
            sa.update(table)
            .where(pk == key)
            .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
        )


async def _updated_at(store: Database, provider: str, account: str) -> datetime:
    table = schema.OAuthToken
    async with store.session() as session:
        value = await session.scalar(
            sa.select(table.updated_at).where(table.provider == provider, table.account == account)
        )
    assert value is not None
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _dsn(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)
