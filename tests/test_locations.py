"""aug.storage.locations — shared positions and the location-run throttle — on SQLite,
and on PostgreSQL when TEST_POSTGRES_URL is set (each test in a fresh database at the
newest migration)."""

import asyncio
from datetime import UTC, datetime, timedelta

from aug.storage import Database, conversations, get_database, locations, schema

_T0 = datetime(2026, 9, 11, 12, 0, tzinfo=UTC)


def _ago(seconds: float) -> datetime:
    return datetime.now(UTC) - timedelta(seconds=seconds)


# ── record / users ───────────────────────────────────────────────────────────


async def test_a_position_reads_back_with_aware_utc_times(store: Database) -> None:
    before = datetime.now(UTC)
    assert await locations.record("tg-1", "7", 51.5, -0.12, reported_at=_T0) is True

    [(user, live)] = (await locations.users("tg-1")).items()
    assert user == "7"
    assert (live.conversation_id, live.latitude, live.longitude) == ("tg-1", 51.5, -0.12)
    assert live.reported_at == _T0
    assert before <= live.updated_at <= datetime.now(UTC)
    assert live.updated_at.tzinfo is UTC and live.reported_at.tzinfo is UTC
    assert live.live_until is None


async def test_users_are_kept_apart_per_conversation(store: Database) -> None:
    await locations.record("tg-1", "8", 2.0, 2.0)
    await locations.record("tg-1", "7", 1.0, 1.0)
    await locations.record("tg-1-topic-5", "7", 5.0, 5.0)

    assert list(await locations.users("tg-1")) == ["7", "8"]
    assert [loc.latitude for loc in (await locations.users("tg-1-topic-5")).values()] == [5.0]
    assert await locations.users("tg-2") == {}


async def test_a_stale_position_is_dropped_and_a_fresh_one_replaces(store: Database) -> None:
    await locations.record("tg-1", "7", 2.0, 2.0, reported_at=_T0)
    before = (await locations.users("tg-1"))["7"]

    assert await locations.record("tg-1", "7", 1.0, 1.0, reported_at=_T0 - timedelta(1)) is False
    assert (await locations.users("tg-1"))["7"] == before  # nothing written
    # Another user has no stored order to violate.
    assert await locations.record("tg-1", "8", 5.0, 5.0, reported_at=_T0 - timedelta(1)) is True
    users = await locations.users("tg-1")
    assert users["7"] == before
    other = users["8"]
    assert (other.latitude, other.longitude) == (5.0, 5.0)

    assert await locations.record("tg-1", "7", 3.0, 3.0, reported_at=_T0 + timedelta(1)) is True
    assert (await locations.users("tg-1"))["7"].latitude == 3.0
    # The same timestamp again is taken.
    assert await locations.record("tg-1", "7", 3.5, 3.5, reported_at=_T0 + timedelta(1)) is True
    assert (await locations.users("tg-1"))["7"].latitude == 3.5
    # Untimestamped: always taken, and it clears the stored timestamp …
    assert await locations.record("tg-1", "7", 4.0, 4.0) is True
    assert (await locations.users("tg-1"))["7"].reported_at is None
    # … so any timestamped one is taken after it.
    assert await locations.record("tg-1", "7", 6.0, 6.0, reported_at=_T0 - timedelta(9)) is True
    assert (await locations.users("tg-1"))["7"].latitude == 6.0
    assert (await locations.users("tg-1"))["8"] == other  # untouched by "7"'s updates


async def test_live_until_semantics(store: Database) -> None:
    sent = _ago(1800)
    await locations.record("tg-1", "7", 1.0, 1.0, sent_at=sent, live_period=3600)
    first = (await locations.users("tg-1"))["7"]
    assert first.live_until == sent + timedelta(seconds=3600)
    assert first.is_live()

    # An edit that omits the period keeps the running expiry …
    await locations.record("tg-1", "7", 1.1, 1.1)
    assert (await locations.users("tg-1"))["7"].live_until == first.live_until
    # … restating it against the same send date does not extend it …
    await locations.record("tg-1", "7", 1.2, 1.2, sent_at=sent, live_period=3600)
    assert (await locations.users("tg-1"))["7"].live_until == first.live_until
    # … without a send date it counts from now.
    await locations.record("tg-2", "7", 1.0, 1.0, live_period=60)
    live = (await locations.users("tg-2"))["7"]
    assert live.live_until == live.updated_at + timedelta(seconds=60)


async def test_an_expired_share_is_not_kept_by_a_pin(store: Database) -> None:
    await locations.record("tg-1", "7", 1.0, 1.0, sent_at=_ago(3600), live_period=600)
    assert not (await locations.users("tg-1"))["7"].is_live()

    await locations.record("tg-1", "7", 2.0, 2.0)

    assert (await locations.users("tg-1"))["7"].live_until is None


async def test_concurrent_records_of_one_user_all_land_and_keep_the_newest(
    store: Database,
) -> None:
    await asyncio.gather(
        *(
            locations.record("tg-1", "7", float(i), 0.0, reported_at=_T0 + timedelta(seconds=i))
            for i in range(10)
        )
    )

    live = (await locations.users("tg-1"))["7"]
    assert live.latitude == 9.0
    assert live.reported_at == _T0 + timedelta(seconds=9)


async def test_ids_postgres_cannot_store_are_replaced_and_still_found(store: Database) -> None:
    await locations.record("rest-\x00x", "sender\ud800", 1.0, 2.0)
    await locations.set_throttle("rest-\x00x", "rest_api", 600)

    users = await locations.users("rest-\x00x")
    assert list(users) == ["sender�"]
    assert users["sender�"].conversation_id == "rest-�x"
    assert await locations.throttle("rest-�x") == 600


# ── the throttle ─────────────────────────────────────────────────────────────


async def test_claim_run_wins_once_per_throttle(store: Database) -> None:
    assert await locations.claim_run("tg-1", "telegram") is True
    assert await locations.claim_run("tg-1", "telegram") is False


async def test_claim_run_after_the_throttle_passes_wins_again(store: Database) -> None:
    await locations.set_throttle("tg-1", "telegram", 0)
    assert await locations.claim_run("tg-1", "telegram") is True
    assert await locations.claim_run("tg-1", "telegram") is True


async def test_concurrent_claims_have_exactly_one_winner(store: Database) -> None:
    """Without a row, and again once the throttle has passed: a racing load/save let
    several through."""
    for _ in range(2):
        results = await asyncio.gather(
            *(locations.claim_run("tg-1", "telegram") for _ in range(10))
        )
        assert results.count(True) == 1
        await _age_last_run("tg-1", timedelta(hours=1))


async def test_stamp_run_resets_the_clock(store: Database) -> None:
    await locations.stamp_run("tg-1", "telegram")
    assert await locations.claim_run("tg-1", "telegram") is False


async def test_throttle_defaults_and_set_keeps_the_row_selection(store: Database) -> None:
    assert await locations.throttle("tg-1") == locations.DEFAULT_THROTTLE_SECONDS == 300
    await conversations.set_agent("tg-1", "telegram", "v13_kimi")
    await conversations.bump_session("tg-1", "telegram")

    await locations.set_throttle("tg-1", "telegram", 900)
    await locations.stamp_run("tg-1", "telegram")

    assert await locations.throttle("tg-1") == 900
    row = await conversations.get("tg-1")
    assert (row.interface, row.agent_version, row.session) == ("telegram", "v13_kimi", 1)


async def test_a_throttle_write_creates_the_conversation_row(store: Database) -> None:
    await locations.claim_run("rest-abc", "rest_api")

    row = await conversations.get("rest-abc")
    assert (row.interface, row.agent_version, row.session) == ("rest_api", None, 0)


async def _age_last_run(conversation_id: str, by: timedelta) -> None:
    """Move the conversation's last location run back by ``by``."""
    table = schema.Conversation
    async with get_database().session() as session, session.begin():
        row = await session.get(table, conversation_id)
        row.location_run_at = row.location_run_at - by
