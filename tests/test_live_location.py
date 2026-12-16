"""Tests for live location tracking — the BaseInterface store and the Telegram handlers.

Positions and the per-conversation throttle are stored in the database
(``aug/storage/locations.py``); each test gets a fresh one."""

import asyncio
import contextlib
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import sqlalchemy as sa
from telegram import Chat, Location, Message, Update, User
from telegram.ext import filters

from aug.api.interfaces import base
from aug.api.interfaces.base import IncomingMessage, LocationContent
from aug.api.interfaces.telegram.utils import get_context_id
from aug.core.harness.langgraph.harness import LangGraphHarness, _render
from aug.core.run import AgentRun, run_registry
from aug.storage import StorageError, get_database, locations, schema
from aug.storage.locations import Location as StoredLocation

CHAT_ID = 123
CONVERSATION = "tg-123"  # what get_conversation_id("tg-123-0") resolves to
USER = User(id=7, first_name="V", is_bot=False)
OTHER_USER = User(id=8, first_name="W", is_bot=False)
CHAT = Chat(id=CHAT_ID, type=Chat.PRIVATE)
SENT = datetime(2026, 9, 11, 12, 0, tzinfo=UTC)  # when a share's original message went out
SENT_TS = SENT.timestamp()
EPOCH = datetime.fromtimestamp(0, UTC)

# Context ids, positions and the throttle all live in the database.
pytestmark = pytest.mark.usefixtures("db")


@pytest.fixture(autouse=True)
def allow_all_chats():
    with (
        patch("aug.api.interfaces.telegram.interface.is_allowed", return_value=True),
        patch("aug.api.interfaces.telegram.utils.is_allowed", return_value=True),
    ):
        yield


@pytest.fixture(autouse=True)
def clean_registry():
    run_registry.clear()
    yield
    run_registry.clear()


@pytest.fixture(autouse=True)
def langgraph_harness():
    """Every agent version resolves to a LangGraph harness, which starts the runs."""
    harness = LangGraphHarness(MagicMock(), MagicMock())
    with patch("aug.api.interfaces.base.get_harness", return_value=harness):
        yield harness


async def _preprocess(parts) -> str:
    incoming = IncomingMessage(
        parts=parts, interface="telegram", sender_id="1", context_id="tg-1-0", agent_version="x"
    )
    return _render(await base._preprocess(incoming))


@pytest.fixture()
def telegram_interface():
    from aug.api.interfaces.telegram.interface import TelegramInterface

    return TelegramInterface()


def _message(user=USER, date=None, **kwargs) -> Message:
    msg = Message(message_id=1, date=date, chat=CHAT, from_user=user, **kwargs)
    msg.set_bot(MagicMock())
    return msg


def _edited_location(
    lat=1.5, lon=2.5, live_period=None, topic_id=None, user=USER, date=None, edit_date=None
) -> Update:
    return Update(
        update_id=1,
        edited_message=_message(
            user=user,
            date=date,
            edit_date=edit_date,
            location=Location(latitude=lat, longitude=lon, live_period=live_period),
            message_thread_id=topic_id,
        ),
    )


def _new_location(lat=1.5, lon=2.5, live_period=None, user=USER, date=None) -> Update:
    return Update(
        update_id=1,
        message=_message(
            user=user,
            date=date,
            location=Location(latitude=lat, longitude=lon, live_period=live_period),
        ),
    )


def _at(timestamp: float | None) -> datetime | None:
    """A unix time as the store keeps it; None (or 0) for none."""
    return datetime.fromtimestamp(timestamp, UTC) if timestamp else None


async def _seed(
    users: dict | None = None,
    *,
    last_run_at: float | None = None,
    throttle_seconds: int | None = None,
    conversation: str = CONVERSATION,
) -> None:
    """Rows as earlier updates left them: each user's fields as unix times (absent or
    0: none; ``updated_at`` then the epoch), the conversation's throttle."""
    now = datetime.now(UTC)
    async with get_database().session() as session, session.begin():
        for uid, fields in (users or {}).items():
            session.add(
                schema.Location(
                    conversation_id=conversation,
                    user_id=uid,
                    latitude=fields.get("latitude", 0.0),
                    longitude=fields.get("longitude", 0.0),
                    updated_at=_at(fields.get("updated_at")) or EPOCH,
                    reported_at=_at(fields.get("reported_at")),
                    live_until=_at(fields.get("live_until")),
                )
            )
        if last_run_at is not None or throttle_seconds is not None:
            session.add(
                schema.Conversation(
                    conversation_id=conversation,
                    interface="telegram",
                    agent_version=None,
                    session=0,
                    created_at=now,
                    updated_at=now,
                    location_run_at=_at(last_run_at),
                    location_throttle_seconds=throttle_seconds,
                )
            )


async def _users(conversation: str = CONVERSATION) -> dict[str, StoredLocation]:
    return await locations.users(conversation)


async def _stored(user_id: str = "7") -> StoredLocation:
    return (await _users())[user_id]


async def _last_run(conversation: str = CONVERSATION) -> datetime | None:
    """When the conversation's last location-started run was stamped; None: never."""
    table = schema.Conversation
    async with get_database().session() as session:
        stamp = await session.scalar(
            sa.select(table.location_run_at).where(table.conversation_id == conversation)
        )
    return stamp.replace(tzinfo=UTC) if stamp is not None and stamp.tzinfo is None else stamp


def _recent(stamp: datetime | None) -> bool:
    return stamp is not None and abs(datetime.now(UTC) - stamp) < timedelta(seconds=5)


def _period(live: StoredLocation) -> float:
    """Seconds from when the position was recorded to when its share ends."""
    return (live.live_until - live.updated_at).total_seconds()


async def _handle(interface, update):
    """Run _handle_live_location, returning the mock standing in for run()."""
    with patch.object(interface, "run", new=AsyncMock()) as run_mock:
        await interface._handle_live_location(update, MagicMock())
    return run_mock


# ---------------------------------------------------------------------------
# The stored record
# ---------------------------------------------------------------------------


def test_is_live_and_age():
    now = datetime(2026, 9, 11, 12, 0, tzinfo=UTC)
    live = StoredLocation(
        conversation_id=CONVERSATION,
        user_id="7",
        latitude=1.0,
        longitude=1.0,
        updated_at=now - timedelta(seconds=30),
        reported_at=None,
        live_until=now + timedelta(seconds=60),
    )

    assert live.is_live(now)
    assert not live.is_live(now + timedelta(seconds=120))
    assert live.age(now) == timedelta(seconds=30)


def test_a_location_with_no_live_period_is_never_live():
    pin = StoredLocation(CONVERSATION, "7", 1.0, 1.0, SENT, reported_at=None, live_until=None)
    assert not pin.is_live(SENT)


def test_age_measures_from_the_reported_time():
    """The position's own timestamp is what makes it stale, not when we wrote it down."""
    now = SENT
    live = StoredLocation(
        CONVERSATION, "7", 1.0, 1.0, now, reported_at=now - timedelta(seconds=45), live_until=None
    )

    assert live.age(now) == timedelta(seconds=45)


async def test_positions_and_throttle_round_trip_through_the_database(telegram_interface):
    await _seed({"7": {"latitude": 1.5, "longitude": 2.5, "updated_at": 99.0}})
    await telegram_interface.set_location_throttle("tg-123-0", 600)

    live = await _stored()
    assert (live.latitude, live.longitude, live.user_id) == (1.5, 2.5, "7")
    assert live.updated_at == _at(99.0)
    assert (live.reported_at, live.live_until) == (None, None)
    assert await telegram_interface.location_throttle("tg-123-0") == 600


async def test_a_new_conversation_has_no_positions_and_the_default_throttle(telegram_interface):
    assert await telegram_interface.live_locations("tg-999-0") == {}
    assert await telegram_interface.location_throttle("tg-999-0") == 300
    assert await _last_run("tg-999") is None


# ---------------------------------------------------------------------------
# BaseInterface location store
# ---------------------------------------------------------------------------


async def _record(interface, user_id, location, context_id="tg-123-0") -> bool:
    return await interface.record_location(context_id, user_id, location)


async def test_record_location_round_trips_with_platform_times_converted(telegram_interface):
    """The wrapper stores what the storage layer stores (its rules are tested in
    test_locations.py), with the platform's unix times converted: live_period counts
    from the send date, however late the message reaches us."""
    accepted = await _record(
        telegram_interface,
        "7",
        LocationContent(
            latitude=51.5,
            longitude=-0.12,
            live_period=3600,
            sent_at=SENT_TS,
            reported_at=SENT_TS + 60,
        ),
    )

    assert accepted is True
    [(user, live)] = (await telegram_interface.live_locations("tg-123-0")).items()
    assert (user, live.latitude, live.longitude) == ("7", 51.5, -0.12)
    assert live.reported_at == SENT + timedelta(seconds=60)
    assert live.live_until == SENT + timedelta(seconds=3600)
    assert _recent(live.updated_at)
    stale = LocationContent(latitude=1.0, longitude=1.0, reported_at=SENT_TS)
    assert await _record(telegram_interface, "7", stale) is False


async def test_location_state_survives_a_new_session(telegram_interface):
    """Keying by conversation, not thread, means /clear cannot lose a live location."""
    await _record(
        telegram_interface,
        "7",
        LocationContent(latitude=51.5, longitude=-0.12),
        context_id="tg-123-0",
    )

    assert "7" in await telegram_interface.live_locations("tg-123-1")


async def test_topics_do_not_share_location_state(telegram_interface):
    await _record(
        telegram_interface,
        "7",
        LocationContent(latitude=1.0, longitude=1.0),
        context_id="tg-123-topic-5",
    )
    await telegram_interface.set_location_throttle("tg-123-topic-5", 900)

    assert await telegram_interface.live_locations("tg-123-topic-6") == {}
    assert await telegram_interface.location_throttle("tg-123-topic-6") == 300


async def test_claim_location_run_stamps_and_then_throttles(telegram_interface):
    await _seed(throttle_seconds=300)

    assert await telegram_interface.claim_location_run("tg-123-0") is True
    assert await telegram_interface.claim_location_run("tg-123-0") is False

    assert _recent(await _last_run())


async def test_a_storage_failure_while_recording_still_lets_the_position_through(
    telegram_interface, monkeypatch, caplog
):
    """A database failure must not cost the user's turn: the position is not known to
    be stale, so it reaches the agent; the throttle errs towards not waking it."""

    async def broken(*args, **kwargs):
        raise StorageError("database is down")

    for name in ("record", "claim_run", "stamp_run"):
        monkeypatch.setattr(locations, name, broken)
    location = LocationContent(latitude=1.0, longitude=1.0)

    assert await _record(telegram_interface, "7", location) is True
    assert await telegram_interface.claim_location_run("tg-123-0") is False
    await telegram_interface.stamp_location_run("tg-123-0")
    assert caplog.text.count("database is down") == 3


async def test_a_refused_database_connection_degrades_like_a_storage_error(
    telegram_interface, monkeypatch, caplog
):
    """What the driver raises when PostgreSQL can't be reached is not a StorageError
    (``Database.session()`` wraps only DBAPI errors): it must degrade all the same."""

    @contextlib.asynccontextmanager
    async def refused():
        raise ConnectionRefusedError(111, "Connect call failed")
        yield  # pragma: no cover

    monkeypatch.setattr(get_database(), "session", refused)
    location = LocationContent(latitude=1.0, longitude=1.0)

    assert await _record(telegram_interface, "7", location) is True
    assert await telegram_interface.claim_location_run("tg-123-0") is False
    await telegram_interface.stamp_location_run("tg-123-0")
    assert caplog.text.count("Connect call failed") == 3


async def test_a_cancelled_location_write_is_not_swallowed(telegram_interface, monkeypatch):
    """Degrading covers failures, never cancellation: /stop and shutdown must get through."""

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(locations, "record", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await _record(telegram_interface, "7", LocationContent(latitude=1.0, longitude=1.0))


@pytest.mark.asyncio
async def test_the_throttle_is_stamped_outside_the_routing_lock(telegram_interface, monkeypatch):
    """A slow database must not hold up routing for the conversation: the stamp waits
    for it only once the routing lock is released."""
    held: list[bool] = []
    stamp_run = locations.stamp_run

    async def watching(*args, **kwargs):
        held.append(run_registry.routing_lock("tg-123-0").locked())
        await stamp_run(*args, **kwargs)

    monkeypatch.setattr(locations, "stamp_run", watching)
    await _run_update(telegram_interface, _new_location(lat=51.5, lon=-0.12))

    assert held == [False]
    assert _recent(await _last_run())


# ---------------------------------------------------------------------------
# Handler routing — the filters must be mutually exclusive
# ---------------------------------------------------------------------------


def _matching_handlers(bot_app, update):
    return [
        h.callback.__name__
        for h in bot_app.handlers[0]  # group -1 holds only the unconfigured-bot guard
        if h.check_update(update) not in (False, None)
    ]


@pytest.fixture()
def bot_app(telegram_interface):
    with patch("aug.api.interfaces.telegram.interface.get_settings") as settings:
        settings.return_value.TELEGRAM_BOT_TOKEN = "1:TESTTOKEN"
        return telegram_interface.build_bot()


def test_edited_location_routes_to_live_location_handler(bot_app):
    assert _matching_handlers(bot_app, _edited_location()) == ["_handle_live_location"]


def test_new_location_routes_to_handle_input(bot_app):
    assert _matching_handlers(bot_app, _new_location()) == ["_handle_input"]


def test_edited_text_message_never_reaches_live_location(bot_app):
    """An edited text message must not be treated as a location update."""
    update = Update(update_id=1, edited_message=_message(text="typo fixed"))
    assert "_handle_live_location" not in _matching_handlers(bot_app, update)


@pytest.mark.asyncio
async def test_edited_text_message_is_dropped(telegram_interface):
    """_handle_text matches edited text, but its update.message guard drops it."""
    update = Update(update_id=1, edited_message=_message(text="typo fixed"))
    with patch.object(telegram_interface, "run", new=AsyncMock()) as run_mock:
        await telegram_interface._handle_text(update, MagicMock())
    run_mock.assert_not_awaited()


def test_filters_are_mutually_exclusive():
    edited_only = filters.LOCATION & filters.UpdateType.EDITED_MESSAGE
    new_only = filters.LOCATION & ~filters.UpdateType.EDITED_MESSAGE
    edited = _edited_location()
    new = _new_location()

    assert edited_only.check_update(edited) and not new_only.check_update(edited)
    assert new_only.check_update(new) and not edited_only.check_update(new)


# ---------------------------------------------------------------------------
# _handle_live_location behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_coordinates_are_persisted(telegram_interface):
    await _handle(telegram_interface, _edited_location(lat=51.5, lon=-0.12))

    live = await _stored()
    assert (live.latitude, live.longitude) == (51.5, -0.12)
    assert _recent(live.updated_at)


@pytest.mark.asyncio
async def test_update_is_keyed_by_sender_not_chat(telegram_interface):
    """Two people sharing in one chat must not overwrite each other."""
    await _handle(telegram_interface, _edited_location(lat=1.0, user=USER))
    await _handle(telegram_interface, _edited_location(lat=2.0, user=OTHER_USER))

    users = await _users()
    assert (users["7"].latitude, users["8"].latitude) == (1.0, 2.0)


@pytest.mark.asyncio
async def test_live_period_from_an_edit_sets_expiry(telegram_interface):
    await _handle(telegram_interface, _edited_location(live_period=3600))

    assert _period(await _stored()) == pytest.approx(3600)


@pytest.mark.asyncio
async def test_throttled_update_saves_but_does_not_run(telegram_interface):
    await _seed(last_run_at=time.time(), throttle_seconds=300)
    run_mock = await _handle(telegram_interface, _edited_location(lat=9.0))

    assert (await _stored()).latitude == 9.0
    run_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_elapsed_throttle_starts_a_run_and_stamps_last_run_at(telegram_interface):
    await _seed(last_run_at=time.time() - 600, throttle_seconds=300)
    run_mock = await _handle(telegram_interface, _edited_location())

    run_mock.assert_awaited_once()
    assert _recent(await _last_run())


@pytest.mark.asyncio
async def test_custom_throttle_is_respected(telegram_interface):
    await _seed(last_run_at=time.time() - 90, throttle_seconds=60)
    run_mock = await _handle(telegram_interface, _edited_location())

    run_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_one_users_run_throttles_the_whole_conversation(telegram_interface):
    """The throttle limits how often the agent is woken for a thread, whoever shares."""
    first = await _handle(telegram_interface, _edited_location(user=USER))
    second = await _handle(telegram_interface, _edited_location(user=OTHER_USER))

    first.assert_awaited_once()
    second.assert_not_awaited()
    assert set(await _users()) == {"7", "8"}  # still recorded


@pytest.mark.asyncio
async def test_concurrent_updates_wake_the_agent_once(telegram_interface):
    """Two updates whose gates race: the claim is atomic, so exactly one wakes it."""
    with patch.object(telegram_interface, "run", new=AsyncMock()) as run_mock:
        await asyncio.gather(
            telegram_interface._handle_live_location(_edited_location(user=USER), MagicMock()),
            telegram_interface._handle_live_location(
                _edited_location(user=OTHER_USER), MagicMock()
            ),
        )

    assert run_mock.await_count == 1


@pytest.mark.asyncio
async def test_active_run_does_not_bypass_the_throttle(telegram_interface, langgraph_harness):
    """An injected update is a new user message the agent answers: within the throttle
    it is recorded, and neither reaches run() nor the running turn."""
    last_run = time.time()
    await _seed(last_run_at=last_run, throttle_seconds=300)
    run = AgentRun(owner=langgraph_harness)
    run_registry.set("tg-123-0", run)

    run_mock = await _handle(telegram_interface, _edited_location(lat=9.0))

    assert (await _stored()).latitude == 9.0
    run_mock.assert_not_awaited()
    assert run.pending_agent_injection.empty()
    assert await _last_run() == _at(last_run)


@pytest.mark.asyncio
async def test_active_run_takes_an_unthrottled_update_and_it_is_stamped_once(
    telegram_interface, langgraph_harness
):
    """Throttle elapsed and a turn in flight: run() → handle() → owner.inject, and the
    claim's stamp is the only one."""
    await _seed(last_run_at=time.time() - 600, throttle_seconds=300)
    run = AgentRun(owner=langgraph_harness)
    run_registry.set("tg-123-0", run)

    with (
        patch("aug.api.interfaces.base._geocode", new=AsyncMock(return_value=_GEOCODED)),
        patch.object(telegram_interface, "_converse", new=AsyncMock()) as execute,
        patch.object(
            langgraph_harness, "inject_user_message", wraps=langgraph_harness.inject_user_message
        ) as inject,
        patch.object(locations, "claim_run", wraps=locations.claim_run) as claim,
        patch.object(locations, "stamp_run", wraps=locations.stamp_run) as stamp,
    ):
        await telegram_interface._handle_live_location(
            _edited_location(lat=51.5, lon=-0.12), MagicMock()
        )
        await asyncio.sleep(0.3)  # a new turn, were one started, would fire by now

    inject.assert_awaited_once()
    assert run.pending_agent_injection.get_nowait() == _GEOCODED
    execute.assert_not_awaited()
    assert claim.await_count == 1
    stamp.assert_not_awaited()
    assert _recent(await _last_run())
    assert run_registry.get("tg-123-0") is run


@pytest.mark.asyncio
async def test_rapid_updates_during_a_turn_inject_at_most_once(
    telegram_interface, langgraph_harness
):
    """Regression: a turn in flight and updates every few seconds. Each injected update
    used to get an answer and keep the turn going for the whole share; now one per
    throttle period gets through, and every position is still recorded."""
    run = AgentRun(owner=langgraph_harness)
    run_registry.set("tg-123-0", run)
    positions = [(51.5 + i / 100, -0.12) for i in range(6)]

    with (
        patch("aug.api.interfaces.base._geocode", new=AsyncMock(return_value=_GEOCODED)),
        patch.object(telegram_interface, "_converse", new=AsyncMock()) as execute,
    ):
        for i, (lat, lon) in enumerate(positions):
            await telegram_interface._handle_live_location(
                _edited_location(
                    lat=lat, lon=lon, date=SENT, edit_date=SENT + timedelta(seconds=3 * i)
                ),
                MagicMock(),
            )
            live = await _stored()
            assert (live.latitude, live.longitude) == (lat, lon)
        await asyncio.sleep(0.3)

    assert run.pending_agent_injection.qsize() == 1
    execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_finished_run_is_not_treated_as_active(telegram_interface):
    run = AgentRun()
    run.active = False
    run_registry.set("tg-123-0", run)
    await _seed(last_run_at=time.time(), throttle_seconds=300)

    run_mock = await _handle(telegram_interface, _edited_location())

    run_mock.assert_not_awaited()  # throttled, since there is no live run to inject into


@pytest.mark.asyncio
async def test_stopping_run_is_not_treated_as_active(telegram_interface):
    run = AgentRun()
    run.request_stop()
    run_registry.set("tg-123-0", run)
    await _seed(last_run_at=time.time(), throttle_seconds=300)

    run_mock = await _handle(telegram_interface, _edited_location())

    run_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_disallowed_user_is_ignored(telegram_interface):
    with patch("aug.api.interfaces.telegram.interface.is_allowed", return_value=False):
        run_mock = await _handle(telegram_interface, _edited_location())

    assert await _users() == {}
    run_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_edited_message_without_location_is_ignored(telegram_interface):
    update = Update(update_id=1, edited_message=_message(text="hello"))
    run_mock = await _handle(telegram_interface, update)

    assert await _users() == {}
    run_mock.assert_not_awaited()


# ---------------------------------------------------------------------------
# receive_message translation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_receive_message_reads_edited_location(telegram_interface):
    update = _edited_location(lat=10.0, lon=20.0, live_period=600)
    incoming = await telegram_interface.receive_message(update)

    assert incoming is not None
    assert incoming.parts == [
        LocationContent(latitude=10.0, longitude=20.0, live_period=600, sender_name="V")
    ]
    assert incoming.context_id == "tg-123-0"
    assert incoming.user_id == "7"
    assert incoming.sender_id == "123"  # the chat, which is where a reply goes


@pytest.mark.asyncio
async def test_receive_message_returns_none_without_any_message(telegram_interface):
    assert await telegram_interface.receive_message(Update(update_id=1)) is None


@pytest.mark.asyncio
async def test_timedelta_live_period_is_converted_to_seconds(telegram_interface):
    """PTB switches live_period to timedelta under PTB_TIMEDELTA=true."""
    update = _edited_location()
    object.__setattr__(update.edited_message.location, "_live_period", timedelta(hours=2))
    await _handle(telegram_interface, update)

    assert _period(await _stored()) == pytest.approx(7200)


# ---------------------------------------------------------------------------
# /throttle command
# ---------------------------------------------------------------------------


def _command_update() -> MagicMock:
    update = MagicMock()
    update.effective_chat.id = CHAT_ID
    update.effective_user.id = USER.id
    update.effective_message.message_thread_id = None
    update.effective_message.reply_text = AsyncMock()
    return update


async def _throttle(interface, args) -> str:
    update = _command_update()
    ctx = MagicMock()
    ctx.args = args
    await interface._handle_throttle(update, ctx)
    return update.effective_message.reply_text.call_args[0][0]


@pytest.mark.asyncio
async def test_throttle_without_args_shows_current_value(telegram_interface):
    await _seed(throttle_seconds=600)
    reply = await _throttle(telegram_interface, [])
    assert "600s" in reply


@pytest.mark.asyncio
async def test_throttle_shows_default_for_unknown_chat(telegram_interface):
    reply = await _throttle(telegram_interface, [])
    assert "300s" in reply


@pytest.mark.asyncio
async def test_throttle_sets_value(telegram_interface):
    reply = await _throttle(telegram_interface, ["900"])

    assert "900s" in reply
    assert await telegram_interface.location_throttle("tg-123-0") == 900


@pytest.mark.asyncio
async def test_throttle_set_keeps_the_conversations_agent_and_session(telegram_interface):
    await telegram_interface.set_agent_version("tg-123-0", "v13_kimi")
    await telegram_interface._handle_clear(_clear_update(), MagicMock())

    await _throttle(telegram_interface, ["900"])

    assert await telegram_interface.get_agent_version("tg-123-1") == "v13_kimi"
    assert await get_context_id(CHAT_ID, None) == "tg-123-1"
    assert await telegram_interface.location_throttle("tg-123-1") == 900


@pytest.mark.asyncio
async def test_throttle_rejects_values_below_minimum(telegram_interface):
    reply = await _throttle(telegram_interface, ["30"])
    assert "Minimum" in reply
    assert await telegram_interface.location_throttle("tg-123-0") == 300


@pytest.mark.asyncio
async def test_throttle_rejects_non_numeric(telegram_interface):
    reply = await _throttle(telegram_interface, ["soon"])
    assert "Usage" in reply
    assert await telegram_interface.location_throttle("tg-123-0") == 300


def _clear_update() -> MagicMock:
    update = _command_update()
    update.message.message_thread_id = None
    update.message.reply_text = AsyncMock()
    return update


@pytest.mark.asyncio
async def test_clear_preserves_live_location(telegram_interface):
    """/clear bumps the session counter — it must not wipe a live location in progress."""
    await _seed({"7": {"latitude": 51.5}}, throttle_seconds=600)

    await telegram_interface._handle_clear(_clear_update(), MagicMock())

    assert await get_context_id(CHAT_ID, None) == "tg-123-1"
    assert (await _stored()).latitude == 51.5
    assert await telegram_interface.location_throttle("tg-123-1") == 600


# ---------------------------------------------------------------------------
# End-to-end through the real BaseInterface.run() routing
# ---------------------------------------------------------------------------


_GEOCODED = "User's current location:\nAddress: Somewhere\nCoordinates: 51.5, -0.12"


@pytest.mark.asyncio
async def test_initial_share_is_saved_on_the_way_through_run(telegram_interface):
    """The first share arrives as a normal message — it must land in the store too."""
    with (
        patch("aug.api.interfaces.base._geocode", new=AsyncMock(return_value=_GEOCODED)),
        patch.object(telegram_interface, "_converse", new=AsyncMock()),
    ):
        await telegram_interface.run(_new_location(lat=51.5, lon=-0.12, live_period=900))

    live = await _stored()
    assert (live.latitude, live.longitude) == (51.5, -0.12)
    assert _recent(live.updated_at)
    assert _period(live) == pytest.approx(900)
    assert live.is_live()


@pytest.mark.asyncio
async def test_unthrottled_update_starts_a_real_run_with_the_location(telegram_interface):
    await _seed(last_run_at=time.time() - 600, throttle_seconds=300)

    with (
        patch("aug.api.interfaces.base._geocode", new=AsyncMock(return_value=_GEOCODED)),
        patch.object(telegram_interface, "_converse", new=AsyncMock()) as execute,
    ):
        await telegram_interface._handle_live_location(
            _edited_location(lat=51.5, lon=-0.12), MagicMock()
        )
        await asyncio.sleep(0.3)  # let the debounce window elapse

    execute.assert_awaited_once()
    incoming, message, _ctx = execute.await_args[0]
    assert _render(message) == _GEOCODED
    assert incoming.context_id == "tg-123-0"
    assert incoming.user_id == "7"


# ---------------------------------------------------------------------------
# The throttle is stamped where the run actually starts
# ---------------------------------------------------------------------------


async def _run_update(interface, update, incoming=None) -> None:
    """Drive the real BaseInterface.run() for *update*."""
    with (
        patch("aug.api.interfaces.base._geocode", new=AsyncMock(return_value=_GEOCODED)),
        patch.object(interface, "_converse", new=AsyncMock()),
    ):
        if incoming is not None:
            with patch.object(interface, "receive_message", AsyncMock(return_value=incoming)):
                await interface.run(update)
        else:
            await interface.run(update)
        await asyncio.sleep(0.3)  # let the debounce window elapse


@pytest.mark.asyncio
async def test_initial_share_consumes_the_throttle(telegram_interface):
    """A first share wakes the agent, so the update a minute later must not."""
    await _run_update(telegram_interface, _new_location(lat=51.5, lon=-0.12))

    assert _recent(await _last_run())
    assert await telegram_interface.claim_location_run("tg-123-0") is False


@pytest.mark.asyncio
async def test_a_run_that_finishes_after_the_claim_gets_a_new_turn(
    telegram_interface, langgraph_harness
):
    """The update wins its claim while a turn is in flight; the turn finishes while the
    update is still preprocessing. run() then starts one new turn, injects nothing, and
    restamps what the claim stamped."""
    await _seed(last_run_at=time.time() - 600, throttle_seconds=300)
    run = AgentRun(owner=langgraph_harness)
    run_registry.set("tg-123-0", run)
    geocoding, resume = asyncio.Event(), asyncio.Event()

    async def paused_geocode(*_args, **_kwargs) -> str:
        geocoding.set()
        await resume.wait()
        return _GEOCODED

    with (
        patch("aug.api.interfaces.base._geocode", new=paused_geocode),
        patch.object(telegram_interface, "_converse", new=AsyncMock()) as execute,
        patch.object(
            langgraph_harness, "inject_user_message", wraps=langgraph_harness.inject_user_message
        ) as inject,
        patch.object(locations, "claim_run", wraps=locations.claim_run) as claim,
        patch.object(locations, "stamp_run", wraps=locations.stamp_run) as stamp,
    ):
        handler = asyncio.create_task(
            telegram_interface._handle_live_location(
                _edited_location(lat=51.5, lon=-0.12), MagicMock()
            )
        )
        await geocoding.wait()
        assert claim.await_count == 1
        assert _recent(await _last_run())  # the claim's stamp
        run.active = False  # the turn finishes, as the harness ends it
        resume.set()
        await handler
        await asyncio.sleep(0.3)  # let the debounce window elapse

    inject.assert_awaited_once()  # tried, and refused: the run no longer accepts
    assert run.pending_agent_injection.empty()
    execute.assert_awaited_once()
    incoming, message, _ctx = execute.await_args[0]
    assert _render(message) == _GEOCODED
    assert incoming.context_id == "tg-123-0"
    assert claim.await_count == 1
    stamp.assert_awaited_once()  # the new turn's restamp
    assert _recent(await _last_run())
    live = await _stored()
    assert (live.latitude, live.longitude) == (51.5, -0.12)


@pytest.mark.asyncio
async def test_run_does_not_stamp_an_injected_location(telegram_interface, langgraph_harness):
    """run() leaves an injection unstamped: the live-location handler's claim has
    already stamped it, and stamping again would only move the clock."""
    run_registry.set("tg-123-0", AgentRun(owner=langgraph_harness))

    await _run_update(telegram_interface, _edited_location(lat=51.5, lon=-0.12))

    assert await _last_run() is None


@pytest.mark.asyncio
async def test_a_message_without_a_location_never_stamps_the_throttle(telegram_interface):
    update = Update(update_id=1, message=_message(text="hello"))

    await _run_update(telegram_interface, update)

    assert await _last_run() is None


# ---------------------------------------------------------------------------
# Sender fallback when an interface has no per-user id
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_location_without_a_user_id_is_keyed_by_sender(telegram_interface):
    """An interface with no per-user identity must not pile everyone under one key."""
    incoming = IncomingMessage(
        parts=[LocationContent(latitude=1.0, longitude=2.0)],
        interface="rest_api",
        sender_id="rest-caller",
        context_id="tg-123-0",
        agent_version="fake",
    )

    await _run_update(telegram_interface, MagicMock(), incoming=incoming)

    assert list(await _users()) == ["rest-caller"]


# ---------------------------------------------------------------------------
# Telegram timestamp extraction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_receive_message_carries_the_send_and_edit_dates(telegram_interface):
    edited = SENT + timedelta(minutes=5)
    update = _edited_location(live_period=3600, date=SENT, edit_date=edited)

    incoming = await telegram_interface.receive_message(update)

    part = incoming.parts[0]
    assert part.sent_at == SENT_TS  # anchors the expiry
    assert part.reported_at == edited.timestamp()  # orders the updates


@pytest.mark.asyncio
async def test_an_unedited_location_reports_at_its_send_date(telegram_interface):
    incoming = await telegram_interface.receive_message(_new_location(date=SENT))

    assert incoming.parts[0].reported_at == SENT_TS


@pytest.mark.asyncio
async def test_successive_edits_of_one_share_expire_at_the_same_moment(telegram_interface):
    """End to end: two edits an hour into a 3h share land on one expiry, not two."""
    for minutes in (60, 120):
        await _handle(
            telegram_interface,
            _edited_location(
                live_period=10800, date=SENT, edit_date=SENT + timedelta(minutes=minutes)
            ),
        )

    assert (await _stored()).live_until == SENT + timedelta(seconds=10800)


# ---------------------------------------------------------------------------
# A stale position is kept away from the agent, not just out of storage
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_stale_update_never_reaches_the_agent(telegram_interface):
    """Dropping it from storage is not enough — the agent must not be told either."""
    now = time.time()
    await _seed({"7": {"latitude": 2.0, "reported_at": now}})
    before = await _stored()

    run_mock = await _handle(
        telegram_interface,
        _edited_location(lat=1.0, date=SENT, edit_date=datetime.fromtimestamp(now - 60, tz=UTC)),
    )

    run_mock.assert_not_awaited()
    assert await _last_run() is None  # throttle untouched
    assert await _stored() == before


@pytest.mark.asyncio
async def test_a_fresh_update_still_reaches_the_agent(telegram_interface):
    now = time.time()
    await _seed({"7": {"latitude": 2.0, "reported_at": now - 60}})

    run_mock = await _handle(
        telegram_interface,
        _edited_location(lat=1.0, date=SENT, edit_date=datetime.fromtimestamp(now, tz=UTC)),
    )

    run_mock.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_stale_location_does_not_consume_the_throttle_in_run(telegram_interface):
    """run() is reached by other paths too — a dropped position must not stamp there."""
    now = time.time()
    await _seed({"7": {"latitude": 2.0, "reported_at": now}})

    await _run_update(
        telegram_interface,
        _new_location(lat=1.0, date=datetime.fromtimestamp(now - 60, tz=UTC)),
    )

    assert await _last_run() is None


# ---------------------------------------------------------------------------
# Sender attribution in the text the agent reads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_receive_message_names_the_sharer(telegram_interface):
    sharer = User(id=9, first_name="Vadim", last_name="K", is_bot=False)

    incoming = await telegram_interface.receive_message(_new_location(user=sharer))

    assert incoming.parts[0].sender_name == "Vadim K"


@pytest.mark.asyncio
async def test_geocoded_text_names_the_sharer():
    with patch("aug.api.interfaces.base.httpx.AsyncClient") as client:
        response = MagicMock()
        response.json.return_value = {"display_name": "10 Downing St, London"}
        client.return_value.__aenter__.return_value.get = AsyncMock(return_value=response)
        text = await _preprocess(
            [LocationContent(latitude=51.5, longitude=-0.12, sender_name="Vadim")]
        )

    assert text.startswith("Vadim's current location:")
    assert "10 Downing St, London" in text
    assert "51.5, -0.12" in text


@pytest.mark.asyncio
async def test_geocoded_text_falls_back_to_user_without_a_name():
    """Interfaces that supply no name keep the wording the agent already knows."""
    with patch("aug.api.interfaces.base.httpx.AsyncClient") as client:
        response = MagicMock()
        response.json.return_value = {"display_name": "Somewhere"}
        client.return_value.__aenter__.return_value.get = AsyncMock(return_value=response)
        text = await _preprocess([LocationContent(latitude=1.0, longitude=2.0)])

    assert text.startswith("User's current location:")


@pytest.mark.asyncio
async def test_two_sharers_are_distinguishable_in_one_conversation(telegram_interface):
    """The whole point: in a group, the agent can tell whose position is whose."""
    texts = []
    for user in (
        User(id=7, first_name="V", is_bot=False),
        User(id=8, first_name="W", is_bot=False),
    ):
        incoming = await telegram_interface.receive_message(_new_location(user=user))
        texts.append(incoming.parts[0].sender_name)

    assert texts == ["V", "W"]
