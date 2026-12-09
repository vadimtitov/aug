"""Unit tests for the set_reminder tool, on a real (SQLite) database."""

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

from aug.core.tools.set_reminder import set_reminder
from aug.storage import Database, tasks
from aug.storage.tasks import ScheduledTask
from tests.fixtures.storage import (
    assert_no_sql_leak,
    drop_tasks_table,
    duplicate_name_error,
    missing_tasks_table_error,
)

_CONFIG = {"configurable": {"context_id": "test-thread", "interface": "telegram", "sender_id": ""}}


def _future_iso(hours: float = 2.0) -> str:
    return (datetime.now(tz=UTC) + timedelta(hours=hours)).isoformat()


def _invoke(when: str, message: str, config=None):
    return set_reminder.ainvoke({"when": when, "message": message}, config=config or _CONFIG)


async def _only_task() -> ScheduledTask:
    stored = await tasks.list_all()
    assert len(stored) == 1
    return stored[0]


async def test_set_reminder_invalid_datetime(db: Database):
    result = await _invoke("not-a-date", "hello")
    assert "invalid" in result.lower()
    assert await tasks.list_all() == []


async def test_set_reminder_past_datetime(db: Database):
    past = (datetime.now(tz=UTC) - timedelta(hours=1)).isoformat()
    result = await _invoke(past, "too late")
    assert "past" in result.lower()
    assert await tasks.list_all() == []


async def test_set_reminder_success(db: Database):
    when = _future_iso(2)

    result = await _invoke(when, "call dentist")

    assert "call dentist" in result
    task = await _only_task()
    assert task.name.startswith("reminder-")
    assert task.schedule_type == "date"
    assert task.schedule_params == {"run_date": datetime.fromisoformat(when).isoformat()}
    assert task.interface == "telegram"
    assert task.thread_id == "default"  # no sender_id


async def test_set_reminder_db_error(monkeypatch):
    monkeypatch.setattr("aug.storage.database._database", None)  # not opened

    result = await _invoke(_future_iso(2), "test")

    assert "failed" in result.lower()


async def test_set_reminder_with_a_taken_name_reports_the_drivers_error(store: Database):
    await tasks.create(
        name="reminder-abcdef12",
        interface="telegram",
        thread_id="default",
        message="first",
        schedule_type="date",
        schedule_params={"run_date": _future_iso(2)},
    )
    # Only the tool's name is fixed (its module's uuid); storage's ids stay random.
    fixed = SimpleNamespace(uuid4=lambda: uuid.UUID(int=0xABCDEF12 << 96))
    with patch("aug.core.tools.set_reminder.uuid", fixed):
        result = await _invoke(_future_iso(3), "second")

    assert result == f"Failed to save reminder: {duplicate_name_error(store, 'reminder-abcdef12')}"
    assert_no_sql_leak(result)
    assert len(await tasks.list_all()) == 1


async def test_set_reminder_reports_a_database_failure_as_the_drivers_message(store: Database):
    await drop_tasks_table(store)

    result = await _invoke(_future_iso(2), "test")

    assert result == f"Failed to save reminder: {missing_tasks_table_error(store)}"
    assert_no_sql_leak(result)


async def test_set_reminder_naive_datetime_accepted(db: Database):
    """Naive datetimes should be accepted and treated as UTC."""
    naive = (datetime.now() + timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%S")

    result = await _invoke(naive, "naive test")

    assert "naive test" in result
    task = await _only_task()
    assert task.schedule_params["run_date"] == f"{naive}+00:00"


async def test_set_reminder_stores_push_type_forward(db: Database):
    """Reminder tasks must be created with push_type='forward'."""
    config = {
        "configurable": {
            "context_id": "test-thread",
            "interface": "telegram",
            "sender_id": "999888777",
        }
    }

    result = await set_reminder.ainvoke(
        {"when": _future_iso(1), "message": "buy milk"}, config=config
    )

    assert "buy milk" in result
    assert (await _only_task()).push_type == "forward"


async def test_set_reminder_thread_id_uses_sender_id(db: Database):
    """Thread ID should embed the sender_id for deterministic Telegram routing."""
    config = {
        "configurable": {
            "context_id": "tg-123-1",
            "interface": "telegram",
            "sender_id": "123",
        }
    }

    await set_reminder.ainvoke({"when": _future_iso(1), "message": "ping"}, config=config)

    assert (await _only_task()).thread_id == "default:123"


async def test_set_reminder_message_has_clock_prefix(db: Database):
    """Stored message must have the ⏰ prefix."""
    await _invoke(_future_iso(1), "take meds")

    assert (await _only_task()).message == "⏰ take meds"
