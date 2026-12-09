"""Tests for aug.core.tools.tasks — agent-facing task management tools, on a real
(SQLite) database.

Behaviors under test:
  - create_task: DM thread_id → stores "default:{chat_id}"; topic thread_id → stores as-is
  - create_task: DB error → returns error string, does not raise
  - list_tasks: no tasks → returns informative message
  - list_tasks: tasks exist → returns formatted table
  - update_task: task found → confirms update
  - update_task: task not found → returns not-found message
  - delete_task: task found → confirms deletion
  - delete_task: task not found → returns not-found message
"""

from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from aug.core.tools.tasks import create_task, delete_task, list_tasks, update_task
from aug.storage import Database, tasks
from tests.fixtures.storage import (
    assert_no_sql_leak,
    drop_tasks_table,
    duplicate_name_error,
    missing_tasks_table_error,
)

_DM_CONFIG = {
    "configurable": {
        "thread_id": "tg-123456-0",
        "interface": "telegram",
        "sender_id": "123456",
    }
}

_TOPIC_CONFIG = {
    "configurable": {
        "thread_id": "tg-123456-topic-99",
        "interface": "telegram",
        "sender_id": "123456",
    }
}

_CRON_PARAMS = {"hour": 10, "minute": 0}


@pytest.fixture(autouse=True)
def _no_scheduler():
    """create_task registers the job with APScheduler; there is none in these tests."""
    with patch("aug.core.tools.tasks.add_task_job"), patch("aug.core.tools.tasks.cancel_job"):
        yield


async def _stored(name: str = "morning-news", **overrides) -> str:
    fields = {
        "name": name,
        "interface": "telegram",
        "thread_id": "default:123456",
        "message": "search for news",
        "schedule_type": "cron",
        "schedule_params": _CRON_PARAMS,
    }
    fields.update(overrides)
    return await tasks.create(**fields)


# ── create_task ───────────────────────────────────────────────────────────────


async def test_create_task_dm_thread_stores_default_with_chat_id(db: Database):
    """A task created from a DM thread stores 'default:{chat_id}' as thread_id."""
    result = await create_task.ainvoke(
        {
            "name": "morning-news",
            "schedule_type": "cron",
            "schedule_params": _CRON_PARAMS,
            "message": "search for news",
        },
        config=_DM_CONFIG,
    )

    assert "morning-news" in result
    task = await tasks.get_by_name("morning-news")
    assert task is not None
    assert task.thread_id == "default:123456"
    assert task.interface == "telegram"
    assert task.schedule_params == _CRON_PARAMS
    assert task.push_type == "agent"
    assert f"id: {task.id[:8]}…" in result


async def test_create_task_topic_thread_stores_specific_id(db: Database):
    """A task created from a topic thread stores the exact thread_id."""
    await create_task.ainvoke(
        {
            "name": "topic-task",
            "schedule_type": "cron",
            "schedule_params": _CRON_PARAMS,
            "message": "do something",
        },
        config=_TOPIC_CONFIG,
    )

    task = await tasks.get_by_name("topic-task")
    assert task is not None and task.thread_id == "tg-123456-topic-99"


async def test_create_task_registers_the_job_with_the_new_id(db: Database):
    with patch("aug.core.tools.tasks.add_task_job") as add_task_job:
        await create_task.ainvoke(
            {
                "name": "t",
                "schedule_type": "interval",
                "schedule_params": {"minutes": 30},
                "message": "m",
            },
            config=_DM_CONFIG,
        )

    task = await tasks.get_by_name("t")
    assert task is not None
    assert add_task_job.call_args.args[0] == task.id


async def test_create_task_db_error_returns_error_string(monkeypatch):
    """A database error should return an explicit failure message."""
    monkeypatch.setattr("aug.storage.database._database", None)  # not opened

    result = await create_task.ainvoke(
        {
            "name": "broken-task",
            "schedule_type": "cron",
            "schedule_params": _CRON_PARAMS,
            "message": "will fail",
        },
        config=_DM_CONFIG,
    )

    assert "failed" in result.lower()


async def test_create_task_with_a_taken_name_reports_the_drivers_error(store: Database):
    await _stored("dup")

    result = await create_task.ainvoke(
        {
            "name": "dup",
            "schedule_type": "cron",
            "schedule_params": _CRON_PARAMS,
            "message": "again",
        },
        config=_DM_CONFIG,
    )

    assert result == f"Failed to create task: {duplicate_name_error(store, 'dup')}"
    assert len(await tasks.list_all()) == 1


async def test_task_tools_report_a_database_failure_as_the_drivers_message(store: Database):
    """A real failure in the database (its table is gone) reaches the agent as the
    driver's own text: no SQL statement, parameters or SQLAlchemy link."""
    await _stored("t")
    await drop_tasks_table(store)
    error = missing_tasks_table_error(store)

    results = [
        await create_task.ainvoke(
            {
                "name": "new",
                "schedule_type": "cron",
                "schedule_params": _CRON_PARAMS,
                "message": "m",
            },
            config=_DM_CONFIG,
        ),
        await list_tasks.ainvoke({}, config=_DM_CONFIG),
        await update_task.ainvoke({"name": "t", "message": "x"}, config=_DM_CONFIG),
        await delete_task.ainvoke({"name": "t"}, config=_DM_CONFIG),
    ]

    assert results == [
        f"Failed to create task: {error}",
        f"Failed to list tasks: {error}",
        f"Failed to update task 't': {error}",
        f"Failed to delete task 't': {error}",
    ]
    for result in results:
        assert_no_sql_leak(result)


_NOT_JSON = "Object of type datetime is not JSON serializable"


def _aug_log(caplog: pytest.LogCaptureFixture) -> str:
    """What AUG's own loggers wrote (the drivers' DEBUG traces are not AUG's)."""
    return "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("aug."))


async def test_create_task_with_a_non_json_schedule_param_reports_the_original_error(
    store: Database, caplog: pytest.LogCaptureFixture
):
    """A value the JSON column cannot hold fails before the database: the agent and
    the log get json's own message (as before SQLAlchemy), not the INSERT with its
    parameters, and no row is written."""
    result = await create_task.ainvoke(
        {
            "name": "bad",
            "schedule_type": "date",
            "schedule_params": {"run_date": datetime(2027, 1, 1, tzinfo=UTC)},
            "message": "secret task message",
        },
        config=_DM_CONFIG,
    )

    assert result == f"Failed to create task: {_NOT_JSON}"
    assert _NOT_JSON in _aug_log(caplog)
    for text in (result, _aug_log(caplog)):
        assert_no_sql_leak(text)
        assert "secret task message" not in text
    assert await tasks.list_all() == []


async def test_update_task_with_a_non_json_schedule_param_reports_the_original_error(
    store: Database, caplog: pytest.LogCaptureFixture
):
    await _stored("t", message="secret task message")
    before = await tasks.get_by_name("t")

    result = await update_task.ainvoke(
        {"name": "t", "schedule_params": {"run_date": datetime(2027, 1, 1, tzinfo=UTC)}},
        config=_DM_CONFIG,
    )

    assert result == f"Failed to update task 't': {_NOT_JSON}"
    assert _NOT_JSON in _aug_log(caplog)
    for text in (result, _aug_log(caplog)):
        assert_no_sql_leak(text)
        assert "UPDATE " not in text and "secret task message" not in text
    assert await tasks.get_by_name("t") == before


# ── list_tasks ────────────────────────────────────────────────────────────────


async def test_list_tasks_empty_returns_informative_message(db: Database):
    result = await list_tasks.ainvoke({}, config=_DM_CONFIG)

    assert result == "No scheduled tasks."


async def test_list_tasks_returns_task_names(db: Database):
    await _stored("morning-news")
    await _stored("evening-check")
    once = await _stored("once", schedule_type="date", schedule_params={"run_date": "x"})
    await tasks.mark_fired(once)

    result = await list_tasks.ainvoke({}, config=_DM_CONFIG)

    assert "morning-news" in result
    assert "evening-check" in result
    assert "• once" in result and "[already fired]" in result


# ── update_task ───────────────────────────────────────────────────────────────


async def test_update_task_found_confirms_update(db: Database):
    await _stored("morning-news")

    result = await update_task.ainvoke(
        {"name": "morning-news", "message": "fetch tech headlines", "enabled": False},
        config=_DM_CONFIG,
    )

    assert result == "Task 'morning-news' updated (message, enabled)."
    task = await tasks.get_by_name("morning-news")
    assert task is not None
    assert task.message == "fetch tech headlines"
    assert task.enabled is False


async def test_update_task_concurrent_delete_returns_error(db: Database):
    """If the task is deleted between SELECT and UPDATE, return an explicit error."""
    task_id = await _stored("morning-news")
    get_by_name = tasks.get_by_name

    async def found_then_deleted(name: str):
        task = await get_by_name(name)
        await tasks.delete(task_id)
        return task

    with patch("aug.storage.tasks.get_by_name", side_effect=found_then_deleted):
        result = await update_task.ainvoke(
            {"name": "morning-news", "message": "too late"},
            config=_DM_CONFIG,
        )

    assert "could not be updated" in result.lower()


async def test_update_task_not_found_returns_not_found_message(db: Database):
    result = await update_task.ainvoke(
        {"name": "nonexistent", "message": "something"},
        config=_DM_CONFIG,
    )

    assert result == "Task 'nonexistent' not found."


# ── delete_task ───────────────────────────────────────────────────────────────


async def test_delete_task_found_confirms_deletion(db: Database):
    task_id = await _stored("morning-news")
    await _stored("other")

    with patch("aug.core.tools.tasks.cancel_job") as cancel_job:
        result = await delete_task.ainvoke({"name": "morning-news"}, config=_DM_CONFIG)

    assert result == "Task 'morning-news' deleted."
    assert [t.name for t in await tasks.list_all()] == ["other"]
    cancel_job.assert_called_once_with(task_id)


async def test_delete_task_not_found_returns_not_found_message(db: Database):
    result = await delete_task.ainvoke({"name": "nonexistent"}, config=_DM_CONFIG)

    assert result == "Task 'nonexistent' not found."
