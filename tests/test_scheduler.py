"""Tests for one-shot task completion — the fired_at stamp and the reconciler.

A ``date`` task has no next run, but its row stays in ``scheduled_tasks``.  With no
way to record that it was over, the reconciler re-registered it with APScheduler
every 30 seconds, where it could only misfire — one warning per task per pass, for
ever.  ``fired_at`` is that record: ``fire_task`` stamps it on delivery, the
reconciler stamps a one-shot whose moment passed unfired, and it schedules only rows
where the stamp is absent.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from aug.core.dispatch import fire_task
from aug.storage import Database, tasks
from aug.storage.tasks import ScheduledTask
from aug.utils.scheduler import _is_missed_one_shot, _reconcile


def make_task(
    schedule_type: str,
    schedule_params: dict,
    *,
    enabled: bool = True,
    fired_at: datetime | None = None,
    task_id: str = "task-1",
) -> ScheduledTask:
    return ScheduledTask(
        id=task_id,
        name="test-task",
        interface="telegram",
        thread_id="default",
        message="hello",
        schedule_type=schedule_type,
        schedule_params=schedule_params,
        enabled=enabled,
        fired_at=fired_at,
        push_type="agent",
        created_at=datetime.now(UTC),
    )


# ---------------------------------------------------------------------------
# _is_missed_one_shot
# ---------------------------------------------------------------------------


def test_long_past_date_is_skipped():
    past = (datetime.now(UTC) - timedelta(days=90)).isoformat()
    assert _is_missed_one_shot(make_task("date", {"run_date": past})) is True


def test_future_date_is_scheduled():
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    assert _is_missed_one_shot(make_task("date", {"run_date": future})) is False


def test_just_due_date_is_still_scheduled():
    """A job that came due seconds ago may be mid-dispatch — never pull it."""
    just_now = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
    assert _is_missed_one_shot(make_task("date", {"run_date": just_now})) is False


def test_recurring_tasks_are_never_skipped():
    assert _is_missed_one_shot(make_task("interval", {"minutes": 30})) is False
    assert _is_missed_one_shot(make_task("cron", {"hour": 9})) is False


def test_postgres_text_timestamp_is_understood():
    """asyncpg can hand back '2026-05-21 23:38:00+00' — space separator, no offset minutes."""
    assert _is_missed_one_shot(make_task("date", {"run_date": "2026-05-21 23:38:00+00"})) is True


def test_naive_datetime_is_read_as_utc():
    past = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=1)
    assert _is_missed_one_shot(make_task("date", {"run_date": past})) is True


def test_missing_run_date_is_left_to_make_trigger():
    assert _is_missed_one_shot(make_task("date", {})) is False


def test_unparseable_run_date_is_left_to_make_trigger():
    assert _is_missed_one_shot(make_task("date", {"run_date": "next tuesday"})) is False


# ---------------------------------------------------------------------------
# _reconcile — against tasks stored in a real (SQLite) database
# ---------------------------------------------------------------------------


async def store_task(
    schedule_type: str, schedule_params: dict, *, name: str = "test-task", fired: bool = False
) -> str:
    task_id = await tasks.create(
        name=name,
        interface="telegram",
        thread_id="default",
        message="hello",
        schedule_type=schedule_type,  # type: ignore[arg-type]
        schedule_params=schedule_params,
    )
    if fired:
        await tasks.mark_fired(task_id)
    return task_id


def _app(jobs: list[str] | None = None) -> MagicMock:
    """Build an app whose scheduler holds *jobs*."""
    scheduler = MagicMock()
    scheduler.get_jobs.return_value = [SimpleNamespace(id=j) for j in (jobs or [])]

    app = MagicMock()
    app.state.scheduler = scheduler
    app.state._scheduler_cache = {}
    return app


async def _fired_at(task_id: str) -> datetime | None:
    task = await tasks.get(task_id)
    assert task is not None
    return task.fired_at


async def test_reconcile_ignores_a_task_that_already_fired(db: Database):
    """The stamp alone keeps it out — no date arithmetic involved."""
    task_id = await store_task("date", {"run_date": "2099-01-01T00:00:00+00:00"}, fired=True)
    stamped = await _fired_at(task_id)
    app = _app()

    await _reconcile(app)

    app.state.scheduler.add_job.assert_not_called()
    assert await _fired_at(task_id) == stamped  # already terminal — nothing written


async def test_reconcile_writes_off_a_one_shot_whose_moment_passed_unfired(db: Database):
    past = (datetime.now(UTC) - timedelta(days=90)).isoformat()
    task_id = await store_task("date", {"run_date": past})
    app = _app()

    await _reconcile(app)

    app.state.scheduler.add_job.assert_not_called()
    assert await _fired_at(task_id) is not None


async def test_reconcile_removes_a_lingering_past_one_shot_job(db: Database):
    """A job left over from before the write-off is cleaned up in the same pass."""
    past = (datetime.now(UTC) - timedelta(days=90)).isoformat()
    task_id = await store_task("date", {"run_date": past})
    app = _app(jobs=[task_id])

    await _reconcile(app)

    app.state.scheduler.remove_job.assert_called_once_with(task_id)


async def test_reconcile_survives_a_failed_write_off(db: Database):
    """A DB failure must not take down the reconcile pass for every other task."""
    past = (datetime.now(UTC) - timedelta(days=90)).isoformat()
    missed = await store_task("date", {"run_date": past}, name="missed")
    daily = await store_task("cron", {"hour": 9}, name="daily")
    app = _app()

    with patch("aug.storage.tasks.mark_fired", new=AsyncMock(side_effect=OSError("db gone"))):
        await _reconcile(app)

    scheduled = {call.kwargs["id"] for call in app.state.scheduler.add_job.call_args_list}
    assert scheduled == {daily}
    assert await _fired_at(missed) is None


async def test_reconcile_still_schedules_future_and_recurring_tasks(db: Database):
    future = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    one_shot = await store_task("date", {"run_date": future}, name="one-shot")
    daily = await store_task("cron", {"hour": 9}, name="daily")
    app = _app()

    await _reconcile(app)

    scheduled = {call.kwargs["id"] for call in app.state.scheduler.add_job.call_args_list}
    assert scheduled == {one_shot, daily}
    assert await _fired_at(one_shot) is None
    assert await _fired_at(daily) is None


async def test_reconcile_skips_disabled_tasks(db: Database):
    task_id = await store_task("cron", {"hour": 9})
    await tasks.update(task_id, enabled=False)
    app = _app(jobs=[task_id])

    await _reconcile(app)

    app.state.scheduler.add_job.assert_not_called()
    app.state.scheduler.remove_job.assert_called_once_with(task_id)


# ---------------------------------------------------------------------------
# Completion after delivery
# ---------------------------------------------------------------------------


@pytest.fixture()
def fire_push(db: Database):
    """fire_task with a registered app and a mocked delivery; yields the fire_push mock."""
    with (
        patch("aug.core.dispatch.get_app", return_value=MagicMock()),
        patch("aug.core.dispatch.fire_push", new=AsyncMock()) as fire_push,
    ):
        yield fire_push


async def test_delivered_one_shot_is_stamped(fire_push):
    task_id = await store_task("date", {"run_date": "2026-08-24T09:00:00+00:00"})

    await fire_task(task_id)

    fire_push.assert_awaited_once()
    assert fire_push.await_args.kwargs["message"] == "hello"
    assert await _fired_at(task_id) is not None


async def test_delivered_recurring_task_is_not_stamped(fire_push):
    """cron and interval tasks never end, so they must never carry a fired_at."""
    task_id = await store_task("cron", {"hour": 9})

    await fire_task(task_id)

    fire_push.assert_awaited_once()
    assert await _fired_at(task_id) is None


async def test_failed_one_shot_is_not_stamped(fire_push):
    """A failed delivery stays pending so its retry still has something to run."""
    fire_push.side_effect = RuntimeError("Telegram down")
    task_id = await store_task("date", {"run_date": "2026-08-24T09:00:00+00:00"})

    with patch("aug.core.dispatch._schedule_task_retry") as retry:
        await fire_task(task_id)

    assert await _fired_at(task_id) is None
    retry.assert_called_once()


async def test_fire_task_runs_a_stamped_task_so_retries_still_work(fire_push):
    """fire_task reads enabled, never fired_at — a retry after a write-off must deliver."""
    task_id = await store_task("date", {"run_date": "2026-08-24T09:00:00+00:00"}, fired=True)

    await fire_task(task_id, retry_count=1)

    fire_push.assert_awaited_once()


async def test_fire_task_skips_a_disabled_task(fire_push):
    task_id = await store_task("cron", {"hour": 9})
    await tasks.update(task_id, enabled=False)

    await fire_task(task_id)

    fire_push.assert_not_awaited()


async def test_fire_task_of_a_deleted_task_does_nothing(fire_push):
    task_id = await store_task("cron", {"hour": 9})
    await tasks.delete(task_id)

    await fire_task(task_id)

    fire_push.assert_not_awaited()


async def test_fire_task_with_an_id_that_is_not_a_uuid_raises(fire_push):
    """As with asyncpg (DataError): the error reaches APScheduler, which logs it."""
    with pytest.raises(ValueError, match="not a UUID"):
        await fire_task("not-a-uuid")

    fire_push.assert_not_awaited()


async def test_stamp_failure_does_not_raise(fire_push):
    """The message is already delivered; a failed bookkeeping write must not escape."""
    task_id = await store_task("date", {"run_date": "2026-08-24T09:00:00+00:00"})

    with (
        patch("aug.storage.tasks.mark_fired", new=AsyncMock(side_effect=OSError("db gone"))),
        patch("aug.core.dispatch._schedule_task_retry") as retry,
    ):
        await fire_task(task_id)

    retry.assert_not_called()  # delivery succeeded — this is not a retryable failure
    assert await _fired_at(task_id) is None
