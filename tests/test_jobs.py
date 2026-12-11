"""Background jobs: the global list, scheduling, catch-up and manual runs."""

import asyncio
from datetime import UTC, datetime

import pytest

from aug.core.jobs import _JOB_FUNCTIONS, JOBS, JobRunner, JobSpec, _is_due
from aug.core.registry import NEW_CONVERSATION_PROFILE, list_agents
from aug.storage import StorageError, service_state

_DAILY = JobSpec(job="daily", cron="0 3 * * *", profile="p1")


class _Jobs:
    """When each job last finished, as the runner stores it (``service_state``)."""

    async def set(self, name: str, finished_at: str) -> None:
        await service_state.put(f"job:{name}", {"finished_at": finished_at})

    async def get(self, name: str) -> str | None:
        value = await service_state.get(f"job:{name}")
        return value["finished_at"] if value else None


@pytest.fixture
def state(db):
    return _Jobs()


def _runner(jobs, calls):
    async def job(harness):
        calls.append(harness)
        return "result"

    return JobRunner(
        jobs=jobs,
        functions={spec.job: job for spec in jobs},
        harness_for=lambda name: f"harness:{name}",
    )


def test_every_listed_job_exists_and_runs_on_a_registered_profile():
    assert {spec.job for spec in JOBS} == set(_JOB_FUNCTIONS)
    assert all(spec.profile in list_agents() for spec in JOBS)
    assert len({spec.job for spec in JOBS}) == len(JOBS)


def test_jobs_run_on_the_default_profile():
    """The dreams need nothing beyond the login a new chat already uses."""
    assert {spec.profile for spec in JOBS} == {NEW_CONVERSATION_PROFILE}


async def test_each_job_is_scheduled_and_caught_up_once_with_two_profiles_live(state):
    calls: list[str] = []
    other = JobSpec(job="weekly", cron="0 4 * * sun", profile="p2")
    runner = _runner([_DAILY, other], calls)
    await runner.start()
    try:
        await asyncio.sleep(0)  # the catch-up runs the never-run job
        await runner._catch_up
        assert sorted(runner.scheduled()) == ["daily", "weekly"]
        assert calls == ["harness:p1", "harness:p2"]
    finally:
        await runner.stop()


async def test_a_job_run_since_its_last_scheduled_time_is_not_caught_up(state):
    await state.set("daily", datetime.now(UTC).isoformat())
    calls: list[str] = []
    runner = _runner([_DAILY], calls)
    await runner.start()
    try:
        await runner._catch_up
        assert calls == []
    finally:
        await runner.stop()


async def test_a_manual_run_always_runs_and_records_it(state):
    before = datetime.now(UTC)
    await state.set("daily", before.isoformat())
    calls: list[str] = []
    runner = _runner([_DAILY], calls)

    assert await runner.run("daily") == "result"

    assert calls == ["harness:p1"]
    assert before <= datetime.fromisoformat(await state.get("daily")) <= datetime.now(UTC)


async def test_a_manual_run_of_an_unknown_job_raises(state):
    with pytest.raises(ValueError, match="nope"):
        await _runner([_DAILY], []).run("nope")


async def test_a_failed_scheduled_run_is_not_recorded_and_does_not_raise(state):
    async def broken(harness):
        raise RuntimeError("model down")

    runner = JobRunner(jobs=[_DAILY], functions={"daily": broken}, harness_for=str)
    await runner._run_if_due("daily")

    assert await state.get("daily") is None


async def test_no_two_job_runs_overlap(state):
    running = 0
    peak = 0

    async def slow(harness):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1

    weekly = JobSpec(job="weekly", cron="0 4 * * sun", profile="p1")
    runner = JobRunner(
        jobs=[_DAILY, weekly], functions={"daily": slow, "weekly": slow}, harness_for=str
    )
    await asyncio.gather(runner.run("daily"), runner._run_if_due("daily"), runner.run("weekly"))

    assert peak == 1


@pytest.mark.parametrize(
    ("last_run", "now", "due"),
    [
        (None, "2026-11-13T12:00:00", True),
        ("2026-11-13T03:00:05", "2026-11-13T12:00:00", False),  # ran at today's 03:00
        ("2026-11-12T03:00:05", "2026-11-13T02:59:00", False),  # today's 03:00 not yet
        ("2026-11-12T03:00:05", "2026-11-13T03:30:00", True),  # missed today's
        ("2026-11-10T03:00:05", "2026-11-13T01:00:00", True),  # down for days
    ],
)
def test_is_due(last_run, now, due):
    def parse(iso):
        return datetime.fromisoformat(iso).replace(tzinfo=UTC) if iso else None

    assert _is_due(_DAILY, parse(last_run), parse(now)) is due


def test_there_is_no_deep_dream():
    assert "dream_deep" not in _JOB_FUNCTIONS
    assert all(spec.job != "dream_deep" for spec in JOBS)


async def test_a_stored_deep_dream_run_still_schedules_the_rest(state):
    """Times from when the deep dream ran (as state.json imports them): its entry is
    ignored."""
    await state.set("dream_light", "2026-11-12T03:00:05+00:00")
    await state.set("dream_deep", "2026-11-08T04:00:05+00:00")
    calls: list[str] = []
    runner = JobRunner(
        functions={"dream_light": lambda harness: _record(calls, harness)},
        harness_for=lambda name: f"harness:{name}",
    )
    await runner.start()
    try:
        await runner._catch_up
        assert runner.scheduled() == ["dream_light"]
        assert calls == ["harness:" + NEW_CONVERSATION_PROFILE]  # the light one was due
    finally:
        await runner.stop()


async def _record(calls: list[str], harness: str) -> None:
    calls.append(harness)


async def test_a_job_run_before_a_restart_is_not_due_after_it(state):
    """Its finish time is in the database: a new runner (a restart) finds it."""
    calls: list[str] = []
    await _runner([_DAILY], calls).run("daily")

    runner = _runner([_DAILY], calls)
    await runner.start()
    try:
        await runner._catch_up
    finally:
        await runner.stop()

    assert calls == ["harness:p1"]


async def test_a_storage_failure_while_checking_is_logged_not_raised(state, monkeypatch, caplog):
    async def broken(key):
        raise StorageError("database is down")

    monkeypatch.setattr(service_state, "get", broken)
    calls: list[str] = []

    await _runner([_DAILY], calls)._run_if_due("daily")

    assert calls == []
    assert "job daily failed, will retry at its next run" in caplog.text
