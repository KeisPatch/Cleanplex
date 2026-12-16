"""Model inference in a child process and the memory guard (ml_process)."""

from __future__ import annotations

import asyncio
import operator
import os

import pytest

from cleanplex import ml_process
from cleanplex.ml_process import MiB, MemoryGuard, ModelProcess, ModelProcessDied


@pytest.fixture
def proc():
    p = ModelProcess("test", idle_release_s=60.0)
    yield p
    p.release("test over", kill=True)


async def test_calls_run_in_one_child_process_started_on_first_use(proc):
    assert not proc.running

    pids = await asyncio.gather(*(proc.run(os.getpid) for _ in range(5)))

    assert len(set(pids)) == 1
    assert pids[0] != os.getpid() and pids[0] == proc.pid
    assert await proc.run(operator.add, 2, 3) == 5


async def test_a_killed_child_raises_model_process_died_and_the_next_call_starts_a_new_one(proc):
    first = await proc.run(os.getpid)

    proc.release("test", kill=True)
    second = await proc.run(os.getpid)

    assert second != first


async def test_a_child_dying_mid_call_raises_model_process_died(proc):
    await proc.run(os.getpid)
    # os._exit in the child stands for the kernel's OOM kill: the process vanishes mid-call.
    with pytest.raises(ModelProcessDied):
        await proc.run(os._exit, 1)
    assert not proc.running
    assert await proc.run(operator.add, 1, 1) == 2


async def test_an_idle_child_is_released_only_after_the_timeout(proc):
    await proc.run(os.getpid)
    now = proc._last_used

    assert not proc.release_if_idle(now + 1)
    assert proc.release_if_idle(now + proc.idle_release_s + 1)
    assert not proc.running


async def test_tidy_replaces_a_child_holding_more_than_the_recycle_size(proc, monkeypatch):
    await proc.run(os.getpid)
    # The child reports its RSS after collecting; stand in for that call.
    async def fake_run(fn, *args):
        return 2000 * MiB
    monkeypatch.setattr(proc, "run", fake_run)

    assert await proc.tidy(recycle_above=1500 * MiB) == 2000 * MiB
    assert not proc.running


async def test_tidy_keeps_a_small_child(proc, monkeypatch):
    await proc.run(os.getpid)
    async def fake_run(fn, *args):
        return 300 * MiB
    monkeypatch.setattr(proc, "run", fake_run)

    await proc.tidy(recycle_above=1500 * MiB)
    assert proc.running


class _FakeProcess:
    name = "detect"
    pid = 42

    def __init__(self):
        self.released = []

    def release(self, reason, kill=False):
        self.released.append(kill)
        return True


def _guard(events, child):
    return MemoryGuard(3300, on_trip=lambda: events.append("trip"), on_clear=lambda: events.append("clear"),
                       processes=lambda: [child], root_pid=1)


def test_guard_trips_above_the_limit_pauses_and_kills_the_model_processes():
    events, child = [], _FakeProcess()
    guard = _guard(events, child)

    guard.check(3000 * MiB, {}, now=0)
    assert events == []

    guard.check(3400 * MiB, {1: ("python", 1500 * MiB), 42: ("python", 1900 * MiB)}, now=10)
    assert events == ["trip"]
    assert child.released == [True]


def test_guard_resumes_only_well_under_the_limit_and_after_the_minimum_pause():
    events, child = [], _FakeProcess()
    guard = _guard(events, child)
    guard.check(3400 * MiB, {}, now=0)

    guard.check(1000 * MiB, {}, now=ml_process.MIN_PAUSE_S - 1)  # too soon
    guard.check(3000 * MiB, {}, now=ml_process.MIN_PAUSE_S + 1)  # under the limit but not by enough
    assert events == ["trip"]

    guard.check(1000 * MiB, {}, now=ml_process.MIN_PAUSE_S + 2)
    assert events == ["trip", "clear"]
    assert guard.tripped_at is None


def test_guard_log_names_the_model_process_and_the_app():
    guard = _guard([], _FakeProcess())

    text = guard.describe({1: ("python", 900 * MiB), 42: ("python", 1800 * MiB), 7: ("ffmpeg", 300 * MiB),
                           8: ("nginx", 1 * MiB)})

    assert text == "detect model 1800 MB, app 900 MB, ffmpeg 300 MB"


def test_process_tree_usage_is_empty_without_proc(monkeypatch):
    def no_proc(path):
        raise OSError("no /proc")
    monkeypatch.setattr(ml_process.os, "listdir", no_proc)

    assert ml_process.process_tree_usage(1) == (0, {})


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
def test_process_tree_usage_counts_this_process():
    total, usage = ml_process.process_tree_usage(os.getpid())
    assert total > 0 and os.getpid() in usage
