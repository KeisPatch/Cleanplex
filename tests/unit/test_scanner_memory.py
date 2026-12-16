"""Scanner side of the memory work: model process mode, memory pause, worker count (ml_process)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

import cleanplex.scanner as scanner
from cleanplex import database as db
from cleanplex import ml_process
from cleanplex.config import Config
from tests.unit.test_scanner_refine import _job

GiB = 1024 ** 3


@pytest.fixture(autouse=True)
def clean_state():
    yield
    scanner._replace_inference_pool(None)
    scanner._memory_paused = False
    scanner._model_deaths.clear()


def test_worker_count_drops_to_one_when_the_host_is_low_on_memory():
    assert scanner.worker_count_for(2, int(2.5 * GiB)) == 1
    assert scanner.worker_count_for(2, 6 * GiB) == 2
    assert scanner.worker_count_for(2, None) == 2  # no /proc/meminfo: trust the setting
    assert scanner.worker_count_for(1, 1 * GiB) == 1


def test_model_process_mode_replaces_the_thread_pool(monkeypatch):
    monkeypatch.setenv(ml_process.ENABLED_ENV, "1")

    scanner._replace_inference_pool(2)

    assert scanner._inference_pool is None
    assert isinstance(scanner._model_process, ml_process.ModelProcess)
    assert scanner.model_processes() == [scanner._model_process]
    scanner._replace_inference_pool(None)
    assert scanner._model_process is None


def test_without_the_setting_the_thread_pool_stays(monkeypatch):
    monkeypatch.delenv(ml_process.ENABLED_ENV, raising=False)

    scanner._replace_inference_pool(2)

    assert scanner._model_process is None and scanner._inference_pool is not None
    assert scanner.model_processes() == []


def test_the_memory_pause_shows_as_paused():
    assert not scanner.is_paused()
    scanner.set_memory_pause(True)
    assert scanner.is_paused()
    scanner.set_memory_pause(False)
    assert not scanner.is_paused()


def _dying_classify(*args, **kwargs):
    raise ml_process.ModelProcessDied("detect model process died")


async def _scan_with_dying_model(tmp_path):
    async def batch(path, step_ms, duration_ms, size, hardware=False):
        yield 0, b"frame"

    with patch.object(scanner, "extract_frames_batch", batch), \
         patch.object(scanner, "get_duration_ms", AsyncMock(return_value=60_000)), \
         patch.object(scanner, "_classify_frame", _dying_classify):
        await scanner.scan_video("g", Config(scan_step_ms=2000, siglip_enabled=False))


@pytest.mark.usefixtures("setup_db")
async def test_a_scan_whose_model_process_dies_is_requeued_then_failed_the_second_time(tmp_path):
    await _job(tmp_path)

    await _scan_with_dying_model(tmp_path)
    job = await db.get_scan_job_by_guid("g")
    assert job["status"] == "pending"

    await _scan_with_dying_model(tmp_path)
    job = await db.get_scan_job_by_guid("g")
    assert job["status"] == "failed"
    assert "model process died" in (job.get("error_msg") or "")


@pytest.mark.usefixtures("setup_db")
async def test_a_model_process_stopped_by_the_memory_guard_does_not_count_against_the_title(tmp_path):
    await _job(tmp_path)
    scanner._memory_paused = True  # the guard tripped and killed the child

    await _scan_with_dying_model(tmp_path)
    await _scan_with_dying_model(tmp_path)

    assert (await db.get_scan_job_by_guid("g"))["status"] == "pending"


@pytest.mark.usefixtures("setup_db")
async def test_a_memory_pause_requeues_a_running_scan(tmp_path):
    await _job(tmp_path)

    async def batch(path, step_ms, duration_ms, size, hardware=False):
        for t in range(0, duration_ms + 1, step_ms):
            scanner._memory_paused = True  # the guard trips while the scan runs
            yield t, b"frame"

    with patch.object(scanner, "extract_frames_batch", batch), \
         patch.object(scanner, "get_duration_ms", AsyncMock(return_value=60_000)), \
         patch.object(scanner, "_classify_frame", lambda *a, **k: (False, 0.0, [])):
        await scanner.scan_video("g", Config(scan_step_ms=2000, siglip_enabled=False))

    assert (await db.get_scan_job_by_guid("g"))["status"] == "pending"
