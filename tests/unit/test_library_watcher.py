"""Tests for the library watcher loop and its per-batch database access."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cleanplex import database as db
from cleanplex import library_sync, watcher


def _item(guid):
    return SimpleNamespace(
        plex_guid=guid, title=guid, file_path=f"/m/{guid}.mkv", rating_key="1", library_id="l",
        library_title="L", content_rating="", media_type="movie", year=2020, show_guid="",
        part_files=[f"/m/{guid}.mkv"], duration_ms=1000, part_ids=[abs(hash(guid)) % 100000],
    )


async def test_process_items_queues_new_items_with_one_lookup_per_batch(setup_db):
    await db.upsert_scan_job("known", "known", "/m/known.mkv", "1", "l", "L")
    enqueue = AsyncMock()

    with patch.object(library_sync, "enqueue_versions", enqueue), \
         patch.object(library_sync, "import_sidecar", new=AsyncMock(return_value=False)), \
         patch.object(db, "get_scan_job_by_guid", new=AsyncMock()) as per_item:
        await library_sync.process_items([_item("known"), _item("new1"), _item("new2")], set())

    per_item.assert_not_called()
    queued_vids = enqueue.call_args_list[0].args[0]
    vmap = await db.get_title_versions_for_guids(["new1", "new2"])
    expected_vids = [v["id"] for g in ("new1", "new2") for v in vmap[g]]
    assert sorted(queued_vids) == sorted(expected_vids)
    assert set(await db.get_scan_jobs_by_guids(["known", "new1", "new2"])) == {"known", "new1", "new2"}


async def test_library_watcher_loop_runs_an_incremental_pass_and_skips_the_full_pass_when_not_due(setup_db):
    client = MagicMock()
    config = SimpleNamespace(is_configured=lambda: True)

    async def stop(_):
        raise asyncio.CancelledError

    with patch.object(library_sync, "incremental_pass", new=AsyncMock(return_value=0)) as inc, \
         patch.object(library_sync, "full_sync_due", new=AsyncMock(return_value=False)), \
         patch.object(library_sync, "full_pass", new=AsyncMock()) as full, \
         patch.object(watcher.asyncio, "sleep", stop), \
         pytest.raises(asyncio.CancelledError):
        await watcher.library_watcher_loop(AsyncMock(return_value=config), lambda: client)

    inc.assert_awaited_once_with(client)
    full.assert_not_awaited()


async def test_library_watcher_loop_waits_with_the_full_pass_while_plex_is_playing(setup_db):
    client = MagicMock()
    client.get_active_sessions = AsyncMock(return_value=[object()])
    config = SimpleNamespace(is_configured=lambda: True)

    async def stop(_):
        raise asyncio.CancelledError

    with patch.object(library_sync, "incremental_pass", new=AsyncMock(return_value=0)), \
         patch.object(library_sync, "full_sync_due", new=AsyncMock(return_value=True)), \
         patch.object(library_sync, "full_pass", new=AsyncMock()) as full, \
         patch.object(watcher.asyncio, "sleep", stop), \
         pytest.raises(asyncio.CancelledError):
        await watcher.library_watcher_loop(AsyncMock(return_value=config), lambda: client)

    full.assert_not_awaited()
