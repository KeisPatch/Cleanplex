"""The Cleanplex block in a title's Plex summary (#136)."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cleanplex import database as db
from cleanplex import plex_summary
from cleanplex.plex_client import PlexClient

pytestmark = pytest.mark.usefixtures("setup_db")


@pytest.fixture(autouse=True)
def utc_clock(monkeypatch):
    """Timestamps are shown in local time; pin it so the expected text does not depend on the host."""
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.fixture(autouse=True)
def fresh_enabled_cache(monkeypatch):
    """refresh_soon remembers the setting in the module; start each test from "not read yet"."""
    monkeypatch.setattr(plex_summary, "_enabled_cache", None)


async def _title(status="done", duration_ms=5_280_000, rating_key="7"):
    await db.upsert_scan_job(plex_guid="g", title="T", file_path="/m.mkv", rating_key=rating_key,
                             library_id="l", library_title="L")
    async with db.get_connection() as conn:
        await conn.execute("UPDATE scan_jobs SET status=?, duration_ms=?, finished_at='2026-10-29 10:00:00' "
                           "WHERE plex_guid='g'", (status, duration_ms))
        await conn.commit()


async def _lines():
    return plex_summary.describe(await db.get_summary_stats("g"))


async def test_a_scanned_title_is_described_by_what_was_found():
    await _title()
    await db.insert_segment("g", "T", 100_000, 160_000, labels="FEMALE_BREAST_EXPOSED", severity="medium")
    await db.insert_segment("g", "T", 300_000, 330_000, labels="FEMALE_BREAST_EXPOSED,MALE_GENITALIA_EXPOSED",
                            severity="high", source="siglip")

    assert await _lines() == [
        "Cleanplex scan: 2 segments found (scanned 2026-10-29 10:00)",
        "Flagged time: 1m 30s, 2% of the runtime (1h 28m)",
        "Found: exposed female breast ×2, exposed male genitalia ×1",
        "Severity: 1 high, 1 medium",
        "From: NudeNet 1, SigLIP 1",
    ]


async def test_overlapping_segments_count_their_shared_time_once():
    await _title()
    await db.insert_segment("g", "T", 100_000, 200_000, labels="BUTTOCKS_EXPOSED")
    await db.insert_segment("g", "T", 150_000, 250_000, labels="BUTTOCKS_EXPOSED")
    assert "Flagged time: 2m 30s" in (await _lines())[1]


async def test_a_title_with_nothing_found_says_so():
    await _title()
    assert await _lines() == ["Cleanplex scan: nothing found (scanned 2026-10-29 10:00)"]


async def test_pending_and_failed_titles_say_that_instead_of_a_count():
    await _title(status="pending")
    assert (await _lines())[0] == "Cleanplex scan: pending"
    await _title(status="failed")
    assert (await _lines())[0] == "Cleanplex scan: failed"


async def test_false_positives_are_left_out_of_the_counts_and_reported_as_reviewed():
    await _title()
    keep = await db.insert_segment("g", "T", 10_000, 20_000, labels="BUTTOCKS_EXPOSED")
    wrong = await db.insert_segment("g", "T", 50_000, 60_000, labels="BUTTOCKS_EXPOSED")
    await db.mark_segment_false_positive(wrong)

    lines = await _lines()

    assert lines[0].startswith("Cleanplex scan: 1 segment found")
    assert lines[-1] == "Reviewed: 1 marked as false positive"
    assert keep


async def test_corrections_are_reported_and_the_new_label_is_the_one_shown():
    await _title()
    sid = await db.insert_segment("g", "T", 10_000, 20_000, labels="BUTTOCKS_EXPOSED", severity="medium")
    await db.relabel_segment(sid, ["FEMALE_BREAST_EXPOSED"])

    lines = await _lines()

    assert "Found: exposed female breast ×1" in lines
    assert lines[-1] == "Reviewed: 1 label corrected"


async def test_deleting_a_segment_changes_the_description():
    await _title()
    a = await db.insert_segment("g", "T", 10_000, 20_000, labels="BUTTOCKS_EXPOSED")
    await db.insert_segment("g", "T", 50_000, 60_000, labels="BUTTOCKS_EXPOSED")
    await db.delete_segment(a)
    assert (await _lines())[0].startswith("Cleanplex scan: 1 segment found")


async def test_unknown_title_has_no_stats():
    assert await db.get_summary_stats("nope") is None


@pytest.mark.parametrize("ms, text", [(0, "0s"), (59_000, "59s"), (252_000, "4m 12s"), (5_280_000, "1h 28m")])
def test_duration_text(ms, text):
    assert plex_summary.duration_text(ms) == text


# ── writing it ──────────────────────────────────────────────────────────────────

async def test_refresh_now_writes_the_described_lines_for_the_titles_rating_key():
    await db.set_setting("plex_summary_enabled", "1")
    await _title()
    await db.insert_segment("g", "T", 10_000, 20_000, labels="BUTTOCKS_EXPOSED")
    client = MagicMock()
    client.update_cleanplex_summary = AsyncMock(return_value=True)

    with patch.object(plex_summary.plex_mod, "get_client", return_value=client):
        await plex_summary.refresh_now("g")

    kwargs = client.update_cleanplex_summary.call_args.kwargs
    assert kwargs["rating_key"] == "7"
    assert kwargs["details"][0].startswith("Cleanplex scan: 1 segment found")


async def test_refresh_now_skips_a_title_without_a_rating_key_or_scan_job():
    await db.set_setting("plex_summary_enabled", "1")
    client = MagicMock()
    client.update_cleanplex_summary = AsyncMock()
    with patch.object(plex_summary.plex_mod, "get_client", return_value=client):
        await plex_summary.refresh_now("unknown")
        await _title(rating_key="")
        await plex_summary.refresh_now("g")
    client.update_cleanplex_summary.assert_not_called()


async def test_a_plex_failure_does_not_raise():
    await _title()
    with patch.object(plex_summary.plex_mod, "get_client", side_effect=RuntimeError("plex down")):
        await plex_summary.refresh_now("g")


async def test_a_burst_of_changes_becomes_one_write(monkeypatch):
    await _title()
    monkeypatch.setattr(plex_summary, "DEBOUNCE_S", 0.05)
    calls = []

    async def fake(guid):
        calls.append(guid)

    monkeypatch.setattr(plex_summary, "refresh_now", fake)
    for _ in range(5):
        plex_summary.refresh_soon("g")
    await asyncio.sleep(0.3)
    assert calls == ["g"]


# ── the Plex client side ────────────────────────────────────────────────────────

def test_block_with_details_replaces_the_status_lines():
    block = PlexClient("http://plex", "t")._build_cleanplex_block("Scanned", 5, details=["A", "B"])
    assert block == "[[CLEANPLEX]]\nA\nB\n[[/CLEANPLEX]]"


async def test_an_unchanged_block_is_not_written_again():
    c = PlexClient("http://plex", "t")
    block = c._build_cleanplex_block("x", 0, details=["Cleanplex scan: nothing found"])
    item = MagicMock(summary=f"Plot.\n\n{block}")
    item.editSummary = MagicMock()

    async def fake_to_thread(func, *args, **kwargs):
        return item if func is c._get_server else func(*args, **kwargs)

    server = MagicMock()
    server.fetchItem = MagicMock(return_value=item)
    c._server = server
    with patch("cleanplex.plex_client.asyncio.to_thread", side_effect=fake_to_thread):
        ok = await c.update_cleanplex_summary("7", "done", 0, details=["Cleanplex scan: nothing found"])

    assert ok is True
    item.editSummary.assert_not_called()


async def test_a_changed_block_replaces_the_old_one_and_keeps_the_plot():
    c = PlexClient("http://plex", "t")
    old = c._build_cleanplex_block("x", 0, details=["Cleanplex scan: nothing found"])
    item = MagicMock(summary=f"Plot.\n\n{old}")
    written = []
    item.editSummary = MagicMock(side_effect=written.append)

    async def fake_to_thread(func, *args, **kwargs):
        return func(*args, **kwargs)

    server = MagicMock()
    server.fetchItem = MagicMock(return_value=item)
    c._server = server
    with patch("cleanplex.plex_client.asyncio.to_thread", side_effect=fake_to_thread):
        await c.update_cleanplex_summary("7", "done", 3, details=["Cleanplex scan: 3 segments found"])

    assert written == ["Plot.\n\n[[CLEANPLEX]]\nCleanplex scan: 3 segments found\n[[/CLEANPLEX]]"]


def test_local_time_converts_from_utc(monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    assert plex_summary.local_time("2026-10-29 14:00:00") == "2026-10-29 10:00"


def test_local_time_keeps_an_unparseable_stamp_readable():
    assert plex_summary.local_time("yesterday-ish") == "yesterday-ish"


# ── off by default, and removing what was written ──────────────────────────────

async def test_with_the_setting_off_nothing_calls_the_plex_client(monkeypatch):
    assert await db.get_setting("plex_summary_enabled") == "0"   # the default
    await _title()
    await db.insert_segment("g", "T", 10_000, 20_000, labels="BUTTOCKS_EXPOSED")
    get_client = MagicMock()
    monkeypatch.setattr(plex_summary, "DEBOUNCE_S", 0.01)
    with patch.object(plex_summary.plex_mod, "get_client", get_client):
        await plex_summary.refresh_now("g")
        plex_summary.refresh_soon("g")        # the cache now says off: returns without scheduling
        assert "g" not in plex_summary._pending
        await asyncio.sleep(0.05)
    get_client.assert_not_called()


async def test_turning_the_setting_off_stops_refresh_soon_at_once():
    plex_summary.set_enabled(False)
    plex_summary.refresh_soon("g")
    assert "g" not in plex_summary._pending


def test_stripping_the_block_gives_back_the_original_description_byte_for_byte():
    c = PlexClient("http://plex", "t")
    plot = "A lighthouse keeper's last winter.\n\nShe finds a letter — and a map.  Ünïcode stays."
    block = c._build_cleanplex_block("done", 2, details=["Cleanplex scan: 2 segments found", "Found: x ×2"])
    assert c._strip_cleanplex_block(f"{plot}\n\n{block}") == plot
    assert c._strip_cleanplex_block(block) == ""
    assert c._strip_cleanplex_block(plot) == plot


def _client_with(item):
    c = PlexClient("http://plex", "t")
    server = MagicMock()
    server.fetchItem = MagicMock(return_value=item)
    c._server = server
    return c


async def _no_thread(func, *args, **kwargs):
    return func(*args, **kwargs)


async def test_removing_a_block_writes_the_plain_description_and_unlocks_only_the_summary():
    plot = "Plot line one.\n\nPlot line two."
    item = MagicMock(summary=f"{plot}\n\n[[CLEANPLEX]]\nCleanplex scan: nothing found\n[[/CLEANPLEX]]")
    item.fields = [MagicMock(locked=True), MagicMock(locked=True)]
    item.fields[0].name, item.fields[1].name = "summary", "title"
    c = _client_with(item)
    with patch("cleanplex.plex_client.asyncio.to_thread", side_effect=_no_thread):
        done = await c.remove_cleanplex_block("7")
    item.edit.assert_called_once_with(**{"summary.value": plot, "summary.locked": 0})
    assert done == {"rating_key": "7", "before": item.summary, "after": plot, "was_locked": True}


async def test_a_summary_without_a_block_is_neither_rewritten_nor_unlocked():
    item = MagicMock(summary="Just the plot.")
    c = _client_with(item)
    with patch("cleanplex.plex_client.asyncio.to_thread", side_effect=_no_thread):
        assert await c.remove_cleanplex_block("7") is None
    item.edit.assert_not_called()
    item.editSummary.assert_not_called()


def _fake_cleanup_client(summaries: dict[str, str]):
    """A PlexClient stand-in over {rating_key: summary}; records every write."""
    real = PlexClient("http://plex", "t")
    client = MagicMock()
    client._strip_cleanplex_block = real._strip_cleanplex_block
    client.find_cleanplex_blocks = AsyncMock(side_effect=lambda keys: [
        {"rating_key": k, "summary": summaries[k], "locked": True} for k in keys if "[[CLEANPLEX]]" in summaries.get(k, "")])

    async def remove(key):
        before = summaries[key]
        summaries[key] = real._strip_cleanplex_block(before)
        return {"rating_key": key, "before": before, "after": summaries[key], "was_locked": True}

    client.remove_cleanplex_block = AsyncMock(side_effect=remove)
    return client


async def _scanned(*keys):
    for k in keys:
        await db.upsert_scan_job(plex_guid=f"g{k}", title=f"T{k}", file_path=f"/m{k}.mkv", rating_key=k,
                                 library_id="l", library_title="L")


async def test_a_dry_run_counts_blocks_and_shows_samples_without_writing(monkeypatch):
    await _scanned("1", "2", "3", "4", "5")
    block = "[[CLEANPLEX]]\nCleanplex scan: nothing found\n[[/CLEANPLEX]]"
    summaries = {"1": f"One.\n\n{block}", "2": "Two.", "3": f"Three.\n\n{block}", "4": block, "5": f"Five.\n\n{block}"}
    client = _fake_cleanup_client(summaries)
    with patch.object(plex_summary.plex_mod, "get_client", return_value=client):
        out = await plex_summary.run_cleanup(dry_run=True)
    client.remove_cleanplex_block.assert_not_called()
    assert out["with_block"] == 4 and out["checked"] == 5 and out["changed"] == 0 and out["finished"]
    assert [(x["rating_key"], x["after"]) for x in out["samples"]] == [("1", "One."), ("3", "Three."), ("4", "")]
    assert await db.get_setting(plex_summary.CLEANUP_CURSOR_KEY) == ""   # a check never moves the cursor


async def test_the_real_run_removes_each_block_and_resumes_after_the_cursor(monkeypatch):
    monkeypatch.setattr(plex_summary, "CLEANUP_DELAY_S", 0)
    await _scanned("2", "10", "30")
    block = "[[CLEANPLEX]]\nx\n[[/CLEANPLEX]]"
    summaries = {"2": f"Two.\n\n{block}", "10": f"Ten.\n\n{block}", "30": "Thirty."}
    client = _fake_cleanup_client(summaries)
    await db.set_setting(plex_summary.CLEANUP_CURSOR_KEY, "2")   # a run that stopped after key 2
    with patch.object(plex_summary.plex_mod, "get_client", return_value=client):
        out = await plex_summary.run_cleanup(dry_run=False)
    assert [c.args[0] for c in client.remove_cleanplex_block.call_args_list] == ["10"]
    assert summaries == {"2": f"Two.\n\n{block}", "10": "Ten.", "30": "Thirty."}
    assert out["changed"] == 1 and out["finished"]
    assert await db.get_setting(plex_summary.CLEANUP_CURSOR_KEY) == ""   # done: next run starts at the top


async def test_scanned_rating_keys_are_distinct_numeric_and_after_the_cursor():
    await _scanned("10", "9", "100")
    assert await db.get_scanned_rating_keys() == ["9", "10", "100"]
    assert await db.get_scanned_rating_keys(after=9) == ["10", "100"]
    assert await db.get_scanned_rating_keys(after=100) == []
