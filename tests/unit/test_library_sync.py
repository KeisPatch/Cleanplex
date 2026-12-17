"""Tests for the paced library sync: incremental delta, daily full pass, cast chunking and Plex backoff."""

import json
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import requests
from httpx import ASGITransport, AsyncClient
from plexapi.exceptions import BadRequest, NotFound

from cleanplex import database as db
from cleanplex import library_sync
import cleanplex.plex_client as plex_mod
from cleanplex.plex_client import PlexClient, is_transient_plex_error


def _item(guid, section="1"):
    return SimpleNamespace(
        plex_guid=guid, title=guid, file_path=f"/m/{guid}.mkv", rating_key=guid, library_id=section,
        library_title="L", content_rating="", media_type="movie", year=2020, show_guid="",
        part_files=[f"/m/{guid}.mkv"], duration_ms=1000, part_ids=[abs(hash(guid)) % 100000],
    )


class FakePlex:
    """Plex with numbered items per section, recording every page request."""

    def __init__(self, sections: dict[str, int], updated: dict[str, int] | None = None, playing=False):
        self.sections = sections
        self.updated = updated or {}  # section -> how many items count as updated in the delta
        self.calls: list[dict] = []
        self.playing = playing

    async def get_library_sections(self):
        return [SimpleNamespace(section_id=s, title=f"S{s}", section_type="movie") for s in self.sections]

    async def get_library_page(self, section_id, section_type, title, start, size, since=None):
        self.calls.append({"section": section_id, "start": start, "size": size, "since": since})
        total = self.updated.get(section_id, 0) if since is not None else self.sections[section_id]
        return [_item(f"{section_id}-{n}", section_id) for n in range(start, min(start + size, total))]

    async def get_active_sessions(self):
        return [object()] if self.playing else []


# ── Incremental pass ─────────────────────────────────────────────────────────

async def test_incremental_pass_asks_only_for_items_updated_since_the_mark(setup_db):
    await db.set_setting("library_hwm:1", "1000000")
    plex = FakePlex({"1": 5000}, updated={"1": 3})

    with patch.object(library_sync, "enqueue_versions", new=AsyncMock()) as enq, \
         patch.object(library_sync, "import_sidecar", new=AsyncMock(return_value=False)):
        seen = await library_sync.incremental_pass(plex)

    assert seen == 3
    # One request for the whole section: the delta, never the 5,000-item listing.
    assert plex.calls == [{"section": "1", "start": 0, "size": 100, "since": 1000000 - library_sync.HWM_OVERLAP_S}]
    assert len(enq.await_args.args[0]) == 3
    assert int(await db.get_setting("library_hwm:1")) >= int(time.time()) - 5


async def test_incremental_pass_without_a_mark_looks_back_one_day(setup_db):
    plex = FakePlex({"1": 10}, updated={"1": 0})
    await library_sync.incremental_pass(plex)
    assert abs(plex.calls[0]["since"] - (time.time() - library_sync.FIRST_LOOKBACK_S)) < 5


async def test_incremental_pass_keeps_the_mark_when_plex_fails(setup_db):
    await db.set_setting("library_hwm:1", "1000000")
    plex = FakePlex({"1": 10})
    plex.get_library_page = AsyncMock(side_effect=requests.exceptions.ConnectionError("plex down"))
    with pytest.raises(requests.exceptions.ConnectionError):
        await library_sync.incremental_pass(plex)
    assert await db.get_setting("library_hwm:1") == "1000000"


async def test_incremental_pass_skips_excluded_sections(setup_db):
    await db.set_setting("excluded_library_ids", json.dumps(["2"]))
    plex = FakePlex({"1": 0, "2": 0})
    await library_sync.incremental_pass(plex)
    assert {c["section"] for c in plex.calls} == {"1"}


# ── Daily full pass ──────────────────────────────────────────────────────────

async def test_full_pass_pages_with_the_delay_and_queues_every_missing_item(setup_db):
    await db.set_setting("plex_page_size", "100")
    await db.set_setting("plex_page_delay_ms", "1000")
    await db.upsert_scan_job("1-0", "1-0", "/m/1-0.mkv", "1-0", "1", "L")  # already known
    plex = FakePlex({"1": 250, "2": 30})
    sleeps: list[float] = []

    async def fake_sleep(s):
        sleeps.append(s)

    with patch.object(library_sync, "enqueue_versions", new=AsyncMock()), \
         patch.object(library_sync, "import_sidecar", new=AsyncMock(return_value=False)), \
         patch.object(library_sync.asyncio, "sleep", fake_sleep):
        assert await library_sync.full_pass(plex) is True

    # One section after the other, pages of 100, a full page always followed by the pause.
    assert [(c["section"], c["start"], c["size"]) for c in plex.calls] == [
        ("1", 0, 100), ("1", 100, 100), ("1", 200, 100), ("2", 0, 100)]
    assert sleeps == [1.0, 1.0]
    assert all(c["since"] is None for c in plex.calls)
    guids = [f"1-{n}" for n in range(250)] + [f"2-{n}" for n in range(30)]
    assert len(await db.get_scan_jobs_by_guids(guids)) == 280
    assert await db.get_setting(library_sync.FULL_LAST_KEY) == datetime.now().date().isoformat()
    assert not await library_sync.full_sync_due(datetime.now().replace(hour=23, minute=59))


async def test_full_pass_never_asks_for_more_than_100_items(setup_db):
    await db.set_setting("plex_page_size", "5000")
    plex = FakePlex({"1": 150})
    with patch.object(library_sync.asyncio, "sleep", AsyncMock()):
        await library_sync.full_pass(plex)
    assert max(c["size"] for c in plex.calls) == 100


async def test_full_pass_pauses_for_playback_and_resumes_where_it_stopped(setup_db):
    async def playing():
        return plex.playing

    plex = FakePlex({"1": 300}, playing=True)
    with patch.object(library_sync.asyncio, "sleep", AsyncMock()):
        assert await library_sync.full_pass(plex, sessions_active=playing) is False
    assert [c["start"] for c in plex.calls] == [0]
    assert json.loads(await db.get_setting(library_sync.FULL_CURSOR_KEY))["start"] == 100

    plex.playing, plex.calls = False, []
    with patch.object(library_sync.asyncio, "sleep", AsyncMock()):
        assert await library_sync.full_pass(plex, sessions_active=playing) is True
    # 300 items: the page at 200 is full, so one more (empty) page shows the section ended.
    assert [c["start"] for c in plex.calls] == [100, 200, 300]


async def test_full_sync_due_only_after_the_configured_time(setup_db):
    await db.set_setting("library_full_sync_time", "03:30")
    day = datetime(2026, 12, 17, 3, 29)
    assert not await library_sync.full_sync_due(day)
    assert await library_sync.full_sync_due(day.replace(minute=30))
    await db.set_setting(library_sync.FULL_LAST_KEY, "2026-12-17")
    assert not await library_sync.full_sync_due(day.replace(hour=12))


# ── PlexClient: paged listing, no per-item reloads ───────────────────────────

async def test_get_library_page_asks_plex_for_one_page_of_the_delta():
    calls = []

    def fetch_items(key, **kwargs):
        calls.append((key, kwargs))
        return []

    client = PlexClient("http://x", "t")
    client._server = SimpleNamespace(fetchItems=fetch_items)
    await client.get_library_page("7", "show", "TV", 200, 100, since=1700000000)

    key, kwargs = calls[0]
    assert key == "/library/sections/7/all?type=4&includeGuids=1&updatedAt>>=1700000000"
    assert kwargs == {"container_start": 200, "container_size": 100, "maxresults": 100}


def test_parse_listing_turns_off_plexapi_auto_reload():
    item = SimpleNamespace(_autoReload=True)
    client = PlexClient("http://x", "t")
    with patch.object(client, "_media_item_from_plex", return_value=None) as parse:
        client._parse_listing([item], "1", "Movies")
    assert item._autoReload is False and parse.call_count == 1


# ── Cast: chunked only ───────────────────────────────────────────────────────

async def test_get_cast_finds_a_missing_key_without_asking_key_by_key():
    keys = [str(i) for i in range(1, 41)]
    calls = []

    def fetch_items(path):
        asked = path.rsplit("/", 1)[1].split(",")
        calls.append(asked)
        if "17" in asked:
            raise NotFound("404")
        return [SimpleNamespace(ratingKey=int(k), roles=[SimpleNamespace(tag=f"A{k}")]) for k in asked]

    client = PlexClient("http://x", "t")
    client._server = SimpleNamespace(fetchItems=fetch_items)
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    with patch.object(plex_mod.asyncio, "sleep", fake_sleep):
        out = await client.get_cast(keys, delay_s=0.25)

    assert out["17"] == [] and out["1"] == ["A1"] and out["40"] == ["A40"] and len(out) == 40
    assert len(calls) <= 12  # halving, not 40 single lookups
    assert sum(1 for c in calls if len(c) == 1) <= 2
    assert sleeps and set(sleeps) == {0.25}


async def test_get_cast_makes_one_request_per_chunk_with_the_pause_between():
    calls = []

    def fetch_items(path):
        asked = path.rsplit("/", 1)[1].split(",")
        calls.append(asked)
        return [SimpleNamespace(ratingKey=int(k), roles=[]) for k in asked]

    client = PlexClient("http://x", "t")
    client._server = SimpleNamespace(fetchItems=fetch_items)
    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    with patch.object(plex_mod.asyncio, "sleep", fake_sleep):
        await client.get_cast([str(i) for i in range(1, 121)], delay_s=0.25)
    assert [len(c) for c in calls] == [40, 40, 40]
    assert sleeps == [0.25, 0.25]


# ── Backoff ──────────────────────────────────────────────────────────────────

async def test_call_with_backoff_waits_out_a_timeout_with_growing_pauses(caplog):
    attempts = []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise requests.exceptions.ReadTimeout("timed out")
        return "ok"

    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    client = PlexClient("http://x", "t")
    with patch.object(plex_mod.asyncio, "sleep", fake_sleep):
        assert await client.call_with_backoff("test", flaky) == "ok"
    assert sleeps == [5, 10]
    assert len([r for r in caplog.records if "retrying" in r.getMessage()]) == 2


async def test_call_with_backoff_caps_the_pause_and_gives_up():
    def down():
        raise BadRequest("(503) service_unavailable")

    sleeps = []

    async def fake_sleep(s):
        sleeps.append(s)

    client = PlexClient("http://x", "t")
    with patch.object(plex_mod, "PLEX_MAX_ATTEMPTS", 9), patch.object(plex_mod.asyncio, "sleep", fake_sleep), \
            pytest.raises(BadRequest):
        await client.call_with_backoff("test", down)
    assert sleeps == [5, 10, 20, 40, 80, 160, 300, 300]


async def test_call_with_backoff_does_not_retry_a_404():
    def missing():
        raise NotFound("(404) not_found")

    client = PlexClient("http://x", "t")
    with patch.object(plex_mod.asyncio, "sleep", AsyncMock()) as sleep, pytest.raises(NotFound):
        await client.call_with_backoff("test", missing)
    sleep.assert_not_awaited()


def test_is_transient_plex_error():
    assert is_transient_plex_error(requests.exceptions.ConnectionError("refused"))
    assert is_transient_plex_error(BadRequest("(500) internal_server_error"))
    assert not is_transient_plex_error(BadRequest("(400) bad_request"))
    assert not is_transient_plex_error(NotFound("(404) not_found"))


# ── Settings API ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("key,value", [
    ("library_poll_interval_s", "30"), ("library_poll_interval_s", "abc"), ("plex_page_size", "500"),
    ("plex_page_delay_ms", "-1"), ("cast_chunk_delay_ms", "9999"), ("library_full_sync_time", "25:00"),
])
async def test_settings_reject_out_of_range_pacing(setup_db, key, value):
    from cleanplex.web.app import create_app

    async with AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://t") as http:
        r = await http.put("/api/settings", json={key: value})
    assert r.status_code == 422


async def test_settings_store_pacing_and_defaults_exist(setup_db):
    from cleanplex.web.app import create_app

    async with AsyncClient(transport=ASGITransport(app=create_app()), base_url="http://t") as http:
        before = (await http.get("/api/settings")).json()
        r = await http.put("/api/settings", json={"plex_page_delay_ms": "2000", "library_full_sync_time": "04:15"})
    assert before["library_poll_interval_s"] == "300" and before["plex_page_size"] == "100"
    assert before["cast_chunk_delay_ms"] == "250"
    assert r.status_code == 200
    assert await db.get_setting("plex_page_delay_ms") == "2000"
    assert await db.get_setting("library_full_sync_time") == "04:15"


# ── One bad section does not hold up the others ──────────────────────────────

async def test_incremental_pass_goes_on_after_a_section_fails_and_keeps_its_mark(setup_db):
    await db.set_setting("library_hwm:1", "1000000")
    plex = FakePlex({"1": 10, "2": 10}, updated={"1": 2, "2": 2})
    real = plex.get_library_page

    async def page(section_id, *a, **k):
        if section_id == "1":
            raise ValueError("21 values for 23 columns")
        return await real(section_id, *a, **k)

    plex.get_library_page = page
    with patch.object(library_sync, "enqueue_versions", new=AsyncMock()):
        assert await library_sync.incremental_pass(plex) == 2
    assert await db.get_setting("library_hwm:1") == "1000000"
    assert int(await db.get_setting("library_hwm:2")) >= int(time.time()) - 5


async def test_incremental_pass_stops_when_plex_is_down(setup_db):
    plex = FakePlex({"1": 10, "2": 10})
    plex.get_library_page = AsyncMock(side_effect=requests.exceptions.ConnectionError("refused"))
    with pytest.raises(requests.exceptions.ConnectionError):
        await library_sync.incremental_pass(plex)
    assert plex.get_library_page.await_count == 1


async def test_full_pass_goes_on_with_the_next_section_after_a_failure(setup_db):
    plex = FakePlex({"1": 50, "2": 30})
    real = plex.get_library_page

    async def page(section_id, *a, **k):
        if section_id == "1":
            raise ValueError("bad row")
        return await real(section_id, *a, **k)

    plex.get_library_page = page
    with patch.object(library_sync, "enqueue_versions", new=AsyncMock()), \
         patch.object(library_sync.asyncio, "sleep", AsyncMock()):
        assert await library_sync.full_pass(plex) is True
    assert len(await db.get_scan_jobs_by_guids([f"2-{n}" for n in range(30)])) == 30
