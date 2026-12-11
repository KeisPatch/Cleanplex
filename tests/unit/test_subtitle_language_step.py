"""Language segments after every video scan: embedded track choice, replace rules, queue and backfill."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest

import cleanplex.scanner as scanner
from cleanplex import database as db
from cleanplex import subtitle_scanner as ss
from cleanplex.config import Config

SRT = """1
00:00:20,000 --> 00:00:21,500
What the hell was that?

2
00:01:00,000 --> 00:01:01,000
Oh, shit.
"""


def _media(folder, *sidecars: str):
    media = folder / "Movie (2020).mkv"
    media.write_bytes(b"\0")
    for name in sidecars:
        (folder / name).write_text(SRT, encoding="utf-8")
    return media


async def _title(guid: str, media, status: str = "done") -> int:
    """A title with one version, as the library pass stores it; returns the version id."""
    await db.upsert_scan_jobs_batch([{
        "plex_guid": guid, "title": guid.title(), "file_path": str(media), "rating_key": "1",
        "library_id": "1", "library_title": "Movies",
        "versions": [{"plex_media_id": f"m-{guid}", "resolution": "1080", "file_path": str(media),
                      "duration_ms": 120_000}],
    }])
    (version,) = await db.get_title_versions(guid)
    if status == "done":
        await db.update_scan_job_status(guid, "done", progress=1.0, version_id=version["id"])
    return version["id"]


@pytest.fixture(autouse=True)
async def _empty_queue():
    """Each test starts and ends with no subtitle scans queued or running."""
    ss._pending.clear()
    yield
    await ss.wait_until_idle()
    ss._pending.clear()


# ── Embedded track choice ─────────────────────────────────────────────────────

def _track(codec="subrip", language="eng", title="", **disposition):
    return {"codec_name": codec, "tags": {"language": language, "title": title}, "disposition": disposition}


@pytest.mark.parametrize("streams, expected", [
    # Full text beats SDH, whichever comes first.
    ([_track(title="English SDH"), _track(title="English")], 1),
    ([_track(hearing_impaired=1), _track()], 1),
    ([_track(title="English [CC]"), _track(codec="ass", title="Full")], 1),
    # SDH is used when it is the only English text track.
    ([_track(language="fre"), _track(title="SDH")], 1),
    # The first full-text track wins among equals.
    ([_track(codec="mov_text"), _track(codec="subrip")], 0),
    # Forced and commentary tracks never count, even as the only English ones.
    ([_track(forced=1), _track(title="Commentary"), _track(comment=1)], None),
    ([_track(forced=1), _track(title="SDH")], 1),
    # Picture subtitles cannot be read; nor can unknown codecs.
    ([_track(codec="hdmv_pgs_subtitle")], None),
    ([_track(codec="hdmv_pgs_subtitle"), _track(codec="dvd_subtitle", title="SDH")], None),
    ([_track(codec="eia_608")], None),
    ([_track(codec="hdmv_pgs_subtitle"), _track(title="SDH")], 1),
    ([], None),
])
def test_choose_embedded_track_prefers_full_text_and_skips_unreadable_tracks(streams, expected):
    assert ss.choose_embedded_track(streams) == expected


@pytest.mark.parametrize("title", ["SDH", "English (CC)", "Hearing Impaired", "hearing-impaired", "HoH", "Deaf"])
def test_sdh_titles_are_recognised(title):
    assert ss._is_sdh_track(_track(title=title))


@pytest.mark.parametrize("title", ["English", "Full", "Signs & Songs", "Accented", ""])
def test_ordinary_titles_are_not_sdh(title):
    assert not ss._is_sdh_track(_track(title=title))


class _Proc:
    def __init__(self, out: bytes):
        self._out, self.returncode = out, 0

    async def communicate(self):
        return self._out, b""


async def test_extraction_maps_the_full_track_when_sdh_comes_first(tmp_path):
    import json

    calls = []

    async def create(*args, **kwargs):
        calls.append([str(a) for a in args])
        if "-show_entries" in args:
            return _Proc(json.dumps({"streams": [_track(title="SDH"), _track()]}).encode())
        return _Proc(SRT.encode())

    with patch.object(ss.asyncio, "create_subprocess_exec", new=create):
        assert await ss.extract_embedded_subtitle(str(tmp_path / "m.mkv")) == SRT

    probe = next(c for c in calls if "-show_entries" in c)
    assert "hearing_impaired" in probe[probe.index("-show_entries") + 1]
    ffmpeg = next(c for c in calls if "-map" in c)
    assert ffmpeg[ffmpeg.index("-map") + 1] == "0:s:1"


# ── Replace rules ─────────────────────────────────────────────────────────────

async def test_rescan_replaces_its_own_segments_without_duplicates(setup_db, tmp_path):
    media = _media(tmp_path, "Movie (2020).en.srt")
    await _title("g-dup", media)

    assert await ss.scan_title("g-dup", "Dup", str(media)) == 2
    assert await ss.scan_title("g-dup", "Dup", str(media)) == 2

    assert len(await db.get_segments_for_guid("g-dup")) == 2


async def test_rescan_leaves_imported_and_scanner_segments_alone(setup_db, tmp_path):
    media = _media(tmp_path, "Movie (2020).en.srt")
    await _title("g-mix", media)
    await db.insert_segments_bulk("g-mix", "Mix", [{"start_ms": 20_000, "end_ms": 21_000}], source="skp")
    await db.insert_segments_bulk("g-mix", "Mix", [{"start_ms": 5_000, "end_ms": 6_000}], source="scanner")

    await ss.scan_title("g-mix", "Mix", str(media))
    await ss.scan_title("g-mix", "Mix", str(media))

    sources = sorted(s["source"] for s in await db.get_segments_for_guid("g-mix"))
    assert sources == ["scanner", "skp", "subtitles", "subtitles"]


async def test_a_user_false_positive_survives_a_rescan_and_is_not_recreated(setup_db, tmp_path):
    media = _media(tmp_path, "Movie (2020).en.srt")
    await _title("g-fp", media)
    await ss.scan_title("g-fp", "FP", str(media))
    hell = next(s for s in await db.get_segments_for_guid("g-fp") if s["start_ms"] < 30_000)
    await db.mark_segment_false_positive(hell["id"])

    await ss.scan_title("g-fp", "FP", str(media))

    everything = await db.get_segments_for_guid("g-fp", include_false_positives=True)
    assert len(everything) == 2                                   # the mark, plus the other word
    assert (await db.get_segment_by_id(hell["id"]))["false_positive"] == db.FP_MARKED
    assert [s["start_ms"] for s in await db.get_segments_for_guid("g-fp")] == [everything[1]["start_ms"]]


async def test_a_relabeled_subtitle_segment_is_kept_as_the_user_left_it(setup_db, tmp_path):
    media = _media(tmp_path, "Movie (2020).en.srt")
    await _title("g-rel", media)
    await ss.scan_title("g-rel", "Rel", str(media))
    first = (await db.get_segments_for_guid("g-rel"))[0]
    await db.relabel_segment(first["id"], ["PROFANITY_MILD"])

    await ss.scan_title("g-rel", "Rel", str(media))

    stored = await db.get_segments_for_guid("g-rel")
    assert len(stored) == 2 and first["id"] in {s["id"] for s in stored}


async def test_no_english_source_keeps_existing_language_segments(setup_db, tmp_path):
    srt = tmp_path / "Movie (2020).en.srt"
    media = _media(tmp_path, srt.name)
    await _title("g-keep", media)
    await ss.scan_title("g-keep", "Keep", str(media))
    srt.unlink()

    with patch.object(ss, "extract_embedded_subtitle", new=AsyncMock(return_value=None)):
        assert await ss.scan_title("g-keep", "Keep", str(media)) == 0

    assert len(await db.get_segments_for_guid("g-keep")) == 2
    assert (await db.get_subtitle_scan_state("g-keep"))["status"] == ss.STATUS_AWAITING


async def test_replace_with_no_segments_clears_only_untouched_subtitle_rows(setup_db):
    await db.insert_segments_bulk("g-clr", "Clr", [{"start_ms": 1, "end_ms": 2}], source="subtitles")
    await db.insert_segments_bulk("g-clr", "Clr", [{"start_ms": 3, "end_ms": 4}], source="edl")

    assert await db.replace_subtitle_segments("g-clr", "Clr", []) == 0

    assert [s["source"] for s in await db.get_segments_for_guid("g-clr")] == ["edl"]


async def test_replace_for_an_unknown_title_inserts_its_segments(setup_db):
    assert await db.replace_subtitle_segments("g-new", "New", [{"start_ms": 1, "end_ms": 2}]) == 1
    assert len(await db.get_segments_for_guid("g-new")) == 1


# ── PGS-only titles wait for a sidecar ────────────────────────────────────────

async def test_a_pgs_only_title_awaits_subtitles_and_a_later_sidecar_scans_it(setup_db, tmp_path):
    import json

    media = _media(tmp_path)
    await _title("g-pgs", media)

    async def create(*args, **kwargs):
        return _Proc(json.dumps({"streams": [_track(codec="hdmv_pgs_subtitle")]}).encode())

    with patch.object(ss.asyncio, "create_subprocess_exec", new=create):
        assert await ss.scan_title("g-pgs", "PGS", str(media)) == 0
    assert (await db.get_subtitle_scan_state("g-pgs"))["status"] == ss.STATUS_AWAITING

    (tmp_path / "Movie (2020).en.srt").write_text(SRT, encoding="utf-8")   # Bazarr delivers one
    assert await ss.rescan_changed_subtitles() == 1
    assert len(await db.get_segments_for_guid("g-pgs")) == 2


# ── After every video scan ────────────────────────────────────────────────────

async def test_a_finished_video_scan_queues_the_language_step(setup_db, tmp_path):
    media = _media(tmp_path)
    vid = await _title("g-hook", media, status="pending")
    await db.set_force_scan("g-hook", db.FORCE_NOW)

    async def no_frames(*a, **k):
        if False:
            yield

    cfg = replace(Config(), siglip_enabled=False, refine_step_ms=0)
    with patch.object(scanner, "extract_frames_batch", no_frames), \
         patch.object(scanner, "get_duration_ms", AsyncMock(return_value=10_000)), \
         patch.object(scanner.subtitle_scanner, "schedule_scan") as schedule:
        await scanner.scan_video("g-hook", cfg, version_id=vid)

    schedule.assert_called_once_with("g-hook", "G-Hook", str(media), vid)


async def test_the_language_step_does_not_hold_up_the_caller(setup_db, tmp_path):
    media = _media(tmp_path)
    vid = await _title("g-slow", media)
    release = asyncio.Event()

    async def slow_extract(*a, **k):
        await release.wait()             # ffmpeg reading a whole file off a network share
        return SRT

    with patch.object(ss, "extract_embedded_subtitle", new=slow_extract):
        ss.schedule_scan("g-slow", "Slow", str(media), vid)   # returns at once
        await asyncio.sleep(0)
        assert await db.get_segments_for_guid("g-slow") == []
        release.set()
        await ss.wait_until_idle()

    assert len(await db.get_segments_for_guid("g-slow")) == 2


async def test_a_title_queued_twice_is_scanned_once(setup_db, tmp_path):
    media = _media(tmp_path, "Movie (2020).en.srt")
    vid = await _title("g-twice", media)
    scans = []
    real = ss.scan_title

    async def counting(*a, **k):
        scans.append(a[0])
        return await real(*a, **k)

    with patch.object(ss, "scan_title", new=counting):
        ss.schedule_scan("g-twice", "Twice", str(media), vid)
        ss.schedule_scan("g-twice", "Twice", str(media), vid)
        await ss.wait_until_idle()

    assert scans == ["g-twice"]


async def test_one_failing_title_does_not_stop_the_queue(setup_db, tmp_path):
    good = _media(tmp_path, "Movie (2020).en.srt")
    vid = await _title("g-good", good)
    real = ss.scan_title

    async def flaky(guid, *a, **k):
        if guid == "g-bad":
            raise OSError("unreadable")
        return await real(guid, *a, **k)

    with patch.object(ss, "scan_title", new=flaky):
        ss.schedule_scan("g-bad", "Bad", str(tmp_path / "bad.mkv"))
        ss.schedule_scan("g-good", "Good", str(good), vid)
        await ss.wait_until_idle()

    assert len(await db.get_segments_for_guid("g-good")) == 2


def test_a_title_without_a_file_is_not_queued():
    ss.schedule_scan("g-nofile", "No File", "")
    assert ss._pending == {}


# ── One-time backfill ─────────────────────────────────────────────────────────

async def test_backfill_scans_finished_titles_that_never_had_a_language_step(setup_db, tmp_path):
    """The Die Hard case: a full scan finished with no language segments, English subs embedded."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    old = await _title("g-old", _media(tmp_path / "a"))
    await _title("g-pending", _media(tmp_path / "b"), status="pending")
    await _title("g-ignored", _media(tmp_path / "c"))
    await db.set_ignored("g-ignored", True)

    with patch.object(ss, "extract_embedded_subtitle", new=AsyncMock(return_value=SRT)):
        assert await ss.backfill_scanned_titles() == 1
        await ss.wait_until_idle()

    stored = await db.get_segments_for_version(old)
    assert len(stored) == 2 and {s["source"] for s in stored} == {"subtitles"}
    assert await db.get_segments_for_guid("g-pending") == []
    assert await db.get_segments_for_guid("g-ignored") == []
    # Done once: the title now has a state, so a later start finds nothing.
    assert await ss.backfill_scanned_titles() == 0


async def test_backfill_skips_titles_already_scanned_by_hand(setup_db, tmp_path):
    media = _media(tmp_path, "Movie (2020).en.srt")
    await _title("g-hand", media)
    await ss.scan_title("g-hand", "Hand", str(media))          # the import route: version 0 state

    assert await db.get_versions_missing_subtitle_scan() == []


async def test_versions_missing_a_subtitle_scan_is_empty_without_titles(setup_db):
    assert await db.get_versions_missing_subtitle_scan() == []
