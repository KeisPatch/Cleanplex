"""Sex-scene detector: database layer, review states, rescans, playback fallback and the orchestrator."""

from __future__ import annotations

import pytest

from cleanplex import database as db
from cleanplex import filter_engine, segment_files
from cleanplex.sexscene import detector, fusion, settings, shots, subs


async def _title(guid="g"):
    await db.upsert_scan_job(plex_guid=guid, title="Film", file_path=f"/m/{guid}.mkv", rating_key="1",
                             library_id="l", library_title="L")
    return (await db.get_title_versions(guid))[0]["id"]


def _seg(start, end, state="active", **kw):
    return {"start_ms": start, "end_ms": end, "confidence": 0.8, "severity": "medium", "label": "sex",
            "labels": "sex", "state": state, "action": "skip", "reason": "r", "signals": {"visual": 0.8},
            "thumbs": [], **kw}


async def test_active_segments_act_and_pending_ones_wait(setup_db):
    vid = await _title()
    ids, _ = await db.replace_sexscene_segments("g", "Film", [_seg(0, 10_000), _seg(20_000, 30_000, "pending_review")],
                                                version_id=vid)
    active = await db.get_segments_for_guid("g")
    assert [s["id"] for s in active] == [ids[0]]
    assert active[0]["category"] == "sex" and active[0]["source"] == "sexscene"
    every = await db.get_segments_for_guid("g", include_false_positives=True)
    assert {s["id"]: s["false_positive"] for s in every}[ids[1]] == db.FP_PENDING
    assert await db.count_sexscene_review() == 1
    item = (await db.get_sexscene_review())[0]
    assert item["id"] == ids[1] and item["signals"] == {"visual": 0.8} and item["title"] == "Film"


async def test_pending_segment_is_not_listed_as_a_false_positive(setup_db):
    vid = await _title()
    await db.replace_sexscene_segments("g", "Film", [_seg(0, 10_000, "pending_review")], version_id=vid)
    assert await db.count_false_positive_segments() == 0


async def test_approve_activates_and_reject_marks_false_positive(setup_db):
    vid = await _title()
    ids, _ = await db.replace_sexscene_segments(
        "g", "Film", [_seg(0, 10_000, "pending_review"), _seg(20_000, 30_000, "pending_review")], version_id=vid)
    assert await db.review_sexscene_segment(ids[0], approve=True)
    assert await db.review_sexscene_segment(ids[1], approve=False)
    by_id = {s["id"]: s for s in await db.get_segments_for_guid("g", include_false_positives=True)}
    assert by_id[ids[0]]["false_positive"] == 0
    assert by_id[ids[1]]["false_positive"] == db.FP_MARKED
    meta = await db.get_sexscene_meta(ids)
    assert (meta[ids[0]]["state"], meta[ids[1]]["state"]) == ("approved", "rejected")


async def test_review_of_unknown_or_other_segment_returns_false(setup_db):
    await _title()
    other = await db.insert_segment("g", "Film", 0, 1000)
    assert not await db.review_sexscene_segment(other, approve=True)
    assert not await db.review_sexscene_segment(999, approve=True)


async def test_rerun_keeps_decided_segments_and_drops_overlapping_new_ones(setup_db, tmp_path):
    vid = await _title()
    thumb = tmp_path / "old.jpg"
    ids, _ = await db.replace_sexscene_segments(
        "g", "Film",
        [_seg(0, 10_000, "pending_review"), _seg(20_000, 30_000, "pending_review"),
         _seg(40_000, 50_000, thumbs=[str(thumb)], thumbnail_path=str(thumb))],
        version_id=vid)
    await db.review_sexscene_segment(ids[0], approve=True)
    await db.review_sexscene_segment(ids[1], approve=False)
    new_ids, unused = await db.replace_sexscene_segments(
        "g", "Film", [_seg(5_000, 12_000), _seg(25_000, 35_000), _seg(60_000, 70_000)], version_id=vid)
    rows = await db.get_segments_for_guid("g", include_false_positives=True)
    spans = sorted((s["start_ms"], s["false_positive"]) for s in rows)
    # Decided rows stay; the two new ones overlapping them are not inserted; the undecided one is replaced.
    assert spans == [(0, 0), (20_000, db.FP_MARKED), (60_000, 0)]
    assert len(new_ids) == 1
    assert str(thumb) in unused


async def test_new_segment_over_an_earlier_rejection_starts_marked(setup_db):
    vid = await _title()
    ids, _ = await db.replace_sexscene_segments("g", "Film", [_seg(0, 10_000)], version_id=vid)
    await db.review_sexscene_segment(ids[0], approve=False)
    await segment_files.delete_segments_for_version(vid)  # e.g. the user cleared the title
    new_ids, _ = await db.replace_sexscene_segments("g", "Film", [_seg(1_000, 9_000)], version_id=vid)
    row = await db.get_segment_by_id(new_ids[0])
    assert row["false_positive"] == db.FP_MARKED


async def test_scanner_rescan_keeps_sexscene_segments(setup_db):
    vid = await _title()
    await db.insert_segment("g", "Film", 0, 1000, version_id=vid)
    await db.replace_sexscene_segments("g", "Film", [_seg(5_000, 9_000)], version_id=vid)
    deleted = await segment_files.delete_segments_for_version(vid, (db.SEXSCENE_SOURCE,))
    assert deleted == 1
    left = await db.get_segments_for_guid("g")
    assert [s["source"] for s in left] == ["sexscene"]
    assert await segment_files.delete_segments_for_guid("g") == 1  # a user's "delete all" still clears it


async def test_dialogue_cache_and_run_record_round_trip(setup_db):
    assert await db.get_sexscene_dialogue("k") is None
    await db.set_sexscene_dialogue("k", 3, True, "plot", "m")
    assert await db.get_sexscene_dialogue("k") == {"important": True, "reason": "plot", "model": "m"}
    assert await db.get_sexscene_run(3) is None
    await db.record_sexscene_run(3, "g", 2, 12.34)
    await db.record_sexscene_run(3, "g", 1, 5.0, "boom")
    run = await db.get_sexscene_run(3)
    assert (run["segments"], run["runtime_s"], run["error"]) == (1, 5.0, "boom")


async def test_get_sexscene_meta_empty_input(setup_db):
    assert await db.get_sexscene_meta([]) == {}


async def test_thresholds_setting_round_trip(setup_db):
    assert await settings.get_thresholds() == settings.DEFAULT_THRESHOLDS
    saved = await settings.set_thresholds({"high": {"auto": 0.9, "review": 0.6}})
    assert saved["high"] == {"auto": 0.9, "review": 0.6}
    assert (await settings.get_thresholds())["high"] == {"auto": 0.9, "review": 0.6}


# ── Playback ──────────────────────────────────────────────────────────────────

def test_detector_blank_falls_back_to_skip_until_the_blank_stream_exists():
    assert filter_engine._resolve_action({"action": "blank", "source": "sexscene"}, {}) == "skip"
    # Imported blank cues stay as they are (logged and ignored by the engine).
    assert filter_engine._resolve_action({"action": "blank", "source": "mcf"}, {}) == "blank"
    # A viewer's own per-category action still wins.
    prefs = {"sex": {"level": 4, "action": "mute"}}
    assert filter_engine._resolve_action({"action": "blank", "source": "sexscene", "category": "sex"}, prefs) == "mute"


async def test_rating_key_segments_carry_their_source(setup_db):
    vid = await _title()
    await db.replace_sexscene_segments("g", "Film", [_seg(0, 5000, action="blank")], version_id=vid)
    segs = await db.get_active_segments_for_rating_key("1")
    assert segs[0]["source"] == "sexscene"
    assert filter_engine._resolve_action(segs[0], {}) == "skip"


# ── Flag and queue ────────────────────────────────────────────────────────────

def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv(settings.FLAG_ENV, raising=False)
    assert not settings.enabled()
    monkeypatch.setenv(settings.FLAG_ENV, "1")
    assert settings.enabled()


async def test_schedule_does_nothing_while_the_flag_is_off(monkeypatch):
    monkeypatch.delenv(settings.FLAG_ENV, raising=False)
    detector.schedule("g", 1)
    assert detector._pending == {}


async def test_schedule_runs_queued_titles_when_on(monkeypatch):
    monkeypatch.setenv(settings.FLAG_ENV, "1")
    ran = []

    async def fake_run(guid, vid):
        ran.append((guid, vid))

    monkeypatch.setattr(detector, "run_title", fake_run)
    detector.schedule("a", 1)
    detector.schedule("a", 1)
    detector.schedule("b", None)
    await detector.wait_until_idle()
    assert ran == [("a", 1), ("b", None)]


def test_user_config_overrides_bundled_lists(tmp_path):
    override = tmp_path / "sexscene.yaml"
    override.write_text("visual:\n  prompts:\n    negative: ['a nurse']\nfusion:\n  pad_ms: 900\n", encoding="utf-8")
    cfg = settings.load_config(override)
    assert cfg["visual"]["prompts"]["negative"] == ["a nurse"]
    assert cfg["visual"]["prompts"]["high"]  # untouched groups keep the bundled prompts
    assert cfg["fusion"]["pad_ms"] == 900 and cfg["fusion"]["intercut_split_ms"] == 3000


# ── Orchestrator ──────────────────────────────────────────────────────────────

@pytest.fixture
def fake_pipeline(monkeypatch, tmp_path):
    """analyze() with decode, subtitles and models replaced: a 60 s title with a 20 s bedroom scene."""
    monkeypatch.setenv("CLEANPLEX_DATA", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    async def models_ok():
        return True

    monkeypatch.setattr(detector.siglip_detector, "ensure_models_async", models_ok)
    monkeypatch.setattr(detector.visual, "FrameScorer", lambda cfg: None)

    def fake_decode(path, cfg, scorer, ffmpeg, ffprobe):
        result = []
        for i in range(12):
            s = fusion.Shot(i * 5000, (i + 1) * 5000)
            bed = 4 <= i < 8
            s.groups = {"medium": 0.9 if bed else 0.0, "negative": 0.1 if bed else 1.0}
            s.peak_ms = s.start_ms + 2000
            result.append(s)
        return shots.DecodeResult(result, [], 60_000, 1.0, 2.0)

    monkeypatch.setattr(detector.shots, "decode", fake_decode)

    async def fake_cues(path):
        return [{"start_ms": 22_000, "end_ms": 24_000, "text": "[moaning]"}], "Film.en.srt"

    monkeypatch.setattr(detector.subs, "load_cues", fake_cues)
    monkeypatch.setattr(detector.audio, "available", lambda cfg: False)
    monkeypatch.setattr(detector, "extract_thumbnail", lambda *a, **k: False)


async def test_analyze_finds_the_scene_and_writes_nothing(setup_db, fake_pipeline):
    vid = await _title()
    result = await detector.analyze("g", synopsis="")
    assert len(result.segments) == 1
    seg = result.segments[0]
    assert (seg["start_ms"], seg["end_ms"]) == (19_500, 40_500)
    assert seg["severity"] == "medium" and seg["state"] == "active" and seg["action"] == "skip"
    assert "[moaning]" in seg["signals"]["subtitle_hits"]
    assert result.subtitle_source == "Film.en.srt" and not result.audio_used
    assert await db.get_segments_for_guid("g") == []
    assert vid == result.version_id


async def test_run_title_writes_segments_and_records_the_run(setup_db, fake_pipeline):
    vid = await _title()
    result = await detector.run_title("g")
    assert result is not None
    rows = await db.get_segments_for_guid("g", include_false_positives=True)
    assert [(r["start_ms"], r["source"], r["detector"]) for r in rows] == [(19_500, "sexscene", "sexscene-v1")]
    # No nudity detector overlaps it, so the agreement rule holds it back.
    assert rows[0]["false_positive"] == db.FP_UNCORROBORATED
    assert (await db.get_sexscene_run(vid))["segments"] == 1


async def test_dry_run_writes_nothing(setup_db, fake_pipeline):
    await _title()
    assert await detector.run_title("g", dry_run=True) is not None
    assert await db.get_segments_for_guid("g") == []


async def test_run_title_on_unknown_title_returns_none(setup_db, fake_pipeline):
    assert await detector.run_title("nope") is None


async def test_multi_part_titles_are_refused(setup_db, fake_pipeline, monkeypatch):
    await _title()
    version = await db.get_title_version((await db.get_title_versions("g"))[0]["id"])

    async def multi(guid, vid):
        return {**version, "part_files": '["/m/a.mkv", "/m/b.mkv"]'}

    monkeypatch.setattr(detector, "resolve_version", multi)
    with pytest.raises(ValueError):
        await detector.analyze("g")


def test_dialogue_lines_inside_segment_come_from_subs():
    cues = [{"start_ms": 1000, "end_ms": 2000, "text": "Hello there"}]
    assert subs.dialogue_in(cues, 0, 5000) == ["Hello there"]
