"""Nudity gate: kids' and family ratings, PG-13 corroboration, parents guide, sweep and undo."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest

import cleanplex.scanner as scanner
from cleanplex import content_advisory, database as db, filter_engine, hayaa_sync as hs, nudity_gate
from cleanplex.config import Config

pytestmark = pytest.mark.usefixtures("setup_db")

POLICY = nudity_gate.Policy(frozenset(nudity_gate.DEFAULT_EXCLUDED), 1990)

# (rating, year, expected class)
RATINGS = [
    ("G", 2006, nudity_gate.EXCLUDED),
    ("PG", 2015, nudity_gate.EXCLUDED),
    ("PG", 1984, nudity_gate.NORMAL),       # before the cutoff: still scanned (Sixteen Candles)
    ("PG", None, nudity_gate.NORMAL),       # unknown year: the safer guess is to scan
    ("TV-Y", 2020, nudity_gate.EXCLUDED),
    ("TV-Y7", 2020, nudity_gate.EXCLUDED),
    ("TV-Y7-FV", 2020, nudity_gate.EXCLUDED),
    ("TV-G", 2020, nudity_gate.EXCLUDED),
    ("TV-PG", 1985, nudity_gate.EXCLUDED),  # the cutoff is for PG films only
    ("eg/G", 2020, nudity_gate.EXCLUDED),   # country ratings map onto the US scale
    ("PG-13", 2007, nudity_gate.PG13),
    ("R", 2020, nudity_gate.NORMAL),
    ("NC-17", 2020, nudity_gate.NORMAL),
    ("TV-MA", 2020, nudity_gate.NORMAL),
    ("Not Rated", 2020, nudity_gate.NORMAL),
    ("NR", 2020, nudity_gate.NORMAL),
    ("", 2020, nudity_gate.NORMAL),
    (None, None, nudity_gate.NORMAL),
]


@pytest.mark.parametrize("rating,year,expected", RATINGS)
def test_rating_class(rating, year, expected):
    assert nudity_gate.rating_class(rating, year, POLICY) == expected


async def _title(guid, rating, year, rating_key=None):
    await db.upsert_scan_job(plex_guid=guid, title=guid, file_path=f"/m/{guid}.mkv",
                             rating_key=rating_key or guid, library_id="l", library_title="L",
                             content_rating=rating or "", year=year)


async def _nudity(guid, start=10_000, confidence=0.8, corroborated=None, source="scanner", fp=0):
    return await db.insert_segment(guid, guid, start, start + 5000, confidence=confidence,
                                   labels="FEMALE_BREAST_EXPOSED", severity="high", source=source,
                                   corroborated=corroborated, false_positive=fp)


async def _language(guid, start=50_000):
    sid = await db.insert_segment(guid, guid, start, start + 500, category="language", labels="damn",
                                  severity="high", action="mute", source="subtitles")
    return sid


async def _states(guid):
    return {s["id"]: s["false_positive"] for s in await db.get_segments_for_guid(guid, include_false_positives=True)}


async def _all_rows():
    async with db.get_connection() as conn:
        return [tuple(r) for r in await conn.execute_fetchall("SELECT * FROM segments ORDER BY id")]


@pytest.mark.parametrize("rating,year,expected", RATINGS)
async def test_each_rating_gates_nudity_and_never_language(rating, year, expected):
    await _title("t", rating, year)
    nude = await _nudity("t", corroborated=0)
    lang = await _language("t")
    await nudity_gate.evaluate(["t"])
    states = await _states("t")
    want = {nudity_gate.EXCLUDED: db.FP_RATING, nudity_gate.PG13: db.FP_UNCORROBORATED,
            nudity_gate.NORMAL: 0}[expected]
    assert states[nude] == want
    assert states[lang] == 0


async def test_pg13_corroborated_or_confident_segments_act():
    await _title("pg13", "PG-13", 2007)
    both = await _nudity("pg13", start=0, corroborated=1)
    confident = await _nudity("pg13", start=20_000, confidence=0.93, corroborated=0)
    alone = await _nudity("pg13", start=40_000, confidence=0.89, corroborated=0)
    unknown = await _nudity("pg13", start=60_000, corroborated=None)
    await nudity_gate.evaluate(["pg13"])
    states = await _states("pg13")
    assert (states[both], states[confident]) == (0, 0)
    assert (states[alone], states[unknown]) == (db.FP_UNCORROBORATED, db.FP_UNCORROBORATED)


async def test_r_and_unrated_titles_behave_as_today():
    for guid, rating in (("r", "R"), ("u", ""), ("nc", "NC-17")):
        await _title(guid, rating, 2020)
        await _nudity(guid, confidence=0.5, corroborated=0)
    assert (await nudity_gate.evaluate(None))["segments_changed"] == 0


async def test_excluded_segments_do_not_reach_playback_or_sync():
    await _title("kids", "G", 2006, rating_key="42")
    nude = await _nudity("kids")
    lang = await _language("kids")
    await nudity_gate.evaluate(["kids"])
    active = await db.get_active_segments_for_rating_key("42")
    assert [s["id"] for s in active] == [lang]
    for seg in active:
        assert filter_engine._is_filtered(seg, {}) in (True, False)  # language still evaluated normally
    # Sync: an excluded detection is neither a detection nor a reject vote.
    seg = (await db.get_segments_for_guid("kids", include_false_positives=True))
    nude_row = next(s for s in seg if s["id"] == nude)
    want = hs.desired_observations("tk", {"plex_guid": "kids", "duration_ms": 6_000_000, "status": "done",
                                          "scan_version": 4, "finished_at": "2026-11-01 00:00:00"},
                                   [{**nude_row, "detected_labels": nude_row["labels"], "corrected_labels": ""}],
                                   [], {}, "nudenet-320n")
    assert not [o for o in want.values() if o["kind"] in ("detect", "reject")]


async def test_excluded_segments_are_not_false_positives():
    await _title("kids", "G", 2006)
    await _nudity("kids")
    await nudity_gate.evaluate(["kids"])
    assert await db.count_false_positive_segments() == 0


async def test_user_marks_and_other_states_are_never_touched():
    await _title("kids", "G", 2006)
    marked = await _nudity("kids", start=0, fp=db.FP_MARKED)
    verifier = await _nudity("kids", start=20_000, fp=db.FP_VERIFIER)
    imported = await db.insert_segment("kids", "kids", 40_000, 45_000, labels="nudity", source="skp")
    await nudity_gate.evaluate(["kids"])
    states = await _states("kids")
    assert (states[marked], states[verifier], states[imported]) == (db.FP_MARKED, db.FP_VERIFIER, 0)


async def test_hayaa_pulled_nudity_is_gated_too():
    await _title("kids", "TV-Y7", 2020)
    pulled = await _nudity("kids", source="hayaa", confidence=0.0)
    await nudity_gate.evaluate(["kids"])
    assert (await _states("kids"))[pulled] == db.FP_RATING


async def test_dry_run_sweep_writes_nothing_and_reports_samples():
    for i in range(12):
        await _title(f"kid{i}", "G", 2010)
        await _nudity(f"kid{i}")
    await _title("adult", "R", 2010)
    await _nudity("adult")
    before = await _all_rows()
    result = await nudity_gate.sweep(dry_run=True)
    assert await _all_rows() == before
    assert result["dry_run"] and result["segments_changed"] == 12 and result["titles_changed"] == 12
    assert result["by_state"]["rating"] == 12 and len(result["samples"]) == 10
    assert await db.get_setting(nudity_gate.SWEPT_KEY, "0") == "0"


async def test_sweep_then_undo_restores_every_segment():
    await _title("kids", "PG", 2012)
    await _title("teen", "PG-13", 2012)
    ids = [await _nudity("kids"), await _nudity("teen", corroborated=0)]
    before = await _all_rows()
    result = await nudity_gate.sweep(dry_run=False)
    assert result["segments_changed"] == 2
    assert await db.get_setting(nudity_gate.SWEPT_KEY) == "1"
    assert (await _states("kids"))[ids[0]] == db.FP_RATING
    assert (await nudity_gate.undo())["restored"] == 2
    assert await _all_rows() == before
    assert await db.get_setting(nudity_gate.SWEPT_KEY) == "0"


async def test_changing_the_cutoff_or_list_re_evaluates_after_the_first_sweep():
    await _title("old", "PG", 1985)
    sid = await _nudity("old")
    # Before the first sweep a settings change touches nothing.
    await db.update_settings({nudity_gate.PG_YEAR_KEY: "1980"})
    assert await nudity_gate.on_settings_changed({nudity_gate.PG_YEAR_KEY}) is None
    await db.update_settings({nudity_gate.PG_YEAR_KEY: "1990"})
    await nudity_gate.sweep(dry_run=False)
    assert (await _states("old"))[sid] == 0  # 1985 PG is before 1990: scanned
    await db.update_settings({nudity_gate.PG_YEAR_KEY: "1980"})
    await nudity_gate.on_settings_changed({nudity_gate.PG_YEAR_KEY})
    assert (await _states("old"))[sid] == db.FP_RATING
    await db.update_settings({nudity_gate.EXCLUDED_KEY: json.dumps(["G"])})
    await nudity_gate.on_settings_changed({nudity_gate.EXCLUDED_KEY})
    assert (await _states("old"))[sid] == 0  # PG no longer excluded: restored


async def test_parents_guide_none_excludes_unless_confident():
    await _title("guide", "R", 2020)
    weak = await _nudity("guide", start=0, confidence=0.6)
    strong = await _nudity("guide", start=20_000, confidence=0.95)
    await db.set_content_advisory("guide", "tt1", "test", "none", "no nudity")
    await nudity_gate.evaluate(["guide"])
    states = await _states("guide")
    assert (states[weak], states[strong]) == (db.FP_ADVISORY, 0)


async def test_parents_guide_never_rescues_an_excluded_rating():
    await _title("kids", "G", 2020)
    strong = await _nudity("kids", confidence=0.99)
    await db.set_content_advisory("kids", "tt2", "test", "none", "")
    await nudity_gate.evaluate(["kids"])
    assert (await _states("kids"))[strong] == db.FP_RATING


async def test_disabled_provider_makes_no_lookups():
    await _title("imdb://tt14371860", "R", 2024)
    await _nudity("imdb://tt14371860")
    assert not content_advisory.get_provider().enabled
    assert await content_advisory.refresh() == 0
    assert await db.get_content_advisory("imdb://tt14371860") is None


async def test_a_provider_answer_is_cached_per_title(monkeypatch):
    calls = []

    class Fake:
        name, enabled = "fake", True

        async def lookup(self, imdb_id):
            calls.append(imdb_id)
            return content_advisory.Advisory("None", "nothing shown")

    monkeypatch.setattr(content_advisory, "MIN_INTERVAL_S", 0)
    monkeypatch.setattr(content_advisory, "_provider", Fake())
    await _title("imdb://tt0000001", "R", 2020)
    await _nudity("imdb://tt0000001")
    assert await content_advisory.refresh() == 1
    assert await content_advisory.refresh() == 0  # cached
    assert calls == ["tt0000001"]
    row = await db.get_content_advisory("imdb://tt0000001")
    assert (row["sex_nudity"], row["provider"]) == ("none", "fake")


async def test_rerating_a_title_in_plex_is_reported_for_a_recheck():
    await _title("t", "PG-13", 2010)
    changed = await db.refresh_scan_job_metadata_batch([
        ("t", "t", "/m/t.mkv", "t", "PG", 2010, "", "", "[]"),
    ])
    assert changed == ["t"]
    assert await db.refresh_scan_job_metadata_batch([("t", "t", "/m/t.mkv", "t", "PG", 2010, "", "", "[]")]) == []


async def test_gate_rows_empty_input():
    assert await db.get_nudity_gate_rows([]) == []
    assert await db.set_nudity_gate_states({}) == 0


# ── Scanner ───────────────────────────────────────────────────────────────────

async def _scan_title(tmp_path, rating, year):
    f = tmp_path / "m.mkv"
    f.write_bytes(b"x")
    await db.upsert_scan_job(plex_guid="g", title="T", file_path=str(f), rating_key="", library_id="lib",
                             library_title="Lib", content_rating=rating, year=year)
    await db.set_force_scan("g", db.FORCE_NOW)


async def test_excluded_title_skips_the_nudity_scan_but_queues_language(tmp_path):
    await _scan_title(tmp_path, "G", 2006)
    existing = await _nudity("g")
    prepare = AsyncMock(side_effect=AssertionError("nudity detectors must not run"))
    with patch.object(scanner, "prepare_detectors", prepare), \
         patch.object(scanner.subtitle_scanner, "schedule_scan") as subs:
        await scanner.scan_video("g", Config())
    subs.assert_called_once()
    prepare.assert_not_called()
    states = await _states("g")
    assert states[existing] == db.FP_RATING  # kept, visible, not acting
    assert (await db.get_title_versions("g"))[0]["status"] == "done"


async def test_scanner_records_corroboration(tmp_path):
    await _scan_title(tmp_path, "PG-13", 2010)

    async def batch(path, step_ms, duration_ms, size, hardware=False):
        for t in range(0, 20_001, 2000):
            yield t, f"frame-{t}".encode()

    def classify(jpeg, threshold, enabled, model, path, label_thresholds=None):
        t = int(jpeg.decode().split("-")[1])
        hit = t in (4000, 6000)
        return (hit, 0.8 if hit else 0.1, ["FEMALE_BREAST_EXPOSED"] if hit else [])

    config = replace(Config(), scan_step_ms=2000, segment_gap_ms=3000, segment_min_hits=1, siglip_enabled=False,
                     confidence_threshold=0.7, refine_step_ms=0)
    with patch.object(scanner, "extract_frames_batch", batch), \
         patch.object(scanner, "get_duration_ms", AsyncMock(return_value=20_000)), \
         patch.object(scanner, "_classify_frame", classify), \
         patch.object(scanner.subtitle_scanner, "schedule_scan"), \
         patch.object(scanner, "THUMBNAILS_DIR", tmp_path / "thumbs"):
        await scanner.scan_video("g", config)
    segs = await db.get_segments_for_guid("g", include_false_positives=True)
    assert len(segs) == 1
    assert segs[0]["corroborated"] == 0  # NudeNet alone
    assert segs[0]["false_positive"] == db.FP_UNCORROBORATED  # PG-13 and 0.8 < 0.90
