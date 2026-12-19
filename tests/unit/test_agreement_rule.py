"""Agreement rule: a nudity segment acts only when NudeNet is very sure or two checks agree (2026-12-18)."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest

import cleanplex.scanner as scanner
from cleanplex import database as db
from cleanplex import nudity_gate
from cleanplex.config import Config
from tests.unit.test_scanner_refine import Film, _job

pytestmark = pytest.mark.usefixtures("setup_db")

POLICY = nudity_gate.Policy(frozenset({"G", "PG"}), 1990)
STEP = 2000
GAP = 3000


def _row(**kw):
    row = {"source": "scanner", "confidence": 0.63, "evidence": 0, "other_vote": 0, "corroborated": 0,
           "content_rating": "R", "year": 2018, "sex_nudity": "", "false_positive": 0}
    row.update(kw)
    return row


# ── The gate's rule ──────────────────────────────────────────────────────────

def test_a_lone_detection_is_held_on_an_r_title():
    # High Life 0:48:50: one frame at 0.63, nothing else agreeing.
    assert nudity_gate.desired_state(_row(), POLICY) == db.FP_UNCORROBORATED


def test_a_very_confident_detection_acts_on_its_own():
    assert nudity_gate.desired_state(_row(confidence=0.9), POLICY) == 0


@pytest.mark.parametrize("evidence,vote", [
    (db.EVIDENCE_PERSIST | db.EVIDENCE_SIGLIP, 0),
    (db.EVIDENCE_PERSIST, 1),
    (db.EVIDENCE_SIGLIP, 1),
])
def test_two_agreeing_checks_let_a_detection_act(evidence, vote):
    assert nudity_gate.desired_state(_row(evidence=evidence, other_vote=vote), POLICY) == 0


def test_one_check_is_not_enough():
    assert nudity_gate.desired_state(_row(evidence=db.EVIDENCE_PERSIST), POLICY) == db.FP_UNCORROBORATED
    assert nudity_gate.desired_state(_row(other_vote=1), POLICY) == db.FP_UNCORROBORATED


def test_a_siglip_segment_is_not_saved_by_its_own_confidence():
    row = _row(source="siglip", confidence=0.95, evidence=db.EVIDENCE_PERSIST)
    assert nudity_gate.desired_state(row, POLICY) == db.FP_UNCORROBORATED
    assert nudity_gate.desired_state({**row, "other_vote": 1}, POLICY) == 0


def test_a_scene_detector_segment_acts_only_where_a_nudity_detector_agrees():
    scene = _row(source="sexscene", evidence=None, confidence=1.0)
    assert nudity_gate.desired_state(scene, POLICY) == db.FP_UNCORROBORATED
    assert nudity_gate.desired_state({**scene, "other_vote": 1}, POLICY) == 0


def test_segments_stored_before_the_rule_keep_the_old_behaviour():
    assert nudity_gate.desired_state(_row(evidence=None), POLICY) == 0
    assert nudity_gate.desired_state(_row(evidence=None, content_rating="PG-13"), POLICY) == db.FP_UNCORROBORATED


def test_an_excluded_rating_still_wins():
    assert nudity_gate.desired_state(_row(confidence=0.99, content_rating="PG", year=2010), POLICY) == db.FP_RATING


# ── The gate's view of the scene detector ────────────────────────────────────

async def test_overlapping_scene_and_nudity_segments_vote_for_each_other(tmp_path):
    await _job(tmp_path)
    nude = await db.insert_segment(plex_guid="g", title="T", start_ms=10_000, end_ms=20_000, confidence=0.7,
                                   evidence=0, false_positive=db.FP_UNCORROBORATED)
    far = await db.insert_segment(plex_guid="g", title="T", start_ms=90_000, end_ms=95_000, confidence=0.7,
                                  evidence=0)
    await db.replace_sexscene_segments("g", "T", [{
        "start_ms": 15_000, "end_ms": 40_000, "confidence": 1.0, "state": "active", "severity": "high",
        "action": "skip", "labels": "", "signals": {}, "thumbs": [], "reason": ""}])

    rows = {r["id"]: r for r in await db.get_nudity_gate_rows(["g"])}

    assert rows[nude]["other_vote"] == 1 and rows[far]["other_vote"] == 0
    scene = next(r for r in rows.values() if r["source"] == db.SEXSCENE_SOURCE)
    assert scene["other_vote"] == 1
    await nudity_gate.evaluate(["g"])
    active = {s["id"] for s in await db.get_segments_for_guid("g")}
    assert scene["id"] in active  # the scene acts: a nudity detector overlaps it
    assert nude not in active  # one check (the scene) is not enough for a lone 0.7
    assert far not in active  # a lone 0.7 with nothing agreeing is held


# ── What the scanner stores ──────────────────────────────────────────────────

def _classify_weak(film):
    def classify(jpeg, threshold, enabled, model, path, label_thresholds=None):
        score = film.score_at(int(jpeg.decode().split("-")[1]))
        passed = score >= threshold
        return passed, score, (["FEMALE_BREAST_EXPOSED"] if passed else []), ("" if passed else "BUTTOCKS_EXPOSED")
    return classify


async def _scan(film, *, refine_ms=0, context_ms=0):
    config = replace(Config(), scan_step_ms=STEP, segment_gap_ms=GAP, segment_min_hits=1, siglip_enabled=False,
                     confidence_threshold=0.6, refine_step_ms=refine_ms, refine_context_ms=context_ms)
    with patch.object(scanner, "extract_frames_batch", film.batch), \
         patch.object(scanner, "extract_frames_window", film.window), \
         patch.object(scanner, "get_duration_ms", AsyncMock(return_value=film.length_ms)), \
         patch.object(scanner, "_classify_frame_weak", _classify_weak(film)), \
         patch.object(scanner, "THUMBNAILS_DIR", scanner.Path(db.get_db_path()).parent / "thumbs"):
        await scanner.scan_video("g", config)
    return await db.get_segments_for_guid("g", include_false_positives=True)


async def test_a_lone_hit_is_stored_held_with_no_evidence(tmp_path):
    await _job(tmp_path)
    segs = await _scan(Film(lambda t: 0.7 if t == 20_000 else 0.0))
    assert len(segs) == 1
    assert segs[0]["evidence"] == 0 and segs[0]["false_positive"] == db.FP_UNCORROBORATED


async def test_a_scene_over_several_frames_is_marked_as_lasting(tmp_path):
    await _job(tmp_path)
    segs = await _scan(Film(lambda t: 0.7 if 20_000 <= t <= 24_000 else 0.0))
    assert segs[0]["evidence"] & db.EVIDENCE_PERSIST


async def test_a_very_confident_hit_acts_at_once(tmp_path):
    await _job(tmp_path)
    segs = await _scan(Film(lambda t: 0.92 if t == 20_000 else 0.0))
    assert segs[0]["false_positive"] == 0


async def test_a_run_of_weak_frames_becomes_a_held_candidate(tmp_path):
    # High Life 1:01: nudity scoring 0.32-0.53, under the threshold on every frame.
    await _job(tmp_path)
    segs = await _scan(Film(lambda t: 0.45 if 30_000 <= t <= 36_000 else 0.0))
    assert len(segs) == 1
    seg = segs[0]
    assert seg["start_ms"] == 30_000 and seg["labels"] == "BUTTOCKS_EXPOSED"
    assert seg["detector_note"].startswith("weak") and seg["evidence"] & db.EVIDENCE_PERSIST
    assert seg["false_positive"] == db.FP_UNCORROBORATED


async def test_a_single_weak_frame_makes_nothing(tmp_path):
    await _job(tmp_path)
    assert await _scan(Film(lambda t: 0.45 if t == 30_000 else 0.0)) == []


async def test_weak_frames_just_before_a_hit_are_the_start_of_its_scene(tmp_path):
    await _job(tmp_path)
    segs = await _scan(Film(lambda t: {16_000: 0.45, 18_000: 0.45, 20_000: 0.8}.get(t, 0.0)))
    assert len(segs) == 1 and segs[0]["start_ms"] == 16_000


async def test_next_to_a_hit_a_weaker_frame_extends_the_scene(tmp_path):
    # High Life 1:12:15: the scene began 5 s before the first frame at 0.6.
    await _job(tmp_path)
    film = Film(lambda t: 0.8 if t == 20_000 else (0.45 if 18_500 <= t < 20_000 else 0.0))
    segs = await _scan(film, refine_ms=500)
    assert segs[0]["start_ms"] == 18_500
    assert segs[0]["thumbnail_ms"] == 20_000  # the weaker frames never become the thumbnail


async def test_hits_closer_than_the_scene_search_are_one_segment(tmp_path):
    await _job(tmp_path)
    segs = await _scan(Film(lambda t: 0.8 if t in (20_000, 30_000) else 0.0, length_ms=90_000),
                       refine_ms=500, context_ms=15_000)
    assert len(segs) == 1


def test_siglips_text_model_always_runs_on_the_cpu(monkeypatch):
    # On onyx's 512 MB GPU cap the text model failed on every frame and SigLIP silently scored 0.
    from cleanplex import ort_runtime, siglip_detector
    calls = []
    monkeypatch.setattr(ort_runtime, "new_session", lambda path, cpu_only=False: calls.append((path, cpu_only)) or object())
    siglip_detector.release_thread_sessions()
    siglip_detector._session("text_model.onnx")
    siglip_detector._session("vision_model.onnx")
    assert [c for _, c in calls] == [True, False]
    siglip_detector.release_thread_sessions()


async def test_a_scene_shot_below_the_detectors_bar_is_no_vote(tmp_path):
    # Oppenheimer (2026-12-19): 32 below-bar shots covered most of the film and backed every SigLIP hit.
    await _job(tmp_path)
    nude = await db.insert_segment(plex_guid="g", title="T", start_ms=10_000, end_ms=20_000, confidence=0.87,
                                   source="siglip", evidence=db.EVIDENCE_PERSIST)
    await db.replace_sexscene_segments("g", "T", [{
        "start_ms": 15_000, "end_ms": 40_000, "confidence": 0.4, "state": "pending_review", "severity": "high",
        "action": "skip", "labels": "", "signals": {}, "thumbs": [], "reason": ""}])

    rows = {r["id"]: r for r in await db.get_nudity_gate_rows(["g"])}

    assert rows[nude]["other_vote"] == 0
    await nudity_gate.evaluate(["g"])
    assert nude not in {s["id"] for s in await db.get_segments_for_guid("g")}
