"""Covered female breast is medium, and SigLIP turns NudeNet's bra-as-exposed hits into covered."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

import cleanplex.scanner as scanner
from cleanplex import database as db, siglip_detector
from cleanplex.config import Config
from cleanplex.filter_engine import _is_filtered
from cleanplex.importers._common import severity_for_labels

FIXTURES = Path(__file__).parent.parent / "fixtures" / "bra_check"
# Apartment 7A (2024), imdb://tt14371860, segment 7890 (35:55-36:10): NudeNet nudenet-320n said
# FEMALE_BREAST_EXPOSED at 0.90 and the segment was relabeled by hand to covered: the scene is a
# woman in a black bra. Stored as SigLIP image embeddings (embed_frame), not the frames themselves.
#   apartment7a_bra:  36:01, the bra.
#   apartment7a_peak: 35:56, the frame NudeNet scored (bruised bare skin, no bra in shot).
APARTMENT_7A_BRA = FIXTURES / "apartment7a_bra.npy"
APARTMENT_7A_PEAK = FIXTURES / "apartment7a_peak.npy"


# ── Tiers and level semantics ─────────────────────────────────────────────────

def test_covered_breast_is_medium_and_neighbours_keep_their_tiers():
    assert severity_for_labels("FEMALE_BREAST_COVERED") == "medium"
    assert severity_for_labels("FEMALE_BREAST_EXPOSED") == "high"
    assert severity_for_labels("FEMALE_GENITALIA_COVERED") == "low"
    assert severity_for_labels("BELLY_EXPOSED") == "low"
    assert severity_for_labels("BUTTOCKS_EXPOSED") == "medium"
    assert severity_for_labels("FEET_EXPOSED") == "minimal"


# Level 0..4 -> skipped?
SKIPPED_AT = {
    "FEMALE_BREAST_COVERED": [False, False, True, True, True],
    "FEMALE_BREAST_EXPOSED": [False, True, True, True, True],
    "FEMALE_GENITALIA_COVERED": [False, False, False, True, True],
    "BELLY_EXPOSED": [False, False, False, True, True],
}


@pytest.mark.parametrize("label", sorted(SKIPPED_AT))
@pytest.mark.parametrize("level", range(5))
def test_level_semantics(label, level):
    seg = {"category": "nudity", "severity": severity_for_labels(label)}
    prefs = {"nudity": {"level": level, "action": None}}
    assert _is_filtered(seg, prefs) is SKIPPED_AT[label][level]


# ── Bra check decision ────────────────────────────────────────────────────────

def test_covered_must_win_by_the_margin():
    assert scanner.bra_check_decision((0.30, 0.45), 0.10)
    assert not scanner.bra_check_decision((0.40, 0.45), 0.10)
    assert not scanner.bra_check_decision((0.60, 0.20), 0.10)
    assert not scanner.bra_check_decision(None, 0.10)
    assert scanner.bra_check_decision((0.40, 0.45), 0.0)


def test_downgrade_keeps_order_and_drops_duplicates():
    assert scanner.downgrade_exposed_breast(["FEMALE_BREAST_EXPOSED", "BELLY_EXPOSED"]) == \
        ["FEMALE_BREAST_COVERED", "BELLY_EXPOSED"]
    assert scanner.downgrade_exposed_breast(["FEMALE_BREAST_COVERED", "FEMALE_BREAST_EXPOSED"]) == \
        ["FEMALE_BREAST_COVERED"]


# ── Scanner ───────────────────────────────────────────────────────────────────

async def _scan(tmp_path, scores, siglip_on=True, labels=("FEMALE_BREAST_EXPOSED",)):
    f = tmp_path / "m.mkv"
    f.write_bytes(b"x")
    await db.upsert_scan_job(plex_guid="g", title="T", file_path=str(f), rating_key="", library_id="lib",
                             library_title="Lib", content_rating="R", year=2024)
    await db.set_force_scan("g", db.FORCE_NOW)

    async def batch(path, step_ms, duration_ms, size, hardware=False):
        for t in range(0, 10_001, 2000):
            yield t, f"frame-{t}".encode()

    def classify(jpeg, threshold, enabled, model, path, label_thresholds=None):
        hit = jpeg in (b"frame-4000", b"frame-6000")
        return (hit, 0.9 if hit else 0.1, list(labels) if hit else [])

    cover = patch.object(siglip_detector, "breast_cover_scores", return_value=scores)
    config = replace(Config(), scan_step_ms=2000, segment_gap_ms=3000, segment_min_hits=1, siglip_enabled=False,
                     confidence_threshold=0.7, refine_step_ms=0, bra_check_margin=0.10)
    with patch.object(scanner, "extract_frames_batch", batch), \
         patch.object(scanner, "get_duration_ms", AsyncMock(return_value=10_000)), \
         patch.object(scanner, "_classify_frame", classify), \
         patch.object(scanner, "prepare_detectors", AsyncMock(return_value=("320n", "", None, siglip_on))), \
         patch.object(scanner.siglip_detector, "score_frame", return_value=(0.0, "")), \
         patch.object(scanner.subtitle_scanner, "schedule_scan"), \
         patch.object(scanner, "THUMBNAILS_DIR", tmp_path / "thumbs"), cover as spy:
        await scanner.scan_video("g", config)
    segs = await db.get_segments_for_guid("g", include_false_positives=True)
    assert len(segs) == 1
    return segs[0], spy


@pytest.mark.usefixtures("setup_db")
async def test_a_bra_is_stored_as_covered_breast_with_a_note(tmp_path, caplog):
    caplog.set_level("INFO", logger="cleanplex.scanner")
    seg, spy = await _scan(tmp_path, (0.20, 0.70))
    assert (seg["labels"], seg["severity"]) == ("FEMALE_BREAST_COVERED", "medium")
    assert "FEMALE_BREAST_EXPOSED" in seg["detector_note"] and "0.70" in seg["detector_note"]
    spy.assert_called_once()
    assert any(f"segment {seg['id']}" in r.getMessage() and "0.700" in r.getMessage() for r in caplog.records)


@pytest.mark.usefixtures("setup_db")
async def test_bare_breasts_stay_exposed(tmp_path):
    seg, _ = await _scan(tmp_path, (0.75, 0.15))
    assert (seg["labels"], seg["severity"], seg["detector_note"]) == ("FEMALE_BREAST_EXPOSED", "high", "")


@pytest.mark.usefixtures("setup_db")
async def test_without_siglip_nothing_changes(tmp_path):
    seg, spy = await _scan(tmp_path, (0.0, 1.0), siglip_on=False)
    assert (seg["labels"], seg["severity"]) == ("FEMALE_BREAST_EXPOSED", "high")
    spy.assert_not_called()


@pytest.mark.usefixtures("setup_db")
async def test_unscorable_frame_keeps_the_label(tmp_path):
    seg, _ = await _scan(tmp_path, None)
    assert seg["labels"] == "FEMALE_BREAST_EXPOSED"


@pytest.mark.usefixtures("setup_db")
async def test_other_labels_are_not_checked(tmp_path):
    seg, spy = await _scan(tmp_path, (0.0, 1.0), labels=("BUTTOCKS_EXPOSED",))
    assert seg["labels"] == "BUTTOCKS_EXPOSED"
    spy.assert_not_called()


# ── Real frames (needs the SigLIP model files; skipped without them) ──────────

needs_siglip = pytest.mark.skipif(not siglip_detector.models_present(), reason="SigLIP models not downloaded")


@needs_siglip
def test_apartment_7a_bra_frame_ends_up_covered_medium():
    scores = siglip_detector.breast_cover_scores_for_embedding(np.load(APARTMENT_7A_BRA))
    assert scanner.bra_check_decision(scores, Config().bra_check_margin), scores
    labels = scanner.downgrade_exposed_breast(["FEMALE_BREAST_EXPOSED"])
    assert (labels, severity_for_labels(",".join(labels))) == (["FEMALE_BREAST_COVERED"], "medium")


@needs_siglip
def test_bare_skin_is_not_called_covered():
    # The peak frame of the same segment shows bare skin: the check must leave it exposed / high.
    scores = siglip_detector.breast_cover_scores_for_embedding(np.load(APARTMENT_7A_PEAK))
    assert not scanner.bra_check_decision(scores, Config().bra_check_margin), scores
    assert severity_for_labels("FEMALE_BREAST_EXPOSED") == "high"


# ── Migration ─────────────────────────────────────────────────────────────────

@pytest.mark.usefixtures("setup_db")
async def test_migration_raises_only_detector_covered_breast_rows_once():
    await db.upsert_scan_job(plex_guid="g", title="T", file_path="/m.mkv", rating_key="1",
                             library_id="l", library_title="L")
    covered = await db.insert_segment("g", "T", 0, 1000, labels="FEMALE_BREAST_COVERED", severity="low")
    siglip = await db.insert_segment("g", "T", 1000, 2000, labels="FEMALE_BREAST_COVERED", severity="low",
                                     source="siglip")
    mixed = await db.insert_segment("g", "T", 2000, 3000, labels="FEMALE_BREAST_COVERED,FEMALE_GENITALIA_EXPOSED",
                                    severity="high")
    belly = await db.insert_segment("g", "T", 3000, 4000, labels="BELLY_EXPOSED", severity="low")
    imported = await db.insert_segment("g", "T", 4000, 5000, labels="FEMALE_BREAST_COVERED", severity="low",
                                       source="skp")
    pulled = await db.insert_segment("g", "T", 5000, 6000, labels="FEMALE_BREAST_COVERED", severity="low",
                                     source="hayaa")
    language = await db.insert_segment("g", "T", 6000, 6500, category="language", labels="damn",
                                       severity="low", action="mute", source="subtitles")
    # Segment 7890's story: a hand relabel to covered, made while covered was low.
    relabeled = await db.insert_segment("g", "T", 7000, 8000, labels="FEMALE_BREAST_EXPOSED", severity="high")
    await db.relabel_segment(relabeled, ["FEMALE_BREAST_COVERED"])
    async with db.get_connection() as conn:
        await conn.execute("UPDATE segments SET severity='low' WHERE id=?", (relabeled,))
        await conn.execute("DELETE FROM settings WHERE key='breast_covered_severity_medium'")
        await conn.commit()

    async def snapshot():
        return {i: ((await db.get_segment_by_id(i))["labels"], (await db.get_segment_by_id(i))["severity"])
                for i in (covered, siglip, mixed, belly, imported, pulled, language, relabeled)}

    await db.init_db()
    after = await snapshot()
    assert after[covered] == ("FEMALE_BREAST_COVERED", "medium")
    assert after[siglip] == ("FEMALE_BREAST_COVERED", "medium")
    assert after[relabeled] == ("FEMALE_BREAST_COVERED", "medium")  # the correction stands, tier follows it
    assert after[mixed] == ("FEMALE_BREAST_COVERED,FEMALE_GENITALIA_EXPOSED", "high")
    assert after[belly] == ("BELLY_EXPOSED", "low")
    assert after[imported] == ("FEMALE_BREAST_COVERED", "low")
    assert after[pulled] == ("FEMALE_BREAST_COVERED", "low")
    assert after[language] == ("damn", "low")
    async with db.get_connection() as conn:
        fb = await conn.execute_fetchall("SELECT labels, corrected_labels FROM segment_feedback WHERE segment_id=?",
                                         (relabeled,))
    assert [tuple(r) for r in fb] == [("FEMALE_BREAST_EXPOSED", "FEMALE_BREAST_COVERED")]

    # Idempotent: a later hand change survives another startup.
    async with db.get_connection() as conn:
        await conn.execute("UPDATE segments SET severity='low' WHERE id=?", (covered,))
        await conn.commit()
    await db.init_db()
    assert (await db.get_segment_by_id(covered))["severity"] == "low"
    async with db.get_connection() as conn:
        assert await db._migrate_breast_covered_medium(conn) == 0
