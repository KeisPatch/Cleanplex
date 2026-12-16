"""Severity follows the detected label, and what each viewer level skips (#126)."""

from __future__ import annotations

import json

import pytest

from cleanplex import database as db
from cleanplex import filter_engine
from cleanplex.importers._common import DETECTOR_LABELS, LABEL_SEVERITY, severity_for_labels


@pytest.mark.parametrize("labels, expected", [
    ("MALE_GENITALIA_EXPOSED", "high"),
    ("FEMALE_GENITALIA_EXPOSED", "high"),
    ("FEMALE_BREAST_EXPOSED", "high"),
    ("ANUS_EXPOSED", "medium"),
    ("BUTTOCKS_EXPOSED", "medium"),
    ("BELLY_EXPOSED", "low"),
    ("FEMALE_BREAST_COVERED", "medium"),
    ("BUTTOCKS_COVERED,FEMALE_GENITALIA_COVERED", "low"),
    ("FACE_FEMALE", "minimal"),
    ("MALE_BREAST_EXPOSED", "minimal"),
    ("FEET_EXPOSED,ARMPITS_COVERED", "minimal"),
    ("FEMALE_BREAST_COVERED,BUTTOCKS_EXPOSED", "medium"),
    ("BELLY_EXPOSED,MALE_GENITALIA_EXPOSED", "high"),
])
def test_severity_is_the_highest_among_the_labels(labels, expected):
    assert severity_for_labels(labels) == expected


def test_no_labels_falls_back_to_the_default():
    assert severity_for_labels("") == "high"
    assert severity_for_labels("", default="medium") == "medium"


def test_every_mapped_label_is_in_the_detector_vocabulary():
    assert set(LABEL_SEVERITY) <= set(DETECTOR_LABELS)


def _fires(labels: str, level: int) -> bool:
    seg = {"category": "nudity", "severity": severity_for_labels(labels)}
    return filter_engine._is_filtered(seg, {"nudity": {"level": level, "action": ""}})


@pytest.mark.parametrize("labels, skipped_at", [
    ("MALE_BREAST_EXPOSED", {4}),
    ("FEET_EXPOSED", {4}),
    ("FEMALE_BREAST_COVERED", {2, 3, 4}),
    ("BELLY_EXPOSED", {3, 4}),
    ("BUTTOCKS_EXPOSED", {2, 3, 4}),
    ("ANUS_EXPOSED", {2, 3, 4}),
    ("FEMALE_BREAST_EXPOSED", {1, 2, 3, 4}),
    ("MALE_GENITALIA_EXPOSED", {1, 2, 3, 4}),
])
def test_each_level_skips_exactly_the_labels_it_promises(labels, skipped_at):
    assert {lvl for lvl in range(5) if _fires(labels, lvl)} == skipped_at


@pytest.mark.parametrize("severity, skipped_at", [
    ("low", {3, 4}), ("medium", {2, 3, 4}), ("high", {1, 2, 3, 4}),
])
def test_imported_severities_keep_their_order(severity, skipped_at):
    seg = {"category": "profanity", "severity": severity}
    assert {lvl for lvl in range(5)
            if filter_engine._is_filtered(seg, {"profanity": {"level": lvl, "action": ""}})} == skipped_at


def test_bare_belly_is_left_alone_at_level_2_but_skipped_at_level_3():
    assert not _fires("BELLY_EXPOSED", 2)
    assert _fires("BELLY_EXPOSED", 3)
    # Bare buttocks keep their place: level 2 still skips them.
    assert _fires("BUTTOCKS_EXPOSED", 2)


@pytest.mark.usefixtures("setup_db")
async def test_default_scan_labels_give_levels_3_and_4_something_to_skip():
    labels = set(json.loads(await db.get_setting("scan_labels", "[]")))

    assert {"BELLY_EXPOSED", "FEMALE_BREAST_COVERED", "FEMALE_GENITALIA_COVERED",
            "BUTTOCKS_COVERED", "MALE_BREAST_EXPOSED"} <= labels
    assert {severity_for_labels(lbl) for lbl in labels} == {"high", "medium", "low", "minimal"}
    # Prone to false positives: left for the user to opt into.
    assert not labels & {"FEET_EXPOSED", "ARMPITS_EXPOSED", "FACE_FEMALE", "FACE_MALE"}


def test_config_default_scan_labels_match_the_database_default():
    from cleanplex.config import Config
    assert Config().scan_labels == json.loads(db.DEFAULT_SETTINGS["scan_labels"])


# ── migration ──────────────────────────────────────────────────────────────────

pytestmark_db = pytest.mark.usefixtures("setup_db")


@pytest.mark.usefixtures("setup_db")
async def test_init_db_rederives_detector_severity_once_and_spares_imports():
    await db.upsert_scan_job(plex_guid="g", title="T", file_path="/m.mkv", rating_key="1",
                             library_id="l", library_title="L")
    scanner_seg = await db.insert_segment("g", "T", 0, 1000, labels="MALE_GENITALIA_EXPOSED", severity="medium")
    covered = await db.insert_segment("g", "T", 5000, 6000, labels="FEMALE_BREAST_COVERED", severity="high")
    imported = await db.insert_segment("g", "T", 9000, 9500, labels="FEMALE_BREAST_COVERED",
                                       severity="high", source="skp")
    async with db.get_connection() as conn:
        await conn.execute("DELETE FROM settings WHERE key='label_severity_migrated'")
        await conn.commit()

    await db.init_db()

    assert (await db.get_segment_by_id(scanner_seg))["severity"] == "high"
    assert (await db.get_segment_by_id(covered))["severity"] == "medium"
    assert (await db.get_segment_by_id(imported))["severity"] == "high"

    # Marked as done: a user's later edit is not overwritten by the next startup.
    async with db.get_connection() as conn:
        await conn.execute("UPDATE segments SET severity='medium' WHERE id=?", (scanner_seg,))
        await conn.commit()
    await db.init_db()
    assert (await db.get_segment_by_id(scanner_seg))["severity"] == "medium"


@pytest.mark.usefixtures("setup_db")
async def test_four_tier_migration_rederives_severity_and_keeps_everything_viewers_strict():
    await db.upsert_scan_job(plex_guid="g", title="T", file_path="/m.mkv", rating_key="1",
                             library_id="l", library_title="L")
    breast = await db.insert_segment("g", "T", 0, 1000, labels="FEMALE_BREAST_EXPOSED", severity="medium")
    feet = await db.insert_segment("g", "T", 2000, 3000, labels="FEET_EXPOSED", severity="low")
    imported = await db.insert_segment("g", "T", 4000, 5000, labels="", severity="low", source="skp")
    await db.upsert_user_category_pref("ann", "nudity", 3)
    await db.upsert_user_category_pref("ann", "violence", 2)
    async with db.get_connection() as conn:
        await conn.execute("DELETE FROM settings WHERE key='severity_tiers_v2'")
        await conn.commit()

    await db.init_db()

    assert (await db.get_segment_by_id(breast))["severity"] == "high"
    assert (await db.get_segment_by_id(feet))["severity"] == "minimal"
    assert (await db.get_segment_by_id(imported))["severity"] == "low"
    prefs = await db.get_user_category_prefs("ann")
    assert prefs["nudity"]["level"] == 4 and prefs["violence"]["level"] == 2

    await db.upsert_user_category_pref("ann", "nudity", 3)  # runs once: a later choice of 3 stays
    await db.init_db()
    assert (await db.get_user_category_prefs("ann"))["nudity"]["level"] == 3


@pytest.mark.usefixtures("setup_db")
async def test_belly_migration_lowers_stored_belly_segments_once():
    await db.upsert_scan_job(plex_guid="g", title="T", file_path="/m.mkv", rating_key="1",
                             library_id="l", library_title="L")
    belly = await db.insert_segment("g", "T", 0, 1000, labels="BELLY_EXPOSED", severity="medium")
    mixed = await db.insert_segment("g", "T", 2000, 3000, labels="BELLY_EXPOSED,BUTTOCKS_EXPOSED",
                                    severity="medium")
    hand_graded = await db.insert_segment("g", "T", 4000, 5000, labels="FEET_EXPOSED", severity="high")
    imported = await db.insert_segment("g", "T", 6000, 7000, labels="BELLY_EXPOSED",
                                       severity="high", source="skp")
    async with db.get_connection() as conn:
        await conn.execute("DELETE FROM settings WHERE key='belly_severity_low'")
        await conn.commit()

    await db.init_db()

    assert (await db.get_segment_by_id(belly))["severity"] == "low"
    assert (await db.get_segment_by_id(mixed))["severity"] == "medium"
    assert (await db.get_segment_by_id(hand_graded))["severity"] == "high"
    assert (await db.get_segment_by_id(imported))["severity"] == "high"

    async with db.get_connection() as conn:
        await conn.execute("UPDATE segments SET severity='high' WHERE id=?", (belly,))
        await conn.commit()
    await db.init_db()
    assert (await db.get_segment_by_id(belly))["severity"] == "high"
