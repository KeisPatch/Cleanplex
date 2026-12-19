"""Nudity gate: keeps nudity detections from acting on titles whose rating or parents guide rules nudity out.

Decides, per nudity detector segment (sources scanner, siglip, hayaa; language and imported segments
are never touched), one of four reversible states stored in segments.false_positive:

- 5 (db.FP_RATING): the title's rating is in the excluded list (G, PG, TV-Y, TV-Y7, TV-Y7-FV, TV-G,
  TV-PG by default), except a PG title released before the cutoff year (1990 by default). Unrated,
  NR, blank and unknown ratings are never excluded: nothing can be inferred from them.
- 7 (db.FP_ADVISORY): the title's parents guide says no sex or nudity, unless the segment is 0.90
  or more confident (and its rating is not excluded).
- 6 (db.FP_UNCORROBORATED): a segment the agreement rule holds back (every rating): under 0.85 with
  fewer than two of its checks agreeing, or a scene-detector segment no nudity detector overlaps.
  Segments stored before the rule (no evidence) keep the old PG-13 rule: not both detectors, under 0.90.
- 0: acts as before (R, NC-17, unrated and everything else).

Only rows at 0 or a gate state move, so a person's false-positive mark, a verifier or community
rejection and a pending review always stand. The states are not verdicts: they are never listed as
false positives, never used as retraining samples and never sent to Hayaa.

Titles in an excluded rating are also skipped by the nudity scan (scanner.scan_video), which still
queues their language scan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from . import database as db
from . import events
from .logger import get_logger

logger = get_logger(__name__)

EXCLUDED_KEY = "nudity_excluded_ratings"
PG_YEAR_KEY = "nudity_scan_pg_before_year"
# Set once the first sweep has been run for real; from then on a settings change re-sweeps on its
# own. Before it, nothing existing changes without the dry run the sweep starts with.
SWEPT_KEY = "nudity_gate_swept"
DEFAULT_EXCLUDED = ("G", "PG", "TV-Y", "TV-Y7", "TV-Y7-FV", "TV-G", "TV-PG")
DEFAULT_PG_BEFORE_YEAR = 1990
# A detection this confident stands on its own: it needs no second detector on a PG-13 title and
# overrides a parents guide that says "none" (but never an excluded rating).
CONFIDENT = 0.90
SAMPLE_TITLES = 10

EXCLUDED, PG13, NORMAL = "excluded", "pg13", "normal"
REASONS = {db.FP_RATING: "rating", db.FP_UNCORROBORATED: "not_corroborated", db.FP_ADVISORY: "parents_guide"}


@dataclass(frozen=True)
class Policy:
    excluded: frozenset[str]
    pg_before_year: int


def _norm(rating: str | None) -> str:
    from .scanner import normalize_rating  # scanner imports this module at scan time

    return normalize_rating(rating).upper()


async def load_policy() -> Policy:
    try:
        excluded = json.loads(await db.get_setting(EXCLUDED_KEY, json.dumps(list(DEFAULT_EXCLUDED))))
        if not isinstance(excluded, list):
            raise ValueError
    except ValueError:
        excluded = list(DEFAULT_EXCLUDED)
    try:
        year = int(await db.get_setting(PG_YEAR_KEY, str(DEFAULT_PG_BEFORE_YEAR)))
    except ValueError:
        year = DEFAULT_PG_BEFORE_YEAR
    return Policy(frozenset(_norm(r) for r in excluded if str(r).strip()), year)


def rating_class(content_rating: str | None, year: int | None, policy: Policy) -> str:
    """EXCLUDED, PG13 or NORMAL for a title's rating and release year."""
    rating = _norm(content_rating)
    if not rating or rating in ("NR", "UNRATED", "NOT RATED"):
        return NORMAL
    if rating in policy.excluded:
        # A PG from before the cutoff (PG-13 arrived in 1984; older PGs can show nudity) is still
        # scanned. An unknown year is scanned too: the safer guess for a parent.
        if rating == "PG" and (not year or int(year) < policy.pg_before_year):
            return NORMAL
        return EXCLUDED
    return PG13 if rating == "PG-13" else NORMAL


# Agreement rule, every rating: one NudeNet frame at 0.6 alone made a skip (High Life, 2026-12-18: two
# false positives at 0.63 and 0.69). A nudity segment acts when NudeNet is this sure on its own, or when
# two of its checks agree: the scene lasted, SigLIP saw it on the peak frame, the scene detector flagged it.
AGREE_CONFIDENT = 0.85
AGREE_VOTES = 2


def votes(row: dict) -> int:
    """How many checks back a nudity segment: its evidence bits plus the scene detector's overlap."""
    bits = int(row.get("evidence") or 0)
    return bin(bits & (db.EVIDENCE_PERSIST | db.EVIDENCE_SIGLIP)).count("1") + int(bool(row.get("other_vote")))


def agrees(row: dict) -> bool:
    """True when a segment stored with evidence may act under the agreement rule."""
    if row.get("source") == "scanner" and float(row.get("confidence") or 0) >= AGREE_CONFIDENT:
        return True
    return votes(row) >= AGREE_VOTES


def desired_state(row: dict, policy: Policy) -> int:
    """The gate state (0, 5, 6 or 7) for one row of db.get_nudity_gate_rows."""
    cls = rating_class(row.get("content_rating"), row.get("year"), policy)
    if cls == EXCLUDED:
        return db.FP_RATING
    confident = float(row.get("confidence") or 0) >= CONFIDENT
    if (row.get("sex_nudity") or "").lower() == "none" and not confident:
        return db.FP_ADVISORY
    if row.get("source") == db.SEXSCENE_SOURCE:
        # The scene detector flags far more than nudity (High Life, 2026-12-18: 57 scenes): it skips
        # only where a nudity detector agrees.
        return 0 if row.get("other_vote") else db.FP_UNCORROBORATED
    if row.get("evidence") is not None:
        return 0 if agrees(row) else db.FP_UNCORROBORATED
    # Stored before the agreement rule: the PG-13 rule as it was.
    if cls == PG13 and not confident and row.get("corroborated") != 1:
        return db.FP_UNCORROBORATED
    return 0


async def skips_nudity_scan(job: dict) -> bool:
    """True when a title's rating excludes it from the nudity scan (its language scan still runs)."""
    return rating_class(job.get("content_rating"), job.get("year"), await load_policy()) == EXCLUDED


async def evaluate(guids: list[str] | None = None, dry_run: bool = False) -> dict:
    """Re-derive gate states for the given titles (None: all) and write the changes unless dry_run.

    Returns counts of the changes by target state, how many titles they touch, and up to ten sample
    titles with their rating and change counts. A dry run reads only.
    """
    policy = await load_policy()
    rows = await db.get_nudity_gate_rows(guids)
    changes: dict[int, int] = {}
    per_title: dict[str, dict] = {}
    counts = {"rating": 0, "not_corroborated": 0, "parents_guide": 0, "restored": 0}
    for row in rows:
        want = desired_state(row, policy)
        if want == row["false_positive"]:
            continue
        changes[row["id"]] = want
        key = REASONS.get(want, "restored")
        counts[key] += 1
        t = per_title.setdefault(row["plex_guid"], {
            "plex_guid": row["plex_guid"], "title": row["title"], "content_rating": row["content_rating"],
            "year": row["year"], "excluded": 0, "restored": 0,
        })
        t["restored" if want == 0 else "excluded"] += 1
    written = 0 if dry_run else await db.set_nudity_gate_states(changes)
    if written:
        logger.info("Nudity gate: %d segment state(s) changed across %d title(s) %s", written, len(per_title), counts)
        for guid in per_title:
            events.publish("segments_changed", guid=guid)
    samples = sorted(per_title.values(), key=lambda t: -(t["excluded"] + t["restored"]))[:SAMPLE_TITLES]
    return {
        "dry_run": dry_run,
        "segments_checked": len(rows),
        "segments_changed": len(changes) if dry_run else written,
        "titles_changed": len(per_title),
        "by_state": counts,
        "samples": samples,
    }


async def sweep(dry_run: bool = True) -> dict:
    """The one-time sweep over every title: dry run by default; a real run also arms auto re-sweeps."""
    from . import content_advisory

    if not dry_run:
        await content_advisory.refresh()  # no-op without a provider
    result = await evaluate(None, dry_run=dry_run)
    if not dry_run:
        await db.update_settings({SWEPT_KEY: "1"})
    return result


async def undo() -> dict:
    """Put every gate-state segment back to acting and disarm auto re-sweeps; returns the count."""
    rows = await db.get_nudity_gate_rows(None)
    restored = await db.set_nudity_gate_states({r["id"]: 0 for r in rows if r["false_positive"] in db.FP_GATE})
    await db.update_settings({SWEPT_KEY: "0"})
    if restored:
        events.publish("segments_changed")
    return {"restored": restored}


async def on_settings_changed(changed_keys: set[str]) -> dict | None:
    """Re-sweep after the ratings list or cutoff year changed, once the first sweep has run."""
    if not changed_keys & {EXCLUDED_KEY, PG_YEAR_KEY}:
        return None
    if await db.get_setting(SWEPT_KEY, "0") != "1":
        return None
    return await evaluate(None)


async def evaluate_titles(guids: list[str]) -> None:
    """Re-derive the gate for titles whose segments or metadata just changed (scan, Hayaa apply,
    rating or year change). Never raises: a gate failure must not fail the caller's work."""
    if not guids:
        return
    try:
        await evaluate(list(dict.fromkeys(guids)))
    except Exception as exc:
        logger.warning("Nudity gate re-check failed for %d title(s): %s", len(guids), exc)
