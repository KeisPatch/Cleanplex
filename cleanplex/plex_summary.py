"""Describes a title's scan in its Plex summary and keeps that block current (#136), when the
plex_summary_enabled setting is on (off by default), and removes the blocks already written."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timezone

import cleanplex.plex_client as plex_mod
from . import database as db
from .logger import get_logger

logger = get_logger(__name__)

# Coalesces a burst of edits (bulk deletes, a run of false-positive marks) into one write.
DEBOUNCE_S = 2.0
_pending: dict[str, asyncio.Task] = {}

_SOURCE_NAMES = {"scanner": "NudeNet", "siglip": "SigLIP", "subtitles": "subtitles"}

# Last known plex_summary_enabled, so the synchronous refresh_soon can return at once when it is off.
# None = not read yet. refresh_now always reads the database, so a stale True never writes anything.
_enabled_cache: bool | None = None

# Removing blocks already written: one Plex edit per title, CLEANUP_DELAY_S apart, resumable from
# CLEANUP_CURSOR_KEY (the last rating key handled) after a restart.
CLEANUP_DELAY_S = 0.25
CLEANUP_CURSOR_KEY = "plex_summary_cleanup_cursor"
CLEANUP_SAMPLES = 3
_cleanup: dict = {"running": False, "dry_run": None, "checked": 0, "total": 0, "with_block": 0,
                  "changed": 0, "failed": 0, "samples": [], "error": None, "finished": False}
_cleanup_task: asyncio.Task | None = None


def label_name(label: str) -> str:
    """FEMALE_BREAST_EXPOSED -> "exposed female breast"."""
    *noun, state = label.lower().split("_")
    return f"{state} {' '.join(noun)}" if noun else label.lower()


def local_time(stamp: str) -> str:
    """A SQLite UTC timestamp as local "YYYY-MM-DD HH:MM", the clock the server's owner reads."""
    try:
        parsed = datetime.strptime(stamp[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return stamp[:16]
    return parsed.astimezone().strftime("%Y-%m-%d %H:%M")


def duration_text(ms: int) -> str:
    """4m 12s, 1h 28m; seconds are dropped once the span is over an hour."""
    total = max(0, round(ms / 1000))
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def _covered_ms(segments: list[dict]) -> int:
    """Total time the segments cover, counting overlaps once (segments are sorted by start)."""
    covered = 0
    cursor = 0
    for seg in segments:
        start = max(seg["start_ms"], cursor)
        if seg["end_ms"] > start:
            covered += seg["end_ms"] - start
            cursor = seg["end_ms"]
    return covered


def describe(stats: dict) -> list[str]:
    """The lines of the Cleanplex block for one title, from db.get_summary_stats."""
    job, segments = stats["job"], stats["segments"]
    status = job["status"]
    if status == "failed":
        return ["Cleanplex scan: failed", *_review_lines(stats)]
    if status != "done":
        return ["Cleanplex scan: pending", *_review_lines(stats)]

    scanned = f"scanned {local_time(job['finished_at'])}" if job.get("finished_at") else "scanned"
    if not segments:
        return [f"Cleanplex scan: nothing found ({scanned})", *_review_lines(stats)]

    n = len(segments)
    lines = [f"Cleanplex scan: {n} segment{'s' if n != 1 else ''} found ({scanned})"]
    covered = _covered_ms(segments)
    runtime = int(job.get("duration_ms") or 0)
    share = f", {round(100 * covered / runtime)}% of the runtime ({duration_text(runtime)})" if runtime else ""
    lines.append(f"Flagged time: {duration_text(covered)}{share}")

    labels = Counter(
        label for seg in segments for label in dict.fromkeys(t.strip() for t in (seg["labels"] or "").split(",") if t.strip())
    )
    if labels:
        lines.append("Found: " + ", ".join(f"{label_name(lab)} ×{c}" for lab, c in labels.most_common()))
    severities = Counter(seg["severity"] or "high" for seg in segments)
    lines.append("Severity: " + ", ".join(f"{severities[s]} {s}" for s in ("high", "medium", "low") if severities[s]))
    sources = Counter(_SOURCE_NAMES.get(seg["source"] or "scanner", "imported") for seg in segments)
    lines.append("From: " + ", ".join(f"{name} {c}" for name, c in sources.most_common()))
    lines.extend(_review_lines(stats))
    return lines


def _review_lines(stats: dict) -> list[str]:
    parts = []
    if stats["false_positives"]:
        n = stats["false_positives"]
        parts.append(f"{n} marked as false positive{'s' if n != 1 else ''}")
    if stats["relabeled"]:
        n = stats["relabeled"]
        parts.append(f"{n} label{'s' if n != 1 else ''} corrected")
    return [f"Reviewed: {', '.join(parts)}"] if parts else []


def set_enabled(enabled: bool) -> None:
    """Record the plex_summary_enabled setting after a save, so refresh_soon sees it at once."""
    global _enabled_cache
    _enabled_cache = enabled


async def is_enabled() -> bool:
    enabled = await db.get_setting("plex_summary_enabled", "0") == "1"
    set_enabled(enabled)
    return enabled


async def refresh_now(plex_guid: str) -> None:
    """Write the title's current description to Plex. Quiet on failure: this is a courtesy.

    Does nothing at all (no Plex call) while plex_summary_enabled is off.
    """
    try:
        if not await is_enabled():
            return
        stats = await db.get_summary_stats(plex_guid)
        if stats is None or not stats["job"].get("rating_key"):
            return
        await plex_mod.get_client().update_cleanplex_summary(
            rating_key=str(stats["job"]["rating_key"]),
            status=stats["job"]["status"],
            segment_count=len(stats["segments"]),
            details=describe(stats),
        )
    except Exception as exc:
        logger.debug("Could not refresh Plex summary for guid=%s: %s", plex_guid, exc)


async def _refresh_after_delay(plex_guid: str) -> None:
    await asyncio.sleep(DEBOUNCE_S)
    _pending.pop(plex_guid, None)
    await refresh_now(plex_guid)


def refresh_soon(plex_guid: str) -> None:
    """Schedule a debounced refresh; a newer call for the same title replaces a waiting one."""
    if _enabled_cache is False:
        return
    existing = _pending.pop(plex_guid, None)
    if existing and not existing.done():
        existing.cancel()
    _pending[plex_guid] = asyncio.create_task(_refresh_after_delay(plex_guid))


# ── Removing the blocks already written ───────────────────────────────────────

def cleanup_status() -> dict:
    """Progress and result of the last block removal (or check) since this process started."""
    return {**_cleanup, "samples": list(_cleanup["samples"])}


def start_cleanup(dry_run: bool) -> dict:
    """Start removing Cleanplex blocks from Plex summaries in the background (or only count them).

    A second start while one runs is ignored; the status says what is running.
    """
    global _cleanup_task
    if _cleanup_task and not _cleanup_task.done():
        return cleanup_status()
    _cleanup.update(running=True, dry_run=dry_run, checked=0, total=0, with_block=0, changed=0, failed=0,
                    samples=[], error=None, finished=False)
    _cleanup_task = asyncio.create_task(run_cleanup(dry_run))
    return cleanup_status()


async def run_cleanup(dry_run: bool) -> dict:
    """Walk the scanned titles' rating keys and take the Cleanplex block out of their Plex summaries.

    dry_run: read only; count the titles with a block and keep CLEANUP_SAMPLES before/after samples.
    Otherwise each title with a block gets one edit (summary text without the block, field unlocked),
    CLEANUP_DELAY_S apart, and the cursor setting records progress so a restart resumes after it.
    Nothing else about a title is touched, and Hayaa's own scan data is left alone.
    """
    _cleanup.update(running=True, dry_run=dry_run, finished=False, error=None)
    try:
        client = plex_mod.get_client()
        cursor = None if dry_run else await db.get_setting(CLEANUP_CURSOR_KEY, "")
        keys = await db.get_scanned_rating_keys(int(cursor) if cursor else None)
        _cleanup["total"] = len(keys)
        chunk = plex_mod.CAST_CHUNK
        for i in range(0, len(keys), chunk):
            part = keys[i:i + chunk]
            found = await client.find_cleanplex_blocks(part)
            _cleanup["with_block"] += len(found)
            for hit in found:
                if dry_run:
                    if len(_cleanup["samples"]) < CLEANUP_SAMPLES:
                        _cleanup["samples"].append({
                            "rating_key": hit["rating_key"], "locked": hit["locked"], "before": hit["summary"],
                            "after": client._strip_cleanplex_block(hit["summary"])})
                    continue
                try:
                    done = await client.remove_cleanplex_block(hit["rating_key"])
                except Exception as exc:
                    _cleanup["failed"] += 1
                    logger.warning("Could not remove the Cleanplex block from rating_key=%s: %s", hit["rating_key"], exc)
                else:
                    if done:
                        _cleanup["changed"] += 1
                        logger.info("Removed the Cleanplex block from Plex summary rating_key=%s%s",
                                    hit["rating_key"], " (summary unlocked)" if done["was_locked"] else "")
                await asyncio.sleep(CLEANUP_DELAY_S)
            _cleanup["checked"] += len(part)
            if not dry_run:
                await db.set_setting(CLEANUP_CURSOR_KEY, part[-1])
        if not dry_run:
            await db.set_setting(CLEANUP_CURSOR_KEY, "")   # finished: the next run starts from the top
        _cleanup["finished"] = True
    except Exception as exc:
        _cleanup["error"] = str(exc) or type(exc).__name__
        logger.warning("Plex summary cleanup stopped: %s", _cleanup["error"])
    finally:
        _cleanup["running"] = False
    return cleanup_status()
