"""Library sync: finds new and changed Plex titles and versions and queues them for scanning.

Two passes, both paged and paced so Plex is never asked for the whole library at once:

- incremental (every ``library_poll_interval_s``, default 5 min): per section, only the items Plex
  reports as updated since that section's high-water mark (``updatedAt>>=``; a new title and a new
  version of an existing one both bump it). A handful of requests per poll.
- full reconcile (once a day from ``library_full_sync_time``, default 03:30): every section page by
  page (``plex_page_size`` items, ``plex_page_delay_ms`` apart, one section at a time), so anything
  the incremental pass missed is still queued and the whole library gets scanned. It pauses while
  someone is playing something and resumes from a cursor kept in the settings table.

Before this, every 5 minutes listed all ~25,000 items at once and plexapi re-fetched each episode
one by one for a missing ``year`` (about 2,900 requests a minute measured on onyx, 2026-12-17),
which coincided with Plex database errors and a hang.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime

from . import database as db
from . import events
from . import importers
from .logger import get_logger
from .plex_client import is_transient_plex_error
from .scanner import enqueue_many, enqueue_versions, rating_allowed

logger = get_logger(__name__)

DEFAULT_POLL_INTERVAL_S = 300
DEFAULT_FULL_SYNC_TIME = "03:30"
DEFAULT_PAGE_SIZE = 100
DEFAULT_PAGE_DELAY_MS = 1000
MAX_PAGE_SIZE = 100
# Overlap on the high-water mark: an item Plex stamps in the same second as the previous poll, or
# while that poll's pages were being read, is fetched again rather than missed.
HWM_OVERLAP_S = 120
# A section with no mark yet (first start after the upgrade) looks back this far; the daily full
# pass covers anything older.
FIRST_LOOKBACK_S = 86400
# How often the full pass asks Plex whether someone is playing something.
SESSION_CHECK_S = 30

HWM_KEY = "library_hwm:{}"
FULL_LAST_KEY = "library_full_sync_last"      # local date (YYYY-MM-DD) of the last finished full pass
FULL_CURSOR_KEY = "library_full_sync_cursor"  # JSON {"date", "section", "start"} of an interrupted one


async def _int_setting(key: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(await db.get_setting(key, str(default)))))
    except ValueError:
        return default


async def poll_interval_s() -> int:
    """Seconds between incremental passes (``library_poll_interval_s``, 60..3600)."""
    return await _int_setting("library_poll_interval_s", DEFAULT_POLL_INTERVAL_S, 60, 3600)


async def page_size() -> int:
    return await _int_setting("plex_page_size", DEFAULT_PAGE_SIZE, 10, MAX_PAGE_SIZE)


async def page_delay_s() -> float:
    return await _int_setting("plex_page_delay_ms", DEFAULT_PAGE_DELAY_MS, 0, 60000) / 1000.0


async def full_sync_due(now: datetime | None = None) -> bool:
    """True once today's full pass time has passed and today's pass has not finished."""
    now = now or datetime.now()
    raw = await db.get_setting("library_full_sync_time", DEFAULT_FULL_SYNC_TIME)
    try:
        hh, mm = (int(x) for x in raw.split(":"))
    except ValueError:
        hh, mm = 3, 30
    if (now.hour, now.minute) < (hh, mm):
        return False
    return await db.get_setting(FULL_LAST_KEY, "") != now.date().isoformat()


async def _pages(client, section, since: int | None, size: int, delay: float, start: int = 0):
    """Yield (start, items) pages of a section until Plex returns a short page."""
    while True:
        items = await client.get_library_page(
            section.section_id, section.section_type, section.title, start, size, since=since
        )
        yield start, items
        if len(items) < size:
            return
        start += size
        if delay:
            await asyncio.sleep(delay)


async def incremental_pass(client) -> int:
    """Queue items updated since each section's mark; return how many items Plex reported."""
    sections = await client.get_library_sections()
    excluded = set(json.loads(await db.get_setting("excluded_library_ids", "[]")))
    scan_ratings = set(json.loads(await db.get_setting("scan_ratings", "[]")))
    size, delay = await page_size(), await page_delay_s()
    seen = 0
    for section in sections:
        if section.section_id in excluded:
            continue
        started = int(time.time())
        mark = await db.get_setting(HWM_KEY.format(section.section_id), "")
        since = int(mark) - HWM_OVERLAP_S if mark else started - FIRST_LOOKBACK_S
        try:
            async for _start, items in _pages(client, section, since, size, delay):
                seen += len(items)
                await process_items(items, scan_ratings)
        except Exception as exc:
            if is_transient_plex_error(exc):
                raise  # Plex is down even after backoff: the other sections would fail too
            # One section's bad data must not hold up the others; its mark stays, so the next
            # poll asks again from the same point.
            logger.warning("Library section %s failed (%s); trying again next pass", section.title, exc)
            continue
        # Only after every page went through: a failure leaves the mark where it was.
        await db.set_setting(HWM_KEY.format(section.section_id), str(started))
    return seen


async def full_pass(client, sessions_active=None) -> bool:
    """Run (or resume) today's paced full pass; return True when it finished.

    *sessions_active* is an async callable; while it is true the pass stops and keeps its place in
    FULL_CURSOR_KEY, to resume on a later tick (incremental passes keep running meanwhile).
    """
    today = datetime.now().date().isoformat()
    sections = await client.get_library_sections()
    excluded = set(json.loads(await db.get_setting("excluded_library_ids", "[]")))
    scan_ratings = set(json.loads(await db.get_setting("scan_ratings", "[]")))
    size, delay = await page_size(), await page_delay_s()

    cursor = {}
    try:
        cursor = json.loads(await db.get_setting(FULL_CURSOR_KEY, "") or "{}")
    except ValueError:
        pass
    if cursor.get("date") != today:
        cursor = {"date": today, "section": "", "start": 0}
        logger.info("Full library pass started (%d per page, %.1f s apart)", size, delay)

    order = [s for s in sections if s.section_id not in excluded]
    ids = [s.section_id for s in order]
    first = ids.index(cursor["section"]) if cursor["section"] in ids else 0
    last_check = 0.0
    for section in order[first:]:
        start = cursor["start"] if section.section_id == cursor["section"] else 0
        try:
            async for page_start, items in _pages(client, section, None, size, delay, start=start):
                await process_items(items, scan_ratings)
                cursor.update(section=section.section_id, start=page_start + size)
                await db.set_setting(FULL_CURSOR_KEY, json.dumps(cursor))
                if sessions_active is not None and time.monotonic() - last_check >= SESSION_CHECK_S:
                    last_check = time.monotonic()
                    if await sessions_active():
                        logger.info("Full library pass paused while Plex is playing (at %s, item %d)",
                                    section.title, page_start + size)
                        return False
        except Exception as exc:
            if is_transient_plex_error(exc):
                raise  # resumes from the cursor on a later tick
            # Bad data in one section: go on with the next; tomorrow's pass tries it again.
            logger.warning("Full library pass: section %s failed (%s); going on with the next",
                           section.title, exc)
    await db.set_setting(FULL_LAST_KEY, today)
    await db.set_setting(FULL_CURSOR_KEY, "")
    logger.info("Full library pass finished")
    return True


async def process_items(items, scan_ratings) -> None:
    """Record a batch of Plex items: queue new titles and new versions, keep versions and parts current.

    Looks titles up in chunks, never per item (#162).
    """
    candidates = [i for i in items if i.file_path and rating_allowed(i.content_rating, scan_ratings)]
    if not candidates and not items:
        return
    known = await db.get_scan_jobs_by_guids([i.plex_guid for i in candidates])
    fresh = [i for i in candidates if i.plex_guid not in known]
    await db.upsert_scan_jobs_batch([
        {
            "plex_guid": i.plex_guid, "title": i.title, "file_path": i.file_path,
            "rating_key": i.rating_key, "library_id": i.library_id,
            "library_title": i.library_title, "content_rating": i.content_rating,
            "media_type": i.media_type, "year": i.year, "show_guid": i.show_guid,
            "part_files": json.dumps(i.part_files), "duration_ms": i.duration_ms,
            "versions": item_versions_payload(i),
        }
        for i in fresh
    ])
    existing_items = [i for i in candidates if i.plex_guid in known]
    sync_res = await db.sync_title_versions_batch([
        {
            "plex_guid": i.plex_guid,
            "rating_key": i.rating_key,
            "title": i.title,
            "versions": item_versions_payload(i),
        }
        for i in existing_items
    ])
    # Map direct-play part ids -> (rating_key, version_id) across every version (#184, #233).
    versions_map = await db.get_title_versions_for_guids([i.plex_guid for i in items if i.file_path])
    part_pairs: list[tuple[int, str, int]] = []
    for it in items:
        if not it.file_path:
            continue
        vlist = versions_map.get(it.plex_guid, [])
        by_mid = {v["plex_media_id"]: v["id"] for v in vlist if v["plex_media_id"]}
        by_path = {v["file_path"]: v["id"] for v in vlist if v["file_path"]}
        fallback_vid = vlist[0]["id"] if vlist else 0
        for ver in getattr(it, "versions", []) or []:
            vid = by_mid.get(str(ver.plex_media_id)) or by_path.get(ver.file_path) or fallback_vid
            for pid in ver.part_ids:
                part_pairs.append((pid, it.rating_key, vid))
        if not getattr(it, "versions", None):
            for pid in it.part_ids:
                part_pairs.append((pid, it.rating_key, fallback_vid))
    await db.replace_title_parts(part_pairs)

    fresh_by_guid = {i.plex_guid: i for i in fresh}
    existing_by_guid = {i.plex_guid: i for i in existing_items}
    to_queue_vids: list[int] = []
    to_queue_guids: list[str] = []

    for item in fresh:
        vlist = versions_map.get(item.plex_guid, [])
        if vlist:
            for v in vlist:
                if await import_sidecar(item, version_id=v["id"], file_path=v["file_path"]):
                    continue
                to_queue_vids.append(v["id"])
                logger.info("New version queued for scan: %s (%s)", item.title, v.get("resolution") or v["file_path"])
        else:
            if await import_sidecar(item):
                continue
            to_queue_guids.append(item.plex_guid)
            logger.info("New item queued for scan: %s", item.title)

    for nv in sync_res.get("inserted", []):
        parent = existing_by_guid.get(nv["plex_guid"]) or fresh_by_guid.get(nv["plex_guid"])
        if parent is None:
            continue
        if await import_sidecar(parent, version_id=nv["id"], file_path=nv["file_path"]):
            continue
        to_queue_vids.append(nv["id"])
        logger.info("Added version queued for scan: %s (%s)", parent.title, nv.get("resolution") or nv["file_path"])

    if to_queue_vids:
        await enqueue_versions(to_queue_vids)
    if to_queue_guids:
        await enqueue_many(to_queue_guids)


async def import_sidecar(item, version_id: int | None = None, file_path: str | None = None) -> bool:
    """Import a skip file sitting next to the media, if there is one.

    Returns True when segments were imported, meaning the version needs no ML scan.
    File I/O is small (a few KB of text) and runs once per newly discovered version,
    so it is read inline rather than through a thread.
    """
    try:
        sidecar = importers.find_sidecar(file_path or item.file_path)
        if sidecar is None:
            return False

        segments, source = importers.parse_file(sidecar)
        count = await db.insert_segments_bulk(
            item.plex_guid, item.title, segments, source, version_id=version_id
        )
        events.publish("segments_changed", guid=item.plex_guid)
        await db.update_scan_job_status(item.plex_guid, "completed", progress=100, version_id=version_id)
        logger.info(
            "Imported %d segment(s) for '%s' from %s — skipping ML scan",
            count, item.title, sidecar.name,
        )
        return count > 0
    except Exception as exc:
        # A malformed sidecar must not stop the title being scanned normally.
        logger.warning("Could not import sidecar for '%s': %s", item.title, exc)
        return False


def item_versions_payload(item) -> list[dict]:
    """Build version dicts from a Plex MediaItem (supporting multi-version items and simple fakes)."""
    versions = getattr(item, "versions", None)
    if versions:
        return [
            {
                "plex_media_id": str(v.plex_media_id),
                "media_index": idx,
                "resolution": v.resolution or "",
                "file_path": v.file_path,
                "part_files": json.dumps(v.part_files or [v.file_path]),
                "part_ids": json.dumps(v.part_ids or []),
                "file_size": int(v.file_size or 0),
                "duration_ms": int(v.duration_ms or 0),
            }
            for idx, v in enumerate(versions)
            if v.file_path
        ]
    return [
        {
            "plex_media_id": "",
            "media_index": 0,
            "resolution": "",
            "file_path": item.file_path,
            "part_files": json.dumps(getattr(item, "part_files", None) or [item.file_path]),
            "part_ids": json.dumps(getattr(item, "part_ids", None) or []),
            "file_size": 0,
            "duration_ms": int(getattr(item, "duration_ms", 0) or 0),
        }
    ]
