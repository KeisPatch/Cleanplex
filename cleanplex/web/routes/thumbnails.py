"""Segment thumbnails: served from disk, rebuilt from the video when the file is gone."""

import asyncio
import re
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ... import database as db
from ... import frame_extractor, scanner
from ...logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/thumbnails", tags=["thumbnails"])

# segment_id -> thumbnail path, for the process lifetime. A rebuild replaces the entry.
_thumbnail_path_cache: dict[int, str] = {}

# Thumbnails are immutable: cache them in the browser for 1 year.
_THUMB_CACHE_HEADER = "public, max-age=31536000, immutable"

# Rebuilding runs ffmpeg once per thumbnail; a Browse page can ask for dozens at once, so at most
# two run together. A segment whose rebuild failed (file moved, unreadable) is not retried for a
# while, so every page load does not start ffmpeg again for it.
_REBUILD_SLOTS = asyncio.Semaphore(2)
_RETRY_AFTER_S = 600
_failed_at: dict[int, float] = {}


async def rebuild_thumbnail(segment_id: int) -> str | None:
    """Extract the segment's thumbnail frame again into scanner.THUMBNAILS_DIR; the new path or None.

    Thumbnails were once written under $HOME, which the Docker image sets to /tmp, so recreating
    the container lost them while the rows kept their paths. The frame is taken at thumbnail_ms
    (the scan's peak frame) or the segment's middle when that was never recorded.
    """
    failed = _failed_at.get(segment_id)
    if failed and time.monotonic() - failed < _RETRY_AFTER_S:
        return None
    src = await db.get_thumbnail_source(segment_id)
    if not src or not src.get("file_path"):
        _failed_at[segment_id] = time.monotonic()
        return None
    at = src["thumbnail_ms"] if src.get("thumbnail_ms") is not None else (src["start_ms"] + src["end_ms"]) // 2
    async with _REBUILD_SLOTS:
        path, local_ms, _ = await frame_extractor.resolve_window(src["file_path"], src.get("part_files"), at, at + 1)
        jpeg = await frame_extractor.extract_frame(path, local_ms)
    if not jpeg:
        logger.info("Thumbnail of segment %d could not be rebuilt from %s", segment_id, src["file_path"])
        _failed_at[segment_id] = time.monotonic()
        return None
    safe_guid = re.sub(r"[^A-Za-z0-9]", "_", src["plex_guid"])
    out = scanner.THUMBNAILS_DIR / f"{safe_guid}_{segment_id}_{at}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(out.write_bytes, jpeg)
    await db.set_segment_thumbnail_path(segment_id, str(out))
    _failed_at.pop(segment_id, None)
    logger.info("Rebuilt missing thumbnail of segment %d at %d ms", segment_id, at)
    return str(out)


@router.get("/{segment_id}")
async def get_thumbnail(segment_id: int):
    """Serve a segment's thumbnail JPEG, rebuilding it from the video if the file is missing."""
    if segment_id in _thumbnail_path_cache:
        thumb_path = _thumbnail_path_cache[segment_id]
    else:
        seg = await db.get_segment_by_id(segment_id)
        if not seg:
            raise HTTPException(status_code=404, detail="Segment not found")
        thumb_path = seg.get("thumbnail_path") or ""
        if thumb_path:
            _thumbnail_path_cache[segment_id] = thumb_path

    if not thumb_path:
        raise HTTPException(status_code=404, detail="Thumbnail not available")
    if not await asyncio.to_thread(Path(thumb_path).is_file):
        rebuilt = await rebuild_thumbnail(segment_id)
        if not rebuilt:
            raise HTTPException(status_code=404, detail="Thumbnail not available")
        thumb_path = _thumbnail_path_cache[segment_id] = rebuilt

    return FileResponse(
        thumb_path,
        media_type="image/jpeg",
        headers={"Cache-Control": _THUMB_CACHE_HEADER},
    )
