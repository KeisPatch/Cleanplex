"""HTTP routes for the sex-scene detector: status, the review queue, thresholds and manual runs."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ... import database as db
from ... import events
from ...sexscene import audio, detector, dialogue, settings

router = APIRouter(prefix="/api/sexscene", tags=["sexscene"])

_STATES = ("pending_review", "active", "approved", "rejected")
_runs: set[asyncio.Task] = set()  # strong references: a bare create_task can be collected mid-run


class ReviewBody(BaseModel):
    approve: bool


class RunBody(BaseModel):
    plex_guid: str
    version_id: int | None = None
    dry_run: bool = False


def _item(row: dict) -> dict:
    return {
        "id": row["id"],
        "plex_guid": row["plex_guid"],
        "title": row["title"],
        "start_ms": row["start_ms"],
        "end_ms": row["end_ms"],
        "confidence": row["confidence"],
        "severity": row["severity"],
        "label": row["label"],
        "state": row["state"],
        "action": row["action"],
        "reason": row["reason"],
        "blank_pending": row["blank_pending"],
        "signals": row["signals"],
        "thumbnails": [f"/api/sexscene/thumbs/{row['id']}/{i}" for i in range(len(row["thumbs"]))],
    }


@router.get("/status")
async def status():
    """Return whether the detector is on, which optional parts are available, and the review backlog."""
    cfg = await asyncio.to_thread(settings.load_config)
    return {
        "enabled": settings.enabled(),
        "llm": dialogue.llm_available(),
        "audio": await asyncio.to_thread(audio.available, cfg),
        "pending": await db.count_sexscene_review("pending_review"),
    }


@router.get("/review")
async def review_list(
    state: str = Query("pending_review"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """Return sex-scene segments in a review state (default pending_review), with thumbnails and signals."""
    if state not in _STATES:
        raise HTTPException(422, f"state must be one of {', '.join(_STATES)}")
    rows = await db.get_sexscene_review(state, limit, offset)
    return {"total": await db.count_sexscene_review(state), "items": [_item(r) for r in rows]}


@router.post("/review/{segment_id}")
async def review(segment_id: int, body: ReviewBody):
    """Approve (the segment acts from now on) or reject (marked false positive) one sex-scene segment."""
    if not await db.review_sexscene_segment(segment_id, body.approve):
        raise HTTPException(404, "No sex-scene segment with that id")
    seg = await db.get_segment_by_id(segment_id)
    if seg:
        events.publish("segments_changed", guid=seg["plex_guid"])
    return {"ok": True}


@router.get("/thumbs/{segment_id}/{index}")
async def thumbnail(segment_id: int, index: int):
    """Serve one of a sex-scene segment's review thumbnails."""
    meta = (await db.get_sexscene_meta([segment_id])).get(segment_id)
    if not meta or not 0 <= index < len(meta["thumbs"]):
        raise HTTPException(404, "No such thumbnail")
    path = Path(meta["thumbs"][index]).resolve()
    root = detector.thumbnails_dir().resolve()
    # Paths come from the database, but only ever serve files inside the detector's own folder.
    if root not in path.parents or not path.is_file():
        raise HTTPException(404, "No such thumbnail")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@router.get("/settings")
async def get_settings():
    """Return the auto/review confidence thresholds per severity (sexual_assault: review only)."""
    return {"thresholds": await settings.get_thresholds()}


@router.put("/settings")
async def put_settings(body: dict):
    """Save thresholds ({thresholds: {severity: {auto, review}}}); invalid values fall back to defaults."""
    raw = body.get("thresholds")
    if not isinstance(raw, dict):
        raise HTTPException(422, "thresholds must be an object")
    return {"thresholds": await settings.set_thresholds(raw)}


@router.post("/run", status_code=202)
async def run(body: RunBody):
    """Start the detector on one title in the background. Writing needs SEXSCENE_DETECTOR=1; a dry run never writes."""
    if not body.dry_run and not settings.enabled():
        raise HTTPException(409, f"The detector is off ({settings.FLAG_ENV}=0); only a dry run is allowed")
    if not await db.get_title_versions(body.plex_guid):
        raise HTTPException(404, "Unknown title")
    task = asyncio.create_task(detector.run_title(body.plex_guid, body.version_id, dry_run=body.dry_run))
    _runs.add(task)
    task.add_done_callback(_runs.discard)
    return {"started": True, "dry_run": body.dry_run}
