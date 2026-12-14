"""HTTP routes for word-level language filtering: per-title status and the review list of unplaced lines."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from ... import database as db
from ... import events, plex_summary, word_align

router = APIRouter(prefix="/api/language", tags=["language"])


class PlaceWord(BaseModel):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self):
        if self.end_ms <= self.start_ms:
            raise ValueError("end_ms must be after start_ms")
        if self.end_ms - self.start_ms > 5000:
            raise ValueError("a word lasts under five seconds")
        return self


class RetryLines(BaseModel):
    ids: list[int] | None = None


@router.get("/filtering-status")
async def filtering_status(rating_keys: str = Query(..., min_length=1, description="Comma-separated Plex rating keys")):
    """Return {rating_key: true|false}: whether each title's filtering is available (all of it scanned, every
    language hit placed on its word). Show keys cover every episode Hayaa knows of."""
    keys = [k.strip() for k in rating_keys.split(",") if k.strip()][:200]
    if not keys:
        raise HTTPException(422, "rating_keys is empty")
    return {"status": await db.get_filtering_status(keys)}


@router.get("/review")
async def review_list(limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    """Return language lines word timing could not place, for a person to place or dismiss."""
    return {
        "total": await db.count_unresolved_lines(),
        "lines": await db.get_unresolved_lines(limit, offset),
        "word_timing": word_align.available(),
    }


@router.post("/review/{segment_id}/place")
async def place_word(segment_id: int, body: PlaceWord):
    """Set an unplaced line's word times by hand; it then mutes exactly that span."""
    if not await db.place_segment_manually(segment_id, body.start_ms, body.end_ms):
        raise HTTPException(404, "No unplaced language line with that id")
    seg = await db.get_segment_by_id(segment_id)
    if seg:
        events.publish("segments_changed", guid=seg["plex_guid"])
        plex_summary.refresh_soon(seg["plex_guid"])
    return {"ok": True}


@router.post("/review/retry")
async def retry_lines(body: RetryLines):
    """Send unresolved lines (all, or the given ids) back through word timing."""
    count = await db.retry_unresolved_lines(body.ids)
    word_align.schedule()
    return {"queued": count}
