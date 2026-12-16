"""HTTP routes for players that filter for themselves (calyx): a viewer's filters for one title."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse

from ... import database as db
from ... import stream_proxy, subtitle_scanner

router = APIRouter(prefix="/api/playback", tags=["playback"])


@router.get("/{rating_key}/filters")
async def get_viewer_filters(
    rating_key: str,
    username: str = Query(..., min_length=1, max_length=200),
    media_index: int | None = Query(None, ge=0, le=50),
    client_id: str = Query("", max_length=200),
):
    """Return the ranges to skip and mute for *username* on this title, as the stream proxy would edit them.

    Shape: {enabled, version_id, skips: [{start_ms, end_ms, category}], mutes: [...], words: [...], pass}.
    With *client_id*, ``pass`` lets that client's stream through the front door unedited (it filters
    itself) when its product is in ``enforcement_exempt_products``; otherwise ``pass`` is "".
    """
    if not rating_key.isdigit():
        raise HTTPException(status_code=422, detail="rating_key must be a Plex ratingKey")
    out = await stream_proxy.viewer_filters(rating_key, username, media_index)
    out["pass"] = await stream_proxy.issue_pass(client_id, username) if client_id else ""
    # A player on the LAN reaches Plex on its own port, past the proxy, so the proxy never sees the
    # pass: the backstop and live skipping must already know this client filters itself.
    if client_id and await stream_proxy.exempt_products_configured():
        stream_proxy.note_exempt(client_id)
    return out


@router.get("/{rating_key}/subtitles")
async def get_subtitle_track(
    rating_key: str,
    stream_index: int = Query(..., ge=0, le=500),
    media_index: int | None = Query(None, ge=0, le=50),
):
    """Return one text subtitle track inside the title's file as WebVTT (Plex answers 501 for these).

    *stream_index* is Plex's stream ``index`` (the ffmpeg stream number). 404 for an unknown title, a
    multi-part file, or a stream that is not a text subtitle; the first request for a track reads the
    whole file and can take a minute, later ones come from the cache.
    """
    if not rating_key.isdigit():
        raise HTTPException(status_code=422, detail="rating_key must be a Plex ratingKey")
    version_id = await stream_proxy.db_media_version_lookup(rating_key, media_index) if media_index is not None else None
    path = await db.get_file_for_rating_key(rating_key, version_id)
    if not path:
        raise HTTPException(status_code=404, detail="No single file known for this title")
    text = await subtitle_scanner.extract_track_as_webvtt(path, stream_index)
    if text is None:
        raise HTTPException(status_code=404, detail="Not a text subtitle track in this file")
    return PlainTextResponse(text, media_type="text/vtt")
