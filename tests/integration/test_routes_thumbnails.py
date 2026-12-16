"""Thumbnails: served from disk, rebuilt from the video when the file is gone (lost /tmp thumbnails)."""

from __future__ import annotations

import os
import subprocess
import sys
from unittest.mock import AsyncMock, patch

import pytest

from cleanplex import database as db, frame_extractor, scanner
from cleanplex.web.routes import thumbnails


@pytest.fixture(autouse=True)
def _fresh_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(scanner, "THUMBNAILS_DIR", tmp_path / "thumbs")
    thumbnails._thumbnail_path_cache.clear()
    thumbnails._failed_at.clear()


async def _segment(thumb: str, thumbnail_ms=2_156_000):
    await db.upsert_scan_job(plex_guid="imdb://tt14371860", title="Apartment 7A", file_path="/m/a7a.mkv",
                             rating_key="1", library_id="l", library_title="L")
    sid = await db.insert_segment("imdb://tt14371860", "Apartment 7A", 2_155_000, 2_170_000,
                                  thumbnail_path=thumb, labels="FEMALE_BREAST_COVERED")
    if thumbnail_ms is not None:
        async with db.get_connection() as conn:
            await conn.execute("UPDATE segments SET thumbnail_ms=? WHERE id=?", (thumbnail_ms, sid))
            await conn.commit()
    return sid


async def test_an_existing_thumbnail_is_served(http_client, tmp_path):
    f = tmp_path / "t.jpg"
    f.write_bytes(b"\xff\xd8jpeg")
    sid = await _segment(str(f))
    r = await http_client.get(f"/api/thumbnails/{sid}")
    assert r.status_code == 200 and r.content == b"\xff\xd8jpeg"


async def test_a_lost_thumbnail_is_rebuilt_at_its_peak_frame(http_client):
    sid = await _segment("/tmp/.cleanplex/thumbnails/gone.jpg")
    grab = AsyncMock(return_value=b"\xff\xd8rebuilt")
    with patch.object(frame_extractor, "extract_frame", grab):
        r = await http_client.get(f"/api/thumbnails/{sid}")
        again = await http_client.get(f"/api/thumbnails/{sid}")
    assert r.status_code == 200 and r.content == b"\xff\xd8rebuilt" and again.content == b"\xff\xd8rebuilt"
    grab.assert_awaited_once_with("/m/a7a.mkv", 2_156_000)
    new_path = (await db.get_segment_by_id(sid))["thumbnail_path"]
    assert new_path.startswith(str(scanner.THUMBNAILS_DIR)) and os.path.isfile(new_path)


async def test_without_a_peak_time_the_middle_is_used(http_client):
    sid = await _segment("/tmp/gone.jpg", thumbnail_ms=None)
    grab = AsyncMock(return_value=b"\xff\xd8mid")
    with patch.object(frame_extractor, "extract_frame", grab):
        assert (await http_client.get(f"/api/thumbnails/{sid}")).status_code == 200
    grab.assert_awaited_once_with("/m/a7a.mkv", 2_162_500)


async def test_a_failed_rebuild_is_not_retried_at_once(http_client):
    sid = await _segment("/tmp/gone.jpg")
    grab = AsyncMock(return_value=None)
    with patch.object(frame_extractor, "extract_frame", grab):
        assert (await http_client.get(f"/api/thumbnails/{sid}")).status_code == 404
        assert (await http_client.get(f"/api/thumbnails/{sid}")).status_code == 404
    assert grab.await_count == 1
    assert (await db.get_segment_by_id(sid))["thumbnail_path"] == "/tmp/gone.jpg"


async def test_unknown_segment_and_no_thumbnail_are_404(http_client):
    assert (await http_client.get("/api/thumbnails/999999")).status_code == 404
    sid = await _segment("")
    assert (await http_client.get(f"/api/thumbnails/{sid}")).status_code == 404
    assert (await http_client.get("/api/thumbnails/abc")).status_code == 422


async def test_thumbnail_source_and_path_helpers():
    assert await db.get_thumbnail_source(424242) is None
    assert await db.set_segment_thumbnail_path(424242, "/x.jpg") is False
    sid = await _segment("/tmp/a.jpg")
    src = await db.get_thumbnail_source(sid)
    assert (src["file_path"], src["thumbnail_ms"]) == ("/m/a7a.mkv", 2_156_000)
    assert await db.set_segment_thumbnail_path(sid, "/new.jpg") is True


def test_every_data_folder_follows_cleanplex_data(tmp_path):
    code = ("from cleanplex import scanner, hover_previews, segment_files, siglip_detector, word_align; "
            "from cleanplex.web.routes import segments as s; "
            "print('|'.join(map(str, [scanner.THUMBNAILS_DIR, scanner.MODELS_DIR, hover_previews.HOVER_DIR, "
            "segment_files.FEEDBACK_DIR, siglip_detector.SIGLIP_DIR, word_align.WHISPER_DIR, s._POSTERS_DIR, "
            "s.PREVIEWS_DIR])))")
    env = {**os.environ, "CLEANPLEX_DATA": str(tmp_path / "data"), "HOME": str(tmp_path / "home"),
           "USERPROFILE": str(tmp_path / "home")}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    dirs = out.strip().split("|")
    assert len(dirs) == 8 and all(d.startswith(str(tmp_path / "data")) for d in dirs), dirs
