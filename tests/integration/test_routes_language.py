"""Routes for word-level language filtering: title status and the review list."""

from __future__ import annotations

from cleanplex import database as db
from cleanplex import subtitle_scanner as ss


async def _title_with_unplaced_line():
    await db.upsert_scan_job(plex_guid="g", title="Die Hard", file_path="/m/dh.mkv", rating_key="25370",
                             library_id="1", library_title="Movies")
    vid = (await db.get_title_versions("g"))[0]["id"]
    hits = ss.find_hits([{"start_ms": 2_049_000, "end_ms": 2_052_000, "text": "Yippee ki-yay, motherfucker."}],
                        ss.build_pattern(ss.DEFAULT_WORDLIST), ss.DEFAULT_WORDLIST)
    await db.replace_subtitle_segments("g", "Die Hard", hits, version_id=vid)
    await db.update_scan_job_status("g", "done")
    await db.set_subtitle_scan_state("g", vid, "Die Hard", "/m/dh.mkv", ss.STATUS_SCANNED, "embedded")
    line = (await db.get_line_segments(vid))[0]
    await db.mark_segment_unresolved(line["id"])
    return line["id"]


async def test_status_turns_available_once_the_review_list_places_the_word(http_client):
    sid = await _title_with_unplaced_line()
    resp = await http_client.get("/api/language/filtering-status", params={"rating_keys": "25370,1"})
    assert resp.json() == {"status": {"25370": False, "1": False}}

    review = (await http_client.get("/api/language/review")).json()
    assert review["total"] == 1 and review["lines"][0]["id"] == sid

    placed = await http_client.post(f"/api/language/review/{sid}/place", json={"start_ms": 2_050_100, "end_ms": 2_050_950})
    assert placed.status_code == 200
    resp = await http_client.get("/api/language/filtering-status", params={"rating_keys": "25370"})
    assert resp.json() == {"status": {"25370": True}}


async def test_placing_an_unknown_line_is_404(http_client):
    resp = await http_client.post("/api/language/review/999/place", json={"start_ms": 0, "end_ms": 500})
    assert resp.status_code == 404


async def test_placing_with_end_before_start_is_422(http_client):
    resp = await http_client.post("/api/language/review/1/place", json={"start_ms": 900, "end_ms": 500})
    assert resp.status_code == 422


async def test_status_needs_rating_keys(http_client):
    assert (await http_client.get("/api/language/filtering-status")).status_code == 422


async def test_retry_puts_lines_back_for_word_timing(http_client):
    await _title_with_unplaced_line()
    resp = await http_client.post("/api/language/review/retry", json={})
    assert resp.json() == {"queued": 1}
    assert await db.count_unresolved_lines() == 0
