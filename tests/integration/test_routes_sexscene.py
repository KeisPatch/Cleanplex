"""Routes for the sex-scene detector: status, review queue, thumbnails, thresholds and runs."""

from __future__ import annotations

from cleanplex import database as db
from cleanplex.sexscene import detector, settings


async def _pending(tmp_path, monkeypatch, with_thumb=True):
    monkeypatch.setenv("CLEANPLEX_DATA", str(tmp_path))
    await db.upsert_scan_job(plex_guid="g", title="Film", file_path="/m/g.mkv", rating_key="1",
                             library_id="l", library_title="L")
    vid = (await db.get_title_versions("g"))[0]["id"]
    thumbs = []
    if with_thumb:
        folder = detector.thumbnails_dir() / str(vid)
        folder.mkdir(parents=True)
        (folder / "0_0.jpg").write_bytes(b"\xff\xd8jpeg")
        thumbs = [str(folder / "0_0.jpg")]
    ids, _ = await db.replace_sexscene_segments("g", "Film", [{
        "start_ms": 0, "end_ms": 9000, "confidence": 0.5, "severity": "medium", "label": "sex",
        "labels": "sex", "state": "pending_review", "action": "skip", "reason": "no meaningful dialogue",
        "signals": {"visual": 0.5}, "thumbs": thumbs}], version_id=vid)
    return ids[0]


async def test_status_reports_flag_and_backlog(http_client, monkeypatch, tmp_path):
    monkeypatch.delenv(settings.FLAG_ENV, raising=False)
    await _pending(tmp_path, monkeypatch)
    r = await http_client.get("/api/sexscene/status")
    assert r.status_code == 200
    assert r.json()["enabled"] is False and r.json()["pending"] == 1


async def test_review_list_and_approve(http_client, monkeypatch, tmp_path):
    sid = await _pending(tmp_path, monkeypatch)
    r = await http_client.get("/api/sexscene/review")
    item = r.json()["items"][0]
    assert item["id"] == sid and item["thumbnails"] == [f"/api/sexscene/thumbs/{sid}/0"]
    assert (await http_client.post(f"/api/sexscene/review/{sid}", json={"approve": True})).status_code == 200
    assert (await http_client.get("/api/sexscene/review")).json()["total"] == 0
    assert (await http_client.get("/api/sexscene/review?state=approved")).json()["total"] == 1


async def test_review_errors(http_client):
    assert (await http_client.get("/api/sexscene/review?state=nope")).status_code == 422
    assert (await http_client.post("/api/sexscene/review/999", json={"approve": True})).status_code == 404
    assert (await http_client.post("/api/sexscene/review/1", json={})).status_code == 422


async def test_thumbnail_is_served_and_unknown_index_is_404(http_client, monkeypatch, tmp_path):
    sid = await _pending(tmp_path, monkeypatch)
    r = await http_client.get(f"/api/sexscene/thumbs/{sid}/0")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert (await http_client.get(f"/api/sexscene/thumbs/{sid}/5")).status_code == 404
    assert (await http_client.get("/api/sexscene/thumbs/999/0")).status_code == 404


async def test_thumbnail_outside_the_detector_folder_is_refused(http_client, monkeypatch, tmp_path):
    sid = await _pending(tmp_path, monkeypatch, with_thumb=False)
    outside = tmp_path / "secret.jpg"
    outside.write_bytes(b"x")
    async with db.get_connection() as conn:  # test-only: plant a bad path in the meta row
        await conn.execute("UPDATE sexscene_segments SET thumbs = ? WHERE segment_id = ?", (f'["{outside.as_posix()}"]', sid))
        await conn.commit()
    assert (await http_client.get(f"/api/sexscene/thumbs/{sid}/0")).status_code == 404


async def test_thresholds_round_trip_and_validation(http_client):
    r = await http_client.get("/api/sexscene/settings")
    assert r.json()["thresholds"]["high"] == settings.DEFAULT_THRESHOLDS["high"]
    r = await http_client.put("/api/sexscene/settings", json={"thresholds": {"low": {"auto": 0.8, "review": 0.4}}})
    assert r.json()["thresholds"]["low"] == {"auto": 0.8, "review": 0.4}
    assert (await http_client.put("/api/sexscene/settings", json={"thresholds": 3})).status_code == 422


async def test_run_needs_the_flag_unless_dry_and_a_known_title(http_client, monkeypatch, tmp_path):
    monkeypatch.delenv(settings.FLAG_ENV, raising=False)
    assert (await http_client.post("/api/sexscene/run", json={"plex_guid": "g"})).status_code == 409
    assert (await http_client.post("/api/sexscene/run", json={"plex_guid": "nope", "dry_run": True})).status_code == 404
    await _pending(tmp_path, monkeypatch, with_thumb=False)
    calls = []

    async def fake_run(guid, vid, dry_run=False):
        calls.append((guid, dry_run))

    monkeypatch.setattr(detector, "run_title", fake_run)
    r = await http_client.post("/api/sexscene/run", json={"plex_guid": "g", "dry_run": True})
    assert r.status_code == 202
    import asyncio
    await asyncio.sleep(0)
    assert calls == [("g", True)]
