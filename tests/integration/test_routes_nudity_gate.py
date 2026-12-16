"""Routes for the nudity gate: sweep (dry run and real), undo, and re-sweep on a settings change."""

from __future__ import annotations

import json

from cleanplex import database as db, nudity_gate


async def _kids_title():
    await db.upsert_scan_job(plex_guid="k", title="Puppy Chase", file_path="/m/k.mkv", rating_key="1",
                             library_id="l", library_title="L", content_rating="G", year=2016)
    return await db.insert_segment("k", "Puppy Chase", 0, 5000, labels="FEMALE_BREAST_EXPOSED", severity="high")


async def _fp(sid):
    return (await db.get_segment_by_id(sid))["false_positive"]


async def test_sweep_defaults_to_a_dry_run(http_client):
    sid = await _kids_title()
    r = await http_client.post("/api/settings/nudity-gate/sweep")
    assert r.status_code == 200
    body = r.json()
    assert body["dry_run"] is True and body["segments_changed"] == 1
    assert body["samples"][0]["title"] == "Puppy Chase"
    assert await _fp(sid) == 0


async def test_real_sweep_then_undo(http_client):
    sid = await _kids_title()
    r = await http_client.post("/api/settings/nudity-gate/sweep", json={"dry_run": False})
    assert r.json()["segments_changed"] == 1 and await _fp(sid) == db.FP_RATING
    seg = next(s for s in (await http_client.get("/api/titles/k/segments?include_false_positives=true")).json()["segments"] if s["id"] == sid)
    assert seg["excluded_reason"] == "rating" and seg["false_positive"] is False
    assert (await http_client.post("/api/settings/nudity-gate/undo")).json() == {"restored": 1}
    assert await _fp(sid) == 0


async def test_saving_a_new_ratings_list_re_sweeps(http_client):
    sid = await _kids_title()
    await http_client.post("/api/settings/nudity-gate/sweep", json={"dry_run": False})
    r = await http_client.put("/api/settings", json={nudity_gate.EXCLUDED_KEY: json.dumps(["PG"])})
    assert r.status_code == 200
    assert await _fp(sid) == 0  # G no longer excluded


async def test_sweep_rejects_a_bad_body(http_client):
    assert (await http_client.post("/api/settings/nudity-gate/sweep", json={"dry_run": "maybe"})).status_code == 422
