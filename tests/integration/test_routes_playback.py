"""Players that filter for themselves (calyx): a viewer's filters for a title, and the pass that exempts them."""

from __future__ import annotations

import pytest

from cleanplex import database as db
from cleanplex import stream_proxy as sp
from cleanplex.stream_proxy import Policy, static_ranges

pytestmark = pytest.mark.usefixtures("setup_db")


async def _title() -> int:
    await db.upsert_scan_job(plex_guid="g", title="Die Hard", file_path="/m/dh.mkv", rating_key="25370",
                             library_id="1", library_title="Movies")
    vid = (await db.get_title_versions("g"))[0]["id"]
    await db.insert_segment("g", "Die Hard", 2_049_000, 2_049_600, category="language", severity="medium",
                            action="mute", source="import", labels="damn", version_id=vid)
    await db.insert_segment("g", "Die Hard", 2_049_800, 2_050_200, category="language", severity="medium",
                            action="mute", source="import", labels="hell", version_id=vid)
    await db.insert_segment("g", "Die Hard", 3_000_000, 3_010_000, category="nudity", severity="high",
                            action="skip", version_id=vid)
    return vid


async def test_filters_follow_the_viewers_levels_with_the_proxys_buffers(http_client):
    await _title()
    await db.upsert_user_category_pref("alice", "language", 2)
    await db.upsert_user_category_pref("alice", "nudity", 1)

    body = (await http_client.get("/api/playback/25370/filters", params={"username": "alice"})).json()

    assert body["enabled"] is True
    # Imported mutes get MUTE_PAD_MS each side and words under 0.6 s apart become one silence.
    assert body["mutes"] == [{"start_ms": 2_048_500, "end_ms": 2_050_700, "category": "language"}]
    # high nudity (rank 4) + level 1 > 4: skipped, widened 3 s each side.
    assert body["skips"] == [{"start_ms": 2_997_000, "end_ms": 3_013_000, "category": "nudity"}]
    assert body["words"] == ["damn", "hell"]
    assert body["pass"] == ""


async def test_a_low_level_leaves_the_language_alone(http_client):
    await _title()
    await db.upsert_user_category_pref("bob", "language", 1)  # medium (3) + 1 is not above 4
    await db.upsert_user_category_pref("bob", "nudity", 0)

    body = (await http_client.get("/api/playback/25370/filters", params={"username": "bob"})).json()

    assert body["mutes"] == [] and body["skips"] == [] and body["words"] == []


async def test_filtering_switched_off_returns_nothing(http_client):
    await _title()
    await db.upsert_user_filter("carol", False)

    body = (await http_client.get("/api/playback/25370/filters", params={"username": "carol"})).json()

    assert body["enabled"] is False and body["mutes"] == [] and body["skips"] == []


async def test_media_index_picks_that_versions_segments(http_client):
    vid = await _title()
    await db.upsert_user_category_pref("alice", "language", 4)

    body = (await http_client.get("/api/playback/25370/filters",
                                  params={"username": "alice", "media_index": 0})).json()

    assert body["version_id"] in (0, vid)
    assert len(body["mutes"]) == 1


async def test_rating_key_must_be_numeric(http_client):
    resp = await http_client.get("/api/playback/abc/filters", params={"username": "alice"})
    assert resp.status_code == 422


async def test_username_is_required(http_client):
    resp = await http_client.get("/api/playback/25370/filters")
    assert resp.status_code == 422


# ── The pass ──────────────────────────────────────────────────────────────────

def _policy(username: str) -> Policy:
    async def resolve(_token):
        return username

    return Policy(ranges_for=static_ranges([(1_000, 2_000)]), resolve_user=resolve)


async def test_a_listed_product_with_a_valid_pass_gets_the_plain_stream():
    await db.set_setting("enforcement_exempt_products", "calyx")
    token = await sp.issue_pass("phone-1", "alice")

    decision = await sp.decide(_policy("alice"), "25370", "phone-1", "", "tok", "calyx", pass_token=token)

    assert decision.inject is False and "filters this stream itself" in decision.reason
    assert sp.is_exempt_client("phone-1")


async def test_the_pass_is_bound_to_the_client_and_the_viewer():
    await db.set_setting("enforcement_exempt_products", "calyx")
    token = await sp.issue_pass("phone-1", "alice")

    other_client = await sp.decide(_policy("alice"), "25370", "phone-2", "", "tok", "calyx", pass_token=token)
    other_viewer = await sp.decide(_policy("bob"), "25370", "phone-1", "", "tok", "calyx", pass_token=token)

    assert other_client.inject is True and other_viewer.inject is True


async def test_a_pass_does_nothing_for_a_product_not_listed():
    token = await sp.issue_pass("phone-1", "alice")  # enforcement_exempt_products is blank by default

    decision = await sp.decide(_policy("alice"), "25370", "phone-1", "", "tok", "calyx", pass_token=token)

    assert decision.inject is True


async def test_an_expired_or_forged_pass_is_refused():
    await db.set_setting("enforcement_exempt_products", "calyx")
    expired = await sp.issue_pass("phone-1", "alice", ttl_s=-10)

    assert not await sp.valid_pass(expired, "phone-1", "alice")
    assert not await sp.valid_pass("9999999999.deadbeef", "phone-1", "alice")
    assert not await sp.valid_pass("", "phone-1", "alice")


async def test_the_route_issues_a_pass_for_a_client(http_client):
    await _title()
    await db.set_setting("enforcement_exempt_products", "calyx")

    body = (await http_client.get("/api/playback/25370/filters",
                                  params={"username": "alice", "client_id": "phone-1"})).json()

    assert await sp.valid_pass(body["pass"], "phone-1", "alice")
    # Known to the backstop even when the stream never passes the proxy (LAN, Plex's own port).
    assert sp.is_exempt_client("phone-1")


async def test_settings_never_return_the_pass_key(http_client):
    await sp.issue_pass("phone-1", "alice")

    body = (await http_client.get("/api/settings")).json()

    assert "enforcement_exempt_secret" not in body


async def test_enforcement_route_sets_the_exempt_products(http_client):
    resp = await http_client.post("/api/enforcement", json={"exempt_products": " calyx "})

    assert resp.json()["exempt_products"] == "calyx"
    assert await sp.exempt_product("Calyx")


# ── Subtitle tracks ───────────────────────────────────────────────────────────

async def test_subtitle_track_comes_back_as_webvtt(http_client, monkeypatch):
    await _title()
    seen = {}

    async def fake_extract(path, index):
        seen["args"] = (path, index)
        return "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHello\n"

    monkeypatch.setattr("cleanplex.subtitle_scanner.extract_track_as_webvtt", fake_extract)
    resp = await http_client.get("/api/playback/25370/subtitles", params={"stream_index": 5})

    assert resp.status_code == 200 and resp.text.startswith("WEBVTT")
    assert resp.headers["content-type"].startswith("text/vtt")
    assert seen["args"] == ("/m/dh.mkv", 5)


async def test_subtitle_track_404_for_unknown_title_or_picture_track(http_client, monkeypatch):
    assert (await http_client.get("/api/playback/999/subtitles", params={"stream_index": 5})).status_code == 404
    await _title()

    async def none(path, index):
        return None

    monkeypatch.setattr("cleanplex.subtitle_scanner.extract_track_as_webvtt", none)
    assert (await http_client.get("/api/playback/25370/subtitles", params={"stream_index": 9})).status_code == 404


async def test_extract_track_returns_none_for_a_missing_file():
    from cleanplex import subtitle_scanner

    assert await subtitle_scanner.extract_track_as_webvtt("/no/such/file.mkv", 3) is None
