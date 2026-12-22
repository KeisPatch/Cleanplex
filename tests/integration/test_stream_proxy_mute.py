"""Muted audio in edited streams: language is silenced in the delivered segment, the picture keeps playing."""

from __future__ import annotations

import array
import json
import gzip
import math
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from cleanplex import database as db
from cleanplex import frontdoor, stream_mute
from cleanplex import stream_proxy as sp
from cleanplex.stream_proxy import Policy, create_proxy_app, edit_playlist, static_ranges

FFMPEG = shutil.which(stream_mute._FFMPEG_BIN) and shutil.which(stream_mute._FFPROBE_BIN)
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="ffmpeg/ffprobe not installed")

SESSION = "mute123"
BASE = f"/video/:/transcode/universal/session/{SESSION}/base"
VARIANT = "\n".join(
    ["#EXTM3U", "#EXT-X-TARGETDURATION:5", "#EXT-X-MEDIA-SEQUENCE:0"]
    + [line for i in range(6) for line in ("#EXTINF:5, nodesc", f"{i:05d}.ts")]
    + ["#EXT-X-ENDLIST"]
) + "\n"


def _names(text: str) -> list[str]:
    return [line for line in text.splitlines() if ".ts" in line]


def _static(ranges):
    async def provider(_rk, _user, _vid=None):
        return ranges
    return provider


# ── Playlist marking ──────────────────────────────────────────────────────────

def test_a_segment_carrying_a_mute_is_kept_and_renamed_with_its_silence_window():
    edit = edit_playlist(VARIANT, [], mutes=[(7_000, 9_000)])

    assert _names(edit.text) == ["00000.ts", "00001-hayaa.ts", "00002.ts", "00003.ts", "00004.ts", "00005.ts"]
    assert edit.removed == [] and edit.spans == []
    assert edit.muted == {1: [(2.0, 4.0)]}
    assert edit.muted_at == {1: 5_000}
    assert "#EXT-X-DISCONTINUITY" not in edit.text


def test_a_mute_across_a_boundary_silences_both_segments_up_to_their_edges():
    edit = edit_playlist(VARIANT, [], mutes=[(8_000, 12_000)])

    assert edit.muted == {1: [(3.0, 5.0)], 2: [(0.0, 2.0)]}


def test_a_segment_that_is_cut_is_removed_even_if_it_also_carries_a_mute():
    edit = edit_playlist(VARIANT, [(5_000, 9_000)], mutes=[(6_000, 7_000), (21_000, 22_000)])

    assert edit.removed == [1]
    assert edit.muted == {4: [(1.0, 2.0)]}
    assert "00001" not in edit.text


def test_in_copy_mode_the_window_end_allows_for_an_early_segment_start():
    keyframes = list(range(0, 31_000, 1_000))
    edit = edit_playlist(VARIANT, [], keyframes=keyframes, mutes=[(6_000, 7_000)])

    assert edit.muted[1] == [(1.0, 3.5)]   # 7 s + 1.5 s tolerance, from a 5 s nominal start


def test_the_rename_keeps_a_query_string():
    playlist = "#EXTM3U\n#EXTINF:5, nodesc\n00000.ts?X-Plex-Token=t\n#EXT-X-ENDLIST\n"
    assert "00000-hayaa.ts?X-Plex-Token=t" in edit_playlist(playlist, [], mutes=[(1_000, 2_000)]).text


def test_without_mutes_the_playlist_is_unchanged_by_this_feature():
    assert edit_playlist(VARIANT, []).text == VARIANT


# ── Decision ──────────────────────────────────────────────────────────────────

async def test_mutes_alone_make_the_stream_edited():
    decision = await sp.decide(Policy(ranges_for=static_ranges([]), mutes_for=_static([(1, 2)])), "42", "c", "", "")
    assert decision.inject and decision.mutes == [(1, 2)] and decision.ranges == []


async def test_no_cuts_and_no_mutes_leave_the_stream_alone():
    decision = await sp.decide(Policy(ranges_for=static_ranges([]), mutes_for=_static([])), "42", "c", "", "")
    assert not decision.inject


# ── Which segments are muted, by mode ─────────────────────────────────────────

async def _title_with_language_and_nudity():
    await db.upsert_scan_jobs_batch([{
        "plex_guid": "g", "title": "T", "file_path": "/m.mkv", "rating_key": "42", "library_id": "1",
        "library_title": "Movies",
        "versions": [{"plex_media_id": "m", "resolution": "1080", "file_path": "/m.mkv", "duration_ms": 9_000_000}],
    }])
    (version,) = await db.get_title_versions("g")
    await db.insert_segments_bulk("g", "T", [
        {"start_ms": 2_049_234, "end_ms": 2_052_578, "category": "language", "severity": "high", "action": "mute"},
        {"start_ms": 3_000_000, "end_ms": 3_010_000, "category": "nudity", "severity": "high", "action": "skip"},
    ], source="subtitles", version_id=version["id"])
    await db.upsert_user_category_pref("viewer", "language", 1, "")
    await db.upsert_user_category_pref("viewer", "nudity", 1, "")
    return version["id"]


async def test_in_mute_mode_language_is_silenced_and_nudity_is_still_cut(setup_db):
    vid = await _title_with_language_and_nudity()
    await db.set_setting("enforcement_mute_mode", "mute")

    mutes = await sp.eligible_mutes()("42", "viewer", vid)
    cuts = await sp.eligible_ranges()("42", "viewer", vid)

    assert mutes == [(2_049_234 - sp.MUTE_PAD_MS, 2_052_578 + sp.MUTE_PAD_MS)]
    assert cuts == [(2_997_000, 3_013_000)]


async def test_mute_is_the_default_mode(setup_db):
    vid = await _title_with_language_and_nudity()
    assert await sp.eligible_mutes()("42", "viewer", vid)


@pytest.mark.parametrize("mode, muted, cut_count", [("cut", 0, 2), ("leave", 0, 1)])
async def test_other_modes_cut_or_leave_language(setup_db, mode, muted, cut_count):
    vid = await _title_with_language_and_nudity()
    await db.set_setting("enforcement_mute_mode", mode)

    assert len(await sp.eligible_mutes()("42", "viewer", vid)) == muted
    assert len(await sp.eligible_ranges()("42", "viewer", vid)) == cut_count


async def test_a_viewer_below_the_lines_severity_gets_no_mute(setup_db):
    vid = await _title_with_language_and_nudity()
    await db.upsert_user_category_pref("viewer", "language", 0, "")
    assert await sp.eligible_mutes()("42", "viewer", vid) == []


# ── Serving a muted segment ───────────────────────────────────────────────────

@pytest.fixture(scope="module")
def real_segment(tmp_path_factory) -> bytes:
    """A 5 s MPEG-TS segment like Plex's: H.264 video, AAC tone, timestamps from 5 s."""
    if not FFMPEG:
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("seg") / "seg.ts"
    subprocess.run([
        stream_mute._FFMPEG_BIN, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "5", "-c:v", "libx264", "-g", "48",
        "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-output_ts_offset", "5", "-f", "mpegts", str(out),
    ], check=True)
    return out.read_bytes()


class FakePlex:
    def __init__(self, segment: bytes = b"\x47" * 188):
        self.segment = segment
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        path = request.url.path
        if path == f"{BASE}/index.m3u8":
            return httpx.Response(200, text=VARIANT, headers={"content-type": "application/vnd.apple.mpegurl"})
        if path.endswith(".ts"):
            return httpx.Response(200, content=self.segment, headers={"content-type": "video/MP2T"})
        return httpx.Response(200, text="#EXTM3U\n", headers={"content-type": "application/vnd.apple.mpegurl"})


async def _proxy(plex: FakePlex, mutes=((7_000, 9_000),)):
    policy = Policy(ranges_for=static_ranges([]), mutes_for=_static(list(mutes)))
    app = create_proxy_app("http://plex.test", policy, token="T", transport=httpx.MockTransport(plex))
    return app


async def _started(app):
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy")
    await client.get("/video/:/transcode/universal/start.m3u8", params={
        "path": "/library/metadata/42", "session": SESSION, "protocol": "hls"})
    playlist = await client.get(f"{BASE}/index.m3u8")
    return client, playlist


def _loudness(ts: bytes, tmp: Path) -> list[float]:
    """dB per half second of the segment's audio."""
    path = tmp / "probe.ts"
    path.write_bytes(ts)
    raw = subprocess.run([stream_mute._FFMPEG_BIN, "-v", "error", "-i", str(path), "-map", "0:a", "-ac", "1",
                          "-ar", "8000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    samples = array.array("h", raw)
    out = []
    for i in range(0, len(samples), 4000):
        chunk = samples[i:i + 4000]
        rms = math.sqrt(sum(x * x for x in chunk) / max(1, len(chunk))) / 32768
        out.append(20 * math.log10(max(rms, 1e-9)))
    return out


def _video_md5(ts: bytes, tmp: Path, name: str) -> str:
    path = tmp / name
    path.write_bytes(ts)
    return subprocess.run([stream_mute._FFMPEG_BIN, "-v", "error", "-i", str(path), "-map", "0:v", "-c", "copy",
                           "-f", "md5", "-"], capture_output=True, text=True, check=True).stdout.strip()


@needs_ffmpeg
async def test_the_muted_segment_has_silent_audio_in_the_window_and_the_same_video(real_segment, tmp_path):
    app = await _proxy(FakePlex(real_segment))
    async with app.router.lifespan_context(app):
        client, playlist = await _started(app)
        assert "00001-hayaa.ts" in playlist.text
        resp = await client.get(f"{BASE}/00001-hayaa.ts", params={"X-Plex-Token": "T"})
        await client.aclose()

    assert resp.status_code == 200 and resp.headers["content-type"] == "video/mp2t"
    assert _video_md5(resp.content, tmp_path, "a.ts") == _video_md5(real_segment, tmp_path, "b.ts")
    db_by_half_second = _loudness(resp.content, tmp_path)
    assert all(level < -90 for level in db_by_half_second[5:8])          # 2.5-4.0 s: inside (2.0, 4.0)
    assert all(level > -40 for level in db_by_half_second[0:3])          # 0-1.5 s: untouched
    assert db_by_half_second[9] > -40                                     # 4.5-5 s: untouched


async def test_the_unmuted_original_of_a_muted_segment_is_refused():
    plex = FakePlex()
    app = await _proxy(plex)
    async with app.router.lifespan_context(app):
        client, _ = await _started(app)
        direct = await client.get(f"{BASE}/00001.ts")
        via_nginx = await client.get("/_proxy/segment", headers={"x-original-uri": f"{BASE}/00001.ts?X-Plex-Token=T"})
        other = await client.get("/_proxy/segment", headers={"x-original-uri": f"{BASE}/00002.ts"})
        await client.aclose()

    assert direct.status_code == 403 and via_nginx.status_code == 403
    assert other.status_code == 204


@needs_ffmpeg
async def test_a_not_ready_placeholder_is_fetched_again_until_the_real_segment_arrives(real_segment, tmp_path):
    placeholder = b"\x47" + b"\xff" * 187
    plex = FakePlex(placeholder)
    calls = {"n": 0}
    real_call = plex.__call__

    def ready_on_third_try(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("00001.ts"):
            calls["n"] += 1
            plex.segment = placeholder if calls["n"] < 3 else real_segment
        return real_call(request)

    app = create_proxy_app("http://plex.test", Policy(ranges_for=static_ranges([]), mutes_for=_static([(7_000, 9_000)])),
                           token="T", transport=httpx.MockTransport(ready_on_third_try))
    with patch.object(sp, "_PLACEHOLDER_WAIT_S", 0):
        async with app.router.lifespan_context(app):
            client, _ = await _started(app)
            resp = await client.get(f"{BASE}/00001-hayaa.ts")
            await client.aclose()

    assert calls["n"] == 3
    assert resp.status_code == 200
    assert all(level < -90 for level in _loudness(resp.content, tmp_path)[5:8])


@needs_ffmpeg
async def test_a_player_asking_for_gzip_still_gets_a_muted_segment(real_segment, tmp_path):
    """Plex for Android (OkHttp) sends Accept-Encoding: gzip; ffmpeg must still get plain TS."""
    plex = FakePlex(real_segment)

    def gzips_when_asked(request: httpx.Request) -> httpx.Response:
        resp = plex(request)
        if request.url.path.endswith(".ts") and "gzip" in request.headers.get("accept-encoding", ""):
            return httpx.Response(200, content=gzip.compress(real_segment),
                                  headers={"content-type": "video/MP2T", "content-encoding": "gzip"})
        return resp

    app = create_proxy_app("http://plex.test", Policy(ranges_for=static_ranges([]), mutes_for=_static([(7_000, 9_000)])),
                           token="T", transport=httpx.MockTransport(gzips_when_asked))
    async with app.router.lifespan_context(app):
        client, _ = await _started(app)
        resp = await client.get(f"{BASE}/00001-hayaa.ts", headers={"accept-encoding": "gzip"})
        await client.aclose()

    assert resp.status_code == 200
    segment_requests = [r for r in plex.seen if r.url.path.endswith("00001.ts")]
    assert segment_requests and all(r.headers["accept-encoding"] == "identity" for r in segment_requests)
    assert all(level < -90 for level in _loudness(resp.content, tmp_path)[5:8])


async def test_a_placeholder_that_never_fills_is_passed_on_unchanged():
    placeholder = b"\x47" + b"\xff" * 187
    plex = FakePlex(placeholder)
    app = await _proxy(plex)
    mute = AsyncMock()
    with patch.object(sp, "_PLACEHOLDER_WAIT_S", 0), patch.object(stream_mute, "mute_segment", mute):
        async with app.router.lifespan_context(app):
            client, _ = await _started(app)
            resp = await client.get(f"{BASE}/00001-hayaa.ts")
            await client.aclose()

    assert resp.status_code == 200 and resp.content == placeholder
    assert sum(r.url.path.endswith("00001.ts") for r in plex.seen) == sp._PLACEHOLDER_RETRIES + 1
    mute.assert_not_called()


async def test_a_failed_mute_fails_closed_and_never_serves_the_original():
    app = await _proxy(FakePlex(b"\x47" * 188 * 10))
    async with app.router.lifespan_context(app):
        client, _ = await _started(app)
        with patch.object(stream_mute, "mute_segment", AsyncMock(side_effect=stream_mute.MuteError("bad"))):
            resp = await client.get(f"{BASE}/00001-hayaa.ts")
        await client.aclose()

    assert resp.status_code == 503
    assert b"\x47" * 188 not in resp.content


async def test_a_segment_without_a_mute_cannot_be_asked_for_as_muted():
    app = await _proxy(FakePlex())
    async with app.router.lifespan_context(app):
        client, _ = await _started(app)
        resp = await client.get(f"{BASE}/00003-hayaa.ts")
        unknown = await client.get("/video/:/transcode/universal/session/nope/base/00001-hayaa.ts")
        await client.aclose()

    assert resp.status_code == 404 and unknown.status_code == 404


async def test_mutes_survive_a_restart_through_the_store(setup_db):
    store = sp.SessionStore()
    app = create_proxy_app("http://plex.test", Policy(ranges_for=static_ranges([]), mutes_for=_static([(7_000, 9_000)])),
                           token="T", transport=httpx.MockTransport(FakePlex()), session_store=store)
    async with app.router.lifespan_context(app):
        client, _ = await _started(app)
        await client.aclose()

    stored = await db.get_proxy_session(SESSION)
    assert stored["mutes"] == [(7_000, 9_000)]
    assert stored["muted"] == {"windows": {"1": [[2.0, 4.0]]}, "at": {"1": 5000}}

    fresh = create_proxy_app("http://plex.test", Policy(ranges_for=static_ranges([])), token="T",
                             transport=httpx.MockTransport(FakePlex()), session_store=store)
    async with fresh.router.lifespan_context(fresh):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fresh), base_url="http://proxy") as client:
            resp = await client.get("/_proxy/segment", headers={"x-original-uri": f"{BASE}/00001.ts"})
    assert resp.status_code == 403


async def test_serving_a_muted_segment_records_the_mute_once(setup_db):
    vid = await _title_with_language_and_nudity()
    sess = sp._Session("42", 0, username="viewer", client_id="pixel", client_title="Pixel", version_id=vid,
                       mutes=[(2_048_734, 2_053_078)], muted={204: [(9.0, 10.0)], 205: [(0.0, 3.1)]},
                       muted_at={204: 2_040_000, 205: 2_050_000})

    assert await sp.record_mutes_played(sess, 204) == 1
    assert await sp.record_mutes_played(sess, 205) == 0      # same line, carried over the boundary
    (event,) = (await db.get_skip_events(10, 0, None, None))
    assert event["action"] == "mute" and event["category"] == "language" and event["success"]


async def test_a_muted_segment_that_carries_no_line_records_nothing(setup_db):
    vid = await _title_with_language_and_nudity()
    sess = sp._Session("42", 0, username="viewer", version_id=vid, mutes=[(2_048_734, 2_053_078)],
                       muted={10: [(0.0, 1.0)]}, muted_at={10: 50_000})
    assert await sp.record_mutes_played(sess, 10) == 0


# ── The audio rewrite itself ──────────────────────────────────────────────────

def _make(tmp: Path, audio: list[str], name="in.ts") -> Path:
    path = tmp / name
    args = [stream_mute._FFMPEG_BIN, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24"]
    if audio:
        args += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
    args += ["-t", "3", "-c:v", "libx264", *audio, "-f", "mpegts", str(path)]
    subprocess.run(args, check=True)
    return path


@needs_ffmpeg
async def test_ac3_audio_is_written_back_as_ac3(tmp_path):
    src = _make(tmp_path, ["-c:a", "ac3", "-b:a", "384k"])
    dst = tmp_path / "out.ts"
    await stream_mute.mute_segment(src, dst, [(1.0, 2.0)])
    codecs = json.loads(subprocess.run([stream_mute._FFPROBE_BIN, "-v", "error", "-of", "json", "-show_entries",
                                        "stream=codec_name", str(dst)], capture_output=True, text=True).stdout)
    assert [s["codec_name"] for s in codecs["streams"]] == ["h264", "ac3"]
    levels = _loudness(dst.read_bytes(), tmp_path)
    assert levels[3] < -90 and levels[0] > -40   # 1.5-2.0 s inside the window; AC3 frames blur its first edge


@needs_ffmpeg
async def test_a_segment_without_audio_is_copied(tmp_path):
    src = _make(tmp_path, [])
    dst = tmp_path / "out.ts"
    await stream_mute.mute_segment(src, dst, [(0.0, 1.0)])
    assert dst.read_bytes() == src.read_bytes()


async def test_an_audio_codec_that_cannot_be_written_back_is_refused(tmp_path):
    with patch.object(stream_mute, "probe", AsyncMock(return_value={
            "start": 0.0, "audio": [{"index": 1, "codec": "truehd", "rate": None, "channels": None, "bit_rate": None}]})):
        with pytest.raises(stream_mute.MuteError, match="truehd"):
            await stream_mute.mute_segment(tmp_path / "a.ts", tmp_path / "b.ts", [(0.0, 1.0)])


@needs_ffmpeg
async def test_the_rewritten_segment_keeps_the_stream_and_program_ids(tmp_path):
    src = tmp_path / "pids.ts"
    subprocess.run([
        stream_mute._FFMPEG_BIN, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=24",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "2", "-c:v", "libx264", "-c:a", "aac",
        "-streamid", "0:0x1e1", "-streamid", "1:0x1e2", "-mpegts_service_id", "7", "-mpegts_pmt_start_pid", "0x40",
        "-f", "mpegts", str(src)], check=True)
    dst = tmp_path / "out.ts"
    await stream_mute.mute_segment(src, dst, [(0.5, 1.0)])

    before, after = await stream_mute.probe(src), await stream_mute.probe(dst)
    assert after["pids"] == before["pids"] == [0x1E1, 0x1E2]
    assert after["program"] == before["program"] == {"id": 7, "pmt_pid": 0x40}


def test_the_volume_filter_uses_the_kept_timestamps():
    assert stream_mute.volume_filter([(1.0, 2.5), (4.0, 5.0)], 100.0) == (
        "volume=enable='between(t,101.000,102.500)+between(t,104.000,105.000)':volume=0")


def test_nginx_sends_muted_segments_to_the_python_proxy():
    conf = frontdoor.render_nginx_conf(Path("/c.pem"), Path("/k.pem"))
    assert r"base/\d+-hayaa\.ts$ { proxy_pass http://cleanplex_proxy; }" in conf


# ── Direct play is taken away only where there is something to silence ───────

async def test_a_title_with_only_a_language_line_refuses_direct_play_and_its_raw_file():
    async def lookup(part_id):
        return "42" if part_id == 7 else None

    plex = FakePlex()
    policy = Policy(ranges_for=static_ranges([]), mutes_for=_static([(7_000, 9_000)]))
    app = create_proxy_app("http://plex.test", policy, token="T", transport=httpx.MockTransport(plex), part_lookup=lookup)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            await client.get("/video/:/transcode/universal/decision", params={
                "path": "/library/metadata/42", "session": SESSION, "directPlay": "1", "directStream": "1"})
            forced = plex.seen[-1].url.params["directPlay"]
            raw = await client.get("/library/parts/7/1/file.mkv")
            nginx = await client.get("/_proxy/authorize", headers={"x-original-uri": "/library/parts/7/1/file.mkv"})
    assert forced == "0"
    assert raw.status_code == 403 and nginx.status_code == 403


async def test_a_title_with_nothing_to_filter_keeps_direct_play():
    plex = FakePlex()
    policy = Policy(ranges_for=static_ranges([]), mutes_for=_static([]))
    app = create_proxy_app("http://plex.test", policy, token="T", transport=httpx.MockTransport(plex))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            await client.get("/video/:/transcode/universal/decision", params={
                "path": "/library/metadata/42", "session": SESSION, "directPlay": "1", "directStream": "1"})
    assert plex.seen[-1].url.params["directPlay"] == "1"


# ── Muted sessions get MPEG-TS segments, whatever container the player asked for ──

ANDROID_EXTRA = (
    "add-transcode-target(type=videoProfile&context=all&protocol=hls&container=mkv&videoCodec=h264,hevc"
    "&audioCodec=flac,aac,pcm,mp3,ac3,dca,eac3&subtitleCodec=ass,srt)"
    "+add-limitation(scope=videoTranscodeTarget&scopeName=hevc&scopeType=videoCodec&context=all"
    "&protocol=hls&type=upperBound&name=video.width&value=7680)"
    "+add-transcode-target(type=videoProfile&context=all&protocol=dash&container=mp4&videoCodec=h264&audioCodec=aac)"
)


def test_an_hls_matroska_target_becomes_mpegts_with_muteable_audio():
    out = sp.mpegts_profile_extra(ANDROID_EXTRA)
    assert "protocol=hls&container=mpegts&videoCodec=h264,hevc&audioCodec=aac,mp3,ac3,eac3&subtitleCodec=ass,srt" in out
    assert "container=mkv" not in out
    assert "protocol=dash&container=mp4" in out
    assert "add-limitation(scope=videoTranscodeTarget&scopeName=hevc" in out


def test_a_target_with_no_muteable_audio_falls_back_to_aac():
    out = sp.mpegts_profile_extra("add-transcode-target(type=videoProfile&protocol=hls&container=mkv&audioCodec=dca,truehd)")
    assert out == "add-transcode-target(type=videoProfile&protocol=hls&container=mpegts&audioCodec=aac)"


async def test_a_muted_title_asks_plex_for_mpegts_segments_in_the_query_and_the_header():
    plex = FakePlex()
    app = await _proxy(plex)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            await client.get("/video/:/transcode/universal/decision", params={
                "path": "/library/metadata/42", "session": SESSION, "protocol": "hls",
                "X-Plex-Client-Profile-Extra": ANDROID_EXTRA})
            by_query = plex.seen[-1].url.params["X-Plex-Client-Profile-Extra"]
            await client.get("/video/:/transcode/universal/start.m3u8", params={
                "path": "/library/metadata/42", "session": SESSION, "protocol": "hls"},
                headers={"X-Plex-Client-Profile-Extra": ANDROID_EXTRA})
            by_header = plex.seen[-1].headers.get_list("x-plex-client-profile-extra")
    assert "container=mpegts" in by_query and "container=mkv" not in by_query
    assert len(by_header) == 1 and "container=mpegts" in by_header[0]


async def test_a_title_with_cuts_only_keeps_the_players_container():
    plex = FakePlex()
    policy = Policy(ranges_for=static_ranges([(5_000, 9_000)]), mutes_for=_static([]))
    app = create_proxy_app("http://plex.test", policy, token="T", transport=httpx.MockTransport(plex))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            await client.get("/video/:/transcode/universal/decision", params={
                "path": "/library/metadata/42", "session": SESSION, "protocol": "hls",
                "X-Plex-Client-Profile-Extra": ANDROID_EXTRA})
    assert plex.seen[-1].url.params["X-Plex-Client-Profile-Extra"] == ANDROID_EXTRA


async def _write_out(src, dst, windows, **kwargs):
    dst.write_bytes(src.read_bytes())


async def test_a_muted_segment_is_placed_by_its_audio_and_muted_on_the_word():
    """Copied segments start on keyframes seconds from their nominal time: the measured start wins."""
    app = await _proxy(FakePlex(b"\x47" * 188 * 10))
    mute = AsyncMock(side_effect=_write_out)
    locate = AsyncMock(return_value=6.5)  # the segment's audio really starts at film time 6.5 s
    with patch.object(sp, "_source_audio", AsyncMock(return_value=("/m/film.mkv", 0))), \
            patch.object(stream_mute, "locate", locate), patch.object(stream_mute, "mute_segment", mute):
        async with app.router.lifespan_context(app):
            client, _ = await _started(app)
            resp = await client.get(f"{BASE}/00001-hayaa.ts")
            await client.aclose()

    assert resp.status_code == 200
    assert locate.await_args.args[1:4] == ("/m/film.mkv", 0, 5.0)
    windows = mute.await_args.args[2]
    assert windows == [(0.5, 2.5)]
    assert mute.await_args.kwargs == {"from_audio": True}


async def test_a_segment_measured_to_hold_no_muted_word_is_served_unchanged():
    """The nominal windows also send the segment beside the word here. With no window left ffmpeg got an
    empty expression, the player a 503, and playback stopped there for good."""
    segment = b"\x47" * 188 * 10
    app = await _proxy(FakePlex(segment))
    with patch.object(sp, "_source_audio", AsyncMock(return_value=("/m/film.mkv", 0))), \
            patch.object(stream_mute, "locate", AsyncMock(return_value=9.2)), \
            patch.object(stream_mute, "mute_segment", AsyncMock(side_effect=stream_mute.MuteError("empty"))) as mute:
        async with app.router.lifespan_context(app):
            client, _ = await _started(app)
            resp = await client.get(f"{BASE}/00001-hayaa.ts")
            await client.aclose()

    assert resp.status_code == 200 and resp.content == segment
    mute.assert_not_awaited()


async def test_without_a_match_the_cautious_nominal_windows_are_kept():
    app = await _proxy(FakePlex(b"\x47" * 188 * 10))
    mute = AsyncMock(side_effect=_write_out)
    with patch.object(sp, "_source_audio", AsyncMock(return_value=("/m/film.mkv", 0))), \
            patch.object(stream_mute, "locate", AsyncMock(return_value=None)), \
            patch.object(stream_mute, "mute_segment", mute):
        async with app.router.lifespan_context(app):
            client, _ = await _started(app)
            await client.get(f"{BASE}/00001-hayaa.ts")
            await client.aclose()

    assert mute.await_args.args[2] == [(2.0, 4.0)]
    assert mute.await_args.kwargs == {"from_audio": False}


async def test_a_word_placed_by_word_timing_is_muted_without_extra_padding(setup_db):
    vid = await _title_with_language_and_nudity()
    async with db.get_connection() as conn:
        await conn.execute("UPDATE segments SET precision='word' WHERE category='language'")
        await conn.commit()
    assert await sp.eligible_mutes()("42", "viewer", vid) == [(2_049_234, 2_052_578)]


async def test_a_language_line_not_placed_on_a_word_is_not_muted(setup_db):
    vid = await _title_with_language_and_nudity()
    async with db.get_connection() as conn:
        await conn.execute("UPDATE segments SET precision='line' WHERE category='language'")
        await conn.commit()
    assert await sp.eligible_mutes()("42", "viewer", vid) == []


@needs_ffmpeg
async def test_locate_finds_a_reencoded_segments_film_time(tmp_path):
    """A 2 s AAC segment cut from 11.3 s of a 30 s source is placed within a few milliseconds."""
    source, segment = tmp_path / "film.mkv", tmp_path / "seg.ts"
    subprocess.run([stream_mute._FFMPEG_BIN, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "anoisesrc=d=30:c=pink:r=48000:a=0.3", "-c:a", "flac", str(source)], check=True)
    subprocess.run([stream_mute._FFMPEG_BIN, "-v", "error", "-y", "-ss", "11.3", "-t", "2", "-i", str(source),
                    "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-f", "mpegts", str(segment)], check=True)

    found = await stream_mute.locate(segment, str(source), 0, nominal_s=10.0, search_s=12.0)

    assert found is not None and abs(found - 11.3) < 0.03


def test_a_run_of_swears_is_muted_as_one_silence():
    words = [(1000, 1400), (1700, 2300), (2500, 2900), (5000, 5400)]
    assert sp.join_mutes(words) == [(1000, 2900), (5000, 5400)]


async def test_close_words_a_viewer_mutes_reach_the_stream_as_one_range(setup_db):
    """Joining happens after the viewer's own filter, so only words they mute are joined."""
    await db.upsert_scan_jobs_batch([{
        "plex_guid": "g", "title": "T", "file_path": "/m.mkv", "rating_key": "42", "library_id": "1",
        "library_title": "Movies",
        "versions": [{"plex_media_id": "m", "resolution": "1080", "file_path": "/m.mkv", "duration_ms": 9_000_000}],
    }])
    (version,) = await db.get_title_versions("g")
    await db.insert_segments_bulk("g", "T", [
        {"start_ms": 1000, "end_ms": 1400, "category": "language", "severity": "high", "action": "mute"},
        {"start_ms": 1800, "end_ms": 2200, "category": "language", "severity": "high", "action": "mute"},
        {"start_ms": 9000, "end_ms": 9400, "category": "language", "severity": "high", "action": "mute"},
    ], source="subtitles", version_id=version["id"])
    async with db.get_connection() as conn:
        await conn.execute("UPDATE segments SET precision='word'")
        await conn.commit()
    await db.upsert_user_category_pref("viewer", "language", 1, "")
    assert await sp.eligible_mutes()("42", "viewer", version["id"]) == [(1000, 2200), (9000, 9400)]
