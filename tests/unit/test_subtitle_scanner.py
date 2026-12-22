"""Unit tests for the subtitle-driven profanity scanner (issue #68)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from cleanplex import database as db
from cleanplex import filter_engine
from cleanplex import subtitle_scanner as ss
from cleanplex.importers._common import SEVERITY_RANK

SRT = """1
00:00:10,000 --> 00:00:12,000
Hello there, friend.

2
00:00:20,000 --> 00:00:21,500
What the hell was that, you bastard?

3
00:00:30,000 --> 00:00:31,000
A perfectly clean line.
"""


# ── Subtitle parsing ───────────────────────────────────────────────────────────

def test_parse_srt_returns_cues_with_times():
    cues = ss.parse_subtitles(SRT)

    assert len(cues) == 3
    assert cues[0]["start_ms"] == 10000
    assert cues[1]["end_ms"] == 21500
    assert "bastard" in cues[1]["text"]


def test_parse_webvtt_style_dots_are_accepted():
    cues = ss.parse_subtitles("00:00:05.250 --> 00:00:06.750\nA line.\n")

    assert cues[0]["start_ms"] == 5250
    assert cues[0]["end_ms"] == 6750


def test_parse_strips_markup_tags():
    cues = ss.parse_subtitles("00:00:01,000 --> 00:00:02,000\n<i>Italic</i> {\\an8}text\n")

    assert cues[0]["text"] == "Italic text"


def test_parse_joins_multi_line_cues():
    cues = ss.parse_subtitles("00:00:01,000 --> 00:00:02,000\nFirst line\nsecond line\n")

    assert cues[0]["text"] == "First line second line"


def test_parse_returns_empty_for_non_subtitle_text():
    assert ss.parse_subtitles("just some prose") == []


# ── Word matching ──────────────────────────────────────────────────────────────

def test_listed_word_produces_an_unpadded_line_for_word_timing():
    pattern = ss.build_pattern(["bastard"])
    hits = ss.find_hits(ss.parse_subtitles(SRT), pattern)

    assert len(hits) == 1
    assert hits[0]["start_ms"] == 20000
    assert hits[0]["end_ms"] == 21500
    assert hits[0]["precision"] == ss.PRECISION_LINE
    assert "bastard" in hits[0]["cue_text"].lower()
    assert hits[0]["action"] == "mute"
    assert hits[0]["category"] == "language"
    assert hits[0]["channel"] == "audio"


def test_suffixed_forms_are_matched():
    pattern = ss.build_pattern(["shit"])
    cues = ss.parse_subtitles("00:00:01,000 --> 00:00:02,000\nHe was shitting himself.\n")

    assert len(ss.find_hits(cues, pattern)) == 1


def test_substring_inside_an_innocuous_word_is_not_matched():
    """'ass' must not fire on 'classic' — word boundaries, not substrings."""
    pattern = ss.build_pattern(["ass"])
    cues = ss.parse_subtitles("00:00:01,000 --> 00:00:02,000\nA classic assembly of glasses.\n")

    assert ss.find_hits(cues, pattern) == []


def test_matching_is_case_insensitive():
    pattern = ss.build_pattern(["damn"])
    cues = ss.parse_subtitles("00:00:01,000 --> 00:00:02,000\nDAMN it all.\n")

    assert len(ss.find_hits(cues, pattern)) == 1


def test_empty_wordlist_matches_nothing():
    pattern = ss.build_pattern([])
    cues = ss.parse_subtitles(SRT)

    assert ss.find_hits(cues, pattern) == []


def test_clean_subtitles_produce_no_segments():
    pattern = ss.build_pattern(["bastard"])
    cues = ss.parse_subtitles("00:00:01,000 --> 00:00:02,000\nA perfectly clean line.\n")

    assert ss.find_hits(cues, pattern) == []


# ── Merging ────────────────────────────────────────────────────────────────────

def test_nearby_hits_stay_separate_lines_so_each_is_timed_on_its_own():
    pattern = ss.build_pattern(["damn", "hell"])
    text = (
        "00:00:10,000 --> 00:00:10,500\nDamn.\n\n"
        "00:00:11,000 --> 00:00:11,500\nHell.\n"
    )
    hits = ss.find_hits(ss.parse_subtitles(text), pattern)

    assert [(h["start_ms"], h["end_ms"], h["labels"]) for h in hits] == [
        (10000, 10500, "damn"), (11000, 11500, "hell")]


def test_distant_hits_stay_separate():
    pattern = ss.build_pattern(["damn"])
    text = (
        "00:00:10,000 --> 00:00:10,500\nDamn.\n\n"
        "00:01:00,000 --> 00:01:00,500\nDamn.\n"
    )

    assert len(ss.find_hits(ss.parse_subtitles(text), pattern)) == 2


# ── Wordlist configuration ─────────────────────────────────────────────────────

async def test_wordlist_defaults_when_unset(setup_db):
    assert await ss.load_wordlist() == ss.DEFAULT_WORDLIST


async def test_old_array_wordlist_still_loads_with_every_word_high(setup_db):
    await db.set_setting("profanity_wordlist", '["flibbertigibbet", "darn"]')

    assert await ss.load_wordlist() == {"flibbertigibbet": "high", "darn": "high"}


async def test_old_array_wordlist_mutes_at_every_level(setup_db, tmp_path):
    """An install that saved the old array format keeps its words muted at level 1."""
    await db.set_setting("profanity_wordlist", '["darn"]')
    media = tmp_path / "movie.mkv"
    media.write_text("x", encoding="utf-8")
    (tmp_path / "movie.srt").write_text(_cue("Well, darn."), encoding="utf-8")

    await ss.scan_title("guid-old", "Old", str(media))

    stored = await db.get_segments_for_guid("guid-old")
    assert [seg["severity"] for seg in stored] == ["high"]


async def test_object_wordlist_carries_each_words_severity(setup_db):
    await db.set_setting("profanity_wordlist", '{"Flibbertigibbet": "Low", "oh my word": "minimal"}')

    assert await ss.load_wordlist() == {"Flibbertigibbet": "low", "oh my word": "minimal"}


async def test_unknown_severity_in_the_wordlist_falls_back_to_high(setup_db):
    await db.set_setting("profanity_wordlist", '{"flibbertigibbet": "spicy"}')

    assert await ss.load_wordlist() == {"flibbertigibbet": "high"}


async def test_empty_wordlist_setting_uses_the_default(setup_db):
    await db.set_setting("profanity_wordlist", "{}")

    assert await ss.load_wordlist() == ss.DEFAULT_WORDLIST


async def test_invalid_wordlist_json_falls_back_to_default(setup_db):
    await db.set_setting("profanity_wordlist", "not json")

    assert await ss.load_wordlist() == ss.DEFAULT_WORDLIST


# ── scan_title ─────────────────────────────────────────────────────────────────

async def test_scan_title_stores_segments_from_a_sidecar(setup_db, tmp_path):
    media = tmp_path / "movie.mkv"
    media.write_text("x", encoding="utf-8")
    (tmp_path / "movie.srt").write_text(SRT, encoding="utf-8")

    count = await ss.scan_title("guid-sub", "Sub Movie", str(media))

    assert count == 1
    stored = await db.get_segments_for_guid("guid-sub")
    assert stored[0]["action"] == "mute"
    assert stored[0]["source"] == "subtitles"


async def test_scan_title_without_subtitles_is_a_clean_no_op(setup_db, tmp_path):
    media = tmp_path / "movie.mkv"
    media.write_text("x", encoding="utf-8")

    with patch.object(ss, "extract_embedded_subtitle", new=AsyncMock(return_value=None)):
        count = await ss.scan_title("guid-none", "No Subs", str(media))

    assert count == 0
    assert await db.get_segments_for_guid("guid-none") == []


async def test_scan_title_falls_back_to_the_embedded_track(setup_db, tmp_path):
    media = tmp_path / "movie.mkv"
    media.write_text("x", encoding="utf-8")

    with patch.object(ss, "extract_embedded_subtitle", new=AsyncMock(return_value=SRT)):
        count = await ss.scan_title("guid-embed", "Embedded", str(media))

    assert count == 1


# ── Severity tiers ─────────────────────────────────────────────────────────────

def _cue(text: str, start: str = "00:00:01,000", end: str = "00:00:02,000") -> str:
    return f"{start} --> {end}\n{text}\n"


def _default_hits(text: str) -> list[dict]:
    return ss.find_hits(ss.parse_subtitles(text), ss.build_pattern(ss.DEFAULT_WORDLIST), ss.DEFAULT_WORDLIST)


def _severity(line: str) -> str | None:
    hits = _default_hits(_cue(line))
    assert len(hits) <= 1
    return hits[0]["severity"] if hits else None


@pytest.mark.parametrize("line, expected", [
    ("What the fuck?", "high"),
    ("That's bullshit.", "high"),
    ("You son of a bitch.", "medium"),
    ("This is crap.", "medium"),
    ("Goddamn it.", "medium"),
    ("Damn it.", "low"),
    ("Go to hell.", "low"),
    ("Oh, shut up.", "minimal"),
    ("That's so stupid.", "minimal"),
    ("Oh my gosh.", "minimal"),
    ("A perfectly clean line.", None),
])
def test_default_words_get_their_tier(line, expected):
    assert _severity(line) == expected


def test_old_default_words_are_all_still_listed():
    old_defaults = {
        "arse", "arsehole", "ass", "asshole", "bastard", "bitch", "bollocks", "bullshit",
        "cock", "cunt", "damn", "dick", "dickhead", "dyke", "fag", "faggot", "fuck",
        "goddamn", "jackass", "jerkoff", "motherfucker", "nigga", "nigger", "piss", "prick",
        "pussy", "retard", "shit", "slut", "twat", "wanker", "whore",
    }
    assert old_defaults <= set(ss.DEFAULT_WORDLIST)
    assert set(ss.DEFAULT_WORDLIST.values()) <= set(SEVERITY_RANK)


def test_segment_takes_the_word_severity_from_the_wordlist():
    words = {"flibbertigibbet": "low"}
    hits = ss.find_hits(ss.parse_subtitles(_cue("You flibbertigibbet!")), ss.build_pattern(words), words)

    assert hits[0]["severity"] == "low"
    assert hits[0]["labels"] == "flibbertigibbet"


def test_cue_with_several_entries_takes_the_highest_severity():
    hits = _default_hits(_cue("Damn, that stupid shit."))

    assert len(hits) == 1
    assert hits[0]["severity"] == "high"
    assert set(hits[0]["labels"].split(",")) == {"damn", "stupid", "shit"}


def test_without_severities_every_hit_is_high():
    hits = ss.find_hits(ss.parse_subtitles(_cue("Darn it.")), ss.build_pattern(["darn"]))

    assert hits[0]["severity"] == "high"


def test_nearby_hits_of_different_severity_stay_separate():
    text = (
        _cue("Damn.", "00:00:10,000", "00:00:10,500") + "\n"
        + _cue("Fuck.", "00:00:11,000", "00:00:11,500")
    )
    hits = _default_hits(text)

    assert [(h["severity"], h["labels"]) for h in hits] == [("low", "damn"), ("high", "fuck")]


def _muted_at(line: str) -> set[int]:
    # As word_align leaves them: the same hits, placed on the word.
    hits = [{**h, "precision": ss.PRECISION_WORD} for h in _default_hits(_cue(line))]
    return {
        level for level in range(5)
        if any(filter_engine._is_filtered(h, {"language": {"level": level, "action": ""}}) for h in hits)
    }


# Light / Moderate / Strict / Family are levels 1 / 2 / 3 / 4.
@pytest.mark.parametrize("line, muted_at", [
    ("Fuck.", {1, 2, 3, 4}),
    ("You bastard.", {2, 3, 4}),
    ("Oh my God!", {2, 3, 4}),
    ("Damn.", {3, 4}),
    ("Shut up.", {4}),
    ("Hello there.", set()),
])
def test_each_tier_is_muted_from_its_level_up(line, muted_at):
    assert _muted_at(line) == muted_at


# ── Phrases and reverent use ──────────────────────────────────────────────────

@pytest.mark.parametrize("line", [
    "Oh my God!",
    "Oh   my\ngod, look at that.",
    "Jesus Christ!",
    "Jesus H Christ, what now?",
    "For Christ's sake, stop.",
    "For Christ\u2019s sake, stop.",
    "For Christ sake, stop.",
    "God-damn it.",
    "God damn it.",
    "Christ almighty.",
])
def test_lords_name_in_vain_is_muted_at_medium(line):
    assert _severity(line) == "medium"


@pytest.mark.parametrize("line", [
    "In Jesus Christ's name we pray.",
    "In Jesus Christ\u2019s name we pray.",
    "God is good.",
    "The Lord is my shepherd.",
    "Thank God.",
    "Jesus wept.",
    "Christ is risen.",
    "My God, my God, why hast thou forsaken me?",
])
def test_reverent_lines_are_not_muted(line):
    assert _default_hits(_cue(line)) == []


def test_phrase_matching_tolerates_whitespace_across_lines():
    cues = ss.parse_subtitles("00:00:01,000 --> 00:00:02,000\nOh my\ngod.\n")
    hits = ss.find_hits(cues, ss.build_pattern({"oh my god": "medium"}), {"oh my god": "medium"})

    assert len(hits) == 1
    assert hits[0]["labels"] == "oh my god"


def test_longer_phrase_wins_over_a_shorter_one_it_contains():
    words = {"jesus christ": "low", "jesus h christ": "medium"}
    hits = ss.find_hits(ss.parse_subtitles(_cue("Jesus H Christ!")), ss.build_pattern(words), words)

    assert hits[0]["severity"] == "medium"


@pytest.mark.parametrize("line", ["Hello there.", "Danger ahead!", "A shell of a man.", "Prickly pear."])
def test_innocent_words_that_start_with_a_listed_word_are_not_muted(line):
    assert _default_hits(_cue(line)) == []


@pytest.mark.parametrize("line", ["He was shitting himself.", "Crappy day.", "Fucking hell.", "Hells bells."])
def test_suffixed_and_doubled_forms_are_still_matched(line):
    assert _default_hits(_cue(line)) != []


# ── English-only sources (sidecars from Bazarr, embedded English text tracks) ─────────────────────

def _media(tmp_path, *sidecars: str):
    media = tmp_path / "Movie (2020).mkv"
    media.write_text("x", encoding="utf-8")
    for name in sidecars:
        (tmp_path / name).write_text(SRT, encoding="utf-8")
    return media


@pytest.mark.parametrize("name", [
    "Movie (2020).en.srt",
    "Movie (2020).eng.srt",
    "Movie (2020).english.srt",
    "Movie (2020).en.hi.srt",
    "Movie (2020).en.sdh.srt",
    "Movie (2020).en.cc.srt",
    "Movie (2020).srt",
    "Movie (2020).en.vtt",
    "Movie (2020).vtt",
    "MOVIE (2020).EN.SRT",
    "Movie (2020).ENG.SDH.srt",
])
def test_each_english_sidecar_name_is_found(tmp_path, name):
    media = _media(tmp_path, name)

    assert ss.find_sidecar_subtitle(str(media)).name == name


@pytest.mark.parametrize("name", [
    "Movie (2020).en.forced.srt",
    "Movie (2020).forced.en.srt",
    "Movie (2020).eng.forced.srt",
    "Movie (2020).fr.srt",
    "Movie (2020).es.sdh.srt",
    "Movie (2020).de.vtt",
    "Movie (2020).en.ass",
    "Other Movie.en.srt",
])
def test_forced_other_language_and_unrelated_sidecars_are_skipped(tmp_path, name):
    media = _media(tmp_path, name)

    assert ss.find_sidecar_subtitle(str(media)) is None


@pytest.mark.parametrize("present, expected", [
    (["Movie (2020).srt", "Movie (2020).eng.srt", "Movie (2020).en.sdh.srt", "Movie (2020).en.srt"],
     "Movie (2020).en.srt"),
    (["Movie (2020).srt", "Movie (2020).english.srt", "Movie (2020).en.hi.srt"], "Movie (2020).en.hi.srt"),
    (["Movie (2020).srt", "Movie (2020).eng.srt"], "Movie (2020).eng.srt"),
    (["Movie (2020).eng.sdh.srt", "Movie (2020).eng.srt"], "Movie (2020).eng.srt"),
    (["Movie (2020).en.vtt", "Movie (2020).en.srt"], "Movie (2020).en.srt"),
    (["Movie (2020).en.forced.srt", "Movie (2020).srt"], "Movie (2020).srt"),
    (["Movie (2020).fr.srt", "Movie (2020).en.sdh.srt"], "Movie (2020).en.sdh.srt"),
])
def test_best_sidecar_wins(tmp_path, present, expected):
    media = _media(tmp_path, *present)

    assert ss.find_sidecar_subtitle(str(media)).name == expected


class _Proc:
    def __init__(self, out: bytes, returncode: int = 0):
        self._out, self.returncode = out, returncode

    async def communicate(self):
        return self._out, b""


def _fake_ffmpeg(streams: list[dict], srt: str = SRT):
    """Stand-in for ffprobe/ffmpeg: ffprobe lists `streams`; ffmpeg returns `srt` and records the -map."""
    import json as _json

    calls: list[list[str]] = []

    async def create(*args, **kwargs):
        calls.append([str(a) for a in args])
        if "-show_entries" in args:
            return _Proc(_json.dumps({"streams": streams}).encode())
        return _Proc(srt.encode())

    return create, calls


def _mapped(calls) -> str | None:
    for c in calls:
        if "-map" in c:
            return c[c.index("-map") + 1]
    return None


async def test_embedded_uses_the_english_text_track(tmp_path):
    create, calls = _fake_ffmpeg([
        {"index": 2, "codec_name": "subrip", "tags": {"language": "fre"}},
        {"index": 3, "codec_name": "subrip", "tags": {"language": "eng"}},
    ])
    with patch.object(ss.asyncio, "create_subprocess_exec", new=create):
        text = await ss.extract_embedded_subtitle(str(tmp_path / "m.mkv"))

    assert text == SRT
    assert _mapped(calls) == "0:s:1"


async def test_embedded_never_falls_back_to_another_language(tmp_path):
    create, calls = _fake_ffmpeg([
        {"index": 2, "codec_name": "subrip", "tags": {"language": "spa"}},
        {"index": 3, "codec_name": "ass", "tags": {"language": "fre"}},
        {"index": 4, "codec_name": "subrip", "tags": {}},
    ])
    with patch.object(ss.asyncio, "create_subprocess_exec", new=create):
        assert await ss.extract_embedded_subtitle(str(tmp_path / "m.mkv")) is None

    assert _mapped(calls) is None  # nothing was extracted


@pytest.mark.parametrize("codec", ["hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle"])
async def test_embedded_skips_image_tracks(tmp_path, codec):
    create, calls = _fake_ffmpeg([
        {"index": 2, "codec_name": codec, "tags": {"language": "eng"}},
        {"index": 3, "codec_name": "subrip", "tags": {"language": "en"}},
    ])
    with patch.object(ss.asyncio, "create_subprocess_exec", new=create):
        assert await ss.extract_embedded_subtitle(str(tmp_path / "m.mkv")) == SRT

    assert _mapped(calls) == "0:s:1"


async def test_embedded_with_only_an_english_pgs_track_returns_none(tmp_path):
    create, _ = _fake_ffmpeg([{"index": 2, "codec_name": "hdmv_pgs_subtitle", "tags": {"language": "eng"}}])
    with patch.object(ss.asyncio, "create_subprocess_exec", new=create):
        assert await ss.extract_embedded_subtitle(str(tmp_path / "m.mkv")) is None


async def test_embedded_skips_forced_and_commentary_tracks(tmp_path):
    create, calls = _fake_ffmpeg([
        {"index": 2, "codec_name": "subrip", "tags": {"language": "eng"}, "disposition": {"forced": 1}},
        {"index": 3, "codec_name": "subrip", "tags": {"language": "eng", "title": "Director's Commentary"}},
        {"index": 4, "codec_name": "subrip", "tags": {"language": "eng"}, "disposition": {"comment": 1}},
        {"index": 5, "codec_name": "mov_text", "tags": {"language": "english", "title": "English SDH"}},
    ])
    with patch.object(ss.asyncio, "create_subprocess_exec", new=create):
        assert await ss.extract_embedded_subtitle(str(tmp_path / "m.mkv")) == SRT

    assert _mapped(calls) == "0:s:3"


async def test_scan_ignores_a_non_english_sidecar_and_awaits_subtitles(setup_db, tmp_path):
    media = _media(tmp_path, "Movie (2020).fr.srt")

    with patch.object(ss, "extract_embedded_subtitle", new=AsyncMock(return_value=None)):
        count = await ss.scan_title("guid-fr", "French Only", str(media))

    assert count == 0
    state = await db.get_subtitle_scan_state("guid-fr")
    assert state["status"] == ss.STATUS_AWAITING


async def test_scan_records_the_sidecar_it_used(setup_db, tmp_path):
    media = _media(tmp_path, "Movie (2020).en.srt")

    await ss.scan_title("guid-rec", "Recorded", str(media))

    state = await db.get_subtitle_scan_state("guid-rec")
    assert state["status"] == ss.STATUS_SCANNED
    assert state["source"] == str(tmp_path / "Movie (2020).en.srt")
    assert state["source_mtime"] > 0


async def test_awaiting_title_is_scanned_when_an_english_srt_appears(setup_db, tmp_path):
    media = _media(tmp_path)
    with patch.object(ss, "extract_embedded_subtitle", new=AsyncMock(return_value=None)):
        assert await ss.scan_title("guid-wait", "Waiting", str(media)) == 0
        # Nothing new on disk yet: no rescan.
        assert await ss.rescan_changed_subtitles() == 0

        (tmp_path / "Movie (2020).en.srt").write_text(SRT, encoding="utf-8")
        assert await ss.rescan_changed_subtitles() == 1

    stored = await db.get_segments_for_guid("guid-wait")
    assert len(stored) == 1 and stored[0]["source"] == "subtitles"
    assert (await db.get_subtitle_scan_state("guid-wait"))["status"] == ss.STATUS_SCANNED
    # Scanned and unchanged: left alone.
    assert await ss.rescan_changed_subtitles() == 0


async def test_changed_sidecar_is_rescanned_without_duplicates(setup_db, tmp_path):
    import os

    media = _media(tmp_path, "Movie (2020).en.srt")
    await ss.scan_title("guid-chg", "Changed", str(media))
    assert len(await db.get_segments_for_guid("guid-chg")) == 1

    srt = tmp_path / "Movie (2020).en.srt"
    srt.write_text(SRT + "\n4\n00:01:00,000 --> 00:01:01,000\nWhat the fuck.\n", encoding="utf-8")
    st = srt.stat()
    os.utime(srt, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))

    assert await ss.rescan_changed_subtitles() == 1
    assert len(await db.get_segments_for_guid("guid-chg")) == 2


async def test_a_better_sidecar_replaces_the_embedded_scan(setup_db, tmp_path):
    media = _media(tmp_path)
    with patch.object(ss, "extract_embedded_subtitle", new=AsyncMock(return_value=SRT)):
        await ss.scan_title("guid-emb", "Embedded First", str(media))
    assert (await db.get_subtitle_scan_state("guid-emb"))["source"] == "embedded"

    (tmp_path / "Movie (2020).en.srt").write_text(SRT, encoding="utf-8")
    assert await ss.rescan_changed_subtitles() == 1

    assert len(await db.get_segments_for_guid("guid-emb")) == 1
    assert (await db.get_subtitle_scan_state("guid-emb"))["source"].endswith(".en.srt")


async def test_rescan_keeps_segments_from_other_sources(setup_db, tmp_path):
    media = _media(tmp_path)
    with patch.object(ss, "extract_embedded_subtitle", new=AsyncMock(return_value=None)):
        await ss.scan_title("guid-keep", "Keep", str(media))
    await db.insert_segments_bulk("guid-keep", "Keep", [{"start_ms": 1, "end_ms": 2}], source="paste")

    (tmp_path / "Movie (2020).en.srt").write_text(SRT, encoding="utf-8")
    await ss.rescan_changed_subtitles()

    sources = sorted(s["source"] for s in await db.get_segments_for_guid("guid-keep"))
    assert sources == ["paste", "subtitles"]


async def test_rescan_folder_checks_do_not_block_the_event_loop(setup_db, tmp_path):
    """Slow folder listings (a network share) run in a worker thread, so live skipping keeps ticking."""
    import asyncio
    import threading
    import time

    for i in range(3):
        folder = tmp_path / f"t{i}"
        folder.mkdir()
        media = _media(folder, "Movie (2020).en.srt") if i == 0 else _media(folder)
        await db.set_subtitle_scan_state(f"guid-slow-{i}", None, f"Slow {i}", str(media), ss.STATUS_AWAITING)

    real_find = ss.find_sidecar_subtitle
    lookup_threads = set()

    def slow_find(media_path):
        lookup_threads.add(threading.get_ident())
        time.sleep(0.3)  # 4 lookups (3 checks + 1 scan) would stall the loop ~1.2 s if run on it
        return real_find(media_path)

    gaps = []

    async def heartbeat(stop):
        last = time.monotonic()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    stop = asyncio.Event()
    beat = asyncio.create_task(heartbeat(stop))
    with patch.object(ss, "find_sidecar_subtitle", side_effect=slow_find):
        rescanned = await ss.rescan_changed_subtitles()
    stop.set()
    await beat

    assert rescanned == 1
    assert threading.get_ident() not in lookup_threads
    assert max(gaps) < 0.25


def test_a_line_not_yet_placed_on_a_word_never_mutes():
    hits = _default_hits(_cue("Fuck."))
    prefs = {"language": {"level": 4, "action": ""}}

    assert not any(filter_engine._is_filtered(h, prefs) for h in hits)
    assert not filter_engine._is_filtered({**hits[0], "precision": ss.PRECISION_UNRESOLVED}, prefs)
    assert filter_engine._is_filtered({**hits[0], "precision": ss.PRECISION_MANUAL}, prefs)


def test_severity_of_a_suffixed_word_comes_from_its_entry():
    assert ss.severity_of("fucking", ss.DEFAULT_WORDLIST) == "high"
    assert ss.severity_of("damned", ss.DEFAULT_WORDLIST) == "low"
    assert ss.severity_of("jesus christ", ss.DEFAULT_WORDLIST) == "medium"
    assert ss.severity_of("whatever", {}) == "high"


@pytest.mark.parametrize("word", ["fuck", "Fucking", "fuckin'", "motherfucking", "motherfuckers", "fuckhead", "shit",
                                  "shitty", "shitting", "bullshitting", "bullshitter", "horseshit", "shitheads"])
def test_the_lightest_level_mutes_the_two_strongest_words_and_their_derivatives(word):
    hit = ss.build_pattern(ss.DEFAULT_WORDLIST).search(f"You {word} thing")
    assert hit and hit.group(0).lower() == word.lower().rstrip("'")
    assert ss.severity_of(hit.group(0), ss.DEFAULT_WORDLIST) == "high"


def test_no_other_word_is_muted_at_the_lightest_level():
    high = {w for w, sev in ss.DEFAULT_WORDLIST.items() if sev == "high"}
    assert all("fuck" in w or "shit" in w for w in high)
    assert ss.severity_of("stupid", ss.DEFAULT_WORDLIST) == "minimal"
    assert ss.severity_of("cunt", ss.DEFAULT_WORDLIST) == "medium"
