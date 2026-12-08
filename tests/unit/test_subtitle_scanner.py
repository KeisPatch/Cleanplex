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

def test_listed_word_produces_a_padded_mute_segment():
    pattern = ss.build_pattern(["bastard"])
    hits = ss.find_hits(ss.parse_subtitles(SRT), pattern)

    assert len(hits) == 1
    assert hits[0]["start_ms"] == 20000 - ss.PAD_MS
    assert hits[0]["end_ms"] == 21500 + ss.PAD_MS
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

def test_nearby_hits_merge_into_one_segment():
    pattern = ss.build_pattern(["damn", "hell"])
    text = (
        "00:00:10,000 --> 00:00:10,500\nDamn.\n\n"
        "00:00:11,000 --> 00:00:11,500\nHell.\n"
    )
    hits = ss.find_hits(ss.parse_subtitles(text), pattern)

    assert len(hits) == 1
    assert hits[0]["start_ms"] == 10000 - ss.PAD_MS
    assert hits[0]["end_ms"] == 11500 + ss.PAD_MS
    assert set(hits[0]["labels"].split(",")) == {"damn", "hell"}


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
    hits = _default_hits(_cue(line))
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
