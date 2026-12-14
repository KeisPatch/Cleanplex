"""Word-level language filtering: matching Whisper words, storing placed words, title status, segment placing."""

from __future__ import annotations

import numpy as np
import pytest

from cleanplex import database as db
from cleanplex import stream_mute, word_align
from cleanplex import subtitle_scanner as ss

PATTERN = ss.build_pattern(ss.DEFAULT_WORDLIST)


def _words(*items):
    """[(word, start_ms, end_ms), ...] -> Whisper-style word dicts."""
    return [{"word": f" {w}", "start_ms": a, "end_ms": b} for w, a, b in items]


# ── Matching Whisper's words ──────────────────────────────────────────────────

def test_finds_a_suffixed_swear_at_its_own_time():
    words = _words(("Yippee", 1000, 1300), ("ki-yay,", 1300, 1700), ("motherfucker.", 1750, 2400))
    assert word_align.find_words(words, PATTERN, ["motherfucker"]) == [(1750, 2400, "motherfucker")]


def test_a_phrase_spans_its_words():
    words = _words(("Oh", 500, 600), ("my", 600, 700), ("God,", 700, 950), ("no.", 1000, 1200))
    assert word_align.find_words(words, PATTERN, ["oh my god"]) == [(500, 950, "oh my god")]


def test_a_censored_token_counts_only_for_an_expected_word_with_its_letter():
    words = _words(("What", 0, 200), ("the", 200, 300), ("f***", 300, 600))
    assert word_align.find_words(words, PATTERN, ["fuck"]) == [(300, 600, "f***")]
    assert word_align.find_words(words, PATTERN, ["shit"]) == []


def test_innocent_words_are_not_matched():
    words = _words(("Danger", 0, 400), ("hello", 400, 800), ("classic", 800, 1200))
    assert word_align.find_words(words, PATTERN, ["damn"]) == []


def test_expected_hits_count_each_occurrence_from_the_cue_text():
    seg = {"cue_text": "Shit, shit, shit!", "labels": "shit"}
    assert word_align.expected_hits(seg, PATTERN) == ["shit", "shit", "shit"]


def test_expected_hits_fall_back_to_labels_without_cue_text():
    assert word_align.expected_hits({"cue_text": "", "labels": "damn,hell"}, PATTERN) == ["damn", "hell"]


# ── Placing a line (Whisper and ffmpeg replaced) ──────────────────────────────

async def _seed_line(cue_text="Yippee ki-yay, motherfucker.", start=2_049_000, end=2_052_000):
    await db.upsert_scan_job(plex_guid="g", title="Die Hard", file_path="/m/dh.mkv", rating_key="25370",
                             library_id="1", library_title="Movies")
    vid = (await db.get_title_versions("g"))[0]["id"]
    hits = ss.find_hits([{"start_ms": start, "end_ms": end, "text": cue_text}], PATTERN, ss.DEFAULT_WORDLIST)
    await db.replace_subtitle_segments("g", "Die Hard", hits, version_id=vid)
    return vid


@pytest.mark.usefixtures("setup_db")
async def test_align_version_replaces_the_line_with_the_padded_word(monkeypatch):
    vid = await _seed_line()

    async def fake_audio(path):
        return {"pos": 0, "centre": True}

    async def fake_read(*args, **kwargs):
        return np.zeros(10, dtype=np.float32)

    calls = []

    def fake_transcribe(model, samples, prompt, offset_ms):
        calls.append(model)
        return _words(("Yippee", 2_049_400, 2_049_700), ("ki-yay,", 2_049_700, 2_050_100),
                      ("motherfucker.", 2_050_200, 2_050_900))

    monkeypatch.setattr(word_align, "choose_audio", fake_audio)
    monkeypatch.setattr(word_align, "read_audio", fake_read)
    monkeypatch.setattr(word_align, "transcribe", fake_transcribe)

    placed, unresolved = await word_align.align_version(
        {"plex_guid": "g", "version_id": vid, "title": "Die Hard", "file_path": "/m/dh.mkv"})

    assert (placed, unresolved) == (1, 0)
    assert calls == ["small.en"]
    segs = await db.get_segments_for_version(vid)
    assert [(s["start_ms"], s["end_ms"], s["precision"], s["severity"]) for s in segs] == [
        (2_050_200 - word_align.WORD_PAD_MS, 2_050_900 + word_align.WORD_PAD_MS, "word", "high")]


@pytest.mark.usefixtures("setup_db")
async def test_a_line_no_tier_places_is_left_for_review(monkeypatch):
    vid = await _seed_line()

    async def fake_audio(path):
        return {"pos": 0, "centre": True}

    async def fake_read(*args, **kwargs):
        return np.zeros(10, dtype=np.float32)

    models = []

    def deaf(model, samples, prompt, offset_ms):
        models.append(model)
        return _words(("music", 2_049_000, 2_050_000))

    monkeypatch.setattr(word_align, "choose_audio", fake_audio)
    monkeypatch.setattr(word_align, "read_audio", fake_read)
    monkeypatch.setattr(word_align, "transcribe", deaf)
    monkeypatch.setattr(word_align, "on_gpu", lambda: False)

    assert await word_align.align_version(
        {"plex_guid": "g", "version_id": vid, "title": "Die Hard", "file_path": "/m/dh.mkv"}) == (0, 1)
    # Without a GPU the heavy tier is skipped.
    assert models == [t.model for t in word_align.TIERS if not t.gpu_only]
    review = await db.get_unresolved_lines()
    assert len(review) == 1 and review[0]["cue_text"] == "Yippee ki-yay, motherfucker."


# ── Storage and title status ──────────────────────────────────────────────────

@pytest.mark.usefixtures("setup_db")
async def test_filtering_is_available_only_when_scanned_and_every_line_is_placed():
    vid = await _seed_line()
    assert await db.get_filtering_status(["25370", "999"]) == {"25370": False, "999": False}

    await db.update_scan_job_status("g", "done")
    await db.set_subtitle_scan_state("g", vid, "Die Hard", "/m/dh.mkv", ss.STATUS_SCANNED, "embedded")
    assert (await db.get_filtering_status(["25370"]))["25370"] is False  # the line is not placed yet

    line = (await db.get_line_segments(vid))[0]
    await db.resolve_line_segment(line["id"], [{"start_ms": 2_050_080, "end_ms": 2_051_020, "labels": "motherfucker"}])
    assert await db.get_filtering_status(["25370"]) == {"25370": True}


@pytest.mark.usefixtures("setup_db")
async def test_a_word_placed_by_hand_survives_a_subtitle_rescan():
    vid = await _seed_line()
    line = (await db.get_line_segments(vid))[0]
    await db.mark_segment_unresolved(line["id"])
    assert await db.place_segment_manually(line["id"], 2_050_100, 2_050_950)

    hits = ss.find_hits([{"start_ms": 2_049_000, "end_ms": 2_052_000, "text": "Yippee ki-yay, motherfucker."}],
                        PATTERN, ss.DEFAULT_WORDLIST)
    await db.replace_subtitle_segments("g", "Die Hard", hits, version_id=vid)

    segs = await db.get_segments_for_version(vid)
    assert [(s["start_ms"], s["precision"]) for s in segs] == [(2_050_100, "manual")]


@pytest.mark.usefixtures("setup_db")
async def test_retry_sends_unresolved_lines_back_to_word_timing():
    vid = await _seed_line()
    line = (await db.get_line_segments(vid))[0]
    await db.mark_segment_unresolved(line["id"])
    assert await db.count_unresolved_lines() == 1
    assert await db.retry_unresolved_lines() == 1
    assert [v["version_id"] for v in await db.get_versions_needing_alignment()] == [vid]


@pytest.mark.usefixtures("setup_db")
async def test_lines_stored_before_word_timing_are_migrated_to_unplaced():
    await db.upsert_scan_job(plex_guid="g", title="T", file_path="/m.mkv", rating_key="1",
                             library_id="l", library_title="L")
    sid = await db.insert_segment("g", "T", 1000, 4000, category="language", source="subtitles")
    async with db.get_connection() as conn:
        await conn.execute("UPDATE segments SET precision='' WHERE id=?", (sid,))
        await conn.commit()
    await db.init_db()
    assert (await db.get_segment_by_id(sid))["precision"] == "line"


# ── Placing a muted segment in the film ───────────────────────────────────────

def test_best_offset_finds_where_a_clip_sits_in_the_source():
    rng = np.random.default_rng(7)
    source = rng.normal(size=8000 * 20)
    clip = source[8000 * 7 + 123: 8000 * 9 + 123] * 0.5 + rng.normal(scale=0.05, size=16000)
    lag, score = stream_mute.best_offset(clip, source)
    assert lag == 8000 * 7 + 123
    assert score > 0.9


def test_best_offset_of_silence_scores_zero():
    assert stream_mute.best_offset(np.zeros(800), np.ones(8000)) == (0, 0.0)
