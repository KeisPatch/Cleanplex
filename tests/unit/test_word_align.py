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

async def _seed_line(cue_text="Yippee ki-yay, motherfucker.", start=2_049_000, end=2_052_000, placed=0):
    """Seed one unplaced line; with *placed*, first that many lines already timed to a word each."""
    await db.upsert_scan_job(plex_guid="g", title="Die Hard", file_path="/m/dh.mkv", rating_key="25370",
                             library_id="1", library_title="Movies")
    vid = (await db.get_title_versions("g"))[0]["id"]
    cues = [{"start_ms": 100_000 * (i + 1), "end_ms": 100_000 * (i + 1) + 1500, "text": "Shit."} for i in range(placed)]
    cues.append({"start_ms": start, "end_ms": end, "text": cue_text})
    hits = ss.find_hits(cues, PATTERN, ss.DEFAULT_WORDLIST)
    await db.replace_subtitle_segments("g", "Die Hard", hits, version_id=vid)
    for seg in (await db.get_segments_for_version(vid))[:placed]:
        await db.resolve_line_segment(seg["id"], [{"start_ms": seg["start_ms"], "end_ms": seg["start_ms"] + 400,
                                                   "labels": "shit", "severity": "medium"}])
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
    # Without a GPU the heavy tier is skipped; each tier runs with the cue as prompt, then without.
    assert models == [t.model for t in word_align.TIERS if not t.gpu_only] * 2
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


# ── GPU fallback and the model process (memory work, 2026-12-15) ──────────────

class _Word:
    def __init__(self, start, end, word):
        self.start, self.end, self.word = start, end, word


class _Seg:
    def __init__(self, words):
        self.words = words


def test_whisper_falls_back_to_the_cpu_when_a_cuda_library_is_missing_at_run_time(monkeypatch):
    """The model loaded on the GPU but every line failed on libcublas (onyx, 2026-12-15)."""
    loads = []

    class GpuModel:
        def transcribe(self, samples, **kwargs):
            def gen():
                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
                yield  # pragma: no cover
            return gen(), None

    class CpuModel:
        def transcribe(self, samples, **kwargs):
            return iter([_Seg([_Word(0.5, 0.9, " hello")])]), None

    def fake_load(name):
        loads.append(word_align._gpu_state[0])
        return GpuModel() if word_align._gpu_state[0] else CpuModel()

    monkeypatch.setattr(word_align, "_gpu_state", [True])
    monkeypatch.setattr(word_align, "_load_model", fake_load)

    words = word_align.transcribe("small.en", np.zeros(10, dtype=np.float32), "", 1000)

    assert words == [{"start_ms": 1500, "end_ms": 1900, "word": " hello"}]
    assert loads == [True, False]
    assert word_align.on_gpu() is False


def test_a_gpu_only_tier_returns_none_without_a_gpu(monkeypatch):
    monkeypatch.setattr(word_align, "_gpu_state", [False])
    monkeypatch.setattr(word_align, "transcribe", lambda *a: pytest.fail("must not transcribe"))

    assert word_align.transcribe_tier("medium.en", True, np.zeros(1), "", 0) is None


def test_other_errors_are_not_mistaken_for_a_missing_gpu_library(monkeypatch):
    class Broken:
        def transcribe(self, samples, **kwargs):
            raise ValueError("bad audio")

    monkeypatch.setattr(word_align, "_gpu_state", [True])
    monkeypatch.setattr(word_align, "_load_model", lambda name: Broken())

    with pytest.raises(ValueError):
        word_align.transcribe("small.en", np.zeros(1), "", 0)
    assert word_align.on_gpu() is True


@pytest.mark.usefixtures("setup_db")
async def test_a_dying_whisper_process_leaves_the_line_for_the_next_run(monkeypatch):
    from cleanplex import ml_process
    vid = await _seed_line()

    async def fake_audio(path):
        return {"pos": 0, "centre": True}

    async def fake_read(*args, **kwargs):
        return np.zeros(10, dtype=np.float32)

    async def dies(*args):
        raise ml_process.ModelProcessDied("whisper model process died")

    monkeypatch.setattr(word_align, "choose_audio", fake_audio)
    monkeypatch.setattr(word_align, "read_audio", fake_read)
    monkeypatch.setattr(word_align, "_run_tier", dies)
    monkeypatch.setattr(word_align, "_wake", True)

    await word_align._drain_versions()

    assert await db.get_unresolved_lines() == []
    assert len(await db.get_versions_needing_alignment(limit=50)) == 1


# ── Audio-first settling (loose subtitle translations) ────────────────────────
# High Life's embedded English track is a loose translation: Whisper heard every line clearly, but
# not the words the subtitle names. Real transcripts from 2026-12-18.

def _line(start, end, cue):
    return {"start_ms": start, "end_ms": end, "cue_text": cue}


def test_a_line_every_tier_heard_without_a_listed_word_is_not_spoken():
    seg = _line(2_956_954, 2_958_038, "Shut up.")
    heard = _words(("Be", 2_956_900, 2_957_100), ("quiet.", 2_957_100, 2_957_600),
                   ("Stop", 2_957_900, 2_958_100), ("lying.", 2_958_100, 2_958_500))
    out = word_align.settle(seg, [(heard, []), (heard, []), (heard, [])], ["shut up"])
    assert out == word_align.Placement("not_spoken")


def test_listed_words_the_audio_does_hold_are_muted_instead_of_the_subtitles():
    seg = _line(3_053_717, 3_054_969, "Fucking bitch!")
    words = _words(("Goddamn", 3_053_617, 3_054_277), ("sloop.", 3_054_300, 3_054_700))
    found = word_align.find_words(words, PATTERN, ["fucking", "bitch"])
    out = word_align.settle(seg, [(words, found), (words, found)], ["fucking", "bitch"])
    assert out.kind == "words" and [w for _a, _b, w in out.found] == ["goddamn"]
    assert out.found[0][:2] == (3_053_617, 3_054_277)


def test_music_or_a_word_or_two_is_not_enough_to_call_a_line_not_spoken():
    seg = _line(2_049_000, 2_051_000, "Yippee ki-yay, motherfucker.")
    music = _words(("music", 2_049_000, 2_050_000))
    assert word_align.settle(seg, [(music, []), (music, []), (music, [])], ["motherfucker"]).kind == "unresolved"


def test_one_tier_hearing_the_line_is_not_enough_to_call_it_not_spoken():
    seg = _line(2_419_834, 2_424_005, "But how can you still believe in your crappy mission?")
    heard = _words(*[(w, 2_419_900 + i * 300, 2_420_100 + i * 300)
                     for i, w in enumerate("I just don't understand how you can still believe in your class 2 mission.".split())])
    assert word_align.settle(seg, [(heard, []), ([], [])], ["crappy"]).kind == "unresolved"
    assert word_align.settle(seg, [(heard, []), (heard, [])], ["crappy"]).kind == "not_spoken"


def test_a_listed_word_far_from_the_cue_belongs_to_another_line():
    seg = _line(3_000_000, 3_001_500, "You little pisser.")
    words = _words(("Oh,", 3_000_000, 3_000_200), ("you", 3_000_200, 3_000_400), ("peach.", 3_000_400, 3_000_900),
                   ("Damn", 3_004_000, 3_004_300))   # in the wide window, another cue's word
    found = word_align.find_words(words, PATTERN, ["pisser"])
    assert found and word_align.settle(seg, [(words, found)], ["pisser"]).kind != "words"


@pytest.mark.usefixtures("setup_db")
async def test_align_version_settles_a_loose_subtitle_and_the_title_becomes_available(monkeypatch):
    vid = await _seed_line("You did not miss me, little pisser.", placed=3)   # High Life, 2,049,000-2,052,000
    await db.update_scan_job_status("g", "done")
    await db.set_subtitle_scan_state("g", vid, "Die Hard", "/m/dh.mkv", ss.STATUS_SCANNED, "embedded")

    async def fake_audio(path):
        return {"pos": 0, "centre": True}

    async def fake_read(*args, **kwargs):
        return np.zeros(10, dtype=np.float32)

    def polite(model, samples, prompt, offset_ms):
        # What High Life's audio really says under "You did not miss me, little pisser."
        return _words(("Well,", 2_049_200, 2_049_500), ("you", 2_049_500, 2_049_700), ("got", 2_049_700, 2_049_900),
                      ("me,", 2_049_900, 2_050_200), ("juicy", 2_050_300, 2_050_700), ("peach.", 2_050_700, 2_051_200))

    monkeypatch.setattr(word_align, "choose_audio", fake_audio)
    monkeypatch.setattr(word_align, "read_audio", fake_read)
    monkeypatch.setattr(word_align, "transcribe", polite)
    monkeypatch.setattr(word_align, "on_gpu", lambda: False)

    assert await word_align.align_version(
        {"plex_guid": "g", "version_id": vid, "title": "Die Hard", "file_path": "/m/dh.mkv"}) == (1, 0)
    segs = await db.get_segments_for_version(vid)
    assert sorted(s["precision"] for s in segs) == ["not_spoken", "word", "word", "word"]
    assert await db.get_unresolved_lines() == []
    assert await db.get_filtering_status(["25370"]) == {"25370": True}


def test_a_not_spoken_line_never_acts():
    from cleanplex import filter_engine
    seg = {"category": "language", "severity": "high", "precision": "not_spoken", "action": "mute"}
    assert not filter_engine._is_filtered(seg, {})


@pytest.mark.usefixtures("setup_db")
async def test_not_spoken_never_overwrites_a_word_placed_by_hand():
    vid = await _seed_line()
    line = (await db.get_line_segments(vid))[0]
    await db.place_segment_manually(line["id"], 2_050_000, 2_050_800)
    assert await db.mark_segment_not_spoken(line["id"]) is False
    assert (await db.get_segments_for_version(vid))[0]["precision"] == "manual"


@pytest.mark.usefixtures("setup_db")
async def test_a_swear_whisper_skips_because_of_the_prompt_is_found_without_it(monkeypatch):
    # The Iron Claw (2026-12-18): with "And stay out, you son of a bitch!" as the prompt Whisper
    # transcribed only the rest of the sentence, and the line was wrongly settled as not spoken.
    vid = await _seed_line()

    async def fake_audio(path):
        return {"pos": 0, "centre": True}

    async def fake_read(*args, **kwargs):
        return np.zeros(10, dtype=np.float32)

    def prompted_skips(model, samples, prompt, offset_ms):
        tail = (("Or", 2_051_000, 2_051_200), ("I'll", 2_051_200, 2_051_400), ("come", 2_051_400, 2_051_600),
                ("out", 2_051_600, 2_051_800), ("of", 2_051_800, 2_051_900), ("retirement!", 2_051_900, 2_052_500))
        if prompt:
            return _words(*tail)
        return _words(("Yippee", 2_049_400, 2_049_700), ("ki-yay,", 2_049_700, 2_050_100),
                      ("motherfucker.", 2_050_200, 2_050_900), *tail)

    monkeypatch.setattr(word_align, "choose_audio", fake_audio)
    monkeypatch.setattr(word_align, "read_audio", fake_read)
    monkeypatch.setattr(word_align, "transcribe", prompted_skips)
    monkeypatch.setattr(word_align, "on_gpu", lambda: False)

    assert await word_align.align_version(
        {"plex_guid": "g", "version_id": vid, "title": "Die Hard", "file_path": "/m/dh.mkv"}) == (1, 0)
    segs = await db.get_segments_for_version(vid)
    assert [(s["precision"], s["labels"]) for s in segs] == [("word", "motherfucker")]


def test_prompted_transcripts_alone_never_settle_a_line_as_not_spoken():
    seg = {"start_ms": 10_000, "end_ms": 12_000, "cue_text": "And stay out, you son of a bitch!"}
    heard = (_words(("Or", 10_200, 10_400), ("I'll", 10_400, 10_600), ("come", 10_600, 10_800),
                    ("out", 10_800, 11_000), ("of", 11_000, 11_100), ("retirement!", 11_100, 11_900)), [])
    assert word_align.settle(seg, [heard, heard, heard], ["bitch"], unprompted=[]).kind == "unresolved"
    assert word_align.settle(seg, [heard, heard], ["bitch"], unprompted=[heard, heard]).kind == "not_spoken"


@pytest.mark.usefixtures("setup_db")
async def test_a_not_spoken_line_can_be_sent_back_by_id_but_not_by_retry_all():
    vid = await _seed_line()
    seg = (await db.get_segments_for_version(vid))[0]
    assert await db.mark_segment_not_spoken(seg["id"])
    assert await db.retry_unresolved_lines() == 0
    assert await db.retry_unresolved_lines([seg["id"]]) == 1
    assert (await db.get_segments_for_version(vid))[0]["precision"] == "line"


@pytest.mark.usefixtures("setup_db")
async def test_lines_not_heard_in_a_title_that_placed_few_words_stay_for_review(monkeypatch):
    # Top Gun (2026-12-18): out-of-sync subtitles make Whisper hear other dialogue at every cue, so
    # "not spoken" outnumbered the words placed. Then the lines go back to unresolved.
    vid = await _seed_line(placed=1)

    async def fake_audio(path):
        return {"pos": 0, "centre": True}

    async def fake_read(*args, **kwargs):
        return np.zeros(10, dtype=np.float32)

    def other_dialogue(model, samples, prompt, offset_ms):
        return _words(("Happy", 2_049_200, 2_049_600), ("trails,", 2_049_600, 2_050_000), ("cowboy.", 2_050_100, 2_050_700))

    monkeypatch.setattr(word_align, "choose_audio", fake_audio)
    monkeypatch.setattr(word_align, "read_audio", fake_read)
    monkeypatch.setattr(word_align, "transcribe", other_dialogue)
    monkeypatch.setattr(word_align, "on_gpu", lambda: False)

    assert await word_align.align_version(
        {"plex_guid": "g", "version_id": vid, "title": "Top Gun", "file_path": "/m/dh.mkv"}) == (0, 1)
    assert sorted(s["precision"] for s in await db.get_segments_for_version(vid)) == ["unresolved", "word"]


def test_a_line_with_a_strong_word_is_never_settled_as_not_spoken():
    heard = (_words(("Watch", 10_100, 10_300), ("your", 10_300, 10_500), ("mouth.", 10_500, 10_900)), [])
    seg = {"start_ms": 10_000, "end_ms": 11_500, "cue_text": "Watch your fucking mouth.", "severity": "high"}
    assert word_align.settle(seg, [heard, heard], ["fucking"]).kind == "unresolved"
    seg["severity"] = "minimal"
    assert word_align.settle(seg, [heard, heard], ["fucking"]).kind == "not_spoken"
