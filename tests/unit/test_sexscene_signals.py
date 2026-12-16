"""Sex-scene detector: subtitle signal, eval scoring, dialogue check, decode pass and visual scorer."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest

from cleanplex.sexscene import dialogue, evaluate, fusion, settings, shots, subs, visual
from cleanplex.sexscene.fusion import Shot

CFG = settings.load_config()


# ── Subtitles ─────────────────────────────────────────────────────────────────

def test_sound_tags_and_keywords_are_found_in_cues():
    cues = [
        {"start_ms": 1000, "end_ms": 2000, "text": "[MOANING SOFTLY]"},
        {"start_ms": 3000, "end_ms": 4000, "text": "JOHN: Come to bed."},
        {"start_ms": 5000, "end_ms": 6000, "text": "Pass the salt."},
        {"start_ms": 7000, "end_ms": 8000, "text": "(bed creaking) They're undressing"},
    ]
    found = subs.classify_cues(cues, CFG)
    assert [(c["start_ms"], c["tag"], c["keyword"]) for c in found] == [
        (1000, True, False), (3000, False, True), (7000, True, True)]
    assert "[moaning]" in found[0]["hits"]
    assert "undressing" in found[2]["hits"]


def test_subtitle_score_reaches_nearby_shots_only():
    shots_ = [Shot(0, 1500), Shot(1500, 2500), Shot(10_000, 12_000)]
    subs.apply_to_shots(shots_, [{"start_ms": 2600, "end_ms": 3000, "tag": True, "keyword": False,
                                  "hits": ["[panting]"]}], CFG)
    assert [s.subtitle for s in shots_] == [0.0, 1.0, 0.0]
    assert shots_[1].sound_tag and shots_[1].subtitle_hits == ["[panting]"]


def test_spoken_text_drops_tags_speakers_and_music():
    assert subs.spoken_text("♪ soft music ♪ MARY: [sighs] I love you.") == "soft music I love you."
    cues = [{"start_ms": 0, "end_ms": 1000, "text": "[gasps]"},
            {"start_ms": 900, "end_ms": 2000, "text": "We can't tell him."}]
    assert subs.dialogue_in(cues, 500, 1500) == ["We can't tell him."]


async def test_load_cues_prefers_the_english_sidecar(tmp_path):
    media = tmp_path / "Film.mkv"
    media.write_bytes(b"")
    (tmp_path / "Film.en.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\n[moaning]\n", encoding="utf-8")
    cues, source = await subs.load_cues(str(media))
    assert source.endswith("Film.en.srt") and cues[0]["text"] == "[moaning]"


# ── Eval scoring ──────────────────────────────────────────────────────────────

def test_parse_time_accepts_clock_and_seconds():
    assert evaluate.parse_time("1:02:03.5") == 3_723_500
    assert evaluate.parse_time("02:03") == 123_000
    assert evaluate.parse_time(90) == 90_000
    with pytest.raises(ValueError):
        evaluate.parse_time("1::2")


def test_load_truth_reads_long_and_short_scene_forms(tmp_path):
    path = tmp_path / "truth.yaml"
    path.write_text(
        "titles:\n"
        "  - title: A\n    plex_guid: plex://movie/a\n    scenes:\n"
        "      - {start: '0:10', end: '0:20', severity: high, note: bed}\n"
        "      - '1:00-1:30 sexual_assault alley'\n"
        "  - title: Clean\n    plex_guid: plex://movie/c\n",
        encoding="utf-8",
    )
    truth = evaluate.load_truth(path)
    assert [t.title for t in truth] == ["A", "Clean"]
    assert truth[0].scenes[1] == evaluate.TruthScene(60_000, 90_000, "sexual_assault", "alley")
    assert truth[1].scenes == []


def test_load_truth_rejects_unknown_severity(tmp_path):
    path = tmp_path / "truth.yaml"
    path.write_text("- {title: A, plex_guid: g, scenes: [{start: 1, end: 2, severity: spicy}]}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        evaluate.load_truth(path)


def test_score_title_counts_shots_and_lists_error_spans():
    truth = evaluate.TruthTitle("A", "g", [evaluate.TruthScene(10_000, 30_000, "medium", "bedroom")])
    spans = [(0, 10_000), (10_000, 20_000), (20_000, 30_000), (30_000, 40_000), (40_000, 50_000)]
    segments = [
        {"start_ms": 10_000, "end_ms": 20_000, "label": "sex", "severity": "medium", "state": "active",
         "confidence": 0.8},
        {"start_ms": 40_000, "end_ms": 50_000, "label": "sex", "severity": "low", "state": "pending_review",
         "confidence": 0.5},
    ]
    r = evaluate.score_title(truth, spans, [None] * 5, segments)
    assert (r.counts.tp, r.counts.fp, r.counts.fn, r.counts.tn) == (1, 1, 1, 2)
    assert (r.counts_active.tp, r.counts_active.fp) == (1, 0)
    assert r.counts.precision == 0.5 and r.counts.recall == 0.5
    assert (r.severity_match, r.severity_total) == (1, 1)
    assert [(e.kind, e.start_ms, e.end_ms) for e in r.errors] == [("FN", 20_000, 30_000), ("FP", 40_000, 50_000)]
    assert "bedroom" in r.errors[0].detail and "pending_review" in r.errors[1].detail


def test_clean_title_with_no_detections_has_no_precision():
    r = evaluate.score_title(evaluate.TruthTitle("C", "g"), [(0, 1000)], [None], [])
    assert r.counts.precision is None and r.counts.recall is None and r.counts.tn == 1


def test_format_report_prints_overall_row(tmp_path):
    r = evaluate.TitleReport("A", "g", shots=3, counts=evaluate.Counts(1, 1, 0, 1))
    text = evaluate.format_report([r, evaluate.TitleReport("B", "h", error="no media version")],
                                  r.counts, evaluate.Counts(), tmp_path)
    assert "OVERALL" in text and "ERROR: no media version" in text and " 50.0%" in text


# ── Dialogue check ────────────────────────────────────────────────────────────

async def test_dialogue_without_enough_words_is_skipped_without_asking(setup_db, monkeypatch):
    called = []
    monkeypatch.setattr(dialogue, "ask", lambda *a: called.append(a))
    action, reason = await dialogue.decide(version_id=1, start_ms=0, end_ms=1000, lines=["Oh."],
                                           synopsis="", title="T", cfg=CFG)
    assert (action, called) == ("skip", [])
    assert reason == "no meaningful dialogue"


async def test_dialogue_without_api_key_stays_skip(setup_db, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    lines = ["I have to tell you something about the money and your father tonight."]
    action, reason = await dialogue.decide(version_id=1, start_ms=0, end_ms=1000, lines=lines,
                                           synopsis="", title="T", cfg=CFG)
    assert action == "skip" and "no LLM" in reason


async def test_important_dialogue_blanks_and_the_answer_is_cached(setup_db, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    calls = []

    async def fake_ask(model, synopsis, title, lines):
        calls.append(model)
        return True, "reveals the affair"

    monkeypatch.setattr(dialogue, "ask", fake_ask)
    lines = ["I have to tell you something about the money and your father tonight."]
    kwargs = dict(version_id=7, start_ms=60_000, end_ms=90_000, lines=lines, synopsis="s", title="T", cfg=CFG)
    assert await dialogue.decide(**kwargs) == ("blank", "reveals the affair")
    assert await dialogue.decide(**kwargs) == ("blank", "reveals the affair")
    assert calls == ["claude-opus-5-5"]


async def test_failed_dialogue_check_falls_back_to_skip_uncached(setup_db, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")

    async def boom(*a):
        raise RuntimeError("overloaded")

    monkeypatch.setattr(dialogue, "ask", boom)
    lines = ["I have to tell you something about the money and your father tonight."]
    action, reason = await dialogue.decide(version_id=1, start_ms=0, end_ms=1000, lines=lines,
                                           synopsis="", title="T", cfg=CFG)
    assert action == "skip" and "failed" in reason
    assert await __import__("cleanplex.database", fromlist=["x"]).get_sexscene_dialogue(
        dialogue.cache_key(1, 0, 1000, lines)) is None


# ── Shots and frames ──────────────────────────────────────────────────────────

def test_shots_from_cuts_drops_duplicates_and_out_of_range_cuts():
    got = shots.shots_from_cuts([5000, 5000, -1, 12_000, 2000], 10_000)
    assert [(s.start_ms, s.end_ms) for s in got] == [(0, 2000), (2000, 5000), (5000, 10_000)]


def test_attach_frames_takes_the_peak_frame_or_the_nearest_one():
    s1, s2 = Shot(0, 3000), Shot(3000, 3400)
    frames = [(0, {"high": 0.1}), (1000, {"high": 0.7}), (2000, {"low": 0.2}), (4000, {"minimal": 0.3})]
    shots.attach_frames([s1, s2], frames)
    assert (s1.peak_ms, s1.groups) == (1000, {"high": 0.7})
    assert s2.peak_ms == 4000  # no sampled frame inside the 0.4 s shot: nearest


class _FakeScorer:
    batch_size = 4

    def __init__(self):
        self.frames = 0

    def score(self, frames):
        self.frames += len(frames)
        # Bright frames look "positive", dark ones "negative".
        return [{"high": float(f.mean() > 128), "negative": float(f.mean() <= 128)} for f in frames]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_decode_finds_the_cut_between_two_shots(tmp_path):
    video = tmp_path / "two_shots.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=black:s=160x90:d=3:r=24",
         "-f", "lavfi", "-i", "color=c=white:s=160x90:d=3:r=24",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )
    cfg = {**CFG, "shots": {**CFG["shots"], "hw_decode": False, "width": 160}}
    scorer = _FakeScorer()
    result = shots.decode(str(video), cfg, scorer)
    assert len(result.shots) == 2
    assert abs(result.shots[0].end_ms - 3000) <= 200
    assert scorer.frames == 6  # 1 fps over 6 s
    assert result.shots[0].groups.get("high") == 0.0 and result.shots[1].groups.get("high") == 1.0


def test_probe_size_applies_the_sample_aspect_ratio(monkeypatch):
    class R:
        stdout = (b'{"streams":[{"width":720,"height":480,"sample_aspect_ratio":"32:27"}],'
                  b'"format":{"duration":"12.5"}}')

    monkeypatch.setattr(shots.subprocess, "run", lambda *a, **k: R())
    assert shots.probe_size("x.mkv") == (853, 480, 12_500)


# ── Visual scorer ─────────────────────────────────────────────────────────────

def test_prompt_table_keeps_group_order_and_negatives():
    prompts, owners = visual.prompt_table(CFG)
    assert owners[0] == "high" and owners[-1] == "negative"
    assert "people hugging" in prompts and owners[prompts.index("people hugging")] == "negative"


def test_frame_scorer_shares_sum_to_one(monkeypatch):
    cfg = {"visual": {"batch_size": 2, "prompts": {"high": ["a"], "minimal": ["b"], "negative": ["c"]}}}
    emb = np.eye(3, 8, dtype=np.float32)
    monkeypatch.setattr(visual.siglip_detector, "_prompt_embeddings", lambda prompts: emb)

    class Session:
        def run(self, names, feeds):
            n = feeds["pixel_values"].shape[0]
            out = np.zeros((n, 8), dtype=np.float32)
            out[:, 0] = 1.0  # every image matches prompt "a" (high)
            return [out]

    monkeypatch.setattr(visual, "_vision_session", lambda use_gpu: Session())
    scorer = visual.FrameScorer(cfg)
    frames = [np.zeros((90, 160, 3), np.uint8), np.full((90, 160, 3), 200, np.uint8)]
    got = scorer.score(frames)
    assert len(got) == 2
    assert abs(sum(got[0].values()) - 1.0) < 1e-6
    assert got[0]["high"] > 0.99


def test_preprocess_pads_to_a_square():
    out = visual.preprocess_bgr(np.full((90, 160, 3), 255, np.uint8))
    assert out.shape == (3, 224, 224)
    assert out[:, 0, 112] .max() < 0  # top padding is black (-1 after normalising)
    assert out[:, 112, 112].min() > 0.99
