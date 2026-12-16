"""Sex-scene detector: shot fusion, smoothing, intercut protection, severity and state (pure functions)."""

from __future__ import annotations

from cleanplex.sexscene import fusion
from cleanplex.sexscene.fusion import Shot
from cleanplex.sexscene.settings import DEFAULT_THRESHOLDS, normalize_thresholds

CFG = {"flag_threshold": 0.35, "intercut_split_ms": 3000, "pad_ms": 500, "min_segment_ms": 1500}
LOW_BAR = {g: {"auto": 0.9, "review": 0.3} for g in fusion.SEVERITIES} | {fusion.ASSAULT: {"review": 0.3}}


def _shot(start_s, end_s, score=0.0, group="medium"):
    s = Shot(int(start_s * 1000), int(end_s * 1000))
    s.score = s.smoothed = score
    if score:
        s.groups = {group: score, "negative": 1 - score}
    return s


def test_fuse_is_a_noisy_or_of_weighted_signals():
    s = Shot(0, 1000, groups={"high": 0.5}, subtitle=1.0, audio=0.4)
    fusion.fuse([s], {"visual": 1.0, "subtitles": 0.35, "audio": 0.25}, have_subtitles=True, have_audio=True)
    assert abs(s.score - (1 - 0.5 * 0.65 * 0.9)) < 1e-9


def test_a_clear_picture_alone_scores_as_high_as_its_visual_share():
    # Subtitles that say nothing at this moment must not pull a strong visual down.
    s = Shot(0, 1000, groups={"medium": 0.9}, subtitle=0.0)
    fusion.fuse([s], {"visual": 1.0, "subtitles": 0.35, "audio": 0.25}, have_subtitles=True, have_audio=False)
    assert abs(s.score - 0.9) < 1e-9


def test_signals_that_did_not_run_are_ignored():
    s = Shot(0, 1000, groups={"low": 0.2}, subtitle=1.0, audio=1.0)
    fusion.fuse([s], {"visual": 1.0, "subtitles": 0.35, "audio": 0.25}, have_subtitles=False, have_audio=False)
    assert abs(s.score - 0.2) < 1e-9


def test_smooth_pulls_a_lone_spike_down_and_lifts_a_dip():
    shots = [_shot(0, 1), _shot(1, 2, 0.9), _shot(2, 3)]
    for s in shots:
        s.score = s.smoothed
    fusion.smooth(shots, 0.25)
    assert abs(shots[1].smoothed - 0.9 / 1.5) < 1e-9
    assert abs(shots[0].smoothed - 0.25 * 0.9 / 1.25) < 1e-9


def test_short_unflagged_shot_is_bridged_into_one_segment():
    shots = [_shot(0, 4, 0.8), _shot(4, 6), _shot(6, 10, 0.8)]
    segs = fusion.build_segments(shots, CFG, LOW_BAR)
    assert [(s.start_ms, s.end_ms) for s in segs] == [(0, 10_500)]
    assert segs[0].shots == [0, 2]


def test_long_intercut_shot_splits_the_segment_and_stays_unflagged():
    # Bedroom, 5 s of another storyline, bedroom again: two segments, the middle shot untouched.
    shots = [_shot(0, 4, 0.8), _shot(4, 9), _shot(9, 13, 0.8)]
    segs = fusion.build_segments(shots, CFG, LOW_BAR)
    assert [(s.start_ms, s.end_ms) for s in segs] == [(0, 4_500), (8_500, 13_500)]
    covered = fusion.shot_overlap((4_000, 9_000), [(s.start_ms, s.end_ms) for s in segs])
    assert covered < 0.5


def test_padding_is_clamped_to_the_title():
    shots = [_shot(0, 3, 0.8)]
    segs = fusion.build_segments(shots, CFG, LOW_BAR, duration_ms=3_200)
    assert (segs[0].start_ms, segs[0].end_ms) == (0, 3_200)


def test_segment_shorter_than_minimum_is_dropped():
    assert fusion.build_segments([_shot(10, 10.4, 0.9)], CFG, LOW_BAR) == []


def test_severity_is_the_group_with_most_duration_weighted_share():
    shots = [_shot(0, 2, 0.8, "high"), _shot(2, 10, 0.8, "low")]
    assert fusion.severity_of(shots, [0, 1]) == ("low", "sex")


def test_sound_tag_lifts_a_kissing_scene_to_low():
    shots = [_shot(0, 4, 0.8, "minimal")]
    assert fusion.severity_of(shots, [0]) == ("minimal", "sex")
    shots[0].sound_tag = True
    assert fusion.severity_of(shots, [0]) == ("low", "sex")


def test_no_visual_evidence_reads_as_implied():
    s = Shot(0, 4000, subtitle=1.0)
    assert fusion.severity_of([s], [0]) == ("medium", "sex")


def test_assault_is_always_high_and_pending_review():
    shots = [_shot(0, 5, 0.95, fusion.ASSAULT)]
    segs = fusion.build_segments(shots, CFG, LOW_BAR)
    assert (segs[0].severity, segs[0].label, segs[0].state) == ("high", fusion.ASSAULT, fusion.STATE_PENDING)


def test_decide_state_uses_auto_and_review_thresholds_per_severity():
    t = DEFAULT_THRESHOLDS
    assert fusion.decide_state("high", "sex", 0.80, t) == fusion.STATE_ACTIVE
    assert fusion.decide_state("high", "sex", 0.50, t) == fusion.STATE_PENDING
    assert fusion.decide_state("high", "sex", 0.30, t) is None
    assert fusion.decide_state("high", fusion.ASSAULT, 0.99, t) == fusion.STATE_PENDING


def test_overlapping_padded_segments_merge_keeping_the_stronger_severity():
    a = fusion.Segment(0, 5000, [0], "low", "sex", 0.5, fusion.STATE_PENDING, {"visual": 0.5, "subtitle_hits": ["a"]})
    b = fusion.Segment(4800, 9000, [1], "high", "sex", 0.8, fusion.STATE_ACTIVE, {"visual": 0.8, "subtitle_hits": ["b"]})
    merged = fusion._merge_overlaps([a, b])
    assert len(merged) == 1
    m = merged[0]
    assert (m.start_ms, m.end_ms, m.severity, m.state, m.confidence) == (0, 9000, "high", fusion.STATE_ACTIVE, 0.8)
    assert m.signals["subtitle_hits"] == ["a", "b"]


def test_peak_times_are_spread_and_sorted():
    shots = [_shot(0, 4, 0.9), _shot(4, 8, 0.8), _shot(8, 12, 0.7)]
    for i, s in enumerate(shots):
        s.peak_ms = i * 4000 + 1000
    assert fusion.peak_times(shots, [0, 1, 2], count=2) == [1000, 5000]


def test_shot_overlap_handles_overlapping_spans():
    assert fusion.shot_overlap((0, 10), [(0, 6), (4, 8)]) == 0.8
    assert fusion.shot_overlap((5, 5), [(0, 10)]) == 0.0


def test_thresholds_are_clamped_and_review_never_above_auto():
    t = normalize_thresholds({"high": {"auto": 1.7, "review": 0.9}, "low": {"auto": 0.5, "review": 0.8},
                              "sexual_assault": {"auto": 0.1, "review": "x"}})
    assert t["high"] == {"auto": 1.0, "review": 0.9}
    assert t["low"] == {"auto": 0.5, "review": 0.5}
    assert "auto" not in t["sexual_assault"]
    assert t["sexual_assault"]["review"] == DEFAULT_THRESHOLDS["sexual_assault"]["review"]
