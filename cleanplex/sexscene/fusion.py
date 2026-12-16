"""Shot-level fusion for the sex-scene detector: signals per shot -> smoothed scores -> segments.

Pure functions only (no I/O), so the decisions the eval harness measures are unit-testable.

Work is per shot, never per scene: a sequence that cuts between a bedroom and another storyline
flags only the bedroom shots, and an unflagged shot longer than `intercut_split_ms` between two
flagged runs splits them into separate segments (intercut protection). Shorter unflagged shots
(a reaction shot, a cutaway to a lamp) are bridged so a scene is not chopped into slivers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Severity groups in the order the existing levels rank them; sexual_assault is a label, not a
# severity: it is always stored as "high" and always goes to review.
SEVERITIES = ("high", "medium", "low", "minimal")
ASSAULT = "sexual_assault"
POSITIVE_GROUPS = (*SEVERITIES, ASSAULT)

STATE_ACTIVE = "active"
STATE_PENDING = "pending_review"


@dataclass
class Shot:
    start_ms: int
    end_ms: int
    # Visual: the probability share per prompt group of the shot's peak frame (the sampled frame
    # with the largest positive share), and when that frame is. Empty when no frame was sampled.
    groups: dict[str, float] = field(default_factory=dict)
    peak_ms: int | None = None
    subtitle: float = 0.0
    subtitle_hits: list[str] = field(default_factory=list)
    sound_tag: bool = False
    audio: float | None = None  # None: the audio signal did not run for this title
    score: float = 0.0          # fused, before smoothing
    smoothed: float = 0.0

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    @property
    def visual(self) -> float:
        return sum(self.groups.get(g, 0.0) for g in POSITIVE_GROUPS)


@dataclass
class Segment:
    start_ms: int
    end_ms: int
    shots: list[int]            # indices of the flagged shots (bridged gap shots excluded)
    severity: str
    label: str                  # "sex" or "sexual_assault"
    confidence: float
    state: str
    signals: dict


def fuse(shots: list[Shot], weights: dict[str, float], *, have_subtitles: bool, have_audio: bool) -> None:
    """Set each shot's fused score: a noisy-OR of the signals, each scaled by its weight.

    score = 1 - (1 - wv*visual) * (1 - ws*subtitles) * (1 - wa*audio). A weight is the most that
    signal can say on its own, so a clear picture alone can reach the auto threshold, a sound tag
    alone ([moaning] over a dark frame) only nudges, and each extra signal adds evidence. A weighted
    mean would instead cap a picture-only scene below auto whenever the title has subtitles that say
    nothing at that moment. A signal that did not run contributes nothing and costs nothing.
    """
    wv = weights.get("visual", 1.0)
    ws = weights.get("subtitles", 0.0) if have_subtitles else 0.0
    wa = weights.get("audio", 0.0) if have_audio else 0.0
    for s in shots:
        miss = (1 - min(1.0, wv * s.visual)) * (1 - min(1.0, ws * s.subtitle)) * (1 - min(1.0, wa * (s.audio or 0.0)))
        s.score = 1 - miss


def smooth(shots: list[Shot], neighbour_weight: float) -> None:
    """Smooth scores across neighbouring shots: (k*prev + own + k*next) / (1 + 2k).

    A lone strong shot in a quiet stretch is pulled down; a quiet shot inside a strong run is lifted.
    The first and last shot use only the neighbour they have.
    """
    k = max(0.0, neighbour_weight)
    n = len(shots)
    for i, s in enumerate(shots):
        value, weight = s.score, 1.0
        if i > 0:
            value += k * shots[i - 1].score
            weight += k
        if i < n - 1:
            value += k * shots[i + 1].score
            weight += k
        s.smoothed = value / weight


def runs(shots: list[Shot], flag_threshold: float, split_ms: int) -> list[list[int]]:
    """Group flagged shots into runs; an unflagged shot longer than split_ms ends a run."""
    out: list[list[int]] = []
    current: list[int] = []
    for i, s in enumerate(shots):
        if s.smoothed >= flag_threshold:
            current.append(i)
        elif current and s.duration_ms > split_ms:
            out.append(current)
            current = []
    if current:
        out.append(current)
    return out


def severity_of(shots: list[Shot], idx: list[int]) -> tuple[str, str]:
    """(severity, label) for a run: the positive group holding the most duration-weighted share.

    sexual_assault wins only when it is the largest group; it is then stored as high severity.
    A run whose visual says only "minimal" (kissing) but whose subtitles carry a sound tag such as
    [moaning] is lifted to low: the sound says more is happening than the picture shows.
    """
    totals = dict.fromkeys(POSITIVE_GROUPS, 0.0)
    for i in idx:
        w = max(1, shots[i].duration_ms)
        for g in POSITIVE_GROUPS:
            totals[g] += w * shots[i].groups.get(g, 0.0)
    best = max(POSITIVE_GROUPS, key=lambda g: totals[g])
    if totals[best] <= 0.0:
        # No visual evidence at all (sound or dialogue only): implied.
        return "medium", "sex"
    if best == ASSAULT:
        return "high", ASSAULT
    if best == "minimal" and any(shots[i].sound_tag for i in idx):
        return "low", "sex"
    return best, "sex"


def decide_state(severity: str, label: str, confidence: float, thresholds: dict) -> str | None:
    """active above the severity's auto threshold, pending_review between review and auto, else None.

    sexual_assault is never active on its own: above its review threshold it always waits for a person.
    """
    if label == ASSAULT:
        t = thresholds.get(ASSAULT, {})
        return STATE_PENDING if confidence >= float(t.get("review", 0.0)) else None
    t = thresholds.get(severity, {})
    if confidence >= float(t.get("auto", 1.01)):
        return STATE_ACTIVE
    if confidence >= float(t.get("review", 1.01)):
        return STATE_PENDING
    return None


def build_segments(
    shots: list[Shot],
    cfg: dict,
    thresholds: dict,
    duration_ms: int | None = None,
) -> list[Segment]:
    """Turn scored shots into segments: runs, padding, severity, confidence and state.

    Expects fuse() and smooth() to have run. A run's confidence is the mean smoothed score of its
    flagged shots. Segments below their review threshold are dropped; overlapping padded segments
    of the same label are merged (the higher severity and confidence win).
    """
    flag = float(cfg.get("flag_threshold", 0.35))
    split = int(cfg.get("intercut_split_ms", 3000))
    pad = int(cfg.get("pad_ms", 500))
    min_len = int(cfg.get("min_segment_ms", 1500))
    out: list[Segment] = []
    for idx in runs(shots, flag, split):
        start = max(0, shots[idx[0]].start_ms - pad)
        end = shots[idx[-1]].end_ms + pad
        if duration_ms:
            end = min(end, duration_ms)
        if end - start < min_len:
            continue
        severity, label = severity_of(shots, idx)
        confidence = sum(shots[i].smoothed for i in idx) / len(idx)
        state = decide_state(severity, label, confidence, thresholds)
        if state is None:
            continue
        out.append(Segment(start, end, idx, severity, label, round(confidence, 4), state,
                           signals_of(shots, idx)))
    return _merge_overlaps(out)


_RANK = {s: i for i, s in enumerate(SEVERITIES)}  # high=0 is the strongest


def _merge_overlaps(segments: list[Segment]) -> list[Segment]:
    merged: list[Segment] = []
    for seg in sorted(segments, key=lambda s: s.start_ms):
        prev = merged[-1] if merged else None
        if prev and prev.label == seg.label and seg.start_ms <= prev.end_ms:
            prev.end_ms = max(prev.end_ms, seg.end_ms)
            prev.shots = sorted(set(prev.shots) | set(seg.shots))
            if _RANK[seg.severity] < _RANK[prev.severity]:
                prev.severity = seg.severity
            prev.confidence = max(prev.confidence, seg.confidence)
            if seg.state == STATE_ACTIVE and prev.label != ASSAULT:
                prev.state = STATE_ACTIVE
            for key, value in seg.signals.items():
                if isinstance(value, list):
                    prev.signals[key] = sorted(set(prev.signals.get(key, [])) | set(value))
                elif isinstance(value, (int, float)):
                    prev.signals[key] = max(prev.signals.get(key, 0), value)
        else:
            merged.append(seg)
    return merged


def signals_of(shots: list[Shot], idx: list[int]) -> dict:
    """What fired inside a run, for the review page: peak per signal and the subtitle hits."""
    picked = [shots[i] for i in idx]
    groups = {g: round(max(s.groups.get(g, 0.0) for s in picked), 3) for g in POSITIVE_GROUPS}
    audio = [s.audio for s in picked if s.audio is not None]
    return {
        "visual": round(max(s.visual for s in picked), 3),
        "visual_groups": groups,
        "subtitles": round(max(s.subtitle for s in picked), 3),
        "subtitle_hits": sorted({h for s in picked for h in s.subtitle_hits}),
        "audio": round(max(audio), 3) if audio else None,
        "shots": len(picked),
    }


def peak_times(shots: list[Shot], idx: list[int], count: int = 4) -> list[int]:
    """Up to `count` thumbnail times for a run: the peak frames of its strongest shots, in time order."""
    ranked = sorted(idx, key=lambda i: shots[i].smoothed, reverse=True)
    times: list[int] = []
    for i in ranked:
        s = shots[i]
        t = s.peak_ms if s.peak_ms is not None else (s.start_ms + s.end_ms) // 2
        if all(abs(t - u) > 1000 for u in times):
            times.append(t)
        if len(times) >= count:
            break
    return sorted(times)


def shot_overlap(shot: tuple[int, int], spans: list[tuple[int, int]]) -> float:
    """Share of a shot's duration covered by the given (start, end) spans (spans may overlap)."""
    start, end = shot
    if end <= start:
        return 0.0
    covered = 0
    cursor = start
    for s, e in sorted(spans):
        s, e = max(s, cursor), min(e, end)
        if e > s:
            covered += e - s
            cursor = e
    return covered / (end - start)
