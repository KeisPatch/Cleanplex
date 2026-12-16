"""Evaluation harness: run the detector on ground-truth titles and score it at shot level.

truth.yaml (a list, or a mapping with a `titles` list):

    titles:
      - title: Some Film
        plex_guid: plex://movie/5d77...
        scenes:
          - {start: "1:02:03", end: "1:03:40", severity: medium, note: "bedroom, implied"}
          - "1:20:00-1:20:30 low kissing on the bed"     # short form: range, severity, note
      - title: A Clean Film
        plex_guid: plex://movie/5d78...
        scenes: []

Times are H:MM:SS(.mmm), MM:SS or plain seconds. Severity is high, medium, low, minimal or
sexual_assault.

A shot is truth-positive when at least half of it lies inside a truth scene, and predicted-positive
when at least half of it lies inside a detected segment (active or pending review; active-only
figures are reported too). Precision and recall are counted over shots, per title and overall.
False positives and negatives are listed as runs of adjacent shots, with a thumbnail of each saved
to <data dir>/eval/<run>/.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from . import detector, fusion, settings

VALID_SEVERITIES = (*fusion.SEVERITIES, fusion.ASSAULT)
_RANGE_RE = re.compile(r"^\s*([\d:.]+)\s*[-–]\s*([\d:.]+)\s*(\w+)?\s*(.*)$")


def parse_time(value) -> int:
    """Milliseconds from H:MM:SS(.mmm), MM:SS or seconds (int, float or numeric string)."""
    if isinstance(value, (int, float)):
        return int(round(float(value) * 1000))
    text = str(value).strip()
    parts = text.split(":")
    if not 1 <= len(parts) <= 3 or not all(parts):
        raise ValueError(f"bad time {value!r}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return int(round(seconds * 1000))


@dataclass
class TruthScene:
    start_ms: int
    end_ms: int
    severity: str
    note: str = ""


@dataclass
class TruthTitle:
    title: str
    plex_guid: str
    scenes: list[TruthScene] = field(default_factory=list)


def _scene(raw) -> TruthScene:
    if isinstance(raw, str):
        m = _RANGE_RE.match(raw)
        if not m:
            raise ValueError(f"bad scene {raw!r}; expected 'start-end severity note'")
        raw = {"start": m.group(1), "end": m.group(2), "severity": m.group(3) or "medium", "note": m.group(4)}
    severity = str(raw.get("severity", "medium")).strip().lower()
    if severity not in VALID_SEVERITIES:
        raise ValueError(f"unknown severity {severity!r}")
    start, end = parse_time(raw["start"]), parse_time(raw["end"])
    if end <= start:
        raise ValueError(f"scene ends before it starts: {raw}")
    return TruthScene(start, end, severity, str(raw.get("note") or "").strip())


def load_truth(path: Path) -> list[TruthTitle]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    items = data.get("titles", []) if isinstance(data, dict) else data or []
    titles = []
    for item in items:
        if not item.get("plex_guid"):
            raise ValueError(f"title without plex_guid: {item.get('title')!r}")
        titles.append(TruthTitle(
            title=str(item.get("title") or item["plex_guid"]),
            plex_guid=str(item["plex_guid"]),
            scenes=[_scene(s) for s in item.get("scenes") or []],
        ))
    return titles


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        self.tn += other.tn

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None


@dataclass
class ErrorSpan:
    kind: str           # "FP" or "FN"
    start_ms: int
    end_ms: int
    shots: int
    detail: str         # FP: severity/state/confidence of the segment; FN: truth severity and note
    thumb_ms: int
    thumbnail: str = ""


@dataclass
class TitleReport:
    title: str
    plex_guid: str
    shots: int = 0
    counts: Counts = field(default_factory=Counts)
    counts_active: Counts = field(default_factory=Counts)
    severity_match: int = 0
    severity_total: int = 0
    segments: list[dict] = field(default_factory=list)
    errors: list[ErrorSpan] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    error: str = ""


def score_title(
    truth: TruthTitle,
    shot_spans: list[tuple[int, int]],
    shot_peaks: list[int | None],
    segments: list[dict],
) -> TitleReport:
    """Shot-level counts, severity agreement and FP/FN spans for one title (pure)."""
    report = TitleReport(truth.title, truth.plex_guid, shots=len(shot_spans), segments=segments)
    truth_spans = [(s.start_ms, s.end_ms) for s in truth.scenes]
    pred_all = [(s["start_ms"], s["end_ms"]) for s in segments]
    pred_active = [(s["start_ms"], s["end_ms"]) for s in segments if s["state"] == fusion.STATE_ACTIVE]
    marks: list[str | None] = []
    for i, span in enumerate(shot_spans):
        is_true = fusion.shot_overlap(span, truth_spans) >= 0.5
        is_pred = fusion.shot_overlap(span, pred_all) >= 0.5
        is_pred_active = fusion.shot_overlap(span, pred_active) >= 0.5
        for counts, pred in ((report.counts, is_pred), (report.counts_active, is_pred_active)):
            if is_true and pred:
                counts.tp += 1
            elif pred:
                counts.fp += 1
            elif is_true:
                counts.fn += 1
            else:
                counts.tn += 1
        marks.append("FP" if is_pred and not is_true else "FN" if is_true and not is_pred else None)
        if is_true and is_pred:
            scene = _covering(truth.scenes, span, lambda s: (s.start_ms, s.end_ms))
            seg = _covering(segments, span, lambda s: (s["start_ms"], s["end_ms"]))
            if scene and seg:
                report.severity_total += 1
                truth_label = fusion.ASSAULT if scene.severity == fusion.ASSAULT else "sex"
                if seg["label"] == truth_label and (truth_label == fusion.ASSAULT or seg["severity"] == scene.severity):
                    report.severity_match += 1
    # Adjacent shots with the same mark become one span.
    i = 0
    while i < len(marks):
        kind = marks[i]
        if kind is None:
            i += 1
            continue
        j = i
        while j + 1 < len(marks) and marks[j + 1] == kind:
            j += 1
        start, end = shot_spans[i][0], shot_spans[j][1]
        mid = (start + end) // 2
        peak = next((p for p in shot_peaks[i:j + 1] if p is not None), None)
        if kind == "FP":
            seg = _covering(segments, (start, end), lambda s: (s["start_ms"], s["end_ms"]))
            detail = (f"{seg['label']}/{seg['severity']} {seg['state']} conf {seg['confidence']:.2f}"
                      if seg else "segment")
        else:
            scene = _covering(truth.scenes, (start, end), lambda s: (s.start_ms, s.end_ms))
            detail = f"{scene.severity}: {scene.note}" if scene else "truth"
        report.errors.append(ErrorSpan(kind, start, end, j - i + 1, detail, peak if peak is not None else mid))
        i = j + 1
    return report


def _covering(items, span, bounds):
    """The item overlapping `span` the most, or None."""
    best, best_overlap = None, 0
    for item in items:
        s, e = bounds(item)
        overlap = min(e, span[1]) - max(s, span[0])
        if overlap > best_overlap:
            best, best_overlap = item, overlap
    return best


def fmt_ms(ms: int) -> str:
    s = ms // 1000
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def _pct(value: float | None) -> str:
    return "  n/a" if value is None else f"{value * 100:5.1f}%"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")[:60] or "title"


def format_report(reports: list[TitleReport], total: Counts, total_active: Counts, run_dir: Path) -> str:
    lines = [f"Sex-scene eval — {run_dir}", ""]
    header = f"{'title':40} {'shots':>6} {'TP':>5} {'FP':>5} {'FN':>5} {'prec':>7} {'recall':>7}  {'act.prec':>8} {'act.rec':>7}  sev   time"
    lines += [header, "-" * len(header)]
    for r in reports:
        if r.error:
            lines.append(f"{r.title[:40]:40} ERROR: {r.error}")
            continue
        c, a = r.counts, r.counts_active
        sev = f"{r.severity_match}/{r.severity_total}" if r.severity_total else "-"
        lines.append(
            f"{r.title[:40]:40} {r.shots:6d} {c.tp:5d} {c.fp:5d} {c.fn:5d} {_pct(c.precision):>7} "
            f"{_pct(c.recall):>7}  {_pct(a.precision):>8} {_pct(a.recall):>7}  {sev:5} {r.timings.get('total_s', 0):5.0f}s"
        )
    lines += ["-" * len(header),
              f"{'OVERALL':40} {'':6} {total.tp:5d} {total.fp:5d} {total.fn:5d} {_pct(total.precision):>7} "
              f"{_pct(total.recall):>7}  {_pct(total_active.precision):>8} {_pct(total_active.recall):>7}", ""]
    lines.append("prec/recall: active + pending review; act.*: active only; sev: severity agreement on true-positive shots")
    for r in reports:
        if not r.errors and not r.segments:
            continue
        lines += ["", f"== {r.title}"]
        for seg in r.segments:
            lines.append(
                f"  segment {fmt_ms(seg['start_ms'])}-{fmt_ms(seg['end_ms'])} {seg['label']}/{seg['severity']} "
                f"{seg['state']} conf {seg['confidence']:.2f} action {seg['action']} ({seg['reason']})"
            )
        for e in r.errors:
            lines.append(f"  {e.kind} {fmt_ms(e.start_ms)}-{fmt_ms(e.end_ms)} ({e.shots} shot(s)) {e.detail}"
                         + (f"  [{e.thumbnail}]" if e.thumbnail else ""))
    return "\n".join(lines)


async def run_eval(
    truth_path: Path,
    *,
    run_name: str | None = None,
    write: bool = False,
    use_audio: bool | None = None,
    use_llm: bool = True,
    thumbnails: bool = True,
) -> tuple[list[TitleReport], Path]:
    """Run the detector on every truth title, score it, save thumbnails and a report; return both.

    Nothing is written to the segments table unless `write` is set (then each title's segments are
    replaced exactly as a normal run would).
    """
    truth = load_truth(truth_path)
    run_name = run_name or time.strftime("%Y%m%d-%H%M%S")
    run_dir = settings.data_dir() / "eval" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = await asyncio.to_thread(settings.load_config)
    thresholds = await settings.get_thresholds()
    reports: list[TitleReport] = []
    total, total_active = Counts(), Counts()
    for t in truth:
        try:
            if write:
                result = await detector.run_title(t.plex_guid, use_audio=use_audio, use_llm=use_llm)
                if result is None:
                    raise RuntimeError("detector failed (see the log)")
            else:
                result = await detector.analyze(t.plex_guid, cfg=cfg, thresholds=thresholds,
                                                use_audio=use_audio, use_llm=use_llm)
        except Exception as exc:
            reports.append(TitleReport(t.title, t.plex_guid, error=str(exc)))
            continue
        report = score_title(
            t, [(s.start_ms, s.end_ms) for s in result.shots], [s.peak_ms for s in result.shots], result.segments
        )
        report.timings = result.timings
        if thumbnails:
            folder = run_dir / _slug(t.title)
            for e in report.errors:
                path = folder / f"{e.kind.lower()}_{fmt_ms(e.start_ms).replace(':', '')}.jpg"
                if await asyncio.to_thread(detector.extract_thumbnail, result.file_path, e.thumb_ms, path):
                    e.thumbnail = str(path)
        total.add(report.counts)
        total_active.add(report.counts_active)
        reports.append(report)
    text = format_report(reports, total, total_active, run_dir)
    (run_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    (run_dir / "report.json").write_text(json.dumps({
        "truth": str(truth_path),
        "written": write,
        "config": cfg,
        "thresholds": thresholds,
        "overall": {"all": asdict(total), "active": asdict(total_active),
                    "precision": total.precision, "recall": total.recall,
                    "precision_active": total_active.precision, "recall_active": total_active.recall},
        "titles": [asdict(r) for r in reports],
    }, indent=2, default=str), encoding="utf-8")
    return reports, run_dir
