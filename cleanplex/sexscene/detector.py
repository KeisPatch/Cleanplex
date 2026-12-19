"""Runs the sex-scene detector on one title version and (unless dry run) writes its segments.

Pipeline: one decode pass (shots + SigLIP frame scores), subtitles, optional audio events, fusion
into segments, the dialogue check (blank or skip), thumbnails, then db.replace_sexscene_segments.
Timings per stage are logged and recorded in sexscene_runs.
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import database as db
from .. import events, siglip_detector
from ..logger import get_logger
from . import audio, dialogue, fusion, settings, shots, subs, visual

logger = get_logger(__name__)

DETECTOR_ID = "sexscene-v1"
THUMBS_PER_SEGMENT = 4


@dataclass
class RunResult:
    plex_guid: str
    version_id: int
    title: str
    file_path: str
    duration_ms: int
    shots: list[fusion.Shot]
    segments: list[dict]
    timings: dict[str, float] = field(default_factory=dict)
    subtitle_source: str = ""
    audio_used: bool = False


def _bins() -> tuple[str, str]:
    from .. import frame_extractor, subtitle_scanner

    return frame_extractor._FFMPEG_BIN, subtitle_scanner._FFPROBE_BIN


def thumbnails_dir() -> Path:
    # Apart from scanner.THUMBNAILS_DIR: the orphan sweep never sees these; replace_sexscene_segments
    # hands back the files it stops using and run_title deletes them.
    return settings.data_dir() / "sexscene" / "thumbs"


def extract_thumbnail(file_path: str, offset_ms: int, out: Path, width: int = 480) -> bool:
    """Write one JPEG frame at offset_ms; blocking (call via asyncio.to_thread)."""
    ffmpeg, _ = _bins()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [ffmpeg, "-loglevel", "error", "-y", "-ss", f"{offset_ms / 1000:.3f}", "-i", file_path,
             "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "4", str(out)],
            capture_output=True, timeout=60, check=True,
        )
        return out.is_file()
    except Exception as exc:
        logger.debug("Thumbnail at %d ms failed for %s: %s", offset_ms, file_path, exc)
        return False


async def resolve_version(plex_guid: str, version_id: int | None) -> dict | None:
    if version_id:
        return await db.get_title_version(version_id)
    versions = await db.get_title_versions(plex_guid)
    return await db.get_title_version(versions[0]["id"]) if versions else None


async def _synopsis(rating_key: str) -> str:
    if not rating_key:
        return ""
    try:
        from ..plex_client import get_client

        return await get_client().get_synopsis(rating_key)
    except Exception as exc:
        logger.debug("No synopsis for rating key %s: %s", rating_key, exc)
        return ""


async def analyze(
    plex_guid: str,
    version_id: int | None = None,
    *,
    cfg: dict | None = None,
    thresholds: dict | None = None,
    use_audio: bool | None = None,
    use_llm: bool = True,
    synopsis: str | None = None,
) -> RunResult:
    """Run every stage and return the segments it would write; writes nothing."""
    version = await resolve_version(plex_guid, version_id)
    if version is None:
        raise LookupError(f"no media version for {plex_guid}")
    if len(db._json_list(version.get("part_files"))) > 1:
        # Multi-part rips need per-part time offsets; out of scope for the prototype.
        raise ValueError("multi-part titles are not supported yet")
    file_path = version["file_path"]
    vid = int(version["version_id"])
    title = version.get("title") or plex_guid
    cfg = cfg if cfg is not None else await asyncio.to_thread(settings.load_config)
    thresholds = thresholds if thresholds is not None else await settings.get_thresholds()
    timings: dict[str, float] = {}
    started = time.monotonic()

    if not await siglip_detector.ensure_models_async():
        raise RuntimeError("SigLIP model files are missing and could not be downloaded")
    ffmpeg, ffprobe = _bins()

    def _decode():
        try:
            return shots.decode(file_path, cfg, visual.FrameScorer(cfg), ffmpeg, ffprobe)
        finally:
            visual.release()

    decoded = await asyncio.to_thread(_decode)
    timings["decode_s"] = round(decoded.decode_s, 1)
    timings["visual_s"] = round(decoded.visual_s, 1)
    shot_list = decoded.shots

    t0 = time.monotonic()
    cues, sub_source = await subs.load_cues(file_path)
    subs.apply_to_shots(shot_list, subs.classify_cues(cues, cfg), cfg)
    timings["subtitles_s"] = round(time.monotonic() - t0, 1)

    audio_used = False
    want_audio = use_audio if use_audio is not None else True
    if want_audio and audio.available(cfg):
        t0 = time.monotonic()
        try:
            windows = await asyncio.to_thread(
                audio.event_scores, file_path, cfg, settings.data_dir() / "models" / "panns", ffmpeg
            )
            window_ms = int(float((cfg.get("audio") or {}).get("window_s", 1.0)) * 1000)
            audio.apply_to_shots(shot_list, windows, window_ms)
            audio_used = bool(windows)
        except Exception as exc:
            logger.warning("Sex-scene audio signal failed for '%s'; continuing without it: %s", title, exc)
        timings["audio_s"] = round(time.monotonic() - t0, 1)

    fcfg = cfg.get("fusion") or {}
    fusion.fuse(shot_list, fcfg.get("weights") or {}, have_subtitles=bool(cues), have_audio=audio_used)
    fusion.smooth(shot_list, float(fcfg.get("smoothing", 0.25)))
    found = fusion.build_segments(shot_list, fcfg, thresholds, decoded.duration_ms)

    t0 = time.monotonic()
    if synopsis is None and found:
        synopsis = await _synopsis(version.get("rating_key") or "")
    out: list[dict] = []
    for seg in found:
        lines = subs.dialogue_in(cues, seg.start_ms, seg.end_ms)
        action, reason = await dialogue.decide(
            version_id=vid, start_ms=seg.start_ms, end_ms=seg.end_ms, lines=lines,
            synopsis=synopsis or "", title=title, cfg=cfg, use_llm=use_llm,
        )
        out.append({
            "start_ms": seg.start_ms,
            "end_ms": seg.end_ms,
            "confidence": seg.confidence,
            "severity": seg.severity,
            "label": seg.label,
            "labels": seg.label,
            "state": seg.state,
            "action": action,
            "reason": reason,
            "blank_pending": action == dialogue.ACTION_BLANK,
            "signals": {**seg.signals, "dialogue_words": dialogue.word_count(lines)},
            "thumb_times": fusion.peak_times(shot_list, seg.shots, THUMBS_PER_SEGMENT),
            "detector": DETECTOR_ID,
        })
    timings["dialogue_s"] = round(time.monotonic() - t0, 1)
    timings["total_s"] = round(time.monotonic() - started, 1)
    return RunResult(plex_guid, vid, title, file_path, decoded.duration_ms, shot_list, out, timings,
                     sub_source, audio_used)


async def run_title(
    plex_guid: str,
    version_id: int | None = None,
    *,
    dry_run: bool = False,
    use_audio: bool | None = None,
    use_llm: bool = True,
) -> RunResult | None:
    """Analyze a title and, unless dry_run, replace its sex-scene segments. None if it failed (logged)."""
    started = time.monotonic()
    try:
        result = await analyze(plex_guid, version_id, use_audio=use_audio, use_llm=use_llm)
    except Exception as exc:
        logger.warning("Sex-scene detector failed for %s: %s", plex_guid, exc)
        if not dry_run and version_id:
            await db.record_sexscene_run(version_id, plex_guid, 0, time.monotonic() - started, str(exc))
        return None
    t = result.timings
    logger.info(
        "Sex-scene %s'%s': %d shot(s), %d segment(s) (%d pending review) in %.0f s "
        "[decode %.0f s, visual %.0f s, subtitles %.0f s, audio %s, dialogue %.0f s]",
        "(dry run) " if dry_run else "", result.title, len(result.shots), len(result.segments),
        sum(1 for s in result.segments if s["state"] == fusion.STATE_PENDING), t.get("total_s", 0),
        t.get("decode_s", 0), t.get("visual_s", 0), t.get("subtitles_s", 0),
        f"{t['audio_s']:.0f} s" if "audio_s" in t else "off", t.get("dialogue_s", 0),
    )
    if dry_run:
        return result

    folder = thumbnails_dir() / str(result.version_id)
    for seg in result.segments:
        thumbs = []
        for i, ms in enumerate(seg["thumb_times"]):
            path = folder / f"{seg['start_ms']}_{i}.jpg"
            if await asyncio.to_thread(extract_thumbnail, result.file_path, ms, path):
                thumbs.append(str(path))
        seg["thumbs"] = thumbs
        seg["thumbnail_path"] = thumbs[0] if thumbs else None
        seg["thumbnail_ms"] = seg["thumb_times"][0] if thumbs else None
    _, unused = await db.replace_sexscene_segments(
        result.plex_guid, result.title, result.segments, version_id=result.version_id
    )
    keep = {p for s in result.segments for p in s.get("thumbs", [])}
    for path in set(unused) - keep:
        Path(path).unlink(missing_ok=True)
    await db.record_sexscene_run(result.version_id, result.plex_guid, len(result.segments), t.get("total_s", 0))
    # Its scenes are a vote in the agreement rule, and its own segments act only where a nudity detector
    # agrees: re-derive the gate now that they exist.
    from .. import nudity_gate
    await nudity_gate.evaluate_titles([result.plex_guid])
    events.publish("segments_changed", guid=result.plex_guid)
    return result


# ── Queue for newly added titles ──────────────────────────────────────────────
# Like subtitle_scanner's step: one worker, never awaited by the scanner, a title queued twice runs once.
_pending: dict[tuple[str, int], None] = {}
_worker: asyncio.Task | None = None


def schedule(plex_guid: str, version_id: int | None = None) -> None:
    """Queue a version for the detector in the background; no-op unless SEXSCENE_DETECTOR is on."""
    global _worker
    if not settings.enabled():
        return
    _pending[(plex_guid, version_id or 0)] = None
    if _worker is None or _worker.done():
        _worker = asyncio.get_running_loop().create_task(_drain(), name="sexscene")


async def _drain() -> None:
    while _pending:
        plex_guid, vid = next(iter(_pending))
        del _pending[(plex_guid, vid)]
        try:
            await run_title(plex_guid, vid or None)
        except Exception as exc:  # one bad file must not stop the queue
            logger.warning("Sex-scene run failed for %s: %s", plex_guid, exc)


async def wait_until_idle() -> None:
    while _worker is not None and not _worker.done():
        await asyncio.wait({_worker})
