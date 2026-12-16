"""One decode pass per title: shot boundaries (PySceneDetect content detector) plus SigLIP frame scores.

ffmpeg decodes the file once, downscaled (320 px wide) and resampled to a fixed rate (12 fps),
into raw BGR frames on a pipe. Every frame goes to PySceneDetect's ContentDetector; one frame per
second (visual.sample_fps) is batched to the SigLIP scorer as it arrives, so no frames pile up in
memory. Blocking: run inside asyncio.to_thread.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np

from ..logger import get_logger
from .fusion import Shot

logger = get_logger(__name__)


@dataclass
class DecodeResult:
    shots: list[Shot]
    frames: list[tuple[int, dict[str, float]]] = field(default_factory=list)  # (ms, group shares)
    duration_ms: int = 0
    decode_s: float = 0.0
    visual_s: float = 0.0


def probe_size(file_path: str, ffprobe: str = "ffprobe") -> tuple[int, int, int]:
    """(width, height, duration ms) of the first video stream; display aspect applied to the width."""
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,sample_aspect_ratio:format=duration", "-of", "json", file_path],
        capture_output=True, timeout=60, check=True,
    ).stdout
    info = json.loads(out or b"{}")
    st = (info.get("streams") or [{}])[0]
    w, h = int(st.get("width") or 0), int(st.get("height") or 0)
    sar = str(st.get("sample_aspect_ratio") or "1:1")
    try:
        num, den = (int(x) for x in sar.split(":"))
        if num > 0 and den > 0:
            w = round(w * num / den)
    except ValueError:
        pass
    duration = float((info.get("format") or {}).get("duration") or 0)
    if not w or not h:
        raise RuntimeError(f"no video stream in {file_path}")
    return w, h, int(duration * 1000)


class _Detector:
    """PySceneDetect's ContentDetector fed frame by frame, across its 0.6.x signature change.

    0.6.0-0.6.3 take process_frame(frame_num, img); 0.6.4+ take process_frame(timecode, img) and
    return FrameTimecodes. Either way this yields cut positions as frame numbers.
    """

    def __init__(self, fps: float, threshold: float, min_frames: int):
        from scenedetect import FrameTimecode
        from scenedetect.detectors import ContentDetector

        self._tc = FrameTimecode
        self.fps = fps
        self.det = ContentDetector(threshold=threshold, min_scene_len=max(1, min_frames))
        first = list(inspect.signature(self.det.process_frame).parameters)[0]
        self._timecode = first != "frame_num"

    def _arg(self, n: int):
        return self._tc(n, self.fps) if self._timecode else n

    @staticmethod
    def _frames(cuts) -> list[int]:
        # 0.7 deprecates get_frames() for the frame_num property; 0.6.x has only get_frames().
        out = []
        for c in cuts or []:
            if hasattr(c, "frame_num"):
                out.append(int(c.frame_num))
            elif hasattr(c, "get_frames"):
                out.append(int(c.get_frames()))
            else:
                out.append(int(c))
        return out

    def feed(self, n: int, img: np.ndarray) -> list[int]:
        return self._frames(self.det.process_frame(self._arg(n), img))

    def finish(self, n: int) -> list[int]:
        post = getattr(self.det, "post_process", None)
        return self._frames(post(self._arg(n))) if post else []


def shots_from_cuts(cut_ms: list[int], duration_ms: int) -> list[Shot]:
    """Consecutive shots between cut points (0 and the end added; duplicates and out-of-range dropped)."""
    edges = sorted({0, duration_ms, *(c for c in cut_ms if 0 < c < duration_ms)})
    return [Shot(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def attach_frames(shots: list[Shot], frames: list[tuple[int, dict[str, float]]]) -> None:
    """Give each shot the group shares of its peak frame: the sampled frame with the largest positive share.

    A shot shorter than the sampling interval may hold no sampled frame; it takes the nearest frame
    instead, so a quick insert shot is judged by what is on screen around it rather than as zero.
    """
    from .fusion import POSITIVE_GROUPS

    if not frames:
        return
    times = [t for t, _ in frames]
    j = 0
    for s in shots:
        while j < len(frames) and times[j] < s.start_ms:
            j += 1
        inside = []
        k = j
        while k < len(frames) and times[k] < s.end_ms:
            inside.append(frames[k])
            k += 1
        if not inside:
            mid = (s.start_ms + s.end_ms) // 2
            nearest = min(range(len(frames)), key=lambda i: abs(times[i] - mid))
            inside = [frames[nearest]]
        t, groups = max(inside, key=lambda f: sum(f[1].get(g, 0.0) for g in POSITIVE_GROUPS))
        s.groups = dict(groups)
        s.peak_ms = t


def decode(file_path: str, cfg: dict, scorer, ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> DecodeResult:
    """Decode once: shots from the content detector, and SigLIP group shares at visual.sample_fps."""
    scfg = cfg.get("shots") or {}
    fps = float(scfg.get("decode_fps", 12))
    width = int(scfg.get("width", 320)) // 2 * 2
    src_w, src_h, duration_ms = probe_size(file_path, ffprobe)
    height = max(2, round(width * src_h / src_w / 2) * 2)
    sample_every_ms = 1000.0 / max(0.05, float((cfg.get("visual") or {}).get("sample_fps", 1.0)))
    detector = _Detector(fps, float(scfg.get("threshold", 27.0)),
                         round(float(scfg.get("min_shot_ms", 600)) / 1000 * fps))

    def run(hw: bool) -> DecodeResult:
        cmd = [ffmpeg, "-loglevel", "error", *(["-hwaccel", "auto"] if hw else []), "-i", file_path,
               "-map", "0:v:0", "-vf", f"fps={fps},scale={width}:{height}",
               "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        frame_bytes = width * height * 3
        cuts: list[int] = []
        frames: list[tuple[int, dict[str, float]]] = []
        batch: list[np.ndarray] = []
        batch_ms: list[int] = []
        next_sample = 0.0
        n = 0
        visual_s = 0.0
        started = time.monotonic()

        def flush():
            nonlocal visual_s
            if batch:
                t0 = time.monotonic()
                frames.extend(zip(batch_ms, scorer.score(batch)))
                visual_s += time.monotonic() - t0
                batch.clear()
                batch_ms.clear()

        try:
            while True:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                img = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
                cuts += detector.feed(n, img)
                t_ms = n * 1000.0 / fps
                if t_ms >= next_sample:
                    batch.append(img.copy())
                    batch_ms.append(int(t_ms))
                    next_sample += sample_every_ms
                    if len(batch) >= scorer.batch_size:
                        flush()
                n += 1
            flush()
            cuts += detector.finish(n)
        finally:
            proc.stdout.close()
            err = proc.stderr.read().decode(errors="replace")[-400:]
            proc.stderr.close()
            code = proc.wait()
        if n == 0:
            raise RuntimeError(f"ffmpeg decoded no frames (exit {code}): {err.strip()}")
        end_ms = max(duration_ms, int(n * 1000 / fps))
        shots = shots_from_cuts([int(c * 1000 / fps) for c in cuts], end_ms)
        attach_frames(shots, frames)
        return DecodeResult(shots, frames, end_ms, time.monotonic() - started - visual_s, visual_s)

    hw = bool(scfg.get("hw_decode", True))
    try:
        return run(hw)
    except RuntimeError:
        if not hw:
            raise
        logger.info("Sex-scene decode: hardware decoding failed for %s, retrying in software", file_path)
        return run(False)
