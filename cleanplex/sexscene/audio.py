"""Audio signal: breathing / moaning / sighing events per 1 s window, from PANNs CNN14 (AudioSet).

Optional. Needs `torch` and `panns-inference` (Docker build arg SEXSCENE_AUDIO=1); without them,
or with audio.enabled false, `available()` is False and the detector drops the signal. The CNN14
checkpoint (~330 MB) and AudioSet label list are downloaded once into <data dir>/models/panns.
GPU use is small (~0.5 GB at batch 32) and released after each title, so it fits beside Plex
transcoding on a 6 GB card. Blocking throughout: run inside asyncio.to_thread.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from ..logger import get_logger
from .fusion import Shot

logger = get_logger(__name__)

SAMPLE_RATE = 32000  # CNN14 was trained on 32 kHz mono
_CHECKPOINT_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
_LABELS_URL = "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv"
_CHECKPOINT = "Cnn14_mAP=0.431.pth"
_MIN_CHECKPOINT_BYTES = 300_000_000  # a partial download is smaller


def available(cfg: dict) -> bool:
    if not (cfg.get("audio") or {}).get("enabled", True):
        return False
    try:
        import torch  # noqa: F401 — only probing that the optional extra is installed
        import panns_inference  # noqa: F401 — same
    except Exception:
        return False
    return True


def _download(url: str, target: Path) -> None:
    import httpx

    tmp = target.with_suffix(target.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    tmp.replace(target)


def _ensure_files(models_dir: Path) -> Path:
    """Checkpoint path, after making sure it and the label list exist.

    panns_inference reads its label list from ~/panns_data at import time and would fetch it with
    wget, which the image does not have, so the list is put there first.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    labels = Path.home() / "panns_data" / "class_labels_indices.csv"
    if not labels.is_file():
        labels.parent.mkdir(parents=True, exist_ok=True)
        _download(_LABELS_URL, labels)
    ckpt = models_dir / _CHECKPOINT
    if not ckpt.is_file() or ckpt.stat().st_size < _MIN_CHECKPOINT_BYTES:
        logger.info("Downloading the PANNs CNN14 checkpoint to %s", ckpt)
        _download(_CHECKPOINT_URL, ckpt)
    return ckpt


def event_scores(file_path: str, cfg: dict, models_dir: Path, ffmpeg: str = "ffmpeg") -> list[tuple[int, float]]:
    """[(window start ms, score)] for every window: the largest probability among the configured events."""
    import torch
    from panns_inference import AudioTagging, labels

    acfg = cfg.get("audio") or {}
    window = max(0.25, float(acfg.get("window_s", 1.0)))
    batch_size = max(1, int(acfg.get("batch_size", 32)))
    device = str(acfg.get("device", "cuda"))
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    wanted = {str(e).lower() for e in acfg.get("events") or []}
    idx = [i for i, name in enumerate(labels) if name.lower() in wanted]
    if not idx:
        logger.warning("Sex-scene audio: none of the configured events is an AudioSet class; skipping")
        return []

    model = AudioTagging(checkpoint_path=str(_ensure_files(models_dir)), device=device)
    win = int(SAMPLE_RATE * window)
    out: list[tuple[int, float]] = []
    proc = subprocess.Popen(
        [ffmpeg, "-loglevel", "error", "-i", file_path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-f", "f32le", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    try:
        n = 0
        chunk_bytes = win * 4 * batch_size
        while True:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            samples = np.frombuffer(raw[: len(raw) // 4 * 4], dtype=np.float32)
            count = len(samples) // win
            if count == 0:
                break
            batch = samples[: count * win].reshape(count, win)
            with torch.no_grad():
                clipwise, _ = model.inference(batch)
            for row in np.asarray(clipwise):
                out.append((int(n * window * 1000), float(row[idx].max())))
                n += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return out


def apply_to_shots(shots: list[Shot], windows: list[tuple[int, float]], window_ms: int = 1000) -> None:
    """Each shot's audio score: the largest window score overlapping it (0 when none overlaps)."""
    j = 0
    for s in shots:
        s.audio = 0.0
        while j < len(windows) and windows[j][0] + window_ms <= s.start_ms:
            j += 1
        k = j
        while k < len(windows) and windows[k][0] < s.end_ms:
            s.audio = max(s.audio, windows[k][1])
            k += 1
