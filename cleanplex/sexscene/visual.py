"""Visual signal: SigLIP zero-shot scores per sampled frame against the sex-scene prompt groups.

Reuses the SigLIP model, tokenizer, prompt-embedding cache and preprocessing of siglip_detector;
only the prompts (from sexscene.yaml) and the grouping differ. One softmax over every prompt, so
the hard negatives ("people hugging", "a hospital bed") compete for the probability; a group's
score is its share. Blocking throughout: run inside asyncio.to_thread.
"""

from __future__ import annotations

import threading

import numpy as np

from .. import ort_runtime, siglip_detector
from ..logger import get_logger
from .fusion import POSITIVE_GROUPS

logger = get_logger(__name__)

_GROUP_ORDER = (*POSITIVE_GROUPS, "negative")
_local = threading.local()


def prompt_table(cfg: dict) -> tuple[list[str], list[str]]:
    """(prompts, group of each prompt) from the visual.prompts section, in a fixed group order."""
    groups = (cfg.get("visual") or {}).get("prompts") or {}
    prompts: list[str] = []
    owners: list[str] = []
    for group in _GROUP_ORDER:
        for phrase in groups.get(group) or []:
            prompts.append(str(phrase))
            owners.append(group)
    return prompts, owners


def preprocess_bgr(frame: np.ndarray) -> np.ndarray:
    """A decoded BGR frame as SigLIP's (3, 224, 224) input: padded square, as siglip_detector.preprocess."""
    import cv2

    h, w = frame.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    mat = cv2.copyMakeBorder(frame, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT)
    mat = cv2.resize(mat, (siglip_detector.IMAGE_SIZE, siglip_detector.IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(mat, cv2.COLOR_BGR2RGB).astype(np.float32)
    return (rgb / 127.5 - 1.0).transpose(2, 0, 1)


def _vision_session(use_gpu: bool):
    """This thread's vision session; CUDA only when asked for and onnxruntime-gpu provides it."""
    key = "gpu" if use_gpu else "cpu"
    sessions = getattr(_local, "sessions", None)
    if sessions is None:
        sessions = _local.sessions = {}
    if key not in sessions:
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        elif use_gpu:
            logger.info("Sex-scene visual: CUDA asked for but onnxruntime has no CUDA provider; using the CPU")
        sessions[key] = ort.InferenceSession(
            str(siglip_detector.SIGLIP_DIR / "vision_model.onnx"),
            sess_options=ort_runtime.session_options(),
            providers=providers,
        )
    return sessions[key]


def release() -> None:
    """Drop this thread's sessions (the detector runs in a short-lived worker thread)."""
    _local.sessions = {}


class FrameScorer:
    """Scores batches of frames; holds the prompt embeddings for one title's run."""

    def __init__(self, cfg: dict):
        vis = cfg.get("visual") or {}
        self.batch_size = max(1, int(vis.get("batch_size", 16)))
        self.use_gpu = bool(vis.get("use_gpu", False))
        self.prompts, self.owners = prompt_table(cfg)
        if not self.prompts:
            raise ValueError("sexscene.yaml has no visual prompts")
        self.embeddings = siglip_detector._prompt_embeddings(self.prompts)
        self._index = {g: [i for i, o in enumerate(self.owners) if o == g] for g in _GROUP_ORDER}

    def score(self, frames: list[np.ndarray]) -> list[dict[str, float]]:
        """Group shares for each frame (positive groups and 'negative'); each frame's shares sum to 1."""
        if not frames:
            return []
        batch = np.stack([preprocess_bgr(f) for f in frames]).astype(np.float32)
        session = _vision_session(self.use_gpu)
        try:
            image = session.run(["pooler_output"], {"pixel_values": batch})[0]
        except Exception:
            # An export with a fixed batch dimension of 1: score the frames one by one.
            image = np.concatenate([
                session.run(["pooler_output"], {"pixel_values": batch[i:i + 1]})[0] for i in range(len(batch))
            ])
        image = image.astype(np.float32)
        image /= np.linalg.norm(image, axis=-1, keepdims=True)
        logits = siglip_detector.LOGIT_SCALE * (image @ self.embeddings.T)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        return [
            {g: float(row[idx].sum()) for g, idx in self._index.items() if idx}
            for row in probs
        ]
