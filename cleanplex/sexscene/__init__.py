"""Sexual-content scene detector (prototype, off unless SEXSCENE_DETECTOR=1).

Finds intimate scenes the nudity detector misses (clothed, implied, dark) by scoring every shot
with SigLIP prompts, SDH subtitle tags and dialogue keywords, and optionally audio events, then
writes them as "sex" segments with a severity, so each viewer's existing level applies. See
sexscene.yaml for tuning and evaluate.py for the shot-level eval harness
(`python -m cleanplex.sexscene eval truth.yaml`).
"""

from .settings import enabled

__all__ = ["enabled"]
