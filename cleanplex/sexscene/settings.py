"""Settings for the sex-scene detector: the feature flag, the YAML tuning file and the DB thresholds."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml

from .. import database as db
from .fusion import ASSAULT, SEVERITIES

# The prototype is off unless the environment turns it on: SEXSCENE_DETECTOR=1. Read on every call
# so a test can flip it; the server reads it when deciding whether to queue a new title.
FLAG_ENV = "SEXSCENE_DETECTOR"

BUNDLED = Path(__file__).with_name("sexscene.yaml")
THRESHOLDS_KEY = "sexscene_thresholds"

# Starting points, to be tuned against the eval harness. auto: active at once; review: written as
# pending_review. sexual_assault has no auto threshold: it always waits for a person.
DEFAULT_THRESHOLDS: dict[str, dict[str, float]] = {
    "high": {"auto": 0.75, "review": 0.45},
    "medium": {"auto": 0.70, "review": 0.45},
    "low": {"auto": 0.70, "review": 0.45},
    "minimal": {"auto": 0.75, "review": 0.50},
    ASSAULT: {"review": 0.40},
}


def enabled() -> bool:
    return os.environ.get(FLAG_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def data_dir() -> Path:
    """Same rule as main.DATA_DIR: CLEANPLEX_DATA, else ~/.cleanplex (on onyx: /hayaa)."""
    return Path(os.environ.get("CLEANPLEX_DATA", Path.home() / ".cleanplex"))


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path | None = None) -> dict:
    """The bundled sexscene.yaml merged with <data dir>/sexscene.yaml (or `path`), key by key.

    Lists (prompt sets, tags) in the override replace the bundled list rather than extending it,
    so a prompt can be removed. Blocking but small; read once per title.
    """
    cfg = yaml.safe_load(BUNDLED.read_text(encoding="utf-8")) or {}
    override = path or data_dir() / "sexscene.yaml"
    if override.is_file():
        cfg = _merge(cfg, yaml.safe_load(override.read_text(encoding="utf-8")) or {})
    return cfg


def normalize_thresholds(raw: dict | None) -> dict[str, dict[str, float]]:
    """Defaults overlaid with any valid values in `raw`; values are clamped to 0..1 and review <= auto."""
    out = copy.deepcopy(DEFAULT_THRESHOLDS)
    for group in (*SEVERITIES, ASSAULT):
        given = (raw or {}).get(group) or {}
        for kind in ("auto", "review"):
            if kind == "auto" and group == ASSAULT:
                continue
            try:
                out[group][kind] = min(1.0, max(0.0, float(given[kind])))
            except (KeyError, TypeError, ValueError):
                pass
        if "auto" in out[group] and out[group]["review"] > out[group]["auto"]:
            out[group]["review"] = out[group]["auto"]
    return out


async def get_thresholds() -> dict[str, dict[str, float]]:
    try:
        raw = json.loads(await db.get_setting(THRESHOLDS_KEY, "{}"))
    except (TypeError, ValueError):
        raw = {}
    return normalize_thresholds(raw if isinstance(raw, dict) else {})


async def set_thresholds(raw: dict) -> dict[str, dict[str, float]]:
    value = normalize_thresholds(raw)
    await db.set_setting(THRESHOLDS_KEY, json.dumps(value))
    return value
