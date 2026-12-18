import json
from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field, field_validator

from ...logger import get_logger
from ... import nudity_gate
from ... import database as db
from ... import events
from ... import plex_summary
from ...importers._common import DETECTOR_LABELS as _DETECTOR_LABELS
import cleanplex.plex_client as plex_mod
from ... import scanner as scan_mod
from .segments import _invalidate_scan_labels_cache

logger = get_logger(__name__)
router = APIRouter(prefix="/api/settings", tags=["settings"])

DETECTOR_LABELS = list(_DETECTOR_LABELS)

# Allowed ranges of the library sync pacing settings (SettingsPayload._valid_int_range).
_INT_RANGES = {
    "library_poll_interval_s": (60, 3600),
    "plex_page_size": (10, 100),       # Plex is never asked for more than 100 items at once
    "plex_page_delay_ms": (0, 60000),
    "cast_chunk_delay_ms": (0, 5000),
}


class SettingsPayload(BaseModel):
    plex_url: str | None = None
    plex_token: str | None = None
    poll_interval: str | None = None
    confidence_threshold: str | None = None
    skip_buffer_ms: str | None = None
    pre_buffer_ms: str | None = None
    post_buffer_ms: str | None = None
    scan_step_ms: str | None = None
    scan_workers: str | None = None
    nudenet_model: str | None = None
    nudenet_model_path: str | None = None
    segment_gap_ms: str | None = None
    segment_min_hits: str | None = None
    scan_window_start: str | None = None
    scan_window_end: str | None = None
    log_level: str | None = None
    excluded_library_ids: str | None = None
    scan_ratings: str | None = None
    # Nudity gate: JSON list of excluded ratings, and the year before which PG is still scanned.
    nudity_excluded_ratings: str | None = None
    nudity_scan_pg_before_year: str | None = None
    scan_labels: str | None = None
    profanity_wordlist: str | None = None
    # Validated here because a bad value would otherwise only surface as a scan
    # failure in Config.load(), long after the user pressed Save.
    siglip_enabled: Literal["0", "1"] | None = None
    siglip_threshold: str | None = Field(None, pattern=r"^(0(\.\d+)?|1(\.0+)?)$")
    siglip_min_hits: str | None = Field(None, pattern=r"^[1-9]$")
    bra_check_margin: str | None = Field(None, pattern=r"^(0(\.\d+)?|1(\.0+)?)$")
    ignore_credits: Literal["0", "1"] | None = None
    verifier_loss_pct: Literal["0", "5", "10", "20"] | None = None
    # 0 (off) or 100-5000 ms; finer is slower on every flagged segment.
    refine_step_ms: str | None = Field(None, pattern=r"^(0|[1-9]\d{2}|[1-4]\d{3}|5000)$")
    # 0 to 60000 ms searched each way around a hit (default 15000).
    refine_context_ms: str | None = Field(None, pattern=r"^(0|[1-9]\d{0,3}|[1-5]\d{4}|60000)$")
    inference_threads: str | None = Field(None, pattern=r"^([0-9]|[1-5][0-9]|6[0-4])$")
    # JSON {LABEL: 0..1}; a label left out inherits the global threshold.
    label_thresholds: str | None = None
    siglip_label_thresholds: str | None = None
    hw_decode: Literal["0", "1"] | None = None
    hover_previews_enabled: Literal["0", "1"] | None = None
    hover_when_idle: Literal["0", "1"] | None = None
    hover_window_start: str | None = Field(None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    hover_window_end: str | None = Field(None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    plex_summary_enabled: Literal["0", "1"] | None = None
    # Library sync pacing (library_sync.py); ranges checked in _valid_int_range.
    library_poll_interval_s: str | None = None
    library_full_sync_time: str | None = Field(None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    plex_page_size: str | None = None
    plex_page_delay_ms: str | None = None
    cast_chunk_delay_ms: str | None = None


    @field_validator("library_poll_interval_s", "plex_page_size", "plex_page_delay_ms", "cast_chunk_delay_ms")
    @classmethod
    def _valid_int_range(cls, value: str | None, info) -> str | None:
        """Reject a non-integer or out-of-range pacing value."""
        if value is None:
            return value
        lo, hi = _INT_RANGES[info.field_name]
        if not value.isdigit() or not lo <= int(value) <= hi:
            raise ValueError(f"must be a whole number from {lo} to {hi}")
        return value


    @field_validator("label_thresholds", "siglip_label_thresholds")
    @classmethod
    def _valid_threshold_map(cls, value: str | None) -> str | None:
        """Reject anything but a JSON object of known label -> number in 0..1."""
        if value is None:
            return value
        try:
            parsed = json.loads(value)
        except ValueError as exc:
            raise ValueError("must be a JSON object") from exc
        if not isinstance(parsed, dict):
            raise ValueError("must be a JSON object")
        for label, threshold in parsed.items():
            if label not in DETECTOR_LABELS:
                raise ValueError(f"unknown label {label!r}")
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
                raise ValueError(f"threshold for {label} must be a number between 0 and 1")
        return value


class ValidateModelPathPayload(BaseModel):
    nudenet_model: str = "320n"
    nudenet_model_path: str = ""


@router.get("")
async def get_settings():
    """Return all settings; the Plex token is never sent, only whether one is stored (#155)."""
    settings = await db.get_all_settings()
    settings["plex_token_set"] = bool(settings.get("plex_token"))
    settings["plex_token"] = ""
    # The key that signs calyx's playback passes never leaves the server (CLAUDE.md 5.8).
    settings.pop("enforcement_exempt_secret", None)
    return settings


@router.get("/ratings")
async def get_library_ratings():
    """Return the content ratings in the libraries, normalized as Scan ratings compares them.

    Shape: [{rating, count, sources}] sorted by rating; ``sources`` lists the spellings Plex used
    (e.g. "eg/16" under "R"). "" is titles Plex left unrated.
    """
    merged: dict[str, dict] = {}
    for row in await db.get_content_rating_counts():
        raw = row["content_rating"].strip()
        entry = merged.setdefault(scan_mod.normalize_rating(raw), {"count": 0, "sources": set()})
        entry["count"] += row["n"]
        if raw:
            entry["sources"].add(raw)
    return [
        {"rating": r, "count": e["count"], "sources": sorted(e["sources"])}
        for r, e in sorted(merged.items())
    ]


@router.get("/plex-server-id")
async def get_plex_server_id():
    """Return the Plex server machine identifier for constructing web deep links."""
    try:
        client = plex_mod.get_client()
        machine_id = await client.get_machine_identifier()
        return {"machine_identifier": machine_id}
    except RuntimeError:
        return {"machine_identifier": ""}
    except Exception as exc:
        logger.warning("Failed to get machine identifier: %s", exc)
        return {"machine_identifier": ""}


@router.put("")
async def update_settings(payload: SettingsPayload):
    data = {k: v for k, v in payload.model_dump().items() if v is not None}
    # GET never returns the token, so a blank value means "unchanged", not "clear it" (#155).
    if not data.get("plex_token"):
        data.pop("plex_token", None)

    # Check if scan_workers is being changed
    scan_workers_changed = False
    # A new thread cap only reaches inference sessions when the pool is rebuilt.
    for key, fallback in (("scan_workers", "2"), ("inference_threads", "0")):
        if key in data:
            current = await db.get_setting(key, fallback)
            if data[key] != current:
                scan_workers_changed = True
                logger.info("%s changing from %s to %s", key, current, data[key])
    
    gate_changed = set()
    for key in (nudity_gate.EXCLUDED_KEY, nudity_gate.PG_YEAR_KEY):
        if key in data and data[key] != await db.get_setting(key, ""):
            gate_changed.add(key)

    await db.update_settings(data)

    # A new excluded-ratings list or cutoff year re-sweeps the gate (once the first sweep has run).
    if gate_changed:
        await nudity_gate.on_settings_changed(gate_changed)

    if "plex_summary_enabled" in data:
        plex_summary.set_enabled(data["plex_summary_enabled"] == "1")

    # Invalidate scan_labels cache so the next segment expand reflects the new value.
    if "scan_labels" in data:
        _invalidate_scan_labels_cache()

    # Reinitialise client if connection details changed
    if "plex_url" in data or "plex_token" in data:
        settings = await db.get_all_settings()
        url = settings.get("plex_url", "")
        token = settings.get("plex_token", "")
        if url and token:
            plex_mod.init_client(url, token)
    
    # Restart scanner pool if worker count changed
    if scan_workers_changed:
        await scan_mod.request_scanner_restart()

    events.publish("settings_changed")
    return {"ok": True}


class SummaryCleanupPayload(BaseModel):
    dry_run: bool = True


@router.post("/plex-summary-cleanup")
async def start_plex_summary_cleanup(payload: SummaryCleanupPayload | None = None):
    """Remove Hayaa's scan block from Plex summaries in the background, or only count them (dry_run, the default).

    Walks the scanned titles' rating keys; each title with a block gets its summary back without it,
    unlocked. Returns the status; poll GET for progress.
    """
    return plex_summary.start_cleanup((payload or SummaryCleanupPayload()).dry_run)


@router.get("/plex-summary-cleanup")
async def plex_summary_cleanup_status():
    """Progress and result of the last Plex summary cleanup or check, with up to three before/after samples."""
    return plex_summary.cleanup_status()


class NudityGatePayload(BaseModel):
    dry_run: bool = True


@router.post("/nudity-gate/sweep")
async def nudity_gate_sweep(payload: NudityGatePayload | None = None):
    """Apply the nudity gate to every title's nudity segments, or only report it (dry_run, the default).

    Returns segments checked and changed, counts by state (rating, not_corroborated, parents_guide,
    restored), titles changed and up to ten sample titles. A dry run writes nothing. A real run also
    makes later changes to the ratings list or cutoff year re-sweep on their own.
    """
    return await nudity_gate.sweep((payload or NudityGatePayload()).dry_run)


@router.post("/nudity-gate/undo")
async def nudity_gate_undo():
    """Put every segment the nudity gate excluded back to acting, and stop automatic re-sweeps."""
    return await nudity_gate.undo()


class TestConnectionPayload(BaseModel):
    plex_url: str | None = None
    plex_token: str | None = None


@router.post("/test-connection")
async def test_connection(payload: TestConnectionPayload | None = None):
    """Test a Plex URL and token without saving them (#236).

    Values in the body are what the user typed; a missing or blank value falls back to
    the stored one, so a masked token still tests. Nothing is persisted.
    """
    settings = await db.get_all_settings()
    url = ((payload.plex_url if payload else None) or "").strip() or settings.get("plex_url", "")
    token = ((payload.plex_token if payload else None) or "").strip() or settings.get("plex_token", "")
    if not url or not token:
        return {"ok": False, "message": "Plex URL and token are required"}
    client = plex_mod.PlexClient(url, token)
    try:
        ok, message = await client.test_connection()
    finally:
        await client.close()
    return {"ok": ok, "message": message}


@router.get("/detector-labels")
async def get_detector_labels():
    return {"labels": DETECTOR_LABELS}


@router.post("/validate-model-path")
async def validate_model_path(payload: ValidateModelPathPayload):
    model_name = (payload.nudenet_model or "320n").strip().lower()

    # 320n is bundled with nudenet package; no download required.
    if not model_name.startswith("640"):
        return {
            "ok": True,
            "message": "320n uses bundled model; no custom file path required.",
        }

    try:
        # Scanner auto-downloads 640m model into app storage on first use.
        from ... import scanner as scanner_mod

        path = scanner_mod._ensure_local_640m_model()
        if not path:
            return {
                "ok": False,
                "message": "Could not download 640m model automatically. Check internet access and try again.",
            }
        return {
            "ok": True,
            "message": "640m model is ready in local app storage.",
        }
    except Exception as exc:
        logger.warning("NudeNet auto-download validation failed: %s", exc)
        return {
            "ok": False,
            "message": f"Model could not be prepared: {exc}",
        }
