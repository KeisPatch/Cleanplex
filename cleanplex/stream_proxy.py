"""Prototype reverse proxy that removes filtered ranges from Plex HLS streams (#132).

A Plex HLS transcode publishes its whole playlist up front, so a proxy in front of
Plex can drop the segments covering flagged ranges before the client ever asks for
them. That works for any client that plays Plex's HLS stream, on any network,
without a second copy of the file. Seeks and progress reports run in the player's
shortened timeline, so the module also maps times between the original and the edited
stream.

Playback is forced through a re-encoding HLS transcode (directPlay/directStream off):
in that mode Plex cuts segments on an exact grid (the PTS of segment i is the sum of
the preceding EXTINF durations), which a remux does not guarantee. See #132 for the
measurements.
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import shutil
import tempfile
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl
from xml.etree import ElementTree

import httpx
from fastapi import FastAPI, Request, Response, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from . import stream_mute
from .logger import get_logger

logger = get_logger(__name__)

Range = tuple[int, int]  # (start_ms, end_ms) in the original timeline

_EXTINF = re.compile(r"#EXTINF:([\d.]+)")
_RATING_KEY = re.compile(r"/library/metadata/(\d+)")
_START_PATHS = {
    "/video/:/transcode/universal/start.m3u8", "/video/:/transcode/universal/start", "/video/:/transcode/universal/start.mpd",
}
# A direct file request (direct play, download) names a Plex part id. Preview thumbnails
# (/library/parts/<id>/indexes/...) are left alone: a scrub preview is a minor leak and the
# owner chose to keep previews (2026-11-05).
# One directive of X-Plex-Client-Profile-Extra, e.g. add-transcode-target(type=videoProfile&...).
_PROFILE_DIRECTIVE = re.compile(r"([a-z-]+)\(([^)]*)\)")
# Audio codecs an MPEG-TS HLS player decodes and stream_mute can write back unchanged.
_TS_MUTE_AUDIO = ("aac", "ac3", "eac3", "mp3")


def mpegts_profile_extra(extra: str) -> str:
    """Rewrite a client's HLS transcode targets to MPEG-TS segments with muteable audio.

    Plex for Android asks for HLS in Matroska: a separate init header (EXT-X-MAP) plus bare
    clusters that cannot be read, so not muted, one at a time. MPEG-TS segments stand alone.
    Its audio list is cut to codecs TS players decode and the mute can re-encode as they are;
    Plex transcodes anything else (DTS, TrueHD, FLAC) to one of them.
    """
    def fix(match: re.Match) -> str:
        name, body = match.group(1), match.group(2)
        if name != "add-transcode-target":
            return match.group(0)
        fields = body.split("&")
        if "protocol=hls" not in fields:
            return match.group(0)
        out = []
        for field in fields:
            key, sep, value = field.partition("=")
            if key == "container":
                value = "mpegts"
            elif key == "audioCodec":
                kept = [c for c in value.split(",") if c in _TS_MUTE_AUDIO]
                value = ",".join(kept or ["aac"])
            out.append(f"{key}={value}" if sep else field)
        return f"{name}({'&'.join(out)})"
    return _PROFILE_DIRECTIVE.sub(fix, extra)


_PART = re.compile(r"^/library/parts/(\d+)/(?!indexes/)")
# Cached allow/deny of direct file requests per (token, rating key): players issue many range requests.
_PART_DECISION_TTL_S = 60
_DECISION_PATH = "/video/:/transcode/universal/decision"
# Soft subtitles for a transcoded session come as one file on the film's timeline (Plex Web's
# resolveSubtitlesUrl); they must be shifted like the video or they run ahead after a cut.
_SUBTITLES_PATH = "/video/:/transcode/universal/subtitles"
# Requests that carry the player position (milliseconds) for Plex to store as the resume point.
_PROGRESS_PATHS = {"/:/timeline", "/:/progress"}
_VARIANT = re.compile(r"^/video/:/transcode/universal/session/([^/]+)/base/index\.m3u8$")
_SEGMENT = re.compile(r"^/video/:/transcode/universal/session/([^/]+)/base/(\d+)\.ts$")
# A segment whose audio Hayaa silences: the edited playlist points the player here instead of
# at Plex, and nginx sends it to the Python proxy (see serve_muted_segment).
_MUTED_SEGMENT = re.compile(r"^/video/:/transcode/universal/session/([^/]+)/base/(\d+)-hayaa\.ts$")
# Plex answers a segment its transcoder has not written yet with one or two bare TS packets (188 bytes
# each) instead of waiting. Nothing in that is audible, so after waiting for the real segment the
# placeholder may be served as is; anything larger is muted or refused.
_PLACEHOLDER_MAX_BYTES = 2 * 188
_PLACEHOLDER_RETRIES = 20
_PLACEHOLDER_WAIT_S = 0.5
_MUTED_URI = re.compile(r"(\d+)\.ts(?=$|\?)")
# Padding for mutes whose timing came from an imported file rather than word timing: close but not
# exact, so a little padding keeps the first and last syllable inside the silence.
MUTE_PAD_MS = 500
# Headers that describe one hop, not the message; they must not be copied through.
_HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "host"}


# How far from its nominal time a muted segment's real start is searched for. Copied segments start
# on a source keyframe, and keyframes can be ten seconds apart; re-encoded ones start on time.
LOCATE_SEARCH_COPY_S = 12.0
LOCATE_SEARCH_S = 3.0
# No HLS segment from Plex is longer than this; mutes past it cannot fall inside one.
_LONGEST_SEGMENT_S = 30.0
_source_cache: dict[int, tuple[str, int] | None] = {}


async def _source_audio(version_id: int) -> tuple[str, int] | None:
    """(file path, audio stream position) of a version, to place muted segments against; cached."""
    if not version_id:
        return None
    if version_id in _source_cache:
        return _source_cache[version_id]
    found = None
    try:
        from . import database as db
        from .word_align import choose_audio

        version = await db.get_title_version(version_id)
        if version and version.get("file_path"):
            audio = await choose_audio(version["file_path"])
            if audio is not None:
                found = (version["file_path"], audio["pos"])
    except Exception as exc:  # placing is an improvement; without it the cautious windows stand
        logger.warning("Could not look up the source audio of version %s: %s", version_id, exc)
        return None
    _source_cache[version_id] = found
    return found


def parse_cuts(spec: str) -> list[Range]:
    """Parse "60000-75000,300000-310000" (milliseconds) into ranges; blanks are ignored."""
    ranges = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        start, _, end = part.partition("-")
        ranges.append((int(start), int(end)))
    return ranges


@dataclass
class PlaylistEdit:
    """Result of editing a variant playlist."""

    text: str
    removed: list[int] = field(default_factory=list)  # segment indexes dropped
    spans: list[Range] = field(default_factory=list)  # removed time, original timeline, merged
    kept: int = 0
    # Kept segment index -> silence windows (seconds from the segment's start) for its audio.
    muted: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    muted_at: dict[int, int] = field(default_factory=dict)  # muted segment index -> its nominal start (ms)

    @property
    def removed_ms(self) -> int:
        return sum(end - start for start, end in self.spans)


# In copy mode Plex may start a segment on a keyframe up to this long before the playlist's
# nominal boundary (measured 1.2 s on a 10 s-segment stream, #184); bounds are widened by it.
COPY_BOUNDARY_TOLERANCE_MS = 1500


def _first_at_or_after(keyframes: list[int], t_ms: float) -> float:
    i = bisect.bisect_left(keyframes, t_ms)
    return keyframes[i] if i < len(keyframes) else float("inf")


def edit_playlist(
    text: str, ranges: list[Range], offset_ms: int = 0, keyframes: list[int] | None = None,
    mutes: list[Range] | None = None,
) -> PlaylistEdit:
    """Drop every segment that overlaps one of *ranges* from a Plex variant playlist.

    A segment's time is the running sum of EXTINF durations, starting at *offset_ms*
    (the `offset` the stream was started at). Whole segments are removed, so the cut
    always widens outward to segment boundaries and never leaves flagged frames in.
    #EXT-X-DISCONTINUITY is inserted where a gap was cut, since the next segment's
    timestamps jump.

    With *keyframes* (ms, file time) the stream is a copy, whose segments start on a source
    keyframe near the nominal time rather than exactly on it. A segment then counts as
    overlapping when anything from its earliest possible start (first keyframe at or after
    nominal start minus the tolerance) to its latest possible end (first keyframe at or
    after the nominal end) touches a range. The returned spans stay nominal, because the
    player's clock runs on the EXTINF durations it was given.

    A kept segment that overlaps one of *mutes* stays in the playlist with its URI renamed
    (00012.ts -> 00012-hayaa.ts) so the player fetches it from Hayaa, which serves it with the
    audio silent inside the returned windows and the video untouched. In copy mode a segment
    can start up to COPY_BOUNDARY_TOLERANCE_MS before its nominal time, putting film time later
    inside it, so each window's end is pushed out by that much.
    """
    lines = text.splitlines()
    out: list[str] = []
    removed: list[int] = []
    spans: list[Range] = []
    muted: dict[int, list[tuple[float, float]]] = {}
    muted_at: dict[int, int] = {}
    kept = 0
    late_ms = COPY_BOUNDARY_TOLERANCE_MS if keyframes else 0
    cursor_ms = float(offset_ms)
    index = 0
    after_gap = False
    i = 0
    while i < len(lines):
        match = _EXTINF.match(lines[i])
        if not match:
            out.append(lines[i])
            i += 1
            continue
        duration_ms = float(match.group(1)) * 1000
        uri = lines[i + 1] if i + 1 < len(lines) else ""
        start, end = cursor_ms, cursor_ms + duration_ms
        lo, hi = start, end
        if keyframes:
            lo = _first_at_or_after(keyframes, start - COPY_BOUNDARY_TOLERANCE_MS)
            hi = _first_at_or_after(keyframes, end)
        if any(lo < r_end and hi > r_start for r_start, r_end in ranges):
            removed.append(index)
            if spans and spans[-1][1] == round(start):
                spans[-1] = (spans[-1][0], round(end))
            else:
                spans.append((round(start), round(end)))
            after_gap = kept > 0
        else:
            if after_gap:
                out.append("#EXT-X-DISCONTINUITY")
                after_gap = False
            # A copied segment holds film time somewhere in [lo, hi] (keyframes can be seconds apart),
            # so it is muted when a mute touches that span. The windows here are the cautious
            # fallback; serve_muted normally finds where the segment really starts and mutes the word.
            windows = [
                (max(0.0, (m_start - start) / 1000), min(duration_ms, m_end + late_ms - start) / 1000)
                for m_start, m_end in (mutes or ())
                if m_start < hi + (0 if keyframes else late_ms) and m_end + late_ms > lo
            ]
            if windows:
                muted[index] = windows
                muted_at[index] = round(start)
                uri = _MUTED_URI.sub(r"\1-hayaa.ts", uri, count=1)
            out.extend((lines[i], uri))
            kept += 1
        cursor_ms = end
        index += 1
        i += 2
    return PlaylistEdit("\n".join(out) + "\n", removed, spans, kept, muted, muted_at)


def original_to_edited(t_ms: int, spans: list[Range]) -> int:
    """Map an original-timeline position to the shortened stream's position.

    A position inside a removed span lands where the cut is.
    """
    shift = 0
    for start, end in spans:
        if t_ms >= end:
            shift += end - start
        elif t_ms > start:
            shift += t_ms - start
    return t_ms - shift


def edited_to_original(t_ms: int, spans: list[Range]) -> int:
    """Map a position in the shortened stream back to the original timeline."""
    shift = 0
    for start, end in spans:
        if t_ms + shift >= start:
            shift += end - start
        else:
            break
    return t_ms + shift


_SRT_VTT_CUE = re.compile(
    r"(?P<a>(?:\d+:)?\d{2}:\d{2}[,.]\d{3})\s*-->\s*(?P<b>(?:\d+:)?\d{2}:\d{2}[,.]\d{3})(?P<rest>.*)"
)


def _parse_clock(text: str) -> int:
    """'H:MM:SS.cc', 'HH:MM:SS,mmm' or 'MM:SS.mmm' -> ms."""
    head, frac = re.split(r"[.,]", text)
    parts = [int(p) for p in head.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts
    ms = int(frac) * (10 if len(frac) == 2 else 1)
    return ((h * 60 + m) * 60 + sec) * 1000 + ms


def _format_clock(ms: int, style: str) -> str:
    ms = max(0, ms)
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    sec, frac = divmod(rem, 1000)
    if style == "ass":
        return f"{h}:{m:02d}:{sec:02d}.{frac // 10:02d}"
    sep = "," if style == "srt" else "."
    return f"{h:02d}:{m:02d}:{sec:02d}{sep}{frac:03d}"


class SubtitleShifter:
    """Re-time a subtitle stream (ASS, SRT or WebVTT) for a stream with *spans* removed, as it arrives.

    Plex sends a transcoded session's subtitles progressively, a chunk at a time while the
    transcode runs, so the response must be rewritten line by line rather than read whole.
    Cue times are taken as relative to the stream start (*offset_ms* into the film). A cue
    wholly inside a removed span is dropped; others move back by the time removed before
    them, exactly as original_to_edited moves the video.
    """

    def __init__(self, spans: list[Range], offset_ms: int = 0):
        self.spans = spans
        self.offset = offset_ms
        self.base = original_to_edited(offset_ms, spans) if spans else 0
        self._buf = ""
        self._style: str | None = None   # "ass", "srt" or "vtt", decided from the first content
        self._held: str | None = None    # an SRT cue number, kept until its timing line is seen
        self._dropping = False           # inside a dropped SRT/VTT cue: skip until a blank line

    def _remap(self, t_ms: int) -> int:
        return original_to_edited(t_ms + self.offset, self.spans) - self.base

    def _inside(self, a: int, b: int) -> bool:
        return any(a + self.offset >= s and b + self.offset <= e for s, e in self.spans)

    def _line(self, line: str) -> list[str]:
        if self._style is None and line.strip():
            stripped = line.strip()
            self._style = ("vtt" if stripped.startswith("WEBVTT")
                           else "ass" if stripped.startswith("[") or stripped.startswith("Dialogue:") else "srt")
        if self._style == "ass":
            if line.startswith("Dialogue:"):
                head, rest = line.split(":", 1)
                fields = rest.split(",", 3)
                if len(fields) == 4:
                    a, b = _parse_clock(fields[1].strip()), _parse_clock(fields[2].strip())
                    if self._inside(a, b):
                        return []
                    fields[1], fields[2] = _format_clock(self._remap(a), "ass"), _format_clock(self._remap(b), "ass")
                    return [head + ":" + ",".join(fields)]
            return [line]
        # SRT / WebVTT: block based. Timing lines decide whether the block survives.
        if self._dropping:
            if not line.strip():
                self._dropping = False
            return []
        m = _SRT_VTT_CUE.match(line.strip())
        if m:
            a, b = _parse_clock(m.group("a")), _parse_clock(m.group("b"))
            held, self._held = self._held, None
            if self._inside(a, b):
                self._dropping = True
                return []
            timing = f"{_format_clock(self._remap(a), self._style)} --> {_format_clock(self._remap(b), self._style)}{m.group('rest')}"
            return ([held] if held is not None else []) + [timing]
        out = [self._held] if self._held is not None else []
        self._held = None
        if self._style == "srt" and line.strip().isdigit():
            self._held = line  # a cue number: wait for its timing line
            return out
        return out + [line]

    def feed(self, text: str) -> str:
        if not self.spans:
            return text
        self._buf += text.replace("\r\n", "\n")
        *lines, self._buf = self._buf.split("\n")
        return "".join(line + "\n" for out in lines for line in self._line(out))

    def close(self) -> str:
        if not self.spans:
            return ""
        tail = "".join(line + "\n" for line in self._line(self._buf)) if self._buf else ""
        self._buf = ""
        if self._held is not None:
            tail += self._held + "\n"
            self._held = None
        return tail


def shift_subtitles(text: str, spans: list[Range], offset_ms: int = 0) -> str:
    """Re-time a whole subtitle file (see SubtitleShifter)."""
    if not spans:
        return text
    shifter = SubtitleShifter(spans, offset_ms)
    out = shifter.feed(text) + shifter.close()
    # Blocks whose cue was dropped leave consecutive blank lines behind; collapse them.
    return re.sub(r"\n{3,}", "\n\n", out).lstrip("\n")


class SessionStore:
    """Durable store of proxy sessions; production uses the Cleanplex database."""

    async def save(self, session_id: str, data: dict) -> None:
        from . import database as db

        await db.save_proxy_session(session_id, data)

    async def load(self, session_id: str) -> dict | None:
        from . import database as db

        return await db.get_proxy_session(session_id)


async def db_part_lookup(part_id: int) -> str | None:
    from . import database as db

    return await db.get_rating_key_for_part(part_id)


async def db_part_version_lookup(part_id: int) -> tuple[str, int] | None:
    """Resolve (rating_key, version_id) for a Plex part id."""
    from . import database as db

    return await db.get_part_info(part_id)


async def db_media_version_lookup(rating_key: str, media_index: int) -> int | None:
    """Resolve title_versions.id for a (rating_key, mediaIndex) pair."""
    from . import database as db

    row = await db.get_version_by_media_index(rating_key, media_index)
    return int(row["version_id"]) if row else None


@dataclass
class _Session:
    rating_key: str
    offset_ms: int
    spans: list[Range] = field(default_factory=list)
    removed: list[int] = field(default_factory=list)  # segment indexes the client must never be served
    ranges: list[Range] = field(default_factory=list)  # what to cut, decided when the stream started
    username: str | None = None
    client_id: str = ""
    client_title: str = ""
    # First kept segment index after each cut -> index of that cut in `spans`; the client
    # asking for it is the moment the viewer has played across the cut (see record_cut_played).
    after_cut: dict[int, int] = field(default_factory=dict)
    recorded: set[int] = field(default_factory=set)  # cut indexes already recorded
    keyframes: list[int] | None = None  # set when the stream is a copy (see edit_playlist)
    version_id: int = 0
    mutes: list[Range] = field(default_factory=list)  # what to silence, decided when the stream started
    muted: dict[int, list[tuple[float, float]]] = field(default_factory=dict)  # segment index -> windows (s)
    muted_at: dict[int, int] = field(default_factory=dict)  # segment index -> nominal start (ms)
    mutes_recorded: set[int] = field(default_factory=set)  # muted segment indexes already recorded


RangesProvider = Callable[[str, str | None], Awaitable[list[Range]]]  # (rating_key, username) -> ranges
VersionRangesProvider = Callable[[str, str | None, int | None], Awaitable[list[Range]]]


@dataclass
class Decision:
    """Whether a playback request gets its stream edited, and why."""

    inject: bool
    reason: str
    ranges: list[Range] = field(default_factory=list)
    username: str | None = None
    version_id: int = 0
    mutes: list[Range] = field(default_factory=list)  # ranges whose audio is silenced, not cut


@dataclass
class Policy:
    """The three conditions that must all hold before a stream is forced to transcode and edited.

    1. The client cannot be skipped live (client_controllable says it can't).
    2. The viewer has filtering turned on (filter_enabled).
    3. The title has segments that viewer's settings would actually skip or mute (ranges_for or
       mutes_for is non-empty).

    A check left as None is not applied, which is how the standalone --cuts mode edits everything.
    Checks run cheapest first, and a failed one stops the rest: a client the live skip already
    reaches never costs a plex.tv lookup or a database read.
    """

    ranges_for: RangesProvider
    client_controllable: Callable[[str, str], Awaitable[bool]] | None = None  # (client_identifier, remote_ip)
    resolve_user: Callable[[str], Awaitable[str | None]] | None = None  # plex token -> username
    filter_enabled: Callable[[str], Awaitable[bool]] | None = None  # username
    # Filtering is the safe default: a viewer who cannot be identified is treated as filtered.
    unknown_user_filtered: bool = True
    closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list)
    version_ranges_for: VersionRangesProvider | None = None
    mutes_for: VersionRangesProvider | None = None  # ranges to silence in the stream's audio


def cut_boundaries(removed: list[int]) -> dict[int, int]:
    """Map the segment index that follows each run of removed segments to the run's number (0, 1, ...)."""
    out: dict[int, int] = {}
    run = 0
    for i, index in enumerate(removed):
        if i + 1 == len(removed) or removed[i + 1] != index + 1:
            out[index + 1] = run
            run += 1
    return out


async def record_cut_played(session: "_Session", span: Range) -> int:
    """Record a skip event for each segment of the title/version inside *span* that this viewer's settings skip.

    The proxy removes time, not segments, so the segments are looked up by overlap. Called
    when the client fetches the first segment after the cut, i.e. when the viewer really
    passed it. Returns how many events were recorded.
    """
    from . import database as db
    from . import events
    from .filter_engine import _is_filtered, _resolve_action

    if session.version_id:
        segments = await db.get_segments_for_version(session.version_id)
    else:
        segments = await db.get_active_segments_for_rating_key(session.rating_key)
    prefs = await db.get_user_category_prefs(session.username) if session.username else {}
    recorded = 0
    for seg in segments:
        if seg["end_ms"] <= span[0] or seg["start_ms"] >= span[1]:
            continue
        if not _is_filtered(seg, prefs) or _resolve_action(seg, prefs) != "skip":
            continue
        await db.record_skip_event(
            plex_guid=seg["plex_guid"], title=seg.get("title", ""), username=session.username or "",
            client_identifier=session.client_id, client_title=session.client_title,
            category=seg.get("category", ""), action="skip", segment_id=seg["id"],
            position_ms=span[0], target_ms=span[1], success=True, latency_ms=0,
        )
        events.publish("skip_recorded", guid=seg["plex_guid"])
        recorded += 1
    return recorded


async def record_mutes_played(session: "_Session", index: int) -> int:
    """Record a mute event for each fired mute segment heard in HLS segment *index*.

    Called when a muted HLS segment is served; a mute segment counts when it overlaps the
    HLS segment's silence windows (converted back to the film's time). Each is recorded once.
    """
    from . import database as db
    from . import events
    from .filter_engine import _is_filtered, _resolve_action

    if session.version_id:
        segments = await db.get_segments_for_version(session.version_id)
    else:
        segments = await db.get_active_segments_for_rating_key(session.rating_key)
    prefs = await db.get_user_category_prefs(session.username) if session.username else {}
    recorded = 0
    for seg in segments:
        if _resolve_action(seg, prefs) != "mute" or not _is_filtered(seg, prefs):
            continue
        at = session.muted_at.get(index, 0)
        silenced = [(at + a * 1000, at + b * 1000) for a, b in session.muted.get(index, [])]
        if not any(seg["start_ms"] < w_end and seg["end_ms"] > w_start for w_start, w_end in silenced):
            continue
        key = -int(seg["id"])  # negative: segment ids, kept apart from the HLS indexes in the same set
        if key in session.mutes_recorded:
            continue
        session.mutes_recorded.add(key)
        await db.record_skip_event(
            plex_guid=seg["plex_guid"], title=seg.get("title", ""), username=session.username or "",
            client_identifier=session.client_id, client_title=session.client_title,
            category=seg.get("category", ""), action="mute", segment_id=seg["id"],
            position_ms=seg["start_ms"], target_ms=seg["end_ms"], success=True, latency_ms=0,
        )
        events.publish("skip_recorded", guid=seg["plex_guid"])
        recorded += 1
    return recorded


# ── Players that filter for themselves (calyx) ─────────────────────────────
# A player that applies the viewer's filters on the device (calyx mutes and skips from
# /api/playback/filters) must get the plain stream, or the edit would happen twice. A product
# name alone is easy to fake, so the exemption also needs a pass: an HMAC over the client
# identifier, the viewer and an expiry, issued by /api/playback/filters to the backend that
# asked for that viewer's filters, and sent by the player as X-Hayaa-Pass.
PASS_PARAM = "X-Hayaa-Pass"
PASS_TTL_S = 12 * 3600
EXEMPT_TTL_S = 6 * 3600  # how long the backstop and live skipping leave an exempt client alone
_exempt_clients: dict[str, float] = {}  # client identifier -> monotonic expiry


async def exempt_product(product: str) -> bool:
    """Whether *product* is in the enforcement_exempt_products setting (comma-separated, blank = none)."""
    from . import database as db

    if not product:
        return False
    listed = await db.get_setting("enforcement_exempt_products", "")
    return product.strip().lower() in {p.strip().lower() for p in listed.split(",") if p.strip()}


async def exempt_products_configured() -> bool:
    from . import database as db

    return bool((await db.get_setting("enforcement_exempt_products", "")).strip())


async def _pass_secret() -> bytes:
    from . import database as db

    secret = await db.get_setting("enforcement_exempt_secret", "")
    if not secret:
        secret = secrets.token_hex(32)
        await db.set_setting("enforcement_exempt_secret", secret)
    return secret.encode()


def _sign(secret: bytes, client_id: str, username: str, expires: int) -> str:
    msg = f"{client_id}|{username.lower()}|{expires}".encode()
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


async def issue_pass(client_id: str, username: str, ttl_s: int = PASS_TTL_S) -> str:
    """A pass letting *client_id*, playing as *username*, through unedited until it expires."""
    expires = int(time.time()) + ttl_s
    return f"{expires}.{_sign(await _pass_secret(), client_id, username, expires)}"


async def valid_pass(token: str, client_id: str, username: str) -> bool:
    """True when *token* is an unexpired pass issued for this client identifier and viewer."""
    expires, _, sig = token.partition(".")
    if not expires.isdigit() or int(expires) < time.time():
        return False
    return hmac.compare_digest(sig, _sign(await _pass_secret(), client_id, username, int(expires)))


def note_exempt(client_id: str) -> None:
    _exempt_clients[client_id] = time.monotonic() + EXEMPT_TTL_S


def is_exempt_client(client_id: str) -> bool:
    """Whether the proxy recently let this client through as a player that filters itself."""
    expires = _exempt_clients.get(client_id)
    return bool(client_id and expires and expires > time.monotonic())


async def viewer_filters(rating_key: str, username: str, media_index: int | None = None,
                         pre_ms: int = 3000, post_ms: int = 3000, pad_ms: int | None = None) -> dict:
    """What the proxy would cut and mute for *username* on this title, for a player that filters itself.

    The same rule and buffers as eligible_ranges / eligible_mutes: skips widened by *pre_ms*/*post_ms*,
    imported mutes padded, nearby mutes joined. Mutes come back in every mute mode except "cut" (where
    they are skips): "leave" is about the proxy's edited streams, not a player that mutes on its own.
    *words* are the muted words themselves, for a player that masks them in subtitles.
    """
    from . import database as db
    from .filter_engine import _is_filtered, _resolve_action

    pad = MUTE_PAD_MS if pad_ms is None else pad_ms
    version_id = await db_media_version_lookup(rating_key, media_index) if media_index is not None else None
    if not await db_filter_enabled(username):
        return {"enabled": False, "version_id": version_id or 0, "skips": [], "mutes": [], "words": []}
    if version_id:
        segments = await db.get_segments_for_version(version_id)
    else:
        segments = await db.get_active_segments_for_rating_key(rating_key)
    prefs = await db.get_user_category_prefs(username)
    cut_mutes = (await db.get_setting("enforcement_mute_mode", "mute")) == "cut"
    skips: list[dict] = []
    mutes: list[dict] = []
    words: set[str] = set()
    for seg in segments:
        if not _is_filtered(seg, prefs):
            continue
        action = _resolve_action(seg, prefs)
        category = seg.get("category") or "other"
        if action == "skip" or (action == "mute" and cut_mutes):
            skips.append({"start_ms": max(0, seg["start_ms"] - pre_ms), "end_ms": seg["end_ms"] + post_ms,
                          "category": category})
        elif action == "mute":
            # Words placed by word_align or by hand are already padded to the word (eligible_mutes).
            p = 0 if seg.get("precision") in ("word", "manual") else pad
            mutes.append({"start_ms": max(0, seg["start_ms"] - p), "end_ms": seg["end_ms"] + p,
                          "category": category})
            if category == "language":
                words.update(w.strip().lower() for w in (seg.get("labels") or "").split(",") if w.strip())
    joined: list[dict] = []
    for m in sorted(mutes, key=lambda m: m["start_ms"]):
        if joined and m["start_ms"] - joined[-1]["end_ms"] <= MUTE_JOIN_GAP_MS:
            joined[-1]["end_ms"] = max(joined[-1]["end_ms"], m["end_ms"])
        else:
            joined.append(dict(m))
    return {"enabled": True, "version_id": version_id or 0,
            "skips": sorted(skips, key=lambda r: r["start_ms"]), "mutes": joined, "words": sorted(words)}


# Products live skipping can never reach: a browser exposes no control port and the server
# answers its player commands with 404 (verified on Plex Web 4.162, 2026-11-05). Waiting to
# learn that from a failed skip would let the first viewing play the segment.
NEVER_CONTROLLABLE_PRODUCTS = {"Plex Web"}


async def decide(
    policy: Policy,
    rating_key: str,
    client_id: str,
    remote_ip: str,
    token: str,
    product: str = "",
    version_id: int | None = None,
    pass_token: str = "",
) -> Decision:
    """Apply the policy's conditions in order and return the outcome with the reason."""
    if pass_token and await exempt_product(product):
        username = await policy.resolve_user(token) if policy.resolve_user and token else None
        if username and client_id and await valid_pass(pass_token, client_id, username):
            note_exempt(client_id)
            return Decision(False, f"{product} filters this stream itself", username=username,
                            version_id=version_id or 0)
    if (
        product not in NEVER_CONTROLLABLE_PRODUCTS
        and policy.client_controllable
        and await policy.client_controllable(client_id, remote_ip)
    ):
        return Decision(False, "live skipping reaches this client")
    username = await policy.resolve_user(token) if policy.resolve_user and token else None
    if policy.filter_enabled:
        if username is None and not policy.unknown_user_filtered:
            return Decision(False, "viewer could not be identified")
        if username is not None and not await policy.filter_enabled(username):
            return Decision(False, f"filtering is off for {username}", username=username)
    if version_id is not None and version_id > 0 and policy.version_ranges_for is not None:
        ranges = await policy.version_ranges_for(rating_key, username, version_id)
    else:
        ranges = await policy.ranges_for(rating_key, username)
    mutes = await policy.mutes_for(rating_key, username, version_id) if policy.mutes_for is not None else []
    if not ranges and not mutes:
        return Decision(False, "no eligible segments for this title", username=username, version_id=version_id or 0)
    return Decision(True, f"{len(ranges)} range(s) to cut, {len(mutes)} to mute", ranges, username,
                    version_id=version_id or 0, mutes=mutes)


def static_ranges(ranges: list[Range]) -> RangesProvider:
    """Provider that applies the same ranges to every title (for testing on any file)."""

    async def provider(_rating_key: str, _username: str | None) -> list[Range]:
        return ranges

    return provider


def eligible_ranges(pre_ms: int = 3000, post_ms: int = 3000) -> VersionRangesProvider:
    """Provider of the ranges this viewer's settings would skip, widened by the usual buffers.

    When *version_id* is given, only that media version's segments are consulted.
    """
    from . import database as db
    from .filter_engine import _is_filtered, _resolve_action

    async def provider(rating_key: str, username: str | None, version_id: int | None = None) -> list[Range]:
        if version_id is not None and version_id > 0:
            segments = await db.get_segments_for_version(version_id)
        else:
            segments = await db.get_active_segments_for_rating_key(rating_key)
        prefs = await db.get_user_category_prefs(username) if username else {}
        # Mute segments are cut only in "cut" mode; "mute" silences them (eligible_mutes) and
        # "leave" plays them unfiltered on edited streams (#184).
        cut_mutes = (await db.get_setting("enforcement_mute_mode", "leave")) == "cut"
        actions = {"skip", "mute"} if cut_mutes else {"skip"}
        return [
            (max(0, seg["start_ms"] - pre_ms), seg["end_ms"] + post_ms)
            for seg in segments
            if _is_filtered(seg, prefs) and _resolve_action(seg, prefs) in actions
        ]

    return provider


# Muted words closer than this become one silence: in a run of swears ("you m-f-ing f-er") the
# syllables between them would otherwise flicker through.
MUTE_JOIN_GAP_MS = 600


def join_mutes(ranges: list[Range], gap_ms: int = MUTE_JOIN_GAP_MS) -> list[Range]:
    """Merge mute ranges that overlap or sit within *gap_ms* of each other, in time order."""
    out: list[Range] = []
    for start, end in sorted(ranges):
        if out and start - out[-1][1] <= gap_ms:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def eligible_mutes(pad_ms: int = MUTE_PAD_MS) -> VersionRangesProvider:
    """Provider of the ranges whose audio this viewer's settings silence, when the mute mode is "mute".

    Each mute segment that fires for the viewer becomes a range padded by *pad_ms*; in "cut" and
    "leave" modes there are none (cut mode hands them to eligible_ranges instead).
    """
    from . import database as db
    from .filter_engine import _is_filtered, _resolve_action

    async def provider(rating_key: str, username: str | None, version_id: int | None = None) -> list[Range]:
        if (await db.get_setting("enforcement_mute_mode", "mute")) != "mute":
            return []
        if version_id is not None and version_id > 0:
            segments = await db.get_segments_for_version(version_id)
        else:
            segments = await db.get_active_segments_for_rating_key(rating_key)
        prefs = await db.get_user_category_prefs(username) if username else {}
        # Words placed by word_align or by hand are already padded to the word; only imported
        # mutes (whose timing is whatever the file said) get the extra cushion.
        ranges = [
            (max(0, seg["start_ms"] - pad), seg["end_ms"] + pad)
            for seg in segments
            if _is_filtered(seg, prefs) and _resolve_action(seg, prefs) == "mute"
            for pad in [0 if seg.get("precision") in ("word", "manual") else pad_ms]
        ]
        return join_mutes(ranges)

    return provider


def is_lan_address(host: str) -> bool:
    """True for a private, loopback or link-local address, i.e. a client on the server's network."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local


async def lan_client_controllable(client_id: str, remote_ip: str) -> bool:
    """Whether live skipping reaches this client.

    The session watcher records the truth per client (a player on the server's network
    that reports state). A client it has never seen is guessed from its address: local
    clients are assumed reachable, so they are left alone until the watcher learns better.
    """
    from . import database as db

    try:
        known = await db.get_client_control(client_id) if client_id else None
    except Exception as exc:
        # A database that predates the registry (or is being migrated) must not break playback.
        logger.warning("Client registry unavailable, guessing from the address: %s", exc)
        known = None
    return known if known is not None else is_lan_address(remote_ip)


async def db_filter_enabled(username: str) -> bool:
    """Filtering is on unless the user has an explicit record turning it off."""
    from . import database as db

    record = await db.get_user_filter(username)
    return record is None or bool(record["enabled"])


class SharedServerUsers:
    """The accounts this server is shared with, by the token each one's apps use on it.

    An app watching a server shared with it sends a token made for that server, which plex.tv's
    account lookup answers with 401. Only the owner's list of shares says whose it is. Without it
    every shared viewer was unknown, so their own filter settings were ignored.
    """

    TTL_S = 3600
    MIN_REFRESH_S = 60  # an unknown token (a share made just now) refreshes the list at most this often

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None):
        self._transport = transport
        self._names: dict[str, str] = {}
        self._loaded = float("-inf")
        self._lock = asyncio.Lock()

    async def __call__(self, token: str) -> str | None:
        async with self._lock:
            age = time.monotonic() - self._loaded
            if age > self.TTL_S or (token not in self._names and age > self.MIN_REFRESH_S):
                self._loaded = time.monotonic()  # set first: a failure waits for the next refresh too
                try:
                    self._names = await self._fetch() or self._names
                except (httpx.HTTPError, ElementTree.ParseError, ValueError, KeyError) as exc:
                    # The type only: the message can hold the request's address.
                    logger.warning("Could not read the accounts this server is shared with: %s", type(exc).__name__)
            return self._names.get(token)

    async def _fetch(self) -> dict[str, str]:
        from . import database as db

        plex_url = (await db.get_setting("plex_url", "")).rstrip("/")
        owner_token = await db.get_setting("plex_token", "")
        if not plex_url or not owner_token:
            return {}
        async with httpx.AsyncClient(transport=self._transport, timeout=5) as client:
            identity = await client.get(f"{plex_url}/identity", headers={"Accept": "application/json"})
            identity.raise_for_status()
            machine_id = identity.json()["MediaContainer"]["machineIdentifier"]
            shares = await client.get(f"https://plex.tv/api/servers/{machine_id}/shared_servers",
                                      headers={"X-Plex-Token": owner_token,
                                               "X-Plex-Client-Identifier": "cleanplex-stream-proxy"})
            shares.raise_for_status()
        names: dict[str, str] = {}
        for share in ElementTree.fromstring(shares.content).iter("SharedServer"):
            name = share.get("username") or share.get("name")
            if share.get("accessToken") and name:
                names[share.get("accessToken")] = name
        return names


class PlexTvUsers:
    """Resolve a Plex token to the account name Cleanplex keys its user settings by."""

    TTL_S = 600  # a token's owner does not change; this only bounds a revoked token's lifetime
    FAIL_TTL_S = 60  # a failed lookup is not retried on every request (plex.tv slow or down)

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None,
                 shared: Callable[[str], Awaitable[str | None]] | None = None):
        self._shared = shared  # asked about a token plex.tv does not know
        # Short timeout: playback start waits on this, and an unknown viewer is treated as filtered.
        self._client = httpx.AsyncClient(base_url="https://plex.tv", transport=transport, timeout=3)
        self._cache: dict[str, tuple[float, str | None]] = {}

    async def __call__(self, token: str) -> str | None:
        cached = self._cache.get(token)
        if cached and cached[0] > time.monotonic():
            return cached[1]
        try:
            resp = await self._client.get(
                "/api/v2/user", headers={"X-Plex-Token": token, "Accept": "application/json",
                                         "X-Plex-Client-Identifier": "cleanplex-stream-proxy"},
            )
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            name = await self._shared(token) if self._shared else None
            if name:
                self._cache[token] = (time.monotonic() + self.TTL_S, name)
                return name
            logger.warning("Could not identify the Plex user for a token: %s", exc)
            self._cache[token] = (time.monotonic() + self.FAIL_TTL_S, None)
            return None
        # Managed users have no username; their title is what Plex shows (and what sessions report).
        name = data.get("username") or data.get("title") or None
        if name:
            self._cache[token] = (time.monotonic() + self.TTL_S, name)
        return name

    async def aclose(self) -> None:
        await self._client.aclose()


async def db_keyframes(rating_key: str, version_id: int | None = None) -> list[int] | None:
    """Keyframes of a version's (or single-file title's) media file, if indexed and unchanged; None means re-encode."""
    from . import database as db
    from .keyframe_index import keyframes_for

    if version_id is not None and version_id > 0:
        if await db.count_parts_for_version(version_id) != 1:
            return None
        path = await db.get_file_for_rating_key(rating_key, version_id=version_id)
        return (await keyframes_for(path) or None) if path else None

    # Copy mode only for a title with exactly one file across parts: with several versions and no
    # version_id known, Plex could play a different version than the indexed one.
    if not rating_key or await db.count_parts_for_rating_key(rating_key) != 1:
        return None
    path = await db.get_file_for_rating_key(rating_key)
    return (await keyframes_for(path) or None) if path else None


def db_policy(
    pre_ms: int = 3000, post_ms: int = 3000, unknown_user_filtered: bool = True, ignore_client: bool = True
) -> Policy:
    """The production policy: filter switch and the viewer's own levels, for every client.

    Every client is edited by default (#184): since Plex's 2026 apps, phones, Apple TV and
    browsers accept no remote commands, so "live skipping reaches this client" is not a safe
    reason to leave a stream alone. ignore_client=False restores that check.
    """
    users = PlexTvUsers(shared=SharedServerUsers())
    provider = eligible_ranges(pre_ms, post_ms)
    return Policy(
        ranges_for=provider,
        version_ranges_for=provider,
        mutes_for=eligible_mutes(),
        client_controllable=None if ignore_client else lan_client_controllable,
        resolve_user=users,
        filter_enabled=db_filter_enabled,
        unknown_user_filtered=unknown_user_filtered,
        closers=[users.aclose],
    )


def create_proxy_app(
    plex_url: str,
    policy: Policy,
    token: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
    trust_forwarded_for: bool = False,
    ws_connect=None,
    keyframes_provider: Callable[..., Awaitable[list[int] | None]] | None = None,
    session_store: "SessionStore | None" = None,
    part_lookup: Callable[[int], Awaitable[str | None]] | None = None,
    part_version_lookup: Callable[[int], Awaitable[tuple[str, int] | None]] | None = None,
    media_version_lookup: Callable[[str, int], Awaitable[int | None]] | None = None,
) -> FastAPI:
    """Build the proxy app. *token* is added to requests that carry none (local testing only).

    *trust_forwarded_for* takes the client address from X-Forwarded-For; enable it only
    behind a proxy you control, since the header is otherwise client-supplied. *ws_connect*
    opens the upstream WebSocket (defaults to the websockets library); tests inject a fake.
    """
    state: dict = {
        "sessions": {},  # Plex transcode session id -> _Session
        "decisions": OrderedDict(),  # session id -> Decision, bounded
        "by_client": {},  # (client identifier, rating key) -> transcode session id, for progress reports
        "requests": deque(maxlen=5000),  # segment fetches: what the client really asked for
        "telemetry": deque(maxlen=2000),  # reports posted by the test page
        "part_decisions": {},  # (token, rating key, version_id) -> (expires, Decision)
    }

    async def _keyframes_for(rating_key: str, version_id: int | None = None) -> list[int] | None:
        if not keyframes_provider:
            return None
        if version_id:
            try:
                return await keyframes_provider(rating_key, version_id=version_id)
            except TypeError:
                return await keyframes_provider(rating_key)
        return await keyframes_provider(rating_key)

    async def _get_session(session_id: str) -> "_Session | None":
        """The edit state of a transcode session, reloaded from the store after a restart."""
        found = state["sessions"].get(session_id)
        if found is not None or not session_store or not session_id:
            return found
        stored = await session_store.load(session_id)
        if not stored:
            return None
        vid = int(stored.get("version_id") or 0)
        found = _Session(
            stored["rating_key"], stored["offset_ms"], spans=stored["spans"], removed=stored["removed"],
            ranges=stored["ranges"], username=stored["username"] or None, client_id=stored["client_id"],
            client_title=stored["client_title"],
            keyframes=await _keyframes_for(stored["rating_key"], vid or None),
            version_id=vid, mutes=stored.get("mutes") or [],
            muted={int(k): [tuple(w) for w in v] for k, v in ((stored.get("muted") or {}).get("windows") or {}).items()},
            muted_at={int(k): int(v) for k, v in ((stored.get("muted") or {}).get("at") or {}).items()},
        )
        found.after_cut = cut_boundaries(found.removed)
        state["sessions"][session_id] = found
        return found

    async def _save_session(session_id: str, sess: "_Session") -> None:
        if session_store:
            try:
                await session_store.save(session_id, {
                    "rating_key": sess.rating_key, "version_id": sess.version_id,
                    "username": sess.username, "client_id": sess.client_id,
                    "client_title": sess.client_title, "offset_ms": sess.offset_ms, "ranges": sess.ranges,
                    "spans": sess.spans, "removed": sess.removed, "mutes": sess.mutes,
                    "muted": {"windows": sess.muted, "at": sess.muted_at},
                })
            except Exception as exc:  # persistence must never break playback
                logger.warning("Could not store proxy session %s: %s", session_id, exc)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # One client for the life of the app (CLAUDE.md 5.3); closed on shutdown.
        app.state.client = httpx.AsyncClient(base_url=plex_url, transport=transport, timeout=60)
        yield
        await app.state.client.aclose()
        for close in policy.closers:
            await close()

    app = FastAPI(lifespan=lifespan)
    app.state.proxy_state = state

    def _params(request: Request) -> dict[str, str]:
        params = dict(parse_qsl(request.url.query, keep_blank_values=True))
        if token and "X-Plex-Token" not in params and "x-plex-token" not in request.headers:
            params["X-Plex-Token"] = token
        return params

    def _forward_headers(request: Request) -> dict[str, str]:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP and k.lower() != "content-length"}
        # httpx would otherwise ask Plex for gzip on behalf of a client that did not,
        # and raw-streaming that back would hand the client a body it cannot read.
        headers.setdefault("accept-encoding", "identity")
        for key, value in getattr(request.state, "header_overrides", {}).items():
            headers = {k: v for k, v in headers.items() if k.lower() != key}
            headers[key] = value
        return headers

    def _playback_ids(request: Request, params: dict[str, str]) -> tuple[str, str]:
        """(session id, rating key) of a playback request; blank when it names neither."""
        match = _RATING_KEY.search(params.get("path", ""))
        session_id = params.get("session") or request.headers.get("x-plex-session-identifier", "")
        return session_id, (match.group(1) if match else "")

    def _remote_ip(request: Request) -> str:
        if trust_forwarded_for and request.headers.get("x-forwarded-for"):
            return request.headers["x-forwarded-for"].split(",")[0].strip()
        return request.client.host if request.client else ""

    async def _decide_playback(request: Request, params: dict[str, str]) -> Decision | None:
        """The decision for this playback session, made once (on /decision or /start) and reused."""
        session_id, rating_key = _playback_ids(request, params)
        if not session_id or not rating_key:
            return None
        known = state["decisions"].get(session_id)
        if known:
            return known
        version_id: int | None = None
        if media_version_lookup is not None:
            raw_idx = params.get("mediaIndex")
            media_idx = int(raw_idx) if raw_idx is not None and raw_idx.lstrip("-").isdigit() else 0
            version_id = await media_version_lookup(rating_key, media_idx)
        client_id = params.get("X-Plex-Client-Identifier") or request.headers.get("x-plex-client-identifier", "")
        plex_token = params.get("X-Plex-Token") or request.headers.get("x-plex-token", "")
        product = params.get("X-Plex-Product") or request.headers.get("x-plex-product", "")
        decision = await decide(
            policy, rating_key, client_id, _remote_ip(request), plex_token, product, version_id=version_id,
            pass_token=params.get(PASS_PARAM) or request.headers.get(PASS_PARAM.lower(), ""),
        )
        logger.info("Stream decision for session %s (rating key %s, version %s, client %s): %s: %s",
                    session_id, rating_key, version_id, client_id or "?",
                    "EDIT" if decision.inject else "leave alone", decision.reason)
        state["decisions"][session_id] = decision
        while len(state["decisions"]) > 2000:
            state["decisions"].popitem(last=False)
        return decision

    def _remap_progress(request: Request, params: dict[str, str]) -> None:
        """Translate a progress report from the shortened stream's time back to the film's.

        The player reports offset + elapsed in the edited stream; Plex must store the real
        position or resume, history and "watched" would all land too early. The session is
        found by its transcode session id, else by (client, title).
        """
        raw = params.get("time")
        if raw is None or not str(raw).lstrip("-").isdigit():
            return
        session_id = request.headers.get("x-plex-session-identifier") or params.get("X-Plex-Session-Identifier", "")
        session = state["sessions"].get(session_id)
        if session is None:
            client_id = params.get("X-Plex-Client-Identifier") or request.headers.get("x-plex-client-identifier", "")
            rating_key = params.get("ratingKey", "")
            if not rating_key and params.get("key"):
                match = _RATING_KEY.search(params["key"])
                rating_key = match.group(1) if match else ""
            found = state["by_client"].get((client_id, rating_key))
            session = state["sessions"].get(found) if found else None
        if session is None or not session.spans:
            return
        params["time"] = str(edited_to_original(int(raw), session.spans))

    async def _refuse_part(part_id: int, request: Request, params: dict[str, str]) -> bool:
        """True when a direct file request must be refused: its version/title is flagged for this viewer (#184, #233)."""
        rating_key: str | None = None
        version_id: int | None = None
        if part_version_lookup is not None:
            info = await part_version_lookup(part_id)
            if info:
                rating_key, version_id = info[0], (info[1] or None)
        elif part_lookup is not None:
            rating_key = await part_lookup(part_id)
        else:
            return False
        if not rating_key:
            logger.info("Allowed direct file request for part %d: no title is known for it", part_id)
            return False
        plex_token = params.get("X-Plex-Token") or request.headers.get("x-plex-token", "")
        key = (plex_token, rating_key, version_id or 0)
        cached = state["part_decisions"].get(key)
        if cached and cached[0] > time.monotonic():
            decision = cached[1]
        else:
            client_id = params.get("X-Plex-Client-Identifier") or request.headers.get("x-plex-client-identifier", "")
            product = params.get("X-Plex-Product") or request.headers.get("x-plex-product", "")
            decision = await decide(
                policy, rating_key, client_id, _remote_ip(request), plex_token, product, version_id=version_id,
                pass_token=params.get(PASS_PARAM) or request.headers.get(PASS_PARAM.lower(), ""),
            )
            state["part_decisions"][key] = (time.monotonic() + _PART_DECISION_TTL_S, decision)
            if not decision.inject:
                logger.info("Allowed direct file request for rating key %s (version %s, part %d): %s",
                            rating_key, version_id, part_id, decision.reason)
        if decision.inject:
            # Fail closed: the original file of a flagged version cannot be edited.
            logger.info("Refused direct file request for rating key %s (version %s): %s",
                        rating_key, version_id, decision.reason)
        return decision.inject

    async def _note_segment(session_id: str, index: int) -> None:
        """Record a played cut when the client asks for the first segment after it."""
        state["requests"].append({"session": session_id, "segment": index})
        played = await _get_session(session_id)
        cut = played.after_cut.get(index) if played else None
        if played and cut is not None and cut not in played.recorded and cut < len(played.spans):
            played.recorded.add(cut)
            try:
                await record_cut_played(played, played.spans[cut])
            except Exception as exc:  # recording is bookkeeping; it must never break playback
                logger.warning("Could not record a skip for session %s: %s", session_id, exc)

    async def _serve_muted(session_id: str, index: int, request: Request, params: dict[str, str]) -> Response:
        """Serve segment *index* of a session with its audio silent inside the session's mute windows.

        The only segment bytes that pass through Python (CLAUDE.md 5.9): Plex's segment is spooled
        to a temporary file, ffmpeg copies its video and re-encodes its audio with the windows
        silenced, and the result is streamed from disk. Failing closed: if the mute fails the
        player gets a 503, never the unmuted original.
        """
        sess = await _get_session(session_id)
        windows = sess.muted.get(index) if sess else None
        if not windows:
            return Response(status_code=404)
        client: httpx.AsyncClient = request.app.state.client
        original = request.url.path.replace("-hayaa.ts", ".ts")
        workdir = Path(tempfile.mkdtemp(prefix="hayaa-mute-"))
        src, dst = workdir / "in.ts", workdir / "out.ts"
        encoding = ""
        try:
            # ffmpeg needs the plain TS bytes, but players built on OkHttp (Plex for Android) ask
            # for gzip and Plex then compresses the segment; the player never sees this body.
            headers = {**_forward_headers(request), "accept-encoding": "identity"}
            for attempt in range(_PLACEHOLDER_RETRIES + 1):
                upstream = await client.send(
                    client.build_request("GET", original, params=params, headers=headers), stream=True
                )
                encoding = upstream.headers.get("content-encoding", "")
                try:
                    if upstream.status_code != 200:
                        shutil.rmtree(workdir, ignore_errors=True)
                        return Response(status_code=upstream.status_code)
                    with src.open("wb") as fh:
                        if upstream.is_stream_consumed:  # some transports (the test mock) hand back a read body
                            await asyncio.to_thread(fh.write, upstream.content)
                        else:
                            # aiter_bytes, not aiter_raw: decoded even if Plex compresses regardless.
                            async for chunk in upstream.aiter_bytes():
                                await asyncio.to_thread(fh.write, chunk)
                finally:
                    await upstream.aclose()
                if src.stat().st_size > _PLACEHOLDER_MAX_BYTES or attempt == _PLACEHOLDER_RETRIES:
                    break
                await asyncio.sleep(_PLACEHOLDER_WAIT_S)
            if src.stat().st_size <= _PLACEHOLDER_MAX_BYTES:
                # Still Plex's not-ready placeholder: no audio in it, so it is passed on unchanged.
                logger.info("Segment %d of session %s is not ready at Plex; passing its placeholder on",
                            index, session_id)
                return FileResponse(src, media_type="video/mp2t",
                                    background=BackgroundTask(shutil.rmtree, workdir, ignore_errors=True))
            placed = await _exact_windows(sess, index, src)
            if placed is not None:
                windows = placed
            if placed is not None and not placed:
                # The playlist's nominal windows are cautious, so a segment next to the word is sent
                # here too. Measured, the word is not in this one: there is nothing to silence.
                logger.info("Segment %d of session %s holds no muted word; serving it unchanged", index, session_id)
                return FileResponse(src, media_type="video/mp2t",
                                    background=BackgroundTask(shutil.rmtree, workdir, ignore_errors=True))
            await stream_mute.mute_segment(src, dst, windows, from_audio=placed is not None)
        except Exception as exc:
            size = src.stat().st_size if src.exists() else 0
            head = ""
            if size:
                with src.open("rb") as fh:
                    head = fh.read(16).hex()
                # Keep the newest body that could not be muted, for diagnosis (one file, overwritten).
                shutil.copyfile(src, Path(tempfile.gettempdir()) / "hayaa-mute-last-failure.bin")
            shutil.rmtree(workdir, ignore_errors=True)
            logger.warning("Could not mute segment %d of session %s (%d bytes from Plex, encoding %r, starts %s): %s",
                           index, session_id, size, encoding, head, exc)
            return Response("Could not prepare the filtered audio for this part.", status_code=503)
        logger.info("Served segment %d of session %s with audio muted in %s", index, session_id, windows)
        await _record_muted(sess, index)
        return FileResponse(dst, media_type="video/mp2t",
                            background=BackgroundTask(shutil.rmtree, workdir, ignore_errors=True))

    async def _exact_windows(sess: "_Session", index: int, src: Path) -> list[tuple[float, float]] | None:
        """The session's mutes as windows from the segment's first audio sample, measured, or None.

        The segment's audio is matched against the source file (stream_mute.locate) to learn the film
        time it starts at; without a match the caller keeps the cautious nominal windows.
        """
        source = await _source_audio(sess.version_id)
        if source is None:
            return None
        nominal = sess.muted_at.get(index, 0) / 1000
        film_start = await stream_mute.locate(src, source[0], source[1], nominal,
                                              LOCATE_SEARCH_COPY_S if sess.keyframes else LOCATE_SEARCH_S)
        if film_start is None:
            return None
        return [
            (max(0.0, m_start / 1000 - film_start), m_end / 1000 - film_start)
            for m_start, m_end in sess.mutes
            if m_end / 1000 > film_start and m_start / 1000 < film_start + _LONGEST_SEGMENT_S
        ]

    async def _record_muted(sess: "_Session", index: int) -> None:
        if index in sess.mutes_recorded:
            return
        sess.mutes_recorded.add(index)
        try:
            await record_mutes_played(sess, index)
        except Exception as exc:  # bookkeeping must never break playback
            logger.warning("Could not record a mute: %s", exc)

    @app.get("/_proxy/authorize")
    async def authorize(request: Request) -> Response:
        """nginx auth_request for direct file requests: 204 to serve the bytes from Plex, 403 to refuse.

        nginx streams the file itself; only this yes/no reaches Python (X-Original-URI).
        """
        original = request.headers.get("x-original-uri", "")
        path, _, query = original.partition("?")
        part = _PART.match(path)
        params = dict(parse_qsl(query, keep_blank_values=True))
        if part and await _refuse_part(int(part.group(1)), request, params):
            return Response(status_code=403)
        return Response(status_code=204)

    @app.get("/_proxy/segment")
    async def segment_seen(request: Request) -> Response:
        """nginx auth_request for HLS segments: records played cuts and refuses removed ones.

        A removed segment is not in the edited playlist, but a player that builds segment URLs
        itself would otherwise get it straight from Plex (#184). Bytes come from Plex either way.
        """
        seg = _SEGMENT.match(request.headers.get("x-original-uri", "").partition("?")[0])
        if seg:
            sess = await _get_session(seg.group(1))
            if sess and int(seg.group(2)) in set(sess.removed):
                logger.info("Refused removed segment %s of session %s", seg.group(2), seg.group(1))
                return Response(status_code=403)
            if sess and int(seg.group(2)) in sess.muted:
                # Its audio carries a muted line: only the -hayaa copy may be played.
                logger.info("Refused unmuted segment %s of session %s", seg.group(2), seg.group(1))
                return Response(status_code=403)
            await _note_segment(seg.group(1), int(seg.group(2)))
        return Response(status_code=204)

    @app.get("/_proxy/report")
    async def report() -> JSONResponse:
        """Segment fetches and test-page telemetry recorded so far, for verifying a run."""
        sessions = {
            sid: {"rating_key": s.rating_key, "offset_ms": s.offset_ms, "spans": s.spans, "removed": s.removed}
            for sid, s in state["sessions"].items()
        }
        decisions = {sid: {"inject": d.inject, "reason": d.reason, "username": d.username}
                     for sid, d in state["decisions"].items()}
        return JSONResponse(
            {"requests": list(state["requests"]), "telemetry": list(state["telemetry"]),
             "sessions": sessions, "decisions": decisions}
        )

    @app.get("/_proxy/plan")
    async def plan(session: str) -> JSONResponse:
        """The cut spans (original timeline, ms) applied to a session, for the test page's scripted run."""
        found = state["sessions"].get(session)
        return JSONResponse({"spans": found.spans if found else []})

    @app.post("/_proxy/telemetry")
    async def telemetry(request: Request) -> JSONResponse:
        """Record one event reported by the test page."""
        state["telemetry"].append(await request.json())
        return JSONResponse({"ok": True})

    @app.get("/_proxy/test", response_class=HTMLResponse)
    async def test_page(rating_key: str, offset: int = 0, scenario: int = 0, marks: str = "") -> HTMLResponse:
        """Serve a page that plays the title through this proxy and reports what happens."""
        page = TEST_PAGE.replace("__RATING_KEY__", rating_key).replace("__OFFSET__", str(offset))
        page = page.replace("__MARKS__", ",".join(m for m in marks.split(",") if m.strip().isdigit()))
        return HTMLResponse(page.replace("__SCENARIO__", "true" if scenario else "false"))

    @app.websocket("/{path:path}")
    async def proxy_websocket(websocket: WebSocket, path: str) -> None:
        """Pass Plex's notification socket through, so apps that rely on it keep working."""
        await websocket.accept(subprotocol=(websocket.scope.get("subprotocols") or [None])[0])
        query = websocket.url.query
        upstream_url = plex_url.replace("http", "ws", 1).rstrip("/") + "/" + path + (f"?{query}" if query else "")
        connect = ws_connect or _open_upstream_ws
        try:
            async with connect(upstream_url) as upstream:

                async def down() -> None:
                    async for message in upstream:
                        if isinstance(message, bytes):
                            await websocket.send_bytes(message)
                        else:
                            await websocket.send_text(message)

                async def up() -> None:
                    while True:
                        message = await websocket.receive()
                        if message["type"] == "websocket.disconnect":
                            return
                        if message.get("bytes") is not None:
                            await upstream.send(message["bytes"])
                        elif message.get("text") is not None:
                            await upstream.send(message["text"])

                tasks = [asyncio.create_task(down()), asyncio.create_task(up())]
                _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
        except Exception as exc:
            logger.debug("WebSocket proxy to %s ended: %s", upstream_url.split("?")[0], exc)
        finally:
            try:
                await websocket.close()
            except RuntimeError:
                pass  # already closed by the client

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"])
    async def proxy(path: str, request: Request) -> Response:
        """Forward to Plex, forcing HLS transcode on playback requests and editing variant playlists."""
        client: httpx.AsyncClient = request.app.state.client
        full_path = "/" + path
        params = _params(request)

        part = _PART.match(full_path)
        if part and await _refuse_part(int(part.group(1)), request, params):
            return Response("This title is filtered for this viewer; play it again to get the filtered stream.",
                            status_code=403)

        if full_path in _START_PATHS or full_path == _DECISION_PATH:
            decision = await _decide_playback(request, params)
            if decision and decision.inject:
                extra = params.get("X-Plex-Client-Profile-Extra") or request.headers.get("x-plex-client-profile-extra", "")
                logger.info("Playback request %s from %s: protocol=%s directPlay=%s directStream=%s "
                            "mediaIndex=%s profile-extra=%s", full_path.rsplit("/", 1)[-1],
                            params.get("X-Plex-Product") or request.headers.get("x-plex-product", ""),
                            params.get("protocol"), params.get("directPlay"), params.get("directStream"),
                            params.get("mediaIndex"), extra[:600])
            if decision and decision.inject and (
                params.get("protocol", "hls") != "hls" or full_path.endswith(".mpd")
            ):
                # Only HLS playlists are edited; any other stream of a flagged title is refused (#184).
                logger.info("Refused %s stream for a filtered title", params.get("protocol") or "dash")
                return Response("This title is filtered for this viewer and needs an HLS stream.", status_code=403)
            if decision and decision.inject:
                # Direct play would bypass the edit entirely, so take it off the table. With the
                # file's keyframes known the video is copied, keeping 4K/HDR intact; otherwise it is
                # re-encoded, whose segments fall on an exact grid.
                _, rk = _playback_ids(request, params)
                keyframes = await _keyframes_for(rk, decision.version_id or None)
                params.update({"directPlay": "0", "directStream": "1" if keyframes else "0"})
                if decision.mutes:
                    # A muted segment is rewritten on its own, which Matroska HLS fragments do not allow.
                    if params.get("X-Plex-Client-Profile-Extra"):
                        params["X-Plex-Client-Profile-Extra"] = mpegts_profile_extra(params["X-Plex-Client-Profile-Extra"])
                    if request.headers.get("x-plex-client-profile-extra"):
                        request.state.header_overrides = {"x-plex-client-profile-extra": mpegts_profile_extra(
                            request.headers["x-plex-client-profile-extra"])}
                if full_path in _START_PATHS:
                    session_id, rating_key = _playback_ids(request, params)
                    offset_ms = int(float(params.get("offset", "0") or 0) * 1000)
                    client_id = params.get("X-Plex-Client-Identifier") or request.headers.get("x-plex-client-identifier", "")
                    state["sessions"][session_id] = _Session(
                        rating_key, offset_ms, ranges=decision.ranges, username=decision.username, client_id=client_id,
                        client_title=params.get("X-Plex-Device-Name") or params.get("X-Plex-Product", ""),
                        keyframes=keyframes or None,
                        version_id=decision.version_id, mutes=decision.mutes,
                    )
                    if client_id:
                        state["by_client"][(client_id, rating_key)] = session_id
                    await _save_session(session_id, state["sessions"][session_id])

        if full_path in _PROGRESS_PATHS:
            _remap_progress(request, params)

        if full_path == _SUBTITLES_PATH:
            sid = params.get("session") or request.headers.get("x-plex-session-identifier", "")
            sub_session = await _get_session(sid)
            upstream = await client.send(
                client.build_request("GET", full_path, params=params, headers=_forward_headers(request)), stream=True
            )
            if sub_session is None or upstream.status_code != 200:
                return StreamingResponse(upstream.aiter_raw(), status_code=upstream.status_code,
                                         headers=_response_headers(upstream, decoded=False),
                                         background=BackgroundTask(upstream.aclose))
            if not sub_session.spans:
                # Subtitles can be asked for before the playlist; work out the cuts from it now.
                pl = await client.get(f"/video/:/transcode/universal/session/{sid}/base/index.m3u8",
                                      params={k: v for k, v in params.items() if k.lower().startswith("x-plex")},
                                      headers=_forward_headers(request))
                if pl.status_code == 200:
                    edit = edit_playlist(pl.text, sub_session.ranges, sub_session.offset_ms, sub_session.keyframes,
                                         sub_session.mutes)
                    sub_session.spans, sub_session.removed = edit.spans, edit.removed
                    sub_session.muted, sub_session.muted_at = edit.muted, edit.muted_at
                    sub_session.after_cut = cut_boundaries(edit.removed)
                    await _save_session(sid, sub_session)
            shifter = SubtitleShifter(sub_session.spans, sub_session.offset_ms)
            logger.info("Re-timing subtitles for session %s across %d cut(s)", sid, len(sub_session.spans))

            async def retimed():
                async for chunk in upstream.aiter_text():
                    out = shifter.feed(chunk)
                    if out:
                        yield out.encode()
                tail = shifter.close()
                if tail:
                    yield tail.encode()

            return StreamingResponse(retimed(), status_code=200, headers=_response_headers(upstream),
                                     background=BackgroundTask(upstream.aclose))

        variant = _VARIANT.match(full_path)
        if variant:
            # Some players (desktop WebKit) ask for the playlist with a Range header; Plex
            # answers 206 with a slice we cannot edit. A server may ignore Range, so fetch
            # and edit the whole playlist and answer 200.
            headers = {k: v for k, v in _forward_headers(request).items() if k.lower() not in ("range", "if-range")}
            upstream = await client.get(full_path, params=params, headers=headers)
            session = await _get_session(variant.group(1))
            if upstream.status_code != 200 or session is None:
                return Response(upstream.content, upstream.status_code, _response_headers(upstream))
            tags = [line[:200] for line in upstream.text.splitlines()[:12]
                    if line.startswith(("#EXT-X-MAP", "#EXT-X-VERSION", "#EXT-X-TARGETDURATION"))]
            logger.info("Playlist for session %s: %s", variant.group(1), tags)
            edit = edit_playlist(upstream.text, session.ranges, session.offset_ms, session.keyframes, session.mutes)
            session.spans = edit.spans
            session.removed = edit.removed
            session.muted, session.muted_at = edit.muted, edit.muted_at
            session.after_cut = cut_boundaries(edit.removed)
            await _save_session(variant.group(1), session)
            logger.info("Edited playlist for session %s: removed %d segment(s), %d ms; muting audio in %d",
                        variant.group(1), len(edit.removed), edit.removed_ms, len(edit.muted))
            return Response(edit.text, 200, _response_headers(upstream), media_type="application/vnd.apple.mpegurl")

        muted_segment = _MUTED_SEGMENT.match(full_path)
        if muted_segment:
            return await _serve_muted(muted_segment.group(1), int(muted_segment.group(2)), request, params)

        segment = _SEGMENT.match(full_path)
        if segment:
            seg_session = await _get_session(segment.group(1))
            if seg_session and int(segment.group(2)) in seg_session.muted:
                return Response(status_code=403)
            await _note_segment(segment.group(1), int(segment.group(2)))

        body = await request.body()
        upstream_request = client.build_request(
            request.method, full_path, params=params, headers=_forward_headers(request), content=body or None
        )
        upstream = await client.send(upstream_request, stream=True)
        if upstream.is_stream_consumed:
            # Some transports (the test mock) hand back an already-read body.
            return Response(upstream.content, upstream.status_code, _response_headers(upstream))
        return StreamingResponse(
            upstream.aiter_raw(),
            status_code=upstream.status_code,
            headers=_response_headers(upstream, decoded=False),
            background=BackgroundTask(upstream.aclose),
        )

    return app


def _open_upstream_ws(url: str):
    """Connect to Plex's WebSocket with the websockets library (a context manager)."""
    import websockets

    return websockets.connect(url, max_size=None)


def _response_headers(upstream: httpx.Response, decoded: bool = True) -> dict[str, str]:
    """Upstream headers minus hop-by-hop ones.

    decoded=True is for a body we re-read (httpx has already decompressed it), so its
    encoding and length no longer describe what we send. decoded=False is for raw
    streaming, where both stay correct.
    """
    # date/server: the ASGI server adds its own, and nginx warns about duplicates.
    skip = _HOP_BY_HOP | {"date", "server"} | ({"content-encoding", "content-length"} if decoded else set())
    return {k: v for k, v in upstream.headers.items() if k.lower() not in skip}


TEST_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cleanplex stream proxy test</title>
<style>body{font:14px -apple-system,sans-serif;margin:12px;background:#111;color:#ddd}video{width:100%;background:#000}pre{white-space:pre-wrap;font-size:11px}</style>
</head><body>
<video id="v" controls muted playsinline></video>
<pre id="log">starting</pre>
<script src="https://cdnjs.cloudflare.com/ajax/libs/hls.js/1.5.13/hls.min.js"></script>
<script>
const v = document.getElementById('v'), logEl = document.getElementById('log');
const sid = Math.random().toString(16).slice(2, 18);
const q = new URLSearchParams({
  path: '/library/metadata/__RATING_KEY__', mediaIndex: 0, partIndex: 0, protocol: 'hls', offset: __OFFSET__,
  fastSeek: 1, directPlay: 1, directStream: 1, maxVideoBitrate: 4000, videoQuality: 100, session: sid,
  'X-Plex-Client-Identifier': 'cleanplex-proxy-test-' + sid, 'X-Plex-Product': 'CleanplexProxyTest',
  'X-Plex-Platform': navigator.userAgent.includes('Safari') && !navigator.userAgent.includes('Chrome') ? 'iOS' : 'Chrome'
});
const url = '/video/:/transcode/universal/start.m3u8?' + q;
const events = [];
function note(type, extra) {
  const e = Object.assign({type, ms: Date.now(), t: +v.currentTime.toFixed(2), dur: isFinite(v.duration) ? +v.duration.toFixed(2) : null, ua: navigator.userAgent.slice(0, 60)}, extra || {});
  events.push(e); logEl.textContent = events.slice(-12).map(x => JSON.stringify(x)).join('\\n');
  fetch('/_proxy/telemetry', {method: 'POST', headers: {'content-type': 'application/json'}, body: JSON.stringify(e)}).catch(() => {});
}
['loadedmetadata', 'playing', 'waiting', 'stalled', 'seeking', 'seeked', 'ended', 'error'].forEach(n =>
  v.addEventListener(n, () => note(n, n === 'error' && v.error ? {code: v.error.code, msg: v.error.message} : {})));
let last = -1;
v.addEventListener('timeupdate', () => { const s = Math.floor(v.currentTime); if (s !== last) { last = s; note('tick'); } });
// Optional scripted run (?scenario=1), in the shortened stream's own time: play, jump to just before
// a cut and play across it, jump back across the first cut, then jump near the end.
const SCENARIO = __SCENARIO__;
const MARKS = '__MARKS__'.split(',').filter(Boolean).map(Number);  // control run: original-time cut starts to probe without cutting
async function scenario() {
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const until = (cond, ms) => new Promise(r => { const t0 = Date.now(); const i = setInterval(() => { if (cond() || Date.now() - t0 > ms) { clearInterval(i); r(); } }, 250); });
  await until(() => v.currentTime > 6, 60000);
  let spans = [];
  for (let i = 0; i < 20 && !spans.length; i++) { spans = (await (await fetch('/_proxy/plan?session=' + sid)).json()).spans; if (!spans.length) await wait(500); }
  if (!spans.length) spans = MARKS.map(m => [m * 1000, m * 1000]);  // control: same positions, nothing removed
  note('plan', {cuts: spans.length, removed_s: spans.reduce((a, [s, e]) => a + (e - s) / 1000, 0)});
  // Where a cut sits in the shortened stream: its original start minus everything removed before it.
  const edited = i => spans[i][0] / 1000 - spans.slice(0, i).reduce((a, [s, e]) => a + (e - s) / 1000, 0);
  const steps = [];
  for (const i of [0, Math.floor(spans.length / 2), spans.length - 1]) if (i < spans.length) steps.push(['play-across-cut-' + i, Math.max(0, edited(i) - 8), 22000]);
  steps.push(['jump-back-before-cut-0', Math.max(0, edited(0) - 8), 20000]);
  steps.push(['jump-near-end', v.duration - 6, 12000]);
  for (const [name, to, playFor] of steps) { note('step', {step: name, to: +to.toFixed(1)}); v.currentTime = to; await wait(playFor); }
  note('scenario-done');
}
// Plex refuses to start a transcode for a session that has no decision, so ask first, as its apps do.
async function begin() {
  const d = await fetch('/video/:/transcode/universal/decision?' + q, {headers: {Accept: 'application/json'}});
  note('decision', {status: d.status});
  const forceHls = new URLSearchParams(location.search).get('engine') === 'hls';  // exercise the MSE path (hls.js) where native HLS exists
  if (!forceHls && v.canPlayType('application/vnd.apple.mpegurl')) { v.src = url; note('engine', {engine: 'native'}); }
  else if (window.Hls && Hls.isSupported()) { const h = new Hls(); h.loadSource(url); h.attachMedia(v); note('engine', {engine: 'hls.js'});
    h.on(Hls.Events.ERROR, (_, x) => note('hls-error', {fatal: x.fatal, details: x.details})); }
  else note('engine', {engine: 'none'});
  v.play().catch(e => note('play-rejected', {msg: String(e)}));
}
window.cleanplexSeek = t => { v.currentTime = t; };
begin().then(() => SCENARIO && scenario()).catch(e => note('begin-failed', {msg: String(e)}));
</script></body></html>
"""


def _lan_addresses() -> list[str]:
    """This machine's private IPv4 addresses, for the "open this URL" hint."""
    import socket

    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        return []
    return sorted({info[4][0] for info in infos if is_lan_address(info[4][0]) and not info[4][0].startswith("127.")})


def main() -> None:
    """Run the proxy standalone: python -m cleanplex.stream_proxy --cuts 60000-75000."""
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plex", default="http://127.0.0.1:32400")
    parser.add_argument("--port", type=int, default=7981)
    parser.add_argument("--cuts", default="", help="ms ranges applied to every title, e.g. 60000-75000,300000-310000")
    parser.add_argument("--unknown-user-unfiltered", action="store_true",
                        help="leave a viewer alone when their Plex token cannot be resolved (default: treat as filtered)")
    parser.add_argument("--force-inject", action="store_true",
                        help="testing: edit streams even for clients live skipping reaches (skips condition 1)")
    parser.add_argument("--no-migrate", action="store_true", help="do not run database migrations (use with a live database)")
    parser.add_argument("--trust-forwarded-for", action="store_true", help="take the client address from X-Forwarded-For")
    parser.add_argument("--db", default="", help="use each title's skip segments from this Cleanplex database instead of --cuts")
    parser.add_argument("--token", default=os.environ.get("PLEX_TOKEN", ""),
                        help="Plex token added to requests that carry none (default: $PLEX_TOKEN, keeps it out of ps)")
    args = parser.parse_args()
    if args.db:
        from pathlib import Path

        from . import database as db

        db.set_db_path(Path(args.db))
        if not args.no_migrate:
            asyncio.run(db.init_db())  # additive migrations: brings a copied database up to date
        policy = db_policy(unknown_user_filtered=not args.unknown_user_unfiltered, ignore_client=args.force_inject)
    else:
        policy = Policy(ranges_for=static_ranges(parse_cuts(args.cuts)))
    app = create_proxy_app(args.plex, policy, args.token, trust_forwarded_for=args.trust_forwarded_for)
    print(f"Stream proxy for {args.plex} on port {args.port}")
    for address in _lan_addresses():
        print(f"  Plex Web through the proxy: http://{address}:{args.port}/web")
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
