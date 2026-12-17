"""Session watcher and library poller."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from datetime import datetime

from .logger import get_logger
from . import database as db
from . import events
from . import filter_engine
from . import library_sync
from .scanner import scanner_loop

logger = get_logger(__name__)

# Ring buffer of recent skip events for the live dashboard. The durable history
# lives in the skip_events table; this is just the hot cache.
skip_events: deque[dict] = deque(maxlen=50)

# Floor for adaptive polling, so a session sitting right before a segment cannot
# drive the poll rate high enough to hammer the Plex API.
MIN_POLL_INTERVAL_S = 1.0
_last_sessions_signature: tuple = ()


async def session_watcher_loop(get_config_fn, get_client_fn) -> None:
    """Poll Plex sessions every `poll_interval` seconds and fire skips."""
    global _last_sessions_signature
    while True:
        config = await get_config_fn()

        if not config.is_configured():
            await asyncio.sleep(10)
            continue

        sessions = []
        try:
            client = get_client_fn()
            sessions = await client.get_active_sessions()
            # Tell the UI when streams start, stop or move. Whole seconds, so a paused
            # stream stops producing events while a playing one ticks each poll.
            signature = tuple(sorted((s.session_key, s.position_ms // 1000) for s in sessions))
            if signature != _last_sessions_signature:
                _last_sessions_signature = signature
                events.publish("sessions_changed")

            # Drop tracking state for sessions that ended, restoring volume for any
            # that stopped mid-mute. Plex reuses session keys, so stale entries
            # would otherwise suppress skips for unrelated playback.
            await filter_engine.reap({s.session_key for s in sessions}, client)

            for session in sessions:
                await _remember_client_control(session)
                user_filter = await db.get_user_filter(session.user)
                # Default: filter enabled if no explicit record
                if user_filter is None or user_filter["enabled"]:
                    await _backstop(session, client)
                    await filter_engine.process(
                        session,
                        client,
                        config.pre_buffer_ms,
                        config.post_buffer_ms,
                        config.poll_interval * 1000,
                    )

                    # Log skip event if a skip just happened (detect by checking _recently_skipped)
                    sk = filter_engine._recently_skipped.get(session.session_key, 0)
                    if sk and sk > session.position_ms:
                        skip_events.appendleft({
                            "time": datetime.now().isoformat(timespec="seconds"),
                            "user": session.user,
                            "title": session.full_title,
                            "position_ms": session.position_ms,
                            "client": session.client_title,
                        })

        except Exception as exc:
            logger.warning("Session watcher error: %s", exc)
            sessions = []

        await asyncio.sleep(await _next_poll_delay(sessions, config))


# Plex playback session ids already stopped by the backstop, so each is stopped once.
_backstopped: set[str] = set()
# A stream gets this long to show up in the proxy's sessions before it counts as a bypass:
# the proxy records a session at transcode start, Plex reports it a poll later.
BACKSTOP_GRACE_S = 20
_first_seen: dict[str, float] = {}


async def _backstop(session, client) -> None:
    """Stop a filtered viewer's stream of a flagged title that never passed the stream proxy (#184).

    Only once the front door is installed (enforcement_enabled): from then on every
    client reaches Plex through the proxy, so a stream it never saw came another way
    (relay, DLNA, a misconfigured firewall) and would play unfiltered.
    """
    if await db.get_setting("enforcement_enabled", "0") != "1" or await db.get_setting("enforcement_backstop", "1") != "1":
        return
    sid = session.playback_session_id
    if not sid or sid in _backstopped or not session.client_identifier:
        return
    if await db.is_proxied(session.client_identifier, session.rating_key):
        return
    from .stream_proxy import eligible_ranges, is_exempt_client

    # A player that filters for itself (calyx) was let through by the proxy on purpose.
    if is_exempt_client(session.client_identifier):
        return

    resolve_fn = getattr(db, "resolve_session_version", None)
    vid = (
        await resolve_fn(
            rating_key=session.rating_key,
            plex_guid=session.plex_guid,
            part_id=getattr(session, "part_id", 0),
            plex_media_id=getattr(session, "plex_media_id", ""),
            file_path=getattr(session, "file_path", ""),
        )
        if resolve_fn is not None
        else None
    )
    ranges = eligible_ranges()
    eligible = await (ranges(session.rating_key, session.user, vid) if vid else ranges(session.rating_key, session.user))
    if not eligible:
        return
    first = _first_seen.setdefault(sid, time.monotonic())
    if time.monotonic() - first < BACKSTOP_GRACE_S:
        return
    _backstopped.add(sid)
    stopped = await client.terminate_session(sid, "This title is filtered. Play it again to watch the filtered version.")
    logger.warning("Backstop %s %s's stream of '%s' on %s: it did not pass the stream proxy",
                   "stopped" if stopped else "could not stop", session.user, session.full_title, session.client_title)


# client_identifier -> last recorded value, so the DB is written only when it changes.
_recorded_control: dict[str, bool] = {}


async def _remember_client_control(session) -> None:
    """Record a client live skipping cannot reach (not a local player), for the stream proxy.

    Only the negative is recorded here. Whether commands really get through is learned from
    their outcome (PlexClient._record_reachability, #184): a reported player state proves nothing.
    """
    if not session.client_identifier:
        return
    if not (session.is_controllable and session.client_local) and _recorded_control.get(session.client_identifier) is not False:
        await db.record_client_control(session.client_identifier, False)
        _recorded_control[session.client_identifier] = False


async def _next_poll_delay(sessions, config) -> float:
    """Return how long to sleep before the next session poll.

    Polling tightens as a session approaches a segment and relaxes when every
    session is far from one. A fixed interval forces a trade between Plex API load
    and skip precision; this gives precision only where it is needed.
    """
    delay = float(config.poll_interval)
    if not sessions:
        return delay

    for session in sessions:
        try:
            sess_fn = getattr(db, "get_segments_for_session", None)
            if sess_fn is not None and (
                getattr(session, "part_id", 0) or getattr(session, "plex_media_id", "") or getattr(session, "file_path", "")
            ):
                segments = await sess_fn(
                    rating_key=session.rating_key,
                    plex_guid=session.plex_guid,
                    part_id=getattr(session, "part_id", 0),
                    plex_media_id=getattr(session, "plex_media_id", ""),
                    file_path=getattr(session, "file_path", ""),
                )
            else:
                segments = await db.get_segments_for_guid(session.plex_guid)
                if not segments and session.rating_key:
                    segments = await db.get_segments_by_rating_key(session.rating_key)
            upcoming = [
                s["start_ms"] - config.pre_buffer_ms - session.position_ms
                for s in segments
                if s["start_ms"] - config.pre_buffer_ms > session.position_ms
            ]
            if upcoming:
                delay = min(delay, max(MIN_POLL_INTERVAL_S, min(upcoming) / 1000.0))
        except Exception as exc:
            logger.debug("Could not compute poll delay for %s: %s", session.session_key, exc)

    return max(MIN_POLL_INTERVAL_S, delay)


# Kept under their old names for callers and tests; the logic lives in library_sync.
_import_sidecar = library_sync.import_sidecar
_item_versions_payload = library_sync.item_versions_payload


async def library_watcher_loop(get_config_fn, get_client_fn) -> None:
    """Every library_poll_interval_s: today's paced full pass when it is due, else an incremental pass."""
    first_run = True
    while True:
        if not first_run:
            await asyncio.sleep(await library_sync.poll_interval_s())
        first_run = False

        config = await get_config_fn()
        if not config.is_configured():
            continue

        try:
            client = get_client_fn()

            async def playing() -> bool:
                return bool(await client.get_active_sessions())

            # The incremental pass runs first even on a full-pass day, so new titles never wait
            # behind a full pass that is paused for playback.
            await library_sync.incremental_pass(client)
            if await library_sync.full_sync_due() and not await playing():
                await library_sync.full_pass(client, sessions_active=playing)
        except Exception as exc:
            logger.warning("Library watcher error: %s", exc)

        # Titles awaiting English subtitles get scanned once Bazarr's .en.srt appears, and a changed
        # sidecar is scanned again. Its own try: a subtitle problem must not hide library errors.
        try:
            from . import subtitle_scanner
            await subtitle_scanner.rescan_changed_subtitles()
        except Exception as exc:
            logger.warning("Subtitle rescan error: %s", exc)
