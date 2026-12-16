"""Parents-guide lookups for the nudity gate: the ContentAdvisoryProvider interface, its cache and rate limit.

A provider answers, for an IMDb id, a Sex & Nudity severity (none, mild, moderate, severe) and a
short note. Answers are cached per title in the content_advisory table and refreshed after
ADVISORY_MAX_AGE_DAYS. When a title's guide says "none", nudity_gate stops its nudity segments from
acting (except detections at 0.90 or above on a title whose rating is not excluded).

No provider ships enabled. Sites that forbid scraping (IMDb's own pages among them) are never
scraped. The sanctioned sources found are both licensed: IMDb's Parents Guide data through the IMDb
API on AWS Data Exchange (severity only in the advanced Parents Guide dataset) and Common Sense
Media's partner API (a "sex" content grid, by partnership agreement). A provider for either can be
added by implementing ContentAdvisoryProvider and returning it from get_provider() once a key exists.
The rating gate and the PG-13 rule work without any provider.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Protocol

from . import database as db
from .logger import get_logger

logger = get_logger(__name__)

SEVERITIES = ("none", "mild", "moderate", "severe")
ADVISORY_MAX_AGE_DAYS = 90
# Titles looked up per refresh call, and the gap between provider requests: a parents guide changes
# rarely, so a slow trickle is enough and stays far inside any API's limits.
REFRESH_BATCH = 50
MIN_INTERVAL_S = 1.0


@dataclass(frozen=True)
class Advisory:
    sex_nudity: str  # one of SEVERITIES
    note: str = ""


class ContentAdvisoryProvider(Protocol):
    name: str
    enabled: bool

    async def lookup(self, imdb_id: str) -> Advisory | None:
        """Return the title's Sex & Nudity advisory, or None when the provider has none."""
        ...


class DisabledProvider:
    """The shipped stub: no sanctioned source is configured, so it never answers."""

    name = "disabled"
    enabled = False

    async def lookup(self, imdb_id: str) -> Advisory | None:
        return None


_provider: ContentAdvisoryProvider = DisabledProvider()
_rate_lock = asyncio.Lock()
_last_call = 0.0


def get_provider() -> ContentAdvisoryProvider:
    return _provider


def set_provider(provider: ContentAdvisoryProvider) -> None:
    """Install a provider (tests, or a future licensed integration)."""
    global _provider
    _provider = provider


def imdb_id_from_guid(plex_guid: str) -> str:
    """The IMDb id in an imdb:// guid, else ''."""
    return plex_guid.split("imdb://", 1)[1].split("?")[0] if plex_guid.startswith("imdb://") else ""


async def _resolve_imdb_id(plex_guid: str, rating_key: str) -> str:
    imdb = imdb_id_from_guid(plex_guid)
    if imdb or not rating_key:
        return imdb
    try:
        from . import plex_client

        return await plex_client.get_client().get_imdb_id(rating_key)
    except Exception as exc:
        logger.debug("No IMDb id for %s: %s", plex_guid, exc)
        return ""


async def _rate_limited_lookup(provider: ContentAdvisoryProvider, imdb_id: str) -> Advisory | None:
    global _last_call
    async with _rate_lock:
        wait = MIN_INTERVAL_S - (time.monotonic() - _last_call)
        if wait > 0:
            await asyncio.sleep(wait)
        try:
            return await provider.lookup(imdb_id)
        finally:
            _last_call = time.monotonic()


async def refresh(limit: int = REFRESH_BATCH) -> int:
    """Fill or renew the cache for up to `limit` titles with nudity segments; return titles cached.

    Does nothing (and makes no request) without an enabled provider.
    """
    provider = get_provider()
    if not provider.enabled:
        return 0
    done = 0
    for item in await db.get_guids_without_advisory(ADVISORY_MAX_AGE_DAYS, limit):
        imdb = await _resolve_imdb_id(item["plex_guid"], str(item.get("rating_key") or ""))
        if not imdb:
            continue
        try:
            adv = await _rate_limited_lookup(provider, imdb)
        except Exception as exc:
            logger.warning("Parents guide lookup failed for %s: %s", imdb, exc)
            continue
        severity = adv.sex_nudity.lower() if adv and adv.sex_nudity.lower() in SEVERITIES else ""
        await db.set_content_advisory(item["plex_guid"], imdb, provider.name, severity, adv.note if adv else "")
        done += 1
    return done
