"""Subtitle-driven profanity detection: emits muted language segments.

Unlike the NudeNet scanner this needs no frames and no inference — it reads the
subtitle track and matches a wordlist, so a title costs seconds rather than
minutes. VideoSkip uses the same approach for its Exchange files, which is why
imported `.skp` profanity cues line up with what this produces.

Mute, not skip: a spoken word lasts under a second, and seeking around it would
be both jarring and imprecise. What this module stores is the line that holds the
word; word_align then finds the word itself in the audio.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from .logger import get_logger
from . import database as db
from . import events, plex_summary
from .frame_extractor import _FFMPEG_BIN, _FFPROBE_BIN
from .importers._common import SEVERITY_RANK

logger = get_logger(__name__)

# segments.precision of a language hit: 'line' is the subtitle cue holding the word (never acted on),
# 'word' the word placed in the audio by word_align, 'manual' placed by hand in the review list,
# 'unresolved' a line no tier of word_align could place.
PRECISION_LINE = "line"
PRECISION_WORD = "word"
PRECISION_MANUAL = "manual"
PRECISION_UNRESOLVED = "unresolved"

# Sidecar subtitle extensions, most preferred first.
_SIDECAR_SUFFIXES = (".srt", ".vtt")

# Hayaa scans English subtitles only: the wordlist is English, and another language's cue timings
# would mute the wrong moments. Bazarr writes sidecars with Plex naming (Movie.en.srt, Movie.en.sdh.srt).
_ENGLISH_TAGS = ("en", "eng", "english")
_HEARING_TAGS = {"hi", "sdh", "cc"}
# Embedded subtitle codecs ffmpeg can turn into SRT text. Anything else (PGS, VobSub, DVB, closed
# captions) is a picture or needs OCR, so it is not read; a title with only those awaits a sidecar.
_TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
# Words in a track title that mark subtitles for the deaf and hard of hearing. SDH adds sound cues
# ("[gunshot]") and speaker names but carries the same dialogue, so it is used only without a full track.
_SDH_TITLE = re.compile(r"\b(sdh|cc|hoh|hearing[ -]?impaired|deaf)\b", re.IGNORECASE)

# subtitle_scan_state.status values.
STATUS_SCANNED = "scanned"
STATUS_AWAITING = "awaiting_subtitles"

# Word or phrase -> severity. The viewer's level for the language category decides what
# is muted, by the same level math as every other category (high at level 1 and up,
# medium 2, low 3, minimal 4 only). "God", "Jesus", "Christ" and "Lord" are never listed
# alone: only exclamations are, so prayer and scripture are not muted.
DEFAULT_WORDLIST: dict[str, str] = {
    # High is what the lightest level mutes: these two words and their compounds, nothing else.
    **dict.fromkeys([
        "fuck", "motherfuck", "motherfucker", "clusterfuck", "mindfuck", "fuckface", "fuckhead", "fuckup",
        "fuckwit", "fuckboy", "fuckable", "unfuck", "unfucking", "fuckin",
        "shit", "bullshit", "bullshitter", "horseshit", "dipshit", "apeshit", "batshit", "chickenshit",
        "dogshit", "jackshit", "shithead", "shithole", "shitbag", "shitface", "shitfaced", "shitload",
        "shitshow", "shitstorm", "shitless", "shittiest", "shittier",
    ], "high"),
    **dict.fromkeys([
        "arse", "arsehole", "ass", "asshole", "bastard", "bitch", "bollocks", "cock",
        "crap", "cunt", "dick", "dickhead", "dyke", "fag", "faggot", "jackass", "jerkoff", "nigga",
        "nigger", "piss", "prick", "pussy", "retard", "slut", "twat", "wanker", "whore",
        "goddamn", "god damn", "oh my god", "jesus christ", "for christ's sake",
        "christ almighty", "jesus h christ",
    ], "medium"),
    **dict.fromkeys(["damn", "hell"], "low"),
    **dict.fromkeys([
        "sucks", "freaking", "frickin", "idiot", "stupid", "shut up", "dang", "heck",
        "darn", "gosh",
    ], "minimal"),
}

# Matches a listed word plus an optional doubled final consonant and common suffixes, so
# "shitting" and "fucked" are caught. Only the word's own last letter may double: any
# letter used to be accepted, which turned "hell" into a match for "hello".
_DOUBLED = "|".join(f"(?<={c}){c}" for c in "bcdfgklmnprstvz")
_SUFFIX_PATTERN = rf"(?:{_DOUBLED})?(?:s|es|d|ed|ing|er|ers|y)?"

# Whole words a suffixed entry would otherwise catch ("dang" + "er").
_NOT_PROFANITY = frozenset({"danger", "dangers"})

# Words of a phrase may be split by any run of spaces, line breaks or hyphens, an
# apostrophe may be straight, curly or missing, and a possessive "'s" may be dropped
# altogether ("for Christ sake").
_SEPARATOR = r"[\s\-]+"
_APOSTROPHE = "['’]?"

_SRT_CUE_RE = re.compile(
    r"(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3})\s*-+>\s*(\d{1,2}:\d{2}:\d{2}[.,]\d{1,3})\s*\n(.*?)(?=\n\s*\n|\Z)",
    re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>|\{[^}]+\}")


def _to_ms(value: str) -> int:
    hours, minutes, rest = value.replace(",", ".").split(":")
    return int(round((int(hours) * 3600 + int(minutes) * 60 + float(rest)) * 1000))


def _canonical(text: str) -> str:
    """Lower-case *text* with separators collapsed and curly apostrophes straightened."""
    return re.sub(r"[\s\-]+", " ", text.lower().replace("’", "'")).strip()


def _is_phrase(entry: str) -> bool:
    return re.search(r"[\s\-]", entry.strip()) is not None


def _entry_regex(entry: str) -> str:
    parts = []
    for word in re.split(r"[\s\-]+", entry.strip().lower().replace("’", "'")):
        if word.endswith("'s"):
            parts.append(re.escape(word[:-2]).replace("'", _APOSTROPHE) + f"(?:{_APOSTROPHE}s)?")
        else:
            parts.append(re.escape(word).replace("'", _APOSTROPHE))
    return _SEPARATOR.join(parts)


def build_pattern(words) -> re.Pattern:
    """Compile a word-boundary regex for the given words and phrases (a list or a dict's keys).

    Single words take suffixes. Phrases match as written and never as a possessive, so
    "Jesus Christ!" matches but "in Jesus Christ's name" does not.
    """
    entries = {w.strip().lower() for w in words if w and w.strip()}
    if not entries:
        # An empty list must never compile to a pattern that matches everything.
        return re.compile(r"(?!x)x")
    # Longest first: alternation takes the first branch that fits, and the longer entry
    # ("jesus h christ" over "jesus christ") carries the more specific severity.
    ordered = sorted(entries, key=lambda e: (-len(e), e))
    phrases = [_entry_regex(e) for e in ordered if _is_phrase(e)]
    singles = [_entry_regex(e) for e in ordered if not _is_phrase(e)]
    branches = []
    if phrases:
        branches.append(rf"(?P<phrase>{'|'.join(phrases)})(?!['’]s\b)")
    if singles:
        branches.append(rf"(?P<word>{'|'.join(singles)}){_SUFFIX_PATTERN}")
    return re.compile(rf"\b(?:{'|'.join(branches)})\b", re.IGNORECASE)


def parse_subtitles(text: str) -> list[dict]:
    """Parse SRT or WebVTT text into {"start_ms", "end_ms", "text"} cues."""
    body = text.replace("\r\n", "\n").replace("\r", "\n")
    cues = []
    for match in _SRT_CUE_RE.finditer(body):
        content = _TAG_RE.sub("", match.group(3)).replace("\n", " ").strip()
        if content:
            cues.append({
                "start_ms": _to_ms(match.group(1)),
                "end_ms": _to_ms(match.group(2)),
                "text": content,
            })
    return cues


def severity_of(word: str, severities: dict[str, str] | None) -> str:
    """Severity of one matched word or phrase ("fucking" -> the entry "fuck"); high when unknown."""
    if not severities:
        return "high"
    canon = _canonical(word)
    for entry, sev in sorted(severities.items(), key=lambda kv: -len(kv[0])):
        if entry and entry.strip() and build_pattern([entry]).fullmatch(canon):
            return sev
    return "high"


def find_hits(
    cues: list[dict],
    pattern: re.Pattern,
    severities: dict[str, str] | None = None,
) -> list[dict]:
    """Return one language line (precision 'line') for every cue containing listed words.

    A line is only a pointer: word_align finds each word inside it in the audio and replaces it
    with word-level segments, and enforcement never acts on a line itself. So cues are neither
    padded nor merged; each keeps its own text (cue_text) for Whisper to check against.

    *severities* maps each entry to its severity; a line takes the highest among the entries
    it matched. Without it (or for an entry it lacks) every hit is high.
    """
    # One regex per entry, longest first, to tell which entry a match came from: phrases
    # match loosely (separators, apostrophes), so the matched text is not a dict key.
    entries = [
        (re.compile(_entry_regex(k), re.IGNORECASE), v)
        for k, v in sorted((severities or {}).items(), key=lambda kv: -len(kv[0]))
        if k and k.strip()
    ]
    hits = []
    for cue in cues:
        found: list[str] = []
        severity = None
        for match in pattern.finditer(cue["text"]):
            word = _canonical(match.group(0))
            if word in _NOT_PROFANITY:
                continue
            stem = next(g for g in match.groupdict().values() if g)
            entry_severity = next((sev for rx, sev in entries if rx.fullmatch(stem)), "high")
            if severity is None or SEVERITY_RANK[entry_severity] > SEVERITY_RANK[severity]:
                severity = entry_severity
            if word not in found:
                found.append(word)
        if not found:
            continue
        hits.append({
            "start_ms": cue["start_ms"],
            "end_ms": cue["end_ms"],
            "category": "language",
            "severity": severity,
            "action": "mute",
            "channel": "audio",
            "labels": ",".join(found),
            "confidence": 1.0,
            "precision": PRECISION_LINE,
            "cue_text": cue["text"],
        })
    return hits


def _sidecar_rank(media_stem: str, name: str) -> tuple[int, int] | None:
    """Rank an English sidecar for the media (lower is better), or None if it isn't one.

    en.srt > en.sdh/hi/cc.srt > eng/english (plain, then sdh/hi/cc) > plain Movie.srt; .srt before .vtt.
    Forced subtitles only cover the foreign-language parts, so they never count.
    """
    lower = name.lower()
    ext = next((e for e in _SIDECAR_SUFFIXES if lower.endswith(e)), None)
    prefix = media_stem.lower() + "."
    if ext is None or not lower.startswith(prefix):
        return None
    middle = lower[len(prefix):-len(ext)]
    if not middle:
        return (3, _SIDECAR_SUFFIXES.index(ext))
    tags = middle.split(".")
    if "forced" in tags:
        return None
    lang, rest = tags[0], tags[1:]
    if lang not in _ENGLISH_TAGS or len(rest) > 1 or (rest and rest[0] not in _HEARING_TAGS):
        return None
    rank = (0 if not rest else 1) if lang == "en" else 2
    # Within a rank: plain before sdh/hi/cc, then .srt before .vtt.
    return (rank, (1 if rest else 0) * 10 + _SIDECAR_SUFFIXES.index(ext))


def find_sidecar_subtitle(media_path: str) -> Path | None:
    """Return the best English subtitle file beside the media (Plex/Bazarr naming), or None.

    Matches Movie.en.srt, Movie.eng.srt, Movie.english.srt, their .hi/.sdh/.cc variants and plain
    Movie.srt (and the same for .vtt), case-insensitively. Skips forced and other-language files.
    """
    media = Path(media_path)
    try:
        entries = list(media.parent.iterdir())
    except OSError:
        return None
    best = None
    for entry in entries:
        rank = _sidecar_rank(media.stem, entry.name)
        if rank is None or not entry.is_file():
            continue
        if best is None or (rank, entry.name) < (best[0], best[1]):
            best = (rank, entry.name, entry)
    return best[2] if best else None


def _track_tags(stream: dict) -> dict[str, str]:
    return {str(k).lower(): str(v) for k, v in (stream.get("tags") or {}).items()}


def _is_english_text_track(stream: dict) -> bool:
    tags = _track_tags(stream)
    if tags.get("language", "").strip().lower() not in _ENGLISH_TAGS:
        return False
    if str(stream.get("codec_name", "")).lower() not in _TEXT_CODECS:
        return False
    disposition = stream.get("disposition") or {}
    if disposition.get("forced") or disposition.get("comment"):
        return False
    return "commentary" not in tags.get("title", "").lower()


def _is_sdh_track(stream: dict) -> bool:
    if (stream.get("disposition") or {}).get("hearing_impaired"):
        return True
    return bool(_SDH_TITLE.search(_track_tags(stream).get("title", "")))


def choose_embedded_track(streams: list[dict]) -> int | None:
    """Pick the English text subtitle track to scan, as its position among subtitle streams (-map 0:s:N).

    Full-text English beats SDH; within each, the first track wins. Forced, commentary, image (PGS)
    and other-language tracks never count. None when no track qualifies.
    """
    candidates = [i for i, st in enumerate(streams) if _is_english_text_track(st)]
    full = [i for i in candidates if not _is_sdh_track(streams[i])]
    return (full or candidates or [None])[0]


async def extract_embedded_subtitle(file_path: str, language: str = "eng") -> str | None:
    """Pull the best English text subtitle track out as SRT text, or None if there isn't one.

    Track choice is choose_embedded_track: full text before SDH; image tracks (PGS, DVD, DVB), forced
    and commentary tracks are skipped, and another language is never used. `language` stays for
    callers and must be English.
    """
    if language.lower() not in _ENGLISH_TAGS:
        logger.warning("Subtitle scanning is English only; ignoring requested language %r", language)
        return None
    probe = await asyncio.create_subprocess_exec(
        _FFPROBE_BIN,
        "-loglevel", "error",
        "-select_streams", "s",
        "-show_entries",
        "stream=index,codec_name:stream_tags=language,title:stream_disposition=forced,comment,hearing_impaired",
        "-of", "json",
        file_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out, _ = await probe.communicate()
    if probe.returncode != 0:
        return None

    try:
        streams = json.loads(out.decode("utf-8", errors="replace")).get("streams", [])
    except json.JSONDecodeError:
        return None

    # The position among subtitle streams is what -map 0:s:N takes.
    chosen = choose_embedded_track(streams)
    if chosen is None:
        return None

    proc = await asyncio.create_subprocess_exec(
        _FFMPEG_BIN,
        "-loglevel", "error",
        "-i", file_path,
        "-map", f"0:s:{chosen}",
        "-f", "srt",
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    srt_out, _ = await proc.communicate()
    if proc.returncode != 0 or not srt_out:
        return None
    return srt_out.decode("utf-8", errors="replace")


async def load_wordlist() -> dict[str, str]:
    """Return the configured wordlist as {word: severity}, falling back to the default.

    The setting is a JSON object {"word": "high|medium|low|minimal"}. The older JSON array
    is still accepted with every entry high, which is how it was filtered before tiers.
    """
    raw = await db.get_setting("profanity_wordlist", "")
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("profanity_wordlist is not valid JSON — using the default list")
            parsed = None
        if isinstance(parsed, list) and parsed:
            return {str(w): "high" for w in parsed}
        if isinstance(parsed, dict) and parsed:
            wordlist = {}
            for word, severity in parsed.items():
                severity = str(severity).strip().lower()
                if severity not in SEVERITY_RANK:
                    # Fail strict: an unknown severity mutes at every level, as before tiers.
                    logger.warning("profanity_wordlist: %r has unknown severity %r — using high", word, severity)
                    severity = "high"
                wordlist[str(word)] = severity
            return wordlist
    return dict(DEFAULT_WORDLIST)


async def scan_title(
    plex_guid: str,
    title: str,
    file_path: str,
    language: str = "eng",
    version_id: int | None = None,
) -> int:
    """Scan one title's English subtitles and store language segments. Returns the count stored.

    Prefers an English sidecar (Bazarr), then an embedded English text track. With neither, the title is
    marked awaiting subtitles (not scanned) so the library watcher scans it once an English .srt appears,
    and any language segments it already has are left as they are.
    A scan replaces the version's earlier subtitle segments, except ones a user marked or relabeled
    (db.replace_subtitle_segments), so running it again never duplicates. Other sources are untouched.
    """
    # Folder listing and file reads run in a worker thread: on a network share they can take
    # seconds, and the event loop also drives live playback skipping.
    found = await asyncio.to_thread(_read_sidecar, file_path)
    if found is not None:
        sidecar, text, mtime = found
        source = str(sidecar)
    else:
        text = await extract_embedded_subtitle(file_path, language)
        source, mtime = "embedded", 0

    if not text:
        logger.info("No English subtitles for '%s' - awaiting subtitles; it will be scanned when an "
                    "English .srt appears", title)
        await db.set_subtitle_scan_state(plex_guid, version_id, title, file_path, STATUS_AWAITING)
        return 0

    wordlist = await load_wordlist()
    segments = find_hits(parse_subtitles(text), build_pattern(wordlist), wordlist)
    # Stamp the track these timings came from: they do not hold for a dub.
    for seg in segments:
        seg["language"] = "eng"
    count = await db.replace_subtitle_segments(plex_guid, title, segments, version_id=version_id)
    await db.set_subtitle_scan_state(plex_guid, version_id, title, file_path, STATUS_SCANNED, source, mtime)
    events.publish("segments_changed", guid=plex_guid)
    if not segments:
        logger.info("No listed words found in subtitles for '%s'", title)
    else:
        logger.info("Found %d language line(s) in '%s'; queued for word timing", count, title)
        from . import word_align
        word_align.schedule()
    return count


# ── Language step after video scans ───────────────────────────────────────────
# Video scans hand titles here instead of scanning subtitles themselves, so a slow embedded-track
# extraction (ffmpeg reads the whole file) never holds a scan worker. One worker drains the queue
# in order; a title queued again while waiting is scanned once. The worker exits when the queue
# is empty and the next schedule_scan starts a new one: nothing here is bound to one event loop.
_pending: dict[tuple[str, int], tuple[str, str]] = {}
_worker: asyncio.Task | None = None


def schedule_scan(plex_guid: str, title: str, file_path: str, version_id: int | None = None) -> None:
    """Queue a title (version) for a subtitle scan in the background and return at once."""
    global _worker
    if not file_path:
        return
    _pending[(plex_guid, version_id or 0)] = (title, file_path)
    # Safe without a lock: _drain checks _pending and finishes with no await in between, so a
    # title added while the worker runs is always picked up, by it or by the task started here.
    if _worker is None or _worker.done():
        _worker = asyncio.get_running_loop().create_task(_drain(), name="subtitle-scan")


async def _drain() -> None:
    while _pending:
        (plex_guid, vid), (title, file_path) = next(iter(_pending.items()))
        del _pending[(plex_guid, vid)]
        try:
            if await scan_title(plex_guid, title, file_path, version_id=vid or None):
                plex_summary.refresh_soon(plex_guid)
        except Exception as exc:  # one unreadable file must not stop the queue
            logger.warning("Subtitle scan failed for '%s': %s", title, exc)


async def wait_until_idle() -> None:
    """Return once every queued subtitle scan has run."""
    while _worker is not None and not _worker.done():
        await asyncio.wait({_worker})


async def backfill_scanned_titles() -> int:
    """Queue a subtitle scan for every finished version that never had one; return how many.

    Titles scanned before the language step ran after each video scan have no language segments
    (a full scan of Die Hard found none until its embedded track was scanned by hand). Run once at
    startup: a version leaves the list as soon as its scan records a state, so later starts find
    only titles that still need it.
    """
    versions = await db.get_versions_missing_subtitle_scan(limit=100_000)
    for v in versions:
        schedule_scan(v["plex_guid"], v["title"], v["file_path"], v["version_id"])
    if versions:
        logger.info("Queued %d already-scanned title version(s) for a subtitle scan", len(versions))
    return len(versions)


def _mtime(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _read_sidecar(media_path: str) -> tuple[Path, str, int] | None:
    """Blocking: the best English sidecar's path, text and mtime; call via asyncio.to_thread."""
    sidecar = find_sidecar_subtitle(media_path)
    if sidecar is None:
        return None
    try:
        text = sidecar.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return sidecar, text, _mtime(sidecar)


def _locate_sidecars(media_paths: list[str]) -> list[tuple[Path, int] | None]:
    """Blocking: each media file's best English sidecar and its mtime; call via asyncio.to_thread."""
    located = []
    for media_path in media_paths:
        sidecar = find_sidecar_subtitle(media_path)
        located.append((sidecar, _mtime(sidecar)) if sidecar is not None else None)
    return located


async def rescan_changed_subtitles() -> int:
    """Rescan titles whose English sidecar appeared, changed, or replaced the source last scanned.

    Covers titles awaiting subtitles (Bazarr has since downloaded an .en.srt) and titles scanned
    before from another source or an older copy of the file. Returns how many were rescanned.
    """
    rescanned = 0
    states = await db.get_subtitle_scan_states()
    # One folder listing per title, every library pass: off the event loop, which also runs
    # live playback skipping, in a single worker-thread call for the whole list.
    located = await asyncio.to_thread(_locate_sidecars, [st["file_path"] for st in states])
    for state, found in zip(states, located):
        if found is None:
            continue
        sidecar, mtime = found
        if (state["status"] == STATUS_SCANNED and state["source"] == str(sidecar)
                and int(state["source_mtime"] or 0) == mtime):
            continue
        version_id = state["version_id"] or None
        title = state["title"] or ""
        try:
            await scan_title(state["plex_guid"], title, state["file_path"], version_id=version_id)
            rescanned += 1
            logger.info("Rescanned subtitles for '%s' from %s", title, sidecar.name)
        except Exception as exc:  # one bad file must not stop the rest
            logger.warning("Subtitle rescan failed for '%s': %s", title, exc)
    return rescanned


# ── Subtitles for players that render their own (calyx) ────────────────────────
# Plex serves sidecar subtitle files but answers 501 for a track inside the video file, and a player
# that masks muted words in its subtitles needs the text, not a burned-in picture. These are the text
# codecs ffmpeg can write out as WebVTT; picture tracks (PGS, DVD, DVB) are burned in by Plex instead.
TEXT_SUBTITLE_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
_SUBS_CACHE_MAX = 400  # extracted tracks kept on disk; oldest removed first
_extract_lock = asyncio.Lock()  # one extraction at a time: each reads the whole video file


def _subs_cache_dir() -> Path:
    from .paths import DATA_DIR

    path = Path(DATA_DIR) / "subtitle-cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


async def extract_track_as_webvtt(file_path: str, stream_index: int) -> str | None:
    """The text subtitle track at ffmpeg stream *stream_index* (Plex's stream `index`) as WebVTT, or None.

    None when the file is missing, the stream is not a text subtitle, or ffmpeg fails. Results are cached
    under the data dir, keyed by path, size, mtime and stream (CLAUDE.md 5.7's file identity rule).
    """
    import hashlib

    src = Path(file_path)
    try:
        st = await asyncio.to_thread(src.stat)
    except OSError:
        return None
    key = hashlib.sha256(f"{file_path}|{st.st_size}|{int(st.st_mtime)}|{stream_index}".encode()).hexdigest()[:32]
    cached = _subs_cache_dir() / f"{key}.vtt"
    if cached.exists():
        return await asyncio.to_thread(cached.read_text, encoding="utf-8")
    async with _extract_lock:
        if cached.exists():
            return await asyncio.to_thread(cached.read_text, encoding="utf-8")
        probe = await asyncio.create_subprocess_exec(
            _FFPROBE_BIN, "-loglevel", "error", "-select_streams", str(stream_index),
            "-show_entries", "stream=index,codec_type,codec_name", "-of", "json", file_path,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, _ = await probe.communicate()
        try:
            streams = json.loads(out.decode("utf-8", errors="replace")).get("streams", []) if probe.returncode == 0 else []
        except json.JSONDecodeError:
            streams = []
        if not streams or streams[0].get("codec_type") != "subtitle" \
                or streams[0].get("codec_name") not in TEXT_SUBTITLE_CODECS:
            return None
        proc = await asyncio.create_subprocess_exec(
            _FFMPEG_BIN, "-loglevel", "error", "-i", file_path, "-map", f"0:{stream_index}",
            "-f", "webvtt", "pipe:1", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        vtt, _ = await proc.communicate()
        if proc.returncode != 0 or not vtt:
            logger.warning("Could not extract subtitle stream %d of %s", stream_index, file_path)
            return None
        text = vtt.decode("utf-8", errors="replace")
        await asyncio.to_thread(cached.write_text, text, encoding="utf-8")
        await asyncio.to_thread(_prune_subs_cache)
        return text


def _prune_subs_cache() -> None:
    files = sorted(_subs_cache_dir().glob("*.vtt"), key=lambda p: p.stat().st_mtime)
    for old in files[:-_SUBS_CACHE_MAX]:
        old.unlink(missing_ok=True)
