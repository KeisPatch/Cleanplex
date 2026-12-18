"""Word-level timing for subtitle language hits: finds the flagged word in the audio with Whisper.

The subtitle scanner only knows which line holds a listed word, and a line lasts seconds. Muting
the line silences the whole sentence; filtering is meant to silence the word. This module takes
each line the scanner stored (`precision='line'`), cuts the audio around it, transcribes it with
faster-whisper (word timestamps on) and replaces the line with one segment per word found
(`precision='word'`), padded by WORD_PAD_MS.

A line Whisper cannot place goes through the fixer tiers below (centre channel, whole mix with a
wider window, a larger model). When no tier finds every word the subtitle names, the audio decides
(`settle`): listed words a tier did hear near the cue are muted, and a line at least two tiers heard
clearly with no listed word becomes `precision='not_spoken'` (a loose subtitle; it never acts).
Only a line that is still unclear becomes `precision='unresolved'` and waits in the review list. Enforcement only acts on word-level (or hand-placed) language segments, so a
title's language filtering is "available" only once none of its lines is left unplaced
(db.get_filtering_status).

Whisper runs locally (CTranslate2): on the GPU when one is visible and its CUDA libraries load,
else on the CPU with int8. With CLEANPLEX_MODEL_PROCESS=1 it runs in its own child process
(ml_process), started for a drain and stopped when the drain ends, so the web server never holds a
Whisper model or a CUDA context.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from . import database as db
from . import events, ml_process, plex_summary
from .frame_extractor import _FFMPEG_BIN, _FFPROBE_BIN
from .logger import get_logger
from .paths import DATA_DIR

logger = get_logger(__name__)

# Under the data dir, not the home dir: in the container HOME is /tmp, and a model there would be
# downloaded again (about 0.5 GB for small.en) every time the container is recreated.
WHISPER_DIR: Path = DATA_DIR / "models" / "whisper"

# Silence added each side of a word. Whisper's word times (cross-attention alignment) are good to
# roughly a tenth of a second; this keeps the first and last consonant inside the mute without
# reaching the neighbouring words.
WORD_PAD_MS = 120

# Audio rate Whisper expects.
_RATE = 16_000


@dataclass(frozen=True)
class Tier:
    """One attempt at placing a line's words."""

    model: str
    centre: bool  # dialogue channel only (5.1/7.1), else the whole mix
    margin_ms: int  # audio taken before and after the cue
    gpu_only: bool = False  # too heavy for the CPU of a media server (memory and time)


# Tried in order until every flagged word of the line is found. Subtitle cues drift by up to a
# second or two from the speech, hence the wider second window; music and effects under the
# dialogue are why the first tier listens to the centre channel only.
TIERS = (
    Tier("small.en", True, 1000),
    Tier("small.en", False, 2500),
    # medium.en needs about 1.5 GB and ten seconds a line on a CPU; loaded beside Plex it starved a
    # 12-thread server of memory (2026-12-14), so it only runs where a GPU is visible.
    Tier("medium.en", True, 2500, gpu_only=True),
)

# CPU threads one transcription may use: the server is also playing (and transcoding) films.
CPU_THREADS = int(os.environ.get("HAYAA_WHISPER_THREADS", "4"))

# Whisper sometimes writes a swear censored ("f***ing", "s---"). Such a token counts as a hit
# when a listed word the line is known to hold starts with the same letter.
_CENSORED = re.compile(r"^([a-z])[*\-_]{2,}[a-z]*$", re.IGNORECASE)
_WORD_CHARS = re.compile(r"[^a-z0-9'’*\-_ ]", re.IGNORECASE)

_models: dict[str, object] = {}
# threading.Lock, not asyncio.Lock: models are loaded and run inside asyncio.to_thread workers.
_model_lock = threading.Lock()


def _load_model(name: str):
    """Load (once) and return a faster-whisper model; GPU when available, else CPU int8."""
    with _model_lock:
        model = _models.get(name)
        if model is not None:
            return model
        from faster_whisper import WhisperModel  # optional dependency, imported on first use

        device = "cuda" if on_gpu() else "cpu"
        # On the CPU one model at a time: a tier that needs another replaces the loaded one. On the
        # GPU both stay (they live in video memory): the tiers alternate line by line, and reloading
        # medium.en for every line churned 1.5 GB each time.
        if device == "cpu":
            _models.clear()
        WHISPER_DIR.mkdir(parents=True, exist_ok=True)
        try:
            model = WhisperModel(name, device=device, compute_type="auto" if device == "cuda" else "int8",
                                 cpu_threads=CPU_THREADS, num_workers=1, download_root=str(WHISPER_DIR))
        except Exception as exc:  # a visible GPU without its CUDA libraries: fall back to the CPU
            if device == "cpu":
                raise
            logger.warning("Whisper could not start on the GPU (%s); using the CPU", exc)
            _gpu_state[0] = False
            model = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=CPU_THREADS,
                                 num_workers=1, download_root=str(WHISPER_DIR))
        _models[name] = model
        # CTranslate2 reads the weights into host memory before moving them to the GPU; glibc keeps
        # those pages after they are freed (1.9 GB held with medium.en on the GPU, 2026-12-15).
        gc.collect()
        ml_process.malloc_trim()
        return model


_gpu_state: list[bool | None] = [None]


def on_gpu() -> bool:
    """True when Whisper runs on a GPU (HAYAA_WHISPER_DEVICE auto|cuda and CUDA sees one)."""
    if _gpu_state[0] is None:
        wanted = os.environ.get("HAYAA_WHISPER_DEVICE", "auto")
        found = False
        if wanted != "cpu":
            try:
                import ctranslate2

                found = ctranslate2.get_cuda_device_count() > 0
            except Exception:
                found = False
        _gpu_state[0] = found
    return bool(_gpu_state[0])


def available() -> bool:
    """True when faster-whisper is installed."""
    try:
        import faster_whisper  # noqa: F401 — import probe only
    except ImportError:
        return False
    return True


# ── Matching ──────────────────────────────────────────────────────────────────


def find_words(words: list[dict], pattern: re.Pattern, expected: list[str]) -> list[tuple[int, int, str]]:
    """Return (start_ms, end_ms, matched text) for every listed word or phrase in a transcript.

    *words* are Whisper's words ({"start_ms", "end_ms", "word"}), in order. A phrase ("jesus
    christ") spans several of them and is returned from the first word's start to the last's end.
    *expected* are the listed words the subtitle line holds; they decide whether a censored token
    counts.
    """
    from .subtitle_scanner import _NOT_PROFANITY, _canonical

    text = ""
    spans: list[tuple[int, int]] = []  # character span of each word in *text*
    for w in words:
        token = _WORD_CHARS.sub("", w["word"]).strip()
        if not token:
            spans.append((len(text), len(text)))
            continue
        if text:
            text += " "
        spans.append((len(text), len(text) + len(token)))
        text += token

    found: list[tuple[int, int, str]] = []
    used: set[int] = set()

    def covering(a: int, b: int) -> list[int]:
        return [i for i, (s, e) in enumerate(spans) if s < b and a < e]

    for match in pattern.finditer(text):
        word = _canonical(match.group(0))
        if word in _NOT_PROFANITY:
            continue
        idx = covering(match.start(), match.end())
        if not idx:
            continue
        used.update(idx)
        found.append((words[idx[0]]["start_ms"], words[idx[-1]]["end_ms"], word))

    initials = {e.strip().lower()[:1] for e in expected if e.strip()}
    for i, w in enumerate(words):
        token = w["word"].strip().strip(".,!?\"")
        m = _CENSORED.match(token)
        if m and i not in used and m.group(1).lower() in initials:
            found.append((w["start_ms"], w["end_ms"], token.lower()))
    return sorted(found)


def expected_hits(segment: dict, pattern: re.Pattern) -> list[str]:
    """The listed words a stored line holds, one entry per occurrence.

    From the cue text when the line has it, else from its labels (lines stored before cue text
    was kept).
    """
    from .subtitle_scanner import _NOT_PROFANITY, _canonical

    cue = segment.get("cue_text") or ""
    if cue:
        hits = [_canonical(m.group(0)) for m in pattern.finditer(cue)]
        hits = [h for h in hits if h not in _NOT_PROFANITY]
        if hits:
            return hits
    return [w for w in (segment.get("labels") or "").split(",") if w.strip()]


# ── Audio ─────────────────────────────────────────────────────────────────────


async def choose_audio(file_path: str) -> dict | None:
    """Pick the audio stream to listen to: the first English track, else the first track.

    Returns {"pos": position among audio streams, "centre": True when it has a centre channel}.
    """
    proc = await asyncio.create_subprocess_exec(
        _FFPROBE_BIN, "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=index,channels,channel_layout:stream_tags=language",
        "-of", "json", file_path,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, _ = await proc.communicate()
    if proc.returncode != 0:
        return None
    try:
        streams = json.loads(out or b"{}").get("streams", [])
    except json.JSONDecodeError:
        return None
    if not streams:
        return None
    english = [i for i, s in enumerate(streams)
               if str((s.get("tags") or {}).get("language", "")).lower() in ("en", "eng", "english")]
    pos = english[0] if english else 0
    stream = streams[pos]
    layout = str(stream.get("channel_layout") or "")
    centre = int(stream.get("channels") or 0) >= 3 and ("5.1" in layout or "7.1" in layout or "FC" in layout
                                                         or "3.0" in layout or "4.0" in layout)
    return {"pos": pos, "centre": centre}


async def read_audio(file_path: str, audio: dict, start_ms: int, end_ms: int, centre: bool):
    """Decode [start_ms, end_ms) of the chosen track as 16 kHz mono float32 (numpy)."""
    import numpy as np

    mix = ["-af", "pan=mono|c0=FC"] if centre and audio.get("centre") else ["-ac", "1"]
    proc = await asyncio.create_subprocess_exec(
        _FFMPEG_BIN, "-v", "error", "-nostdin",
        "-ss", f"{start_ms / 1000:.3f}", "-t", f"{(end_ms - start_ms) / 1000:.3f}",
        "-i", file_path, "-map", f"0:a:{audio['pos']}", *mix, "-ar", str(_RATE),
        "-f", "s16le", "pipe:1",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    if proc.returncode != 0 or not out:
        raise RuntimeError(f"ffmpeg could not read audio: {err.decode(errors='replace')[-200:]}")
    return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768.0


def _gpu_library_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(name in text for name in ("cublas", "cudnn", "cuda", "libcu"))


def transcribe(model_name: str, samples, prompt: str, offset_ms: int) -> list[dict]:
    """Blocking: Whisper words of *samples* as {"start_ms", "end_ms", "word"} in file time."""
    model = _load_model(model_name)
    kwargs = dict(language="en", word_timestamps=True, beam_size=5,
                  # The subtitle line steers spelling (names, slang) without forcing it.
                  initial_prompt=prompt or None, condition_on_previous_text=False, vad_filter=False)
    try:
        segments, _ = model.transcribe(samples, **kwargs)
        segments = list(segments)  # decoding is lazy: a missing CUDA library fails here, not above
    except Exception as exc:
        # A model can load on the GPU and still fail on its first run when a CUDA library (cuBLAS,
        # cuDNN) is missing: every line then failed (2026-12-15). Fall back to the CPU for good.
        if not (on_gpu() and _gpu_library_error(exc)):
            raise
        logger.warning("Whisper failed on the GPU (%s); using the CPU from now on", exc)
        with _model_lock:
            _gpu_state[0] = False
            _models.clear()
        model = _load_model(model_name)
        segments, _ = model.transcribe(samples, **kwargs)
        segments = list(segments)
    words = []
    for seg in segments:
        for w in seg.words or ():
            words.append({"start_ms": offset_ms + int(w.start * 1000), "end_ms": offset_ms + int(w.end * 1000),
                          "word": w.word})
    return words


# ── Placing one line ──────────────────────────────────────────────────────────


# Audio-first settling of a line no tier placed in full. Subtitles are often a loose translation
# ("little pisser" on screen, "juicy peach" spoken), so the audio, not the cue, decides.
# Speech near the cue counts within this much of its bounds (cues drift from the speech).
CUE_SLACK_MS = 1000
# A tier "heard the line" when its words near the cue number at least this share of the cue's
# words (and at least two): music, effects or silence give a word or two, never the sentence.
HEARD_SHARE = 0.5
# Tiers that must hear the line with no listed word before it is settled as not spoken.
NOT_SPOKEN_TIERS = 2
# "Not spoken" must stay rare within a title. When a version's not-spoken lines pass this share of
# the words it did place (or it placed fewer than NOT_SPOKEN_MIN_WORDS), its subtitles are more
# likely out of sync with the file than loosely translated (Top Gun, 2026-12-18: 51 lines not
# spoken against 32 words placed), and those lines go back to unresolved.
NOT_SPOKEN_MAX_SHARE = 0.5
NOT_SPOKEN_MIN_WORDS = 3


@dataclass(frozen=True)
class Placement:
    """What word timing concluded about one line.

    kind 'words': mute *found* (every expected word, or the listed words the audio does hold);
    'not_spoken': the audio holds none of the line's listed words; 'unresolved': no conclusion.
    """

    kind: str
    found: tuple[tuple[int, int, str], ...] = ()


def _near_cue(words: list[dict], segment: dict) -> list[dict]:
    a = int(segment["start_ms"]) - CUE_SLACK_MS
    b = int(segment["end_ms"]) + CUE_SLACK_MS
    return [w for w in words if w["end_ms"] > a and w["start_ms"] < b and _WORD_CHARS.sub("", w["word"]).strip()]


def heard_line(words: list[dict], segment: dict) -> bool:
    """True when a tier's transcript holds the line's speech: enough words near the cue."""
    cue_words = len((segment.get("cue_text") or "").split())
    near = len(_near_cue(words, segment))
    return near >= 2 and near >= HEARD_SHARE * max(cue_words, 1)


def settle(segment: dict, attempts: list[tuple[list[dict], list[tuple[int, int, str]]]], expected: list[str],
           unprompted: list[tuple[list[dict], list[tuple[int, int, str]]]] | None = None) -> Placement:
    """Decide a line from every tier's (words, found) once none found all *expected* words.

    The audio wins over the subtitle: listed words a tier heard near the cue are muted (the tier
    that heard the most), and a line every tier heard clearly without any listed word is not
    spoken. Only *unprompted* transcripts (no cue text as Whisper's prompt) may decide "not spoken":
    Whisper treats a prompt as already said and can leave its words out (Iron Claw, 2026-12-18:
    "And stay out, you son of a bitch!" as the prompt gave only "Or I'll come out of retirement!").
    Anything less sure stays unresolved, for the review list.
    """
    if unprompted is None:
        unprompted = attempts
    best: list[tuple[int, int, str]] = []
    for words, found in attempts:
        near = _near_cue(words, segment)
        lo = min((w["start_ms"] for w in near), default=0)
        hi = max((w["end_ms"] for w in near), default=0)
        kept = [f for f in found if near and f[1] > lo and f[0] < hi]
        if len(kept) > len(best):
            best = kept
    if best:
        return Placement("words", tuple(best))
    # A strong word is never settled unheard: a missed "Fuck." plays out loud, a wrong review costs a
    # look. Those lines wait in the review list instead.
    if (segment.get("severity") or "") == "high":
        return Placement("unresolved")
    heard = sum(1 for words, _found in unprompted if heard_line(words, segment))
    if heard >= NOT_SPOKEN_TIERS:
        return Placement("not_spoken")
    return Placement("unresolved")


async def place_line(file_path: str, audio: dict, segment: dict, pattern: re.Pattern) -> Placement:
    """Find a stored line's flagged words in the audio, trying each tier, then settle it from the audio."""
    expected = expected_hits(segment, pattern)
    if not expected:
        return Placement("unresolved")
    attempts: list[tuple[list[dict], list[tuple[int, int, str]]]] = []
    unprompted: list[tuple[list[dict], list[tuple[int, int, str]]]] = []
    cue = segment.get("cue_text") or ""
    samples_by_tier: dict[int, object] = {}
    # First with the cue as Whisper's prompt (it steers spelling of names and slang), then without:
    # a prompt can make Whisper skip the very words it holds (see settle).
    for prompt in dict.fromkeys((cue, "")):
        for i, tier in enumerate(TIERS):
            if tier.centre and not audio.get("centre") and tier is not TIERS[0]:
                continue  # the same as an earlier whole-mix attempt
            start = max(0, int(segment["start_ms"]) - tier.margin_ms)
            end = int(segment["end_ms"]) + tier.margin_ms
            try:
                if i not in samples_by_tier:
                    samples_by_tier[i] = await read_audio(file_path, audio, start, end, tier.centre)
                words = await _run_tier(tier, samples_by_tier[i], prompt, start)
            except ml_process.ModelProcessDied:
                raise  # not this line's fault (memory guard or an OOM kill): retried on the next drain
            except Exception as exc:
                logger.warning("Word timing failed for line at %d ms (%s): %s", segment["start_ms"], tier.model, exc)
                continue
            if words is None:
                continue  # a GPU-only tier where Whisper has no GPU
            found = find_words(words, pattern, expected)
            if len(found) >= len(expected):
                return Placement("words", tuple(found))
            attempts.append((words, found))
            if not prompt:
                unprompted.append((words, found))
    return settle(segment, attempts, expected, unprompted)


async def align_version(version: dict) -> tuple[int, int]:
    """Place every stored line of one version; return (lines placed, lines left unresolved)."""
    from .subtitle_scanner import build_pattern, load_wordlist, severity_of

    lines = await db.get_line_segments(version["version_id"])
    if not lines:
        return 0, 0
    audio = await choose_audio(version["file_path"])
    if audio is None:
        logger.warning("No readable audio for '%s'; its language lines stay unplaced", version["title"])
        return 0, 0
    wordlist = await load_wordlist()
    pattern = build_pattern(wordlist)
    placed = unresolved = 0
    for line in lines:
        result = await place_line(version["file_path"], audio, line, pattern)
        if result.kind == "words":
            # A censored token ("f***") has no entry of its own: it takes the line's severity.
            words = [{"start_ms": max(0, a - WORD_PAD_MS), "end_ms": b + WORD_PAD_MS, "labels": word,
                      "severity": line.get("severity") or "high" if _CENSORED.match(word)
                      else severity_of(word, wordlist)}
                     for a, b, word in result.found]
            await db.resolve_line_segment(line["id"], words)
            placed += 1
        elif result.kind == "not_spoken":
            await db.mark_segment_not_spoken(line["id"])
            placed += 1
        else:
            await db.mark_segment_unresolved(line["id"])
            unresolved += 1
    words, not_spoken = await db.count_version_settled(version["version_id"])
    if not_spoken and (words < NOT_SPOKEN_MIN_WORDS or not_spoken > NOT_SPOKEN_MAX_SHARE * words):
        moved = await db.unsettle_not_spoken(version["version_id"])
        placed -= min(placed, moved)
        unresolved += moved
        logger.warning("Word timing for '%s': %d line(s) not heard against %d word(s) placed; subtitles may be "
                       "out of sync, so they stay for review", version["title"], not_spoken, words)
    events.publish("segments_changed", guid=version["plex_guid"])
    plex_summary.refresh_soon(version["plex_guid"])
    logger.info("Word timing for '%s': %d line(s) placed, %d left for review", version["title"], placed, unresolved)
    return placed, unresolved


# ── Background worker ─────────────────────────────────────────────────────────
# One worker, like the subtitle scanner's: Whisper is the heaviest thing here after the video scan,
# and lines are cheap enough (a few seconds of audio each) that one at a time keeps up.
_worker: asyncio.Task | None = None
_wake = False


def transcribe_tier(model_name: str, gpu_only: bool, samples, prompt: str, offset_ms: int) -> list[dict] | None:
    """Blocking: transcribe() for one tier, or None when the tier needs a GPU Whisper does not have.

    Decided where Whisper runs (the model process), so the web server never probes CUDA itself.
    """
    if gpu_only and not on_gpu():
        return None
    return transcribe(model_name, samples, prompt, offset_ms)


# Whisper's child process in model-process mode; stopped when a drain ends.
_whisper_process: ml_process.ModelProcess | None = None


def model_processes() -> list[ml_process.ModelProcess]:
    """Whisper's model process, for the memory guard (empty when Whisper runs in a thread)."""
    return [_whisper_process] if _whisper_process is not None else []


async def _run_tier(tier: Tier, samples, prompt: str, offset_ms: int) -> list[dict] | None:
    global _whisper_process
    if ml_process.enabled():
        if _whisper_process is None:
            # Stopped explicitly when a drain ends; the idle timeout is only a backstop.
            _whisper_process = ml_process.ModelProcess("whisper", idle_release_s=300.0)
        return await _whisper_process.run(transcribe_tier, tier.model, tier.gpu_only, samples, prompt, offset_ms)
    return await asyncio.to_thread(transcribe_tier, tier.model, tier.gpu_only, samples, prompt, offset_ms)


def schedule() -> None:
    """Make sure the worker runs; it drains every version with unplaced lines, then exits."""
    global _worker, _wake
    if not available():
        return
    _wake = True
    if _worker is None or _worker.done():
        _worker = asyncio.get_running_loop().create_task(_drain(), name="word-align")


async def _drain() -> None:
    try:
        await _drain_versions()
    finally:
        # Nothing left to place: free the Whisper model (and its CUDA context) until the next drain.
        if _whisper_process is not None:
            _whisper_process.release("word timing done")


async def _drain_versions() -> None:
    global _wake
    while _wake:
        _wake = False
        # Bounded batch per round; a round that placed nothing new stops (no tight loop on failures).
        for version in await db.get_versions_needing_alignment(limit=50):
            _wake = True
            try:
                await align_version(version)
            except ml_process.ModelProcessDied:
                # Its lines stay 'line' and are picked up by the next schedule() (startup, or after
                # the next subtitle scan); carrying on now would only restart the process that died.
                logger.warning("Whisper's process died during '%s'; word timing stops until the next run",
                               version.get("title"))
                return
            except Exception as exc:  # one unreadable file must not stop the rest
                logger.warning("Word timing failed for '%s': %s", version.get("title"), exc)
                await db.mark_version_lines_unresolved(version["version_id"])


async def wait_until_idle() -> None:
    """Return once the worker has nothing left to do."""
    while _worker is not None and not _worker.done():
        await asyncio.wait({_worker})
