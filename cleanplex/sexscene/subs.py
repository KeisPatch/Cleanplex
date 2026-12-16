"""Subtitle signal: SDH sound tags ([moaning], [bed creaking]) and sexual dialogue keywords per cue.

Subtitles are chosen exactly as the language scanner chooses them (subtitle_scanner): the best
English sidecar first, then the embedded English text track. Note that track choice prefers full
text over SDH, so sound tags are only present when the chosen track is an SDH one.
"""

from __future__ import annotations

import asyncio
import re

from .. import subtitle_scanner
from .fusion import Shot

# A bracketed or parenthesised cue part: "[moaning]", "(BREATHING HEAVILY)".
_TAG_RE = re.compile(r"[\[(]([^\])]{1,60})[\])]")
# Leading speaker labels ("MAN:", "- JOHN:") and music notes are not dialogue.
_SPEAKER_RE = re.compile(r"(^|\s)-?\s*[A-Z][A-Z .'-]{1,30}:\s")
_MUSIC_RE = re.compile(r"[♪♫#]")


async def load_cues(file_path: str) -> tuple[list[dict], str]:
    """(cues, source) for a media file; ([], "") when it has no English text subtitles."""
    found = await asyncio.to_thread(subtitle_scanner._read_sidecar, file_path)
    if found is not None:
        sidecar, text, _ = found
        return subtitle_scanner.parse_subtitles(text), str(sidecar)
    text = await subtitle_scanner.extract_embedded_subtitle(file_path)
    if not text:
        return [], ""
    return subtitle_scanner.parse_subtitles(text), "embedded"


def _keyword_regex(words: list[str]) -> re.Pattern | None:
    parts = []
    for w in words:
        w = str(w).strip().lower()
        if not w:
            continue
        if w.endswith("*"):
            parts.append(re.escape(w[:-1]) + r"\w*")
        else:
            parts.append(re.escape(w))
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE) if parts else None


def classify_cues(cues: list[dict], cfg: dict) -> list[dict]:
    """The cues that carry a sound tag or keyword: {start_ms, end_ms, tag, keyword, hits}."""
    sub = cfg.get("subtitles") or {}
    tags = [str(t).lower() for t in sub.get("sound_tags") or []]
    keywords = _keyword_regex(sub.get("keywords") or [])
    out = []
    for cue in cues:
        text = cue["text"]
        hits: list[str] = []
        tag = False
        for inner in _TAG_RE.findall(text):
            low = inner.lower()
            for t in tags:
                if t in low:
                    hits.append(f"[{t}]")
                    tag = True
        spoken = spoken_text(text)
        keyword = False
        if keywords:
            for m in keywords.finditer(spoken):
                hits.append(m.group(0).lower())
                keyword = True
        if hits:
            out.append({"start_ms": cue["start_ms"], "end_ms": cue["end_ms"], "tag": tag,
                        "keyword": keyword, "hits": sorted(set(hits))})
    return out


def apply_to_shots(shots: list[Shot], flagged_cues: list[dict], cfg: dict) -> None:
    """Give each shot the strongest subtitle score of the cues within reach of it."""
    sub = cfg.get("subtitles") or {}
    tag_score = float(sub.get("tag_score", 1.0))
    kw_score = float(sub.get("keyword_score", 0.6))
    reach = int(sub.get("reach_ms", 1000))
    # O(shots x flagged cues): flagged cues are a handful per title.
    for s in shots:
        for c in flagged_cues:
            if c["start_ms"] - reach < s.end_ms and s.start_ms < c["end_ms"] + reach:
                score = tag_score if c["tag"] else kw_score
                s.subtitle = max(s.subtitle, score)
                s.sound_tag = s.sound_tag or c["tag"]
                s.subtitle_hits = sorted(set(s.subtitle_hits) | set(c["hits"]))


def spoken_text(text: str) -> str:
    """A cue without sound tags, speaker labels and music notes: only what is said."""
    text = _TAG_RE.sub(" ", text)
    text = _SPEAKER_RE.sub(" ", text)
    text = _MUSIC_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def dialogue_in(cues: list[dict], start_ms: int, end_ms: int) -> list[str]:
    """The spoken lines of the cues that overlap [start_ms, end_ms), in order; empty lines dropped."""
    lines = []
    for cue in cues:
        if cue["start_ms"] < end_ms and start_ms < cue["end_ms"]:
            said = spoken_text(cue["text"])
            if said:
                lines.append(said)
    return lines
