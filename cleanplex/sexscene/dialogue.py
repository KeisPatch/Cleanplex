"""Dialogue preservation: ask Claude whether a flagged segment's lines matter to the story.

Important dialogue turns the segment's action into "blank" (black picture, sound kept); otherwise
it is "skip". The answer and its one-line reason are cached per segment (title version, bounds and
the exact lines), so a rescan or re-run never asks twice. The API key comes from ANTHROPIC_API_KEY
(never stored in the database or returned by the API); without one, segments stay "skip".
"""

from __future__ import annotations

import hashlib
import json
import os

from .. import database as db
from ..logger import get_logger

logger = get_logger(__name__)

ACTION_BLANK = "blank"
ACTION_SKIP = "skip"

_SYSTEM = (
    "You help a family film filter decide how to hide an intimate scene. Removing the scene entirely "
    "is simplest, but if the dialogue spoken during it is needed to follow the story, the filter will "
    "black out the picture and keep the sound instead. Judge only whether the lines carry plot, "
    "character or information a viewer would miss; ignore how explicit they are."
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "important": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["important", "reason"],
    "additionalProperties": False,
}


def word_count(lines: list[str]) -> int:
    return sum(len(line.split()) for line in lines)


def cache_key(version_id: int, start_ms: int, end_ms: int, lines: list[str]) -> str:
    # Bounds rounded to the second: a re-run that moves an edge by a few frames reuses the answer.
    payload = json.dumps([version_id, start_ms // 1000, end_ms // 1000, lines])
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


async def ask(model: str, synopsis: str, title: str, lines: list[str]) -> tuple[bool, str]:
    """(important, reason) from Claude. Raises on API errors; the caller decides the fallback."""
    import anthropic

    client = anthropic.AsyncAnthropic()
    prompt = (
        f"Film: {title}\n"
        f"Synopsis (TMDB overview): {synopsis or '(none available)'}\n\n"
        "Lines spoken during the scene, in order:\n"
        + "\n".join(f"- {line}" for line in lines)
        + "\n\nGiven this film's synopsis and these lines, is this dialogue important to following "
        "the story? Answer with important true/false and a one-line reason."
    )
    kwargs = dict(
        model=model,
        max_tokens=2048,
        system=_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _SCHEMA}},
    )
    try:
        if model in _FALLBACK_MODELS:
            # Intimate scenes can trip a safety decline; the server-side fallback re-runs the request
            # on a model chosen by the decline's category instead of failing the segment.
            response = await client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            response = await client.messages.create(**kwargs)
    finally:
        await client.close()
    if response.stop_reason == "refusal":
        raise RuntimeError("the model declined to answer")
    text = next((b.text for b in response.content if b.type == "text"), "")
    data = json.loads(text)
    return bool(data["important"]), str(data.get("reason", "")).strip()[:300]


# Models that accept the server-side refusal fallback parameter.
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


async def decide(
    *,
    version_id: int,
    start_ms: int,
    end_ms: int,
    lines: list[str],
    synopsis: str,
    title: str,
    cfg: dict,
    use_llm: bool = True,
) -> tuple[str, str]:
    """(action, reason) for one segment: "blank" when its dialogue matters to the story, else "skip"."""
    dcfg = cfg.get("dialogue") or {}
    if word_count(lines) < int(dcfg.get("min_words", 6)):
        return ACTION_SKIP, "no meaningful dialogue"
    key = cache_key(version_id, start_ms, end_ms, lines)
    cached = await db.get_sexscene_dialogue(key)
    if cached is not None:
        return (ACTION_BLANK if cached["important"] else ACTION_SKIP), cached["reason"]
    if not use_llm or not llm_available():
        return ACTION_SKIP, "dialogue not checked (no LLM configured)"
    model = str(dcfg.get("model") or "claude-opus-5-5")
    try:
        important, reason = await ask(model, synopsis, title, lines)
    except Exception as exc:
        # Uncached on purpose: the next run asks again.
        logger.warning("Sex-scene dialogue check failed for '%s' at %d ms: %s", title, start_ms, exc)
        return ACTION_SKIP, f"dialogue check failed: {str(exc)[:120]}"
    await db.set_sexscene_dialogue(key, version_id, important, reason, model)
    return (ACTION_BLANK if important else ACTION_SKIP), reason
