"""CLI for the sex-scene detector: `eval truth.yaml` and `run <plex_guid>`.

Run inside the container as the server's user so files land with the right owner and SigLIP's
model cache is shared:  docker exec -u 99:100 -e HOME=/tmp hayaa python -m cleanplex.sexscene ...
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .. import database as db
from ..logger import get_logger, setup_logging
from . import settings

logger = get_logger(__name__)


async def _bootstrap() -> None:
    db.set_db_path(settings.data_dir() / "cleanplex.db")
    await db.init_db()
    from ..config import Config

    config = await Config.load()
    setup_logging(config.log_level)
    if config.is_configured():
        from .. import plex_client

        plex_client.init_client(config.plex_url, config.plex_token)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cleanplex.sexscene", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("eval", help="score the detector against a ground-truth file")
    ev.add_argument("truth", type=Path, help="truth.yaml")
    ev.add_argument("--run", help="run name (default: a timestamp); output goes to <data>/eval/<run>/")
    ev.add_argument("--write", action="store_true",
                    help="also write the segments, as a normal run would (needs SEXSCENE_DETECTOR=1); "
                         "by default the eval is a dry run")
    ev.add_argument("--no-audio", action="store_true", help="skip the audio signal")
    ev.add_argument("--no-llm", action="store_true", help="skip the dialogue check (cached answers still apply)")
    ev.add_argument("--no-thumbs", action="store_true", help="do not save FP/FN thumbnails")

    run = sub.add_parser("run", help="run the detector on one title")
    run.add_argument("plex_guid")
    run.add_argument("--version", type=int, default=None, help="title_versions id (default: the first)")
    run.add_argument("--dry-run", action="store_true", help="print the segments, write nothing")
    run.add_argument("--no-audio", action="store_true")
    run.add_argument("--no-llm", action="store_true")
    return p


def _require_flag(what: str) -> None:
    if not settings.enabled():
        sys.exit(f"{what} writes segments, which needs {settings.FLAG_ENV}=1; use a dry run to evaluate.")


async def _main(args: argparse.Namespace) -> int:
    await _bootstrap()
    from . import detector, evaluate

    use_audio = False if args.no_audio else None
    if args.command == "eval":
        if args.write:
            _require_flag("eval --write")
        reports, run_dir = await evaluate.run_eval(
            args.truth, run_name=args.run, write=args.write, use_audio=use_audio,
            use_llm=not args.no_llm, thumbnails=not args.no_thumbs,
        )
        print((run_dir / "report.txt").read_text(encoding="utf-8"))
        return 1 if any(r.error for r in reports) else 0

    if not args.dry_run:
        _require_flag("run")
    result = await detector.run_title(args.plex_guid, args.version, dry_run=args.dry_run,
                                      use_audio=use_audio, use_llm=not args.no_llm)
    if result is None:
        return 1
    print(f"{result.title}: {len(result.shots)} shots, {len(result.segments)} segment(s), "
          f"subtitles: {result.subtitle_source or 'none'}, audio: {'on' if result.audio_used else 'off'}, "
          f"timings: {result.timings}")
    for seg in result.segments:
        print(f"  {evaluate.fmt_ms(seg['start_ms'])}-{evaluate.fmt_ms(seg['end_ms'])} {seg['label']}/{seg['severity']} "
              f"{seg['state']} conf {seg['confidence']:.2f} action {seg['action']} ({seg['reason']}) {seg['signals']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_main(_parser().parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
