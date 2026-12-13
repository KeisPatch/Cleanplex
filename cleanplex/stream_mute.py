"""Silence the audio of one HLS segment inside given windows, leaving its video untouched.

The stream proxy cannot lower a player's volume, so for a viewer whose language filter mutes a
line it rewrites the segment that carries the line: ffmpeg copies the video stream bit for bit
and re-encodes only the audio, with the volume at zero inside each window. Timestamps are kept
(-copyts), so the segment drops back into the stream where the original was and the player sees
an ordinary segment whose soundtrack is already quiet.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from .frame_extractor import _FFMPEG_BIN, _FFPROBE_BIN
from .logger import get_logger

logger = get_logger(__name__)

Window = tuple[float, float]  # (start_s, end_s) from the segment's first frame

# Encoders that write the same codec back, so the player's audio decoder never sees a change.
# A codec missing here cannot be muted without switching codecs mid-stream: mute_segment refuses.
_ENCODERS = {
    "aac": "aac", "ac3": "ac3", "eac3": "eac3", "mp3": "libmp3lame", "mp2": "mp2",
    "opus": "libopus", "flac": "flac", "pcm_s16le": "pcm_s16le",
}
# Bitrate used when the probe reports none (common for AC3/EAC3 in MPEG-TS): high enough to be
# transparent for the few seconds being re-encoded.
_FALLBACK_BITRATE = {"aac": 256_000, "ac3": 640_000, "eac3": 640_000, "mp3": 320_000, "mp2": 384_000, "opus": 256_000}
# Each mute runs ffmpeg over a whole segment (4K copies can be 50-100 MB); two at a time keeps a
# burst of muted segments from starving the scanner and Plex of disk and CPU.
_SLOTS = asyncio.Semaphore(2)


class MuteError(RuntimeError):
    """The segment could not be muted; the caller must not serve the original instead."""


async def _run(*args: str) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, err = await proc.communicate()
    if proc.returncode != 0:
        raise MuteError(f"{Path(args[0]).name} failed ({proc.returncode}): {err.decode(errors='replace')[-300:]}")
    return out


async def probe(path: Path) -> dict:
    """The segment's first timestamp (seconds), its audio streams, and the MPEG-TS ids to keep.

    Returns {start, audio: [{index, codec, rate, channels, bit_rate}], pids: [pid per stream, in
    order], program: {id, pmt_pid} or {}}.
    """
    raw = await _run(
        _FFPROBE_BIN, "-v", "error", "-of", "json", "-show_programs",
        "-show_entries", "format=start_time:stream=index,id,codec_type,codec_name,sample_rate,channels,bit_rate"
        ":program=program_id,pmt_pid",
        str(path),
    )
    data = json.loads(raw or b"{}")
    programs = data.get("programs") or []
    audio = [
        {"index": s["index"], "codec": s.get("codec_name", ""), "rate": s.get("sample_rate"),
         "channels": s.get("channels"), "bit_rate": s.get("bit_rate")}
        for s in data.get("streams", []) if s.get("codec_type") == "audio"
    ]
    pids = [int(str(s["id"]), 0) if s.get("id") else None for s in data.get("streams", [])]
    program = {"id": programs[0].get("program_id"), "pmt_pid": programs[0].get("pmt_pid")} if programs else {}
    return {"start": float((data.get("format") or {}).get("start_time") or 0.0), "audio": audio,
            "pids": pids, "program": program}


def volume_filter(windows: list[Window], start_s: float) -> str:
    """ffmpeg filter muting every window; *start_s* converts segment-relative times to the kept timestamps."""
    terms = "+".join(f"between(t,{start_s + a:.3f},{start_s + b:.3f})" for a, b in windows)
    return f"volume=enable='{terms}':volume=0"


async def mute_segment(src: Path, dst: Path, windows: list[Window]) -> None:
    """Write *src* to *dst* with its audio silent inside *windows*; the video is copied.

    Raises MuteError when the segment cannot be read, has an audio codec that cannot be
    written back, or ffmpeg fails. A segment without audio is copied as is.
    """
    async with _SLOTS:
        info = await probe(src)
        if not info["audio"]:
            await asyncio.to_thread(dst.write_bytes, await asyncio.to_thread(src.read_bytes))
            return
        args = [_FFMPEG_BIN, "-v", "error", "-y", "-copyts", "-i", str(src), "-map", "0", "-c", "copy"]
        for n, stream in enumerate(info["audio"]):
            encoder = _ENCODERS.get(stream["codec"])
            if not encoder:
                raise MuteError(f"cannot re-encode {stream['codec'] or 'unknown'} audio")
            args += [f"-c:a:{n}", encoder]
            bitrate = int(stream["bit_rate"] or 0) or _FALLBACK_BITRATE.get(stream["codec"])
            if bitrate and not encoder.startswith(("pcm", "flac")):
                args += [f"-b:a:{n}", str(bitrate)]
            if stream["rate"]:
                args += [f"-ar:a:{n}", str(stream["rate"])]
            if stream["channels"]:
                args += [f"-ac:a:{n}", str(stream["channels"])]
        # The player demuxes this segment with the PIDs and program it learned from Plex's segments;
        # new ones would make it re-initialise its decoders mid-stream (a visible glitch).
        for n, pid in enumerate(info.get("pids") or []):
            if pid:
                args += ["-streamid", f"{n}:{pid}"]
        program = info.get("program") or {}
        if program.get("id"):
            args += ["-mpegts_service_id", str(program["id"])]
        if program.get("pmt_pid"):
            args += ["-mpegts_pmt_start_pid", str(program["pmt_pid"])]
        # muxdelay/muxpreload 0: the muxer must not push timestamps later, or the segment would
        # no longer line up with the ones Plex serves around it.
        args += ["-af", volume_filter(windows, info["start"]), "-muxdelay", "0", "-muxpreload", "0",
                 "-f", "mpegts", str(dst)]
        await _run(*args)
