"""FFmpeg helpers: decode audio, detect video, cut clips. Only local files are read."""

import json
from pathlib import Path
import subprocess

import numpy as np

SAMPLE_RATE = 16000
MAX_SECONDS = 4 * 60 * 60
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,asf,flv,ogg,wav,mp3,aac,flac,aiff,amr,ac3,caf,au"


class MediaError(ValueError):
    """The upload could not be read as audio or video."""


def _input(source: Path) -> list[str]:
    return ["-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-i", str(Path(source).resolve())]


def describe_length(seconds: int) -> str:
    if seconds % 3600 == 0:
        hours = seconds // 3600
        return "one hour" if hours == 1 else f"{hours} hours"
    minutes = round(seconds / 60)
    return "one minute" if minutes == 1 else f"{minutes} minutes"


def decode_audio(source: Path, raw: Path, max_seconds: int = MAX_SECONDS) -> np.ndarray:
    """Decode the first audio stream to 16 kHz mono float32, memory-mapped from disk."""
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", *_input(source), "-map", "0:a:0", "-ac", "1",
             "-ar", str(SAMPLE_RATE), "-t", str(max_seconds + 1), "-f", "f32le", "-y", str(raw)],
            check=True, capture_output=True, timeout=1800,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise MediaError("This file has no readable audio track or could not be decoded.") from error
    size = raw.stat().st_size
    if not size:
        raise MediaError("The audio track is empty.")
    if size > max_seconds * SAMPLE_RATE * 4:
        raise MediaError(f"This recording is longer than {describe_length(max_seconds)}. "
                         "Split it into shorter files.")
    return np.memmap(raw, dtype="<f4", mode="r")


def even_levels(raw: Path, target: Path) -> np.ndarray:
    """A copy of decoded audio with quiet and loud passages brought to similar levels, for analysis only."""
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", str(raw),
             "-af", "dynaudnorm=f=250:g=15:m=10:p=0.9", "-f", "f32le", "-y", str(target)],
            check=True, capture_output=True, timeout=1800,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise MediaError("The audio could not be analysed.") from error
    return np.memmap(target, dtype="<f4", mode="r")


def has_video(source: Path) -> bool:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", *_input(source), "-select_streams", "v",
             "-show_entries", "stream=codec_type,disposition", "-of", "json"],
            check=True, capture_output=True, timeout=60, text=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False
    streams = json.loads(result.stdout or "{}").get("streams", [])
    # Cover art in audio files is a video stream marked as an attached picture.
    return any(not stream.get("disposition", {}).get("attached_pic") for stream in streams)


def cut_clip(source: Path, start: float, end: float, target: Path, *, video: bool) -> Path:
    """Re-encode a frame-accurate excerpt. Returns the written file."""
    output = target.with_suffix(".mp4" if video else ".m4a")
    if video:
        streams = ["-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "23", "-pix_fmt", "yuv420p"]
    else:
        streams = ["-map", "0:a:0", "-vn"]
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start:.3f}", *_input(source),
             "-t", f"{end - start:.3f}", *streams, "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-y", str(output)],
            check=True, capture_output=True, timeout=900,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise MediaError("The clip could not be cut from this recording.") from error
    return output
