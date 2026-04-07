import os
import json
import subprocess
import logging

from pathlib import Path

logger = logging.getLogger(__name__)


def run_ffmpeg(cmd, check=True):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        logger.error(f"❌ ffmpeg error: {result.stderr[:500]}")
        result.check_returncode()
    return result


def get_video_info(video_path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
        video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)

    video_stream = next(
        (s for s in data["streams"] if s["codec_type"] == "video"), {}
    )
    audio_stream = next(
        (s for s in data["streams"] if s["codec_type"] == "audio"), None
    )

    fps_str = video_stream.get("r_frame_rate", "30/1")
    num, den = map(int, fps_str.split("/"))
    fps = num / den

    return {
        "width":      int(video_stream.get("width", 0)),
        "height":     int(video_stream.get("height", 0)),
        "fps":        round(fps, 3),
        "duration":   float(data["format"].get("duration", 0)),
        "has_audio":  audio_stream is not None,
        "codec":      video_stream.get("codec_name", "unknown"),
        "size_mb":    os.path.getsize(video_path) / 1e6,
    }


def _has_audio(video_path: str) -> bool:
    cmd = [
        "ffprobe", "-v", "quiet",
        "-select_streams", "a",
        "-show_entries", "stream=codec_type",
        "-of", "csv=p=0",
        video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return "audio" in result.stdout
