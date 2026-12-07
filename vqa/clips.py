"""Lossless reference clips. Every test encode and every score reads these files."""
import shutil
from pathlib import Path

from .config import Settings, timeouts
from .ffmpeg import run_cmd
from .models import ClipWindow, RefClip, VideoInfo

_MIN_FRAMES = 10


def count_frames(path: Path, run=run_cmd) -> int:
    """0 when the file cannot be read."""
    result = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                  "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
                 timeout=120)
    text = result.stdout.strip().strip(",")
    return int(text) if result.returncode == 0 and text.isdigit() else 0


def duration_of(path: Path, run=run_cmd) -> float:
    result = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                  "-of", "csv=p=0", str(path)], timeout=60)
    try:
        return float(result.stdout.strip().strip(","))
    except ValueError:
        return 0.0


def extract_reference(info: VideoInfo, window: ClipWindow, out_dir: Path, s: Settings,
                      run=run_cmd) -> RefClip | None:
    """Decode one window of the source to FFV1. None means this window is unusable.

    There is no stream-copy fallback: a copy starts on an earlier keyframe and would
    show different frames from the ones the encode is compared against.
    """
    work_fmt = "yuv420p" if info.bit_depth <= 8 else "yuv420p10le"
    out = out_dir / "ref.mkv"
    cmd = ["ffmpeg", "-y", "-ss", f"{window.start:.6f}", "-i", str(info.path),
           "-t", f"{window.duration:.6f}", "-map", "0:V:0", "-an", "-sn", "-dn"]
    if info.is_interlaced:
        cmd += ["-vf", "bwdif=mode=send_frame"]
    cmd += ["-pix_fmt", work_fmt, "-fps_mode", "passthrough", "-c:v", "ffv1", "-level", "3"]
    for option, value in (("-color_primaries", info.color_primaries), ("-color_trc", info.color_trc),
                          ("-colorspace", info.colorspace), ("-color_range", info.color_range)):
        if value is not None:
            cmd += [option, value]

    result = run(cmd + [str(out)], timeout=timeouts(info.width, info.height, s)["ref"])
    if result.returncode != 0 or result.timed_out:
        return None
    frames = count_frames(out, run)
    if frames < _MIN_FRAMES:
        return None
    return RefClip(window=window, path=out, frames=frames, duration=duration_of(out, run),
                   pix_fmt=work_fmt)


def check_disk(workdir: Path, info: VideoInfo, s: Settings) -> str | None:
    """A warning when the reference clips may not fit on the work disk."""
    bytes_per_pixel = 1.5 * (2 if info.bit_depth > 8 else 1)
    needed = (info.width * info.height * bytes_per_pixel * info.fps
              * s.clip_duration * s.num_clips * 0.7)      # FFV1 saves about 30 %
    free = shutil.disk_usage(workdir).free
    if free >= 1.5 * needed:
        return None
    return (f"Only {free / 1e9:.1f} GB is free in {workdir}; the test clips may need about "
            f"{needed / 1e9:.1f} GB. Free some space or choose another folder with --workdir.")
