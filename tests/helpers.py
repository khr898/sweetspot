"""Test-only helpers that talk to the tools directly, independent of vqa code."""
import json
import shutil
import subprocess
from pathlib import Path

from tests.test_models import sample_result


def make_info(**changes):
    from dataclasses import replace
    return replace(sample_result().video, **changes)


def ffmpeg(*args):
    result = subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def stream_facts(path):
    """codec, pix_fmt and decoded frame count; counting frames proves the file plays."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
         "stream=codec_name,pix_fmt,nb_read_frames", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    stream = json.loads(out)["streams"][0]
    return stream["codec_name"], stream["pix_fmt"], int(stream["nb_read_frames"])


def vmaf_mean(reference, distorted, workdir: Path) -> float:
    names = []
    for source, name in ((reference, "ref.y4m"), (distorted, "dist.y4m")):
        ffmpeg("-i", source, "-pix_fmt", "yuv420p", "-strict", "-1", workdir / name)
        names.append(str(workdir / name))
    assert shutil.which("vmaf"), "vmaf tool required"
    log = workdir / "score.json"
    subprocess.run(["vmaf", "-r", names[0], "-d", names[1], "--json", "-o", str(log), "-q"],
                   check=True, capture_output=True)
    return json.loads(log.read_text())["pooled_metrics"]["vmaf"]["mean"]


def reference_clip(source, workdir, duration=2.0):
    from vqa.clips import extract_reference
    from vqa.config import Settings
    from vqa.models import ClipWindow
    from vqa.probe import probe_video
    workdir.mkdir(parents=True, exist_ok=True)
    info = probe_video(source)
    ref = extract_reference(info, ClipWindow(0, 0.0, duration, "even", 0), workdir, Settings())
    assert ref is not None
    return info, ref


def encoded_clip(path):
    from vqa.clips import count_frames
    from vqa.models import EncodedClip
    return EncodedClip(path, path.stat().st_size, 2.0, count_frames(path), 1.0)


def x264(source, target, crf, *extra):
    ffmpeg("-i", source, "-c:v", "libx264", "-preset", "veryfast", "-crf", crf, *extra,
           "-fps_mode", "passthrough", target)
    return encoded_clip(target)


def lossless_x264(source, target):
    # -qp 0 alone: with -crf also present x264 uses CRF, which is lossy for 10-bit.
    ffmpeg("-i", source, "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
           "-fps_mode", "passthrough", target)
    return encoded_clip(target)
