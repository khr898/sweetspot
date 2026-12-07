"""E1-E4 from tasks/test-strategy.md, shared by the encoder test modules."""
import pytest

from tests.helpers import ffmpeg, stream_facts, vmaf_mean
from vqa import encoders
from vqa.encoders.base import build_encode_cmd, c_bounds, c_to_q
from vqa.ffmpeg import run_cmd
from vqa.probe import probe_video

CODEC_NAMES = {"h264": "h264", "hevc": "hevc", "av1": "av1", "vp9": "vp9"}


def keyed(keys):
    return [pytest.param(key, marks=getattr(pytest.mark, f"enc_{key}")) for key in keys]


def encode(spec, source, target, q, preset=None):
    info = probe_video(source)
    result = run_cmd(build_encode_cmd(spec, source, target, q, preset, info), timeout=600)
    assert result.returncode == 0, result.stderr[-2000:]
    return target


def noisy_source(path):
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=2,noise=alls=12:allf=t",
           "-c:v", "ffv1", "-pix_fmt", "yuv420p", path)
    return path


def check_rate_control_and_quality(key, workdir):
    """E1 and E2: the quality value changes both size and picture quality."""
    spec = encoders.get(key)
    source = noisy_source(workdir / "src.mkv")
    low_c, high_c = c_bounds(spec)
    best = encode(spec, source, workdir / "best.mkv", c_to_q(spec, low_c))
    worst = encode(spec, source, workdir / "worst.mkv", c_to_q(spec, high_c))
    assert best.stat().st_size >= 1.5 * worst.stat().st_size
    assert vmaf_mean(source, best, workdir) >= vmaf_mean(source, worst, workdir) + 3


def check_output_format(key, source, expected_pix_fmt, workdir):
    """E3: codec, pixel format and frame count of the output."""
    spec = encoders.get(key)
    low_c, high_c = c_bounds(spec)
    out = encode(spec, source, workdir / "out.mkv", c_to_q(spec, (low_c + high_c) // 2))
    codec, pix_fmt, frames = stream_facts(out)
    assert (codec, pix_fmt) == (CODEC_NAMES[spec.codec], expected_pix_fmt)
    assert frames == stream_facts(source)[2]


def check_every_preset(key, workdir):
    """E4: every listed preset produces a decodable file."""
    spec = encoders.get(key)
    source = workdir / "tiny.mkv"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=0.5", "-c:v", "ffv1",
           "-pix_fmt", "yuv420p", source)
    for preset in spec.presets:
        out = encode(spec, source, workdir / f"{preset}.mkv", c_to_q(spec, sum(c_bounds(spec)) // 2),
                     preset)
        assert stream_facts(out)[2] == 15, preset
