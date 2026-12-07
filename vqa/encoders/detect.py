"""Find out which encoders really work here by encoding a short clip with each."""
import functools
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings, timeouts
from ..ffmpeg import listed_encoders, run_cmd
from ..models import VideoInfo
from . import all_specs
from .base import EncoderSpec, build_encode_cmd, c_bounds, c_to_q

_WIDTH, _HEIGHT, _SECONDS, _FPS = 640, 360, 2, 30


@dataclass
class EncoderStatus:
    key: str
    usable: bool
    reason: str | None
    quality_responsive: bool | None


def _test_info(path: Path) -> VideoInfo:
    return VideoInfo(
        path=path, duration=_SECONDS, width=_WIDTH, height=_HEIGHT, fps=_FPS, is_vfr=False,
        is_interlaced=False, codec="ffv1", pix_fmt="yuv420p", bit_depth=8, color_primaries=None,
        color_trc=None, colorspace=None, color_range=None, is_hdr=False,
        video_bitrate_kbps=0.0, video_bytes=0, size_bytes=0)


def _reason(text: str, encoder_name: str) -> str:
    """The encoder's own last message; ffmpeg's closing "Conversion failed!" says nothing."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    own = [line.split("] ", 1)[1] for line in lines
           if line.startswith(f"[{encoder_name} @") and "] " in line]
    return (own or lines or ["the test encode failed"])[-1]


def _test_clip(workdir: Path, run) -> Path | None:
    clip = workdir / "detect_source.mkv"
    if clip.is_file():
        return clip
    picture = (f"testsrc2=size={_WIDTH}x{_HEIGHT}:rate={_FPS}:duration={_SECONDS},"
               "noise=alls=12:allf=t")
    made = run(["ffmpeg", "-y", "-f", "lavfi", "-i", picture, "-c:v", "ffv1",
                "-pix_fmt", "yuv420p", str(clip)], timeout=120)
    return clip if made.returncode == 0 else None


@functools.lru_cache(maxsize=None)
def _check(spec: EncoderSpec, workdir: Path, s_timeout: int, run, listed) -> EncoderStatus:
    if spec.ffmpeg_name not in listed:
        return EncoderStatus(spec.key, False, "not in this ffmpeg build", None)
    clip = _test_clip(workdir, run)
    if clip is None:
        return EncoderStatus(spec.key, False, "could not create the test clip", None)

    # Only the response to the quality value matters here, so use the fastest preset.
    preset = spec.presets[-1] if spec.presets else None
    sizes = []
    for name, c in zip(("best", "worst"), c_bounds(spec)):
        out = workdir / f"{spec.key}_{name}.mkv"
        result = run(build_encode_cmd(spec, clip, out, c_to_q(spec, c), preset, _test_info(clip)),
                     timeout=s_timeout)
        if result.returncode != 0 or not out.is_file():
            return EncoderStatus(spec.key, False, _reason(result.stderr, spec.ffmpeg_name), None)
        sizes.append(out.stat().st_size)
        out.unlink()

    if sizes[0] < 1.5 * sizes[1]:
        return EncoderStatus(spec.key, False,
                             "encoder ignores the quality value on this machine", False)
    return EncoderStatus(spec.key, True, None, True)


def check_encoder(spec: EncoderSpec, workdir: Path, s: Settings, run=run_cmd,
                  listed: frozenset[str] | None = None) -> EncoderStatus:
    """Cached per process: hardware does not change while the tool runs."""
    allowed = timeouts(_WIDTH, _HEIGHT, s)["encode_hw" if spec.is_hardware else "encode_sw"]
    listed = listed_encoders() if listed is None else listed
    return _check(spec, workdir, allowed, run, listed)


def usable_encoders(workdir: Path, s: Settings) -> list[EncoderStatus]:
    """One status for every registry entry, usable or not."""
    return [check_encoder(spec, workdir, s) for spec in all_specs()]
