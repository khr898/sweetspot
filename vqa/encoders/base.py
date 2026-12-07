"""An encoder is a data record; this module turns one into an ffmpeg command."""
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..models import VideoInfo


def no_args(_value) -> list[str]:
    return []


@dataclass(frozen=True)
class EncoderSpec:
    key: str                    # registry key, e.g. "hevc_nvenc"
    ffmpeg_name: str            # value for -c:v
    label: str                  # shown to the user
    family: str                 # "software" | "apple" | "nvidia" | "amd" | "intel"
    codec: str                  # "h264" | "hevc" | "av1" | "vp9"
    q_label: str                # "CRF" | "Q" | "CQ" | "QP" | "ICQ"
    q_min: int                  # inclusive search bounds
    q_max: int
    higher_is_better: bool
    quality_args: Callable[[int], list[str]]
    presets: tuple[str, ...]    # ordered slowest -> fastest; () when none
    default_preset: str | None
    preset_args: Callable[[str], list[str]]
    pix_fmt_8: str
    pix_fmt_10: str | None      # None = encoder cannot do 10-bit
    extra_args: tuple[str, ...] = ()
    extra_args_10: tuple[str, ...] = ()
    is_hardware: bool = False


# "Compression index" c: larger c always means more compression.
def q_to_c(spec: EncoderSpec, q: int) -> int:
    return -q if spec.higher_is_better else q


def c_to_q(spec: EncoderSpec, c: int) -> int:
    return -c if spec.higher_is_better else c


def c_bounds(spec: EncoderSpec) -> tuple[int, int]:
    """(least compression, most compression)."""
    low, high = sorted((q_to_c(spec, spec.q_min), q_to_c(spec, spec.q_max)))
    return low, high


def build_encode_cmd(spec: EncoderSpec, src: Path, dst: Path, q: int, preset: str | None,
                     info: VideoInfo, *, for_user: bool = False) -> list[str]:
    """Test encodes keep only the video; the user's command keeps every stream."""
    ten_bit = info.bit_depth > 8 and spec.pix_fmt_10 is not None
    preset = preset or spec.default_preset

    cmd = ["ffmpeg", "-y", "-i", str(src), "-map", "0" if for_user else "0:v:0",
           "-c:v", spec.ffmpeg_name, *spec.quality_args(q)]
    if preset is not None:
        cmd += spec.preset_args(preset)
    cmd += spec.extra_args
    if ten_bit:
        cmd += spec.extra_args_10
    cmd += ["-pix_fmt", spec.pix_fmt_10 if ten_bit else spec.pix_fmt_8]
    for option, value in (("-color_primaries", info.color_primaries), ("-color_trc", info.color_trc),
                          ("-colorspace", info.colorspace), ("-color_range", info.color_range)):
        if value is not None:
            cmd += [option, value]
    if for_user:
        cmd += ["-c:a", "copy", "-c:s", "copy"]
    else:
        cmd += ["-fps_mode", "passthrough", "-an", "-sn"]
    return cmd + [str(dst)]


def encode_warnings(spec: EncoderSpec, info: VideoInfo) -> list[str]:
    if info.bit_depth > 8 and spec.pix_fmt_10 is None:
        return [f"Source is {info.bit_depth}-bit but {spec.label} is 8-bit only; "
                "output will be 8-bit."]
    return []
