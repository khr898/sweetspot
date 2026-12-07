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
    grain_args: Callable[[int], list[str]] | None = None   # None = no film-grain synthesis


# "Compression index" c: larger c always means more compression.
def q_to_c(spec: EncoderSpec, q: int) -> int:
    return -q if spec.higher_is_better else q


def c_to_q(spec: EncoderSpec, c: int) -> int:
    return -c if spec.higher_is_better else c


def c_bounds(spec: EncoderSpec) -> tuple[int, int]:
    """(least compression, most compression)."""
    low, high = sorted((q_to_c(spec, spec.q_min), q_to_c(spec, spec.q_max)))
    return low, high


def offers_10bit(spec: EncoderSpec) -> bool:
    """Whether the 10-bit option applies: HEVC and AV1 encoders only."""
    return spec.pix_fmt_10 is not None and spec.codec in ("hevc", "av1")


def build_encode_cmd(spec: EncoderSpec, src: Path, dst: Path, q: int, preset: str | None,
                     info: VideoInfo, *, for_user: bool = False,
                     force_10bit: bool = False, film_grain: int = 0) -> list[str]:
    """Test encodes keep only the video; the user's command keeps every stream."""
    ten_bit = spec.pix_fmt_10 is not None and (info.bit_depth > 8
                                               or (force_10bit and offers_10bit(spec)))
    preset = preset or spec.default_preset

    # "V" is video that is not cover art. Data and timecode tracks are not mapped:
    # the output container rejects them.
    maps = ("0:V:0", "0:a?", "0:s?") if for_user else ("0:v:0",)
    cmd = ["ffmpeg", "-y", "-i", str(src)]
    for stream in maps:
        cmd += ["-map", stream]
    cmd += ["-c:v", spec.ffmpeg_name, *spec.quality_args(q)]
    if preset is not None:
        cmd += spec.preset_args(preset)
    cmd += spec.extra_args
    if ten_bit:
        cmd += spec.extra_args_10
    if film_grain and spec.grain_args:
        cmd += spec.grain_args(film_grain)
    cmd += ["-pix_fmt", spec.pix_fmt_10 if ten_bit else spec.pix_fmt_8]
    for option, value in (("-color_primaries", info.color_primaries), ("-color_trc", info.color_trc),
                          ("-colorspace", info.colorspace), ("-color_range", info.color_range)):
        if value is not None:
            cmd += [option, value]
    if for_user:
        if info.is_interlaced:             # the test clips were deinterlaced the same way
            cmd += ["-vf", "bwdif=mode=send_frame"]
        cmd += ["-c:a", "copy", "-c:s", "copy"]
        for index, codec in enumerate(info.subtitle_codecs):
            if codec == "mov_text":        # MP4's text subtitles do not fit in MKV
                cmd += [f"-c:s:{index}", "srt"]
    else:
        cmd += ["-fps_mode", "passthrough", "-an", "-sn"]
    return cmd + [str(dst)]


def encode_warnings(spec: EncoderSpec, info: VideoInfo, force_10bit: bool = False) -> list[str]:
    warnings = []
    if force_10bit and info.bit_depth <= 8 and not offers_10bit(spec):
        warnings.append(f"The 10-bit option applies to HEVC and AV1 only, so {spec.label} "
                        "encodes in 8-bit.")
    if info.bit_depth > 8 and spec.pix_fmt_10 is None:
        warnings.append(f"Source is {info.bit_depth}-bit but {spec.label} is 8-bit only; "
                        "output will be 8-bit.")
    if any(mark in info.pix_fmt for mark in ("422", "444", "rgb", "bgr", "gbr")):
        warnings.append(f"The source colour format ({info.pix_fmt}) is reduced to 4:2:0. The "
                        "score does not include the colour detail lost by that step.")
    return warnings
