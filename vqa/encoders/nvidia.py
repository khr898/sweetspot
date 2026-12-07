"""NVIDIA NVENC. Not verified on real hardware.

Options checked against FFmpeg's nvenc_*.c sources.
"""
from .base import EncoderSpec

_PRESETS = ("p7", "p6", "p5", "p4", "p3", "p2", "p1")


def _cq(q: int) -> list[str]:
    return ["-rc", "vbr", "-cq", str(q), "-b:v", "0"]


def _preset(value: str) -> list[str]:
    return ["-preset", value]


def _spec(codec, label, q_max=45, pix_fmt_10=None, extra_args=(), extra_args_10=()):
    name = f"{codec}_nvenc"
    return EncoderSpec(
        key=name, ffmpeg_name=name, label=label, family="nvidia", codec=codec, q_label="CQ",
        q_min=10, q_max=q_max, higher_is_better=False, quality_args=_cq, presets=_PRESETS,
        default_preset="p6", preset_args=_preset, pix_fmt_8="yuv420p", pix_fmt_10=pix_fmt_10,
        extra_args=("-tune", "hq", *extra_args), extra_args_10=extra_args_10, is_hardware=True)


SPECS = [
    _spec("h264", "NVIDIA NVENC H.264"),
    _spec("hevc", "NVIDIA NVENC HEVC", pix_fmt_10="p010le", extra_args=("-tag:v", "hvc1"),
          extra_args_10=("-profile:v", "main10")),
    _spec("av1", "NVIDIA NVENC AV1", q_max=51, pix_fmt_10="p010le"),
]
