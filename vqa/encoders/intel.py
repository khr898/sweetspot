"""Intel Quick Sync. Not verified on real hardware.

Options checked against FFmpeg's qsvenc_*.c sources; -global_quality selects ICQ.
"""
from .base import EncoderSpec

_PRESETS = ("veryslow", "slower", "slow", "medium", "fast", "faster", "veryfast")


def _icq(q: int) -> list[str]:
    return ["-global_quality", str(q)]


def _preset(value: str) -> list[str]:
    return ["-preset", value]


def _spec(codec, label, pix_fmt_10=None, extra_args=()):
    name = f"{codec}_qsv"
    return EncoderSpec(
        key=name, ffmpeg_name=name, label=label, family="intel", codec=codec, q_label="ICQ",
        q_min=10, q_max=45, higher_is_better=False, quality_args=_icq, presets=_PRESETS,
        default_preset="slow", preset_args=_preset, pix_fmt_8="nv12", pix_fmt_10=pix_fmt_10,
        extra_args=extra_args, is_hardware=True)


SPECS = [
    _spec("h264", "Intel Quick Sync H.264"),
    _spec("hevc", "Intel Quick Sync HEVC", pix_fmt_10="p010le", extra_args=("-tag:v", "hvc1")),
    _spec("av1", "Intel Quick Sync AV1", pix_fmt_10="p010le"),
]
