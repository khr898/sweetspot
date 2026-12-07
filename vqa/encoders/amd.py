"""AMD AMF. Not verified on real hardware.

Options checked against FFmpeg's amfenc_*.c sources. hevc_amf has no -qp_b.
"""
from .base import EncoderSpec

_PRESETS = ("quality", "balanced", "speed")


def _qp(q: int) -> list[str]:
    return ["-rc", "cqp", "-qp_i", str(q), "-qp_p", str(q)]


def _qp_with_b(q: int) -> list[str]:
    return [*_qp(q), "-qp_b", str(q)]


def _quality(value: str) -> list[str]:
    return ["-quality", value]


def _spec(codec, label, quality_args=_qp, q_min=10, q_max=45, pix_fmt_10=None, extra_args=()):
    name = f"{codec}_amf"
    return EncoderSpec(
        key=name, ffmpeg_name=name, label=label, family="amd", codec=codec, q_label="QP",
        q_min=q_min, q_max=q_max, higher_is_better=False, quality_args=quality_args,
        presets=_PRESETS, default_preset="quality", preset_args=_quality, pix_fmt_8="nv12",
        pix_fmt_10=pix_fmt_10, extra_args=extra_args, is_hardware=True)


SPECS = [
    _spec("h264", "AMD AMF H.264", quality_args=_qp_with_b),
    _spec("hevc", "AMD AMF HEVC", pix_fmt_10="p010le", extra_args=("-tag:v", "hvc1")),
    # AV1 QP runs 0-255, so the search range is wider.
    _spec("av1", "AMD AMF AV1", q_min=20, q_max=180, pix_fmt_10="p010le"),
]
