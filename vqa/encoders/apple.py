"""Apple VideoToolbox. Constant quality (-q:v) works on Apple Silicon only."""
from .base import EncoderSpec, no_args


def _q(value: int) -> list[str]:
    return ["-q:v", str(value)]


def _spec(key, ffmpeg_name, label, codec, pix_fmt_10=None, extra_args=(), extra_args_10=()):
    return EncoderSpec(
        key=key, ffmpeg_name=ffmpeg_name, label=label, family="apple", codec=codec, q_label="Q",
        q_min=30, q_max=100, higher_is_better=True, quality_args=_q, presets=(),
        default_preset=None, preset_args=no_args, pix_fmt_8="yuv420p", pix_fmt_10=pix_fmt_10,
        extra_args=extra_args, extra_args_10=extra_args_10, is_hardware=True)


SPECS = [
    _spec("h264_vt", "h264_videotoolbox", "Apple VideoToolbox H.264", "h264"),
    # hvc1 is the tag QuickTime and Apple devices need to play HEVC.
    _spec("hevc_vt", "hevc_videotoolbox", "Apple VideoToolbox HEVC", "hevc", pix_fmt_10="p010le",
          extra_args=("-tag:v", "hvc1"), extra_args_10=("-profile:v", "main10")),
]
