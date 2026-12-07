"""Software encoders. Options confirmed with `ffmpeg -h encoder=<name>` (ffmpeg 9.1)."""
from .base import EncoderSpec

_X26X_PRESETS = ("veryslow", "slower", "slow", "medium", "fast", "faster", "veryfast")


def _crf(q: int) -> list[str]:
    return ["-crf", str(q)]


def _crf_no_bitrate_cap(q: int) -> list[str]:
    return ["-crf", str(q), "-b:v", "0"]


def _preset(value: str) -> list[str]:
    return ["-preset", value]


def _cpu_used(value: str) -> list[str]:
    return ["-cpu-used", value]


def _svtav1_grain(level: int) -> list[str]:
    # Replaces the earlier -svtav1-params, so the visual tune is repeated. Without
    # film-grain-denoise=1 the grain is encoded and then added a second time on playback.
    return ["-svtav1-params", f"tune=0:film-grain={level}:film-grain-denoise=1"]


def _aom_grain(level: int) -> list[str]:
    return ["-denoise-noise-level", str(level)]


def _spec(key, ffmpeg_name, label, codec, q_max, quality_args, presets, default, preset_args,
          extra_args=(), grain_args=None):
    return EncoderSpec(
        key=key, ffmpeg_name=ffmpeg_name, label=label, family="software", codec=codec,
        q_label="CRF", q_min=10, q_max=q_max, higher_is_better=False, quality_args=quality_args,
        presets=presets, default_preset=default, preset_args=preset_args,
        pix_fmt_8="yuv420p", pix_fmt_10="yuv420p10le", extra_args=extra_args,
        grain_args=grain_args)


SPECS = [
    _spec("x264", "libx264", "x264 (H.264)", "h264", 40, _crf, _X26X_PRESETS, "slow", _preset),
    _spec("x265", "libx265", "x265 (HEVC)", "hevc", 40, _crf, _X26X_PRESETS, "slow", _preset,
          ("-tag:v", "hvc1")),
    # tune=0 is the visual-quality tune; the recommended CRF is only valid with it.
    _spec("svtav1", "libsvtav1", "SVT-AV1", "av1", 60, _crf,
          ("2", "3", "4", "5", "6", "8", "10", "12"), "6", _preset,
          ("-svtav1-params", "tune=0"), _svtav1_grain),
    _spec("aom", "libaom-av1", "libaom (AV1)", "av1", 60, _crf_no_bitrate_cap,
          ("2", "3", "4", "5", "6"), "4", _cpu_used, ("-row-mt", "1"), _aom_grain),
    _spec("vp9", "libvpx-vp9", "libvpx (VP9)", "vp9", 60, _crf_no_bitrate_cap,
          ("0", "1", "2", "3", "4"), "2", _cpu_used, ("-row-mt", "1", "-deadline", "good")),
]
