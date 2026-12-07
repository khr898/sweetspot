"""Score an encoded clip against its reference."""
import json
import math
import statistics
from pathlib import Path

from .config import Settings
from .models import ClipScore


def metric_geometry(width: int, height: int, s: Settings) -> tuple[int, int, str]:
    """(width, height, model) to measure at, keeping aspect ratio and orientation."""
    small = max(width, height) <= 1920 and min(width, height) <= 1080
    if small or s.upscaled_source:
        box_long, box_short, model = 1920, 1080, "vmaf_v0.6.1"
    else:
        box_long, box_short, model = 3840, 2160, "vmaf_4k_v0.6.1"
    box_w, box_h = (box_long, box_short) if width >= height else (box_short, box_long)
    scale = min(box_w / width, box_h / height)
    out_w, out_h = (round(side * scale) // 2 * 2 for side in (width, height))
    return out_w, out_h, model


def build_filter_graph(out_w: int, out_h: int, pix_fmt: str) -> str:
    """Identical scaling for input 0 (encode) and input 1 (reference)."""
    chain = f"setpts=PTS-STARTPTS,scale={out_w}:{out_h}:flags=bicubic,format={pix_fmt}"
    return f"[0:v]{chain}[dist];[1:v]{chain}[ref]"


def _score(metric: str, values: list[float], psnr: float | None, ssim: float | None) -> ClipScore:
    ordered = sorted(values)
    count = len(ordered)
    return ClipScore(
        metric=metric,
        mean=statistics.fmean(ordered),
        p1=ordered[math.floor(0.01 * (count - 1))],
        p5=ordered[math.floor(0.05 * (count - 1))],
        minimum=ordered[0],
        harmonic_mean=count / sum(1 / (v + 1) for v in ordered) - 1,
        psnr=psnr,
        ssim=ssim,
        frames=count,
    )


def parse_vmaf_log(path: Path) -> ClipScore:
    """Read the JSON written by either VMAF backend. ValueError if it is incomplete."""
    try:
        frames = json.loads(path.read_text())["frames"]
        per_frame = [frame["metrics"] for frame in frames]
        values = [float(metrics["vmaf"]) for metrics in per_frame]
        if not values:
            raise ValueError("no frames")

        def mean_of(name):
            found = [float(m[name]) for m in per_frame if name in m]
            return statistics.fmean(found) if found else None

        return _score("vmaf", values, mean_of("psnr_y"), mean_of("float_ssim"))
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"unusable VMAF log {path.name}: {error}") from error
