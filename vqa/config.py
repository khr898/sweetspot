"""User-adjustable settings. Passed as an argument everywhere; never global."""
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    target_vmaf: float = 95.0
    low_margin: float = 6.0        # worst clip p5 must be >= target_vmaf - low_margin
    ssim_target: float = 0.985     # used only by the SSIM fallback
    clip_duration: float = 8.0
    num_clips: int = 5
    hard_fraction: float = 0.6     # share of clips taken from the hardest windows
    mono_tolerance: float = 0.3    # VMAF points; rise allowed before "non-monotonic"
    psnr_warn_db: float = 38.0
    bitrate_warn_ratio: float = 0.03
    timeout_scale: float = 1.0     # multiplies every computed timeout
    threads: int = 0               # 0 = os.cpu_count()
    upscaled_source: bool = False
    verify: bool = True            # verification encode after the search
    verify_seconds: float = 600.0  # longest stretch verified; shorter files are verified whole
    bit_depth: str = "source"      # "source" | "10"
    film_grain: int = 0            # 0 = off; AV1 only
    workdir: Path | None = None    # None = tempfile.mkdtemp(prefix="vqa_")
    results_path: Path = Path("vqa_results.json")
    report_path: Path = Path("video_quality_report.html")
    resume: bool = True


def timeouts(width: int, height: int, s: Settings) -> dict[str, int]:
    """Seconds allowed per step, scaled by picture size."""
    pixels = width * height
    # 8.3 MP is the 4K UHD frame (3840x2160 = 8.29 MP), which belongs to the x2 step.
    factor = 4 if pixels > 8_300_000 else 2 if pixels > 2_100_000 else 1
    base = {"ref": 120, "encode_hw": 240, "encode_sw": 900, "metric": 240}
    return {key: math.ceil(value * factor * s.timeout_scale) for key, value in base.items()}
