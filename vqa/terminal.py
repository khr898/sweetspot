"""What the console shows."""
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import encoders
from .estimate import COMMAND_NOTE, optimum_point
from .models import SweepPoint, VideoResult


def fmt_bytes(count: int) -> str:
    value = float(count)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1000:
            return f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


def saving(result: VideoResult) -> str:
    if result.est_full_bytes is None or not result.video.video_bytes:
        return "n/a"
    return f"{1 - result.est_full_bytes / result.video.video_bytes:.0%}"


def point_line(point: SweepPoint) -> str:
    if not point.valid:
        return f"    q={point.q}: no reading ({point.invalid_reason})"
    psnr = "" if point.psnr is None else f", PSNR {point.psnr:.1f} dB"
    return (f"    q={point.q}: mean {point.mean:.2f}, worst p5 {point.worst_p5:.2f}{psnr}, "
            f"{point.bitrate_kbps:.0f} kbps, {'pass' if point.passed else 'fail'}")


def print_summary(results: list[VideoResult]) -> None:
    table = Table(title="Results")
    for column in ("Video", "Encoder", "Preset", "Optimal", "Mean", "Worst p5", "Confidence",
                   "Est. size", "Saving"):
        table.add_column(column, overflow="fold")
    for result in results:
        spec = encoders.get(result.encoder_key)
        point = optimum_point(result)
        table.add_row(
            escape(result.video.path.name), result.encoder_key, result.preset or "-",
            f"{spec.q_label} {point.q}" if point else result.decision.status,
            f"{point.mean:.2f}" if point else "-",
            f"{point.worst_p5:.2f}" if point else "-",
            result.decision.confidence if point else "-",
            "n/a" if result.est_full_bytes is None else fmt_bytes(result.est_full_bytes),
            saving(result))
    Console().print(table)

    # Plain print below: a command must not be re-wrapped or read as markup.
    for result in results:
        if not (result.decision.warnings or result.recommended_cmd):
            continue
        print(f"\n{result.video.path.name} ({result.encoder_key})")
        for warning in result.decision.warnings:
            print(f"  - {warning}")
        if result.recommended_cmd:
            print(f"  {COMMAND_NOTE}\n\n{result.recommended_cmd}")
