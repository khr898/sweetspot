"""What the console shows."""
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import encoders
from .estimate import command_note, comparisons, optimum_point, recommended_preset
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


def verification_line(result: VideoResult) -> str:
    if not result.verified:
        return "Not verified on a longer stretch."
    length = min(result.video.duration,
                 result.settings.get("verify_seconds", result.video.duration))
    caveat = (" These scores cannot judge film grain."
              if result.settings.get("film_grain") else "")
    return (f"Verified on {length:.0f} s of the video: mean {result.verified_mean:.2f}, "
            f"worst 5 % of frames from {result.verified_p5:.2f}.{caveat}")


def comparison_rows(group: list[VideoResult]) -> list[tuple[str, str, str, str]]:
    """(preset, optimal value, estimated size, encode speed) for each preset compared."""
    best = recommended_preset(group)
    rows = []
    for result in group:
        spec = encoders.get(result.encoder_key)
        point = optimum_point(result)
        rows.append((
            result.preset + (" (recommended)" if result is best else ""),
            f"{spec.q_label} {point.q}" if point else result.decision.status,
            "n/a" if result.est_full_bytes is None else fmt_bytes(result.est_full_bytes),
            f"{point.encode_fps:.1f}" if point else "-"))
    return rows


COMPARISON_COLUMNS = ("Preset", "Optimal", "Est. size", "Encode fps")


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
    for group in comparisons(results):
        compared = Table(title=escape(f"Preset comparison: {group[0].video.path.name} "
                                      f"({group[0].encoder_key})"))
        for column in COMPARISON_COLUMNS:
            compared.add_column(column, overflow="fold")
        for row in comparison_rows(group):
            compared.add_row(*row)
        Console().print(compared)

    # Plain print below: a command must not be re-wrapped or read as markup.
    for result in results:
        if not (result.decision.warnings or result.recommended_cmd):
            continue
        preset = f", preset {result.preset}" if result.preset else ""
        print(f"\n{result.video.path.name} ({result.encoder_key}{preset})")
        for warning in result.decision.warnings:
            print(f"  - {warning}")
        if result.decision.optimal_q is not None:
            print(f"  {verification_line(result)}")
        if result.settings.get("grain_files"):
            sample, reference = result.settings["grain_files"]
            print(f"  View next to the report: {sample} and {reference}")
        if result.recommended_cmd:
            print(f"  {command_note(result)}\n\n{result.recommended_cmd}")
