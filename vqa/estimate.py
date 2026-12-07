"""What the recommendation means in practice: final size and the command to run."""
import json

from . import encoders
from .encoders.base import build_encode_cmd, offers_10bit
from .ffmpeg import join_command
from .models import SweepPoint, VideoResult

COMMAND_NOTE = ("The command keeps the main video, all audio and all subtitles; cover art and "
                "data tracks are not copied.")


def command_note(result: VideoResult) -> str:
    forced = (result.settings.get("bit_depth") == "10"
              and offers_10bit(encoders.get(result.encoder_key)))
    return COMMAND_NOTE + (" 10-bit output." if forced else "")


def optimum_point(result: VideoResult) -> SweepPoint | None:
    return next((p for p in result.points
                 if p.valid and p.q == result.decision.optimal_q), None)


def estimate_full_bytes(result: VideoResult) -> int | None:
    """Video stream size, scaled from how the test clips compressed. Audio is not counted."""
    point = optimum_point(result)
    source = sum(window.source_bytes for window in result.windows)
    if point is None or not source or not result.video.video_bytes:
        return None
    return round(result.video.video_bytes * point.total_bytes / source)


def recommended_command(result: VideoResult) -> str | None:
    if result.decision.optimal_q is None:
        return None
    source = result.video.path
    target = source.with_name(f"{source.stem}.{result.encoder_key}.mkv")
    return join_command(build_encode_cmd(
        encoders.get(result.encoder_key), source, target, result.decision.optimal_q,
        result.preset, result.video, for_user=True,
        force_10bit=result.settings.get("bit_depth") == "10",
        film_grain=result.settings.get("film_grain", 0)))


def comparisons(results: list[VideoResult]) -> list[list[VideoResult]]:
    """Results that differ only in preset: same file, encoder, settings and test clips."""
    groups: dict[tuple, list[VideoResult]] = {}
    for result in results:
        key = (result.video.path, result.video.size_bytes, result.encoder_key,
               # Sample file names differ per result and say nothing about how it was measured.
               json.dumps({k: v for k, v in result.settings.items() if k != "grain_files"},
                          sort_keys=True),
               tuple((w.start, w.duration) for w in result.windows))
        groups.setdefault(key, []).append(result)
    return [group for group in groups.values() if len({r.preset for r in group}) > 1]


def recommended_preset(group: list[VideoResult]) -> VideoResult | None:
    """The smallest; among those within 3 % of the smallest, the fastest to encode."""
    usable = [r for r in group if optimum_point(r) is not None]
    if not usable:
        return None
    estimated = all(r.est_full_bytes is not None for r in usable)

    def size(r):
        return r.est_full_bytes if estimated else optimum_point(r).bitrate_kbps

    smallest = min(size(r) for r in usable)
    close = [r for r in usable if size(r) <= smallest * 1.03]
    return max(close, key=lambda r: optimum_point(r).encode_fps)
