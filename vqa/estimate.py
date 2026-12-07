"""What the recommendation means in practice: final size and the command to run."""
from . import encoders
from .encoders.base import build_encode_cmd
from .ffmpeg import join_command
from .models import SweepPoint, VideoResult

COMMAND_NOTE = ("The command keeps the main video, all audio and all subtitles; cover art and "
                "data tracks are not copied.")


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
        result.preset, result.video, for_user=True))
