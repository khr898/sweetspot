"""Pick the stretches of a video to test, using packet sizes (no decoding needed).

A stretch where the source spends many bytes is a stretch that is hard to compress.
"""
import math
import statistics

from .config import Settings
from .ffmpeg import run_cmd
from .models import ClipWindow, VideoInfo


def read_packets(info: VideoInfo, s: Settings, run=run_cmd) -> list[tuple[float, int]]:
    """(time from the start of the stream, size) for every video packet."""
    result = run(["ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries",
                  "packet=pts_time,size", "-of", "csv=p=0", str(info.path)],
                 timeout=max(120, math.ceil(info.duration)))
    if result.returncode != 0:
        return []
    packets = []
    for line in result.stdout.splitlines():
        fields = line.split(",")
        try:
            packets.append((float(fields[0]), int(fields[1])))
        except (ValueError, IndexError):
            continue
    # ffmpeg's -ss counts from the first frame, while some containers start above 0.
    first = min((time for time, _ in packets), default=0.0)
    return [(time - first, size) for time, size in packets]


def _even_starts(low: float, high: float, duration: float, count: int) -> list[float]:
    count = min(count, int((high - low) / duration) + 1)
    if count < 2:
        return [(low + high) / 2]
    return [low + i * (high - low) / (count - 1) for i in range(count)]


def _pick(candidates: dict[float, int], low: float, high: float, d: float,
          s: Settings) -> dict[float, str]:
    """start -> kind: the busiest windows first, then ones near the median."""
    chosen: dict[float, str] = {}

    def free(start):
        return all(abs(start - other) >= 2 * d for other in chosen)

    n_hard = math.ceil(s.num_clips * s.hard_fraction)
    for start in sorted(candidates, key=lambda c: -candidates[c]):
        if len(chosen) == n_hard:
            break
        if free(start):
            chosen[start] = "hard"

    median = statistics.median(candidates.values())
    while len(chosen) < s.num_clips:
        open_starts = [c for c in candidates if free(c)]
        if not open_starts:
            break
        best = min(open_starts, key=lambda c: (abs(candidates[c] - median),
                                               -min(abs(c - other) for other in chosen)))
        chosen[best] = "typical"
    return chosen


def choose_windows(packets: list[tuple[float, int]], info: VideoInfo,
                   s: Settings) -> list[ClipWindow]:
    d = min(s.clip_duration, info.duration)
    if info.duration < 2 * d:
        chosen = {max(0.0, (info.duration - d) / 2): "even"}
    else:
        low, high = 0.02 * info.duration, 0.98 * info.duration - d
        per_second: dict[int, int] = {}
        for time, size in packets:
            per_second[int(time)] = per_second.get(int(time), 0) + size
        candidates = {}
        start = low
        while start <= high:
            candidates[start] = sum(per_second.get(sec, 0)
                                    for sec in range(int(start), int(start + d)))
            start += d / 2
        mean = statistics.fmean(candidates.values())
        if not mean or statistics.pstdev(candidates.values()) / mean < 0.05:
            chosen = {start: "even" for start in _even_starts(low, high, d, s.num_clips)}
        else:
            chosen = _pick(candidates, low, high, d, s)

    return [
        ClipWindow(index=i, start=start, duration=d, kind=chosen[start],
                   source_bytes=sum(size for time, size in packets if start <= time < start + d))
        for i, start in enumerate(sorted(chosen))
    ]


def select_clips(info: VideoInfo, s: Settings) -> list[ClipWindow]:
    return choose_windows(read_packets(info, s), info, s)
