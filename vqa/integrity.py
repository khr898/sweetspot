"""Guards that stop a fake reading before it reaches the user.

Failure numbers refer to tasks/test-strategy.md:

- F1 (reference and encode show different frames): `alignment_offset`, on top of the
  frame-count check in `metrics.measure`.
- F3 (metric tool mis-built or wrong model): `preflight` measures a clip against itself.
  Neither VMAF backend writes the model name into its JSON log, so the model cannot be
  read back; the identity score is the check.
- F5 (colour or bit-depth mismatch): `preflight` runs the reference through the same
  scaling and pixel-format chain that every encode will use.
"""
import math
import re
from pathlib import Path

from .config import Settings
from .ffmpeg import run_cmd
from .metrics import measure
from .models import EncodedClip, RefClip, VideoInfo

_ALIGN_FRAMES = 30


def preflight(ref: RefClip, info: VideoInfo, s: Settings, workdir: Path, backend: str,
              run=run_cmd) -> list[str]:
    """Measure the reference against itself. [] means the metric can be trusted here."""
    itself = EncodedClip(ref.path, 0, ref.duration, ref.frames, 0.0)
    score = measure(ref, itself, info, s, workdir, backend, run=run)
    if score is None:
        return ["The reference clip could not be measured, so no quality reading is possible. "
                "Check that ffmpeg and vmaf run correctly on this machine."]
    if backend == "none":
        if score.mean >= 99.9:
            return []
        return [f"A clip compared with itself scored SSIM {score.mean / 100:.4f} instead of 1.0. "
                "The SSIM tool is not measuring correctly."]
    problems = []
    if score.mean < 97:
        problems.append(f"A clip compared with itself scored VMAF {score.mean:.2f} instead of at "
                        "least 97. The VMAF tool or model is not measuring correctly.")
    if score.psnr is None or score.psnr < 60:
        shown = "no value" if score.psnr is None else f"{score.psnr:.1f} dB"
        problems.append(f"A clip compared with itself gave PSNR {shown} instead of at least "
                        "60 dB. The two sides of the comparison are not processed alike.")
    return problems


def alignment_offset(ref: RefClip, enc: EncodedClip, workdir: Path, timeout: int = 240,
                     run=run_cmd) -> int | None:
    """Frame shift (-1, 0, +1) at which the encode matches the reference best.

    +1 means the encode runs one frame late. None means it cannot be told apart (still
    picture) or could not be checked.
    """
    scores = {}
    for offset in (-1, 0, 1):
        # settb + setpts=N pairs the two streams by frame number, not by timestamp.
        chains = [
            f"[{index}:v]trim=start_frame={skip},settb=1/1000,setpts=N,"
            f"trim=end_frame={_ALIGN_FRAMES},format={ref.pix_fmt}[{label}]"
            for index, skip, label in ((0, max(offset, 0), "d"), (1, max(-offset, 0), "r"))
        ]
        result = run(["ffmpeg", "-i", str(enc.path), "-i", str(ref.path), "-lavfi",
                      ";".join(chains) + ";[d][r]psnr", "-f", "null", "-"],
                     timeout=timeout, cwd=workdir)
        found = re.search(r"average:(inf|[0-9.]+)", result.stderr)
        if result.returncode != 0 or not found:
            return None
        scores[offset] = float(found.group(1))
    best, worst = max(scores.values()), min(scores.values())
    if best == worst or (math.isfinite(best) and best - worst < 0.1):
        return None
    return max(scores, key=scores.get)
