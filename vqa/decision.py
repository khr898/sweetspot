"""Turn measured points into a verdict. Doubts lower confidence; they never erase a result."""
import statistics

from .config import Settings
from .encoders.base import EncoderSpec, c_bounds, encode_warnings
from .models import ClipScore, Decision, EncodedClip, SweepPoint, VideoInfo

_LEVELS = ("low", "medium", "high")


def _invalid(q: int, c: int, reason: str) -> SweepPoint:
    return SweepPoint(q=q, c=c, valid=False, invalid_reason=reason, clips=[], mean=0.0,
                      worst_clip_mean=0.0, worst_p5=0.0, psnr=None, ssim=None, bitrate_kbps=0.0,
                      total_bytes=0, encode_fps=0.0, passed=False)


def aggregate(q: int, c: int, clips: list[ClipScore | None], encoded: list[EncodedClip],
              s: Settings) -> SweepPoint:
    """All clips measured with one metric, or the whole point is invalid."""
    if not clips:
        return _invalid(q, c, "no clips were measured")
    for number, score in enumerate(clips, 1):
        if score is None:
            return _invalid(q, c, f"clip {number} has no reading")
    if len({score.metric for score in clips}) > 1:
        return _invalid(q, c, "clips were measured with different metrics")

    def mean_or_none(values):
        return None if None in values else statistics.fmean(values)

    total_bytes = sum(clip.size_bytes for clip in encoded)
    seconds = sum(clip.duration for clip in encoded)
    encode_time = sum(clip.encode_seconds for clip in encoded)
    return SweepPoint(
        q=q, c=c, valid=True, invalid_reason=None, clips=list(clips),
        mean=statistics.fmean(score.mean for score in clips),
        worst_clip_mean=min(score.mean for score in clips),
        worst_p5=min(score.p5 for score in clips),
        psnr=mean_or_none([score.psnr for score in clips]),
        ssim=mean_or_none([score.ssim for score in clips]),
        bitrate_kbps=total_bytes * 8 / seconds / 1000 if seconds else 0.0,
        total_bytes=total_bytes,
        encode_fps=sum(clip.frames for clip in encoded) / encode_time if encode_time else 0.0,
        passed=False)


def point_passes(pt: SweepPoint, s: Settings) -> bool:
    if not pt.valid:
        return False
    if pt.clips[0].metric == "ssim":
        return pt.worst_clip_mean >= s.ssim_target * 100
    return pt.mean >= s.target_vmaf and pt.worst_p5 >= s.target_vmaf - s.low_margin


GRAIN_WARNING = ("Film-grain synthesis is on. Scores cannot judge it fairly. Judge the sample "
                 "clip by eye.")


def decide(points: list[SweepPoint], spec: EncoderSpec, info: VideoInfo, s: Settings,
           verified_q: int | None = None) -> Decision:
    """`verified_q`: the value that passed the verification encode, which then is the answer."""
    ordered = sorted(points, key=lambda p: p.c)          # best quality first
    valid = [p for p in ordered if p.valid]
    grain = bool(s.film_grain and spec.grain_args)
    warnings = [GRAIN_WARNING] if grain else []
    warnings += encode_warnings(spec, info, s.bit_depth == "10")
    warnings += [f"{spec.q_label} q={p.q} could not be measured: {p.invalid_reason}."
                 for p in ordered if not p.valid]
    if not valid:
        warnings.append("No setting could be measured, so there is no recommendation.")
        return Decision(None, "failed", "low", warnings)

    run = []
    for p in valid:
        if not point_passes(p, s):
            break
        run.append(p)
    if not run:
        warnings.append("Even the best quality setting did not reach the target. Try another "
                        "encoder or preset, or a lower target.")
        return Decision(None, "unreachable", "low", warnings)

    best = run[-1]
    if verified_q is not None:
        best = next(p for p in valid if p.q == verified_q)
    caps = ["high", "low"] if grain else ["high"]
    status = "found"
    for p in valid[len(run):]:
        if point_passes(p, s):
            warnings.append(f"non-monotonic: q={p.q} passed beyond a failure, so it was ignored.")
            caps.append("medium")
    for before, after in zip(valid, valid[1:]):
        if after.mean - before.mean > s.mono_tolerance:
            warnings.append(f"The score rose from q={before.q} to the more compressed q={after.q}; "
                            "readings in this area are noisy.")
            caps.append("medium")
    if best.c == c_bounds(spec)[1]:
        status = "range_limited"
        warnings.append("Even the most compressed setting still passed, so an even smaller file "
                        "may be possible outside the searched range.")
        caps.append("medium")
    elif verified_q is None and not any(
            p.c == best.c + 1 and p.valid and not point_passes(p, s) for p in ordered):
        caps.append("medium")                            # boundary not confirmed
    if any(p.c == best.c - 1 and not p.valid for p in ordered):
        caps.append("medium")                            # nothing vouches for the near side
    if best.clips[0].metric == "ssim":
        warnings.append("VMAF was not available. This result uses SSIM, which is much less "
                        "reliable; compare source and result by eye.")
        caps.append("low")
    if info.is_hdr:
        warnings.append("This is HDR video. VMAF is not validated for HDR, so check the result "
                        "on an HDR screen.")
        caps.append("medium")
    if len(best.clips) < 3:
        warnings.append(f"Only {len(best.clips)} clip(s) could be tested, which may not "
                        "represent the whole video.")
        caps.append("low" if len(best.clips) == 1 else "medium")
    if best.psnr is not None and best.psnr < s.psnr_warn_db:
        warnings.append(f"PSNR at the chosen value is only {best.psnr:.1f} dB. This is normal for "
                        "grainy footage; compare a frame by eye to be sure.")
    if info.video_bitrate_kbps and best.bitrate_kbps < s.bitrate_warn_ratio * info.video_bitrate_kbps:
        warnings.append(f"The chosen value uses {best.bitrate_kbps:.0f} kbps, a very small bitrate "
                        "compared with the source. Compare source and result by eye.")

    return Decision(best.q, status, min(caps, key=_LEVELS.index), warnings)
