"""Run one analysis: reference clips, test encodes, scores, search, saved results."""
import dataclasses
import hashlib
import itertools
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from .clips import check_disk, count_frames, duration_of, extract_reference
from .config import Settings, timeouts
from .decision import aggregate, decide, point_passes
from .encoders.base import EncoderSpec, build_encode_cmd, c_bounds, c_to_q, q_to_c
from .ffmpeg import run_cmd
from .integrity import alignment_offset, preflight
from .metrics import measure, metric_geometry
from .models import (ClipScore, ClipWindow, Decision, EncodedClip, RefClip, SweepPoint,
                     VideoInfo, VideoResult)
from .sampling import choose_windows, read_packets
from .search import find_optimum

_SCHEMA = 2                   # 1 lacks the verification fields, which then take defaults
_MAX_STEPS = 3                # how far verification may move toward better quality
# Settings that change what is measured or how a point is judged.
_RESULT_SETTINGS = ("target_vmaf", "low_margin", "ssim_target", "clip_duration", "num_clips",
                    "hard_fraction", "upscaled_source", "bit_depth",
                    "film_grain")


class _Abort(Exception):
    """No trustworthy measurement is possible; the messages say why."""

    def __init__(self, problems: list[str]):
        super().__init__(" ".join(problems))
        self.problems = problems


def _watch(run):
    """Wrap `run` and remember the time limit of any step that timed out."""
    timed_out: list[int] = []

    def watched(cmd, timeout, cwd=None):
        result = run(cmd, timeout=timeout, cwd=cwd)
        if result.timed_out:
            timed_out.append(timeout)
        return result

    return watched, timed_out


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "no error message"


def _test_clip(spec, preset, q, ref: RefClip, info, s, backend, check_alignment, run):
    """(score, encoded, problem) for one clip. Exactly one of score / problem is None."""
    run, timed_out = _watch(run)
    folder = ref.path.parent
    out = folder / "enc.mkv"
    out.unlink(missing_ok=True)
    limits = timeouts(info.width, info.height, s)
    limit = limits["encode_hw" if spec.is_hardware else "encode_sw"]
    try:
        cmd = build_encode_cmd(spec, ref.path, out, q, preset, info,
                               force_10bit=s.bit_depth == "10", film_grain=s.film_grain)
        done = run(cmd, timeout=limit)
        if done.timed_out:
            return None, None, f"the encode timed out after {limit} s"
        if done.returncode != 0 or not out.is_file():
            return None, None, f"the encode failed ({_last_line(done.stderr)})"
        encoded = EncodedClip(out, out.stat().st_size, duration_of(out, run),
                              count_frames(out, run), done.seconds)
        if encoded.frames != ref.frames:
            return None, None, (f"frame count differs (encode {encoded.frames}, "
                                f"reference {ref.frames})")
        if check_alignment and alignment_offset(ref, encoded, folder, limits["metric"], run) \
                not in (0, None):
            return None, None, "frame alignment is off by one frame"
        score = None
        for _attempt in range(2):
            score = measure(ref, encoded, info, s, folder, backend, run=run)
            if score is not None:
                return score, encoded, None
        if timed_out:
            return None, None, f"the measurement timed out after {timed_out[-1]} s"
        return None, None, "the encode could not be measured"
    finally:
        out.unlink(missing_ok=True)


def evaluate_point(spec: EncoderSpec, preset: str | None, q: int, refs: list[RefClip],
                   info: VideoInfo, s: Settings, workdir: Path, backend: str,
                   check_alignment: bool = False, run=run_cmd) -> SweepPoint:
    """Encode and score every clip at one quality value. Any failure invalidates the point."""
    scores, encodes = [], []
    for number, ref in enumerate(refs, 1):
        score, encoded, problem = _test_clip(spec, preset, q, ref, info, s, backend,
                                             check_alignment, run)
        if problem:
            point = aggregate(q, q_to_c(spec, q), [None], [], s)
            point.invalid_reason = f"clip {number}: {problem}"
            return point
        scores.append(score)
        encodes.append(encoded)
    point = aggregate(q, q_to_c(spec, q), scores, encodes, s)
    point.passed = point_passes(point, s)
    return point


def fingerprint(info: VideoInfo, spec: EncoderSpec, preset: str | None, s: Settings,
                backend: str) -> str:
    stat = info.path.stat()
    facts = [str(info.path.resolve()), stat.st_size, stat.st_mtime_ns, spec.key,
             preset or spec.default_preset, backend,
             *(getattr(s, name) for name in _RESULT_SETTINGS)]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


def to_json(result: VideoResult) -> dict:
    data = dataclasses.asdict(result)
    data["video"]["path"] = str(result.video.path)
    return data


def from_json(data: dict) -> VideoResult:
    video = VideoInfo(**{**data["video"], "path": Path(data["video"]["path"])})
    points = [SweepPoint(**{**p, "clips": [ClipScore(**c) for c in p["clips"]]})
              for p in data["points"]]
    return VideoResult(**{**data, "video": video,
                          "windows": [ClipWindow(**w) for w in data["windows"]],
                          "points": points, "decision": Decision(**data["decision"])})


def save_results(results: list[VideoResult], path: Path) -> None:
    """Atomic: an interrupted write never damages the file already there."""
    data = {"schema": _SCHEMA, "results": {r.fingerprint: to_json(r) for r in results}}
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=1))
    os.replace(temporary, path)


def load_results(path: Path) -> dict[str, VideoResult]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
        if data["schema"] not in (1, _SCHEMA):
            raise ValueError(f"unknown schema version {data['schema']}")
        return {key: from_json(value) for key, value in data["results"].items()}
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path} is not a results file this version can read ({error}). "
                         "Move it away or use --results to choose another file.") from error


def _video_folder(base: Path, spec: EncoderSpec) -> Path:
    """A fresh folder named by number and encoder, never by the user's file name."""
    base = base.resolve()           # every command may run with another cwd
    base.mkdir(parents=True, exist_ok=True)
    for number in itertools.count(1):
        folder = base / f"v{number:03d}_{spec.key}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue


class References:
    """The reference clips of one video: extracted on first use, shared between presets."""

    def __init__(self, info: VideoInfo, spec: EncoderSpec, s: Settings, run=run_cmd):
        self.info, self.spec, self.s, self.run = info, spec, s, run
        self.folder: Path | None = None
        self._own_base: Path | None = None
        self._chosen: list[ClipWindow] | None = None
        self._clips: dict[tuple[float, float], RefClip] = {}

    def get(self, windows: list[ClipWindow] | None) -> tuple[list[RefClip], list[str]]:
        """Reference clips plus warnings. `windows` is None for a new analysis."""
        resumed = windows is not None
        if not resumed:
            if self._chosen is None:
                self._chosen = choose_windows(read_packets(self.info, self.s, run=self.run),
                                              self.info, self.s)
            windows = self._chosen
        if self.folder is None:
            if not self.s.workdir:
                self._own_base = Path(tempfile.mkdtemp(prefix="vqa_"))
            self.folder = _video_folder(self.s.workdir or self._own_base, self.spec)
        run, timed_out = _watch(self.run)
        refs = []
        for window in windows:
            # Keyed by the stretch itself: two analyses may number different stretches alike.
            key = (window.start, window.duration)
            if key not in self._clips:
                ref = extract_reference(self.info, window, self._clip_folder(window), self.s,
                                        run=run)
                if ref is None:
                    continue
                self._clips[key] = ref
            refs.append(dataclasses.replace(self._clips[key], window=window))
        why = f" The last step timed out after {timed_out[-1]} s." if timed_out else ""
        if not refs or (resumed and len(refs) < len(windows)):
            # On resume a missing clip would make new points incomparable with saved ones.
            raise _Abort(["The reference clips could not be extracted from the source." + why])
        if len(refs) < len(windows):
            return refs, [f"Only {len(refs)} of {len(windows)} test clips could be extracted."
                          + why]
        return refs, []

    def stretch(self, length: float, s: Settings) -> tuple[RefClip | None, str | None]:
        """One lossless clip from the middle for verification, or the reason there is none."""
        start = max(0.0, (self.info.duration - length) / 2)
        if (start, length) not in self._clips:
            problem = check_disk(self.folder, self.info,
                                 dataclasses.replace(s, clip_duration=length, num_clips=1))
            if problem:
                return None, problem
            folder = self.folder / "verify"
            folder.mkdir(exist_ok=True)
            run, timed_out = _watch(self.run)
            ref = extract_reference(self.info, ClipWindow(0, start, length, "verify", 0), folder,
                                    s, run=run)
            if ref is None:
                why = f" (timed out after {timed_out[-1]} s)" if timed_out else ""
                return None, "the longer stretch could not be extracted" + why
            self._clips[(start, length)] = ref
        return self._clips[(start, length)], None

    def _clip_folder(self, window: ClipWindow) -> Path:
        """clip00 and so on; a second stretch with the same number gets its own folder."""
        taken = {ref.path.parent for ref in self._clips.values()}
        for extra in itertools.count():
            suffix = f"_{extra}" if extra else ""
            folder = self.folder / f"clip{window.index:02d}{suffix}"
            if folder not in taken:
                folder.mkdir(exist_ok=True)
                return folder

    def close(self) -> None:
        for temporary in (self.folder, self._own_base):
            if temporary:
                shutil.rmtree(temporary, ignore_errors=True)
        self.folder = self._own_base = None
        self._clips = {}


def _free_names(folder: Path, stem: str) -> list[str]:
    """<stem>.grain-sample.mkv and its reference, numbered if either already exists."""
    for number in itertools.count(1):
        suffix = f"-{number}" if number > 1 else ""
        names = [f"{stem}.grain-{kind}{suffix}.mkv" for kind in ("sample", "reference")]
        if not any((folder / name).exists() for name in names):
            return names


_GRAIN_NAME = re.compile(r"[^/\\]+\.grain-(sample|reference)(-\d+)?\.mkv")


def _own_grain_names(names) -> list[str] | None:
    """Saved sample names, if they are plain names this tool could have written."""
    if (isinstance(names, list) and len(names) == 2
            and all(isinstance(n, str) and _GRAIN_NAME.fullmatch(n) for n in names)):
        return names
    return None


def _same_encode(a: SweepPoint, b: SweepPoint) -> bool:
    """True when two test-clip points are, by size and score, the same encode."""
    return a.valid and b.valid and (a.total_bytes, a.mean) == (b.total_bytes, b.mean)


def _save_grain_sample(result: VideoResult, spec: EncoderSpec, clips: list[RefClip],
                       names: list[str] | None, s: Settings, run) -> str | None:
    """The hardest clip encoded at the optimum, and its reference. Returns a problem or None."""
    folder = s.report_path.resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    names = names or _free_names(folder, result.video.path.stem)
    hardest = max(clips, key=lambda clip: clip.window.source_bytes)
    info = result.video
    limit = timeouts(info.width, info.height, s)["encode_sw"]
    cmd = build_encode_cmd(spec, hardest.path, folder / names[0], result.decision.optimal_q,
                           result.preset, info, force_10bit=s.bit_depth == "10",
                           film_grain=s.film_grain)
    done = run(cmd, timeout=limit)
    if done.returncode != 0 or done.timed_out:
        return f"The sample clip could not be saved ({_last_line(done.stderr)})."
    try:
        shutil.copy(hardest.path, folder / names[1])
    except OSError as error:
        return f"The reference for the sample clip could not be saved ({error})."
    result.settings["grain_files"] = names
    return None


def analyse_video(info: VideoInfo, spec: EncoderSpec, preset: str | None, s: Settings,
                  backend: str, on_point: Callable[[SweepPoint], None] | None = None,
                  run=run_cmd, refs: References | None = None,
                  on_status: Callable[[str], None] = lambda text: None) -> VideoResult:
    """Search for the optimum, saving after every point so a rerun continues from there.

    Pass `refs` to share reference clips between analyses; the caller then closes it."""
    preset = preset or spec.default_preset
    key = fingerprint(info, spec, preset, s, backend)
    saved = load_results(s.results_path)
    previous = saved.get(key) if s.resume else None
    # Invalid points are measured again: the cause (a timeout, a full disk) may be gone.
    cache = {p.c: p for p in previous.points if p.valid} if previous else {}

    result = VideoResult(
        video=info, encoder_key=spec.key, preset=preset,
        metric="ssim" if backend == "none" else "vmaf",
        model=None if backend == "none" else metric_geometry(info.width, info.height, s)[2],
        windows=previous.windows if previous else [], points=[],
        decision=Decision(None, "failed", "low",
                          ["The analysis was interrupted before it finished."]),
        recommended_cmd=None, est_full_bytes=None, fingerprint=key,
        settings={**{name: getattr(s, name) for name in _RESULT_SETTINGS}, "backend": backend,
                  "source_mtime_ns": info.path.stat().st_mtime_ns,
                  **({"verify_seconds": s.verify_seconds} if s.verify else {})})
    references = refs or References(info, spec, s, run=run)
    clips: list[RefClip] = []
    # Clips dropped in an earlier run are still missing from its points.
    clip_warnings = [w for w in previous.decision.warnings
                     if "test clips could be extracted" in w] if previous else []
    result.decision.warnings += clip_warnings
    measured = 0

    def save():
        # Saved points not yet replayed must survive another interruption.
        done = {p.c for p in result.points}
        pending = [p for c, p in cache.items() if c not in done]
        saved[key] = dataclasses.replace(result, points=result.points + pending)
        save_results(list(saved.values()), s.results_path)

    def prepare():
        """Extract the test clips and check that the metric measures correctly here."""
        nonlocal clips, clip_warnings
        if clips:
            return
        clips, new_warnings = references.get(result.windows or None)
        if new_warnings:
            clip_warnings = new_warnings
            result.decision.warnings += new_warnings
        result.windows = [ref.window for ref in clips]
        problems = preflight(clips[0], info, s, clips[0].path.parent, backend, run=run)
        if problems:
            raise _Abort(problems)

    def evaluate(c: int) -> SweepPoint:
        nonlocal measured
        if c in cache:
            result.points.append(cache[c])
            return cache[c]
        prepare()
        point = evaluate_point(spec, preset, c_to_q(spec, c), clips, info, s, references.folder,
                               backend, check_alignment=measured == 0, run=run)
        measured += 1
        result.points.append(point)
        save()
        if on_point:
            on_point(point)
        return point

    def sample(c: int) -> SweepPoint:
        return next((p for p in result.points if p.c == c), None) or evaluate(c)

    def verify(decision: Decision) -> Decision:
        """Encode a longer stretch at the chosen value; step toward quality while it fails."""
        if (previous and previous.verified_mean is not None and not measured
                and previous.settings.get("verify_seconds") == s.verify_seconds):
            # Nothing new was measured, so the earlier verification still stands.
            if previous.decision.optimal_q is not None:
                sample(q_to_c(spec, previous.decision.optimal_q))
            result.verified = previous.verified
            result.verified_mean, result.verified_p5 = previous.verified_mean, previous.verified_p5
            return previous.decision

        prepare()
        length = min(info.duration, s.verify_seconds)
        longer = dataclasses.replace(
            s, timeout_scale=s.timeout_scale * max(1.0, length / s.clip_duration))
        stretch, problem = references.stretch(length, longer)
        c = q_to_c(spec, decision.optimal_q)
        failed: list[str] = []
        while stretch is not None:
            q = c_to_q(spec, c)
            on_status(f"    verifying {spec.q_label} {q} on {length:.0f} s of the video...")
            point = evaluate_point(spec, preset, q, [stretch], info, longer, references.folder,
                                   backend, check_alignment=True, run=run)
            if not point.valid:
                problem = point.invalid_reason.removeprefix("clip 1: ")
                break
            result.verified_mean, result.verified_p5 = point.mean, point.worst_p5
            on_status(f"      mean {point.mean:.2f}, p5 {point.worst_p5:.2f}: "
                      f"{'pass' if point.passed else 'fail'}")
            if point.passed:
                tested = sample(c)
                if not tested.valid:
                    problem = tested.invalid_reason
                    break
                final = decide(result.points, spec, info, s, verified_q=q)
                final.warnings += clip_warnings
                result.verified = final.optimal_q is not None
                if failed:
                    final.warnings.append(
                        f"Adjusted after verification: {spec.q_label} {', '.join(failed)} did not "
                        f"reach the target on the longer stretch, {spec.q_label} {q} did.")
                return final
            failed.append(str(q))
            if len(failed) > _MAX_STEPS or c == c_bounds(spec)[0]:
                break
            c -= 1
            # Some encoders (Apple VideoToolbox) give the same file for neighbouring values.
            # A copy of a failed encode fails again, so step past copies on the test clips.
            while c > c_bounds(spec)[0] and _same_encode(sample(c), sample(c + 1)):
                c -= 1

        if not failed:
            decision.warnings.append(f"Verification could not be completed: {problem} The result "
                                     "comes from the test clips only.")
            return decision
        why = f" The next check could not be completed: {problem}" if problem else ""
        return Decision(None, "failed", "low", decision.warnings + [
            f"The longer verification encode did not reach the target at {spec.q_label} "
            f"{', '.join(failed)}, so there is no recommendation.{why}"])

    def save_sample():
        """Reuse the files of an unchanged earlier result; otherwise write them."""
        folder = s.report_path.resolve().parent
        names = _own_grain_names(previous.settings.get("grain_files")) if previous else None
        if (names and previous.decision.optimal_q == result.decision.optimal_q and not measured
                and all((folder / name).is_file() for name in names)):
            result.settings["grain_files"] = names
            return
        prepare()
        problem = _save_grain_sample(result, spec, clips, names, s, run)
        if problem:
            result.decision.warnings.append(problem)

    try:
        find_optimum(*c_bounds(spec), evaluate)
        decision = decide(result.points, spec, info, s)
        decision.warnings += clip_warnings
        if s.verify and decision.optimal_q is not None:
            decision = verify(decision)
        result.decision = decision
        if s.film_grain and spec.grain_args and decision.optimal_q is not None:
            save_sample()
    except _Abort as abort:
        result.decision = Decision(None, "failed", "low", abort.problems)
        if previous is None:                  # never overwrite points saved earlier
            save()
        return result
    finally:
        if refs is None:
            references.close()
    save()
    return result
