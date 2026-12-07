"""Known-answer checks on this machine, with its own ffmpeg, vmaf and encoders."""
import json
import platform
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from . import __version__, encoders
from .clips import count_frames, extract_reference
from .config import Settings, timeouts
from .encoders.base import build_encode_cmd, c_bounds, c_to_q
from .encoders.detect import usable_encoders
from .ffmpeg import run_cmd, vmaf_backend
from .integrity import alignment_offset, preflight
from .metrics import build_filter_graph, measure, metric_geometry
from .models import ClipWindow, EncodedClip
from .probe import probe_video

_PICTURE = "testsrc2=size={size}:rate=30:duration={seconds},noise=alls=12:allf=t"
_PIX_NAMES = {"p010le": "yuv420p10le", "nv12": "yuv420p"}   # how a decoder reports them


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def _tool(cmd, cwd=None, timeout=600):
    result = run_cmd(cmd, timeout=timeout, cwd=cwd)
    if result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        raise RuntimeError(lines[-1] if lines else f"{cmd[0]} failed")
    return result


def _make(path: Path, size: str, seconds: int, *options) -> Path:
    _tool(["ffmpeg", "-y", "-f", "lavfi", "-i", _PICTURE.format(size=size, seconds=seconds),
           *options, "-c:v", "ffv1", str(path)])
    return path


class _Bench:
    """One reference clip and the means to score files against it."""

    def __init__(self, source: Path, folder: Path, s: Settings, backend: str, measure_fn):
        folder.mkdir()
        self.folder, self.s, self.backend, self.measure_fn = folder, s, backend, measure_fn
        self.info = probe_video(source)
        window = ClipWindow(0, 0.0, self.info.duration, "even", 0)
        self.ref = extract_reference(self.info, window, folder, s)
        if self.ref is None:
            raise RuntimeError("the reference clip could not be extracted")

    def clip(self, path: Path) -> EncodedClip:
        return EncodedClip(path, path.stat().st_size, self.ref.duration, count_frames(path), 1.0)

    def x264(self, name: str, crf: int, *options) -> EncodedClip:
        out = self.folder / name
        _tool(["ffmpeg", "-y", "-i", str(self.ref.path), *options, "-c:v", "libx264",
               "-preset", "veryfast", "-crf", str(crf), "-fps_mode", "passthrough", str(out)])
        return self.clip(out)

    def score(self, encoded: EncodedClip):
        got = self.measure_fn(self.ref, encoded, self.info, self.s, self.folder, self.backend)
        if got is None:
            raise RuntimeError("the clip could not be measured")
        return got


def _identity(bench):
    problems = preflight(bench.ref, bench.info, bench.s, bench.folder, bench.backend)
    shutil.copy(bench.ref.path, bench.folder / "same.mkv")
    got = bench.score(bench.clip(bench.folder / "same.mkv"))
    ok = not problems and got.mean >= 97 and got.metric == "vmaf"
    return ok, " ".join(problems) or f"{got.metric} {got.mean:.2f}, PSNR {got.psnr}"


def _ladder(bench):
    scores = [bench.score(bench.x264(f"crf{crf}.mkv", crf)).mean for crf in (12, 24, 36, 48)]
    ordered = all(a > b for a, b in zip(scores, scores[1:]))
    return ordered and scores[-1] < scores[0] - 15, ", ".join(f"{v:.2f}" for v in scores)


def _shift(bench):
    aligned = bench.score(bench.x264("aligned.mkv", 20)).mean
    moved = bench.x264("moved.mkv", 20, "-vf",
                       f"tpad=start=1:start_mode=clone,trim=end_frame={bench.ref.frames}")
    offset = alignment_offset(bench.ref, moved, bench.folder)
    dropped = aligned - bench.score(moved).mean
    return offset == 1 and dropped > 3, f"detected offset {offset}, score fell {dropped:.2f}"


def _unrelated(bench):
    other = bench.folder / "other.mkv"
    _tool(["ffmpeg", "-y", "-f", "lavfi", "-i", "mandelbrot=size=1280x720:rate=30",
           "-frames:v", str(bench.ref.frames), "-pix_fmt", "yuv420p", "-c:v", "ffv1", str(other)])
    got = bench.score(bench.clip(other)).mean
    return got < 40, f"score {got:.2f} (must be below 40)"


def _psnr(bench):
    encoded = bench.x264("psnr.mkv", 30)
    from_vmaf = bench.score(encoded).psnr
    width, height, _ = metric_geometry(bench.info.width, bench.info.height, bench.s)
    graph = (build_filter_graph(width, height, bench.ref.pix_fmt)
             + ";[dist][ref]psnr=stats_file=psnr.log")
    _tool(["ffmpeg", "-i", "psnr.mkv", "-i", "ref.mkv", "-lavfi", graph, "-f", "null", "-"],
          cwd=bench.folder)
    values = [float(v) for v in re.findall(r"psnr_y:([0-9.]+)",
                                           (bench.folder / "psnr.log").read_text())]
    independent = sum(values) / len(values)
    if from_vmaf is None:
        return False, "VMAF gave no PSNR value"
    return abs(from_vmaf - independent) < 0.2, f"{from_vmaf:.3f} dB against {independent:.3f} dB"


def _encode(bench, spec, c: int, name: str) -> EncodedClip:
    out = bench.folder / name
    preset = spec.presets[-1] if spec.presets else None        # fastest: behaviour, not speed
    limit = timeouts(bench.info.width, bench.info.height, bench.s)["encode_sw"]
    _tool(build_encode_cmd(spec, bench.ref.path, out, c_to_q(spec, c), preset, bench.info),
          timeout=limit)
    return bench.clip(out)


def _encoder_checks(spec, bench8, bench10):
    low, high = c_bounds(spec)
    made = {}

    def ends():
        if not made:
            made["best"] = _encode(bench8, spec, low, f"{spec.key}_best.mkv")
            made["worst"] = _encode(bench8, spec, high, f"{spec.key}_worst.mkv")
        return made["best"], made["worst"]

    def size():
        best, worst = ends()
        return (best.size_bytes >= 1.5 * worst.size_bytes,
                f"{best.size_bytes} bytes against {worst.size_bytes}")

    def quality():
        best, worst = (bench8.score(encoded).mean for encoded in ends())
        return best >= worst + 3, f"{best:.2f} against {worst:.2f}"

    def output(bench, pix_fmt):
        def check():
            encoded = _encode(bench, spec, (low + high) // 2, f"{spec.key}_format.mkv")
            made_info = probe_video(encoded.path)
            expected = _PIX_NAMES.get(pix_fmt, pix_fmt)
            ok = (made_info.codec == spec.codec and made_info.pix_fmt == expected
                  and encoded.frames == bench.ref.frames)
            return ok, (f"{made_info.codec} {made_info.pix_fmt}, "
                        f"{encoded.frames}/{bench.ref.frames} frames")
        return check

    checks = [(f"E1 {spec.key} size follows quality", size),
              (f"E2 {spec.key} score follows quality", quality),
              (f"E3 {spec.key} 8-bit output", output(bench8, spec.pix_fmt_8))]
    if spec.pix_fmt_10:
        checks.append((f"E3 {spec.key} 10-bit output", output(bench10, spec.pix_fmt_10)))
    return checks


def _attempt(name, check) -> Check:
    try:
        passed, detail = check()
    except Exception as error:              # a self-test reports problems, it never crashes
        return Check(name, False, str(error) or type(error).__name__)
    return Check(name, passed, detail)


def run_checks(s: Settings, backend: str, folder: Path, measure_fn=measure,
               specs=None) -> list[Check]:
    if specs is None:
        usable = {status.key for status in usable_encoders(folder, s) if status.usable}
        specs = [spec for spec in encoders.all_specs() if spec.key in usable]
    main = _Bench(_make(folder / "clip.mkv", "1280x720", 4, "-pix_fmt", "yuv420p"),
                  folder / "main", s, backend, measure_fn)
    short8 = _Bench(_make(folder / "short8.mkv", "640x360", 2, "-pix_fmt", "yuv420p"),
                    folder / "enc8", s, backend, measure_fn)
    short10 = _Bench(_make(folder / "short10.mkv", "640x360", 2, "-pix_fmt", "yuv420p10le"),
                     folder / "enc10", s, backend, measure_fn)

    planned = [("KA1 identity", lambda: _identity(main)),
               ("KA3 quality ladder", lambda: _ladder(main)),
               ("KA4 one-frame shift", lambda: _shift(main)),
               ("KA7 unrelated clip", lambda: _unrelated(main)),
               ("KA11 PSNR cross-check", lambda: _psnr(main))]
    for spec in specs:
        planned += _encoder_checks(spec, short8, short10)
    return [_attempt(name, check) for name, check in planned]


def _without_paths(text: str) -> str:
    """Testers send this file back, so local folder names are removed."""
    for folder in (tempfile.gettempdir(), str(Path.home())):
        text = text.replace(str(Path(folder).resolve()), "<folder>").replace(folder, "<folder>")
    return text


def self_test(s: Settings, json_path: Path | None) -> int:
    """Print the table; 0 only when every check passed."""
    backend = vmaf_backend()
    version = run_cmd(["ffmpeg", "-version"], timeout=30).stdout.split("\n")[0]
    model = metric_geometry(1280, 720, s)[2] if backend != "none" else "none"
    print(f"vqa {__version__}\n{version}\nVMAF backend: {backend}, model: {model}\n", flush=True)

    with tempfile.TemporaryDirectory(prefix="vqa_selftest_") as temporary:
        folder = Path(temporary).resolve()
        statuses = usable_encoders(folder, s)
        checks = run_checks(s, backend, folder)
    for check in checks:
        check.detail = _without_paths(check.detail)
        print(f"  {'ok  ' if check.passed else 'FAIL'}  {check.name:<34} {check.detail}")
    for status in statuses:
        if status.reason:
            status.reason = _without_paths(status.reason)
        if not status.usable:
            print(f"  --    {status.key} not tested: {status.reason}")
    passed = bool(checks) and all(check.passed for check in checks)
    print(f"\n{'All checks passed.' if passed else 'Some checks FAILED.'}")

    if json_path:
        data = {"vqa": __version__, "ffmpeg": version, "backend": backend, "model": model,
                "system": f"{platform.system()} {platform.machine()}", "passed": passed,
                "checks": [asdict(check) for check in checks],
                "encoders": [asdict(status) for status in statuses]}
        json_path.write_text(json.dumps(data, indent=1))
        print(f"Saved to {json_path}")
    return 0 if passed else 1
