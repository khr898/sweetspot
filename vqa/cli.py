"""Command line and interactive menu. Prompts appear only for what the flags leave open."""
import argparse
import contextlib
import importlib.util
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from . import __version__, encoders
from .clips import check_disk
from .config import Settings
from .encoders.base import offers_10bit
from .encoders.detect import check_encoder
from .estimate import estimate_full_bytes, recommended_command
from .ffmpeg import keep_awake, tool, vmaf_backend
from .pipeline import References, analyse_video, load_results, save_results
from .probe import probe_video

_VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".mts", ".m2ts",
                   ".mxf", ".flv", ".wmv", ".mpg", ".mpeg"}
_TARGETS = ((93.0, "good; small differences may be visible"),
            (95.0, "visually lossless (recommended)"),
            (97.0, "very high quality"),
            (99.0, "near-identical, large files"))
_DEFAULT_ENCODERS = ("x265", "x264", "svtav1")


class UsageError(Exception):
    """The request or the machine does not allow the run; exit code 2."""


def _say(text: str = "") -> None:
    print(text, flush=True)


def _number(low: float, high: float, kind=float):
    def parse(text: str):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{text} is outside {low:g} to {high:g}")
        return value
    return parse


def _preset_pair(text: str) -> tuple[str, str]:
    key, separator, value = text.partition("=")
    if not (separator and key and value):
        raise argparse.ArgumentTypeError("write it as ENCODER=VALUE, for example x265=medium")
    return key, value


def _preset_list(text: str) -> tuple[str, list[str]]:
    key, value = _preset_pair(text)
    return key, list(dict.fromkeys(part for part in value.split(",") if part))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vqa", description="Find the smallest encode that is still visually lossless.")
    p.add_argument("paths", nargs="*", help="video files or folders (default: current folder)")
    p.add_argument("--encoder", action="append", metavar="KEY", help="may be repeated")
    p.add_argument("--preset", action="append", type=_preset_pair, metavar="KEY=VALUE")
    p.add_argument("--compare-presets", action="append", type=_preset_list, metavar="KEY=A,B,C",
                   help="analyse several presets of one encoder and recommend one")
    p.add_argument("--target", type=_number(1, 100), help="VMAF to reach, for example 95")
    p.add_argument("--low-margin", type=_number(0, 100),
                   help="how far the worst frames may fall below the target (default 6)")
    p.add_argument("--clips", type=_number(1, 100, int), metavar="N")
    p.add_argument("--clip-duration", type=_number(1, 600), metavar="S")
    p.add_argument("--upscaled-source", action="store_true",
                   help="measure at 1080p (its benefit for upscaled video is not yet proven)")
    p.add_argument("--bit-depth", choices=("source", "10"),
                   help="10 encodes 8-bit video as 10-bit with HEVC and AV1 (default: source)")
    p.add_argument("--film-grain", type=_number(0, 50, int), metavar="N",
                   help="AV1 film-grain synthesis level (svtav1, aom); results are low confidence")
    p.add_argument("--workdir", type=Path, help="folder for temporary clips")
    p.add_argument("--results", type=Path, help="results file (default vqa_results.json)")
    p.add_argument("--report", type=Path, help="HTML report (default video_quality_report.html)")
    p.add_argument("--no-resume", action="store_true", help="ignore saved results")
    p.add_argument("--timeout-scale", type=_number(0.01, 1000), metavar="X")
    p.add_argument("--threads", type=_number(0, 1024, int), metavar="N")
    p.add_argument("--list-encoders", action="store_true", help="what is usable on this machine")
    p.add_argument("--report-only", action="store_true",
                   help="rebuild the HTML report from the results file")
    p.add_argument("--self-test", action="store_true",
                   help="known-answer checks on this machine's tools and encoders")
    p.add_argument("--json", type=Path, metavar="FILE", help="with --self-test: save the results")
    p.add_argument("--yes", action="store_true", help="no questions; use the defaults")
    p.add_argument("--no-verify", action="store_true", help="skip the verification encode")
    p.add_argument("--verify-seconds", type=_number(1, 1e9), metavar="S")
    p.add_argument("--version", action="version", version=f"vqa {__version__}")
    return p


def settings_from(args: argparse.Namespace) -> Settings:
    chosen = {
        "target_vmaf": args.target, "low_margin": args.low_margin, "num_clips": args.clips,
        "clip_duration": args.clip_duration, "results_path": args.results,
        "report_path": args.report, "timeout_scale": args.timeout_scale,
        "threads": args.threads, "verify_seconds": args.verify_seconds,
        "bit_depth": args.bit_depth, "film_grain": args.film_grain,
        "workdir": args.workdir.resolve() if args.workdir else None,
    }
    return Settings(upscaled_source=args.upscaled_source, resume=not args.no_resume,
                    verify=not args.no_verify,
                    **{name: value for name, value in chosen.items() if value is not None})


def discover(paths: list[str]) -> list[Path]:
    """Absolute paths, so a name containing ':' is never read as a protocol."""
    found = []
    for text in paths or ["."]:
        path = Path(text).resolve()
        if path.is_dir():
            found += sorted(p for p in path.iterdir()
                            if p.is_file() and p.suffix.lower() in _VIDEO_SUFFIXES)
        elif path.is_file():
            found.append(path)
        else:
            raise UsageError(f"{text} does not exist.")
    return found


def _check_dependencies() -> None:
    missing = [name for name in ("rich", "questionary", "plotly")
               if importlib.util.find_spec(name) is None]
    if missing:
        raise UsageError(f"Missing Python packages: {', '.join(missing)}. Install them with:\n"
                         f"  {sys.executable} -m pip install {' '.join(missing)}")


def _ask(question):
    answer = question.ask()
    if answer is None:                     # Ctrl-C or Esc inside a prompt
        raise KeyboardInterrupt
    return answer


def _statuses(specs, s: Settings) -> dict:
    with tempfile.TemporaryDirectory(prefix="vqa_detect_") as folder:
        return {spec.key: check_encoder(spec, Path(folder), s) for spec in specs}


def _list_encoders(s: Settings) -> None:
    for key, status in _statuses(encoders.all_specs(), s).items():
        state = "usable" if status.usable else f"not usable: {status.reason}"
        _say(f"  {key:<11} {encoders.get(key).label:<28} {state}")


def _spec_for(key: str):
    if key not in encoders.REGISTRY:
        raise UsageError(f"Unknown encoder {key!r}. Known: {', '.join(encoders.REGISTRY)}.")
    return encoders.get(key)


def _grain_keys() -> str:
    return ", ".join(spec.key for spec in encoders.all_specs() if spec.grain_args)


def _choose_encoders(wanted: list[str] | None, s: Settings, interactive: bool) -> list:
    if wanted:
        specs = [_spec_for(key) for key in dict.fromkeys(wanted)]
        for spec in specs:
            if s.film_grain and not spec.grain_args:
                raise UsageError(f"{spec.key} has no film-grain synthesis. --film-grain works "
                                 f"with: {_grain_keys()}.")
        for key, status in _statuses(specs, s).items():
            if not status.usable:
                raise UsageError(f"{key} cannot be used here: {status.reason}.")
        return specs

    _say("Checking which encoders work on this machine...")
    statuses = _statuses(encoders.all_specs(), s)
    usable = [spec for spec in encoders.all_specs() if statuses[spec.key].usable]
    if s.film_grain:
        usable = [spec for spec in usable if spec.grain_args]
        if not usable:
            raise UsageError(f"--film-grain needs one of {_grain_keys()}, and none works here.")
    if not usable:
        raise UsageError("No usable encoder was found. Run with --list-encoders for reasons.")
    if not interactive:
        keys = [spec.key for spec in usable]
        default = next((key for key in _DEFAULT_ENCODERS if key in keys), keys[0])
        _say(f"No --encoder given; using {default}.")
        return [encoders.get(default)]

    import questionary
    choices, family = [], None
    for spec in usable:
        if spec.family != family:
            family = spec.family
            choices.append(questionary.Separator(f"-- {family} --"))
        choices.append(questionary.Choice(spec.label, value=spec.key))
    for spec in encoders.all_specs():
        if not statuses[spec.key].usable:
            _say(f"  not available: {spec.label} ({statuses[spec.key].reason})")
    keys = _ask(questionary.checkbox("Encoders to analyse:", choices=choices))
    if not keys:
        raise UsageError("No encoder selected.")
    return [encoders.get(key) for key in keys]


def _choose_presets(specs, given: list | None, compare: dict, interactive: bool) -> dict:
    """The presets to analyse for each encoder: one, or several when comparing."""
    explicit = dict(given or [])
    both = sorted(set(explicit) & set(compare))
    if both:
        raise UsageError(f"{both[0]} has both --preset and --compare-presets; use one of them.")
    for key, values in [*((k, [v]) for k, v in explicit.items()), *compare.items()]:
        spec = _spec_for(key)
        for value in values:
            if value not in spec.presets:
                raise UsageError(
                    f"{key} has no preset {value!r}. Choose from: "
                    f"{', '.join(spec.presets) or 'none (this encoder has no presets)'}.")
        if key in compare and len(values) < 2:
            raise UsageError(f"--compare-presets {key} needs at least two different presets.")
    presets = {spec.key: [spec.default_preset] for spec in specs}
    presets.update({key: [value] for key, value in explicit.items()})
    presets.update(compare)
    if interactive:
        import questionary
        for spec in specs:
            if spec.presets and spec.key not in explicit and spec.key not in compare:
                presets[spec.key] = [_ask(questionary.select(
                    f"{spec.label} preset (listed slowest first):", choices=list(spec.presets),
                    default=spec.default_preset))]
    return presets


def _ask_quality_settings(args, s: Settings, specs) -> None:
    import questionary
    if args.target is None:
        choices = [questionary.Choice(f"VMAF {score:.0f}: {text}", value=score)
                   for score, text in _TARGETS]
        s.target_vmaf = _ask(questionary.select("Quality target:", choices=choices,
                                                default=choices[1]))
    if not args.upscaled_source:
        choices = [
            questionary.Choice("Native: measure at the source resolution", value=False),
            questionary.Choice("Upscaled: measure at 1080p (benefit not yet proven)", value=True),
        ]
        s.upscaled_source = _ask(questionary.select("Source type:", choices=choices,
                                                    default=choices[0]))
    if args.bit_depth is None and any(offers_10bit(spec) for spec in specs):
        choices = [
            questionary.Choice("Same as the source", value="source"),
            questionary.Choice("10-bit with HEVC and AV1 (needs a modern player)", value="10"),
        ]
        s.bit_depth = _ask(questionary.select("Bit depth:", choices=choices, default=choices[0]))


def _confirm(question: str, args, interactive: bool) -> None:
    """--yes accepts; without a terminal and without --yes the run stops."""
    if args.yes:
        return
    if not interactive:
        raise UsageError("Run again with --yes to continue anyway.")
    import questionary
    if not _ask(questionary.confirm(question, default=False)):
        raise UsageError("Stopped.")


def _describe(info) -> str:
    extra = " HDR" if info.is_hdr else ""
    return (f"{info.path.name}  {info.width}x{info.height}  {info.duration:.0f} s  "
            f"{info.video_bitrate_kbps:.0f} kbps  {info.codec}{extra}")


def _complete(result, s: Settings):
    """Add the size estimate and command, and keep them in the results file."""
    result.est_full_bytes = estimate_full_bytes(result)
    result.recommended_cmd = recommended_command(result)
    saved = load_results(s.results_path)
    kept = saved.get(result.fingerprint)
    # A rerun that could not measure must not erase readings an earlier run saved.
    lost = (result.decision.status == "failed" and kept is not None
            and len(kept.points) > len(result.points))
    if not lost:
        saved[result.fingerprint] = result
        save_results(list(saved.values()), s.results_path)
    return result


def _is_stale(result) -> bool:
    """The file measured is no longer there as it was."""
    try:
        stat = result.video.path.stat()
    except OSError:
        return True
    measured = result.settings.get("source_mtime_ns")
    return stat.st_size != result.video.size_bytes or measured not in (None, stat.st_mtime_ns)


def _write_report(s: Settings) -> bool:
    """Everything in the results file; dated by that file, so a rebuild is identical."""
    from .report import build_report
    try:
        saved = load_results(s.results_path)
    except ValueError as error:
        raise UsageError(str(error)) from error
    if not saved:
        return False
    written = datetime.fromtimestamp(s.results_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    stale = {key for key, result in saved.items() if _is_stale(result)}
    s.report_path.write_text(build_report(list(saved.values()), written, stale), encoding="utf-8")
    _say(f"\nReport: {s.report_path.resolve()}")
    return True


def _run(args: argparse.Namespace) -> int:
    _check_dependencies()
    from .terminal import point_line, print_summary
    s = settings_from(args)
    if args.report_only:
        if not _write_report(s):
            raise UsageError(f"There are no saved results in {s.results_path}.")
        return 0
    for name in ("ffmpeg", "ffprobe"):
        if tool(name) is None:
            raise UsageError(f"{name} was not found. Install ffmpeg and put it on your PATH.")
    if args.list_encoders:
        _list_encoders(s)
        return 0
    if args.self_test:
        from . import selftest
        return selftest.self_test(s, args.json)

    try:
        load_results(s.results_path)      # fail now, not after hours of encoding
    except ValueError as error:
        raise UsageError(str(error)) from error

    videos = []
    for path in discover(args.paths):
        info = probe_video(path)
        if info is None:
            _say(f"Skipping {path.name}: no readable video stream.")
        else:
            videos.append(info)
    if not videos:
        raise UsageError("No readable video files were found.")

    interactive = sys.stdin.isatty() and not args.yes
    _say(f"{len(videos)} video(s):")
    for info in videos:
        _say(f"  {_describe(info)}")
    if interactive:
        import questionary
        if not _ask(questionary.confirm(f"Analyse {len(videos)} video(s)?", default=True)):
            raise UsageError("Stopped.")

    compare = dict(args.compare_presets or [])
    specs = _choose_encoders([*(args.encoder or []), *compare] or None, s, interactive)
    presets = _choose_presets(specs, args.preset, compare, interactive)
    if interactive:
        _ask_quality_settings(args, s, specs)

    backend = vmaf_backend()
    _say(f"VMAF backend: {backend}")
    if backend == "none":
        _say("\033[31mVMAF is not available; results use SSIM and are LOW confidence.\033[0m\n"
             "Install the vmaf tool (macOS: brew install libvmaf) or an ffmpeg built with libvmaf.")
        _confirm("Continue with SSIM?", args, interactive)
    if s.workdir:
        s.workdir.mkdir(parents=True, exist_ok=True)
    for info in videos:
        problem = check_disk(s.workdir or Path(tempfile.gettempdir()), info, s)
        if problem:
            _say(problem)
            _confirm("Continue anyway?", args, interactive)
            break

    results = []
    try:
        with keep_awake():
            for info in videos:
                for spec in specs:
                    wanted = presets[spec.key]
                    with contextlib.closing(References(info, spec, s)) as refs:
                        for preset in wanted:
                            which = f", preset {preset}" if len(wanted) > 1 else ""
                            _say(f"\n{info.path.name}: {spec.label}{which}")
                            result = analyse_video(
                                info, spec, preset, s, backend,
                                on_point=lambda point: _say(point_line(point)), refs=refs,
                                on_status=_say)
                            results.append(_complete(result, s))
    except KeyboardInterrupt:
        _say(f"\nInterrupted. Finished readings are saved in {s.results_path.resolve()}; "
             "run the same command again to continue.")
        return 130
    finally:
        if results:
            print_summary(results)
            _write_report(s)
    return 0 if any(r.decision.optimal_q is not None for r in results) else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except UsageError as error:
        _say(str(error))
        return 2
    except KeyboardInterrupt:
        _say("Stopped.")
        return 130
