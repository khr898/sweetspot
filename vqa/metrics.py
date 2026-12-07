"""Score an encoded clip against its reference."""
import json
import math
import os
import re
import shutil
import statistics
from pathlib import Path

from .config import Settings, timeouts
from .ffmpeg import run_cmd, spawn, wait_ok
from .models import ClipScore, EncodedClip, RefClip, VideoInfo

_Y4M = ("ref.y4m", "dist.y4m")


def metric_geometry(width: int, height: int, s: Settings) -> tuple[int, int, str]:
    """(width, height, model) to measure at, keeping aspect ratio and orientation."""
    small = max(width, height) <= 1920 and min(width, height) <= 1080
    if small or s.upscaled_source:
        box_long, box_short, model = 1920, 1080, "vmaf_v0.6.1"
    else:
        box_long, box_short, model = 3840, 2160, "vmaf_4k_v0.6.1"
    box_w, box_h = (box_long, box_short) if width >= height else (box_short, box_long)
    scale = min(box_w / width, box_h / height)
    out_w, out_h = (round(side * scale) // 2 * 2 for side in (width, height))
    return out_w, out_h, model


def metric_format(ref_pix_fmt: str, s: Settings) -> str:
    """Compare at the deeper of the two sides, or a gain from 10-bit output would be hidden."""
    return "yuv420p10le" if s.bit_depth == "10" else ref_pix_fmt


def build_filter_graph(out_w: int, out_h: int, pix_fmt: str) -> str:
    """Identical scaling for input 0 (encode) and input 1 (reference)."""
    chain = f"setpts=PTS-STARTPTS,scale={out_w}:{out_h}:flags=bicubic,format={pix_fmt}"
    return f"[0:v]{chain}[dist];[1:v]{chain}[ref]"


def _score(metric: str, values: list[float], psnr: float | None, ssim: float | None) -> ClipScore:
    ordered = sorted(values)
    count = len(ordered)
    return ClipScore(
        metric=metric,
        mean=statistics.fmean(ordered),
        p1=ordered[math.floor(0.01 * (count - 1))],
        p5=ordered[math.floor(0.05 * (count - 1))],
        minimum=ordered[0],
        harmonic_mean=count / sum(1 / (v + 1) for v in ordered) - 1,
        psnr=psnr,
        ssim=ssim,
        frames=count,
    )


def parse_vmaf_log(path: Path) -> ClipScore:
    """Read the JSON written by either VMAF backend. ValueError if it is incomplete."""
    try:
        frames = json.loads(path.read_text())["frames"]
        per_frame = [frame["metrics"] for frame in frames]
        values = [float(metrics["vmaf"]) for metrics in per_frame]
        if not values:
            raise ValueError("no frames")

        def mean_of(name):
            found = [float(m[name]) for m in per_frame if name in m]
            return statistics.fmean(found) if found else None

        return _score("vmaf", values, mean_of("psnr_y"), mean_of("float_ssim"))
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"unusable VMAF log {path.name}: {error}") from error


def _parse_ssim_log(path: Path) -> ClipScore:
    try:
        values = [float(v) for v in re.findall(r"All:([0-9.]+)", path.read_text())]
    except OSError as error:
        raise ValueError("no SSIM log") from error
    if not values:
        raise ValueError("empty SSIM log")
    return _score("ssim", [v * 100 for v in values], None, statistics.fmean(values))


def _feed(source: str, target: str, chain: str) -> list[str]:
    """ffmpeg command that writes one side of the comparison as Y4M."""
    return ["ffmpeg", "-y", "-v", "error", "-i", source, "-vf", chain,
            "-fps_mode", "passthrough", "-strict", "-1", "-f", "yuv4mpegpipe", target]


def _run_vmaf_tool(ref: RefClip, pix_fmt: str, ref_name: str, enc_name: str,
                   size: tuple[int, int], model: str, threads: int, timeout: int, workdir: Path,
                   run, spawn_writer) -> bool:
    """Drive the standalone `vmaf` tool, through named pipes where the system has them."""
    width, height = size
    chain = (f"setpts=PTS-STARTPTS,scale={width}:{height}:flags=bicubic,format={pix_fmt}")
    feeds = [_feed(ref_name, _Y4M[0], chain), _feed(enc_name, _Y4M[1], chain)]
    vmaf = ["vmaf", "-r", _Y4M[0], "-d", _Y4M[1], "--model", f"version={model}",
            "--feature", "psnr", "--feature", "float_ssim", "--threads", str(threads),
            "--json", "-o", "vmaf.json", "-q"]
    try:
        for name in _Y4M:
            os.mkfifo(workdir / name)
    except (AttributeError, OSError):          # Windows, or a disk without pipe support
        for name in _Y4M:
            (workdir / name).unlink(missing_ok=True)
        bytes_per_pixel = 1.5 * (2 if pix_fmt.endswith("10le") else 1)
        if shutil.disk_usage(workdir).free < 2 * ref.frames * width * height * bytes_per_pixel:
            return False
        for feed in feeds:
            written = run(feed, timeout=timeout, cwd=workdir)
            if written.returncode != 0:
                return False
        return run(vmaf, timeout=timeout, cwd=workdir).returncode == 0

    writers = [spawn_writer(feed, cwd=workdir) for feed in feeds]
    try:
        if run(vmaf, timeout=timeout, cwd=workdir).returncode != 0:
            return False
        return all(wait_ok(writer, 30) for writer in writers)
    finally:
        for writer in writers:
            if writer.poll() is None:
                writer.kill()
                writer.wait()


def measure(ref: RefClip, enc: EncodedClip, info: VideoInfo, s: Settings, workdir: Path,
            backend: str, run=run_cmd, spawn_writer=spawn) -> ClipScore | None:
    """Score one encoded clip against its reference. None means "no valid reading"."""
    if enc.frames != ref.frames:
        return None                      # never compare clips of different length
    out_w, out_h, model = metric_geometry(info.width, info.height, s)
    pix_fmt = metric_format(ref.pix_fmt, s)
    threads = s.threads or os.cpu_count() or 1
    timeout = timeouts(info.width, info.height, s)["metric"]
    # Bare relative names: no user text ever reaches a filter string.
    ref_name, enc_name = (os.path.relpath(path, workdir) for path in (ref.path, enc.path))
    scratch = [workdir / name for name in ("vmaf.json", "ssim.log", *_Y4M)]

    def clean():
        for path in scratch:
            path.unlink(missing_ok=True)

    clean()                              # a leftover log must never be read as this result
    try:
        if backend == "cli":
            ok = _run_vmaf_tool(ref, pix_fmt, ref_name, enc_name, (out_w, out_h), model, threads, timeout,
                                workdir, run, spawn_writer)
        else:
            graph = build_filter_graph(out_w, out_h, pix_fmt)
            if backend == "ffmpeg":
                graph += (f";[dist][ref]libvmaf=model=version={model}"
                          ":feature=name=psnr|name=float_ssim:log_fmt=json:log_path=vmaf.json"
                          f":n_threads={threads}")
            else:
                graph += ";[dist][ref]ssim=stats_file=ssim.log"
            result = run(["ffmpeg", "-i", enc_name, "-i", ref_name, "-lavfi", graph,
                          "-f", "null", "-"], timeout=timeout, cwd=workdir)
            ok = result.returncode == 0 and not result.timed_out
        if not ok:
            return None
        score = (_parse_ssim_log(workdir / "ssim.log") if backend == "none"
                 else parse_vmaf_log(workdir / "vmaf.json"))
    except ValueError:
        return None
    finally:
        clean()
    return score if score.frames == ref.frames else None
