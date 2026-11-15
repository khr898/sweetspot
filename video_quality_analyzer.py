#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          Video Encode Quality Analyzer  ·  v1.1                            ║
║  Finds the optimal Q (VideoToolbox) or CRF (SVT-AV1) for visually         ║
║  lossless output at minimum file size.                                     ║
║                                                                             ║
║  v1.1 – Hybrid 2-phase metric strategy:                                   ║
║    • VMAF probe  →  3 quick samples to locate crossover Q                 ║
║    • Fine sweep   →  VMAF + PSNR on all clips in the bracket             ║
║  Result: ~2× faster on VideoToolbox, ~1.5× faster on SVT-AV1.            ║
║  Accuracy: identical — VMAF still runs on every fine-sweep point.         ║
║                                                                             ║
║  Requires: ffmpeg (with libvmaf recommended, SSIM used as fallback)        ║
║            hevc_videotoolbox / h264_videotoolbox  (macOS only)             ║
║            libsvtav1                                                        ║
║                                                                             ║
║  Usage:  python video_quality_analyzer.py                                  ║
║          Run from the directory that contains your video files.            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import re
import json
import math
import time
import shutil
import tempfile
import subprocess
import statistics
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple

# ─────────────────────────── auto-install deps ────────────────────────────────

def _ensure(pkg: str, import_name: str | None = None):
    try:
        __import__(import_name or pkg)
    except ImportError:
        print(f"  📦 Installing {pkg} …")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", pkg, "--quiet"],
            check=True,
        )

_ensure("questionary")
_ensure("plotly")
_ensure("rich")

import questionary
import plotly.graph_objects as go
import plotly.offline as pyo
from plotly.subplots import make_subplots
from rich.console import Console
from rich.table import Table
from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TaskProgressColumn,
)
from rich.panel import Panel

console = Console()

# ──────────────────────────────── constants ───────────────────────────────────

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".flv", ".wmv", ".ivf"}
# AV1 sources (.mkv, .mp4, .webm with av1 codec) are fully supported — ffmpeg
# decodes them in software for the reference clip, and the encode target is
# determined by the selected encoder (HEVC VideoToolbox or SVT-AV1).

CLIP_DURATION   = 8      # seconds per sample clip
NUM_CLIPS       = 5      # clips per video
FINE_MARGIN     = 8      # ± steps around the crossover for fine sweep
                         # Widened 5→8 to absorb PSNR↔VMAF crossover
                         # disagreement (typically ≤ 4–6 Q steps in practice).

def _timeouts(width: int) -> dict:
    """
    Return operation timeouts scaled to resolution.
    4K has ~4× the pixels of 1080p so FFV1 extraction and VMAF both take
    significantly longer. Encoding is hardware-accelerated so scales less.
    """
    if width >= 3840:   # 4K
        return dict(ref=300, encode_vt=360, encode_av1=720, vmaf=360, psnr=180)
    elif width >= 2560:  # 2.7K / 1440p
        return dict(ref=180, encode_vt=300, encode_av1=600, vmaf=240, psnr=120)
    else:               # 1080p and below
        return dict(ref=90,  encode_vt=240, encode_av1=480, vmaf=180, psnr=120)

# Visually lossless thresholds
VMAF_THRESHOLD        = 93.0   # default — overridden at runtime by user selection
SSIM_THRESHOLD        = 0.970  # fallback when libvmaf is unavailable — updated at runtime
# VMAF → approximate SSIM equivalents (empirically derived, nonlinear scale)
_VMAF_TO_SSIM = {93.0: 0.970, 95.0: 0.978, 97.0: 0.985, 99.0: 0.993}

# The 4K model (vmaf_4k_v0.6.1) is calibrated for viewing at 1.5H distance on a 4K display,
# where artifacts are MORE visible than on a 1080p display at 3H.  It does NOT inflate scores
# relative to the 1080p model — if anything it is more sensitive.  Using the 1080p model on
# downscaled 4K is what inflates scores (downscaling hides fine-grain artifacts).
# Therefore NO offset is applied: VMAF 95 means VMAF 95 regardless of model.
# The 4K model is used solely for accuracy at native resolution — not to adjust the scale.

# Set True per-video when 4K model is active — used for display / diagnostics only
_using_4k_model: bool = False
_vmaf_model_announced: bool = False
_upscaled_source_mode: bool = False   # when True: compare at 1080p even for 4K content

# VMAF target options shown to the user at startup
VMAF_TARGET_OPTIONS = [
    (93.0, "Good quality  —  streaming sweet spot (YouTube, Facebook premium). "
           "Most viewers see no annoying artifacts; some can distinguish from source in A/B. "
           "Best file size. NOT reliably visually lossless."),
    (95.0, "Visually lossless  —  research-backed threshold where content is on average "
           "indistinguishable from source. Recommended for archival masters and re-encode sources. "
           "~20–30% larger than 93."),
    (97.0, "Near-transparent  —  only detectable on reference monitors in careful A/B. "
           "~50% larger files than 93. Overkill for most archiving."),
    (99.0, "Essentially lossless  —  virtually identical to mathematically lossless. "
           "Files approach original size. Use only for professional post-production."),
]

AV1_PRESET       = 6                 # speed / quality trade-off (overridden at runtime)

# Preset options shown to the user when SVT-AV1 is selected.
# Range 0–13; lower = slower but better compression.  Preset 6 is the standard
# recommendation for quality encodes; presets 4–5 are worth it for archival.
AV1_PRESET_OPTIONS = [
    (4,  "Slow     — best compression, ~2× slower than 6.  Use for final archival masters."),
    (5,  "Slower   — better compression than 6, ~30% slower.  Good for archival."),
    (6,  "Default  — good speed/compression balance.  Recommended for most use."),
    (8,  "Fast     — ~40% faster than 6, slight efficiency loss.  Good for quick tests."),
    (10, "Faster   — significant efficiency loss.  For rapid batch previews only."),
    (12, "Fastest  — real-time / CI testing only.  Not recommended for quality analysis."),
]

# Sanity guard constants for the optimal-Q selection step.
# Applied after the fine sweep to catch VMAF false positives from upscaled or
# pre-encoded sources.  See run_full_analysis() for detailed reasoning.
PSNR_FLOOR_DB       = 42.0   # reject optimal if PSNR < this (dB) regardless of VMAF
BITRATE_FLOOR_RATIO = 0.10   # reject optimal if encode bitrate < 10 % of source bitrate

# Q ranges used by the VMAF probe and fine sweep boundaries
VT_Q_RANGE  = range(40, 91, 5)   # VideoToolbox: 40 45 50 … 90
AV1_Q_RANGE = range(18, 64, 5)   # SVT-AV1 CRF: 18 23 28 … 63

# ──────────────────────────────── data classes ────────────────────────────────

@dataclass
class VideoInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float
    codec: str
    bitrate_bps: int
    size_bytes: int
    has_hdr: bool = False


@dataclass
class QualityResult:
    vmaf: Optional[float] = None
    ssim: Optional[float] = None
    psnr: Optional[float] = None

    @property
    def primary(self) -> float:
        """
        VMAF when available, else SSIM × 100.
        PSNR is intentionally NOT used here — primary is the authoritative
        quality axis value and must stay on a uniform 0-100 scale.
        PSNR is plotted on a separate right axis for reference.
        """
        if self.vmaf is not None:
            return self.vmaf
        if self.ssim is not None:
            return self.ssim * 100.0
        return 0.0

    @property
    def threshold_met(self) -> bool:
        """
        Final-decision gate.  Only VMAF or SSIM count — never PSNR.
        PSNR is secondary — VMAF or SSIM are authoritative for threshold decisions.
        """
        if self.vmaf is not None:
            return self.vmaf >= effective_vmaf_threshold()
        if self.ssim is not None:
            return self.ssim >= SSIM_THRESHOLD
        return False

    @property
    def has_authoritative_metric(self) -> bool:
        """True when this point carries a real VMAF or SSIM score (fine sweep)."""
        return self.vmaf is not None or self.ssim is not None


@dataclass
class SweepPoint:
    q_value: int
    avg_quality: QualityResult
    size_bytes: int
    encode_time: float
    bitrate_kbps: float
    per_clip: List[QualityResult] = field(default_factory=list)


@dataclass
class VideoResult:
    video: VideoInfo
    encoder: str            # "svtav1" | "hevc_videotoolbox" | "h264_videotoolbox"
    fine:   List[SweepPoint] = field(default_factory=list)
    optimal_q: Optional[int] = None
    metric_name: str = "VMAF"

    @property
    def all_points(self) -> List[SweepPoint]:
        """All sweep points sorted by q_value (ascending)."""
        return sorted(self.fine, key=lambda p: p.q_value)


# ──────────────────────────────── utilities ───────────────────────────────────

def run_cmd(cmd: List[str], timeout: int = 300) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        console.print(f"  [yellow]Command timed out after {timeout}s[/yellow]")
        return subprocess.CompletedProcess(cmd, returncode=1, stdout=b"", stderr=b"timeout")


def _quality_param_label(encoder: str) -> str:
    """Display label for encoder quality control parameter."""
    return "CRF" if encoder == "svtav1" else "Q"


def fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024:
            return f"{val:.1f} {unit}"
        val /= 1024
    return f"{val:.1f} TB"


# ─────────────────────────────── video probing ────────────────────────────────

def probe_video(path: Path) -> Optional[VideoInfo]:
    try:
        r = run_cmd([
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams", "-show_format",
            str(path),
        ])
        data = json.loads(r.stdout)
    except Exception as exc:
        console.print(f"  [red]Cannot probe {path.name}: {exc}[/red]")
        return None

    vstm = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not vstm:
        return None

    fmt = data.get("format", {})
    duration = float(fmt.get("duration", 0))

    fps_str = vstm.get("r_frame_rate", "25/1")
    try:
        n, d = fps_str.split("/")
        fps = float(n) / float(d)
    except Exception:
        fps = 25.0

    hdr_transfers = {"smpte2084", "arib-std-b67", "bt2020-10", "bt2020-12"}
    has_hdr = vstm.get("color_transfer", "") in hdr_transfers

    return VideoInfo(
        path=path,
        duration=duration,
        width=int(vstm.get("width", 0)),
        height=int(vstm.get("height", 0)),
        fps=fps,
        codec=vstm.get("codec_name", "unknown"),
        bitrate_bps=int(fmt.get("bit_rate", 0)),
        size_bytes=int(fmt.get("size", path.stat().st_size)),
        has_hdr=has_hdr,
    )


# ───────────────────────────── scene detection ────────────────────────────────

def detect_complex_scenes(info: VideoInfo, n: int = NUM_CLIPS) -> List[float]:
    """
    Use ffmpeg's scene-change detection filter to find the N timestamps where
    the content is most visually complex (fast motion, fine detail, grain) —
    exactly the areas that compression destroys first.

    Falls back to evenly-spaced clips if detection yields too few results.
    """
    margin = info.duration * 0.05          # skip first/last 5 % (black frames, credits)
    t_start = margin
    t_end   = info.duration - margin - CLIP_DURATION

    if t_end <= t_start:
        return [max(0.0, t_start)]

    console.print(f"  [dim]Detecting complex scenes in {info.path.name} …[/dim]")

    try:
        r = run_cmd([
            "ffmpeg", "-y",
            "-ss", str(t_start), "-t", str(t_end - t_start),
            "-i", str(info.path),
            "-vf", "select=gt(scene\\,0.04),metadata=print:file=-",
            "-vsync", "0", "-an", "-f", "null", "-",
        ], timeout=120)   # 120s — 4K scene detection is slower

        raw = (r.stdout or b"").decode("utf-8", errors="ignore")
        raw += (r.stderr or b"").decode("utf-8", errors="ignore")

        pts_re   = re.compile(r"pts_time:([\d.]+)")
        score_re = re.compile(r"lavfi\.scene_score=([\d.]+)")

        candidates: List[Tuple[float, float]] = []
        pending_pts: Optional[float] = None

        for line in raw.splitlines():
            m = pts_re.search(line)
            if m:
                pending_pts = float(m.group(1)) + t_start
            m = score_re.search(line)
            if m and pending_pts is not None:
                score = float(m.group(1))
                if t_start <= pending_pts <= t_end:
                    candidates.append((pending_pts, score))
                pending_pts = None

        if len(candidates) >= n:
            # Keep top-3n by score then spread them out temporally
            candidates.sort(key=lambda x: -x[1])
            pool = sorted(t for t, _ in candidates[: n * 3])
            spread = _spread(pool, n, min_gap=20.0, ceiling=t_end)
            if len(spread) >= n:
                console.print(f"  [dim]Found {len(spread)} complex scenes.[/dim]")
                return spread[:n]

    except Exception as exc:
        console.print(f"  [yellow]Scene detection warning: {exc}[/yellow]")

    # ── Fallback: evenly spaced ──────────────────────────────────────────────
    console.print("  [dim]Using evenly-spaced clip positions.[/dim]")
    span = t_end - t_start
    step = span / n
    return [t_start + step * i + step * 0.4 for i in range(n)]


def _spread(times: List[float], n: int, min_gap: float, ceiling: float) -> List[float]:
    """Greedy pick: keep timestamps that are at least min_gap apart."""
    result: List[float] = []
    for t in sorted(times):
        if t > ceiling:
            continue
        if not result or (t - result[-1]) >= min_gap:
            result.append(t)
        if len(result) == n:
            break
    return result


# ─────────────────────────────── clip extraction ──────────────────────────────

def extract_reference_clip(info: VideoInfo, start: float, out: Path) -> bool:
    """
    Decode to lossless FFV1 for quality measurement.

    Colour space handling:
      SDR  →  normalise to yuv420p BT.709 limited range (standard for HEVC/AV1)
      HDR  →  keep source colour space tags intact so the reference matches what
               the encoder will produce. Don't convert — tonemapping would change
               pixel values and corrupt the VMAF comparison.

    4K timeouts are extended — FFV1 lossless at 3840×2160 can be ~800 MB for
    8 seconds and takes 2–4 min to decode on a Mac CPU.
    """
    t = _timeouts(info.width)

    if info.has_hdr:
        # HDR: preserve colour space, just force yuv420p pixel format
        colour_args = ["-pix_fmt", "yuv420p10le"]
    else:
        colour_args = [
            "-pix_fmt", "yuv420p",
            "-color_range", "tv",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
        ]

    r = run_cmd([
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", str(info.path),
        "-t", str(CLIP_DURATION),
        *colour_args,
        "-c:v", "ffv1",
        "-an",
        "-avoid_negative_ts", "make_zero",
        str(out),
    ], timeout=t["ref"])

    if r.returncode == 0 and out.exists() and out.stat().st_size > 4000:
        return True

    # Fallback: stream-copy (no normalisation — last resort)
    r2 = run_cmd([
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", str(info.path),
        "-t", str(CLIP_DURATION),
        "-c:v", "copy",
        "-an",
        "-avoid_negative_ts", "make_zero",
        str(out),
    ], timeout=t["ref"] // 2)
    return r2.returncode == 0 and out.exists() and out.stat().st_size > 4000


# ──────────────────────────── capability checks ───────────────────────────────

def has_encoder(name: str) -> bool:
    r = run_cmd(["ffmpeg", "-encoders"])
    return name in (r.stdout or b"").decode("utf-8", errors="ignore")


def has_vmaf() -> bool:
    """Check libvmaf filter exists AND can load its model file."""
    r = run_cmd(["ffmpeg", "-filters"])
    text = (r.stdout or b"").decode("utf-8", errors="ignore")
    if "libvmaf" not in text:
        return False
    # Do a real test run — filter present doesn't mean model loads
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        log = f.name
    try:
        # Tiny synthetic test: 1-frame black video vs itself
        r2 = run_cmd([
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=black:s=32x32:r=1:d=1",
            "-f", "lavfi", "-i", "color=black:s=32x32:r=1:d=1",
            "-lavfi", f"[0:v]format=yuv420p[v0];[1:v]format=yuv420p[v1];"
                      f"[v0][v1]libvmaf=log_fmt=json:log_path={log}:n_threads=1",
            "-f", "null", "-",
        ], timeout=15)
        return r2.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(log)
        except Exception:
            pass


def check_ffmpeg() -> bool:
    r = run_cmd(["ffmpeg", "-version"])
    return r.returncode == 0


# ──────────────────────────────── encoding ────────────────────────────────────

def encode_videotoolbox(src: Path, dst: Path, q: int, codec: str, start: float = 0.0) -> Optional[float]:
    """
    Hardware encode with VideoToolbox using CPU decode.
    src   : original source file (not a pre-extracted clip).
    start : seek timestamp — identical to the one used for the reference clip,
            guaranteeing both start on the exact same decoded frame.
    """
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", str(src),
        "-t", str(CLIP_DURATION),
        "-c:v", codec,
        "-q:v", str(q),
        "-pix_fmt", "yuv420p",
        "-color_range", "tv",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-an",
        "-movflags", "+faststart",
        str(dst),
    ]
    t0 = time.perf_counter()
    r  = run_cmd(cmd, timeout=360)   # 360s covers 4K encodes; VT is hardware so fast
    elapsed = time.perf_counter() - t0

    if r.returncode != 0 or not dst.exists() or dst.stat().st_size < 1000:
        err = (r.stderr or b"").decode("utf-8", errors="ignore")[-400:]
        console.print(f"    [red]VT encode failed (q={q}): {err.strip()}[/red]")
        return None
    return elapsed


def encode_svtav1(src: Path, dst: Path, crf: int, start: float = 0.0) -> Optional[float]:
    """
    CPU encode with SVT-AV1 via libsvtav1.
    src   : original source file (not a pre-extracted clip).
    start : seek timestamp — identical to the one used for the reference clip.
    crf   : 0–63, lower = better quality.
    """
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", str(src),
        "-t", str(CLIP_DURATION),
        "-c:v", "libsvtav1",
        "-crf", str(crf),
        "-preset", str(AV1_PRESET),
        "-svtav1-params", "tune=0",
        "-pix_fmt", "yuv420p",
        "-color_range", "tv",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-an",
        "-movflags", "+faststart",
        str(dst),
    ]
    t0 = time.perf_counter()
    r  = run_cmd(cmd, timeout=900)   # 900s — 4K AV1 on CPU can take 10+ min per clip
    elapsed = time.perf_counter() - t0

    if r.returncode != 0 or not dst.exists() or dst.stat().st_size < 1000:
        err = (r.stderr or b"").decode("utf-8", errors="ignore")[-400:]
        console.print(f"    [red]SVT-AV1 encode failed (crf={crf}): {err.strip()}[/red]")
        return None
    return elapsed


# ─────────────────────────── quality measurement ──────────────────────────────
#
#  Fine sweep  →  _measure_vmaf_single_pass()
#      Single ffmpeg pass with libvmaf.  VMAF is the authoritative metric;
#      SSIM used as fallback when libvmaf is unavailable.
#      PSNR is measured in a second pass at the same scaled resolution as VMAF.
#
#  Both passes scale to the same target resolution (1080p or 4K) so that
#  VMAF, SSIM, and PSNR are all measured on a consistent pixel budget.
#
# ──────────────────────────────────────────────────────────────────────────────

_vmaf_available: Optional[bool] = None
_vmaf_announced: bool = False
_vmaf_force_skip: bool = False   # set True per-video when probe detects consistent failures


def _reset_vmaf_skip():
    """Call before each video analysis to clear any per-video VMAF override."""
    global _vmaf_force_skip, _vmaf_announced, _using_4k_model, _vmaf_model_announced
    _vmaf_force_skip = False
    _vmaf_announced = False   # re-announce per video so user sees status each time
    _using_4k_model = False
    _vmaf_model_announced = False
    # Note: _upscaled_source_mode is a session-wide setting — not reset per video


def _check_vmaf_once() -> bool:
    global _vmaf_available, _vmaf_announced
    if _vmaf_force_skip:
        if not _vmaf_announced:
            console.print("  [yellow]⚠ VMAF disabled for this video (probe detected consistent failures) — using SSIM[/yellow]")
            _vmaf_announced = True
        return False
    if _vmaf_available is None:
        _vmaf_available = has_vmaf()
    if not _vmaf_announced:
        if _vmaf_available:
            console.print("  [green]✓ VMAF available[/green]")
        else:
            console.print("  [yellow]⚠ VMAF unavailable — fine sweep will use SSIM[/yellow]")
        _vmaf_announced = True
    return _vmaf_available


def _find_vmaf_model() -> Optional[str]:
    """
    Search common install locations for the VMAF 1080p model JSON file.
    Used for content below 4K resolution.
    """
    candidates = [
        "/opt/homebrew/opt/libvmaf/share/libvmaf/model/vmaf_v0.6.1.json",
        "/usr/local/opt/libvmaf/share/libvmaf/model/vmaf_v0.6.1.json",
        "/usr/local/share/model/vmaf_v0.6.1.json",
        "/usr/share/model/vmaf_v0.6.1.json",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _find_vmaf_4k_model() -> Optional[str]:
    """
    Search for vmaf_4k_v0.6.1 model — trained on 4K (3840×2160) content.
    Must be used for 4K sources. Using the 1080p model on downscaled 4K
    inflates scores by hiding artifacts that are visible on a 4K display.
    """
    candidates = [
        "/opt/homebrew/opt/libvmaf/share/libvmaf/model/vmaf_4k_v0.6.1.json",
        "/usr/local/opt/libvmaf/share/libvmaf/model/vmaf_4k_v0.6.1.json",
        "/usr/local/share/model/vmaf_4k_v0.6.1.json",
        "/usr/share/model/vmaf_4k_v0.6.1.json",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _is_4k(width: int) -> bool:
    """
    Returns True for any content wider than 1920px (i.e. above 1080p).

    Rationale: vmaf_v0.6.1 was trained on 1920×1080. For anything larger,
    downscaling to 1080p hides artifacts — the more pixels thrown away, the
    worse the inflation. For 2880×1920 the downscale is 43%, nearly as bad
    as true 4K. It's better to gently upscale to 3840×2160 (12.5% for
    2880px wide) and use the 4K model than to aggressively downscale.

    Anything ≤ 1920px wide stays with the 1080p model and scales down cleanly.
    """
    return width > 1920


def _vmaf_target_size(width: int) -> Tuple[int, int]:
    """
    Return the (width, height) that ALL metric passes (VMAF, SSIM, PSNR) must
    scale to before comparison.  Centralising this ensures every metric is
    measured on the same pixel budget — critical for PSNR/SSIM thresholds to
    mean the same thing as the VMAF threshold.

    Upscaled source mode: always 1920×1080 — downscaling exposes compression
    artifacts that the upscaler was masking at native 4K resolution.
    Native 4K:           3840×2160 with vmaf_4k model.
    Everything else:     1920×1080 with standard vmaf model.
    """
    if _upscaled_source_mode and _is_4k(width):
        return 1920, 1080
    if _is_4k(width):
        return 3840, 2160
    return 1920, 1080


def effective_vmaf_threshold() -> float:
    """
    Return the VMAF threshold to compare against.
    No offset is applied for the 4K model: VMAF 95 means VMAF 95.
    The 4K model is used for measurement accuracy, not to shift the scale.
    """
    return VMAF_THRESHOLD


def _build_vmaf_filter(log: str, fps_str: str, width: int = 0, height: int = 0, hdr: bool = False) -> str:
    """
    Build the libvmaf filter string with the correct model for the resolution.

    Both ref and enc always come from the same source file so they have identical
    dimensions — no padding is ever needed to match them. We just scale both to
    the model's native resolution so the model's feature extractors work correctly.

    Scaling is applied equally to ref and enc so any slight AR distortion
    (e.g. 2880×1920 → 3840×2160) is identical on both sides. VMAF correctly
    measures the codec quality difference regardless of the AR stretch.

    4K / above-1080p (width > 1920):
      • vmaf_4k_v0.6.1 at 3840×2160  (or fall back to 1080p model if not installed)

    1080p and below (width ≤ 1920):
      • vmaf_v0.6.1 at 1920×1080
    """
    if _upscaled_source_mode and _is_4k(width):
        # Upscaled/pre-encoded source path:
        # Compare both reference and encode downscaled to 1080p using the
        # standard VMAF model.  This removes the "smoothness advantage" that
        # upscaled sources have at native 4K resolution — compression artifacts
        # (blocking, ringing, banding) become visible after downscaling, so
        # VMAF gives an honest reading instead of a falsely inflated one.
        global _vmaf_model_announced
        model_path = _find_vmaf_model()
        model_arg  = f"model=path={model_path}" if model_path else ""
        target_w, target_h = 1920, 1080
        if not _vmaf_model_announced:
            console.print(
                "  [dim cyan]Upscaled source mode — comparing at 1920×1080 "
                "(1080p VMAF model) to expose compression artifacts "
                f"hidden by upscaling.  Threshold VMAF ≥ {VMAF_THRESHOLD:.0f}.[/dim cyan]"
            )
            _vmaf_model_announced = True
    elif _is_4k(width):
        model_path = _find_vmaf_4k_model()
        if model_path:
            global _using_4k_model, _vmaf_model_announced
            _using_4k_model = True
            model_arg = f"model=path={model_path}"
            target_w, target_h = 3840, 2160
            if not _vmaf_model_announced:
                console.print(
                    f"  [dim]Using vmaf_4k model at 3840×2160 — "
                    f"threshold VMAF ≥ {VMAF_THRESHOLD:.0f} (no offset applied)[/dim]"
                )
                _vmaf_model_announced = True
        else:
            # 4K model not installed — fall back gracefully to 1080p model
            if not _vmaf_model_announced:
                console.print(
                    "  [yellow]⚠  vmaf_4k model not found — falling back to 1080p model "
                    "(brew reinstall libvmaf for accurate results)[/yellow]"
                )
                _vmaf_model_announced = True
            model_path = _find_vmaf_model()
            model_arg = f"model=path={model_path}" if model_path else ""
            target_w, target_h = 1920, 1080
    else:
        model_path = _find_vmaf_model()
        model_arg = f"model=path={model_path}" if model_path else ""
        target_w, target_h = 1920, 1080

    if hdr:
        # Tonemap HDR → SDR then scale to target resolution
        scale_chain = (
            f"zscale=t=linear:npl=100,"
            f"format=gbrpf32le,"
            f"zscale=p=bt709,"
            f"tonemap=hable:desat=0,"
            f"zscale=t=bt709:m=bt709:r=tv,"
            f"format=yuv420p,"
            f"scale={target_w}:{target_h}"
        )
        fmt = ""
    else:
        scale_chain = f"scale={target_w}:{target_h}"
        fmt = "format=yuv420p,"

    base = (
        f"[0:v]{scale_chain},{fmt}fps=fps={fps_str},setpts=PTS-STARTPTS[v0];"
        f"[1:v]{scale_chain},{fmt}fps=fps={fps_str},setpts=PTS-STARTPTS[v1];"
        f"[v0][v1]libvmaf=log_fmt=json:log_path={log}:n_threads=4"
    )
    if model_arg:
        return base + f":{model_arg}"
    return base


def _measure_vmaf_single_pass(ref: Path, enc: Path, fps: float,
                               width: int = 0, height: int = 0,
                               hdr: bool = False) -> QualityResult:
    """
    Fine-sweep metric.
    Both inputs are always scaled to 1920×1080 before VMAF so the model score
    is valid regardless of source resolution (e.g. 2880×1920, 4K, etc.).
    Falls back to SSIM-only if libvmaf is unavailable or disabled for this video.
    """
    fps_str = f"{fps:.6f}".rstrip('0').rstrip('.')
    result = QualityResult()

    # Compute the comparison resolution once — VMAF, SSIM, and PSNR must all
    # use the same scaled pixel budget so their thresholds are comparable.
    target_w, target_h = _vmaf_target_size(width)
    target_str = f"{target_w}:{target_h}"

    if _check_vmaf_once():
        log = str(enc.parent / f"vmaf_{enc.stem}.json")
        try:
            lavfi = _build_vmaf_filter(log, fps_str, width, height, hdr=hdr)

            # Try new model= syntax first
            r = run_cmd([
                "ffmpeg", "-y",
                "-i", str(enc),
                "-i", str(ref),
                "-lavfi", lavfi,
                "-f", "null", "-",
            ], timeout=360)

            # Legacy model_path= syntax fallback (older ffmpeg/libvmaf builds)
            if r.returncode != 0:
                # Respect upscaled mode: compare at 1080p even for 4K content
                if _upscaled_source_mode and _is_4k(width):
                    model_path = _find_vmaf_model()
                    leg_target  = "1920:1080"
                elif _is_4k(width):
                    model_4k   = _find_vmaf_4k_model()
                    model_path = model_4k or _find_vmaf_model()
                    leg_target  = "3840:2160" if model_4k else "1920:1080"
                else:
                    model_path = _find_vmaf_model()
                    leg_target  = "1920:1080"
                if model_path:
                    if hdr:
                        sc = (f"zscale=t=linear:npl=100,format=gbrpf32le,"
                              f"zscale=p=bt709,tonemap=hable:desat=0,"
                              f"zscale=t=bt709:m=bt709:r=tv,format=yuv420p,scale={leg_target}")
                        fm = ""
                    else:
                        sc = f"scale={leg_target}"
                        fm = "format=yuv420p,"
                    lavfi_legacy = (
                        f"[0:v]{sc},{fm}fps=fps={fps_str},setpts=PTS-STARTPTS[v0];"
                        f"[1:v]{sc},{fm}fps=fps={fps_str},setpts=PTS-STARTPTS[v1];"
                        f"[v0][v1]libvmaf=log_fmt=json:log_path={log}:n_threads=4"
                        f":model_path={model_path}"
                    )
                    r = run_cmd([
                        "ffmpeg", "-y",
                        "-i", str(enc),
                        "-i", str(ref),
                        "-lavfi", lavfi_legacy,
                        "-f", "null", "-",
                    ], timeout=360)

            if r.returncode != 0:
                err_tail = (r.stderr or b"").decode("utf-8", errors="ignore")
                relevant = [l.strip() for l in err_tail.splitlines() if l.strip()]
                reason = relevant[-1] if relevant else "unknown error"
                console.print(f"  [yellow]VMAF failed: {reason[:120]}[/yellow]")

            if r.returncode == 0 and Path(log).exists():
                with open(log) as fh:
                    data = json.load(fh)
                pm = data.get("pooled_metrics", {})
                if "vmaf" in pm:
                    result.vmaf = float(pm["vmaf"]["mean"])
                else:
                    frames = data.get("frames", [])
                    scores = [
                        fr["metrics"]["vmaf"]
                        for fr in frames
                        if "vmaf" in fr.get("metrics", {})
                    ]
                    if scores:
                        result.vmaf = statistics.mean(scores)

        except Exception as exc:
            console.print(f"  [yellow]VMAF warning: {exc}[/yellow]")
        finally:
            try:
                os.unlink(log)
            except Exception:
                pass

    # SSIM — fallback when VMAF is unavailable.  Scale to the same target
    # resolution as VMAF so that the SSIM threshold means the same thing.
    if result.vmaf is None:
        if hdr:
            ssim_scale = (f"zscale=t=linear:npl=100,format=gbrpf32le,"
                          f"zscale=p=bt709,tonemap=hable:desat=0,"
                          f"zscale=t=bt709:m=bt709:r=tv,format=yuv420p,scale={target_str}")
            ssim_fmt = ""
        else:
            ssim_scale = f"scale={target_str}"
            ssim_fmt   = "format=yuv420p,"
        r_ssim = run_cmd([
            "ffmpeg", "-y",
            "-i", str(enc),
            "-i", str(ref),
            "-lavfi", (
                f"[0:v]{ssim_scale},{ssim_fmt}fps=fps={fps_str},setpts=PTS-STARTPTS[v0];"
                f"[1:v]{ssim_scale},{ssim_fmt}fps=fps={fps_str},setpts=PTS-STARTPTS[v1];"
                "[v0][v1]ssim"
            ),
            "-f", "null", "-",
        ], timeout=180)
        out_ssim = (r_ssim.stderr or b"").decode("utf-8", errors="ignore")
        m = re.search(r"All:([\d.]+)", out_ssim)
        if m:
            result.ssim = float(m.group(1))

    # PSNR — measured at the same scaled resolution as VMAF/SSIM so that the
    # PSNR floor sanity check operates on a consistent signal.  In upscaled
    # source mode this means 1080p; otherwise native/4K resolution.
    if hdr:
        psnr_scale = (f"zscale=t=linear:npl=100,format=gbrpf32le,"
                      f"zscale=p=bt709,tonemap=hable:desat=0,"
                      f"zscale=t=bt709:m=bt709:r=tv,format=yuv420p,scale={target_str}")
        psnr_fmt = ""
    else:
        psnr_scale = f"scale={target_str}"
        psnr_fmt   = "format=yuv420p,"
    r_psnr = run_cmd([
        "ffmpeg", "-y",
        "-i", str(enc),
        "-i", str(ref),
        "-lavfi", (
            f"[0:v]{psnr_scale},{psnr_fmt}fps=fps={fps_str},setpts=PTS-STARTPTS[v0];"
            f"[1:v]{psnr_scale},{psnr_fmt}fps=fps={fps_str},setpts=PTS-STARTPTS[v1];"
            "[v0][v1]psnr"
        ),
        "-f", "null", "-",
    ], timeout=180)
    out_psnr = (r_psnr.stderr or b"").decode("utf-8", errors="ignore")
    m2 = re.search(r"average:([\d.]+)", out_psnr)
    if m2:
        v = float(m2.group(1))
        result.psnr = v if v < 100 else None

    return result


def _avg_quality(qs: List[QualityResult]) -> QualityResult:
    def _mean(vals):
        v = [x for x in vals if x is not None]
        return statistics.mean(v) if v else None

    return QualityResult(
        vmaf=_mean(q.vmaf for q in qs),
        ssim=_mean(q.ssim for q in qs),
        psnr=_mean(q.psnr for q in qs),
    )


# ──────────────────────────────── sweep logic ─────────────────────────────────

ClipPair = Tuple[Path, float]   # (reference_lossless_clip, original_timestamp)


EARLY_EXIT_PASSES = 3   # stop fine sweep after this many consecutive passes

def _do_sweep(
    info: VideoInfo,
    pairs: List[ClipPair],
    encoder: str,
    q_list: List[int],
    workdir: Path,
    early_exit: bool = False,
) -> List[SweepPoint]:
    """
    Encode all clips at each q value; return SweepPoints sorted by q.

    Encodes directly from the original file using the same -ss / -t as the
    reference clip. This guarantees frame-accurate alignment — a stream-copy
    source clip was drifting to an earlier keyframe, causing every comparison
    to be between completely different frames (hence PSNR stuck at ~20 dB).

    Measures VMAF (or SSIM fallback) for each Q value across all clips.
    early_exit=True  →  stop after EARLY_EXIT_PASSES consecutive passes above
                        threshold. Used in fine sweep to avoid measuring Q values
                        well beyond the crossover point.
    """
    results: List[SweepPoint] = []
    phase_label = "VMAF"
    param_label = _quality_param_label(encoder)

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(bar_width=28),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as prog:
        task = prog.add_task(f"Encoding [{phase_label}]…", total=len(q_list))

        for q in q_list:
            clips_quality: List[QualityResult] = []
            total_size = 0
            total_time = 0.0
            ok = 0

            for ref, ts in pairs:
                dst = workdir / f"enc_{encoder}_{q}_{ref.stem}.mp4"

                # Encode from original at exact same timestamp as reference
                if encoder == "svtav1":
                    t = encode_svtav1(info.path, dst, crf=q, start=ts)
                else:
                    t = encode_videotoolbox(info.path, dst, q=q, codec=encoder, start=ts)

                if t is None:
                    continue

                quality = _measure_vmaf_single_pass(ref, dst, fps=info.fps,
                                                           width=info.width, height=info.height,
                                                           hdr=info.has_hdr)

                clips_quality.append(quality)
                total_size += dst.stat().st_size
                total_time += t
                ok += 1
                try:
                    dst.unlink()
                except Exception:
                    pass

            if ok == 0:
                prog.advance(task)
                continue

            avg = _avg_quality(clips_quality)
            avg_size = total_size // ok
            kbps = (avg_size * 8) / (CLIP_DURATION * 1000)

            pt = SweepPoint(
                q_value=q,
                avg_quality=avg,
                size_bytes=avg_size,
                encode_time=total_time / ok,
                bitrate_kbps=kbps,
                per_clip=clips_quality,
            )
            results.append(pt)

            # ── Early exit for fine sweep ────────────────────────────────────
            if early_exit:
                if pt.avg_quality.threshold_met:
                    # Count only the unbroken run at the end
                    consecutive = 0
                    for p in reversed(results):
                        if p.avg_quality.threshold_met:
                            consecutive += 1
                        else:
                            break
                    if consecutive >= EARLY_EXIT_PASSES:
                        console.print(
                            f"  [dim]Early exit — {consecutive} consecutive passes, "
                            f"no need to sweep further.[/dim]"
                        )
                        prog.advance(task)
                        break

            threshold = effective_vmaf_threshold() if avg.vmaf is not None else SSIM_THRESHOLD * 100
            met = "✅" if avg.primary >= threshold else "❌"
            metric_label = "VMAF" if avg.vmaf is not None else "SSIM×100"
            psnr_str = f"  PSNR={avg.psnr:.1f}" if avg.psnr is not None else ""
            ssim_str = f"  SSIM={avg.ssim:.4f}" if avg.ssim is not None else ""
            console.print(
                f"    {param_label}={q:>3}  {metric_label}={avg.primary:>6.2f} {met}"
                f"{ssim_str}{psnr_str}"
                f"  size={avg_size/1024:>7.0f} KB  {kbps:>6.0f} kbps"
            )

            prog.advance(task)

    return results



def _vmaf_probe_pivot(
    info: VideoInfo,
    pairs: List[ClipPair],
    encoder: str,
    workdir: Path,
) -> Tuple[int, int]:
    """
    3-point VMAF probe to locate the quality threshold crossover.

    Picks 3 Q values at 25/50/75% of the full encoder range, measures VMAF
    on a single clip at each, then returns a tight fine-sweep window around
    the crossover. The fine sweep only runs in that narrow range.
    """
    full_qs = list(AV1_Q_RANGE if encoder == "svtav1" else VT_Q_RANGE)
    lo_q, hi_q = full_qs[0], full_qs[-1]
    param_label = _quality_param_label(encoder)

    if not pairs:
        return lo_q, hi_q

    ref, ts = pairs[0]

    n = len(full_qs)
    probe_qs = sorted(set([
        full_qs[max(0, n // 4)],
        full_qs[n // 2],
        full_qs[min(n - 1, 3 * n // 4)],
    ]))

    console.print(
        f"  [dim]Running VMAF probe at {param_label}={probe_qs} (1 clip each) "
        f"to locate threshold crossover…[/dim]"
    )

    probe_results: List[Tuple[int, float]] = []   # (q, vmaf)

    for q in probe_qs:
        dst = workdir / f"probe_{encoder}_{q}.mp4"
        # Use the REAL timestamp so the encode aligns with the ref clip
        if encoder == "svtav1":
            t = encode_svtav1(info.path, dst, crf=q, start=ts)
        else:
            t = encode_videotoolbox(info.path, dst, q=q, codec=encoder, start=ts)

        if t is None:
            continue

        qr = _measure_vmaf_single_pass(ref, dst, fps=info.fps,
                                        width=info.width, height=info.height,
                                        hdr=info.has_hdr)
        try:
            dst.unlink()
        except Exception:
            pass

        # Only trust the result if VMAF is plausible (>0 means comparison worked)
        if qr.vmaf is not None and qr.vmaf > 1.0:
            probe_results.append((q, qr.vmaf))
            met = "✅" if qr.vmaf >= effective_vmaf_threshold() else "❌"
            console.print(f"    probe {param_label}={q:>3}  VMAF={qr.vmaf:.2f} {met}")
        else:
            console.print(f"    probe {param_label}={q:>3}  VMAF=failed — skipping this point")

    if not probe_results:
        console.print("  [yellow]VMAF probe returned no valid results — disabling VMAF for this video, fine sweep will use SSIM.[/yellow]")
        global _vmaf_force_skip
        _vmaf_force_skip = True
        return lo_q, hi_q

    passing_probe = [(q, v) for q, v in probe_results if v >= effective_vmaf_threshold()]
    failing_probe = [(q, v) for q, v in probe_results if v < effective_vmaf_threshold()]

    if not failing_probe:
        # All probes pass — crossover is beyond the worst-quality end of the probe range.
        # AV1: higher Q = worse quality → crossover is above max probe Q → pivot at max
        # VT:  lower  Q = worse quality → crossover is below min probe Q → pivot at min
        if encoder == "svtav1":
            pivot = max(q for q, _ in probe_results)
            lo = max(lo_q, pivot - FINE_MARGIN)
            hi = hi_q
        else:
            pivot = min(q for q, _ in probe_results)
            lo = lo_q
            hi = min(hi_q, pivot + FINE_MARGIN)
    elif not passing_probe:
        # All probes fail — crossover is beyond the best-quality end of the probe range.
        # AV1: higher Q = worse quality → crossover is below min probe Q → pivot at min
        # VT:  lower  Q = worse quality → crossover is above max probe Q → pivot at max
        if encoder == "svtav1":
            pivot = min(q for q, _ in probe_results)
            lo = lo_q
            hi = min(hi_q, pivot + FINE_MARGIN)
        else:
            pivot = max(q for q, _ in probe_results)
            lo = max(lo_q, pivot - FINE_MARGIN)
            hi = hi_q
    else:
        # Normal case: crossover is between the highest failing and lowest passing.
        # Direction matters: for AV1 higher Q = worse quality; for VT lower Q = worse.
        #
        # AV1  (higher Q  → lower quality):
        #   passing_probe might be [(28, 99.78), (38, 98.67)], failing [(48, 97.34)]
        #   crossover is between Q=38 (best failing boundary) and Q=48 (worst passing boundary that fails)
        #   → lo = max(passing), hi = min(failing) + small margin
        #
        # VT   (lower Q  → lower quality):
        #   crossover is between max(failing) and min(passing)
        #   → lo = max(failing) − small margin, hi = min(passing)
        if encoder == "svtav1":
            near_pass = max(q for q, _ in passing_probe)   # highest passing Q (near threshold)
            near_fail = min(q for q, _ in failing_probe)   # lowest failing Q (near threshold)
            pivot = near_pass
            lo = max(lo_q, near_pass - FINE_MARGIN)
            hi = min(hi_q, near_fail + FINE_MARGIN)
        else:
            near_fail = max(q for q, _ in failing_probe)   # highest failing Q (near threshold)
            near_pass = min(q for q, _ in passing_probe)   # lowest passing Q (near threshold)
            pivot = near_pass
            lo = max(lo_q, near_fail - FINE_MARGIN)
            hi = min(hi_q, near_pass + FINE_MARGIN)

    console.print(
        f"  [dim]VMAF probe pivot {param_label}={pivot} — fine sweep {param_label} {lo}…{hi}[/dim]"
    )
    return lo, hi


def run_full_analysis(
    info: VideoInfo,
    encoder: str,
    workdir: Path,
) -> VideoResult:
    """Orchestrate scene detection → clip extraction → VMAF probe → fine sweep."""
    result = VideoResult(video=info, encoder=encoder)

    # Reset per-video VMAF state so each video gets a fresh check
    _reset_vmaf_skip()

    # ── 1. Detect scenes & extract clips ────────────────────────────────────
    console.print(f"\n[bold cyan]  ▶ Extracting {NUM_CLIPS} clips from {info.path.name}[/bold cyan]")
    timestamps = detect_complex_scenes(info, NUM_CLIPS)

    pairs: List[ClipPair] = []
    for i, ts in enumerate(timestamps[:NUM_CLIPS]):
        ref = workdir / f"ref_{i:02d}.mkv"

        ok_ref = extract_reference_clip(info, ts, ref)

        status = "[green]✓[/green]" if ok_ref else "[red]✗[/red]"
        console.print(f"    Clip {i+1}  t={ts:6.1f}s  {status}")

        if ok_ref:
            pairs.append((ref, ts))   # store (lossless_ref, timestamp)

    if not pairs:
        console.print("[red]  No clips could be extracted — skipping.[/red]")
        return result

    # ── 2. VMAF probe → fine sweep ───────────────────────────────────────────
    lo, hi = _vmaf_probe_pivot(info, pairs, encoder, workdir)
    # Sweep direction matters for early exit correctness:
    #   AV1:  higher CRF = worse quality → sweep hi→lo (worst first, exit when stable passes appear)
    #   VT:   higher Q   = better quality → sweep lo→hi (worst first, exit when stable passes appear)
    # Both sweep worst→best so that EARLY_EXIT_PASSES consecutive passes = we've entered the good zone.
    fine_qs = list(range(lo, hi + 1))
    if encoder == "svtav1":
        fine_qs = list(reversed(fine_qs))   # AV1: hi CRF first
    if fine_qs:
        sweep_start, sweep_end = fine_qs[0], fine_qs[-1]
        param_label = _quality_param_label(encoder)
        console.print(f"\n[bold]  Sweep[/bold]  "
                      f"[dim]VMAF · all clips  {param_label} {sweep_start}…{sweep_end}  ({len(fine_qs)} steps)[/dim]")
        result.fine = _do_sweep(info, pairs, encoder, fine_qs, workdir, early_exit=True)

    # ── 3. Determine optimal ─────────────────────────────────────────────────
    all_pts = result.all_points
    passing = [p for p in all_pts if p.avg_quality.threshold_met]

    # ── Sanity guards — catch VMAF false positives on lossy/upscaled sources ─
    #  (a) PSNR floor: VMAF can score high on smoothed content while PSNR
    #      reveals real signal loss.  Both are now measured at the same scaled
    #      resolution so the check is meaningful in upscaled mode too.
    #  (b) Bitrate floor: optimal encode < 10 % of source bitrate indicates
    #      VMAF is comparing against an already-degraded upscaled reference.
    src_kbps = info.bitrate_bps / 1000

    if passing:
        if encoder == "svtav1":
            result.optimal_q = max(p.q_value for p in passing)
        else:
            result.optimal_q = min(p.q_value for p in passing)

        opt_pt = next(p for p in all_pts if p.q_value == result.optimal_q)

        # (a) PSNR floor
        if (opt_pt.avg_quality.psnr is not None
                and opt_pt.avg_quality.psnr < PSNR_FLOOR_DB):
            console.print(
                f"\n  [bold red]⚠  Sanity check FAILED — PSNR floor[/bold red]\n"
                f"  Optimal {'CRF' if encoder == 'svtav1' else 'Q'}={result.optimal_q} "
                f"gives PSNR {opt_pt.avg_quality.psnr:.1f} dB < {PSNR_FLOOR_DB} dB floor.\n"
                f"  VMAF may be giving a false reading.  "
                f"Likely cause: source is upscaled or already lossy-encoded.\n"
                f"  [yellow]Use a fixed CRF (e.g. CRF 24–30) instead of VMAF targeting.[/yellow]\n"
            )
            result.optimal_q = None

        # (b) Bitrate floor
        elif src_kbps > 0 and opt_pt.bitrate_kbps < src_kbps * BITRATE_FLOOR_RATIO:
            console.print(
                f"\n  [bold red]⚠  Sanity check FAILED — bitrate floor[/bold red]\n"
                f"  Optimal {'CRF' if encoder == 'svtav1' else 'Q'}={result.optimal_q} "
                f"encodes at {opt_pt.bitrate_kbps:.0f} kbps, "
                f"which is only {opt_pt.bitrate_kbps / src_kbps * 100:.1f}% of source "
                f"({src_kbps:.0f} kbps).\n"
                f"  VMAF is likely fooled by an upscaled or pre-encoded source.\n"
                f"  [yellow]Use a fixed CRF (e.g. CRF 24–30) instead of VMAF targeting.[/yellow]\n"
            )
            result.optimal_q = None
    else:
        result.optimal_q = None

    # Metric name for display
    sample = next((p for p in all_pts if p.avg_quality.vmaf is not None), None)
    result.metric_name = "VMAF" if sample else "SSIM×100"

    # ── Cleanup reference clips ──────────────────────────────────────────────
    for ref, _ts in pairs:
        try:
            ref.unlink()
        except Exception:
            pass

    return result


# ─────────────────────────── HTML report builder ──────────────────────────────

_DARK_BG    = "#0f0f1a"
_CARD_BG    = "#1a1a2e"
_PLOT_BG    = "#16213e"
_GRID       = "#2d4a6e"
_TEXT       = "#e0e0e0"
_ACCENT     = "#7ec8e3"

_STYLE = f"""
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  background: {_DARK_BG};
  color: {_TEXT};
  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  padding: 2.5rem;
  max-width: 1600px;
  margin: auto;
}}
h1 {{ font-size: 2rem; color: {_ACCENT}; margin-bottom: .4rem; }}
.subtitle {{ color: #888; margin-bottom: 2.5rem; font-size: .95rem; }}
h2 {{
  font-size: 1.35rem; color: #a0c8e0;
  border-bottom: 1px solid {_GRID};
  padding-bottom: .4rem; margin: 2.5rem 0 1rem;
}}
.card {{
  background: {_CARD_BG};
  border: 1px solid {_GRID};
  border-radius: 14px;
  padding: 1.2rem;
  margin-bottom: 2.5rem;
  box-shadow: 0 4px 24px rgba(0,0,0,.35);
}}
.enc-label {{
  font-size: .9rem; color: #aaa;
  margin-bottom: .6rem; letter-spacing: .04em;
}}
table {{
  width: 100%; border-collapse: collapse;
  background: {_CARD_BG}; border-radius: 10px; overflow: hidden;
}}
th, td {{ padding: .7rem 1.1rem; text-align: left; border-bottom: 1px solid {_GRID}; }}
th {{ background: #16213e; color: {_ACCENT}; font-weight: 600; }}
tr:hover {{ background: rgba(126,200,227,.04); }}
tr.optimal {{ background: rgba(74,196,100,.07); }}
tr.optimal td.opt-q {{ color: #4ac464; font-weight: 700; }}
.legend {{
  display: flex; flex-wrap: wrap; gap: 1.2rem;
  margin: .8rem 0 1.6rem; font-size: .82rem; color: #aaa;
}}
.li {{ display: flex; align-items: center; gap: .4rem; }}
.dot {{ width: 11px; height: 11px; border-radius: 50%; flex-shrink: 0; }}
.dash {{ width: 22px; height: 3px; border-radius: 2px; flex-shrink: 0; }}
.optimal-badge {{
  display: inline-block;
  background: rgba(74,196,100,.15); color: #4ac464;
  border: 1px solid rgba(74,196,100,.3);
  border-radius: 6px; padding: .15rem .55rem;
  font-size: .78rem; margin-left: .5rem;
}}
footer {{ color: #444; font-size: .75rem; margin-top: 3rem; }}
"""


def build_report(results: List[VideoResult]) -> str:
    """Build a fully self-contained HTML report."""
    figs_html: List[str] = []
    summary_rows: List[Dict] = []

    for res in results:
        pts = res.all_points
        if not pts:
            continue

        is_av1   = res.encoder == "svtav1"
        enc_name = "SVT-AV1" if is_av1 else res.encoder.upper().replace("_", " ")
        x_label  = "CRF  (← better quality at lower values)" if is_av1 \
                   else "Q value  (better quality at higher values →)"

        fine_qs = {p.q_value for p in res.fine}

        f_pts = [p for p in pts if p.q_value in fine_qs]
        opt   = next((p for p in pts if p.q_value == res.optimal_q), None)

        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{"secondary_y": True}, {}],
                   [{},                   {}]],
            subplot_titles=(
                f"VMAF / SSIM / PSNR vs {x_label}",
                f"Encoded file size vs {x_label}",
                f"Bitrate (kbps) vs {x_label}",
                f"VMAF vs Bitrate  (quality/size trade-off)",
            ),
            vertical_spacing=0.16,
            horizontal_spacing=0.12,
        )

        # ── Row 1 Col 1  Quality vs Q  (multi-metric) ───────────────────────
        #
        #  Left  y-axis : VMAF (fine, authoritative) + SSIM×100 (fine, dashed)
        #  Right y-axis : PSNR (dotted) — different scale
        #
        # Fine sweep points — authoritative metrics
        fine_with_vmaf = [p for p in f_pts if p.avg_quality.vmaf is not None]
        fine_with_ssim = [p for p in f_pts if p.avg_quality.ssim is not None]
        all_with_psnr  = [p for p in pts   if p.avg_quality.psnr is not None]

        # VMAF line (fine sweep, left axis)
        if fine_with_vmaf:
            fig.add_trace(
                go.Scatter(
                    x=[p.q_value for p in fine_with_vmaf],
                    y=[p.avg_quality.vmaf for p in fine_with_vmaf],
                    mode="lines+markers",
                    name="VMAF (fine)",
                    marker=dict(size=10, color="#E8A838", symbol="diamond"),
                    line=dict(color="#E8A838", width=2),
                ),
                row=1, col=1, secondary_y=False,
            )

        # SSIM×100 line (fine sweep, left axis, dashed)
        if fine_with_ssim:
            fig.add_trace(
                go.Scatter(
                    x=[p.q_value for p in fine_with_ssim],
                    y=[p.avg_quality.ssim * 100 for p in fine_with_ssim],
                    mode="lines+markers",
                    name="SSIM×100 (fine)",
                    marker=dict(size=8, color="#a78bfa", symbol="circle"),
                    line=dict(color="#a78bfa", width=1.5, dash="dash"),
                ),
                row=1, col=1, secondary_y=False,
            )

        # PSNR line (fine sweep, right axis, dotted)
        if all_with_psnr:
            fig.add_trace(
                go.Scatter(
                    x=[p.q_value for p in all_with_psnr],
                    y=[p.avg_quality.psnr for p in all_with_psnr],
                    mode="lines+markers",
                    name="PSNR dB",
                    marker=dict(size=7, color="#67e8f9", symbol="circle-open"),
                    line=dict(color="#67e8f9", width=1.5, dash="dot"),
                ),
                row=1, col=1, secondary_y=True,
            )


        # VMAF/SSIM lossless threshold (left axis)
        threshold = (effective_vmaf_threshold() if res.metric_name == "VMAF" else SSIM_THRESHOLD * 100)
        fig.add_hline(
            y=threshold, line_dash="dash", line_color="#4ac464",
            annotation_text=f"Lossless threshold  ({threshold})",
            annotation_position="bottom right",
            annotation_font_color="#4ac464",
            row=1, col=1,
            secondary_y=False,
        )

        # Optimal star (left axis)
        if opt and opt.avg_quality.has_authoritative_metric:
            fig.add_trace(
                go.Scatter(
                    x=[opt.q_value], y=[opt.avg_quality.primary],
                    mode="markers",
                    name=f"Optimal  {'CRF' if is_av1 else 'Q'}={opt.q_value}",
                    marker=dict(size=16, color="#ff4d4d", symbol="star"),
                    showlegend=True,
                ),
                row=1, col=1, secondary_y=False,
            )

        # Per-clip variance error bars on VMAF line
        fine_std_vals = []
        for p in f_pts:
            vals = [q.vmaf for q in p.per_clip if q.vmaf is not None]
            if not vals:
                vals = [q.ssim * 100 for q in p.per_clip if q.ssim is not None]
            fine_std_vals.append(statistics.stdev(vals) if len(vals) > 1 else 0)

        if f_pts and fine_std_vals:
            fig.add_trace(
                go.Scatter(
                    x=[p.q_value for p in f_pts],
                    y=[p.avg_quality.primary for p in f_pts],
                    mode="lines",
                    name="Clip variance (±σ)",
                    line=dict(color="rgba(232,168,56,0)"),
                    error_y=dict(
                        type="data", array=fine_std_vals,
                        color="rgba(232,168,56,0.3)", thickness=1.5,
                    ),
                    showlegend=True,
                ),
                row=1, col=1, secondary_y=False,
            )

        # Secondary y-axis label
        fig.update_yaxes(title_text="PSNR (dB)", secondary_y=True, row=1, col=1,
                         gridcolor="rgba(74,144,217,0.15)", zeroline=False)

        # ── Row 1 Col 2  Size vs Q ──────────────────────────────────────────
        fig.add_trace(
            go.Scatter(
                x=[p.q_value for p in pts],
                y=[p.size_bytes / 1024 for p in pts],
                mode="lines+markers",
                name="Size (KB)",
                marker=dict(color="#7BC67E", size=8),
                line=dict(color="#7BC67E", width=2),
                showlegend=False,
            ),
            row=1, col=2,
        )
        if opt:
            fig.add_vline(
                x=opt.q_value, line_dash="dot", line_color="#ff4d4d",
                annotation_text=f"Optimal {'CRF' if is_av1 else 'Q'}={opt.q_value}",
                annotation_font_color="#ff4d4d",
                row=1, col=2,
            )

        # ── Row 2 Col 1  Bitrate vs Q ───────────────────────────────────────
        fig.add_trace(
            go.Scatter(
                x=[p.q_value for p in pts],
                y=[p.bitrate_kbps for p in pts],
                mode="lines+markers",
                name="Bitrate (kbps)",
                marker=dict(color="#E88E8E", size=8),
                line=dict(color="#E88E8E", width=2),
                showlegend=False,
            ),
            row=2, col=1,
        )
        orig_kbps = res.video.bitrate_bps / 1000
        if orig_kbps > 0:
            fig.add_hline(
                y=orig_kbps, line_dash="dot", line_color="#aaa",
                annotation_text=f"Original  {orig_kbps:.0f} kbps",
                annotation_font_color="#aaa",
                row=2, col=1,
            )

        # ── Row 2 Col 2  Quality vs Bitrate scatter ─────────────────────────
        fig.add_trace(
            go.Scatter(
                x=[p.bitrate_kbps for p in pts],
                y=[p.avg_quality.primary for p in pts],
                mode="markers+text",
                text=[str(p.q_value) for p in pts],
                textposition="top center",
                textfont=dict(size=10, color="#aaa"),
                marker=dict(
                    size=11,
                    color=[p.avg_quality.primary for p in pts],
                    colorscale="RdYlGn",
                    cmin=60, cmax=100,
                    showscale=True,
                    colorbar=dict(title=res.metric_name, x=1.02, thickness=14),
                ),
                showlegend=False,
            ),
            row=2, col=2,
        )
        fig.add_hline(
            y=threshold, line_dash="dash", line_color="#4ac464",
            row=2, col=2,
        )

        # ── Layout ──────────────────────────────────────────────────────────
        fig.update_layout(
            height=780,
            template="plotly_dark",
            paper_bgcolor=_CARD_BG,
            plot_bgcolor=_PLOT_BG,
            font=dict(color=_TEXT, size=12),
            legend=dict(
                bgcolor="rgba(0,0,0,.3)",
                bordercolor="#444",
                orientation="h",
                yanchor="bottom", y=1.02,
                xanchor="left", x=0,
            ),
            margin=dict(t=60, b=60, l=60, r=80),
        )
        fig.update_xaxes(gridcolor=_GRID, zeroline=False)
        fig.update_yaxes(gridcolor=_GRID, zeroline=False)
        # Primary left axis: VMAF / SSIM scale
        fig.update_yaxes(title_text=res.metric_name, row=1, col=1, secondary_y=False)
        # Secondary right axis: PSNR — must be set explicitly or the global
        # update_yaxes call above overwrites the label set in the trace section
        fig.update_yaxes(title_text="PSNR (dB)", row=1, col=1, secondary_y=True)
        fig.update_yaxes(title_text="Size (KB)", row=1, col=2)
        fig.update_yaxes(title_text="kbps", row=2, col=1)
        fig.update_yaxes(title_text=res.metric_name, row=2, col=2)
        fig.update_xaxes(title_text="Bitrate (kbps)", row=2, col=2)

        badge = ""
        if opt:
            badge = f'<span class="optimal-badge">★ Optimal {"CRF" if is_av1 else "Q"} = {opt.q_value}</span>'

        div_html = pyo.plot(fig, include_plotlyjs=False, output_type="div")
        figs_html.append(
            f'<div class="card">'
            f'<div class="enc-label">{res.video.path.name}  ·  {enc_name}{badge}</div>'
            f'{div_html}'
            f'</div>'
        )

        # Summary row
        opt_vmaf    = f"{opt.avg_quality.vmaf:.2f}"   if (opt and opt.avg_quality.vmaf is not None) else "—"
        opt_ssim    = f"{opt.avg_quality.ssim:.4f}"   if (opt and opt.avg_quality.ssim is not None) else "—"
        opt_psnr    = f"{opt.avg_quality.psnr:.1f} dB" if (opt and opt.avg_quality.psnr is not None) else "—"
        opt_size    = fmt_bytes(opt.size_bytes) if opt else "—"
        opt_bitrate = f"{opt.bitrate_kbps:.0f} kbps" if opt else "—"
        orig_br     = f"{res.video.bitrate_bps // 1000} kbps"
        savings     = ""
        if opt and res.video.bitrate_bps > 0:
            ratio = 1 - (opt.bitrate_kbps * 1000) / res.video.bitrate_bps
            savings = f"{ratio * 100:+.0f}%"

        summary_rows.append(dict(
            video=res.video.path.name,
            encoder=enc_name,
            optimal_q=(f"CRF={res.optimal_q}" if is_av1 else f"Q={res.optimal_q}") if res.optimal_q is not None else "—",
            vmaf=opt_vmaf,
            ssim=opt_ssim,
            psnr=opt_psnr,
            size=opt_size,
            bitrate=opt_bitrate,
            original=orig_br,
            savings=savings,
            _is_optimal=res.optimal_q is not None,
        ))

    # ── Summary table ────────────────────────────────────────────────────────
    headers = ["Video", "Encoder", "Optimal Q/CRF",
               "VMAF", "SSIM", "PSNR",
               "Size / clip", "Bitrate", "Original bitrate", "Bitrate savings"]
    h_html = "".join(f"<th>{h}</th>" for h in headers)
    r_html = ""
    for row in summary_rows:
        cls = ' class="optimal"' if row["_is_optimal"] else ""
        q_cls = ' class="opt-q"' if row["_is_optimal"] else ""
        r_html += f"<tr{cls}>"
        r_html += f"<td>{row['video']}</td>"
        r_html += f"<td>{row['encoder']}</td>"
        r_html += f"<td{q_cls}>{row['optimal_q']}</td>"
        r_html += f"<td>{row['vmaf']}</td>"
        r_html += f"<td>{row['ssim']}</td>"
        r_html += f"<td>{row['psnr']}</td>"
        r_html += f"<td>{row['size']}</td>"
        r_html += f"<td>{row['bitrate']}</td>"
        r_html += f"<td>{row['original']}</td>"
        r_html += f"<td>{row['savings']}</td>"
        r_html += "</tr>"
    table_html = f"<table><thead><tr>{h_html}</tr></thead><tbody>{r_html}</tbody></table>"

    # ── Assemble HTML ─────────────────────────────────────────────────────────
    plotly_js = pyo.get_plotlyjs()

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>Video Encode Quality Analyzer</title>
<script>{plotly_js}</script>
<style>{_STYLE}</style>
</head>
<body>

<h1>🎬 Video Encode Quality Analyzer</h1>
<p class="subtitle">
  Optimal Q / CRF for visually lossless encoding at minimum file size
  &nbsp;·&nbsp; VMAF ≥ {VMAF_THRESHOLD} &nbsp;·&nbsp; {NUM_CLIPS} complex scenes × {CLIP_DURATION}s each
</p>

<div class="legend">
  <div class="li"><div class="dot" style="background:#67e8f9;border:2px solid #67e8f9;background:transparent"></div>PSNR (right axis)</div>
  <div class="li"><div class="dot" style="background:#E8A838;transform:rotate(45deg)"></div>VMAF (left axis)</div>
  <div class="li"><div class="dot" style="background:#a78bfa"></div>SSIM×100 (left axis)</div>
  <div class="li"><div class="dot" style="background:#ff4d4d"></div>Optimal ★ (VMAF decision)</div>
  <div class="li"><div class="dash" style="background:#4ac464"></div>VMAF lossless threshold</div>
  <div class="li"><div class="dash" style="background:#aaa"></div>Original bitrate</div>
</div>

<h2>📊 Quality vs Compression Charts</h2>
{"".join(figs_html) or "<p>No results.</p>"}

<h2>📋 Final Summary</h2>
{table_html}

<footer>
  Generated by video_quality_analyzer.py &nbsp;·&nbsp;
  VMAF threshold {VMAF_THRESHOLD} (visually lossless) &nbsp;·&nbsp;
  SSIM fallback {SSIM_THRESHOLD}
</footer>
</body>
</html>"""


# ─────────────────────────────── interactive UI ───────────────────────────────

def check_prerequisites() -> dict:
    console.rule("[bold]System check[/bold]")
    if not check_ffmpeg():
        console.print("[red]ffmpeg not found in PATH. Please install ffmpeg first.[/red]")
        sys.exit(1)

    caps = dict(
        vmaf     = has_vmaf(),
        vmaf_4k  = bool(_find_vmaf_4k_model()),
        hevc_vt  = has_encoder("hevc_videotoolbox"),
        h264_vt  = has_encoder("h264_videotoolbox"),
        svtav1   = has_encoder("libsvtav1"),
    )

    def _row(label, ok, note=""):
        icon = "[green]✓[/green]" if ok else "[dim]✗[/dim]"
        note_str = f" [dim]{note}[/dim]" if note else ""
        console.print(f"  {icon}  {label}{note_str}")

    _row("ffmpeg",            True)
    _row("libvmaf (1080p)",   caps["vmaf"],    "(used for sub-4K content)")
    _row("libvmaf (4K model)",caps["vmaf_4k"], "(vmaf_4k_v0.6.1 — required for 4K accuracy)")
    if not caps["vmaf_4k"] and caps["vmaf"]:
        console.print("  [yellow]  ⚠  4K videos will fall back to SSIM — install vmaf_4k model for accurate results[/yellow]")
        console.print("  [dim]     brew install libvmaf  (model is bundled in recent versions)[/dim]")
    _row("hevc_videotoolbox", caps["hevc_vt"], "(macOS only)")
    _row("h264_videotoolbox", caps["h264_vt"], "(macOS only)")
    _row("libsvtav1",         caps["svtav1"])

    return caps


def interactive_menu(videos: List[VideoInfo], caps: dict):
    console.print()

    # ── Show all videos and confirm — no per-video prompting ─────────────────
    # All discovered videos are queued automatically. The user picks encoder,
    # codec, and VMAF target once — the script then runs everything in batch.
    console.print("[bold]Videos queued for analysis:[/bold]")
    for i, v in enumerate(videos, 1):
        hdr = "  [yellow]HDR[/yellow]" if v.has_hdr else ""
        av1 = "  [cyan]AV1 source[/cyan]" if v.codec in ("av1", "libaom-av1", "libsvtav1") else ""
        console.print(
            f"  [cyan]{i}.[/cyan]  {v.path.name}  "
            f"[dim]{v.width}×{v.height}  {v.duration:.0f}s  "
            f"{v.bitrate_bps // 1000}kbps  [{v.codec}]{hdr}[/dim]{av1}"
        )
    console.print()

    confirmed = questionary.confirm(
        f"Analyze all {len(videos)} video(s) with the settings below?",
        default=True,
    ).ask()
    if not confirmed:
        console.print("[yellow]Cancelled — exiting.[/yellow]")
        sys.exit(0)

    selected_videos = videos   # all of them

    # ── Pick encoders ────────────────────────────────────────────────────────
    enc_choices = []
    if caps["hevc_vt"] or caps["h264_vt"]:
        enc_choices.append(questionary.Choice("VideoToolbox  (macOS hardware)", value="videotoolbox"))
    if caps["svtav1"]:
        enc_choices.append(questionary.Choice("SVT-AV1  (CPU, AV1 codec)", value="svtav1"))

    if not enc_choices:
        console.print("[red]No supported encoders found! Need hevc_videotoolbox or libsvtav1.[/red]")
        sys.exit(1)

    selected_encs = questionary.checkbox(
        "Select encoders to benchmark:",
        choices=enc_choices,
        instruction="(Space = toggle  ·  Enter = confirm)",
    ).ask()
    if not selected_encs:
        console.print("[yellow]Nothing selected — exiting.[/yellow]")
        sys.exit(0)

    # ── VideoToolbox codec ───────────────────────────────────────────────────
    vt_codec = None
    if "videotoolbox" in selected_encs:
        vt_options = []
        if caps["hevc_vt"]:
            vt_options.append(questionary.Choice("HEVC / H.265  (hevc_videotoolbox)", value="hevc_videotoolbox"))
        if caps["h264_vt"]:
            vt_options.append(questionary.Choice("H.264  (h264_videotoolbox)", value="h264_videotoolbox"))
        vt_codec = vt_options[0].value if len(vt_options) == 1 else questionary.select(
            "VideoToolbox codec:", choices=vt_options
        ).ask()

    # Expand "videotoolbox" → actual codec name
    encoders: List[str] = []
    for e in selected_encs:
        if e == "videotoolbox":
            encoders.append(vt_codec)
        else:
            encoders.append(e)

    # ── AV1 preset (only when SVT-AV1 is selected) ───────────────────────────
    selected_av1_preset = AV1_PRESET   # default — unchanged if AV1 not selected
    if "svtav1" in selected_encs:
        preset_choices = [
            questionary.Choice(
                title=f"Preset {p:>2}  —  {desc}",
                value=p,
            )
            for p, desc in AV1_PRESET_OPTIONS
        ]
        # Default highlight to preset 6
        default_preset = next(c for c in preset_choices if c.value == 6)
        selected_av1_preset = questionary.select(
            "SVT-AV1 encoding preset:",
            choices=preset_choices,
            default=default_preset,
        ).ask()
        if selected_av1_preset is None:
            console.print("[yellow]Nothing selected — exiting.[/yellow]")
            sys.exit(0)

    # ── Source type ──────────────────────────────────────────────────────────
    # For upscaled or pre-encoded sources, VMAF measured at native 4K resolution
    # gives falsely high scores — the upscaler smooths frames so even aggressive
    # CRF values reproduce the blurry source faithfully.  In upscaled mode we
    # compare both reference and encode downscaled to 1080p, which exposes
    # compression artifacts that the upscaling was masking.
    source_choices = [
        questionary.Choice(
            "Native  —  original capture / lossless / Blu-ray master  "
            "(VMAF measured at source resolution)",
            value=False,
        ),
        questionary.Choice(
            "Upscaled / pre-encoded  —  AI-upscaled, remuxed transcode, "
            "or any already-compressed source  "
            "(VMAF measured at 1080p to expose hidden artifacts)",
            value=True,
        ),
    ]
    source_is_upscaled = questionary.select(
        "Source type:",
        choices=source_choices,
        default=source_choices[0],
    ).ask()
    if source_is_upscaled is None:
        console.print("[yellow]Nothing selected — exiting.[/yellow]")
        sys.exit(0)

    # ── Pick VMAF target ─────────────────────────────────────────────────────
    vmaf_choices = [
        questionary.Choice(
            title=f"VMAF ≥ {score:.0f}  —  {desc}",
            value=score,
        )
        for score, desc in VMAF_TARGET_OPTIONS
    ]
    selected_vmaf = questionary.select(
        "Select quality target (VMAF threshold):",
        choices=vmaf_choices,
        default=vmaf_choices[0],   # 93.0
    ).ask()
    if selected_vmaf is None:
        console.print("[yellow]Nothing selected — exiting.[/yellow]")
        sys.exit(0)

    return selected_videos, encoders, selected_vmaf, selected_av1_preset, source_is_upscaled


# ──────────────────────────────── entry point ─────────────────────────────────

def main():
    console.print(Panel.fit(
        "[bold cyan]Video Encode Quality Analyzer  v1.1[/bold cyan]\n"
        "[dim]VMAF probe → fine sweep (accurate)\n"
        "Finds optimal Q / CRF for visually lossless output at maximum compression[/dim]",
        border_style="cyan",
        padding=(1, 3),
    ))

    # ── Discover video files ─────────────────────────────────────────────────
    cwd = Path.cwd()
    files = sorted(f for f in cwd.iterdir() if f.suffix.lower() in VIDEO_EXTENSIONS)
    if not files:
        console.print(f"[yellow]No video files found in {cwd}[/yellow]")
        sys.exit(0)
    console.print(f"\nFound [bold]{len(files)}[/bold] video file(s) in [dim]{cwd}[/dim]\n")

    # ── Probe ────────────────────────────────────────────────────────────────
    console.rule("[bold]Probing videos[/bold]")
    videos: List[VideoInfo] = []
    for f in files:
        info = probe_video(f)
        if info:
            hdr = "  [yellow]HDR[/yellow]" if info.has_hdr else ""
            console.print(
                f"  {f.name}  "
                f"[dim]{info.width}×{info.height}  {info.duration:.0f}s  "
                f"{info.bitrate_bps // 1000}kbps  [{info.codec}]{hdr}[/dim]"
            )
            videos.append(info)

    if not videos:
        console.print("[red]Could not probe any video files.[/red]")
        sys.exit(1)

    # ── System check + menu ──────────────────────────────────────────────────
    caps = check_prerequisites()
    selected_videos, encoders, vmaf_target, av1_preset, source_is_upscaled = interactive_menu(videos, caps)

    # Apply the user-selected threshold globally
    global VMAF_THRESHOLD, SSIM_THRESHOLD, AV1_PRESET, _upscaled_source_mode
    VMAF_THRESHOLD       = vmaf_target
    SSIM_THRESHOLD       = _VMAF_TO_SSIM.get(vmaf_target, 0.970)
    AV1_PRESET           = av1_preset
    _upscaled_source_mode = source_is_upscaled

    console.print(
        f"\n  [bold green]Target:[/bold green] VMAF ≥ {VMAF_THRESHOLD:.0f}  "
        f"[dim]{next(d for s,d in VMAF_TARGET_OPTIONS if s == VMAF_THRESHOLD)}[/dim]"
    )
    if "svtav1" in encoders:
        preset_desc = next((d for p, d in AV1_PRESET_OPTIONS if p == AV1_PRESET), "")
        console.print(
            f"  [bold green]AV1 preset:[/bold green] {AV1_PRESET}  [dim]{preset_desc}[/dim]"
        )
    if source_is_upscaled:
        console.print(
            "  [bold cyan]Source mode:[/bold cyan] Upscaled / pre-encoded  "
            "[dim](VMAF comparison at 1080p — artifact-aware)[/dim]"
        )
    console.print()

    # ── Run analysis (caffeinate keeps Mac awake for the duration) ───────────
    all_results: List[VideoResult] = []
    workdir = Path(tempfile.mkdtemp(prefix="vqa_"))

    # Start caffeinate so the Mac doesn't sleep mid-analysis.
    # -i = prevent idle sleep, -s = prevent system sleep (when on AC power)
    _caff = None
    if shutil.which("caffeinate"):
        try:
            _caff = subprocess.Popen(["caffeinate", "-is"])
            console.print("  [dim]caffeinate started — display sleep prevented.[/dim]")
        except Exception:
            pass

    try:
        for video in selected_videos:
            for encoder in encoders:
                console.print(Panel(
                    f"[bold]{video.path.name}[/bold]  ·  [cyan]{encoder.upper()}[/cyan]",
                    border_style="blue", expand=False,
                ))

                # Warn upfront if transcoding from AV1 — user should know
                # HEVC is less efficient than AV1, so the output may be
                # larger than the source for equivalent quality, or the
                # VMAF score is measuring fidelity to an already-lossy source.
                if video.codec in ("av1", "libaom-av1", "libsvtav1") and encoder != "svtav1":
                    console.print(
                        "  [yellow]⚠  AV1 source → HEVC transcode[/yellow]  "
                        "[dim]HEVC is less efficient than AV1. Output may be larger\n"
                        "  than source for the same quality. This is expected — you're\n"
                        "  trading codec efficiency for device compatibility.[/dim]"
                    )

                enc_dir = workdir / f"{video.path.stem}_{encoder}"
                enc_dir.mkdir(exist_ok=True)

                res = run_full_analysis(video, encoder, enc_dir)
                all_results.append(res)

                if res.optimal_q is not None:
                    opt = next(p for p in res.all_points if p.q_value == res.optimal_q)
                    orig_kbps = video.bitrate_bps // 1000
                    ratio = 1 - (opt.bitrate_kbps * 1000) / max(video.bitrate_bps, 1)
                    if ratio < 0:
                        size_note = f"[yellow]+{abs(ratio)*100:.0f}% larger than source (AV1→HEVC efficiency gap)[/yellow]"
                    else:
                        size_note = f"[green]{ratio*100:.0f}% smaller than source[/green]"
                    console.print(
                        f"\n  [bold green]★ Optimal  {'CRF' if encoder == 'svtav1' else 'Q'}={res.optimal_q}  "
                        f"{res.metric_name}={opt.avg_quality.primary:.2f}  "
                        f"bitrate={opt.bitrate_kbps:.0f} kbps[/bold green]  "
                        f"[dim](src {orig_kbps} kbps)[/dim]  {size_note}\n"
                    )
                else:
                    console.print(f"\n  [yellow]⚠ Could not determine optimal {'CRF' if encoder == 'svtav1' else 'Q'} for this combination.[/yellow]\n")

    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        if _caff is not None:
            try:
                _caff.terminate()
                _caff.wait(timeout=5)
                console.print("  [dim]caffeinate terminated.[/dim]")
            except Exception:
                pass

    # ── Generate report ───────────────────────────────────────────────────────
    if not all_results:
        console.print("[yellow]No results — nothing to report.[/yellow]")
        return

    console.rule("[bold]Generating report[/bold]")
    html = build_report(all_results)
    out_path = cwd / "video_quality_report.html"
    out_path.write_text(html, encoding="utf-8")
    console.print(f"  [bold green]✓ Report saved →  {out_path}[/bold green]")

    # ── Terminal summary table ────────────────────────────────────────────────
    tbl = Table(title="Final Results", border_style="cyan", title_style="bold cyan")
    tbl.add_column("Video",        style="bold")
    tbl.add_column("Encoder",      style="dim")
    tbl.add_column("Optimal Q/CRF", style="green")
    tbl.add_column("VMAF",         style="cyan")
    tbl.add_column("SSIM",         style="magenta")
    tbl.add_column("PSNR",         style="blue")
    tbl.add_column("Clip bitrate", style="white")
    tbl.add_column("Original",     style="dim")
    tbl.add_column("Savings",      style="yellow")

    for res in all_results:
        enc_label = "SVT-AV1" if res.encoder == "svtav1" else res.encoder.upper()
        is_av1_row = res.encoder == "svtav1"
        orig_kbps = res.video.bitrate_bps // 1000
        if res.optimal_q is not None:
            opt = next(p for p in res.all_points if p.q_value == res.optimal_q)
            ratio = 1 - (opt.bitrate_kbps * 1000) / max(res.video.bitrate_bps, 1)
            vmaf_str = f"{opt.avg_quality.vmaf:.2f}"    if opt.avg_quality.vmaf is not None else "—"
            ssim_str = f"{opt.avg_quality.ssim:.4f}"    if opt.avg_quality.ssim is not None else "—"
            psnr_str = f"{opt.avg_quality.psnr:.1f} dB" if opt.avg_quality.psnr is not None else "—"
            q_label  = f"CRF={res.optimal_q}" if is_av1_row else f"Q={res.optimal_q}"
            tbl.add_row(
                res.video.path.name,
                enc_label,
                q_label,
                vmaf_str,
                ssim_str,
                psnr_str,
                f"{opt.bitrate_kbps:.0f} kbps",
                f"{orig_kbps} kbps",
                f"{ratio * 100:+.0f}%",
            )
        else:
            tbl.add_row(res.video.path.name, enc_label, "—", "—", "—", "—", "—",
                        f"{orig_kbps} kbps", "—")

    console.print()
    console.print(tbl)
    console.print(f"\n[dim]Open  {out_path.name}  in a browser for interactive charts.[/dim]\n")


if __name__ == "__main__":
    main()
