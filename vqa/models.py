"""Data shared by all modules. Seconds are float, bytes int, bitrate kbps float."""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class VideoInfo:
    path: Path
    duration: float
    width: int                  # display size, rotation applied
    height: int
    fps: float                  # avg_frame_rate
    is_vfr: bool
    is_interlaced: bool
    codec: str
    pix_fmt: str
    bit_depth: int              # 8, 10 or 12
    color_primaries: str | None
    color_trc: str | None
    colorspace: str | None
    color_range: str | None
    is_hdr: bool
    video_bitrate_kbps: float   # video stream only, 0.0 if unknown
    video_bytes: int            # video stream only, 0 if unknown
    size_bytes: int             # whole file
    subtitle_codecs: list[str] = field(default_factory=list)  # in stream order


@dataclass
class ClipWindow:
    index: int
    start: float
    duration: float
    kind: str                   # "hard" | "typical" | "even"
    source_bytes: int           # source video bytes inside this window, 0 if unknown


@dataclass
class RefClip:
    window: ClipWindow
    path: Path
    frames: int
    duration: float
    pix_fmt: str


@dataclass
class ClipScore:
    metric: str                 # "vmaf" | "ssim"
    mean: float                 # VMAF scale, or SSIM x 100
    p1: float
    p5: float
    minimum: float
    harmonic_mean: float
    psnr: float | None
    ssim: float | None
    frames: int


@dataclass
class EncodedClip:
    path: Path
    size_bytes: int
    duration: float
    frames: int
    encode_seconds: float


@dataclass
class SweepPoint:
    q: int
    c: int
    valid: bool
    invalid_reason: str | None
    clips: list[ClipScore]
    mean: float
    worst_clip_mean: float
    worst_p5: float
    psnr: float | None
    ssim: float | None
    bitrate_kbps: float         # sum(bytes) * 8 / sum(duration) / 1000 over all clips
    total_bytes: int
    encode_fps: float
    passed: bool


@dataclass
class Decision:
    optimal_q: int | None
    status: str                 # "found" | "unreachable" | "range_limited" | "failed"
    confidence: str             # "high" | "medium" | "low"
    warnings: list[str]


@dataclass
class VideoResult:
    video: VideoInfo
    encoder_key: str
    preset: str | None
    metric: str
    model: str | None
    windows: list[ClipWindow]
    points: list[SweepPoint]
    decision: Decision
    recommended_cmd: str | None
    est_full_bytes: int | None
    fingerprint: str = ""        # identifies the file and settings, for resume
    settings: dict = field(default_factory=dict)  # what this result was measured with
    verified: bool = False       # the recommendation passed on a longer stretch
    verified_mean: float | None = None  # readings of the last verification encode
    verified_p5: float | None = None
