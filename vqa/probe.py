"""Read what the rest of the tool needs to know about a source video."""
import json
from pathlib import Path

from .ffmpeg import run_cmd
from .models import VideoInfo

_HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}   # bt2020-10/12 are SDR curves


def _number(value) -> float:
    """ffprobe writes "N/A" or omits fields it does not know; treat both as 0."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number > 0 else 0.0


def _rate(value) -> float:
    numerator, _, denominator = str(value or "").partition("/")
    bottom = _number(denominator or 1)
    return _number(numerator) / bottom if bottom else 0.0


def _tag(stream: dict, key: str) -> str | None:
    value = stream.get(key)
    return None if value in (None, "", "unknown") else value


def _rotation(stream: dict) -> int:
    for data in stream.get("side_data_list", []):
        if "rotation" in data:
            return int(data["rotation"])
    return int(float(stream.get("tags", {}).get("rotate", 0)))


def _bit_depth(stream: dict) -> int:
    declared = int(_number(stream.get("bits_per_raw_sample")))
    if declared:
        return declared
    pix_fmt = stream.get("pix_fmt", "")
    return 10 if "10" in pix_fmt else 12 if "12" in pix_fmt else 8


def _video_kbps(stream: dict, streams: list[dict], fmt: dict) -> float:
    direct = _number(stream.get("bit_rate")) or _number(stream.get("tags", {}).get("BPS"))
    if direct:
        return direct / 1000
    total = _number(fmt.get("bit_rate"))
    others = sum(_number(s.get("bit_rate")) for s in streams if s is not stream)
    return max(total - others, 0.0) / 1000


def probe_video(path: Path, run=run_cmd) -> VideoInfo | None:
    """None means the file has no usable video stream or duration."""
    result = run(["ffprobe", "-v", "error", "-print_format", "json",
                  "-show_streams", "-show_format", str(path)], timeout=60)
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None

    streams, fmt = data.get("streams", []), data.get("format", {})
    stream = next((s for s in streams if s.get("codec_type") == "video"
                   and s.get("disposition", {}).get("attached_pic") != 1), None)
    if stream is None:
        return None
    width, height = int(_number(stream.get("width"))), int(_number(stream.get("height")))
    duration = _number(fmt.get("duration")) or _number(stream.get("duration"))
    if not (width and height and duration):
        return None
    if abs(_rotation(stream)) % 180 == 90:
        width, height = height, width

    average, nominal = _rate(stream.get("avg_frame_rate")), _rate(stream.get("r_frame_rate"))
    kbps = _video_kbps(stream, streams, fmt)
    size = _number(fmt.get("size")) or (path.stat().st_size if path.is_file() else 0)
    transfer = _tag(stream, "color_transfer")

    return VideoInfo(
        path=path,
        duration=duration,
        width=width,
        height=height,
        fps=average or nominal,
        is_vfr=bool(average and nominal and abs(average - nominal) > 0.01 * nominal),
        is_interlaced=stream.get("field_order", "unknown") not in ("progressive", "unknown"),
        codec=stream.get("codec_name", "unknown"),
        pix_fmt=stream.get("pix_fmt", "unknown"),
        bit_depth=_bit_depth(stream),
        color_primaries=_tag(stream, "color_primaries"),
        color_trc=transfer,
        colorspace=_tag(stream, "color_space"),
        color_range=_tag(stream, "color_range"),
        is_hdr=transfer in _HDR_TRANSFERS,
        video_bitrate_kbps=kbps,
        video_bytes=int(kbps * 1000 / 8 * duration),
        size_bytes=int(size),
        subtitle_codecs=[s.get("codec_name", "unknown") for s in streams
                         if s.get("codec_type") == "subtitle"],
    )
