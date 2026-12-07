import dataclasses
import json
from pathlib import Path

from vqa.models import (ClipScore, ClipWindow, Decision, EncodedClip, RefClip, SweepPoint,
                        VideoInfo, VideoResult)


def sample_result():
    info = VideoInfo(
        path=Path("a.mp4"), duration=6.0, width=640, height=360, fps=30.0, is_vfr=False,
        is_interlaced=False, codec="h264", pix_fmt="yuv420p", bit_depth=8, color_primaries=None,
        color_trc=None, colorspace=None, color_range=None, is_hdr=False,
        video_bitrate_kbps=1000.0, video_bytes=750000, size_bytes=760000)
    window = ClipWindow(index=0, start=0.0, duration=6.0, kind="even", source_bytes=750000)
    score = ClipScore(metric="vmaf", mean=96.0, p1=92.0, p5=93.0, minimum=91.0,
                      harmonic_mean=95.9, psnr=44.0, ssim=0.99, frames=180)
    point = SweepPoint(q=23, c=23, valid=True, invalid_reason=None, clips=[score], mean=96.0,
                       worst_clip_mean=96.0, worst_p5=93.0, psnr=44.0, ssim=0.99,
                       bitrate_kbps=500.0, total_bytes=375000, encode_fps=100.0, passed=True)
    decision = Decision(optimal_q=23, status="found", confidence="high", warnings=[])
    return VideoResult(video=info, encoder_key="x264", preset="slow", metric="vmaf",
                       model="vmaf_v0.6.1", windows=[window], points=[point], decision=decision,
                       recommended_cmd=None, est_full_bytes=None)


def test_result_survives_asdict_and_json():
    data = dataclasses.asdict(sample_result())
    loaded = json.loads(json.dumps(data, default=str))
    assert loaded["video"]["path"] == "a.mp4"
    assert loaded["points"][0]["clips"][0]["p5"] == 93.0


def test_remaining_dataclasses_construct():
    window = ClipWindow(0, 0.0, 8.0, "hard", 0)
    assert RefClip(window, Path("ref.mkv"), 240, 8.0, "yuv420p").frames == 240
    assert EncodedClip(Path("enc.mkv"), 10, 8.0, 240, 1.0).size_bytes == 10
