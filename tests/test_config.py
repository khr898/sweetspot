from pathlib import Path

import pytest

from vqa.config import Settings, timeouts


@pytest.mark.parametrize("width,height,factor", [
    (1280, 720, 1), (1920, 1080, 1), (1080, 1920, 1),
    (3840, 2160, 2),      # 8.29 MP
    (4096, 2160, 4),      # 8.85 MP
])
def test_timeouts_scale_with_picture_size(width, height, factor):
    expected = {"ref": 120, "encode_hw": 240, "encode_sw": 900, "metric": 240}
    assert timeouts(width, height, Settings()) == {k: v * factor for k, v in expected.items()}


def test_timeout_scale_multiplies_and_rounds_up():
    got = timeouts(1920, 1080, Settings(timeout_scale=1.001))
    assert got == {"ref": 121, "encode_hw": 241, "encode_sw": 901, "metric": 241}


def test_defaults_match_contract():
    s = Settings()
    assert (s.target_vmaf, s.low_margin, s.ssim_target) == (95.0, 6.0, 0.985)
    assert (s.clip_duration, s.num_clips, s.hard_fraction) == (8.0, 5, 0.6)
    assert (s.mono_tolerance, s.psnr_warn_db, s.bitrate_warn_ratio) == (0.3, 38.0, 0.03)
    assert (s.timeout_scale, s.threads, s.upscaled_source) == (1.0, 0, False)
    assert (s.verify, s.verify_seconds, s.bit_depth, s.film_grain) == (True, 600.0, "source", 0)
    assert (s.workdir, s.resume) == (None, True)
    assert (s.results_path, s.report_path) == (Path("vqa_results.json"), Path("video_quality_report.html"))
