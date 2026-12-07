import json
import re
from pathlib import Path

import pytest

from vqa.config import Settings
from vqa.metrics import _parse_ssim_log, build_filter_graph, metric_geometry, parse_vmaf_log

DATA = Path(__file__).parent / "data"
HD, UHD = "vmaf_v0.6.1", "vmaf_4k_v0.6.1"


@pytest.mark.parametrize("size,expected", [
    ((1920, 1080), (1920, 1080, HD)),
    ((1280, 720), (1920, 1080, HD)),
    ((1080, 1920), (1080, 1920, HD)),
    ((1920, 800), (1920, 800, HD)),
    ((3840, 2160), (3840, 2160, UHD)),
    ((2560, 1440), (3840, 2160, UHD)),
    ((2160, 3840), (2160, 3840, UHD)),
    ((4096, 1716), (3840, 1608, UHD)),
    ((640, 360), (1920, 1080, HD)),
])
def test_geometry(size, expected):
    assert metric_geometry(*size, Settings()) == expected


def test_upscaled_source_mode_forces_the_1080p_box():
    assert metric_geometry(3840, 2160, Settings(upscaled_source=True)) == (1920, 1080, HD)


@pytest.mark.parametrize("size", [(641, 361), (1919, 817), (333, 999), (5000, 301)])
def test_geometry_is_always_even(size):
    width, height, _ = metric_geometry(*size, Settings())
    assert width % 2 == 0 and height % 2 == 0


def test_filter_graph_treats_both_inputs_alike():
    assert build_filter_graph(1920, 1080, "yuv420p10le") == (
        "[0:v]setpts=PTS-STARTPTS,scale=1920:1080:flags=bicubic,format=yuv420p10le[dist];"
        "[1:v]setpts=PTS-STARTPTS,scale=1920:1080:flags=bicubic,format=yuv420p10le[ref]")


def write(tmp_path, data):
    path = tmp_path / "vmaf.json"
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def frames(*values, **extra):
    return {"frames": [{"frameNum": i, "metrics": {"vmaf": v, **extra}}
                       for i, v in enumerate(values)]}


def test_statistics(tmp_path):
    values = list(range(100, 59, -1))                      # 100 .. 60, 41 frames
    score = parse_vmaf_log(write(tmp_path, frames(*values, psnr_y=40.0, float_ssim=0.98)))
    assert (score.metric, score.frames) == ("vmaf", 41)
    assert score.mean == 80.0 and score.minimum == 60.0
    assert score.p5 == 62.0                                 # sorted[floor(0.05 * 40)]
    assert score.p1 == 60.0                                 # sorted[floor(0.01 * 40)]
    assert score.harmonic_mean == pytest.approx(41 / sum(1 / (v + 1) for v in values) - 1)
    assert (score.psnr, score.ssim) == (40.0, 0.98)


def test_missing_psnr_and_ssim_are_none(tmp_path):
    score = parse_vmaf_log(write(tmp_path, frames(90.0)))
    assert score.psnr is None and score.ssim is None


def test_recorded_cli_log():
    raw = json.loads((DATA / "vmaf_cli.json").read_text())
    score = parse_vmaf_log(DATA / "vmaf_cli.json")
    values = [f["metrics"]["vmaf"] for f in raw["frames"]]
    assert score.frames == 30 and score.mean == pytest.approx(sum(values) / 30)
    assert score.psnr > 20 and 0 < score.ssim <= 1


def test_recorded_ffmpeg_log():
    path = DATA / "vmaf_ffmpeg.json"
    if not path.is_file():
        pytest.skip("TODO: no ffmpeg libvmaf backend on the development machine to record from")
    assert parse_vmaf_log(path).frames > 0


@pytest.mark.parametrize("data", [
    {}, {"frames": []}, {"frames": [{"metrics": {"psnr_y": 1}}]}, {"frames": [{}]},
    '{"frames": [{"metrics": {"vmaf": 9', "", {"frames": [{"metrics": {"vmaf": "high"}}]},
])
def test_incomplete_logs_are_rejected(tmp_path, data):
    with pytest.raises(ValueError):
        parse_vmaf_log(write(tmp_path, data))


def test_missing_log_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        parse_vmaf_log(tmp_path / "nothing.json")


def test_no_model_file_paths_in_the_package():
    for source in Path("vqa").rglob("*.py"):
        assert not re.search(r"model\s*=\s*path|\.pkl|/share/(model|libvmaf)", source.read_text()), source


def test_the_ssim_log_is_read_on_the_same_0_to_100_scale(tmp_path):
    log = tmp_path / "ssim.log"
    log.write_text("n:1 Y:0.99 All:0.980000 (17.0)\nn:2 Y:0.99 All:0.990000 (20.0)\n")
    score = _parse_ssim_log(log)
    assert (score.metric, score.frames, round(score.mean, 2)) == ("ssim", 2, 98.5)


@pytest.mark.parametrize("text", [None, "", "no scores here\n"])
def test_a_missing_or_empty_ssim_log_is_not_a_score(tmp_path, text):
    log = tmp_path / "ssim.log"
    if text is not None:
        log.write_text(text)
    with pytest.raises(ValueError):
        _parse_ssim_log(log)
