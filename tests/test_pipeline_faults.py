"""A failed or doubtful step never yields a number (FI1, FI2, FI4, FI6, FI7)."""
import pytest

from tests.fake_tools import FakeTools
from tests.helpers import make_info
from vqa import encoders
from vqa.config import Settings
from vqa.pipeline import analyse_video

X264 = encoders.get("x264")


@pytest.fixture
def tools():
    return FakeTools()


@pytest.fixture
def settings(tmp_path):
    return Settings(results_path=tmp_path / "results.json", workdir=tmp_path / "work")


def info_for(tmp_path):
    source = tmp_path / "My Holiday.mp4"
    source.write_bytes(b"source")
    return make_info(path=source, duration=600.0, size_bytes=6)


def analyse(tmp_path, tools, settings, **kw):
    return analyse_video(info_for(tmp_path), X264, None, settings, "ffmpeg", run=tools, **kw)


def only_invalid_point(result):
    assert (result.decision.status, result.decision.optimal_q) == ("failed", None)
    assert len(result.points) == 1 and not result.points[0].valid
    point = result.points[0]
    assert (point.mean, point.bitrate_kbps, point.total_bytes) == (0, 0, 0) and not point.passed
    return point.invalid_reason


def test_clean_run_finds_the_optimum(tmp_path, tools, settings):
    result = analyse(tmp_path, tools, settings)
    assert (result.decision.status, result.decision.optimal_q) == ("found", 20)
    assert result.decision.confidence == "high"
    assert (result.metric, result.model, result.preset) == ("vmaf", "vmaf_v0.6.1", "slow")
    assert len(result.windows) == 5 and all(len(p.clips) == 5 for p in result.points)
    assert not list((tmp_path / "work").iterdir()), "work files must be removed"


def test_work_paths_never_contain_the_file_name(tmp_path, tools, settings):
    analyse(tmp_path, tools, settings)
    outputs = [cmd[-1] for cmd in tools.calls if cmd[-1].endswith(".mkv")]
    assert outputs and all("Holiday" not in path for path in outputs)
    assert any("v001_x264/clip00/" in path for path in outputs)


def test_encodes_read_the_reference_not_the_source(tmp_path, tools, settings):
    analyse(tmp_path, tools, settings)
    for cmd in tools.calls:
        if "libx264" in cmd:
            assert cmd[cmd.index("-i") + 1].endswith("ref.mkv")


def test_fi1_failed_encode_invalidates_the_point(tmp_path, tools, settings):
    tools.fail = lambda kind, clip, q: "error" if (kind, clip) == ("encode", "clip02") else None
    reason = only_invalid_point(analyse(tmp_path, tools, settings))
    assert "clip 3" in reason and "broke badly" in reason
    assert [clip for clip, _ in tools.encodes] == ["clip00", "clip01", "clip02"]


def test_fi2_failed_metric_is_retried_once_and_never_replaced(tmp_path, tools, settings):
    tools.fail = lambda kind, clip, q: "error" if (kind, clip) == ("measure", "clip01") else None
    reason = only_invalid_point(analyse(tmp_path, tools, settings))
    assert "clip 2" in reason and "measured" in reason
    assert tools.measures == 3                      # clip 1, then clip 2 twice
    assert not any("ssim=" in " ".join(cmd) for cmd in tools.calls)


def test_fi4_missing_frame_invalidates_the_point(tmp_path, tools, settings):
    tools.enc_frames = lambda clip: 99
    reason = only_invalid_point(analyse(tmp_path, tools, settings))
    assert "frame count" in reason and tools.measures == 0


def test_shifted_frames_invalidate_the_point(tmp_path, tools, settings):
    tools.align_offset = 1
    reason = only_invalid_point(analyse(tmp_path, tools, settings))
    assert "frame alignment" in reason and tools.measures == 0


def test_alignment_is_checked_on_the_first_point_only(tmp_path, tools, settings):
    analyse(tmp_path, tools, settings)
    checks = [" ".join(cmd) for cmd in tools.calls if "[d][r]psnr" in " ".join(cmd)]
    assert len([c for c in checks if "/verify/" not in c]) == 5 * 3
    assert len([c for c in checks if "/verify/" in c]) == 3, "the long encode is checked too"


@pytest.mark.parametrize("kind", ["encode", "measure"])
def test_fi6_timeout_is_named_in_the_reason(tmp_path, tools, settings, kind):
    tools.fail = lambda k, clip, q: "timeout" if k == kind else None
    reason = only_invalid_point(analyse(tmp_path, tools, settings))
    expected = {"encode": 900, "measure": 240}[kind]
    assert f"timed out after {expected} s" in reason


def test_fi6_reference_timeout_is_reported(tmp_path, tools, settings):
    tools.fail = lambda kind, clip, q: "timeout" if kind == "reference" else None
    result = analyse(tmp_path, tools, settings)
    assert (result.decision.status, result.points) == ("failed", [])
    assert any("timed out after 120 s" in w for w in result.decision.warnings)


def test_one_unusable_window_is_dropped_with_a_warning(tmp_path, tools, settings):
    tools.fail = lambda kind, clip, q: "error" if (kind, clip) == ("reference", "clip04") else None
    result = analyse(tmp_path, tools, settings)
    assert result.decision.optimal_q == 20 and len(result.windows) == 4
    assert any("4 of 5" in w for w in result.decision.warnings)


def test_fi7_every_point_invalid(tmp_path, tools, settings):
    tools.fail = lambda kind, clip, q: "error" if kind == "encode" else None
    only_invalid_point(analyse(tmp_path, tools, settings))


def test_failed_preflight_stops_before_any_encode(tmp_path, tools, settings):
    tools.identity = 50.0
    result = analyse(tmp_path, tools, settings)
    assert (result.decision.status, result.points, tools.encodes) == ("failed", [], [])
    assert any("compared with itself" in w for w in result.decision.warnings)


def test_progress_callback_sees_every_new_point(tmp_path, tools, settings):
    seen = []
    result = analyse(tmp_path, tools, settings, on_point=seen.append)
    assert [p.q for p in seen] == [p.q for p in result.points]
