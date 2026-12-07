import json

import pytest

from tests.helpers import encoded_clip, make_info, reference_clip, x264
from vqa.config import Settings
from vqa.ffmpeg import CmdResult, vmaf_backend
from vqa.integrity import alignment_offset, preflight
from vqa.models import ClipWindow, EncodedClip, RefClip

FIXTURES = ["fx_sdr", "fx_portrait", "fx_scope", "fx_10bit", "fx_hdr", "fx_vfr", "fx_interlaced",
            "fx_short", "fx_cover", "fx_weird_name", "fx_static"]


def fake_ref(tmp_path):
    (tmp_path / "ref.mkv").write_bytes(b"r")
    return RefClip(ClipWindow(0, 0, 1, "even", 0), tmp_path / "ref.mkv", 2, 1.0, "yuv420p")


def vmaf_log_run(vmaf, psnr):
    def run(cmd, timeout, cwd=None):
        frames = [{"metrics": {"vmaf": vmaf, "psnr_y": psnr}}] * 2
        (cwd / "vmaf.json").write_text(json.dumps({"frames": frames}))
        return CmdResult(0, "", "", False, 0.0)
    return run


def problems(tmp_path, run, backend="ffmpeg"):
    return preflight(fake_ref(tmp_path), make_info(), Settings(), tmp_path, backend, run=run)


def test_preflight_accepts_a_sound_metric(tmp_path):
    assert problems(tmp_path, vmaf_log_run(97.4, 60.0)) == []
    assert problems(tmp_path, vmaf_log_run(100.0, float("inf"))) == []


@pytest.mark.parametrize("vmaf,psnr,word", [(80.0, 60.0, "80.00"), (99.0, 35.0, "35.0")])
def test_preflight_reports_a_wrong_identity_score(tmp_path, vmaf, psnr, word):
    found = problems(tmp_path, vmaf_log_run(vmaf, psnr))
    assert len(found) == 1 and word in found[0]


def test_preflight_reports_a_failed_measurement(tmp_path):
    run = lambda cmd, timeout, cwd=None: CmdResult(1, "", "boom", False, 0.0)
    assert "could not be measured" in problems(tmp_path, run)[0]


def test_preflight_ssim_threshold(tmp_path):
    def run_with(value):
        def run(cmd, timeout, cwd=None):
            (cwd / "ssim.log").write_text(f"n:1 All:{value} (1)\nn:2 All:{value} (1)\n")
            return CmdResult(0, "", "", False, 0.0)
        return run
    assert problems(tmp_path, run_with(1.0), "none") == []
    assert problems(tmp_path, run_with(0.99), "none")


@pytest.mark.ffmpeg
@pytest.mark.vmaf
@pytest.mark.parametrize("fixture", FIXTURES)
def test_preflight_passes_on_every_fixture(request, tmp_path, fixture):
    info, ref = reference_clip(request.getfixturevalue(fixture), tmp_path)
    assert preflight(ref, info, Settings(), tmp_path, vmaf_backend()) == []


def shifted(ref, target, direction):
    """Same frame count, picture moved by one frame."""
    graph = {1: f"tpad=start=1:start_mode=clone,trim=end_frame={ref.frames}",
             -1: "trim=start_frame=1,setpts=PTS-STARTPTS,tpad=stop=1:stop_mode=clone"}[direction]
    return x264(ref.path, target, 20, "-vf", graph)


@pytest.mark.ffmpeg
@pytest.mark.parametrize("direction", [0, 1, -1])
def test_alignment_offset(fx_sdr, tmp_path, direction):
    _, ref = reference_clip(fx_sdr, tmp_path)
    if direction:
        enc = shifted(ref, tmp_path / "enc.mkv", direction)
    else:
        enc = x264(ref.path, tmp_path / "enc.mkv", 20)
    assert enc.frames == ref.frames
    assert alignment_offset(ref, enc, tmp_path) == direction


@pytest.mark.ffmpeg
def test_static_picture_cannot_be_aligned(fx_static, tmp_path):
    _, ref = reference_clip(fx_static, tmp_path)
    assert alignment_offset(ref, x264(ref.path, tmp_path / "enc.mkv", 20), tmp_path) is None


def test_alignment_failure_is_unknown(tmp_path):
    ref = fake_ref(tmp_path)
    run = lambda cmd, timeout, cwd=None: CmdResult(1, "", "boom", False, 0.0)
    assert alignment_offset(ref, EncodedClip(ref.path, 1, 1.0, 2, 1.0), tmp_path, run=run) is None
