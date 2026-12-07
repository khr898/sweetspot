"""measure(): a failed, truncated or short reading is never turned into a number (FI3)."""
import json
from pathlib import Path

import pytest

from tests.helpers import make_info, reference_clip, x264
from vqa.config import Settings
from vqa.ffmpeg import CmdResult, vmaf_backend
from vqa.metrics import measure
from vqa.models import ClipWindow, EncodedClip, RefClip


def clips(tmp_path, ref_frames=3, enc_frames=3):
    (tmp_path / "ref.mkv").write_bytes(b"r")
    (tmp_path / "enc.mkv").write_bytes(b"e")
    ref = RefClip(ClipWindow(0, 0, 1, "even", 0), tmp_path / "ref.mkv", ref_frames, 1.0, "yuv420p")
    return ref, EncodedClip(tmp_path / "enc.mkv", 1, 1.0, enc_frames, 1.0)


def log_of(n):
    return json.dumps({"frames": [{"metrics": {"vmaf": 90.0}} for _ in range(n)]})


def fake_run(log=None, returncode=0, timed_out=False, name="vmaf.json", seen=None):
    def run(cmd, timeout, cwd=None):
        if seen is not None:
            seen.append((cmd, timeout, cwd))
        if log is not None:
            (cwd / name).write_text(log)
        return CmdResult(returncode, "", "", timed_out, 0.0)
    return run


def reading(tmp_path, run, backend="ffmpeg", **frames):
    ref, enc = clips(tmp_path, **frames)
    return measure(ref, enc, make_info(), Settings(), tmp_path, backend, run=run)


def test_good_log_is_read_and_removed(tmp_path):
    seen = []
    assert reading(tmp_path, fake_run(log_of(3), seen=seen)).mean == 90.0
    assert not (tmp_path / "vmaf.json").exists()
    cmd, timeout, cwd = seen[0]
    graph = cmd[cmd.index("-lavfi") + 1]
    assert "model=version=vmaf_v0.6.1" in graph and "log_path=vmaf.json" in graph
    assert (cmd[cmd.index("-i") + 1], cwd, timeout) == ("enc.mkv", tmp_path, 240)


def test_frame_count_mismatch_is_not_measured(tmp_path):
    run = lambda *a, **k: pytest.fail("must not run")
    assert reading(tmp_path, run, enc_frames=2) is None


@pytest.mark.parametrize("run", [
    fake_run(""),                                  # empty log
    fake_run(log_of(3)[:40]),                      # truncated log
    fake_run(log_of(2)),                           # fewer frames than the clip
    fake_run(log_of(3), returncode=1),             # failed process
    fake_run(log_of(3), returncode=-1, timed_out=True),
    fake_run(None),                                # nothing written
])
def test_fi3_bad_readings_return_none(tmp_path, run):
    assert reading(tmp_path, run) is None
    assert not (tmp_path / "vmaf.json").exists()


def test_stale_log_is_never_reused(tmp_path):
    (tmp_path / "vmaf.json").write_text(log_of(3))
    assert reading(tmp_path, fake_run(None)) is None


def test_cli_backend_rejects_a_failed_decoder(tmp_path):
    """The clips are not real video, so the ffmpeg writers fail."""
    assert reading(tmp_path, fake_run(log_of(3)), backend="cli") is None
    assert not list(tmp_path.glob("*.y4m"))


def test_ssim_log(tmp_path):
    lines = "".join(f"n:{i} Y:0.9 U:0.9 V:0.9 All:{v} (20.0)\n"
                    for i, v in enumerate((0.99, 0.98, 0.97), 1))
    got = reading(tmp_path, fake_run(lines, name="ssim.log"), backend="none")
    assert (got.metric, got.frames, got.psnr) == ("ssim", 3, None)
    assert got.mean == pytest.approx(98.0) and got.minimum == pytest.approx(97.0)
    assert got.ssim == pytest.approx(0.98)


def test_short_ssim_log_returns_none(tmp_path):
    assert reading(tmp_path, fake_run("n:1 All:0.9 (1)\n", name="ssim.log"), backend="none") is None


def measured(source, tmp_path, backend):
    info, ref = reference_clip(source, tmp_path)
    enc = x264(ref.path, tmp_path / "enc.mkv", 28)
    got = measure(ref, enc, info, Settings(), tmp_path, backend)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["enc.mkv", "ref.mkv"]
    return got


@pytest.mark.ffmpeg
@pytest.mark.vmaf
@pytest.mark.parametrize("fixture", ["fx_weird_name", "fx_10bit", "fx_vfr", "fx_portrait"])
def test_real_clips(request, tmp_path, fixture):
    got = measured(request.getfixturevalue(fixture), tmp_path, vmaf_backend())
    assert got.metric == "vmaf" and 20 < got.mean <= 100


@pytest.mark.ffmpeg
def test_real_ssim_fallback(fx_sdr, tmp_path):
    got = measured(fx_sdr, tmp_path, "none")
    assert got.metric == "ssim" and 50 < got.mean <= 100


@pytest.mark.ffmpeg
@pytest.mark.vmaf
def test_temp_files_work_without_named_pipes(fx_sdr, tmp_path, monkeypatch):
    if vmaf_backend() != "cli":
        pytest.skip("only the vmaf tool backend uses pipes")
    from vqa import metrics
    monkeypatch.delattr(metrics.os, "mkfifo")
    assert measured(fx_sdr, tmp_path, "cli").mean > 20
