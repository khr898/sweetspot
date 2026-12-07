import sys
from pathlib import Path

import pytest

from vqa import ffmpeg

DATA = Path(__file__).parent / "data"


def test_parse_filters_matches_the_name_column_exactly():
    names = ffmpeg.parse_filters((DATA / "ffmpeg_filters.txt").read_text())
    assert {"ssim", "psnr", "vmafmotion"} <= names
    assert "vmaf" not in names and "libvmaf" not in names
    assert "=" not in names                      # legend lines are not filters


def test_parse_encoders_reads_only_lines_after_separator():
    names = ffmpeg.parse_encoders((DATA / "ffmpeg_encoders.txt").read_text())
    assert {"libx264", "libx265", "libsvtav1", "hevc_videotoolbox"} <= names
    assert "=" not in names and "h264" not in names


def test_run_cmd_returns_output_of_a_failing_command():
    result = ffmpeg.run_cmd(
        [sys.executable, "-c", "import sys; print('out'); sys.exit('bad')"], timeout=10)
    assert (result.returncode, result.stdout.strip(), result.stderr.strip()) == (1, "out", "bad")
    assert not result.timed_out and result.seconds > 0


def test_run_cmd_timeout():
    result = ffmpeg.run_cmd([sys.executable, "-c", "import time; time.sleep(5)"], timeout=1)
    assert result.timed_out and result.returncode == -1
    assert result.seconds < 3


def test_run_cmd_survives_undecodable_output():
    result = ffmpeg.run_cmd(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write(bytes([255, 254]))"], timeout=10)
    assert result.returncode == 0 and result.stdout


def test_run_cmd_missing_executable_raises():
    with pytest.raises(FileNotFoundError):
        ffmpeg.run_cmd(["definitely-not-a-real-tool"], timeout=1)


def test_run_cmd_uses_cwd(tmp_path):
    result = ffmpeg.run_cmd(
        [sys.executable, "-c", "import os; print(os.getcwd())"], timeout=10, cwd=tmp_path)
    assert Path(result.stdout.strip()).resolve() == tmp_path.resolve()


def test_keep_awake_terminates_its_child(monkeypatch):
    events = []

    class FakeProcess:
        def __init__(self, cmd, **kwargs):
            events.append(cmd[0])

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout=None):
            events.append("wait")

    monkeypatch.setattr(ffmpeg.sys, "platform", "darwin")
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: "/usr/bin/caffeinate")
    monkeypatch.setattr(ffmpeg.subprocess, "Popen", FakeProcess)
    with pytest.raises(KeyboardInterrupt):
        with ffmpeg.keep_awake():
            raise KeyboardInterrupt
    assert events == ["/usr/bin/caffeinate", "terminate", "wait"]


def test_keep_awake_does_nothing_elsewhere(monkeypatch):
    monkeypatch.setattr(ffmpeg.sys, "platform", "linux")
    monkeypatch.setattr(ffmpeg.subprocess, "Popen", lambda *a, **k: pytest.fail("started a process"))
    with ffmpeg.keep_awake():
        pass


@pytest.mark.ffmpeg
def test_capabilities_on_this_build():
    assert ffmpeg.has_filter("ssim")
    assert not ffmpeg.has_filter("vmaf")
    assert "libx264" in ffmpeg.listed_encoders()


@pytest.mark.vmaf
def test_vmaf_backend_prefers_the_ffmpeg_filter():
    expected = "ffmpeg" if ffmpeg.has_filter("libvmaf") else "cli"
    assert ffmpeg.vmaf_backend() == expected
