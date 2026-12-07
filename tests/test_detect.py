from pathlib import Path

import pytest

from vqa import encoders
from vqa.config import Settings
from vqa.encoders.detect import check_encoder, usable_encoders
from vqa.ffmpeg import CmdResult

LISTED = frozenset({"libx264"})


def runner(sizes, failing=None):
    """Fake run_cmd that writes output files of chosen sizes."""
    def run(cmd, timeout, cwd=None):
        target = Path(cmd[-1])
        if failing and target.name == failing:
            return CmdResult(1, "", "first line\nDriver not found\n\n", False, 0.1)
        target.write_bytes(b"x" * sizes.get(target.name, 1))
        return CmdResult(0, "", "", False, 0.1)
    return run


def check(tmp_path, run, key="x264", listed=LISTED):
    return check_encoder(encoders.get(key), tmp_path, Settings(), run=run, listed=listed)


def test_encoder_that_ignores_the_quality_value_is_not_usable(tmp_path):
    status = check(tmp_path, runner({"x264_best.mkv": 1000, "x264_worst.mkv": 1000}))
    assert not status.usable and status.quality_responsive is False
    assert status.reason == "encoder ignores the quality value on this machine"


def test_responsive_encoder_is_usable(tmp_path):
    status = check(tmp_path, runner({"x264_best.mkv": 1500, "x264_worst.mkv": 1000}))
    assert (status.usable, status.reason, status.quality_responsive) == (True, None, True)


def test_failed_test_encode_reports_the_last_error_line(tmp_path):
    status = check(tmp_path, runner({}, failing="x264_best.mkv"))
    assert (status.usable, status.reason, status.quality_responsive) == \
        (False, "Driver not found", None)


def test_encoder_absent_from_the_build(tmp_path):
    status = check(tmp_path, runner({}), key="h264_nvenc")
    assert (status.usable, status.reason) == (False, "not in this ffmpeg build")


@pytest.mark.ffmpeg
def test_real_detection(tmp_path):
    statuses = {s.key: s for s in usable_encoders(tmp_path, Settings())}
    assert len(statuses) == 16
    for key in ("x264", "x265", "svtav1", "aom", "vp9"):
        assert statuses[key].usable, statuses[key].reason
    for spec in encoders.all_specs():
        if spec.family in ("nvidia", "amd", "intel") and not statuses[spec.key].usable:
            assert statuses[spec.key].reason


@pytest.mark.ffmpeg
@pytest.mark.enc_h264_vt
@pytest.mark.enc_hevc_vt
def test_apple_encoders_detected(tmp_path):
    statuses = {s.key: s for s in usable_encoders(tmp_path, Settings())}
    assert statuses["h264_vt"].usable and statuses["hevc_vt"].usable


def test_detection_uses_the_fastest_preset(tmp_path):
    seen = []
    inner = runner({"x264_best.mkv": 2000, "x264_worst.mkv": 1000})

    def run(cmd, timeout, cwd=None):
        seen.append(cmd)
        return inner(cmd, timeout, cwd)

    check(tmp_path, run)
    encodes = [cmd for cmd in seen if "libx264" in cmd]
    assert [cmd[cmd.index("-preset") + 1] for cmd in encodes] == ["veryfast", "veryfast"]


def test_reason_prefers_the_encoders_own_message(tmp_path):
    stderr = ("[libx264 @ 0x7f] Cannot create compression session: -12908\n"
              "[libx264 @ 0x7f] The hardware encoder may be busy, or not supported.\n"
              "[vost#0:0 @ 0x1] Task finished with error\nConversion failed!\n")

    def run(cmd, timeout, cwd=None):
        Path(cmd[-1]).write_bytes(b"x")
        return CmdResult(1 if "libx264" in cmd else 0, "", stderr, False, 0.1)

    assert check(tmp_path, run).reason == "The hardware encoder may be busy, or not supported."
