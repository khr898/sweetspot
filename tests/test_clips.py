from collections import namedtuple

import pytest

from tests.helpers import make_info
from vqa import clips
from vqa.config import Settings
from vqa.ffmpeg import CmdResult
from vqa.models import ClipWindow
from vqa.probe import probe_video

Usage = namedtuple("Usage", "total used free")


def test_disk_check(monkeypatch, tmp_path):
    info = make_info(width=1920, height=1080, fps=30.0)
    needed = 1920 * 1080 * 1.5 * 30 * 8 * 5 * 0.7
    monkeypatch.setattr(clips.shutil, "disk_usage", lambda path: Usage(0, 0, int(needed * 1.6)))
    assert clips.check_disk(tmp_path, info, Settings()) is None
    monkeypatch.setattr(clips.shutil, "disk_usage", lambda path: Usage(0, 0, int(needed * 1.4)))
    message = clips.check_disk(tmp_path, info, Settings())
    assert "GB" in message and str(tmp_path) in message
    # deeper video needs twice the space
    monkeypatch.setattr(clips.shutil, "disk_usage", lambda path: Usage(0, 0, int(needed * 1.6)))
    assert clips.check_disk(tmp_path, make_info(width=1920, height=1080, bit_depth=10),
                            Settings()) is not None


@pytest.mark.parametrize("returncode,timed_out", [(1, False), (-1, True)])
def test_failed_extraction_returns_none(tmp_path, returncode, timed_out):
    run = lambda cmd, timeout: CmdResult(returncode, "", "", timed_out, 0.0)
    window = ClipWindow(0, 0.0, 6.0, "even", 0)
    assert clips.extract_reference(make_info(), window, tmp_path, Settings(), run=run) is None


def extract(source, tmp_path, start=0.0, duration=6.0):
    info = probe_video(source)
    return clips.extract_reference(info, ClipWindow(0, start, duration, "even", 0), tmp_path,
                                   Settings())


@pytest.mark.ffmpeg
def test_whole_file_reference_is_frame_exact(fx_sdr, tmp_path):
    ref = extract(fx_sdr, tmp_path)
    assert (ref.frames, ref.pix_fmt, ref.path) == (180, "yuv420p", tmp_path / "ref.mkv")
    assert ref.duration == pytest.approx(6.0, abs=0.05)
    assert probe_video(ref.path).codec == "ffv1"


@pytest.mark.ffmpeg
def test_window_inside_the_file(fx_sdr, tmp_path):
    assert extract(fx_sdr, tmp_path, start=2.0, duration=2.0).frames == 60


@pytest.mark.ffmpeg
def test_too_few_frames_is_rejected(fx_sdr, tmp_path):
    assert extract(fx_sdr, tmp_path, start=0.0, duration=0.2) is None


@pytest.mark.ffmpeg
def test_10bit_and_hdr_are_preserved(fx_10bit, fx_hdr, tmp_path):
    assert extract(fx_10bit, tmp_path).pix_fmt == "yuv420p10le"
    ref = extract(fx_hdr, tmp_path)
    out = probe_video(ref.path)
    assert (out.color_trc, out.color_primaries, out.bit_depth) == ("smpte2084", "bt2020", 10)


@pytest.mark.ffmpeg
def test_interlaced_source_becomes_progressive(fx_interlaced, tmp_path):
    ref = extract(fx_interlaced, tmp_path)
    assert not probe_video(ref.path).is_interlaced
    assert ref.frames == 180


@pytest.mark.ffmpeg
def test_weird_file_name(fx_weird_name, tmp_path):
    assert extract(fx_weird_name, tmp_path).frames == 180
