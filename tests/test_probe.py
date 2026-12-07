from pathlib import Path

import pytest

from vqa.ffmpeg import CmdResult
from vqa.probe import probe_video

DATA = Path(__file__).parent / "data"


def probe_recorded(name, returncode=0):
    text = (DATA / f"probe_{name}.json").read_text()
    return probe_video(Path("missing.mp4"),
                       run=lambda cmd, timeout: CmdResult(returncode, text, "", False, 0.0))


def test_plain_file():
    info = probe_recorded("plain")
    assert (info.width, info.height, info.codec, info.pix_fmt, info.bit_depth) == \
        (1920, 1080, "h264", "yuv420p", 8)
    assert info.fps == pytest.approx(29.97, abs=0.001)
    assert not (info.is_vfr or info.is_interlaced or info.is_hdr)
    assert (info.duration, info.video_bitrate_kbps) == (10.0, 8000.0)
    assert (info.video_bytes, info.size_bytes) == (10_000_000, 10_300_000)
    assert info.color_trc is None and info.colorspace is None


def test_not_available_values_do_not_crash():
    info = probe_recorded("na_duration")
    assert info.duration == 12.5
    assert (info.video_bitrate_kbps, info.video_bytes, info.size_bytes) == (0.0, 0, 0)


def test_bitrate_falls_back_to_container_minus_other_streams():
    assert probe_recorded("no_stream_bitrate").video_bitrate_kbps == pytest.approx(8048.0)


def test_bitrate_falls_back_to_bps_tag():
    assert probe_recorded("bps_tag").video_bitrate_kbps == 5000.0


def test_cover_art_is_not_the_video():
    assert probe_recorded("cover_first").width == 1920
    assert probe_recorded("cover_only") is None


@pytest.mark.parametrize("name", ["rotated", "rotate_tag"])
def test_rotation_swaps_display_size(name):
    info = probe_recorded(name)
    assert (info.width, info.height) == (1080, 1920)


def test_bt2020_sdr_curve_is_not_hdr():
    info = probe_recorded("bt2020_sdr")
    assert not info.is_hdr and info.bit_depth == 10


def test_pq_is_hdr_and_keeps_colour_tags():
    info = probe_recorded("pq")
    assert info.is_hdr and info.bit_depth == 10
    assert (info.color_primaries, info.color_trc, info.colorspace, info.color_range) == \
        ("bt2020", "smpte2084", "bt2020nc", "tv")


def test_variable_frame_rate_uses_the_average():
    info = probe_recorded("vfr")
    assert info.is_vfr and info.fps == pytest.approx(29.97)


def test_zero_average_rate_falls_back_and_interlace_is_detected():
    info = probe_recorded("no_avg_rate")
    assert info.fps == pytest.approx(29.97, abs=0.001)
    assert info.is_interlaced and not info.is_vfr


@pytest.mark.parametrize("name", ["no_duration", "empty"])
def test_unusable_files_return_none(name):
    assert probe_recorded(name) is None


def test_failed_or_garbled_probe_returns_none():
    assert probe_recorded("plain", returncode=1) is None
    garbled = lambda cmd, timeout: CmdResult(0, "{ not json", "", False, 0.0)
    assert probe_video(Path("x"), run=garbled) is None


@pytest.mark.ffmpeg
def test_real_cover_fixture(fx_cover):
    info = probe_video(fx_cover)
    assert (info.width, info.height) == (640, 360)
    assert info.size_bytes == fx_cover.stat().st_size


@pytest.mark.ffmpeg
def test_real_fixtures(fx_sdr, fx_vfr, fx_interlaced, fx_hdr, fx_weird_name):
    sdr = probe_video(fx_sdr)
    assert sdr.duration == pytest.approx(6.0, abs=0.1) and sdr.video_bytes > 0
    assert probe_video(fx_vfr).is_vfr
    assert probe_video(fx_interlaced).is_interlaced
    hdr = probe_video(fx_hdr)
    assert hdr.is_hdr and hdr.bit_depth == 10
    assert probe_video(fx_weird_name) is not None
