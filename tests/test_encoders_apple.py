from pathlib import Path

import pytest

from tests.encoder_checks import check_output_format, check_rate_control_and_quality, keyed
from tests.helpers import make_info
from vqa import encoders
from vqa.encoders.base import build_encode_cmd, c_bounds, encode_warnings

KEYS = ["h264_vt", "hevc_vt"]
TEN = make_info(bit_depth=10, pix_fmt="yuv420p10le")


def command(key, info):
    return build_encode_cmd(encoders.get(key), Path("i"), Path("o"), 65, None, info)


def expected(name, pix_fmt, *middle):
    return ["ffmpeg", "-y", "-i", "i", "-map", "0:v:0", "-c:v", name, "-q:v", "65", *middle,
            "-pix_fmt", pix_fmt, "-fps_mode", "passthrough", "-an", "-sn", "o"]


def test_h264_vt_commands():
    assert command("h264_vt", make_info()) == expected("h264_videotoolbox", "yuv420p")
    assert command("h264_vt", TEN) == expected("h264_videotoolbox", "yuv420p")


def test_hevc_vt_commands():
    assert command("hevc_vt", make_info()) == \
        expected("hevc_videotoolbox", "yuv420p", "-tag:v", "hvc1")
    assert command("hevc_vt", TEN) == \
        expected("hevc_videotoolbox", "p010le", "-tag:v", "hvc1", "-profile:v", "main10")


@pytest.mark.parametrize("key", KEYS)
def test_higher_q_is_better_and_range_is_wide(key):
    spec = encoders.get(key)
    assert spec.higher_is_better and spec.q_label == "Q" and spec.is_hardware
    assert c_bounds(spec) == (-100, -30)


def test_only_h264_vt_warns_about_10bit():
    assert encode_warnings(encoders.get("h264_vt"), TEN)
    assert not encode_warnings(encoders.get("hevc_vt"), TEN)


@pytest.mark.ffmpeg
@pytest.mark.vmaf
@pytest.mark.parametrize("key", keyed(KEYS))
def test_quality_value_controls_size_and_quality(key, tmp_path):
    check_rate_control_and_quality(key, tmp_path)


@pytest.mark.ffmpeg
@pytest.mark.parametrize("key", keyed(KEYS))
def test_8bit_output(key, fx_sdr, tmp_path):
    check_output_format(key, fx_sdr, "yuv420p", tmp_path)


@pytest.mark.ffmpeg
@pytest.mark.parametrize("key,pix_fmt", [
    pytest.param("hevc_vt", "yuv420p10le", marks=pytest.mark.enc_hevc_vt),
    pytest.param("h264_vt", "yuv420p", marks=pytest.mark.enc_h264_vt),
])
def test_10bit_source(key, pix_fmt, fx_10bit, tmp_path):
    check_output_format(key, fx_10bit, pix_fmt, tmp_path)
