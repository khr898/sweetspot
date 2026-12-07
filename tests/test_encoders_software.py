import pytest

from tests.encoder_checks import (check_every_preset, check_output_format,
                                  check_rate_control_and_quality, keyed)

KEYS = ["x264", "x265", "svtav1", "aom", "vp9"]
pytestmark = pytest.mark.ffmpeg


@pytest.mark.vmaf
@pytest.mark.parametrize("key", keyed(KEYS))
def test_quality_value_controls_size_and_quality(key, tmp_path):
    check_rate_control_and_quality(key, tmp_path)


@pytest.mark.parametrize("key", keyed(KEYS))
def test_8bit_output(key, fx_sdr, tmp_path):
    check_output_format(key, fx_sdr, "yuv420p", tmp_path)


@pytest.mark.parametrize("key", keyed(KEYS))
def test_10bit_output_stays_10bit(key, fx_10bit, tmp_path):
    check_output_format(key, fx_10bit, "yuv420p10le", tmp_path)


@pytest.mark.parametrize("key", keyed(KEYS))
def test_all_presets_work(key, tmp_path):
    check_every_preset(key, tmp_path)
