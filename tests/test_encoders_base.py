from dataclasses import replace
from pathlib import Path

import pytest

from tests.helpers import make_info
from vqa import encoders
from vqa.encoders.base import (EncoderSpec, build_encode_cmd, c_bounds, c_to_q, encode_warnings,
                               q_to_c)

SDR = make_info()
HDR = make_info(bit_depth=10, pix_fmt="yuv420p10le", color_primaries="bt2020",
                color_trc="smpte2084", colorspace="bt2020nc", color_range="tv", is_hdr=True)

# key -> (q, args between "-c:v NAME" and "-pix_fmt")
SOFTWARE = {
    "x264": ("libx264", 23, ["-crf", "23", "-preset", "slow"]),
    "x265": ("libx265", 23, ["-crf", "23", "-preset", "slow", "-tag:v", "hvc1"]),
    "svtav1": ("libsvtav1", 30, ["-crf", "30", "-preset", "6", "-svtav1-params", "tune=0"]),
    "aom": ("libaom-av1", 30, ["-crf", "30", "-b:v", "0", "-cpu-used", "4", "-row-mt", "1"]),
    "vp9": ("libvpx-vp9", 30, ["-crf", "30", "-b:v", "0", "-cpu-used", "2", "-row-mt", "1",
                               "-deadline", "good"]),
}


@pytest.mark.parametrize("key", SOFTWARE)
def test_software_command_8bit(key):
    name, q, middle = SOFTWARE[key]
    cmd = build_encode_cmd(encoders.get(key), Path("in.mkv"), Path("out.mkv"), q, None, SDR)
    assert cmd == ["ffmpeg", "-y", "-i", "in.mkv", "-map", "0:v:0", "-c:v", name, *middle,
                   "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-an", "-sn", "out.mkv"]


@pytest.mark.parametrize("key", SOFTWARE)
def test_software_command_10bit_keeps_colour_tags(key):
    name, q, middle = SOFTWARE[key]
    cmd = build_encode_cmd(encoders.get(key), Path("in.mkv"), Path("out.mkv"), q, None, HDR)
    assert cmd == ["ffmpeg", "-y", "-i", "in.mkv", "-map", "0:v:0", "-c:v", name, *middle,
                   "-pix_fmt", "yuv420p10le", "-color_primaries", "bt2020",
                   "-color_trc", "smpte2084", "-colorspace", "bt2020nc", "-color_range", "tv",
                   "-fps_mode", "passthrough", "-an", "-sn", "out.mkv"]


@pytest.mark.parametrize("key", SOFTWARE)
def test_command_for_the_user_keeps_audio_and_subtitles(key):
    name, q, middle = SOFTWARE[key]
    cmd = build_encode_cmd(encoders.get(key), Path("in.mkv"), Path("out.mkv"), q, None, SDR,
                           for_user=True)
    assert cmd == ["ffmpeg", "-y", "-i", "in.mkv", "-map", "0:V:0", "-map", "0:a?",
                   "-map", "0:s?", "-c:v", name, *middle,
                   "-pix_fmt", "yuv420p", "-c:a", "copy", "-c:s", "copy", "out.mkv"]


def test_explicit_preset_replaces_the_default():
    cmd = build_encode_cmd(encoders.get("x264"), Path("a"), Path("b"), 23, "veryfast", SDR)
    assert cmd[cmd.index("-preset") + 1] == "veryfast"


def test_every_spec_is_consistent():
    for spec in encoders.all_specs():
        for q in (spec.q_min, spec.q_max):
            assert c_to_q(spec, q_to_c(spec, q)) == q
        low, high = c_bounds(spec)
        assert low < high
        assert spec.default_preset in spec.presets or (spec.default_preset is None and not spec.presets)
        assert encoders.get(spec.key) is spec


def test_compression_index_direction():
    lower_better = encoders.get("x264")
    higher_better = replace(lower_better, higher_is_better=True, q_min=30, q_max=100)
    assert c_bounds(lower_better) == (10, 40)
    assert c_bounds(higher_better) == (-100, -30)
    assert q_to_c(higher_better, 70) == -70


def test_8bit_only_encoder_warns_and_uses_8bit_format():
    spec = replace(encoders.get("x264"), pix_fmt_10=None, label="Test encoder")
    cmd = build_encode_cmd(spec, Path("a"), Path("b"), 23, None, HDR)
    assert cmd[cmd.index("-pix_fmt") + 1] == "yuv420p"
    assert encode_warnings(spec, HDR) == [
        "Source is 10-bit but Test encoder is 8-bit only; output will be 8-bit."]
    assert encode_warnings(spec, SDR) == []
    assert encode_warnings(encoders.get("x264"), HDR) == []


def test_unknown_key_is_rejected():
    with pytest.raises(KeyError):
        encoders.get("nope")
