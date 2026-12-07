"""The generated video fixtures are what every later tier measures against."""
import json
import subprocess

import pytest

pytestmark = pytest.mark.ffmpeg

# name -> (width, height, pix_fmt)
EXPECTED = {
    "fx_sdr": (640, 360, "yuv420p"),
    "fx_portrait": (360, 640, "yuv420p"),
    "fx_scope": (640, 272, "yuv420p"),
    "fx_10bit": (640, 360, "yuv420p10le"),
    "fx_hdr": (640, 360, "yuv420p10le"),
    "fx_vfr": (640, 360, "yuv420p"),
    "fx_interlaced": (720, 576, "yuv420p"),
    "fx_short": (640, 360, "yuv420p"),
    "fx_cover": (640, 360, "yuv420p"),
    "fx_weird_name": (640, 360, "yuv420p"),
    "fx_static": (640, 360, "yuv420p"),
}


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


@pytest.mark.parametrize("name", EXPECTED)
def test_fixture_has_expected_shape(request, name):
    path = request.getfixturevalue(name)
    assert path.stat().st_size > 0
    video = probe(path)["streams"][0]
    assert (video["width"], video["height"], video["pix_fmt"]) == EXPECTED[name]


def test_hdr_fixture_is_tagged(fx_hdr):
    video = probe(fx_hdr)["streams"][0]
    assert video["color_transfer"] == "smpte2084"
    assert video["color_primaries"] == "bt2020"


def test_vfr_fixture_has_uneven_frame_rate(fx_vfr):
    video = probe(fx_vfr)["streams"][0]
    assert video["avg_frame_rate"] != video["r_frame_rate"]


def test_interlaced_fixture_is_flagged(fx_interlaced):
    assert probe(fx_interlaced)["streams"][0]["field_order"] not in ("progressive", "unknown")


def test_cover_fixture_has_attached_picture(fx_cover):
    streams = probe(fx_cover)["streams"]
    assert [s["disposition"]["attached_pic"] for s in streams] == [0, 1]


def test_short_fixture_is_three_seconds(fx_short):
    assert float(probe(fx_short)["format"]["duration"]) == pytest.approx(3.0, abs=0.1)


def test_weird_name(fx_weird_name):
    assert fx_weird_name.name == "we:ird, 'na[me]=.mp4"
