"""NVIDIA, AMD and Intel cannot run on the development machine: exact commands only."""
from pathlib import Path

import pytest

from tests.helpers import make_info
from vqa import encoders
from vqa.encoders.base import build_encode_cmd, encode_warnings

SDR, TEN = make_info(), make_info(bit_depth=10, pix_fmt="yuv420p10le")

NVENC = ["-rc", "vbr", "-cq", "24", "-b:v", "0", "-preset", "p6", "-tune", "hq"]
QSV = ["-global_quality", "24", "-preset", "slow"]
HVC1 = ["-tag:v", "hvc1"]
MAIN10 = ["-profile:v", "main10"]
AMF_QP = ["-rc", "cqp", "-qp_i", "24", "-qp_p", "24"]

# key -> (8-bit args, 8-bit format, 10-bit args, 10-bit format)
COMMANDS = {
    "h264_nvenc": (NVENC, "yuv420p", NVENC, "yuv420p"),
    "hevc_nvenc": (NVENC + HVC1, "yuv420p", NVENC + HVC1 + MAIN10, "p010le"),
    "av1_nvenc": (NVENC, "yuv420p", NVENC, "p010le"),
    "h264_amf": (AMF_QP + ["-qp_b", "24", "-quality", "quality"], "nv12",
                 AMF_QP + ["-qp_b", "24", "-quality", "quality"], "nv12"),
    "hevc_amf": (AMF_QP + ["-quality", "quality"] + HVC1, "nv12",
                 AMF_QP + ["-quality", "quality"] + HVC1, "p010le"),
    "av1_amf": (AMF_QP + ["-quality", "quality"], "nv12",
                AMF_QP + ["-quality", "quality"], "p010le"),
    "h264_qsv": (QSV, "nv12", QSV, "nv12"),
    "hevc_qsv": (QSV + HVC1, "nv12", QSV + HVC1, "p010le"),
    "av1_qsv": (QSV, "nv12", QSV, "p010le"),
}
RANGES = {"nvenc": ("CQ", "nvidia"), "amf": ("QP", "amd"), "qsv": ("ICQ", "intel")}


def full(key, middle, pix_fmt):
    return ["ffmpeg", "-y", "-i", "i", "-map", "0:v:0", "-c:v", key, *middle,
            "-pix_fmt", pix_fmt, "-fps_mode", "passthrough", "-an", "-sn", "o"]


@pytest.mark.parametrize("key", COMMANDS)
def test_commands(key):
    args8, fmt8, args10, fmt10 = COMMANDS[key]
    spec = encoders.get(key)
    assert build_encode_cmd(spec, Path("i"), Path("o"), 24, None, SDR) == full(key, args8, fmt8)
    assert build_encode_cmd(spec, Path("i"), Path("o"), 24, None, TEN) == full(key, args10, fmt10)
    assert bool(encode_warnings(spec, TEN)) == key.startswith("h264")


@pytest.mark.parametrize("key", COMMANDS)
def test_scales_and_families(key):
    spec = encoders.get(key)
    label, family = RANGES[key.split("_")[1]]
    assert (spec.q_label, spec.family, spec.is_hardware) == (label, family, True)
    assert not spec.higher_is_better
    expected = {"av1_nvenc": (10, 51), "av1_amf": (20, 180)}.get(key, (10, 45))
    assert (spec.q_min, spec.q_max) == expected


def test_registry_holds_sixteen_encoders():
    assert len(encoders.all_specs()) == 16
