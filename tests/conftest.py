"""Shared fixtures. Videos are generated at test time and never committed."""
import shutil
import sys
import subprocess
import tempfile
from pathlib import Path

import pytest

from vqa import encoders
from vqa.config import Settings
from vqa.encoders.detect import check_encoder

GOLDEN_DATA = Path(__file__).parent / "golden" / "data"

# Colour bars with motion plus temporal noise, so encoders have texture to work on.
_PICTURE = "testsrc2=size={size}:rate=30:duration={duration},noise=alls=12:allf=t"


def _output(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def _available_tools():
    return {name: shutil.which(name) is not None for name in ("ffmpeg", "ffprobe", "vmaf")}


def _listed(flag):
    """Names from the second column of `ffmpeg -filters`."""
    if shutil.which("ffmpeg") is None:
        return set()
    lines = _output(["ffmpeg", "-hide_banner", flag]).splitlines()
    return {parts[1] for parts in (line.split() for line in lines) if len(parts) > 1}


def _encoder_reason(key, workdir):
    """Why an encoder cannot be used here, or None when it works."""
    if shutil.which("ffmpeg") is None:
        return "ffmpeg not found on PATH"
    status = check_encoder(encoders.get(key), workdir, Settings())
    return None if status.usable else f"encoder {key} is not usable here: {status.reason}"


def pytest_collection_modifyitems(config, items):
    have = _available_tools()
    has_vmaf = have["vmaf"] or "libvmaf" in _listed("-filters")
    has_golden = GOLDEN_DATA.is_dir() and any(GOLDEN_DATA.iterdir())
    workdir = Path(tempfile.mkdtemp(prefix="vqa_detect_"))

    for item in items:
        reasons = []
        marks = {m.name for m in item.iter_markers()}
        if "ffmpeg" in marks and not (have["ffmpeg"] and have["ffprobe"]):
            reasons.append("ffmpeg / ffprobe not found on PATH")
        if "vmaf" in marks and not has_vmaf:
            reasons.append("no VMAF backend (libvmaf filter or vmaf tool)")
        if "golden" in marks and not has_golden:
            reasons.append("no golden data; run tests/golden/fetch.py")
        for mark in marks:
            if mark.startswith("enc_"):
                reason = _encoder_reason(mark.removeprefix("enc_"), workdir)
                if reason:
                    reasons.append(reason)
        if reasons:
            item.add_marker(pytest.mark.skip(reason="; ".join(reasons)))
    shutil.rmtree(workdir, ignore_errors=True)


@pytest.fixture(scope="session")
def tools():
    return _available_tools()


@pytest.fixture(scope="session")
def fixture_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("videos")


def _ffmpeg(*args):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not found on PATH")
    result = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _lavfi(size="640x360", duration=6, extra=""):
    return ["-f", "lavfi", "-i", _PICTURE.format(size=size, duration=duration) + extra]


_X264 = ["-c:v", "libx264", "-crf", "12", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
_X265_10 = ["-c:v", "libx265", "-crf", "12", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le",
            "-x265-params", "log-level=error"]


def _clip(directory, filename, *args):
    path = directory / filename
    _ffmpeg(*args, str(path))
    return path


@pytest.fixture(scope="session")
def fx_sdr(fixture_dir):
    return _clip(fixture_dir, "sdr.mp4", *_lavfi(), *_X264)


@pytest.fixture(scope="session")
def fx_portrait(fixture_dir):
    return _clip(fixture_dir, "portrait.mp4", *_lavfi("360x640"), *_X264)


@pytest.fixture(scope="session")
def fx_scope(fixture_dir):
    return _clip(fixture_dir, "scope.mp4", *_lavfi("640x272"), *_X264)


@pytest.fixture(scope="session")
def fx_10bit(fixture_dir):
    return _clip(fixture_dir, "10bit.mp4", *_lavfi(), *_X265_10)


@pytest.fixture(scope="session")
def fx_hdr(fixture_dir):
    tags = ",setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"
    return _clip(fixture_dir, "hdr.mp4", *_lavfi(extra=tags), *_X265_10)


@pytest.fixture(scope="session")
def fx_vfr(fixture_dir, fx_sdr):
    # mp4, not mkv: Matroska stores the nominal rate as the average, hiding the VFR.
    return _clip(fixture_dir, "vfr.mp4", "-i", str(fx_sdr), "-vf", "select='mod(n,5)'",
                 "-fps_mode", "vfr", *_X264)


@pytest.fixture(scope="session")
def fx_interlaced(fixture_dir):
    return _clip(fixture_dir, "interlaced.mp4", *_lavfi("720x576", extra=",setfield=tff"),
                 *_X264, "-flags", "+ilme+ildct")


@pytest.fixture(scope="session")
def fx_short(fixture_dir):
    return _clip(fixture_dir, "short.mp4", *_lavfi(duration=3), *_X264)


@pytest.fixture(scope="session")
def fx_cover(fixture_dir, fx_sdr):
    cover = _clip(fixture_dir, "cover.png", "-f", "lavfi", "-i", "color=red:size=300x300",
                  "-frames:v", "1")
    return _clip(fixture_dir, "with_cover.mp4", "-i", str(fx_sdr), "-i", str(cover),
                 "-map", "0:v", "-map", "1:v", "-c", "copy", "-disposition:v:1", "attached_pic")


@pytest.fixture(scope="session")
def fx_weird_name(fixture_dir, fx_sdr):
    colon = " " if sys.platform == "win32" else ":"      # Windows names cannot hold one
    path = fixture_dir / f"we{colon}ird, 'na[me]=.mp4"
    shutil.copy(fx_sdr, path)
    return path


@pytest.fixture(scope="session")
def fx_static(fixture_dir):
    still = _clip(fixture_dir, "still.png", *_lavfi(duration=1), "-frames:v", "1")
    return _clip(fixture_dir, "static.mp4", "-loop", "1", "-framerate", "30", "-i", str(still),
                 "-t", "6", *_X264)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Everything external replaced; records what would have been analysed."""
    from dataclasses import replace

    from tests.helpers import make_info
    from tests.test_models import sample_result
    from vqa import cli
    from vqa.encoders.detect import EncoderStatus
    from vqa.models import Decision

    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    runs = []
    state = {"backend": "cli", "optimal": 20, "disk": None, "raise": None}

    def analyse(info, spec, preset, s, backend, on_point=None, refs=None, on_status=None):
        if state["raise"]:
            raise state["raise"]
        runs.append((info.path.name, spec.key, preset, s.target_vmaf, backend))
        decision = Decision(state["optimal"], "found" if state["optimal"] else "unreachable",
                            "high", ["a warning"])
        return replace(sample_result(), video=info, encoder_key=spec.key, preset=preset,
                       decision=decision)

    monkeypatch.setattr(cli, "analyse_video", analyse)
    monkeypatch.setattr(cli, "probe_video", lambda path: make_info(path=path))
    monkeypatch.setattr(cli, "vmaf_backend", lambda: state["backend"])
    monkeypatch.setattr(cli, "check_disk", lambda *a: state["disk"])
    monkeypatch.setattr(cli, "tool", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(cli, "check_encoder", lambda spec, workdir, s: EncoderStatus(
        spec.key, spec.family == "software", None if spec.family == "software" else "absent", True))
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False, raising=False)
    state["runs"] = runs
    return state
