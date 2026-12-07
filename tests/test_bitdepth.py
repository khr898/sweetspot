"""The 10-bit output option (T27): HEVC and AV1 encoders only (SPEC decision 4)."""
from dataclasses import replace

import pytest

from tests.helpers import encoded_clip, ffmpeg, make_info, reference_clip, stream_facts
from tests.test_known_answers import assert_identical
from tests.test_models import sample_result
from vqa import cli, encoders
from vqa.config import Settings
from vqa.encoders.base import build_encode_cmd, encode_warnings
from vqa.estimate import recommended_command
from vqa.ffmpeg import run_cmd, vmaf_backend
from vqa.metrics import measure, metric_format
from vqa.pipeline import evaluate_point, fingerprint
from vqa.report import build_report
from vqa.terminal import print_summary

INFO = make_info()                                   # an 8-bit source
DEEP = make_info(bit_depth=10, pix_fmt="yuv420p10le")


def pix_fmt(key, info=INFO, **kw):
    cmd = build_encode_cmd(encoders.get(key), info.path, info.path, 23, None, info, **kw)
    return cmd[cmd.index("-pix_fmt") + 1], cmd


@pytest.mark.parametrize("key,expected", [
    ("x265", "yuv420p10le"), ("svtav1", "yuv420p10le"), ("aom", "yuv420p10le"),
    ("hevc_vt", "p010le"), ("hevc_nvenc", "p010le"), ("av1_nvenc", "p010le"),
])
def test_hevc_and_av1_encoders_go_10_bit(key, expected):
    assert pix_fmt(key)[0] == "yuv420p", "without the option the source depth is kept"
    assert pix_fmt(key, force_10bit=True)[0] == expected
    assert encode_warnings(encoders.get(key), INFO, force_10bit=True) == []


def test_10_bit_hevc_hardware_gets_its_profile():
    assert "main10" in pix_fmt("hevc_vt", force_10bit=True)[1]


@pytest.mark.parametrize("key", ["x264", "vp9", "h264_vt", "h264_nvenc"])
def test_other_encoders_ignore_the_option_and_say_so(key):
    assert pix_fmt(key, force_10bit=True)[0] == "yuv420p"
    (warning,) = encode_warnings(encoders.get(key), INFO, force_10bit=True)
    assert "10-bit option" in warning


def test_a_10_bit_source_is_unaffected_by_the_option():
    assert pix_fmt("x264", DEEP, force_10bit=True)[0] == "yuv420p10le"
    assert encode_warnings(encoders.get("x264"), DEEP, force_10bit=True) == []


@pytest.mark.parametrize("ref,depth,expected", [
    ("yuv420p", "source", "yuv420p"),
    ("yuv420p", "10", "yuv420p10le"),
    ("yuv420p10le", "source", "yuv420p10le"),
])
def test_the_comparison_runs_at_the_deeper_format(ref, depth, expected):
    assert metric_format(ref, Settings(bit_depth=depth)) == expected


def test_saved_readings_are_not_reused_across_bit_depths(tmp_path):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"x")
    info = make_info(path=source)
    spec = encoders.get("x265")
    assert fingerprint(info, spec, None, Settings(), "cli") != fingerprint(
        info, spec, None, Settings(bit_depth="10"), "cli")


def ten_bit_result(**settings):
    return replace(sample_result(), encoder_key="x265", settings={
        "bit_depth": "10", "target_vmaf": 95.0, "low_margin": 6.0, "num_clips": 5,
        "clip_duration": 8.0, "upscaled_source": False, "backend": "cli", **settings})


def test_the_command_terminal_and_report_state_10_bit_output(capsys):
    result = ten_bit_result()
    result.recommended_cmd = recommended_command(result)
    assert "-pix_fmt yuv420p10le" in result.recommended_cmd
    print_summary([result])
    assert "10-bit output" in capsys.readouterr().out
    assert "10-bit output" in build_report([result], "now")


def test_an_encoder_that_ignored_the_option_does_not_claim_10_bit(capsys):
    result = replace(ten_bit_result(), encoder_key="x264")
    result.recommended_cmd = recommended_command(result)
    assert "yuv420p10le" not in result.recommended_cmd
    print_summary([result])
    assert "10-bit output" not in capsys.readouterr().out


# -- the command line ---------------------------------------------------------------------

def test_flag_becomes_a_setting():
    parse = cli.build_parser().parse_args
    assert cli.settings_from(parse([])).bit_depth == "source"
    assert cli.settings_from(parse(["--bit-depth", "10"])).bit_depth == "10"
    with pytest.raises(SystemExit):
        parse(["--bit-depth", "12"])


@pytest.mark.parametrize("encoder,asked", [("x265", True), ("x264", False)])
def test_menu_asks_only_when_a_chosen_encoder_can(world, monkeypatch, encoder, asked):
    questions = []

    class Prompt:
        def __init__(self, message, **kw):
            self.message, self.kw = message, kw
            questions.append(message)

        def ask(self):
            if "preset" in self.message:
                return self.kw["default"]
            if "Quality" in self.message:
                return 95.0
            if "Source type" in self.message:
                return False
            if "Bit depth" in self.message:
                return "10"
            return True

    import questionary
    for name in ("confirm", "select"):
        monkeypatch.setattr(questionary, name, Prompt)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    assert cli.main(["--encoder", encoder]) == 0
    assert any("Bit depth" in q for q in questions) is asked


# -- real tools ---------------------------------------------------------------------------

@pytest.mark.ffmpeg
@pytest.mark.vmaf
def test_an_8_bit_reference_matches_its_lossless_10_bit_copy(fx_sdr, tmp_path):
    info, ref = reference_clip(fx_sdr, tmp_path)
    copy = tmp_path / "deep.mkv"
    ffmpeg("-i", ref.path, "-pix_fmt", "yuv420p10le", "-c:v", "ffv1",
           "-fps_mode", "passthrough", copy)
    got = measure(ref, encoded_clip(copy), info, Settings(bit_depth="10"), tmp_path,
                  vmaf_backend())
    assert got is not None
    assert_identical(got)


@pytest.mark.ffmpeg
@pytest.mark.vmaf
@pytest.mark.enc_x265
def test_x265_test_encodes_are_really_10_bit(fx_sdr, tmp_path):
    info, ref = reference_clip(fx_sdr, tmp_path)
    probed = []

    def spying(cmd, timeout, cwd=None):
        done = run_cmd(cmd, timeout=timeout, cwd=cwd)
        if "libx265" in cmd and done.returncode == 0:
            probed.append(stream_facts(cmd[-1])[1])
        return done

    point = evaluate_point(encoders.get("x265"), "veryfast", 20, [ref], info,
                           Settings(bit_depth="10"), tmp_path, vmaf_backend(), run=spying)
    assert point.valid, point.invalid_reason
    assert probed == ["yuv420p10le"]
    assert ref.pix_fmt == "yuv420p", "the reference stays in the source's format"
