"""Film-grain synthesis for AV1 (T28): never presented as a trustworthy reading."""
from dataclasses import replace
from pathlib import Path

import pytest

from tests.helpers import make_info, stream_facts
from tests.test_decision import point
from tests.test_models import sample_result
from vqa import cli, encoders, pipeline
from vqa.config import Settings
from vqa.decision import decide
from vqa.encoders.base import build_encode_cmd
from vqa.estimate import comparisons, recommended_command
from vqa.ffmpeg import vmaf_backend
from vqa.pipeline import analyse_video, fingerprint
from vqa.probe import probe_video
from vqa.report import build_report
from vqa.terminal import print_summary

WARNING = ("Film-grain synthesis is on. Scores cannot judge it fairly. "
           "Judge the sample clip by eye.")
GRAIN = Settings(film_grain=8)
SVT = encoders.get("svtav1")
INFO = make_info()


def command(key, **kw):
    return build_encode_cmd(encoders.get(key), Path("in.mkv"), Path("out.mkv"), 30, None, INFO,
                            **kw)


def value_of(cmd, option):
    return cmd[len(cmd) - 1 - cmd[::-1].index(option) + 1]       # ffmpeg takes the last one


def test_svtav1_options_keep_the_visual_tune_and_remove_the_grain():
    cmd = command("svtav1", film_grain=8)
    assert value_of(cmd, "-svtav1-params") == "tune=0:film-grain=8:film-grain-denoise=1"
    assert value_of(command("svtav1"), "-svtav1-params") == "tune=0"


def test_libaom_option():
    assert value_of(command("aom", film_grain=8), "-denoise-noise-level") == "8"
    assert "-denoise-noise-level" not in command("aom")


def test_only_av1_software_encoders_offer_it():
    assert [s.key for s in encoders.all_specs() if s.grain_args] == ["svtav1", "aom"]


@pytest.mark.parametrize("points", [
    [point(10), point(30), point(31, mean=90)],      # would be High
    [point(10), point(30)],                          # would be Medium
    [point(10, mean=60)],                            # unreachable
])
@pytest.mark.parametrize("verified", [False, True])
def test_no_result_is_ever_above_low(points, verified):
    q = 10 if len(points) == 1 else 30
    got = decide(points, SVT, INFO, GRAIN,
                 verified_q=q if verified and len(points) > 1 else None)
    assert got.confidence == "low" and got.warnings[0] == WARNING


def test_without_the_option_nothing_changes():
    got = decide([point(10), point(30), point(31, mean=90)], SVT, INFO, Settings())
    assert got.confidence == "high" and WARNING not in got.warnings


def test_saved_readings_are_not_reused_across_grain_levels(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    info = make_info(path=tmp_path / "a.mp4")
    prints = {fingerprint(info, SVT, None, Settings(film_grain=n), "cli") for n in (0, 8, 12)}
    assert len(prints) == 3


def grain_result(**settings):
    result = replace(sample_result(), encoder_key="svtav1", preset="6", settings={
        "film_grain": 8, "target_vmaf": 95.0, "low_margin": 6.0, "num_clips": 5,
        "clip_duration": 8.0, "upscaled_source": False, "backend": "cli", **settings},
        verified=True, verified_mean=96.0, verified_p5=93.0)
    result.recommended_cmd = recommended_command(result)
    return result


def test_command_report_and_terminal(capsys):
    result = grain_result(grain_files=["a.grain-sample.mkv", "a.grain-reference.mkv"])
    assert "film-grain=8:film-grain-denoise=1" in result.recommended_cmd
    print_summary([result])
    out = capsys.readouterr().out
    assert "a.grain-sample.mkv" in out and "cannot judge film grain" in out
    html = build_report([result], "now")
    assert 'href="a.grain-sample.mkv"' in html and 'href="a.grain-reference.mkv"' in html
    assert "cannot judge film grain" in html


def test_report_links_survive_awkward_names():
    html = build_report([grain_result(grain_files=["a #1?.grain-sample.mkv",
                                                   "a #1?.grain-reference.mkv"])], "now")
    assert 'href="a%20%231%3F.grain-sample.mkv"' in html


def test_sample_file_names_do_not_split_a_preset_comparison():
    a = grain_result(grain_files=["a.grain-sample.mkv", "a.grain-reference.mkv"])
    b = replace(grain_result(grain_files=["a.grain-sample-2.mkv"]), preset="4")
    assert len(comparisons([a, b])) == 1


# -- the command line ---------------------------------------------------------------------

@pytest.mark.parametrize("encoder", ["x265", "x264"])
def test_other_encoders_reject_the_flag(world, capsys, encoder):
    assert cli.main(["--encoder", encoder, "--film-grain", "8", "--yes"]) == 2
    out = capsys.readouterr().out
    assert "film-grain" in out and "svtav1" in out and world["runs"] == []


def test_default_encoder_is_one_that_can(world):
    assert cli.main(["--film-grain", "8", "--yes"]) == 0
    assert [r[1] for r in world["runs"]] == ["svtav1"]


@pytest.mark.parametrize("value", ["-1", "51", "x"])
def test_level_is_checked(value):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--film-grain", value])


# -- real tools ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.ffmpeg
@pytest.mark.vmaf
@pytest.mark.enc_svtav1
def test_sample_files_are_saved_and_play(fx_sdr, tmp_path):
    settings = Settings(film_grain=4, target_vmaf=60.0, low_margin=20.0, verify=False,
                        clip_duration=2.0, num_clips=1, results_path=tmp_path / "r.json",
                        report_path=tmp_path / "out" / "report.html",
                        workdir=tmp_path / "work")
    info = probe_video(fx_sdr)
    result = analyse_video(info, SVT, "8", settings, vmaf_backend())
    assert result.decision.optimal_q is not None, result.decision
    assert result.decision.confidence == "low" and result.decision.warnings[0] == WARNING
    names = result.settings["grain_files"]
    assert names == ["sdr.grain-sample.mkv", "sdr.grain-reference.mkv"]
    sample, reference = (stream_facts(tmp_path / "out" / name) for name in names)
    assert sample[0] == "av1" and reference[0] == "ffv1" and sample[2] == reference[2] > 0

    # A second, different result must not overwrite the first one's samples.
    other = analyse_video(info, SVT, "10", settings, vmaf_backend())
    assert other.settings["grain_files"] == ["sdr.grain-sample-2.mkv",
                                             "sdr.grain-reference-2.mkv"]
    # A rerun of a finished result keeps its files and runs nothing.
    def forbidden(*args, **kwargs):
        raise AssertionError(args)
    again = analyse_video(info, SVT, "8", settings, vmaf_backend(), run=forbidden)
    assert again.settings["grain_files"] == names


@pytest.mark.parametrize("names", [["../../x.grain-sample.mkv", "a.grain-reference.mkv"],
                                   ["a.grain-sample.mkv", "C:\\x\\a.grain-reference.mkv"],
                                   ["notes.txt", "a.grain-reference.mkv"], ["a.grain-sample.mkv"],
                                   "a.grain-sample.mkv"])
def test_saved_sample_names_must_be_plain_names_this_tool_writes(names):
    assert pipeline._own_grain_names(names) is None


def test_saved_sample_names_this_tool_writes_are_kept():
    names = ["a b.grain-sample-2.mkv", "a b.grain-reference-2.mkv"]
    assert pipeline._own_grain_names(names) == names
