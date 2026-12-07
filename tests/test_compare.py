"""Preset comparison (T20)."""
from dataclasses import replace
from pathlib import Path

import pytest

from tests.fake_tools import FakeTools
from tests.helpers import make_info
from tests.test_models import sample_result
from vqa import cli, encoders, pipeline
from vqa.config import Settings
from vqa.estimate import comparisons, recommended_preset
from vqa.models import Decision
from vqa.pipeline import References, analyse_video, load_results
from vqa.report import build_report
from vqa.terminal import print_summary

X264 = encoders.get("x264")


def result(preset, size, fps, q=23, **changes):
    base = sample_result()
    point = replace(base.points[0], encode_fps=fps)
    decision = Decision(q, "found" if q else "unreachable", "high", [])
    return replace(base, preset=preset, points=[point], decision=decision,
                   est_full_bytes=size if q else None, fingerprint=preset, **changes)


# -- the rule ---------------------------------------------------------------------------

def test_the_smallest_wins_when_the_gap_is_large():
    picks = [result("slow", 1000, 10.0), result("fast", 1100, 90.0)]
    assert recommended_preset(picks).preset == "slow"


def test_within_3_percent_the_faster_wins():
    picks = [result("slow", 1000, 10.0), result("fast", 1030, 90.0)]
    assert recommended_preset(picks).preset == "fast"


def test_just_beyond_3_percent_the_smaller_wins():
    picks = [result("slow", 1000, 10.0), result("fast", 1031, 90.0)]
    assert recommended_preset(picks).preset == "slow"


def test_a_preset_without_a_recommendation_is_never_picked():
    picks = [result("slow", 1000, 10.0), result("fast", 1, 90.0, q=None)]
    assert recommended_preset(picks).preset == "slow"
    assert recommended_preset([result("fast", 1, 90.0, q=None)]) is None


def test_without_size_estimates_the_bitrate_decides():
    big, small = result("slow", None, 10.0), result("fast", None, 90.0)
    big.points[0] = replace(big.points[0], bitrate_kbps=900.0)
    assert recommended_preset([big, small]).preset == "fast"


def test_only_like_for_like_results_are_compared():
    a, b = result("slow", 1000, 10.0), result("fast", 1100, 90.0)
    assert comparisons([a, b]) == [[a, b]]
    assert comparisons([a]) == []
    other_target = result("fast", 1100, 90.0, settings={"target_vmaf": 90.0})
    other_encoder = result("fast", 1100, 90.0, encoder_key="x265")
    changed_file = result("fast", 1100, 90.0, video=make_info(size_bytes=1))
    for other in (other_target, other_encoder, changed_file):
        assert comparisons([a, other]) == []


# -- what the user sees -----------------------------------------------------------------

def test_terminal_and_report_mark_the_recommended_preset(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    picks = [result("slow", 1_000_000, 10.0), result("fast", 2_000_000, 90.0)]
    print_summary(picks)
    out = capsys.readouterr().out
    assert "Preset comparison" in out
    row = next(line for line in out.splitlines() if "recommended" in line)
    assert "slow" in row and "1.0 MB" in row and "10.0" in row
    html = build_report(picks, "2026-01-01 00:00")
    assert "Preset comparison" in html and "<td>slow (recommended)</td>" in html
    assert "<td>fast</td>" in html


# -- shared references ------------------------------------------------------------------

@pytest.fixture
def settings(tmp_path):
    return Settings(results_path=tmp_path / "results.json", workdir=tmp_path / "work")


def info_for(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    return make_info(path=source, duration=600.0, size_bytes=6)


@pytest.fixture
def extractions(monkeypatch):
    seen = []
    real = pipeline.extract_reference

    def counting(info, window, folder, s, run):
        if window.kind != "verify":
            seen.append(window.index)
        return real(info, window, folder, s, run=run)

    monkeypatch.setattr(pipeline, "extract_reference", counting)
    return seen


def test_references_are_extracted_once_for_all_presets(tmp_path, settings, extractions):
    info, tools = info_for(tmp_path), FakeTools()
    shared = References(info, X264, settings, run=tools)
    results = [analyse_video(info, X264, preset, settings, "ffmpeg", run=tools, refs=shared)
               for preset in ("slow", "fast")]
    assert extractions == [0, 1, 2, 3, 4]
    assert [r.decision.optimal_q for r in results] == [20, 20]
    assert list((tmp_path / "work").iterdir()), "still needed until the owner closes it"
    shared.close()
    assert not list((tmp_path / "work").iterdir())


def test_a_resumed_preset_extracts_nothing(tmp_path, settings, extractions):
    info, tools = info_for(tmp_path), FakeTools()
    analyse_video(info, X264, "slow", settings, "ffmpeg", run=tools)
    extractions.clear()
    shared = References(info, X264, settings, run=tools)
    analyse_video(info, X264, "slow", settings, "ffmpeg", run=tools, refs=shared)
    assert extractions == []
    analyse_video(info, X264, "fast", settings, "ffmpeg", run=tools, refs=shared)
    assert extractions == [0, 1, 2, 3, 4]
    shared.close()


# -- the flag ---------------------------------------------------------------------------

@pytest.mark.parametrize("argv,message", [
    (["--compare-presets", "x264=slow"], "at least two"),
    (["--compare-presets", "x264=slow,slow"], "at least two"),
    (["--compare-presets", "x264=slow,warp"], "preset"),
    (["--compare-presets", "x264=slow,fast", "--preset", "x264=fast"], "both"),
    (["--compare-presets", "nope=a,b"], "Unknown encoder"),
])
def test_bad_comparisons_exit_2(world, capsys, argv, message):
    assert cli.main([*argv, "--yes"]) == 2
    assert message in capsys.readouterr().out and world["runs"] == []


def test_each_listed_preset_is_analysed(world):
    assert cli.main(["--compare-presets", "x264=slow,fast", "--yes"]) == 0
    assert [(r[1], r[2]) for r in world["runs"]] == [("x264", "slow"), ("x264", "fast")]


def test_compared_encoder_is_added_to_the_chosen_ones(world):
    assert cli.main(["--encoder", "svtav1", "--compare-presets", "x264=slow,fast", "--yes"]) == 0
    assert [(r[1], r[2]) for r in world["runs"]] == [
        ("svtav1", "6"), ("x264", "slow"), ("x264", "fast")]


@pytest.mark.slow
@pytest.mark.ffmpeg
@pytest.mark.vmaf
@pytest.mark.enc_x264
def test_two_real_presets(fx_sdr, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.chdir(tmp_path)
    assert cli.main([str(fx_sdr), "--compare-presets", "x264=slow,fast", "--yes"]) == 0
    saved = list(load_results(Path("vqa_results.json")).values())
    assert sorted(r.preset for r in saved) == ["fast", "slow"]
    assert capsys.readouterr().out.count("(recommended)") == 1
