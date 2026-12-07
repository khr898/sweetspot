"""Saved results: exact round trip (U-persist), resume (S4) and no stale reuse (FI5)."""
import json
import os
from dataclasses import replace

import pytest

from tests.fake_tools import FakeTools
from tests.helpers import make_info
from tests.test_models import sample_result
from vqa import encoders
from vqa.config import Settings
from vqa.pipeline import analyse_video, fingerprint, from_json, load_results, save_results, to_json

X264 = encoders.get("x264")


def test_round_trip_is_equal(tmp_path):
    result = replace(sample_result(), fingerprint="abc")
    assert from_json(json.loads(json.dumps(to_json(result)))) == result
    save_results([result], tmp_path / "r.json")
    assert load_results(tmp_path / "r.json") == {"abc": result}
    assert os.listdir(tmp_path) == ["r.json"]


def test_missing_file_is_empty(tmp_path):
    assert load_results(tmp_path / "none.json") == {}


@pytest.mark.parametrize("content", ['{"schema": 99, "results": {}}', "{ not json", "[]"])
def test_unknown_or_damaged_file_is_rejected(tmp_path, content):
    (tmp_path / "r.json").write_text(content)
    with pytest.raises(ValueError):
        load_results(tmp_path / "r.json")


@pytest.fixture
def setup(tmp_path):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"source")
    info = make_info(path=source, duration=600.0, size_bytes=6)
    settings = Settings(results_path=tmp_path / "results.json", workdir=tmp_path / "work")
    return info, settings


def interrupted_after(count):
    seen = []

    def on_point(point):
        seen.append(point)
        if len(seen) == count:
            raise KeyboardInterrupt
    return on_point, seen


def test_s4_interrupted_run_reuses_finished_points(setup):
    info, settings = setup
    on_point, finished = interrupted_after(2)
    with pytest.raises(KeyboardInterrupt):
        analyse_video(info, X264, None, settings, "ffmpeg", on_point=on_point, run=FakeTools())
    (saved,) = load_results(settings.results_path).values()
    assert [p.q for p in saved.points] == [p.q for p in finished]
    assert saved.decision.optimal_q is None and "interrupted" in saved.decision.warnings[0]
    assert not list((settings.workdir).iterdir())

    tools = FakeTools()
    result = analyse_video(info, X264, None, settings, "ffmpeg", run=tools)
    assert result.decision.optimal_q == 20
    assert not {q for _, q in tools.encodes} & {p.q for p in finished}
    assert result.windows == saved.windows


def test_finished_result_is_returned_without_running_any_tool(setup):
    info, settings = setup
    first = analyse_video(info, X264, None, settings, "ffmpeg", run=FakeTools())
    tools = FakeTools()
    again = analyse_video(info, X264, None, settings, "ffmpeg", run=tools)
    assert tools.calls == [] and again == first


def test_no_resume_measures_again(setup):
    info, settings = setup
    analyse_video(info, X264, None, settings, "ffmpeg", run=FakeTools())
    tools = FakeTools()
    analyse_video(info, X264, None, replace(settings, resume=False), "ffmpeg", run=tools)
    assert tools.encodes


def test_invalid_points_are_measured_again(setup):
    info, settings = setup
    broken = FakeTools()
    broken.fail = lambda kind, clip, q: "error" if kind == "encode" else None
    analyse_video(info, X264, None, settings, "ffmpeg", run=broken)
    assert analyse_video(info, X264, None, settings, "ffmpeg",
                         run=FakeTools()).decision.optimal_q == 20


def test_other_results_in_the_file_are_kept(setup):
    info, settings = setup
    analyse_video(info, X264, None, settings, "ffmpeg", run=FakeTools())
    analyse_video(info, X264, "fast", settings, "ffmpeg", run=FakeTools())
    assert len(load_results(settings.results_path)) == 2


@pytest.mark.parametrize("change", [
    {"target_vmaf": 93.0}, {"low_margin": 4.0}, {"ssim_target": 0.99}, {"clip_duration": 4.0},
    {"num_clips": 3}, {"hard_fraction": 0.4}, {"upscaled_source": True},
])
def test_fi5_changed_settings_change_the_fingerprint(setup, change):
    info, settings = setup
    assert fingerprint(info, X264, None, settings, "ffmpeg") != \
        fingerprint(info, X264, None, replace(settings, **change), "ffmpeg")


def test_fi5_changed_preset_encoder_backend_or_file(setup):
    info, settings = setup
    base = fingerprint(info, X264, None, settings, "ffmpeg")
    assert base == fingerprint(info, X264, "slow", settings, "ffmpeg")      # the default preset
    assert base == fingerprint(info, X264, None, replace(settings, timeout_scale=3), "ffmpeg")
    assert base != fingerprint(info, X264, "fast", settings, "ffmpeg")
    assert base != fingerprint(info, encoders.get("x265"), None, settings, "ffmpeg")
    assert base != fingerprint(info, X264, None, settings, "cli")
    stat = info.path.stat()
    os.utime(info.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert base != fingerprint(info, X264, None, settings, "ffmpeg")
    os.utime(info.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    info.path.write_bytes(b"longer source")
    os.utime(info.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert base != fingerprint(info, X264, None, settings, "ffmpeg")


def test_fi5_resume_ignores_results_for_a_changed_file(setup):
    info, settings = setup
    analyse_video(info, X264, None, settings, "ffmpeg", run=FakeTools())
    info.path.write_bytes(b"a different video")
    tools = FakeTools()
    analyse_video(info, X264, None, settings, "ffmpeg", run=tools)
    assert tools.encodes


def test_interrupted_after_the_last_point_still_gets_a_verdict(setup):
    info, settings = setup
    total = len(analyse_video(info, X264, None, settings, "ffmpeg", run=FakeTools()).points)
    fresh = replace(settings, resume=False)
    on_point, _ = interrupted_after(total)
    with pytest.raises(KeyboardInterrupt):
        analyse_video(info, X264, None, fresh, "ffmpeg", on_point=on_point, run=FakeTools())
    tools = FakeTools()
    result = analyse_video(info, X264, None, settings, "ffmpeg", run=tools)
    # No test clip is encoded again; only the verification, which had not run, is done.
    assert tools.encodes == [("verify", 20)]
    assert (result.decision.status, result.decision.optimal_q) == ("found", 20)
    assert not any("interrupted" in w for w in result.decision.warnings)


def test_failed_preflight_on_resume_keeps_the_saved_points(setup):
    info, settings = setup
    on_point, finished = interrupted_after(2)
    with pytest.raises(KeyboardInterrupt):
        analyse_video(info, X264, None, settings, "ffmpeg", on_point=on_point, run=FakeTools())
    broken = FakeTools()
    broken.identity = 40.0
    result = analyse_video(info, X264, None, settings, "ffmpeg", run=broken)
    assert result.decision.status == "failed"
    (saved,) = load_results(settings.results_path).values()
    assert [p.q for p in saved.points] == [p.q for p in finished]


def test_dropped_clip_warning_survives_a_resume(setup):
    info, settings = setup
    tools = FakeTools()
    tools.fail = lambda kind, clip, q: "error" if (kind, clip) == ("reference", "clip04") else None
    on_point, _ = interrupted_after(2)
    with pytest.raises(KeyboardInterrupt):
        analyse_video(info, X264, None, settings, "ffmpeg", on_point=on_point, run=tools)
    for _ in range(2):
        result = analyse_video(info, X264, None, settings, "ffmpeg", run=FakeTools())
        assert sum("4 of 5" in w for w in result.decision.warnings) == 1
