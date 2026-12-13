"""The verification encode (T21): a longer stretch re-checks the recommendation."""
import json
from dataclasses import replace

import pytest

from tests.fake_tools import FakeTools
from tests.helpers import make_info
from tests.test_decision import clip, point, unmeasured
from tests.test_models import sample_result
from vqa import encoders, pipeline
from vqa.config import Settings
from vqa.decision import decide
from vqa.ffmpeg import vmaf_backend
from vqa.pipeline import References, analyse_video, load_results, save_results, to_json
from vqa.probe import probe_video
from vqa.report import build_report
from vqa.terminal import print_summary

X264 = encoders.get("x264")


@pytest.fixture
def settings(tmp_path):
    return Settings(results_path=tmp_path / "results.json", workdir=tmp_path / "work")


def info_for(tmp_path, duration=600.0):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    return make_info(path=source, duration=duration, size_bytes=6)


def worse_on_the_long_stretch(penalty):
    """The test clips pass up to q 20; the long stretch scores `penalty` points lower."""
    tools = FakeTools()
    tools.penalty = lambda clip, q: penalty if clip == "verify" else 0.0
    return tools


def long_encodes(tools):
    return [q for clip_name, q in tools.encodes if clip_name == "verify"]


def analyse(tmp_path, tools, settings, duration=600.0, **kw):
    return analyse_video(info_for(tmp_path, duration), X264, "slow", settings, "ffmpeg",
                         run=tools, **kw)


def warnings_of(result):
    return " ".join(result.decision.warnings)


# -- the outcomes -------------------------------------------------------------------------

def test_a_passing_verification_is_recorded(tmp_path, settings):
    tools = FakeTools()
    result = analyse(tmp_path, tools, settings)
    assert (result.decision.optimal_q, result.verified) == (20, True)
    assert (result.verified_mean, result.verified_p5) == (95.0, 95.0)
    assert long_encodes(tools) == [20]
    assert "after verification" not in warnings_of(result)


def test_a_failing_verification_moves_one_step_toward_quality(tmp_path, settings):
    tools = worse_on_the_long_stretch(0.3)
    result = analyse(tmp_path, tools, settings)
    assert (result.decision.optimal_q, result.decision.status) == (19, "found")
    assert result.verified and long_encodes(tools) == [20, 19]
    assert "Adjusted after verification" in warnings_of(result)
    assert next(p for p in result.points if p.q == 19).passed, "measured on the test clips too"
    assert "adjusted after verification" in build_report([result], "now").lower()


def test_verification_steps_past_a_copy_of_the_failed_encode(tmp_path, settings):
    tools = worse_on_the_long_stretch(0.3)
    tools.same_as = lambda q: 20 if q == 19 else q        # q 19 gives the q 20 file
    result = analyse(tmp_path, tools, settings)
    assert (result.decision.optimal_q, result.decision.status) == (18, "found")
    assert result.verified and long_encodes(tools) == [20, 18], "19 is not verified again"


def test_three_failed_steps_leave_no_recommendation(tmp_path, settings):
    tools = worse_on_the_long_stretch(5.0)
    result = analyse(tmp_path, tools, settings)
    assert (result.decision.optimal_q, result.decision.status) == (None, "failed")
    assert not result.verified and long_encodes(tools) == [20, 19, 18, 17]
    assert "did not reach the target" in warnings_of(result)


def test_a_verification_that_cannot_run_says_so_and_changes_nothing_else(tmp_path, settings):
    tools = FakeTools()
    tools.fail = lambda kind, clip_name, q: "error" if clip_name == "verify" else None
    result = analyse(tmp_path, tools, settings)
    assert (result.decision.optimal_q, result.decision.confidence) == (20, "high")
    assert (result.verified, result.verified_mean) == (False, None)
    assert "Verification could not be completed" in warnings_of(result)


def test_a_known_failure_is_not_recommended_when_the_next_check_cannot_run(tmp_path, settings):
    tools = worse_on_the_long_stretch(0.3)
    tools.fail = lambda kind, clip_name, q: (
        "error" if (kind, clip_name, q) == ("encode", "verify", 19) else None)
    result = analyse(tmp_path, tools, settings)
    assert (result.decision.optimal_q, result.decision.status) == (None, "failed")


def test_too_little_disk_space_skips_verification(tmp_path, settings, monkeypatch):
    monkeypatch.setattr(pipeline, "check_disk", lambda *args: "Only 1.0 GB is free.")
    tools = FakeTools()
    result = analyse(tmp_path, tools, settings)
    assert not result.verified and long_encodes(tools) == []
    assert "Only 1.0 GB is free." in warnings_of(result)


def test_no_verify_encodes_nothing_extra(tmp_path, settings):
    tools = FakeTools()
    result = analyse(tmp_path, tools, replace(settings, verify=False))
    assert (result.verified, long_encodes(tools)) == (False, [])


# -- which stretch, and how long it may take ----------------------------------------------

def stretch_command(tools):
    return next(cmd for cmd in tools.calls
                if cmd[0] == "ffmpeg" and "-ss" in cmd and "/verify/" in cmd[-1])


@pytest.mark.parametrize("duration,start,length", [(3600.0, 1500.0, 600.0), (90.0, 0.0, 90.0)])
def test_the_stretch_is_capped_and_taken_from_the_middle(tmp_path, settings, duration, start,
                                                         length):
    tools = FakeTools()
    analyse(tmp_path, tools, settings, duration=duration)
    cmd = stretch_command(tools)
    assert float(cmd[cmd.index("-ss") + 1]) == start
    assert float(cmd[cmd.index("-t") + 1]) == length


def test_time_limits_grow_with_the_stretch(tmp_path, settings):
    limits = {}

    class Timed(FakeTools):
        def __call__(self, cmd, timeout, cwd=None):
            if "libx264" in cmd:
                limits[cmd[-1].split("/")[-2]] = timeout
            return super().__call__(cmd, timeout, cwd)

    analyse(tmp_path, Timed(), settings)
    assert limits["verify"] == limits["clip00"] * 600 / 8


# -- resume, sharing and the saved file ---------------------------------------------------

def test_a_verified_result_is_not_verified_again(tmp_path, settings):
    first = analyse(tmp_path, worse_on_the_long_stretch(0.3), settings)
    tools = FakeTools()
    again = analyse_video(first.video, X264, "slow", settings, "ffmpeg", run=tools)
    assert tools.calls == []
    assert (again.decision, again.verified, again.verified_mean) == (
        first.decision, True, first.verified_mean)


def test_turning_verification_on_later_only_verifies(tmp_path, settings):
    first = analyse(tmp_path, FakeTools(), replace(settings, verify=False))
    tools = FakeTools()
    again = analyse_video(first.video, X264, "slow", settings, "ffmpeg", run=tools)
    assert again.verified and [name for name, _ in tools.encodes] == ["verify"]


def test_presets_share_one_long_reference(tmp_path, settings):
    info, tools = info_for(tmp_path), FakeTools()
    shared = References(info, X264, settings, run=tools)
    for preset in ("slow", "fast"):
        analyse_video(info, X264, preset, settings, "ffmpeg", run=tools, refs=shared)
    shared.close()
    extracted = [c for c in tools.calls if "-ss" in c and "/verify/" in c[-1]]
    assert len(extracted) == 1 and len(long_encodes(tools)) == 2


def test_results_are_saved_as_schema_2(tmp_path):
    save_results([replace(sample_result(), fingerprint="a")], tmp_path / "r.json")
    assert json.loads((tmp_path / "r.json").read_text())["schema"] == 2


def test_a_schema_1_file_still_loads(tmp_path):
    old = to_json(replace(sample_result(), fingerprint="a"))
    for name in ("verified", "verified_mean", "verified_p5"):
        del old[name]
    (tmp_path / "r.json").write_text(json.dumps({"schema": 1, "results": {"a": old}}))
    loaded = load_results(tmp_path / "r.json")["a"]
    assert (loaded.verified, loaded.verified_mean, loaded.verified_p5) == (False, None, None)


# -- confidence ---------------------------------------------------------------------------

def confidence(points, verified_q, **info):
    got = decide(points, X264, make_info(video_bitrate_kbps=1000.0, **info), Settings(),
                 verified_q=verified_q)
    return got.confidence


def test_verification_removes_the_unconfirmed_boundary_cap():
    points = [point(10), point(20)]                       # 21 was never measured
    assert confidence(points, None) == "medium"
    assert confidence(points, 20) == "high"


@pytest.mark.parametrize("points,info,expected", [
    ([point(20, clips=[clip(metric="ssim", mean=99.0)] * 5)], {}, "low"),
    ([point(20)], {"is_hdr": True}, "medium"),
    ([point(10), point(20), point(25, mean=90), point(30)], {}, "medium"),  # non-monotonic
    ([point(20, clips=[clip()] * 2)], {}, "medium"),
    ([point(20, clips=[clip()])], {}, "low"),
    ([point(10), point(40)], {}, "medium"),                                  # range limited
    ([unmeasured(19), point(20)], {}, "medium"),
])
def test_every_other_cap_survives_verification(points, info, expected):
    passing = max(p.q for p in points if p.valid and p.passed and p.q != 30)
    assert confidence(points, passing, **info) == expected


# -- what the user sees -------------------------------------------------------------------

def test_terminal_and_report_state_whether_it_was_verified(capsys):
    base = replace(sample_result(), recommended_cmd="ffmpeg", settings={})
    done = replace(base, verified=True, verified_mean=95.4, verified_p5=91.2)
    print_summary([done])
    assert "Verified on 6 s of the video: mean 95.40" in capsys.readouterr().out
    assert "Verified on 6 s of the video" in build_report([done], "now")
    print_summary([base])
    assert "Not verified" in capsys.readouterr().out
    assert "Not verified on a longer stretch" in build_report([base], "now")


@pytest.mark.slow
@pytest.mark.ffmpeg
@pytest.mark.vmaf
@pytest.mark.enc_x264
def test_s2_the_whole_file_agrees_with_the_test_clips(fx_sdr, tmp_path):
    settings = Settings(results_path=tmp_path / "r.json", workdir=tmp_path / "work",
                        clip_duration=2.0)
    result = analyse_video(probe_video(fx_sdr), X264, "veryfast", settings, vmaf_backend())
    assert result.verified, result.decision
    sampled = next(p for p in result.points if p.q == result.decision.optimal_q)
    assert abs(result.verified_mean - sampled.mean) <= 1.5
