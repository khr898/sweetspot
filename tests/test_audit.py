"""Faults found by an independent review; each test reproduces one."""
import os
from dataclasses import replace
from pathlib import Path

import pytest

from tests.fake_tools import FakeTools
from tests.helpers import make_info
from tests.test_models import sample_result
from vqa import cli, encoders, ffmpeg
from vqa.config import Settings
from vqa.estimate import comparisons
from vqa.ffmpeg import CmdResult
from vqa.pipeline import References, analyse_video, load_results, save_results

X264 = encoders.get("x264")


@pytest.fixture
def settings(tmp_path):
    return Settings(results_path=tmp_path / "results.json", workdir=tmp_path / "work")


def info_for(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    return make_info(path=source, duration=600.0, size_bytes=6)


class BusyStretches(FakeTools):
    """Packet sizes with two busy stretches, so other test windows are chosen."""

    def __call__(self, cmd, timeout, cwd=None):
        if "packet=pts_time,size" in " ".join(cmd):
            rows = "\n".join(
                f"{n / 5:.1f},{9000 if 200 < n / 5 < 230 or 400 < n / 5 < 420 else 1000}"
                for n in range(3000))
            return CmdResult(0, rows, "", False, 0.1)
        return super().__call__(cmd, timeout, cwd)


def stop_after(count):
    seen = []

    def on_point(point):
        seen.append(point)
        if len(seen) == count:
            raise KeyboardInterrupt
    return on_point


def starts(windows):
    return [round(w.start) for w in windows]


# -- 1: shared references must never hand a preset someone else's clips ------------------

def test_a_resumed_preset_keeps_its_own_clips_when_sharing(tmp_path, settings):
    info = info_for(tmp_path)
    with pytest.raises(KeyboardInterrupt):     # no packet data: evenly spaced clips
        analyse_video(info, X264, "fast", settings, "ffmpeg", run=FakeTools(),
                      on_point=stop_after(2))
    (before,) = load_results(settings.results_path).values()

    tools = BusyStretches()
    shared = References(info, X264, settings, run=tools)
    slow = analyse_video(info, X264, "slow", settings, "ffmpeg", run=tools, refs=shared)
    used = []
    real = shared.get

    def recording(windows):
        clips, warnings = real(windows)
        used.extend(clips)
        return clips, warnings

    shared.get = recording
    fast = analyse_video(info, X264, "fast", settings, "ffmpeg", run=tools, refs=shared)
    assert starts(slow.windows) != starts(before.windows), "the set-up must differ"
    assert starts(fast.windows) == starts(before.windows)
    assert starts(clip.window for clip in used) == starts(before.windows)
    assert len({clip.path for clip in used}) == len(used)
    shared.close()


def test_presets_measured_on_other_clips_are_not_compared():
    base = sample_result()
    other = replace(base, preset="fast", windows=[replace(base.windows[0], start=30.0)])
    assert comparisons([base, other]) == []


# -- 2: results for an earlier version of a file ------------------------------------------

def test_two_versions_of_a_file_are_not_compared(tmp_path, settings):
    info = info_for(tmp_path)
    old = analyse_video(info, X264, "slow", settings, "ffmpeg", run=FakeTools())
    info.path.write_bytes(b"SOURCE")                       # same size, another video
    os.utime(info.path, ns=(1, 1))
    new = analyse_video(info, X264, "fast", settings, "ffmpeg", run=FakeTools())
    assert comparisons([old, new]) == []


def test_the_report_marks_a_changed_source_and_drops_its_command(tmp_path, settings):
    info = info_for(tmp_path)
    result = analyse_video(info, X264, "slow", settings, "ffmpeg", run=FakeTools())
    cli._complete(result, settings)
    settings.report_path = tmp_path / "report.html"

    cli._write_report(settings)
    fresh = settings.report_path.read_text()
    assert "changed or moved" not in fresh and "Copy command</button>" in fresh

    os.utime(info.path, ns=(1, 1))
    cli._write_report(settings)
    stale = settings.report_path.read_text()
    assert "changed or moved" in stale and "Copy command</button>" not in stale


# -- 3 and 6: a failed rerun must not erase saved readings --------------------------------

def broken_references():
    tools = FakeTools()
    tools.fail = lambda kind, clip, q: "error" if kind == "reference" else None
    return tools


def finished_with_one_invalid_point(tmp_path, settings):
    tools = FakeTools()
    tools.fail = lambda kind, clip, q: "timeout" if (kind, q) == ("measure", 40) else None
    info = info_for(tmp_path)
    result = analyse_video(info, X264, "slow", settings, "ffmpeg", run=tools)
    cli._complete(result, settings)
    return info, result


def test_a_failed_rerun_keeps_the_saved_readings(tmp_path, settings):
    info, first = finished_with_one_invalid_point(tmp_path, settings)
    again = analyse_video(info, X264, "slow", settings, "ffmpeg", run=broken_references())
    assert again.decision.status == "failed"
    (after_analysis,) = load_results(settings.results_path).values()
    assert len(after_analysis.points) == len(first.points)      # the pipeline's own guard
    cli._complete(again, settings)
    (after_cli,) = load_results(settings.results_path).values()
    assert len(after_cli.points) == len(first.points)
    assert after_cli.decision.optimal_q == first.decision.optimal_q


def test_resume_refuses_to_continue_with_a_clip_missing(tmp_path, settings):
    info = info_for(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        analyse_video(info, X264, "slow", settings, "ffmpeg", run=FakeTools(),
                      on_point=stop_after(2))
    tools = FakeTools()
    tools.fail = lambda kind, clip, q: "error" if (kind, clip) == ("reference", "clip02") else None
    result = analyse_video(info, X264, "slow", settings, "ffmpeg", run=tools)
    assert (result.decision.status, result.decision.optimal_q) == ("failed", None)
    assert tools.encodes == []


# -- 5: pasting the command on Windows ----------------------------------------------------

@pytest.mark.parametrize("name", ["Tom&Jerry.mp4", "a(1).mp4", "x^y.mp4", "a,b;c.mp4",
                                  "with space.mp4", "it's.mp4"])
def test_windows_command_quotes_shell_characters(monkeypatch, name):
    monkeypatch.setattr(ffmpeg.sys, "platform", "win32")
    path = "C:\\v\\" + name
    line = ffmpeg.join_command(["ffmpeg", "-i", path, "-map", "0:a?"])
    assert line == f'ffmpeg -i "{path}" -map "0:a?"'


@pytest.mark.parametrize("name", ["a$(calc).mp4", "%PATH%.mp4", "wow!.mp4", "tick`x.mp4"])
def test_windows_command_refuses_names_a_shell_would_expand(monkeypatch, name):
    monkeypatch.setattr(ffmpeg.sys, "platform", "win32")
    line = ffmpeg.join_command(["ffmpeg", "-i", "C:\\v\\" + name, "out.mkv"])
    assert line == ffmpeg.WINDOWS_UNSAFE and name not in line
