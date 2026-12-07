import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from tests.helpers import make_info
from tests.test_models import sample_result
from vqa import cli
from vqa.encoders.detect import EncoderStatus
from vqa.models import Decision


def parse(*argv):
    return cli.build_parser().parse_args(argv)


def test_flags_become_settings(tmp_path):
    args = parse("a.mp4", "--target", "97", "--low-margin", "4", "--clips", "3",
                 "--clip-duration", "5", "--upscaled-source", "--workdir", str(tmp_path / "w"),
                 "--results", "r.json", "--report", "r.html", "--no-resume",
                 "--timeout-scale", "2", "--threads", "4", "--no-verify", "--verify-seconds", "30")
    s = cli.settings_from(args)
    assert (s.target_vmaf, s.low_margin, s.num_clips, s.clip_duration) == (97.0, 4.0, 3, 5.0)
    assert (s.upscaled_source, s.resume, s.timeout_scale, s.threads) == (True, False, 2.0, 4)
    assert (s.verify, s.verify_seconds) == (False, 30.0)
    assert (s.results_path, s.report_path) == (Path("r.json"), Path("r.html"))
    assert s.workdir == (tmp_path / "w").resolve()


def test_defaults():
    s = cli.settings_from(parse())
    assert (s.target_vmaf, s.verify, s.resume, s.workdir) == (95.0, True, True, None)


@pytest.mark.parametrize("argv", [
    ["--target", "0"], ["--target", "101"], ["--target", "good"], ["--clips", "0"],
    ["--clip-duration", "-1"], ["--timeout-scale", "0"], ["--preset", "x264"],
])
def test_bad_values_are_usage_errors(argv):
    with pytest.raises(SystemExit) as error:
        parse(*argv)
    assert error.value.code == 2


def test_discover_resolves_files_and_folders(tmp_path, monkeypatch):
    for name in ("b.MKV", "a.mp4", "notes.txt", "we:ird.mov"):
        (tmp_path / name).write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    assert [p.name for p in cli.discover([])] == ["a.mp4", "b.MKV", "we:ird.mov"]
    got = cli.discover(["we:ird.mov", "a.mp4"])
    assert got == [tmp_path.resolve() / "we:ird.mov", tmp_path.resolve() / "a.mp4"]
    assert all(p.is_absolute() for p in got)
    with pytest.raises(cli.UsageError):
        cli.discover(["nothing.mp4"])


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Everything external replaced; records what would have been analysed."""
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    runs = []
    state = {"backend": "cli", "optimal": 20, "disk": None, "raise": None}

    def analyse(info, spec, preset, s, backend, on_point=None):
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


def test_non_interactive_run_uses_defaults(world, capsys):
    assert cli.main(["--yes"]) == 0
    assert world["runs"] == [("v.mp4", "x265", "slow", 95.0, "cli")]
    out = capsys.readouterr().out
    assert "verification" in out.lower() and "a warning" in out


def test_encoders_and_presets_from_flags(world):
    code = cli.main(["v.mp4", "--encoder", "x264", "--encoder", "svtav1",
                     "--preset", "x264=fast", "--yes"])
    assert code == 0
    assert [(r[1], r[2]) for r in world["runs"]] == [("x264", "fast"), ("svtav1", "6")]


@pytest.mark.parametrize("argv,message", [
    (["--encoder", "nope"], "Unknown encoder"),
    (["--encoder", "h264_nvenc"], "absent"),
    (["--encoder", "x264", "--preset", "x264=warp"], "preset"),
    (["--preset", "nope=1"], "Unknown encoder"),
])
def test_unusable_choices_exit_2(world, capsys, argv, message):
    assert cli.main([*argv, "--yes"]) == 2
    assert message in capsys.readouterr().out and world["runs"] == []


def test_results_file_gets_the_command(world, capsys):
    from vqa.pipeline import load_results
    assert cli.main(["--yes"]) == 0
    (saved,) = load_results(Path("vqa_results.json")).values()
    assert saved.recommended_cmd.startswith("ffmpeg -y -i ")
    assert saved.recommended_cmd in capsys.readouterr().out


def test_no_result_exits_1(world):
    world["optimal"] = None
    assert cli.main(["--yes"]) == 1


def test_missing_vmaf_needs_confirmation(world, capsys):
    world["backend"] = "none"
    assert cli.main([]) == 2
    assert "LOW confidence" in capsys.readouterr().out and world["runs"] == []
    assert cli.main(["--yes"]) == 0 and world["runs"][0][4] == "none"


def test_low_disk_space_needs_confirmation(world):
    world["disk"] = "Only 1 GB is free."
    assert cli.main([]) == 2 and world["runs"] == []
    assert cli.main(["--yes"]) == 0


def test_ctrl_c_exits_130_and_says_where_results_are(world, capsys):
    world["raise"] = KeyboardInterrupt()
    assert cli.main(["--yes"]) == 130
    assert "vqa_results.json" in capsys.readouterr().out


def test_damaged_results_file_exits_2(world, tmp_path, capsys):
    Path("vqa_results.json").write_text("{ nope")
    assert cli.main(["--yes"]) == 2
    assert "results file" in capsys.readouterr().out


def test_missing_tool_and_dependency(world, monkeypatch, capsys):
    monkeypatch.setattr(cli, "tool", lambda name: None)
    assert cli.main(["--yes"]) == 2 and "ffmpeg" in capsys.readouterr().out
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    assert cli.main(["--yes"]) == 2
    assert "pip install" in capsys.readouterr().out


def test_list_encoders_prints_all_sixteen(world, capsys):
    assert cli.main(["--list-encoders"]) == 0
    rows = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  ")]
    assert len(rows) == 16 and any("absent" in row for row in rows)


def test_interactive_menu(world, monkeypatch):
    asked = []

    class Answer:
        def __init__(self, value):
            self.value = value

        def ask(self):
            return self.value

    def prompt(message, *args, **kwargs):
        asked.append(message)
        for key, value in (("Encoders", ["svtav1"]), ("preset", "4"), ("target", 97.0),
                           ("Source", False), ("Analyse", True)):
            if key.lower() in message.lower():
                return Answer(value)
        raise AssertionError(message)

    import questionary
    for name in ("confirm", "checkbox", "select"):
        monkeypatch.setattr(questionary, name, prompt)
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    assert cli.main([]) == 0
    assert world["runs"] == [("v.mp4", "svtav1", "4", 97.0, "cli")]
    assert len(asked) == 5


def test_help_and_version_need_no_ffmpeg(tmp_path):
    env = {**os.environ, "PATH": str(tmp_path)}
    for flag in ("--help", "--version"):
        done = subprocess.run([sys.executable, "-m", "vqa", flag], capture_output=True, text=True,
                              env=env)
        assert done.returncode == 0 and "vqa" in done.stdout


@pytest.mark.slow
@pytest.mark.ffmpeg
@pytest.mark.vmaf
@pytest.mark.enc_x264
def test_real_non_interactive_run(fx_sdr, tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "vqa", str(fx_sdr), "--encoder", "x264", "--yes",
         "--results", str(tmp_path / "r.json"), "--report", str(tmp_path / "r.html")],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, cwd=Path(__file__).parent.parent)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "r.json").is_file()
