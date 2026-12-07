import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from vqa import cli, encoders, selftest
from vqa.config import Settings
from vqa.ffmpeg import vmaf_backend
from vqa.metrics import measure

pytestmark = [pytest.mark.ffmpeg, pytest.mark.vmaf, pytest.mark.enc_x264]


def run(tmp_path, measure_fn=measure):
    return selftest.run_checks(Settings(), vmaf_backend(), tmp_path, measure_fn=measure_fn,
                               specs=[encoders.get("x264")])


def test_all_checks_pass_here(tmp_path):
    checks = run(tmp_path)
    assert [c.name for c in checks] == [
        "KA1 identity", "KA3 quality ladder", "KA4 one-frame shift", "KA7 unrelated clip",
        "KA11 PSNR cross-check", "E1 x264 size follows quality", "E2 x264 score follows quality",
        "E3 x264 8-bit output", "E3 x264 10-bit output"]
    assert all(c.passed for c in checks), [c for c in checks if not c.passed]


def test_broken_measurement_fails_the_named_row(tmp_path, monkeypatch, capsys):
    def lies(*args, **kwargs):
        score = measure(*args, **kwargs)
        return replace(score, mean=88.0)                     # every reading is 88

    checks = run(tmp_path, lies)
    failed = {c.name for c in checks if not c.passed}
    assert {"KA1 identity", "KA7 unrelated clip"} <= failed

    monkeypatch.setattr(selftest, "run_checks", lambda *a, **k: checks)
    assert selftest.self_test(Settings(), None) == 1
    out = capsys.readouterr().out
    assert any("FAIL" in line and "KA1 identity" in line for line in out.splitlines())


def test_a_crashing_check_is_a_failure_not_a_crash(tmp_path):
    checks = run(tmp_path, lambda *a, **k: None)
    assert not checks[0].passed and checks[0].detail


def test_json_report_holds_no_local_paths(tmp_path, monkeypatch):
    checks = [selftest.Check("KA1 identity", False, f"could not read {tmp_path}/x")]
    monkeypatch.setattr(selftest, "run_checks", lambda *a, **k: checks)
    monkeypatch.setattr(selftest.tempfile, "gettempdir", lambda: str(tmp_path.parent))
    target = tmp_path / "out.json"
    assert selftest.self_test(Settings(), target) == 1
    data = json.loads(target.read_text())
    assert data["passed"] is False and data["backend"] and data["ffmpeg"].startswith("ffmpeg")
    assert len(data["encoders"]) == 16 and data["checks"][0]["name"] == "KA1 identity"
    assert str(tmp_path.parent) not in target.read_text()
    assert str(Path.home()) not in target.read_text()


def test_cli_flag(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(selftest, "self_test",
                        lambda s, json_path: seen.update(path=json_path) or 0)
    assert cli.main(["--self-test", "--json", str(tmp_path / "s.json")]) == 0
    assert seen["path"] == tmp_path / "s.json"


@pytest.mark.slow
def test_full_self_test_under_three_minutes():
    start = time.monotonic()
    done = subprocess.run([sys.executable, "-m", "vqa", "--self-test"], capture_output=True,
                          text=True, cwd=Path(__file__).parent.parent)
    assert done.returncode == 0, done.stdout + done.stderr
    assert time.monotonic() - start < 180
