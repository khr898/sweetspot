"""Rules from the specification that hold for the code base as a whole."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = sorted((ROOT / "vqa").rglob("*.py"))


def test_no_global_statements():
    assert [p.name for p in SOURCES if re.search(r"^\s*global ", p.read_text(), re.M)] == []


def test_subprocess_is_used_only_by_the_ffmpeg_module():
    users = [p.name for p in SOURCES
             if re.search(r"^\s*(import|from) subprocess\b", p.read_text(), re.M)]
    assert users == ["ffmpeg.py"]


def test_the_old_script_name_still_starts_the_tool(tmp_path):
    done = subprocess.run([sys.executable, str(ROOT / "video_quality_analyzer.py"), "--help"],
                          capture_output=True, text=True, cwd=tmp_path, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "--self-test" in done.stdout
