"""G1 / G2: the Netflix pair must reproduce its published score.

Expected value 76.6678 (model vmaf_v0.6.1, mean pooling), from `test_run_vmaf_runner` in
https://github.com/Netflix/vmaf/blob/master/python/test/quality_runner_test.py
(asserted there as VMAF_score 76.66783025). Tolerance 0.1.
"""
from pathlib import Path

import pytest

from vqa.ffmpeg import has_filter, run_cmd, tool
from vqa.metrics import parse_vmaf_log

DATA = Path(__file__).parent / "golden" / "data"
REF, DIST = DATA / "src01_hrc00_576x324.yuv", DATA / "src01_hrc01_576x324.yuv"
EXPECTED = 76.6678

pytestmark = pytest.mark.golden


def command(backend):
    if backend == "cli":
        return ["vmaf", "-r", str(REF), "-d", str(DIST), "-w", "576", "-h", "324", "-p", "420",
                "-b", "8", "--model", "version=vmaf_v0.6.1", "--json", "-o", "vmaf.json", "-q"]
    raw = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "576x324"]
    return ["ffmpeg", *raw, "-i", str(DIST), *raw, "-i", str(REF), "-lavfi",
            "libvmaf=model=version=vmaf_v0.6.1:log_fmt=json:log_path=vmaf.json", "-f", "null", "-"]


@pytest.mark.parametrize("backend", ["cli", "ffmpeg"])
def test_netflix_pair(backend, tmp_path):
    available = tool("vmaf") if backend == "cli" else has_filter("libvmaf")
    if not available:
        pytest.skip(f"the {backend} VMAF backend is not available here")
    result = run_cmd(command(backend), timeout=300, cwd=tmp_path)
    assert result.returncode == 0, result.stderr[-1000:]
    score = parse_vmaf_log(tmp_path / "vmaf.json")
    assert score.frames == 48
    assert score.mean == pytest.approx(EXPECTED, abs=0.1)
