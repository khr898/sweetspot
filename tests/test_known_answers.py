"""The measurement must agree with physics (tasks/test-strategy.md, KA tests)."""
import math
import shutil

import pytest

from tests.helpers import encoded_clip, ffmpeg, reference_clip, x264
from vqa.config import Settings
from vqa.ffmpeg import has_filter, tool, vmaf_backend
from vqa.metrics import measure

pytestmark = [pytest.mark.ffmpeg, pytest.mark.vmaf]


@pytest.fixture(scope="module")
def sdr(fx_sdr, tmp_path_factory):
    work = tmp_path_factory.mktemp("ka")
    info, ref = reference_clip(fx_sdr, work)
    return info, ref, work


def score(sdr, enc, backend=None):
    info, ref, work = sdr
    got = measure(ref, enc, info, Settings(), work, backend or vmaf_backend())
    assert got is not None
    return got


def assert_identical(got):
    assert got.metric == "vmaf" and got.mean >= 97
    assert got.psnr >= 60 or math.isinf(got.psnr)
    assert got.ssim >= 0.999


def test_ka1_identity(sdr):
    _, ref, work = sdr
    shutil.copy(ref.path, work / "same.mkv")
    got = score(sdr, encoded_clip(work / "same.mkv"))
    assert_identical(got)
    assert got.frames == ref.frames == 60


def test_ka2_lossless_encode(sdr):
    _, ref, work = sdr
    assert_identical(score(sdr, x264(ref.path, work / "qp0.mkv", 0, "-qp", "0")))


def test_ka3_quality_ladder_is_ordered(sdr):
    _, ref, work = sdr
    rungs = [x264(ref.path, work / f"crf{crf}.mkv", crf) for crf in (12, 24, 36, 48)]
    scores = [score(sdr, enc) for enc in rungs]
    for higher, lower in zip(scores, scores[1:]):
        assert higher.mean > lower.mean and higher.psnr > lower.psnr
    sizes = [enc.size_bytes for enc in rungs]
    assert sizes == sorted(sizes, reverse=True) and len(set(sizes)) == 4
    assert scores[-1].mean < scores[0].mean - 15


def test_ka7_unrelated_clip_scores_low(sdr):
    _, ref, work = sdr
    ffmpeg("-f", "lavfi", "-i", "mandelbrot=size=640x360:rate=30", "-frames:v", ref.frames,
           "-pix_fmt", "yuv420p", "-c:v", "ffv1", work / "other.mkv")
    assert score(sdr, encoded_clip(work / "other.mkv")).mean < 40


def test_ka9_repeatable(sdr):
    _, ref, work = sdr
    enc = x264(ref.path, work / "rep.mkv", 30)
    assert abs(score(sdr, enc).mean - score(sdr, enc).mean) < 0.01


def test_ka10_backends_agree(sdr):
    if not (has_filter("libvmaf") and tool("vmaf")):
        pytest.skip("needs both backends")
    _, ref, work = sdr
    enc = x264(ref.path, work / "both.mkv", 30)
    a, b = score(sdr, enc, "ffmpeg"), score(sdr, enc, "cli")
    assert abs(a.mean - b.mean) < 0.5 and abs(a.psnr - b.psnr) < 0.1
