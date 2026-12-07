"""The measurement must agree with physics (tasks/test-strategy.md, KA tests)."""
import math
import re
import shutil

import pytest

from tests.helpers import encoded_clip, ffmpeg, lossless_x264, reference_clip, x264
from vqa.config import Settings
from vqa.decision import aggregate, point_passes
from vqa.ffmpeg import has_filter, run_cmd, tool, vmaf_backend
from vqa.integrity import alignment_offset
from vqa.metrics import build_filter_graph, measure, metric_geometry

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
    assert_identical(score(sdr, lossless_x264(ref.path, work / "qp0.mkv")))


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


def test_ka4_one_frame_shift_is_visible(sdr):
    _, ref, work = sdr
    aligned = score(sdr, x264(ref.path, work / "al.mkv", 20))
    moved = x264(ref.path, work / "mv.mkv", 20, "-vf",
                 f"tpad=start=1:start_mode=clone,trim=end_frame={ref.frames}")
    assert score(sdr, moved).mean < aligned.mean - 3
    assert alignment_offset(ref, moved, work) == 1


def test_ka5_wrong_colour_range_is_visible(sdr):
    _, ref, work = sdr
    right = score(sdr, x264(ref.path, work / "ok.mkv", 20))
    wrong = score(sdr, x264(ref.path, work / "range.mkv", 20, "-vf",
                            "scale=in_range=full:out_range=limited"))
    assert wrong.mean < right.mean - 2


def test_ka5_10bit_lossless_round_trip(fx_10bit, tmp_path):
    info, ref = reference_clip(fx_10bit, tmp_path)
    enc = lossless_x264(ref.path, tmp_path / "qp0.mkv")
    assert_identical(measure(ref, enc, info, Settings(), tmp_path, vmaf_backend()))


@pytest.mark.parametrize("fixture", ["fx_portrait", "fx_scope"])
def test_ka6_other_shapes_score_like_16_by_9(request, sdr, tmp_path, fixture):
    _, ref, work = sdr
    baseline = score(sdr, x264(ref.path, work / "g.mkv", 30)).mean
    info, other = reference_clip(request.getfixturevalue(fixture), tmp_path)
    enc = x264(other.path, tmp_path / "g.mkv", 30)
    got = measure(other, enc, info, Settings(), tmp_path, vmaf_backend())
    assert abs(got.mean - baseline) < 3
    shutil.copy(other.path, tmp_path / "same.mkv")
    assert_identical(measure(other, encoded_clip(tmp_path / "same.mkv"), info, Settings(),
                             tmp_path, vmaf_backend()))


def test_ka8_localised_damage_shows_in_the_low_percentile(sdr):
    _, ref, work = sdr
    # 6 of 60 frames (10 %) heavily blurred
    blurred = x264(ref.path, work / "blur.mkv", 12, "-vf",
                   "gblur=sigma=8:enable='between(n,30,35)'")
    got = score(sdr, blurred)
    assert got.mean > 85
    assert got.p5 < got.mean - 30


def test_ka11_psnr_agrees_with_ffmpeg(sdr):
    info, ref, work = sdr
    enc = x264(ref.path, work / "psnr.mkv", 30)
    from_vmaf = score(sdr, enc).psnr
    out_w, out_h, _ = metric_geometry(info.width, info.height, Settings())
    graph = build_filter_graph(out_w, out_h, ref.pix_fmt) + ";[dist][ref]psnr=stats_file=psnr.log"
    done = run_cmd(["ffmpeg", "-i", "psnr.mkv", "-i", "ref.mkv", "-lavfi", graph, "-f", "null", "-"],
                   timeout=120, cwd=work)
    assert done.returncode == 0, done.stderr[-500:]
    values = [float(v) for v in re.findall(r"psnr_y:([0-9.]+)", (work / "psnr.log").read_text())]
    assert len(values) == ref.frames
    assert abs(from_vmaf - sum(values) / len(values)) < 0.2


def test_ka8_localised_damage_fails_the_pass_rule(sdr):
    _, ref, work = sdr
    blurred = x264(ref.path, work / "blur2.mkv", 12, "-vf",
                   "gblur=sigma=8:enable='between(n,30,35)'")
    got = score(sdr, blurred)
    s = Settings(target_vmaf=got.mean - 1)          # the mean alone would pass
    assert not point_passes(aggregate(12, 12, [got], [blurred], s), s)
