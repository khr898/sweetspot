import pytest

from tests.helpers import make_info
from vqa import encoders
from vqa.config import Settings
from vqa.decision import aggregate, decide, point_passes
from vqa.models import ClipScore, EncodedClip

X264 = encoders.get("x264")                  # c == q, range 10..40
INFO = make_info(video_bitrate_kbps=1000.0)
S = Settings()


def clip(mean=96.0, p5=92.0, metric="vmaf", psnr=44.0, ssim=0.99):
    return ClipScore(metric, mean, p5, p5, p5, mean, psnr, ssim, 100)


def encoded(size=100_000, duration=8.0, frames=240, seconds=2.0):
    return EncodedClip("e.mkv", size, duration, frames, seconds)


def point(q, mean=96.0, clips=None, size=100_000, **kw):
    clips = clips or [clip(mean=mean, p5=mean - 2, **kw) for _ in range(5)]
    got = aggregate(q, q, clips, [encoded(size) for _ in clips], S)
    got.passed = point_passes(got, S)
    return got


def verdict(*points, info=INFO, spec=X264, s=S):
    return decide(list(points), spec, info, s)


def test_aggregate_fields():
    got = aggregate(20, 20, [clip(98, 95), clip(94, 90, psnr=40.0)],
                    [encoded(1_000_000, 8.0, 240, 2.0), encoded(500_000, 4.0, 120, 4.0)], S)
    assert got.valid and got.invalid_reason is None
    assert (got.mean, got.worst_clip_mean, got.worst_p5, got.psnr) == (96.0, 94, 90, 42.0)
    assert got.total_bytes == 1_500_000
    assert got.bitrate_kbps == pytest.approx(1000.0)
    assert got.encode_fps == pytest.approx(60.0)


@pytest.mark.parametrize("clips,word", [
    ([], "no clips"),
    ([clip(), None], "clip 2"),
    ([clip(), clip(metric="ssim")], "different metrics"),
])
def test_aggregate_never_averages_an_incomplete_point(clips, word):
    got = aggregate(20, 20, clips, [encoded()] * len(clips), S)
    assert not got.valid and word in got.invalid_reason
    assert (got.mean, got.worst_p5, got.bitrate_kbps, got.total_bytes) == (0, 0, 0, 0)
    assert got.clips == [] and not point_passes(got, S)


@pytest.mark.parametrize("clips,passes", [
    ([clip(95, 89)], True),
    ([clip(94.9, 94)], False),                       # mean below target
    ([clip(99, 99), clip(99, 88.9)], False),         # one clip's low frames too bad
    ([clip(98.5, 0, "ssim"), clip(99, 0, "ssim")], True),
    ([clip(98.4, 0, "ssim"), clip(100, 0, "ssim")], False),
])
def test_pass_rule(clips, passes):
    assert point_passes(aggregate(1, 1, clips, [encoded()] * len(clips), S), S) is passes


def test_found_with_confirmed_boundary():
    got = verdict(point(10, 99), point(20, 96), point(21, 94))
    assert (got.status, got.optimal_q, got.confidence, got.warnings) == ("found", 20, "high", [])


def test_isolated_pass_beyond_a_failure_is_ignored():
    got = verdict(point(10, 99), point(20, 96), point(21, 94), point(30, 95.2))
    assert got.optimal_q == 20 and got.confidence == "medium"
    assert any("non-monotonic: q=30 passed beyond a failure" in w for w in got.warnings)


def test_rising_mean_lowers_confidence():
    got = verdict(point(10, 97), point(20, 98), point(21, 94))
    assert got.optimal_q == 20 and got.confidence == "medium"
    assert any("rose" in w for w in got.warnings)


def test_small_rise_is_within_tolerance():
    assert verdict(point(10, 96.0), point(20, 96.2), point(21, 94)).confidence == "high"


def test_unconfirmed_boundary():
    assert verdict(point(10, 99), point(20, 96), point(25, 90)).confidence == "medium"
    invalid = aggregate(21, 21, [None], [encoded()], S)
    got = verdict(point(10, 99), point(20, 96), invalid)
    assert got.confidence == "medium" and any("q=21" in w for w in got.warnings)


def test_unreachable():
    got = verdict(point(10, 90), point(40, 60))
    assert (got.status, got.optimal_q, got.confidence) == ("unreachable", None, "low")
    assert got.warnings


def test_range_limited():
    got = verdict(point(10, 99), point(40, 96))
    assert (got.status, got.optimal_q, got.confidence) == ("range_limited", 40, "medium")


def test_failed_when_nothing_is_valid():
    got = verdict(aggregate(10, 10, [None], [encoded()], S))
    assert (got.status, got.optimal_q, got.confidence) == ("failed", None, "low")
    assert any("clip 1" in w for w in got.warnings)
    assert verdict().status == "failed"


def test_higher_is_better_encoder_reports_its_own_q():
    spec = encoders.get("h264_vt")                        # c = -q
    points = [point(-70, 96), point(-69, 94)]
    points[0].q, points[1].q = 70, 69
    got = verdict(*points, spec=spec)
    assert got.optimal_q == 70


def test_ssim_results_are_low_confidence():
    got = verdict(point(10, 99.5, metric="ssim"), point(11, 98.0, metric="ssim"))
    assert got.optimal_q == 10 and got.confidence == "low"
    assert any("SSIM" in w for w in got.warnings)


def test_hdr_is_capped_at_medium():
    got = verdict(point(20, 96), point(21, 94), info=make_info(is_hdr=True, bit_depth=10))
    assert got.confidence == "medium" and any("HDR" in w for w in got.warnings)


@pytest.mark.parametrize("count,confidence", [(1, "low"), (2, "medium"), (3, "high")])
def test_clip_count(count, confidence):
    got = verdict(point(20, clips=[clip(96, 92)] * count), point(21, clips=[clip(90, 80)] * count))
    assert got.confidence == confidence


def test_low_psnr_warns_but_keeps_the_answer():
    got = verdict(point(20, 96, psnr=36.0), point(21, 94))
    assert (got.optimal_q, got.confidence) == (20, "high")
    assert any("PSNR" in w for w in got.warnings)


def test_very_low_bitrate_warns_but_keeps_the_answer():
    # 5 clips x 100 kB over 40 s = 100 kbps; the source runs at 5000 kbps (2 %)
    got = verdict(point(20, 96), point(21, 94), info=make_info(video_bitrate_kbps=5000.0))
    assert got.optimal_q == 20
    assert any("bitrate" in w for w in got.warnings)


def test_encoder_limits_are_reported():
    got = verdict(point(-70, 96), point(-69, 94), spec=encoders.get("h264_vt"),
                  info=make_info(bit_depth=10))
    assert any("8-bit" in w for w in got.warnings)


def unmeasured(q):
    return aggregate(q, q, [None], [], S)


def test_an_unmeasured_better_quality_neighbour_caps_at_medium():
    got = verdict(point(10), unmeasured(18), point(19), point(20, mean=90))
    assert (got.optimal_q, got.confidence) == (19, "medium")


def test_an_unmeasured_value_further_from_the_answer_does_not_cap():
    got = verdict(point(10), unmeasured(14), point(18), point(19), point(20, mean=90))
    assert (got.optimal_q, got.confidence) == (19, "high")
