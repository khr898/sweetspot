"""S1: a real run on the standard fixture."""
from dataclasses import replace

import pytest

from vqa import encoders
from vqa.config import Settings
from vqa.ffmpeg import vmaf_backend
from vqa.pipeline import analyse_video
from vqa.probe import probe_video

pytestmark = [pytest.mark.slow, pytest.mark.ffmpeg, pytest.mark.vmaf, pytest.mark.enc_x264]


def test_s1_full_run(fx_sdr, tmp_path):
    settings = Settings(results_path=tmp_path / "r.json", workdir=tmp_path / "work")
    info = probe_video(fx_sdr)
    spec = encoders.get("x264")
    first = analyse_video(info, spec, None, settings, vmaf_backend())

    assert first.decision.status == "found", first.decision
    points = {p.q: p for p in first.points}
    assert points[first.decision.optimal_q].passed
    assert not points[first.decision.optimal_q + 1].passed
    assert all(p.valid and p.clips[0].metric == "vmaf" for p in first.points)

    again = analyse_video(info, spec, None, replace(settings, resume=False), vmaf_backend())
    assert again.decision.optimal_q == first.decision.optimal_q
