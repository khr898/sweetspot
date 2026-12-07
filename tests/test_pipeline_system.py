"""S1 and S3: real runs."""
from dataclasses import replace
from html import escape
from pathlib import Path

import pytest

from vqa import cli, encoders
from vqa.config import Settings
from vqa.ffmpeg import vmaf_backend
from vqa.pipeline import analyse_video, load_results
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
    assert first.verified, first.decision
    assert not points[first.decision.optimal_q + 1].passed
    assert all(p.valid and p.clips[0].metric == "vmaf" for p in first.points)

    again = analyse_video(info, spec, None, replace(settings, resume=False), vmaf_backend())
    assert again.decision.optimal_q == first.decision.optimal_q

    assert list(load_results(settings.results_path)), "the results file is written"
    assert cli.main(["--report-only", "--results", str(settings.results_path),
                     "--report", str(tmp_path / "report.html")]) == 0
    assert escape(info.path.name) in (tmp_path / "report.html").read_text()


@pytest.mark.parametrize("fixture", ["fx_weird_name", "fx_short", "fx_vfr", "fx_10bit",
                                     "fx_static"])
def test_s3_awkward_files_give_a_result_or_a_reason(request, fixture, tmp_path, monkeypatch):
    video = request.getfixturevalue(fixture)
    monkeypatch.chdir(tmp_path)
    code = cli.main([str(video), "--encoder", "x264", "--preset", "x264=veryfast", "--yes"])
    assert code in (0, 1)
    (result,) = load_results(Path("vqa_results.json")).values()
    assert result.metric == "vmaf"
    assert all(clip.metric == "vmaf" for p in result.points for clip in p.clips)
    assert result.decision.optimal_q is not None or result.decision.warnings
    assert escape(video.name) in Path("video_quality_report.html").read_text()
