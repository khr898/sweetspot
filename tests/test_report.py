import html
import re
from dataclasses import replace
from pathlib import Path

import pytest

from tests.test_models import sample_result
from vqa import cli
from vqa.models import Decision
from vqa.pipeline import save_results
from vqa.report import build_report

SETTINGS = {"target_vmaf": 95.0, "low_margin": 6.0, "ssim_target": 0.985, "clip_duration": 8.0,
            "num_clips": 5, "hard_fraction": 0.6, "upscaled_source": False, "backend": "cli"}


def result(name="a.mp4", **changes):
    base = sample_result()
    video = replace(base.video, path=Path(name), video_bytes=2_000_000_000)
    return replace(base, video=video, settings=SETTINGS, fingerprint=name,
                   recommended_cmd=f"ffmpeg -i '{name}' out.mkv", est_full_bytes=560_000_000,
                   **changes)


def page(*results):
    return build_report(list(results), "2026-12-07 14:00")


def text_of(source):
    body = re.sub(r"<script.*?</script>", "", source, flags=re.S)
    return html.unescape(re.sub(r"<[^>]+>", " ", body))


def test_verdict_in_plain_words():
    text = " ".join(text_of(page(result())).split())
    assert "Use CRF 23 with preset slow. Confidence: High." in text
    assert "About 560.0 MB (72% smaller)" in text
    assert "compare source and result side by side once" in text
    assert "2026-12-07 14:00" in text and "vmaf_v0.6.1" in text and "target VMAF 95" in text


def test_user_text_is_escaped():
    name = "<img src=x onerror=1> we:ird, 'na[me]=.mp4"
    bad = result(name, decision=Decision(23, "found", "high", ["broke on <b>this</b>"]))
    got = page(bad)
    assert "<img src=x" not in got and "<b>this</b>" not in got
    assert html.escape(name) in got


def test_low_confidence_and_ssim_carry_a_banner():
    low = result(decision=Decision(23, "found", "low", []), metric="ssim", model=None)
    assert "Low confidence" in text_of(page(low))
    assert "SSIM" in text_of(page(low))
    assert 'class="banner"' not in page(result())


def test_no_recommendation():
    none = result(decision=Decision(None, "unreachable", "low", ["Try another encoder."]))
    none.recommended_cmd = none.est_full_bytes = None
    text = text_of(page(none))
    assert "No recommendation" in text and "Try another encoder." in text
    assert "Use CRF" not in text


def test_charts_show_three_quality_lines_and_both_limits():
    got = page(result())
    for label in ("mean", "worst clip mean", "worst 5th percentile", "target 95", "floor 89"):
        assert label in got


def test_invalid_points_are_never_plotted_as_zero():
    base = result()
    broken = replace(base.points[0], q=30, c=30, valid=False, invalid_reason="x", clips=[],
                     mean=0.0, worst_clip_mean=0.0, worst_p5=0.0, bitrate_kbps=0.0, passed=False)
    got = page(replace(base, points=[base.points[0], broken]))
    assert "q=30: no reading" in got
    assert not re.search(r'"x":\[23,30\]', got)


def test_per_clip_table_at_the_optimum():
    text = " ".join(text_of(page(result())).split())
    assert "0:00 even 96.00 93.00 91.00 44.0" in text


def test_report_is_deterministic():
    assert page(result()) == page(result())


def test_report_only_rebuilds_without_tools(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    save_results([result()], Path("vqa_results.json"))
    monkeypatch.setattr(cli, "tool", lambda name: pytest.fail("no tools needed"))
    assert cli.main(["--report-only"]) == 0
    first = Path("video_quality_report.html").read_text()
    assert cli.main(["--report-only"]) == 0
    assert Path("video_quality_report.html").read_text() == first
    assert "Use CRF 23" in first


def test_report_only_without_results(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--report-only"]) == 2
    assert "no saved results" in capsys.readouterr().out.lower()


def test_values_from_an_edited_results_file_are_escaped():
    edited = result(decision=Decision(23, 'high"><script>x</script>', 'high"><script>x</script>',
                                      []))
    assert "<script>x" not in page(edited)
