import shlex
from dataclasses import replace

import pytest

from tests.helpers import ffmpeg, make_info, stream_facts
from tests.test_models import sample_result
from vqa import encoders, terminal
from vqa.encoders.base import build_encode_cmd, encode_warnings
from vqa.estimate import estimate_full_bytes, recommended_command
from vqa.ffmpeg import run_cmd
from vqa.models import Decision
from vqa.probe import probe_video


def result(**info_changes):
    base = sample_result()          # optimum q=23: 375000 bytes against 750000 source bytes
    return replace(base, video=replace(base.video, **info_changes))


def test_estimate_scales_the_clip_ratio_to_the_whole_video():
    assert estimate_full_bytes(result(video_bytes=2_000_000)) == 1_000_000


@pytest.mark.parametrize("broken", [
    result(video_bytes=0),
    replace(result(), windows=[replace(result().windows[0], source_bytes=0)]),
    replace(result(), decision=Decision(None, "unreachable", "low", [])),
])
def test_estimate_unknown(broken):
    assert estimate_full_bytes(broken) is None


def test_command_quotes_awkward_names(tmp_path):
    source = tmp_path / "we:ird, 'na[me]=.mp4"
    command = recommended_command(result(path=source))
    words = shlex.split(command)
    assert words[words.index("-i") + 1] == str(source)
    assert words[-1] == str(tmp_path / "we:ird, 'na[me]=.x264.mkv")
    assert words[words.index("-crf") + 1] == "23"
    assert "-fps_mode" not in words


def test_no_command_without_an_optimum():
    assert recommended_command(replace(result(), decision=Decision(None, "failed", "low", []))) is None


def test_user_command_maps_video_audio_and_subtitles(tmp_path):
    info = make_info(subtitle_codecs=["subrip", "mov_text"])
    cmd = build_encode_cmd(encoders.get("x264"), "i", "o", 23, None, info, for_user=True)
    assert cmd[4:10] == ["-map", "0:V:0", "-map", "0:a?", "-map", "0:s?"]
    assert cmd[-7:] == ["-c:a", "copy", "-c:s", "copy", "-c:s:1", "srt", "o"]
    assert "-vf" not in cmd


def test_user_command_deinterlaces_like_the_test_clips():
    info = make_info(is_interlaced=True)
    spec = encoders.get("x264")
    user = build_encode_cmd(spec, "i", "o", 23, None, info, for_user=True)
    assert user[user.index("-vf") + 1] == "bwdif=mode=send_frame"
    assert "-vf" not in build_encode_cmd(spec, "i", "o", 23, None, info)


@pytest.mark.parametrize("pix_fmt,warns", [
    ("yuv420p", False), ("yuvj420p", False), ("nv12", False), ("p010le", False),
    ("yuv422p10le", True), ("yuv444p", True), ("gbrp", True),
])
def test_reduced_colour_resolution_is_reported(pix_fmt, warns):
    found = encode_warnings(encoders.get("x264"), make_info(pix_fmt=pix_fmt))
    assert any("4:2:0" in w for w in found) is warns


def test_terminal_lines():
    point = sample_result().points[0]
    assert "q=23" in terminal.point_line(point) and "pass" in terminal.point_line(point)
    bad = replace(point, valid=False, invalid_reason="clip 2: the encode failed")
    assert "clip 2: the encode failed" in terminal.point_line(bad)


def test_summary_table(capsys):
    done = replace(result(video_bytes=2_000_000), recommended_cmd="ffmpeg -i [x] out",
                   est_full_bytes=1_000_000)
    done.video.path = done.video.path.with_name("[bold]a.mp4")
    none = replace(sample_result(), decision=Decision(None, "failed", "low", ["Nothing works."]))
    terminal.print_summary([done, none])
    out = capsys.readouterr().out
    for text in ("50%", "ffmpeg -i [x] out", "Nothing works.", "n/a", "cover art"):
        assert text in out


@pytest.fixture(scope="module")
def many_tracks(tmp_path_factory):
    """Video, audio, MP4 text subtitles; plus a timecode track and cover art variants."""
    work = tmp_path_factory.mktemp("tracks")
    (work / "s.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n")
    video = ["-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2"]
    ffmpeg(*video, "-f", "lavfi", "-i", "sine=duration=2", "-i", work / "s.srt",
           "-c:v", "libx264", "-c:a", "aac", "-c:s", "mov_text", work / "subs.mp4")
    ffmpeg(*video, "-c:v", "libx264", "-timecode", "00:00:00:00", work / "timecode.mov")
    ffmpeg("-f", "lavfi", "-i", "color=red:size=300x300", "-frames:v", "1", work / "c.png")
    ffmpeg("-i", work / "c.png", "-i", work / "subs.mp4", "-map", "0", "-map", "1:v", "-c", "copy",
           "-disposition:v:0", "attached_pic", work / "cover_first.mp4")
    return work


@pytest.mark.ffmpeg
@pytest.mark.parametrize("name", ["subs.mp4", "timecode.mov", "cover_first.mp4"])
def test_printed_command_runs_on_awkward_containers(many_tracks, tmp_path, name):
    info = probe_video(many_tracks / name)
    target = tmp_path / "out.mkv"
    cmd = build_encode_cmd(encoders.get("x264"), info.path, target, 30, "veryfast", info,
                           for_user=True)
    done = run_cmd(cmd, timeout=120)
    assert done.returncode == 0, done.stderr[-800:]
    assert stream_facts(target)[2] == 60


@pytest.mark.ffmpeg
def test_cover_art_listed_first_is_never_analysed(many_tracks, tmp_path):
    from vqa.clips import extract_reference
    from vqa.config import Settings
    from vqa.models import ClipWindow
    from vqa.sampling import read_packets
    info = probe_video(many_tracks / "cover_first.mp4")
    assert info.width == 320 and info.subtitle_codecs == []
    ref = extract_reference(info, ClipWindow(0, 0.0, 2.0, "even", 0), tmp_path, Settings())
    assert ref.frames == 60 and probe_video(ref.path).width == 320
    assert len(read_packets(info, Settings())) == 60


@pytest.mark.slow
@pytest.mark.ffmpeg
def test_printed_command_runs_as_pasted(fx_sdr, tmp_path):
    source = tmp_path / "we:ird, 'na[me]=.mp4"
    source.write_bytes(fx_sdr.read_bytes())
    command = recommended_command(replace(sample_result(), video=probe_video(source)))
    done = run_cmd(["sh", "-c", command.replace("ffmpeg ", "ffmpeg -v error ", 1)], timeout=300)
    assert done.returncode == 0, done.stderr[-800:]
    assert (tmp_path / "we:ird, 'na[me]=.x264.mkv").stat().st_size > 0
