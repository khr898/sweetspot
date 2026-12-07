import pytest

from tests.helpers import make_info
from vqa.config import Settings
from vqa.ffmpeg import CmdResult
from vqa.sampling import choose_windows, read_packets, select_clips


def packets(duration, size_at):
    """One packet every 0.5 s whose size depends on the second it falls in."""
    return [(i / 2, size_at(i // 2)) for i in range(int(duration * 2))]


def assert_sound(windows, duration):
    assert [w.index for w in windows] == list(range(len(windows)))
    for a, b in zip(windows, windows[1:]):
        assert a.start + a.duration <= b.start + 1e-9, "windows overlap"
    for w in windows:
        assert w.start >= 0 and w.start + w.duration <= duration + 1e-9


def test_hardest_stretches_are_chosen_with_a_gap():
    busy = {100, 101, 300, 301, 500, 501}
    got = choose_windows(packets(600, lambda sec: 9000 if sec in busy else 1000 + sec % 7),
                         make_info(duration=600.0), Settings())
    assert_sound(got, 600)
    hard = [w for w in got if w.kind == "hard"]
    assert len(got) == 5 and len(hard) == 3
    for second in (100, 300, 500):
        assert any(w.start <= second and second + 2 <= w.start + w.duration for w in hard)
    starts = [w.start for w in got]
    assert all(abs(a - b) >= 16 for i, a in enumerate(starts) for b in starts[i + 1:])
    assert all(w.source_bytes > 0 for w in got)


def test_source_bytes_counts_packets_inside_the_window():
    got = choose_windows(packets(600, lambda sec: 1000), make_info(duration=600.0), Settings())
    assert [w.source_bytes for w in got] == [16 * 1000] * 5


@pytest.mark.parametrize("data", [packets(600, lambda sec: 1000), []])
def test_flat_or_unknown_bitrate_gives_even_spacing(data):
    got = choose_windows(data, make_info(duration=600.0), Settings())
    assert_sound(got, 600)
    assert [w.kind for w in got] == ["even"] * 5
    assert got[0].start == pytest.approx(12.0) and got[-1].start == pytest.approx(580.0)
    gaps = [b.start - a.start for a, b in zip(got, got[1:])]
    assert max(gaps) == pytest.approx(min(gaps))


def test_flat_medium_length_file_gets_only_what_fits():
    got = choose_windows([], make_info(duration=20.0), Settings())
    assert_sound(got, 20)
    assert len(got) == 2


def test_short_file_gives_one_centred_window():
    got = choose_windows([], make_info(duration=12.0), Settings())
    assert [(w.start, w.duration, w.kind) for w in got] == [(2.0, 8.0, "even")]


def test_file_shorter_than_a_clip_gives_one_shortened_window():
    got = choose_windows([], make_info(duration=3.0), Settings())
    assert [(w.start, w.duration) for w in got] == [(0.0, 3.0)]


@pytest.mark.parametrize("duration", [16.0, 17.0, 45.0, 90.0, 200.0])
def test_windows_never_overlap(duration):
    got = choose_windows(packets(duration, lambda sec: 1000 + (sec * 37) % 900),
                         make_info(duration=duration), Settings())
    assert got
    assert_sound(got, duration)


def test_read_packets_skips_bad_rows_and_starts_at_zero():
    text = "1.4,100,\nN/A,5\n1.9,200,K__\nrubbish\n\n"
    seen = {}

    def run(cmd, timeout):
        seen["timeout"] = timeout
        return CmdResult(0, text, "", False, 0.0)

    got = read_packets(make_info(duration=500.0), Settings(), run=run)
    assert got == [(0.0, 100), (pytest.approx(0.5), 200)]
    assert seen["timeout"] == 500


def test_read_packets_failure_is_empty():
    run = lambda cmd, timeout: CmdResult(1, "0,1\n", "boom", False, 0.0)
    assert read_packets(make_info(), Settings(), run=run) == []


@pytest.mark.ffmpeg
def test_real_packets(fx_sdr):
    from vqa.probe import probe_video
    info = probe_video(fx_sdr)
    assert len(read_packets(info, Settings())) == 180
    windows = select_clips(info, Settings())
    assert len(windows) == 1 and windows[0].source_bytes > 0
