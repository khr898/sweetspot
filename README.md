# Sweetspot

Finds the smallest encode of your video that still looks like the source.

Pick a video and an encoder. Sweetspot cuts a few short clips, encodes them at several
quality settings, measures each against the lossless clip with VMAF, and tells you which
setting to use, how confident it is, the expected file size and the ffmpeg command to run.
It never shows a quality number that was not measured on that exact encode; if it cannot
measure properly, it says why and gives no recommendation.

![Report summary](docs/images/report-summary.webp)

![Report charts and per-clip scores](docs/images/report-charts.webp)

## Install

Prerequisites: Python 3.10+, and `ffmpeg`/`ffprobe` with VMAF (an ffmpeg built with
`libvmaf`, or the separate `vmaf` command) on your `PATH`. On macOS:
`brew install ffmpeg libvmaf`. On Windows: `winget install Gyan.FFmpeg`. Without VMAF the
tool falls back to SSIM and marks every result low confidence.

Then, in the project folder, install all Python requirements with one command:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -e ".[dev]"
```

On Windows, use `.venv\Scripts\python` wherever this file says `.venv/bin/python`.

## Usage

```bash
.venv/bin/python -m vqa path/to/video.mp4
```

Without `--yes` it asks for whatever your options leave open (encoder, preset, target).
A folder instead of a file analyses every video directly inside it.

| To do this | Add after `.venv/bin/python -m vqa` |
|------------|-------------------------------------|
| Use the defaults, no questions | `video.mp4 --yes` |
| Choose encoder and preset | `video.mp4 --encoder x265 --preset x265=medium --yes` |
| Try two encoders | `video.mp4 --encoder x265 --encoder svtav1 --yes` |
| Compare presets of one encoder | `video.mp4 --compare-presets x265=slow,medium --yes` |
| Aim for higher quality | `video.mp4 --target 97 --yes` |
| Quicker, unverified answer | `video.mp4 --no-verify --yes` |
| See which encoders work here | `--list-encoders` |
| Rebuild the report | `--report-only` |
| Check the tools on this machine | `--self-test` |

Each run prints a summary and writes `video_quality_report.html` and `vqa_results.json` in
the current folder. Results accumulate: every run adds to the results file and the report
is rebuilt from all of it. For a clean report delete both, or use `--results` and
`--report` to name new ones. Both files contain the full paths of your videos, so do not
share them. An interrupted run continues where it stopped when you run the same command
again (`--no-resume` starts over).

### Options

| Option | Default | Meaning |
|--------|---------|---------|
| `--encoder KEY` | first usable of `x265`, `x264`, `svtav1` | Encoder to analyse; repeat for more. See [Encoders](#encoders). |
| `--preset KEY=VALUE` | see [Presets](#presets) | Preset for one encoder. |
| `--compare-presets KEY=A,B` | off | Analyse several presets and recommend the smallest result; a faster preset within 3 % of it wins. |
| `--bit-depth source\|10` | `source` | `10` makes HEVC and AV1 output 10-bit (less banding). |
| `--film-grain N` | `0` | AV1 grain synthesis (`svtav1`, `aom`), 1 to 50. Always low confidence; judge the saved sample clips by eye. |
| `--target N` | `95` | VMAF score to reach. |
| `--low-margin N` | `6` | How far the worst frames may fall below the target. |
| `--clips N` / `--clip-duration S` | `5` / `8` | Number and length of test clips. |
| `--upscaled-source` | off | Measure at 1080p. |
| `--no-verify` / `--verify-seconds S` | off / `600` | Skip, or limit, the verification encode. |
| `--yes` | off | No questions. |
| `--results FILE` / `--report FILE` | `vqa_results.json` / `video_quality_report.html` | Output files. |
| `--no-resume` | off | Ignore saved results. |
| `--workdir FOLDER` | system temp | Where temporary clips go. |
| `--threads N` / `--timeout-scale X` | all cores / `1` | Threads; multiply time limits on slow machines. |
| `--json FILE` | off | With `--self-test`, save the results. |

`--help` lists everything. Exit codes: `0` at least one video got a recommendation, `1` none
(or self-test failed), `2` the run is not possible here, `130` interrupted.

### Presets

| Encoder | Values, slowest first | Default |
|---------|-----------------------|---------|
| `x264`, `x265`, `*_qsv` | `veryslow` … `veryfast` | `slow` |
| `svtav1` | `2` `3` `4` `5` `6` `8` `10` `12` | `6` |
| `aom` | `2` … `6` | `4` |
| `vp9` | `0` … `4` | `2` |
| `*_nvenc` | `p7` … `p1` | `p6` |
| `*_amf` | `quality` `balanced` `speed` | `quality` |
| `h264_vt`, `hevc_vt` | none | |

## Encoders

| Verified on real hardware | Keys |
|---------------------------|------|
| yes | `x264`, `x265`, `svtav1`, `aom`, `vp9`, `h264_vt`, `hevc_vt` (Apple VideoToolbox) |
| not yet | `h264_nvenc`, `hevc_nvenc`, `av1_nvenc`, `h264_amf`, `hevc_amf`, `av1_amf`, `h264_qsv`, `hevc_qsv`, `av1_qsv` |

"Not yet" means support was written from the ffmpeg documentation but has never run on
that hardware. If you have NVIDIA, AMD or Intel graphics, run
`.venv/bin/python -m vqa --self-test --json selftest.json` and attach the file to an issue.
It holds check results and tool versions, not your file names.

## How it decides

A setting passes when the mean VMAF over all clips reaches the target, and in the worst
clip the 5th-percentile frame score reaches the target minus the low margin (95 and 89 by
default), so a good average cannot hide a bad scene. The search bisects between the best
and most compressed settings, re-checks the setting just above the answer, and recommends the
most compressed setting that passed.

The chosen setting is then verified on a longer stretch (the whole video, or 10 minutes from
the middle). If it falls short, it moves one step toward better quality, up to three times.
Verification can take longer than the search and needs disk space for a lossless copy of the
stretch; without the space the result is marked not verified.

| Confidence | Meaning |
|------------|---------|
| High | VMAF, three or more clips, and the setting was verified or the next more compressed setting was measured and failed. |
| Medium | HDR video, only two clips, noisy readings, an unmeasured neighbour, or the end of the encoder's range. |
| Low | SSIM instead of VMAF, one clip, film grain, or no recommendation. |

The printed command keeps the main video, all audio and all subtitles, and writes an `.mkv`
next to the source. On Windows, a path containing `$`, `%`, `!` or a backtick gets no command,
because the shell would expand it; rename the file first. The target is a number, not a promise about your eyes: compare a few
frames yourself before deleting an original.

## Tests

```bash
.venv/bin/python -m pytest -q -m "not slow"
```

Tests needing a tool or encoder you do not have are skipped with the reason. `-m slow` runs
the system tests; for the Netflix reference vectors see
[tests/golden/README.md](tests/golden/README.md).

## License

MIT, see [LICENSE](LICENSE).
