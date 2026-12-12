# Video Quality Analyzer

Finds the smallest encode of your video that still looks like the source.

You give it a video and pick an encoder. It cuts a few short clips from the video, encodes
them at several quality settings, measures each encode against the lossless clip, and
tells you which setting to use, how confident it is, roughly how big the result will be,
and the ffmpeg command to run.

It does not do the final encode for you, and it never shows a quality number that was not
measured on that exact encode. If it cannot measure properly, it says why and gives no
recommendation.

## Install

You need:

- Python 3.10 or newer
- `ffmpeg` and `ffprobe` on your `PATH`
- VMAF, either way: an ffmpeg built with `libvmaf`, or the separate `vmaf` command.
  Without VMAF the tool falls back to SSIM and marks every result low confidence.

macOS (Homebrew):

```bash
brew install ffmpeg libvmaf
```

Then, in the project folder:

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -e .
```

On Windows, use `.venv\Scripts\python` wherever this file says `.venv/bin/python`.

## Quick start

Answer a few questions (videos, encoder, preset, target):

```bash
.venv/bin/python -m vqa path/to/video.mp4
```

Or give everything on the command line:

```bash
.venv/bin/python -m vqa path/to/video.mp4 --encoder x265 --preset x265=slow --yes
```

`--bit-depth 10` makes HEVC and AV1 encoders produce 10-bit output from 8-bit video,
which can reduce banding. Other encoders ignore it and say so.

### Film grain (AV1)

`--film-grain N` (1 to 50, with `svtav1` or `aom`) removes grain before encoding and has
the player add it back, which can shrink grainy video a lot. VMAF compares against the
original grain and cannot judge this fairly, so every result is low confidence. The tool
saves the hardest test clip and its reference next to the report
(`<name>.grain-sample.mkv`, `<name>.grain-reference.mkv`): decide by watching them. With `svtav1`,
use preset 6 or slower: the encoder itself advises against film grain on faster ones.

To compare presets of one encoder on the same test clips:

```bash
.venv/bin/python -m vqa path/to/video.mp4 --compare-presets x265=slow,medium --yes
```

The smallest result is recommended; if another preset is within 3 % of it in size, the
faster one is.

Give a folder instead of a file to analyse every video in it. `python3
video_quality_analyzer.py` still works and does the same thing.

You get a summary in the terminal, an HTML report (`video_quality_report.html`) and a
results file (`vqa_results.json`). If a run is interrupted, run the same command again: it
continues from the saved points. `--no-resume` starts over. `--report-only` rebuilds the
report from the results file.

`--help` lists every option.

## Command reference

```text
.venv/bin/python -m vqa [paths ...] [options]
```

`paths` are video files or folders. A folder means every video directly inside it
(subfolders are not searched). With no path, the current folder is used. Put quotes around
paths that contain spaces.

The report and results file are written to the folder you run the command from. From any
folder other than the project folder, give the full path to the project's
`.venv/bin/python`.

Results add up. Each run adds to `vqa_results.json`, and the report is rebuilt from
everything in that file, so deleting only the HTML brings old results back. For a clean
report, delete both files, or give the run its own with `--results new_results.json
--report new_report.html`. `--no-resume` measures again but keeps other videos' results.
Both files hold the full paths of your videos.

### Common tasks

| To do this | Run `.venv/bin/python -m vqa` followed by |
|------------|-------------------------------------------|
| Be asked each question | `video.mp4` |
| Use all the defaults, no questions | `video.mp4 --yes` |
| Get a quicker, unverified answer | `video.mp4 --no-verify --yes` |
| Choose encoder and preset | `video.mp4 --encoder x265 --preset x265=medium --yes` |
| Try two encoders | `video.mp4 --encoder x265 --encoder svtav1 --yes` |
| Compare presets | `video.mp4 --compare-presets x265=slow,medium --yes` |
| Analyse a whole folder | `path/to/folder --yes` |
| Aim for higher quality | `video.mp4 --target 97 --yes` |
| See which encoders work here | `--list-encoders` |
| Rebuild the report | `--report-only` |
| Check the tools on this machine | `--self-test` |

Questions are asked only in a terminal, without `--yes`, and only for what your options
leave open.

### Options

What to encode:

| Option | Default | Meaning |
|--------|---------|---------|
| `--encoder KEY` | `x265` if usable | Encoder to analyse; repeat for more than one. Keys are under [Encoders](#encoders). |
| `--preset KEY=VALUE` | see below | Preset for one encoder, for example `x265=medium`. |
| `--compare-presets KEY=A,B,C` | off | Analyse two or more presets and recommend one. Do not combine with `--preset` for the same encoder. |
| `--bit-depth source\|10` | `source` | `10` makes HEVC and AV1 output 10-bit. |
| `--film-grain N` | `0` (off) | AV1 film-grain synthesis, `svtav1` or `aom`, up to 50. |

How to measure:

| Option | Default | Meaning |
|--------|---------|---------|
| `--target N` | `95` | VMAF score to reach. |
| `--low-margin N` | `6` | How far the worst frames may fall below the target. |
| `--clips N` | `5` | Number of test clips. |
| `--clip-duration S` | `8` | Length of each clip in seconds. |
| `--upscaled-source` | off | Measure at 1080p. |
| `--no-verify` | off | Skip the verification encode. |
| `--verify-seconds S` | `600` | Longest stretch to verify. |

Files and run control:

| Option | Default | Meaning |
|--------|---------|---------|
| `--yes` | off | No questions; use the defaults. |
| `--results FILE` | `vqa_results.json` | Results file, also used to resume. |
| `--report FILE` | `video_quality_report.html` | HTML report. |
| `--no-resume` | off | Ignore saved results. |
| `--workdir FOLDER` | system temp folder | Where temporary clips go; use a drive with free space. |
| `--threads N` | all cores | Threads to use. |
| `--timeout-scale X` | `1` | Multiply every time limit, for slow machines. |
| `--json FILE` | off | With `--self-test`: save the results. |
| `--list-encoders`, `--report-only`, `--self-test` | | Do that one job and exit. |
| `--version`, `-h`, `--help` | | Show the version or the option list. |

### Presets

| Encoder | Values, slowest first | Default |
|---------|-----------------------|---------|
| `x264`, `x265`, `h264_qsv`, `hevc_qsv`, `av1_qsv` | `veryslow` `slower` `slow` `medium` `fast` `faster` `veryfast` | `slow` |
| `svtav1` | `2` `3` `4` `5` `6` `8` `10` `12` | `6` |
| `aom` | `2` `3` `4` `5` `6` | `4` |
| `vp9` | `0` `1` `2` `3` `4` | `2` |
| `h264_nvenc`, `hevc_nvenc`, `av1_nvenc` | `p7` `p6` `p5` `p4` `p3` `p2` `p1` | `p6` |
| `h264_amf`, `hevc_amf`, `av1_amf` | `quality` `balanced` `speed` | `quality` |
| `h264_vt`, `hevc_vt` | none | |

### Exit codes

| Code | Meaning |
|------|---------|
| `0` | At least one recommendation, or the requested job succeeded. |
| `1` | No recommendation, or the self-test failed. |
| `2` | The request or the machine does not allow the run; the message says why. |
| `130` | Interrupted. Run the same command again to continue. |

## Encoders

`--list-encoders` shows which of these work on your machine, and why the others do not.

| Key | Encoder | Verified on real hardware |
|-----|---------|---------------------------|
| `x264` | x264 (H.264) | yes |
| `x265` | x265 (HEVC) | yes |
| `svtav1` | SVT-AV1 | yes |
| `aom` | libaom (AV1) | yes |
| `vp9` | libvpx (VP9) | yes |
| `h264_vt` | Apple VideoToolbox H.264 | yes |
| `hevc_vt` | Apple VideoToolbox HEVC | yes |
| `h264_nvenc` | NVIDIA NVENC H.264 | no |
| `hevc_nvenc` | NVIDIA NVENC HEVC | no |
| `av1_nvenc` | NVIDIA NVENC AV1 | no |
| `h264_amf` | AMD AMF H.264 | no |
| `hevc_amf` | AMD AMF HEVC | no |
| `av1_amf` | AMD AMF AV1 | no |
| `h264_qsv` | Intel Quick Sync H.264 | no |
| `hevc_qsv` | Intel Quick Sync HEVC | no |
| `av1_qsv` | Intel Quick Sync AV1 | no |

"No" means the support was written from the ffmpeg documentation and has never run on
that hardware. See "Help verify hardware encoders" below.

## When does a setting pass?

Each clip gets a VMAF score for every frame. A quality setting passes when both are true:

1. the average score over the clips is at least the target (default 95, `--target`);
2. in the worst clip, the frame score that 95 % of frames beat is at least the target
   minus 6 (`--low-margin`).

The second rule stops a good average from hiding a bad scene. The recommendation is the
most compressed setting that passes, searching from the best quality downwards without
skipping over a failure.

### Verification

The chosen value is then checked on a longer stretch: the whole video, or 10 minutes from
the middle if it is longer. If that falls short, the value moves one step toward better
quality and is checked again, up to three steps. If it still falls short there is no
recommendation.

This is on by default and can take much longer than the search itself, and the lossless
copy of the stretch needs a lot of disk space (tens of GB for 10 minutes of 1080p). When
there is not enough space, the result is shown as not verified. `--verify-seconds 60`
checks less; `--no-verify` skips the step.

The target is a number, not a promise about your eyes. Compare a few frames yourself
before deleting an original.

## Confidence

| Level | Meaning |
|-------|---------|
| High | VMAF, at least three clips, and the value passed verification or the next setting down was measured and failed. |
| Medium | Something is less certain: HDR video, only two clips, noisy readings, the setting next to the answer could not be measured, or the edge of the encoder's range was reached. |
| Low | SSIM was used instead of VMAF, only one clip could be tested, or there is no recommendation. |

The warnings under each result say which reason applies. HDR scores are never more than
medium confidence, because VMAF is not validated for HDR.

## What the printed command keeps

The main video, all audio and all subtitles, copied unchanged (MP4 text subtitles are
converted to SRT). Cover art and data tracks are not copied. The output is an `.mkv` next
to the source.

On Windows the command is quoted for Command Prompt and PowerShell, but has not been tried
on a Windows machine. If a file name contains `%`, `$` or a backtick, check the command
before running it, or rename the file.

## Self-test

Checks measurement and every usable encoder on your machine against known answers:

```bash
.venv/bin/python -m vqa --self-test
```

Add `--json selftest.json` to save the results.

## Help verify hardware encoders

If you have Windows with NVIDIA, AMD or Intel graphics, one self-test run is a real help.

1. Install Python 3.10 or newer from python.org.
2. Install ffmpeg with VMAF, for example `winget install Gyan.FFmpeg`, and open a new
   terminal. Update your graphics driver.
3. Download this project and, in its folder, run:

   ```bash
   python -m venv .venv
   ```

   ```bash
   .venv\Scripts\python -m pip install -e .
   ```

4. Run the one command (with the environment active, this is
   `python -m vqa --self-test --json selftest.json`):

   ```bash
   .venv\Scripts\python -m vqa --self-test --json selftest.json
   ```

5. Open an issue on this project's repository and attach `selftest.json`. The file holds
   check results and tool versions, not your folder names.

An encoder's "verified" column changes to "yes" only after a passing file is received.

## Running the tests

```bash
.venv/bin/python -m pip install -e ".[dev]"
```

```bash
.venv/bin/python -m pytest -q -m "not slow"
```

Tests that need a tool or encoder your machine does not have are skipped with the reason.
The slow system tests run with `-m slow`. For the Netflix reference vectors see
[tests/golden/README.md](tests/golden/README.md).
