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
