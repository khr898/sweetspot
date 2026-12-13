"""A stand-in for ffmpeg / ffprobe so pipeline faults can be forced. Backend "ffmpeg"."""
import json
from pathlib import Path

from vqa.ffmpeg import CmdResult

FRAMES = 100


class FakeTools:
    """x264 scores fall by half a VMAF point per CRF step: q <= 20 passes at target 95."""

    def __init__(self):
        self.encodes = []            # (clip folder, q)
        self.calls = []
        self.measures = 0
        self.q = {}                  # clip folder -> q of its current encode
        self.fail = lambda kind, clip, q: None       # return "error" or "timeout"
        self.enc_frames = lambda clip: FRAMES
        self.align_offset = 0
        self.identity = 99.0
        self.penalty = lambda clip, q: 0.0
        self.same_as = lambda q: q   # some encoders give one file for neighbouring values

    def __call__(self, cmd, timeout, cwd=None):
        self.calls.append(cmd)
        text = " ".join(cmd)
        if cmd[0] == "ffprobe":
            if "packet=pts_time,size" in text:
                return CmdResult(0, "", "", False, 0.1)
            target = Path(cmd[-1])
            if "nb_read_packets" in text:
                frames = self.enc_frames(target.parent.name) if target.name == "enc.mkv" else FRAMES
                return CmdResult(0, f"{frames}\n", "", False, 0.1)
            return CmdResult(0, "8.0\n", "", False, 0.1)
        if "libvmaf" in text:
            return self._measure(cmd, Path(cwd), timeout)
        if text.endswith("-f null -") and "[d][r]psnr" in text:
            skips = [int(part.split(",")[0]) for part in text.split("start_frame=")[1:]]
            offset = skips[0] - skips[1]
            value = 50.0 if offset == self.align_offset else 20.0
            return CmdResult(0, "", f"PSNR average:{value} min:1", False, 0.1)
        out = Path(cmd[-1])
        clip = out.parent.name
        if "libx264" in cmd:
            q = int(cmd[cmd.index("-crf") + 1])
            self.encodes.append((clip, q))
            q = self.same_as(q)
            self.q[clip] = q
            broken = self.fail("encode", clip, q)
            if broken:
                return self._broken(broken, timeout)
            out.write_bytes(b"e" * (100_000 - q * 1000))
            return CmdResult(0, "", "", False, 0.5)
        broken = self.fail("reference", clip, None)
        if broken:
            return self._broken(broken, timeout)
        out.write_bytes(b"r")
        return CmdResult(0, "", "", False, 0.5)

    def _measure(self, cmd, cwd, timeout):
        clip = cwd.name
        identity = cmd[cmd.index("-i") + 1] == "ref.mkv"
        q = None if identity else self.q[clip]
        if not identity:
            self.measures += 1
        broken = None if identity else self.fail("measure", clip, q)
        if broken:
            return self._broken(broken, timeout)
        vmaf = self.identity if identity else 100 - (q - 10) * 0.5 - self.penalty(clip, q)
        frames = [{"metrics": {"vmaf": vmaf, "psnr_y": 60.0 if identity else 44.0}}] * FRAMES
        (cwd / "vmaf.json").write_text(json.dumps({"frames": frames}))
        return CmdResult(0, "", "", False, 0.1)

    @staticmethod
    def _broken(kind, timeout):
        if kind == "timeout":
            return CmdResult(-1, "", f"timed out after {timeout} s", True, timeout)
        return CmdResult(1, "", "something\nbroke badly\n", False, 0.1)
