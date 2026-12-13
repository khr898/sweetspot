"""The only place that starts external processes."""
import contextlib
import functools
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    seconds: float


def run_cmd(cmd: list[str], timeout: int, cwd: Path | None = None) -> CmdResult:
    """Run a command to completion. A failing command is a result, not an exception."""
    start = time.monotonic()
    try:
        # stdin is closed so ffmpeg cannot swallow the user's keystrokes.
        done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              errors="replace", timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        return CmdResult(-1, "", f"timed out after {timeout} s", True, time.monotonic() - start)
    return CmdResult(done.returncode, done.stdout, done.stderr, False, time.monotonic() - start)


def tool(name: str) -> str | None:
    return shutil.which(name)


def parse_filters(text: str) -> set[str]:
    rows = (line.split() for line in text.splitlines())
    return {row[1] for row in rows if len(row) > 2 and "->" in row[2]}


def parse_encoders(text: str) -> set[str]:
    _, _, table = text.partition("------")
    rows = (line.split() for line in table.splitlines())
    return {row[1] for row in rows if len(row) > 1}


def _ffmpeg_listing(flag: str) -> str:
    if tool("ffmpeg") is None:
        return ""
    return run_cmd(["ffmpeg", "-hide_banner", flag], timeout=30).stdout


@functools.lru_cache(maxsize=None)
def _filters() -> frozenset[str]:
    return frozenset(parse_filters(_ffmpeg_listing("-filters")))


def has_filter(name: str) -> bool:
    return name in _filters()


@functools.lru_cache(maxsize=None)
def listed_encoders() -> frozenset[str]:
    return frozenset(parse_encoders(_ffmpeg_listing("-encoders")))


@functools.lru_cache(maxsize=None)
def vmaf_backend() -> str:
    """"ffmpeg", "cli" or "none". A listed filter is trusted only after a real run."""
    if has_filter("libvmaf"):
        black = ["-f", "lavfi", "-i", "color=black:s=64x64:d=0.2"]
        trial = run_cmd(["ffmpeg", "-hide_banner", *black, *black,
                         "-lavfi", "[0:v][1:v]libvmaf=model=version=vmaf_v0.6.1",
                         "-f", "null", "-"], timeout=60)
        if trial.returncode == 0:
            return "ffmpeg"
    if tool("vmaf") and run_cmd(["vmaf", "--version"], timeout=30).returncode == 0:
        return "cli"
    return "none"


@contextlib.contextmanager
def keep_awake():
    """Stop macOS from sleeping during a long run; does nothing elsewhere."""
    caffeinate = shutil.which("caffeinate") if sys.platform == "darwin" else None
    if caffeinate is None:
        yield
        return
    child = subprocess.Popen([caffeinate, "-is"], stdin=subprocess.DEVNULL)
    try:
        yield
    finally:
        child.terminate()
        child.wait(timeout=5)


def spawn(cmd: list[str], cwd: Path | None = None) -> subprocess.Popen:
    """Start a background writer (feeding a pipe); the caller must wait for or kill it."""
    return subprocess.Popen(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def wait_ok(child: subprocess.Popen, timeout: float) -> bool:
    """True if a spawned writer finished in time and without an error."""
    try:
        return child.wait(timeout=timeout) == 0
    except subprocess.TimeoutExpired:
        return False


_PLAIN = re.compile(r"[A-Za-z0-9_.:=/\\-]+")
# PowerShell expands $ and backticks inside double quotes, cmd.exe expands % and !.
_EXPANDS = re.compile(r"[$%!`]")
WINDOWS_UNSAFE = ("# No command printed: the file path contains $, %, ! or a backtick, which "
                  "Windows shells would expand. Rename the file and run the analysis again.")


def join_command(cmd: list[str]) -> str:
    """Quote a command so that it can be pasted into this system's shell."""
    if sys.platform != "win32":
        return shlex.join(cmd)
    if any(_EXPANDS.search(part) for part in cmd):
        return WINDOWS_UNSAFE
    # list2cmdline quotes only spaces, which leaves &, ^, ( and friends to the shell.
    parts = (subprocess.list2cmdline([part]) for part in cmd)
    return " ".join(part if _PLAIN.fullmatch(part) or part.startswith('"') else f'"{part}"'
                    for part in parts)
