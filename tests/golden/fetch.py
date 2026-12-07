#!/usr/bin/env python3
"""Download the Netflix reference pair into tests/golden/data/. Never run automatically."""
import sys
import urllib.request
from pathlib import Path

BASE = ("https://github.com/Netflix/vmaf_resource/raw/refs/heads/master/"
        "python/test/resource/yuv/")
FILES = ("src01_hrc00_576x324.yuv", "src01_hrc01_576x324.yuv")
SIZE = 576 * 324 * 3 // 2 * 48          # 48 frames of 8-bit 4:2:0
DATA = Path(__file__).parent / "data"


def main() -> int:
    missing = [name for name in FILES
               if not (DATA / name).is_file() or (DATA / name).stat().st_size != SIZE]
    if not missing:
        print("The golden files are already present.")
        return 0
    for name in missing:
        print(f"{BASE}{name}  ({SIZE / 1e6:.1f} MB)")
    if input("Download these files? [y/N] ").strip().lower() != "y":
        print("Nothing downloaded.")
        return 1
    DATA.mkdir(exist_ok=True)
    for name in missing:
        part = DATA / (name + ".part")
        try:
            urllib.request.urlretrieve(BASE + name, part)
        except OSError as error:         # includes a connection cut short
            print(f"{name}: download failed ({error}). Run this script again.")
            part.unlink(missing_ok=True)
            return 1
        if part.stat().st_size != SIZE:
            print(f"{name}: got {part.stat().st_size} bytes, expected {SIZE}. Not kept.")
            part.unlink()
            return 1
        part.replace(DATA / name)
        print(f"saved {DATA / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
