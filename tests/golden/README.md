# Golden vectors

The Netflix public test pair, used to tie this tool's readings to an outside reference.

```bash
python3 tests/golden/fetch.py
```

| File | What |
|------|------|
| `src01_hrc00_576x324.yuv` | reference, 576x324, 8-bit 4:2:0, 48 frames |
| `src01_hrc01_576x324.yuv` | distorted version of it |

Source: <https://github.com/Netflix/vmaf_resource> (`python/test/resource/yuv/`), licensed
BSD-2-Clause-Patent, Copyright (c) 2020 Netflix, Inc. The files are not committed here.

Without the files, the tests marked `golden` are skipped.
