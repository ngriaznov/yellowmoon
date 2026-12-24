#!/usr/bin/env python3
"""Write the mosaic LibRaw reads from RAF files, for `crates/ym-raw/tests/raf_codec_files.rs`.

    python3 -I tools/oracle/raf_reference.py OUTDIR FILE.RAF...

For each file, `OUTDIR/<name>.u16` holds the full readout (rawpy `raw_image`) as little-endian 16-bit
words, row by row. LibRaw is a test oracle only: it runs here as a separate program and nothing of it
is linked into what we ship (docs/14-licensing.md).
"""

import pathlib
import sys

import rawpy


def main(argv):
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    out = pathlib.Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name in argv[2:]:
        path = pathlib.Path(name)
        with rawpy.imread(str(path)) as raw:
            mosaic = raw.raw_image
            (out / f"{path.stem}.u16").write_bytes(mosaic.astype("<u2").tobytes())
            height, width = mosaic.shape
            print(f"{path.name}: {width} x {height}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
