#!/usr/bin/env python3
"""The small committed parity fixture of MoGe-2 ViT-S normal (RL-B1; `crates/ym-ml/tests/data/normal/`, about 0.6 MB).

Test tooling only (`AGENTS.md` rule 6). The pictures are the three synthetic scenes of the EoMT fixture (`crates/ym-ml/tests/data/eomt/`,
made by `tools/eomt/parity_fixture.py`: a landscape 3:2, a street 2:3 and a shore 1:1), shrunk to a long edge of 64 px with Pillow's
box filter, so that nothing here depends on a photograph. The authors' code (`moge/model/v2.py` at the pinned commit, CPU, f32, one
thread) runs on each at `num_tokens` 48 with the weights of the exported f16 file widened to f32.

    python3 -m training.normal.parity_fixture --upstream /path/to/MoGe --weights build/normal/moge_2_vits_normal.f16.safetensors \\
        --pictures crates/ym-ml/tests/data/eomt --out crates/ym-ml/tests/data/normal

Writes, per picture `<name>`: `<name>.png` (the 8-bit picture, RGB) and `<name>.npz` (uncompressed, float32, the arrays of
`oracle.py`'s format: `picture`, `embedded`, `features`, `cls_token`, and `points_raw`, `normal`, `mask_prob`, `scalars` at the
picture's size, the last four unprefixed, at 48 tokens), and `manifest.json` (the weights' SHA-256, the commits, the shapes).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

NAMES = ("meadow", "street", "shore")
LONG_EDGE = 64
TOKENS = 48


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--upstream", type=Path, default=os.environ.get("MOGE_SRC"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--pictures", type=Path, default=Path("crates/ym-ml/tests/data/eomt"))
    parser.add_argument("--out", type=Path, default=Path("crates/ym-ml/tests/data/normal"))
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    from training.depth.oracle import describe_arrays, sha256_file, write_npz
    from training.normal import export
    from training.normal.oracle import Probe, base_grid, scalars_of

    export.use_upstream(args.upstream)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.mkldnn.enabled = False
    model = export.load_exported(args.weights)
    probe = Probe(model)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"weights_sha256": sha256_file(args.weights), "upstream_commit": export.UPSTREAM_COMMIT, "utils3d_commit": export.UTILS3D_COMMIT, "torch": torch.__version__, "num_tokens": TOKENS, "long_edge_px": LONG_EDGE, "pictures": {}}
    for name in NAMES:
        with Image.open(args.pictures / f"{name}.png") as opened:
            image = opened.convert("RGB")
        scale = LONG_EDGE / max(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        small = image.resize(size, Image.Resampling.BOX)
        small.save(args.out / f"{name}.png", optimize=False, compress_level=9)
        picture = torch.from_numpy(np.asarray(small, dtype=np.uint8).astype(np.float32) / np.float32(255.0))
        chw = picture.permute(2, 0, 1).contiguous()
        out, raw, stages = probe.run(chw, TOKENS, trace=True)
        height, width = picture.shape[:2]
        scalars = scalars_of(torch, out, raw, TOKENS, base_grid(width, height, TOKENS))
        arrays = {
            "picture": picture.numpy().copy(),
            "embedded": stages["embedded"],
            "features": stages["features"],
            "cls_token": stages["cls_token"],
            "points_raw": raw["points"][0].float().numpy().copy(),
            "normal": raw["normal"][0].float().numpy().copy(),
            "mask_prob": raw["mask"][0].float().numpy().copy(),
            "scalars": scalars,
        }
        write_npz(args.out / f"{name}.npz", arrays)
        manifest["pictures"][name] = {"size_wh": [width, height], "base_hw": [int(scalars[5]), int(scalars[6])], "scalars": [float(v) for v in scalars], "arrays": describe_arrays(arrays), "npz_sha256": sha256_file(args.out / f"{name}.npz")}
        print(f"{name}: {width}x{height}, base {int(scalars[5])}x{int(scalars[6])}, focal {scalars[0]:.4f}, shift {scalars[1]:.4f}, mask {float((raw['mask'] > 0.5).float().mean()):.2f}")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("wrote", ", ".join(NAMES), "to", args.out)


if __name__ == "__main__":
    main()
