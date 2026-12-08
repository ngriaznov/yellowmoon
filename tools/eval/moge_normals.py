#!/usr/bin/env python3
"""MoGe-2 ViT-S normal maps for the Relight bench (RL-02, docs/36 section 3.3, source B).

EVALUATION TOOLING ONLY. The weights (`Ruicheng/moge-2-vits-normal`, MIT card) are downloaded by hand for the bench and
are never committed, bundled or shipped; this script is never run by the app or by `ym` (AGENTS.md rule 6: nothing in the
app or the CLI runs Python). The bench (`crates/ym-core/examples/relight_bench.rs`) reads the files this writes and fits
them with the same code as source A.

    python3 -I tools/eval/moge_normals.py \
        --weights model.pt --moge-src DIR/MoGe --utils3d-src DIR/utils3d-moge \
        --out OUT_DIR  PICTURE [PICTURE ...]

For each picture `NAME.jpg|png` it writes, in OUT_DIR:

  NAME.normal.npy   float16, shape (H, W, 3), H x W the picture's own size. Unit vectors in the YELLOWMOON CONVENTION:
                    x to the right, y DOWN, z TOWARD THE CAMERA (so a surface that faces the camera is (0, 0, 1), a floor
                    seen from above has ny < 0, a left wall of a corridor has nx > 0). This is `docs/36` section 3.2's.
                    MoGe itself answers in OpenCV camera coordinates (x right, y down, z forward) with the normal pointing
                    toward the camera, so z is negated here; the sign is checked, not assumed: the line printed per picture gives
                    the share of pixels that face the camera, and the bench checks the axes against source A.
  NAME.mask.npy     uint8 (H, W): MoGe's own validity mask (0 is sky or invalid). The normal is written for every pixel
                    (`apply_mask=False`); the bench decides what to do with the mask.
  (with --name-with-parent NAME is PARENTDIR__STEM)
  NAME.time.json    {"ms": ..} the forward pass on this machine's CPU (fp32, the torch thread count in the file), the picture
                    read and the file write excluded; the first picture of a run also pays the one-time warm-up, which is
                    run before the clock starts on a 64 x 64 picture.

Versions used for the numbers in docs/STATUS.md (pin them if you repeat the run): Python 3.13.18, torch 2.8.0+cpu,
numpy 2.5.5, pillow 13.0.0, scipy 1.18.1, huggingface_hub 2.6.0, opencv-python-headless 5.1.0.95; MoGe (github.com/microsoft/MoGe, MIT) at commit
74fbce054ebed49800de42d0ad0e83495065719a, of which only `moge/model/v2.py` and its modules are imported; utils3d-moge
(github.com/EasternJournalist/utils3d-moge, MIT) at commit 62f09d58509485564e24d5d9f6aac9ee9ebc0c37; the weights file
`model.pt` of Ruicheng/moge-2-vits-normal at revision 26b477f41595707c5db6770294c0d1721e8ed4ed, SHA-256
79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--weights", required=True, type=Path, help="model.pt of moge-2-vits-normal")
    p.add_argument("--moge-src", required=True, type=Path, help="a checkout of github.com/microsoft/MoGe")
    p.add_argument("--utils3d-src", required=True, type=Path, help="a checkout of utils3d-moge")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (default: all cores)")
    p.add_argument("--resolution-level", type=int, default=9, help="MoGe's own default is 9 (the most tokens)")
    p.add_argument("--name-with-parent", action="store_true", help="name the files PARENTDIR__STEM (pictures of different folders)")
    p.add_argument("--sha256", default="79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc")
    p.add_argument("pictures", nargs="+", type=Path)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    sys.path.insert(0, str(args.utils3d_src))
    sys.path.insert(0, str(args.moge_src))
    import numpy as np
    import torch
    from PIL import Image

    got = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if got != args.sha256:
        print(f"moge_normals: {args.weights} has SHA-256 {got}, expected {args.sha256}", file=sys.stderr)
        return 1
    if args.threads:
        torch.set_num_threads(args.threads)
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(str(args.weights)).eval()
    if getattr(model, "normal_head", None) is None:
        print("moge_normals: this checkpoint has no normal head", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    threads = torch.get_num_threads()

    def run(arr: np.ndarray):
        t = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        t0 = time.perf_counter()
        out = model.infer(t, resolution_level=args.resolution_level, apply_mask=False, use_fp16=False)
        return out, (time.perf_counter() - t0) * 1000.0

    run(np.full((64, 64, 3), 128, dtype=np.uint8))  # warm-up
    for path in args.pictures:
        arr = np.array(Image.open(path).convert("RGB"))
        out, ms = run(arr)
        n = out["normal"].cpu().numpy().astype(np.float32)  # OpenCV camera coordinates, toward the camera
        n[..., 2] *= -1.0  # z toward the camera (Yellowmoon)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
        stem = f"{path.parent.name}__{path.stem}" if args.name_with_parent else path.stem
        np.save(args.out / f"{stem}.normal.npy", n.astype(np.float16))
        np.save(args.out / f"{stem}.mask.npy", out["mask"].cpu().numpy().astype(np.uint8))
        (args.out / f"{stem}.time.json").write_text(json.dumps({"ms": round(ms, 1), "threads": threads}))
        facing = float((n[..., 2] > 0).mean())
        print(f"{stem}: {arr.shape[1]}x{arr.shape[0]}  {ms:.0f} ms  toward-camera share {facing:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
