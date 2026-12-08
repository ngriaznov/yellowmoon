#!/usr/bin/env python3
"""Time and accuracy of the authors' MoGe-2 ViT-S normal at several token counts (RL-B1, `docs/36` section 3.3 and 9).

Test tooling only (`AGENTS.md` rule 6); nothing here is shipped or run by the app or `ym`.

    python3 -m training.normal.bench --upstream /path/to/MoGe --weights build/normal/moge_2_vits_normal.f16.safetensors \\
        --photos build/normal/photos --threads 4 --out build/normal/bench.json

For each photo of `oracle_photos.json` found in `--photos` (or the `.jpg` files of that folder, with `--any`) it makes the 8-bit
picture the oracle uses (long edge 1024), runs the authors' `infer` (PyTorch fp32 on the CPU, `use_fp16=False`, the f16 weights
widened to f32) at each token count, and reports the time of the forward pass plus `infer`'s post-processing (what the authors'
command line costs, less the file reading), and the angle between the normals of that run and of the default run (3600
tokens), averaged over the pixels the mask of both keeps. The first run of each count is a warm-up and is not timed (`--warmup`). The time of a run depends on what else the machine does:
report the minimum of several runs on a quiet machine (`seconds_all` keeps every run) and say how loaded the machine was.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

DEFAULT_COUNTS = (3600, 2500, 1800, 1200)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--upstream", type=Path, default=os.environ.get("MOGE_SRC"))
    parser.add_argument("--weights", type=Path, required=True, help="the exported f16 safetensors file")
    parser.add_argument("--photos", type=Path, required=True, help="a folder of photos (<id>.jpg of oracle_photos.json)")
    parser.add_argument("--any", action="store_true", help="use every .jpg of the folder, not only the oracle photos")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--counts", type=int, nargs="+", default=list(DEFAULT_COUNTS))
    parser.add_argument("--repeat", type=int, default=2, help="timed runs per photo and count (the median is reported)")
    parser.add_argument("--warmup", type=int, default=1, help="untimed runs before the timed ones (0 for an accuracy-only run)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import numpy as np
    import torch

    from training.depth.oracle import load_picture
    from training.normal import export

    export.use_upstream(args.upstream)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = export.load_exported(args.weights)

    if args.any:
        paths = sorted(args.photos.glob("*.jpg"))
    else:
        listing = json.loads((Path(__file__).parent / "oracle_photos.json").read_text(encoding="utf-8"))["photos"]
        paths = [args.photos / f"{p['id']}.jpg" for p in listing if (args.photos / f"{p['id']}.jpg").exists()]
    if not paths:
        sys.exit("error: no photos found")

    rows = []
    for path in paths:
        picture = torch.from_numpy(load_picture(path).astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        reference = None
        entry = {"photo": path.stem, "size": [int(picture.shape[2]), int(picture.shape[1])], "counts": {}}
        for count in args.counts:
            with torch.inference_mode():
                for _ in range(args.warmup):
                    model.infer(picture, num_tokens=count, use_fp16=False)  # warm-up
                times = []
                for _ in range(args.repeat):
                    start = time.perf_counter()
                    out = model.infer(picture, num_tokens=count, use_fp16=False)
                    times.append(time.perf_counter() - start)
            normal, mask = out["normal"], out["mask"]
            result = {"seconds": statistics.median(times), "seconds_all": times}
            if reference is None:
                reference = (normal, mask)
            else:
                both = mask & reference[1]
                dot = (normal.double() * reference[0].double()).sum(-1).clamp(-1, 1)[both]
                angle = torch.rad2deg(torch.acos(dot))
                result["normal_angle_mean_deg"] = float(angle.mean())
                result["normal_angle_p99_deg"] = float(torch.quantile(angle, 0.99)) if angle.numel() < 16_000_000 else float("nan")
                result["mask_iou"] = float((mask & reference[1]).sum() / (mask | reference[1]).sum().clamp(min=1))
            entry["counts"][str(count)] = result
            print(f"{path.stem:20} {entry['size']} tokens {count:5}  {result['seconds']:6.2f} s  " + (f"normals {result['normal_angle_mean_deg']:.3f} deg mean, {result['normal_angle_p99_deg']:.2f} deg p99, mask IoU {result['mask_iou']:.4f}" if "normal_angle_mean_deg" in result else "(reference)"), flush=True)
        rows.append(entry)

    summary = {}
    for count in args.counts:
        key = str(count)
        seconds = [r["counts"][key]["seconds"] for r in rows]
        best = [min(r["counts"][key]["seconds_all"]) for r in rows]
        item = {"seconds_median": statistics.median(seconds), "seconds_mean": statistics.fmean(seconds), "seconds_best_median": statistics.median(best)}
        if count != args.counts[0]:
            item["normal_angle_mean_deg"] = statistics.fmean(r["counts"][key]["normal_angle_mean_deg"] for r in rows)
            item["normal_angle_p99_deg_worst"] = max(r["counts"][key]["normal_angle_p99_deg"] for r in rows)
            item["mask_iou_mean"] = statistics.fmean(r["counts"][key]["mask_iou"] for r in rows)
        summary[key] = item
    report = {
        "threads": args.threads,
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "loadavg_at_end": os.getloadavg(),
        "photos": rows,
        "summary": summary,
        "reference_count": args.counts[0],
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
