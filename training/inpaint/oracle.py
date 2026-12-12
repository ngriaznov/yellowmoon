#!/usr/bin/env python3
"""Oracle fixtures for the Big-LaMa runtime (OR-10; the gates of OR-11, `docs/37` sections 3.6 and 9).

Python is for test fixtures only (`AGENTS.md` rule 6): this script runs in CI (`.github/workflows/models.yml`, job `inpaint`) and
writes data that the Rust tests of `ym_ml::inpaint` read; neither the app nor `ym` nor any shipped crate runs it.

    python3 -m training.inpaint.oracle --upstream /path/to/lama --weights build/inpaint/big_lama.f16.safetensors \\
        --checkpoint build/inpaint/cache/best.ckpt --photos build/inpaint/photos --out build/inpaint/fixtures

For each photo of `oracle_photos.json` (6 public photos, CC0 or public domain; URL, licence, author and SHA-256 are listed there; the
photos are not committed) it:

1. downloads the photo (or finds it in `--photos`) and checks its SHA-256;
2. cuts the 512 x 512 window the network sees: the photo turned upright (EXIF), scaled so that its short side is 640 px (Pillow's
   Lanczos filter; the colour profile is ignored, the picture is taken as sRGB), a 512 x 512 window at the listed place; the hole
   is drawn from the listed shapes (a pixel is in a shape when its centre is);
3. runs the authors' generator (`authors.py`, CPU, f32, one thread, deterministic algorithms, oneDNN off) on `concat(rgb * (1 -
   mask), mask)`: that is `output`;
4. runs the folded graph (`folded.forward`) with the shipped f16 weights widened to f32: `output_f16`. The Rust gate compares
   with `output_f16` first (what the shipped file computes, so the gate measures our runtime and not the f16 storage) and with
   `output` for the cost of the f16 storage, which `report.json` states;
5. for the photo marked `trace` keeps the authors' activations at a few layers (below), so that a port can find the first layer
   where it differs.

Fixtures: one `.npz` per photo, `<id>.npz`, uncompressed (`ZIP_STORED`) with fixed timestamps so that the bytes do not depend on
the time; **every array is float32**, NCHW with a batch of 1, as PyTorch holds them.

    image    [1, 3, 512, 512]   the window's RGB, the 8-bit values divided by 255 (the known picture; the hole's pixels keep their
                                photo values here, the network's input zeroes them: input = concat(image * (1 - mask), mask))
    mask     [1, 1, 512, 512]   1.0 inside the hole, 0.0 outside
    output   [1, 3, 512, 512]   the authors' generator, original f32 weights, sigmoid output in [0, 1] for every pixel (the caller
                                composites: the known pixels are kept from the image)
    output_f16 [1, 3, 512, 512] the folded graph with the shipped f16 weights widened to f32, the same convention

The traced photo (`trace`: true; `building`) also has these arrays, all from the authors' generator with the original f32 weights
(the layer names are the authors' `generator.model` indices, `docs/37` 3.6 and `folded.py` explain the graph):

    act_down2_local   [1, 128, 64, 64]   after the third downsampling convolution, local half (`model.4` output 0)
    act_down2_global  [1, 384, 64, 64]   the same, global half (output 1)
    act_b00c1_fu_in   [1, 192, 64, 64]   the FourierUnit of block 0, unit 1: its input, `y = ReLU(spec.in(g))`
    act_b00c1_spectrum [1, 384, 64, 33]  the same unit: the interleaved rfft2 (ortho) of the input, the input of `spec.fu`
    act_b00c1_fu_out  [1, 192, 64, 64]   the same unit: the output of the inverse transform
    act_block00_local, act_block00_global    [1, 128 | 384, 64, 64]   after block 0 (`model.5`), both halves, residual included
    act_block08_local, act_block08_global    after block 8 (`model.13`)
    act_block17_local, act_block17_global    after block 17 (`model.22`)
    act_up0           [1, 256, 128, 128]  after the first transposed convolution, BatchNorm and ReLU
    act_head_in       [1, 64, 512, 512]   the input of the head (the last reflect-pad and 7 x 7 convolution)

`manifest.json` has the sizes, the licences and every array's shape; `report.json` the numbers of the f16 storage and the fold.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHOTOS_JSON = HERE / "oracle_photos.json"
FIXTURE_VERSION = "1"
SIZE = 512
PHOTO_COUNT = 6


def load_window(path: Path, photo: dict, listing: dict):
    """`(image, mask)`: the 512 x 512 window as uint8 [512, 512, 3] and the hole as bool [512, 512]."""
    import numpy as np
    from PIL import Image

    from training.depth.oracle import upright

    with Image.open(path) as opened:
        picture = upright(opened).convert("RGB")
    width, height = picture.size
    short = listing["short_side_px"]
    scale = short / min(width, height)
    new = (max(SIZE, round(width * scale)), max(SIZE, round(height * scale)))
    resized = picture.resize(new, Image.Resampling.LANCZOS)
    fx, fy = photo["crop"]
    x0 = round((new[0] - SIZE) * fx)
    y0 = round((new[1] - SIZE) * fy)
    window = np.asarray(resized.crop((x0, y0, x0 + SIZE, y0 + SIZE)), dtype=np.uint8).copy()
    return window, draw_mask(photo["mask"])


def draw_mask(shapes: list):
    """The hole of the listed shapes as bool [512, 512], in float64 (a pixel is in a shape when its centre is)."""
    import numpy as np

    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    px, py = xs + 0.5, ys + 0.5
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    for shape in shapes:
        kind = shape[0]
        if kind == "ellipse":
            _, cx, cy, rx, ry = shape
            mask |= ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1.0
        elif kind == "rect":
            _, x0, y0, x1, y1 = shape
            mask |= (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        elif kind == "line":
            _, x0, y0, x1, y1, width = shape
            dx, dy = x1 - x0, y1 - y0
            t = np.clip(((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
            mask |= np.hypot(px - (x0 + t * dx), py - (y0 + t * dy)) <= width / 2.0
        else:
            raise ValueError(f"unknown mask shape {kind!r}")
    if not mask.any() or mask.all():
        raise ValueError("a hole must be neither empty nor the whole window")
    return mask


class Probe:
    """Forward hooks on the authors' generator that keep a few activations of one run, with the unmodified modules."""

    def __init__(self, generator):
        self.keep: dict = {}
        model = generator.model

        def tuple_hook(name):
            def hook(_module, _inputs, output):
                local, global_ = output
                self.keep[f"{name}_local"] = local.detach().clone().numpy()
                self.keep[f"{name}_global"] = global_.detach().clone().numpy()
            return hook

        model[4].register_forward_hook(tuple_hook("act_down2"))
        for block, name in ((0, "act_block00"), (8, "act_block08"), (17, "act_block17")):
            model[5 + block].register_forward_hook(tuple_hook(name))
        fu = model[5].conv1.ffc.convg2g.fu
        fu.register_forward_hook(lambda _m, inputs, output: self.keep.update(act_b00c1_fu_in=inputs[0].detach().clone().numpy(), act_b00c1_fu_out=output.detach().clone().numpy()))
        fu.conv_layer.register_forward_pre_hook(lambda _m, inputs: self.keep.update(act_b00c1_spectrum=inputs[0].detach().clone().numpy()))
        # the first transposed convolution is model[24..26]; the ReLU instance is shared by the three upsamplings, so the input of
        # the next transposed convolution (model[27]) is the activation, and the input of the last reflect-pad (model[33]) is the head's input
        model[27].register_forward_pre_hook(lambda _m, inputs: self.keep.update(act_up0=inputs[0].detach().clone().numpy()))
        model[33].register_forward_pre_hook(lambda _m, inputs: self.keep.update(act_head_in=inputs[0].detach().clone().numpy()))

    def run(self, generator, torch, model_input):
        self.keep = {}
        with torch.inference_mode():
            out = generator(model_input)
        return out, dict(self.keep)


def diff_stats(torch, a, b, region):
    """Largest absolute and RMS difference of two outputs over the pixels of `region` (bool [1, 1, H, W]), and in 8-bit steps."""
    d = (a.double() - b.double()).abs()
    d = d[region.expand_as(d)]
    return {"max_abs": float(d.max()), "rms": float((d**2).mean().sqrt()), "max_abs_in_8bit_steps": float(d.max()) * 255.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--upstream", type=Path, default=os.environ.get("LAMA_SRC"), help="a checkout of advimman/lama at the pinned commit (default $LAMA_SRC)")
    parser.add_argument("--weights", type=Path, required=True, help="the exported big_lama.f16.safetensors")
    parser.add_argument("--checkpoint", type=Path, required=True, help="the authors' best.ckpt (f32 weights)")
    parser.add_argument("--photos", type=Path, default=Path("build/inpaint/photos"), help="where the photos are kept (downloaded when missing)")
    parser.add_argument("--out", type=Path, default=Path("build/inpaint/fixtures"), help="output directory")
    parser.add_argument("--photos-json", type=Path, default=PHOTOS_JSON, help="the list of photos (a development run may use another list)")
    parser.add_argument("--only", default=None, help="comma-separated photo ids (a quick local run)")
    args = parser.parse_args()
    if args.upstream is None:
        sys.exit("error: --upstream (or LAMA_SRC) must name a checkout of advimman/lama")

    import numpy as np
    import PIL
    import torch
    from safetensors import safe_open

    from training.depth.oracle import describe_arrays, fetch_photo, sha256_file, write_npz
    from training.inpaint import authors, folded

    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.mkldnn.enabled = False  # oneDNN picks its convolution kernels (and so its summation order) by CPU model

    listing = json.loads(args.photos_json.read_text(encoding="utf-8"))
    photos = listing["photos"]
    if args.only:
        wanted = set(args.only.split(","))
        photos = [photo for photo in photos if photo["id"] in wanted]
    elif len(photos) != PHOTO_COUNT and args.photos_json == PHOTOS_JSON:
        sys.exit(f"error: {PHOTOS_JSON.name} lists {len(photos)} photos, the gate needs {PHOTO_COUNT}")

    print(f"versions: torch {torch.__version__}, numpy {np.__version__}, Pillow {PIL.__version__}")
    generator = authors.load_generator(args.checkpoint, args.upstream)
    with safe_open(str(args.weights), framework="pt") as handle:
        shipped = {name: handle.get_tensor(name).float() for name in handle.keys()}
    folded_f32 = folded.fold_state(authors.load_state(args.checkpoint, args.upstream))
    probe = Probe(generator)
    args.out.mkdir(parents=True, exist_ok=True)

    files, records, report = {}, {}, {"photos": {}, "worst": {}}
    worst = {"folded_f32_max_abs": 0.0, "f16_max_abs": 0.0, "f16_rms_max": 0.0, "f16_in_hole_max_abs": 0.0}
    for photo in photos:
        path = fetch_photo(photo, args.photos)
        window, hole = load_window(path, photo, listing)
        image = torch.from_numpy(window.astype(np.float32) / np.float32(255.0)).permute(2, 0, 1)[None].contiguous()
        mask = torch.from_numpy(hole.astype(np.float32))[None, None].contiguous()
        model_input = torch.cat([image * (1.0 - mask), mask], dim=1)
        output, kept = probe.run(generator, torch, model_input)
        with torch.inference_mode():
            output_f16 = folded.forward(shipped, image, mask)
            output_folded = folded.forward(folded_f32, image, mask)
        arrays = {"image": image.numpy(), "mask": mask.numpy(), "output": output.numpy(), "output_f16": output_f16.numpy()}
        if photo.get("trace"):
            arrays.update(kept)
        known = mask == 0
        stats = {
            "hole_fraction": float(mask.mean()),
            "folded_f32_vs_original": diff_stats(torch, output_folded, output, torch.ones_like(mask, dtype=torch.bool)),
            "f16_vs_original": diff_stats(torch, output_f16, output, torch.ones_like(mask, dtype=torch.bool)),
            "f16_vs_original_in_hole": diff_stats(torch, output_f16, output, ~known),
            "output_range": [float(output.min()), float(output.max())],
        }
        worst["folded_f32_max_abs"] = max(worst["folded_f32_max_abs"], stats["folded_f32_vs_original"]["max_abs"])
        worst["f16_max_abs"] = max(worst["f16_max_abs"], stats["f16_vs_original"]["max_abs"])
        worst["f16_rms_max"] = max(worst["f16_rms_max"], stats["f16_vs_original"]["rms"])
        worst["f16_in_hole_max_abs"] = max(worst["f16_in_hole_max_abs"], stats["f16_vs_original_in_hole"]["max_abs"])
        target = args.out / f"{photo['id']}.npz"
        write_npz(target, {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in arrays.items()})
        files[target.name] = {"bytes": target.stat().st_size, "sha256": sha256_file(target), "arrays": describe_arrays(arrays)}
        records[photo["id"]] = {
            "file": target.name, "title": photo["title"], "license": photo["license"], "author": photo.get("author"), "page": photo["page"],
            "classes": photo.get("classes", []), "photo_sha256": sha256_file(args.photos / f"{photo['id']}.jpg"),
            "window": {"crop": photo["crop"], "short_side_px": listing["short_side_px"]}, "mask": photo["mask"], "traced": bool(photo.get("trace")),
        }
        report["photos"][photo["id"]] = stats
        print(
            f"{photo['id']:12} hole {stats['hole_fraction']:.3f}  f16 vs f32: largest {stats['f16_vs_original']['max_abs']:.2e} "
            f"({stats['f16_vs_original']['max_abs_in_8bit_steps']:.2f} of an 8-bit step), RMS {stats['f16_vs_original']['rms']:.2e}; in the hole largest {stats['f16_vs_original_in_hole']['max_abs']:.2e}",
            flush=True,
        )
    report["worst"] = worst
    report["note"] = (
        "folded_f32_vs_original: the folded graph with the folded weights in f32 (the fold's own error). f16_vs_original: the folded graph with the shipped f16 weights widened to f32 (`output_f16`) against the authors' generator with the original "
        "f32 weights (`output`), both sigmoid outputs in [0, 1], over the whole window and over the hole only."
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "fixture_version": FIXTURE_VERSION,
        "weights": args.weights.name,
        "weights_sha256": sha256_file(args.weights),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "lama_commit": authors.LAMA_COMMIT,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "window_px": SIZE,
        "photos": records,
        "files": files,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    total = sum(info["bytes"] for info in files.values())
    print(f"wrote {len(files)} fixtures, {total / 1e6:.0f} MB, to {args.out}")
    print(f"folded f32 graph against the authors' generator, worst over all photos: largest {worst['folded_f32_max_abs']:.2e}")
    print(
        f"f16 against f32 weights, worst over all photos: largest {worst['f16_max_abs']:.2e} ({worst['f16_max_abs'] * 255:.2f} of an 8-bit step), "
        f"RMS up to {worst['f16_rms_max']:.2e}, in the hole largest {worst['f16_in_hole_max_abs']:.2e}"
    )


if __name__ == "__main__":
    main()
