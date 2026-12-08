#!/usr/bin/env python3
"""Oracle fixtures for the MoGe-2 ViT-S normal runtime (RL-B1; the gates of RL-B2, `docs/36` section 9).

Python is for test fixtures only (`AGENTS.md` rule 6): this script runs in CI (`.github/workflows/models.yml`, job `normal`)
and writes data that the Rust tests of `ym_ml::normal` read; neither the app nor `ym` nor any shipped crate runs it.

    python3 -m training.normal.oracle --upstream /path/to/MoGe --weights build/normal/moge_2_vits_normal.f16.safetensors \\
        --checkpoint build/normal/cache/model.pt --photos build/normal/photos --out build/normal/fixtures

For each of the 20 public photos of `oracle_photos.json` (CC0; URL, licence, author and SHA-256 are listed there, and the photos
are not committed; the same 20 as the depth oracle's) it:

1. downloads the photo (or finds it in `--photos`) and checks its SHA-256;
2. makes the 8-bit picture the runtime starts from: EXIF orientation applied, RGB, the long edge resized to 512 px with Pillow's
   Lanczos filter (the colour profile is ignored: the picture is taken as sRGB), divided by 255;
3. runs the authors' `MoGeModel.infer` (`moge/model/v2.py` at the pinned commit, CPU, f32, one thread, `use_fp16=False`,
   oneDNN off, deterministic algorithms) **with the weights of the published safetensors file widened to f32**, so that the
   fixtures are what the shipped weights give in the authors' code and RL-B2's gate measures our runtime, not the f16 storage,
   at `num_tokens` 3600 (the authors' default: `resolution_level` 9) and 1200 (the low end of their range), and for the three
   photos marked `"intermediates"` also at 1800;
4. does the same at 1200 tokens with the original f32 checkpoint and writes the difference (`report.json`), so that the cost
   of the f16 storage is known and reported, never hidden;
5. for the three photos marked `"intermediates"` (a landscape, a portrait and a nearly square photo, so that the position
   embedding's resize is checked for three grid shapes) runs the model again at `num_tokens` 150 and keeps every stage.

Fixtures: one `.npz` per photo, `<id>.npz`, uncompressed (`ZIP_STORED`) with fixed timestamps so that the bytes do not depend on
the time; **every array is float32**, in PyTorch's layouts unless said. `picture` is the same for all runs of a photo: f32
[H, W, 3], the 8-bit RGB picture divided by 255 (H x W with the long edge 512). For each token count `T` in the file the
authors' `infer` gives these arrays, named `t<T>_<name>`, at the picture's size [H, W]:

    points_raw  [H, W, 3]  `forward()`'s point map after the bilinear resize and the 'exp' remap: an affine point map (x, y, z),
                           the scale and the shift of z unknown (before `recover_focal_shift`)
    normal      [H, W, 3]  `forward()`'s normal map, unit length, in the authors' OpenCV camera axes: x right, y down, z forward
                           (a surface that faces the camera has z < 0); not masked
    mask_prob   [H, W]     `forward()`'s mask after the sigmoid (binary mask: `mask_prob > 0.5` and `z_raw + shift > 0`)
    scalars     [8]        focal (relative to half the image diagonal, the solve's result), shift (added to z), fx, fy (the
                           intrinsics' focal lengths in image widths and heights: `infer`'s `intrinsics[0, 0]`, `[1, 1]`; the
                           principal point is (0.5, 0.5)), metric_scale (the scale head's output, not used by Yellowmoon),
                           base_h, base_w (the token grid), num_tokens

`infer`'s depth is not stored: it is `(z_raw + shift) * metric_scale` where the binary mask holds (checked when the fixtures are made).

The stage arrays of the three traced photos (all at `num_tokens` 150, named `trace_<name>`; N = base_h * base_w):

    input14     [1, 3, 14 base_h, 14 base_w]  the encoder's input: the picture resized (bilinear, antialias) and normalised
    embedded    [1, 1 + N, 384]               `prepare_tokens_with_masks(input14)`: class token, patches, positions
    block_00 .. block_11  [1, 1 + N, 384]     the stream after each block, before the final norm
    tap_0, tap_1  [1, N, 384]                 blocks 5 and 11 after `backbone.norm`, class token dropped
    cls_token   [1, 384]                      the class token after the norm of the last tap (the scale head's input)
    features    [1, 384, base_h, base_w]      the encoder's output: the two taps through their 1x1 projections, summed
    neck_0 .. neck_4  [1, C, 2^k base_h, 2^k base_w]   the neck's five outputs (C = 384, 256, 128, 64, 32)
    points_head, normal_head, mask_head  [1, C, 16 base_h, 16 base_w]  each head's last level before the resize (C = 3, 3, 1)

`manifest.json` has the sizes, the licences and every array's shape; `report.json` the f16-against-f32 numbers and sign hints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHOTOS_JSON = HERE / "oracle_photos.json"
PICTURE_LONG_EDGE = 512
FIXTURE_VERSION = "1"
PHOTO_COUNT = 20
#: Token counts: the authors' default and the low end of their range for every photo, one more for the traced photos.
COUNTS = (3600, 1200)
COUNTS_TRACED = (3600, 1800, 1200)
TRACE_TOKENS = 150
BLOCKS = 12
HEAD_NAMES = ("points_head", "normal_head", "mask_head")


def load_picture(path: Path):
    """The 8-bit picture of a photo: uint8 [H, W, 3], long edge `PICTURE_LONG_EDGE`."""
    import numpy as np
    from PIL import Image

    from training.depth.oracle import upright

    with Image.open(path) as opened:
        image = upright(opened).convert("RGB")
    width, height = image.size
    scale = PICTURE_LONG_EDGE / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8).copy()


class Probe:
    """Hooks on the authors' model that keep the stages of one run, with the unmodified modules."""

    def __init__(self, model):
        import torch

        self.model = model
        self.keep: dict = {}
        self.enabled = False
        self.trace = False
        self.raw: dict = {}
        encoder = model.encoder
        backbone = encoder.backbone
        self._torch = torch

        original_forward = model.forward

        def forward(image, num_tokens):
            out = original_forward(image, num_tokens)
            self.raw = {k: v.detach().clone() for k, v in out.items()}
            return out

        model.forward = forward
        original_layers = backbone.get_intermediate_layers

        def layers(x, *args, **kwargs):
            if self.trace:
                self.keep["input14"] = self._np(x)
            return original_layers(x, *args, **kwargs)

        backbone.get_intermediate_layers = layers
        original_prepare = backbone.prepare_tokens_with_masks

        def prepare(x, masks=None):
            out = original_prepare(x, masks)
            if self.trace:
                self.keep["embedded"] = self._np(out)
            return out

        backbone.prepare_tokens_with_masks = prepare
        for index, block in enumerate(backbone.blocks):
            block.register_forward_hook(self._hook(f"block_{index:02d}"))
        backbone.norm.register_forward_hook(self._tap)
        self._taps: list = []
        encoder.register_forward_hook(self._encoder)
        model.neck.register_forward_hook(self._neck)
        for name in HEAD_NAMES:
            getattr(model, name).register_forward_hook(self._head(name))

    def _np(self, tensor):
        return tensor.detach().float().contiguous().numpy().copy()

    def _hook(self, name):
        def hook(_module, _inputs, output):
            if self.trace:
                self.keep[name] = self._np(output)

        return hook

    def _tap(self, _module, _inputs, output):
        if self.trace:
            self._taps.append(output)

    def _encoder(self, _module, _inputs, output):
        if self.trace:
            self.keep["features"] = self._np(output[0])
            self.keep["cls_token"] = self._np(output[1])

    def _neck(self, _module, _inputs, output):
        if self.trace:
            for level, feature in enumerate(output):
                self.keep[f"neck_{level}"] = self._np(feature)

    def _head(self, name):
        def hook(_module, _inputs, output):
            if self.trace:
                self.keep[name] = self._np(output[-1])

        return hook

    def run(self, picture, tokens: int, trace: bool = False):
        """(`infer`'s output, `forward`'s raw output, the stages) for a picture tensor [3, H, W] in [0, 1]."""
        self.trace = trace
        self.keep = {}
        self._taps = []
        with self._torch.inference_mode():
            out = self.model.infer(picture, num_tokens=tokens, use_fp16=False, apply_mask=False)
        self.trace = False
        stages = dict(self.keep)
        if trace:
            if len(self._taps) != 2:
                sys.exit(f"error: backbone.norm ran {len(self._taps)} times, expected 2 (the two taps)")
            for k, tap in enumerate(self._taps):
                stages[f"tap_{k}"] = self._np(tap[:, 1:])
        return out, self.raw, stages


def scalars_of(torch, out, raw, tokens: int, base: tuple[int, int]):
    """The 8 numbers of `scalars` (see the module docstring), checked against what `infer` returned."""
    import numpy as np

    from moge.utils.geometry_torch import recover_focal_shift

    mask = (raw["mask"] > 0.5)
    focal, shift = recover_focal_shift(raw["points"], mask)
    intrinsics = out["intrinsics"]
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    aspect = raw["points"].shape[-2] / raw["points"].shape[-3]
    want_fx = float(focal) / 2 * (1 + aspect**2) ** 0.5 / aspect
    want_fy = float(focal) / 2 * (1 + aspect**2) ** 0.5
    if abs(fx - want_fx) > 1e-5 * abs(fx) or abs(fy - want_fy) > 1e-5 * abs(fy):
        sys.exit(f"error: the intrinsics of infer ({fx}, {fy}) differ from the solve's ({want_fx}, {want_fy})")
    scale = float(raw["metric_scale"].reshape(-1)[0])
    return np.array([float(focal), float(shift), fx, fy, scale, base[0], base[1], tokens], np.float32)


def base_grid(width: int, height: int, tokens: int) -> tuple[int, int]:
    """(base_h, base_w) of the authors' token grid (`forward`: round(sqrt(tokens / aspect)), round(sqrt(tokens * aspect)))."""
    aspect = width / height
    return round((tokens / aspect) ** 0.5), round((tokens * aspect) ** 0.5)


def pack(torch, tokens: int, out, raw, scalars) -> dict:
    """The arrays of one run, named `t<tokens>_<name>`."""
    prefix = f"t{tokens}_"
    depth = out["depth"]
    expected = (raw["points"][0][..., 2] + scalars[1]) * scalars[4]
    keep = torch.isfinite(depth)
    if not torch.allclose(depth[keep], expected[keep], rtol=1e-5, atol=1e-6):
        sys.exit("error: infer's depth is not (z_raw + shift) * metric_scale")
    return {
        prefix + "points_raw": raw["points"][0].float().numpy().copy(),
        prefix + "normal": raw["normal"][0].float().numpy().copy(),
        prefix + "mask_prob": raw["mask"][0].float().numpy().copy(),
        prefix + "scalars": scalars,
    }


def angle_stats(torch, a, b, mask) -> dict:
    """Mean, 99th percentile and maximum of the angle in degrees between two unit normal fields over a boolean mask."""
    dot = (a.double() * b.double()).sum(-1).clamp(-1.0, 1.0)[mask]
    angle = torch.rad2deg(torch.acos(dot))
    if angle.numel() == 0:
        return {"mean_deg": 0.0, "p99_deg": 0.0, "max_deg": 0.0}
    return {"mean_deg": float(angle.mean()), "p99_deg": float(torch.quantile(angle, 0.99)), "max_deg": float(angle.max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--upstream", type=Path, default=os.environ.get("MOGE_SRC"), help="a checkout of microsoft/MoGe at the pinned commit (default $MOGE_SRC)")
    parser.add_argument("--weights", type=Path, required=True, help="the exported moge_2_vits_normal.f16.safetensors")
    parser.add_argument("--checkpoint", type=Path, required=True, help="the original model.pt (f32 weights)")
    parser.add_argument("--photos", type=Path, default=Path("build/normal/photos"), help="where the photos are kept (downloaded when missing)")
    parser.add_argument("--out", type=Path, default=Path("build/normal/fixtures"), help="output directory")
    parser.add_argument("--only", default=None, help="comma-separated photo ids (a quick local run)")
    args = parser.parse_args()
    if args.upstream is None:
        sys.exit("error: --upstream (or MOGE_SRC) must name a checkout of microsoft/MoGe")

    import cv2
    import numpy as np
    import PIL
    import scipy
    import torch

    from training.depth.oracle import describe_arrays, fetch_photo, sha256_file, write_npz
    from training.normal import export

    export.use_upstream(args.upstream)
    import utils3d  # noqa: F401  (the authors' dependency; fails early when it is missing)

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.mkldnn.enabled = False  # oneDNN picks its convolution kernels (and so its summation order) by CPU model

    listing = json.loads(PHOTOS_JSON.read_text(encoding="utf-8"))
    photos = listing["photos"]
    if args.only:
        wanted = set(args.only.split(","))
        photos = [photo for photo in photos if photo["id"] in wanted]
    if len(photos) != PHOTO_COUNT and not args.only:
        sys.exit(f"error: {PHOTOS_JSON.name} lists {len(photos)} photos, the gate needs {PHOTO_COUNT}")

    print(f"versions: torch {torch.__version__}, numpy {np.__version__}, scipy {scipy.__version__}, Pillow {PIL.__version__}, OpenCV {cv2.__version__}")
    checkpoint = export.load_checkpoint(args.checkpoint.parent)
    original = export.build_reference(checkpoint)
    shipped = export.load_exported(args.weights)
    probe = Probe(shipped)
    probe_original = Probe(original)
    args.out.mkdir(parents=True, exist_ok=True)

    files = {}
    report: dict = {"photos": {}, "worst": {}}
    worst = {"f16_normal_mean_deg": 0.0, "f16_normal_p99_deg": 0.0, "f16_focal_relative": 0.0, "f16_mask_iou_min": 1.0}
    records: dict = {}
    for photo in photos:
        path = fetch_photo(photo, args.photos)
        picture8 = load_picture(path)
        height, width = picture8.shape[:2]
        picture = torch.from_numpy(picture8.astype(np.float32) / np.float32(255.0))
        chw = picture.permute(2, 0, 1).contiguous()
        full = bool(photo.get("intermediates", False))
        arrays = {"picture": picture.numpy().copy()}
        entry = {"picture_size": [height, width], "full_trace": full, "tokens": {}}
        reference = None
        for tokens in (COUNTS_TRACED if full else COUNTS):
            out, raw, _ = probe.run(chw, tokens)
            base = base_grid(width, height, tokens)
            scalars = scalars_of(torch, out, raw, tokens, base)
            arrays.update(pack(torch, tokens, out, raw, scalars))
            mask = out["mask"]
            valid = float(mask.float().mean())
            info = {
                "base_hw": list(base),
                "mask_fraction": valid,
                "focal_rel_half_diagonal": float(scalars[0]),
                "shift": float(scalars[1]),
                "fov_x_deg": float(np.rad2deg(2 * np.arctan(0.5 / scalars[2]))),
                "metric_scale": float(scalars[4]),
                "normal_mean_xyz_masked": [float(v) for v in raw["normal"][0][mask].mean(0)],
                "normal_mean_xyz_bottom_third": [float(v) for v in raw["normal"][0][-(height // 3) :][mask[-(height // 3) :]].mean(0)],
            }
            if reference is None:
                reference = (raw["normal"][0], mask)
            else:
                info["vs_default_tokens"] = angle_stats(torch, raw["normal"][0], reference[0], mask & reference[1])
            if tokens == 1200:
                # The original f32 checkpoint at 1200 tokens: what the f16 storage costs.
                out32, raw32, _ = probe_original.run(chw, tokens)
                scalars32 = scalars_of(torch, out32, raw32, tokens, base)
                both = mask & out32["mask"]
                f16 = angle_stats(torch, raw["normal"][0], raw32["normal"][0], both)
                iou = float((mask & out32["mask"]).sum() / (mask | out32["mask"]).sum().clamp(min=1))
                focal_rel = abs(float(scalars[0]) - float(scalars32[0])) / abs(float(scalars32[0]))
                info["f16_vs_f32"] = {"normal": f16, "mask_iou": iou, "focal_relative": focal_rel}
                worst["f16_normal_mean_deg"] = max(worst["f16_normal_mean_deg"], f16["mean_deg"])
                worst["f16_normal_p99_deg"] = max(worst["f16_normal_p99_deg"], f16["p99_deg"])
                worst["f16_focal_relative"] = max(worst["f16_focal_relative"], focal_rel)
                worst["f16_mask_iou_min"] = min(worst["f16_mask_iou_min"], iou)
            entry["tokens"][str(tokens)] = info
        if full:
            _, raw, stages = probe.run(chw, TRACE_TOKENS, trace=True)
            arrays.update({f"trace_{k}": v for k, v in stages.items()})
            entry["trace_tokens"] = TRACE_TOKENS
            entry["trace_base_hw"] = list(base_grid(width, height, TRACE_TOKENS))
        target = args.out / f"{photo['id']}.npz"
        write_npz(target, arrays)
        files[target.name] = {"bytes": target.stat().st_size, "sha256": sha256_file(target), "arrays": describe_arrays(arrays)}
        records[photo["id"]] = {
            "file": target.name,
            "title": photo["title"],
            "license": photo["license"],
            "page": photo["page"],
            "categories": photo["categories"],
            "photo_sha256": sha256_file(args.photos / f"{photo['id']}.jpg"),
            "picture_size": [height, width],
            "full_trace": full,
        }
        report["photos"][photo["id"]] = entry
        low = entry["tokens"]["1200"]
        print(
            f"{photo['id']:20} {width}x{height}  mask {low['mask_fraction']:.2f}  fov_x {low['fov_x_deg']:.1f}  "
            f"normal mean {[round(v, 2) for v in low['normal_mean_xyz_masked']]}  1200 vs 3600 {entry['tokens']['1200']['vs_default_tokens']['mean_deg']:.2f} deg  "
            f"f16 {low['f16_vs_f32']['normal']['mean_deg']:.3f} deg",
            flush=True,
        )
    report["worst"] = worst
    report["note"] = (
        "f16_vs_f32: the authors' code with the published f16 weights widened to f32 (what the fixtures hold) against the original f32 checkpoint, "
        "both at 1200 tokens; the angle between the two normal fields over the pixels both masks keep, the intersection over union of the two "
        "binary masks, and the relative difference of the solved focal. vs_default_tokens: the angle between the normals of that token count "
        "and of 3600 (the authors' default). normal_mean_xyz_*: the mean normal in the authors' OpenCV axes (x right, y down, z forward); "
        "for photos that are mostly ground and walls the z mean is negative (surfaces face the camera) and the bottom third's y mean is "
        "negative (the ground faces up, and up is -y)."
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "fixture_version": FIXTURE_VERSION,
        "weights": args.weights.name,
        "weights_sha256": sha256_file(args.weights),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "upstream_commit": export.UPSTREAM_COMMIT,
        "utils3d_commit": export.UTILS3D_COMMIT,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pillow": PIL.__version__,
        "opencv": cv2.__version__,
        "picture_long_edge_px": PICTURE_LONG_EDGE,
        "token_counts": list(COUNTS),
        "token_counts_traced": list(COUNTS_TRACED),
        "trace_tokens": TRACE_TOKENS,
        "photos": records,
        "files": files,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    total = sum(info["bytes"] for info in files.values())
    print(f"wrote {len(files)} fixtures, {total / 1e6:.0f} MB, to {args.out}")
    print(
        "f16 against f32 weights at 1200 tokens, worst over all photos: "
        f"normals {worst['f16_normal_mean_deg']:.3f} deg mean, {worst['f16_normal_p99_deg']:.3f} deg p99, focal {worst['f16_focal_relative']:.2e} relative, mask IoU at least {worst['f16_mask_iou_min']:.5f}"
    )


if __name__ == "__main__":
    main()
