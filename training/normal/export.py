#!/usr/bin/env python3
"""Converts the MoGe-2 ViT-S normal checkpoint into the safetensors file the Rust runtime reads (RL-B1, `docs/36` section 3.3).

Python is for converting weights and for test fixtures only (`AGENTS.md` rule 6): this script runs in CI
(`.github/workflows/models.yml`, job `normal`), never in the app and never in `ym`. The result is published as an asset of a
Yellowmoon release and fetched by the build (`tools/fetch/normal.sh`); it is not committed (70 MB).

    python3 -m training.normal.export --upstream /path/to/MoGe --out build/normal

What it does:

1. Downloads `model.pt` (and the one-line `README.md`, kept as the evidence of the licence tag) of
   `Ruicheng/moge-2-vits-normal` from Hugging Face at the pinned revision and refuses a file whose SHA-256 or size is not
   the pinned one (the checkpoint's pin is the LFS object id Hugging Face states for that revision).
2. Reads the checkpoint with `torch.load(weights_only=True)` (a plain dictionary of tensors and the model's configuration, no
   pickled code), builds the authors' `MoGeModel` (`moge/model/v2.py` at the pinned commit of github.com/microsoft/MoGe) from
   its configuration and loads the weights with `strict=True` (the authors' loader uses `strict=False`: here no key may be
   missing or unexpected), then compares every tensor name and shape with `expected_tensors()`, written out below from the
   model's code, so that the names the Rust runtime reads cannot drift unnoticed. The configuration must be the one
   `docs/36` section 3.2 describes and the model card lists.
3. Keeps every tensor of the checkpoint, under the name it has there, as f16 (337 tensors, 35,103,662 values). Nothing is
   dropped: `encoder.backbone.mask_token` (the masked-image-modelling token of DINOv2) is not used at inference, and
   `encoder.image_mean` and `encoder.image_std` are the two constant buffers of the authors' model; keeping the file a plain
   copy of the checkpoint is worth more, and the runtime lists them.
4. Writes the safetensors file with this script, not with the `safetensors` writer: that writer serialises the `__metadata__`
   map in an order that changes from process to process, and the file must be byte-identical on every run. The header
   carries the architecture the runtime needs (the checkpoint's own configuration, plus what the library built), the
   pre-processing and post-processing of the authors' `infer`, and the source, its licence and the versions that made it.
5. Reads the file back with `safetensors` (a different implementation of the format) and compares it bit for bit with what
   was written, then runs the authors' model on a fixed synthetic picture with the original f32 weights and with the f16
   weights widened to f32, and reports how far the f16 storage moves the outputs (`export_report.json`).
6. Prints the parameter count, the file size and the SHA-256.

Tensor names (those of the checkpoint; `N` is 0 to 11, `H` is `points_head`, `normal_head` or `mask_head`; the full table is in
`data/models/normal/MODEL_CARD.md`):

    encoder.image_mean, encoder.image_std                                   [1, 3, 1, 1]   constants (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    encoder.backbone.cls_token                                              [1, 1, 384]
    encoder.backbone.pos_embed                                              [1, 1370, 384] class token + a 37 x 37 grid (518 / 14), bicubic-resized at run time
    encoder.backbone.mask_token                                             [1, 384]       unused at inference
    encoder.backbone.patch_embed.proj.{weight,bias}                         [384, 3, 14, 14], [384]
    encoder.backbone.blocks.N.norm1.{weight,bias}, norm2.{weight,bias}      [384]
    encoder.backbone.blocks.N.attn.qkv.{weight,bias}                        [1152, 384], [1152]   fused q, k, v; 6 heads of 64
    encoder.backbone.blocks.N.attn.proj.{weight,bias}                       [384, 384], [384]
    encoder.backbone.blocks.N.ls1.gamma, ls2.gamma                          [384]          LayerScale
    encoder.backbone.blocks.N.mlp.fc1.{weight,bias}, fc2.{weight,bias}     [1536, 384], [1536]; [384, 1536], [384]
    encoder.backbone.norm.{weight,bias}                                     [384]
    encoder.output_projections.{0,1}.{weight,bias}                          [384, 384, 1, 1], [384]   one per tapped block (5 and 11)
    neck.input_blocks.{0..4}, neck.resamplers.{0..3}, neck.res_blocks.{1..3}.0.layers.{2,5}      the shared multi-scale stack
    {points,normal,mask}_head.input_blocks.{0..4}, .resamplers.{0..3}, .res_blocks.{1..3}.0.layers.{2,5}, .output_blocks.4
    scale_head.{0,2,4}.{weight,bias}                                        [384, 384], [384, 384], [1, 384]  a 3-layer MLP on the class token
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.request
from pathlib import Path

REPO = "Ruicheng/moge-2-vits-normal"
REVISION = "26b477f41595707c5db6770294c0d1721e8ed4ed"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}"
#: file name -> (SHA-256, size in bytes). The checkpoint's hash is Hugging Face's LFS object id for the revision.
SOURCE_FILES = {
    "model.pt": ("79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc", 140_550_416),
    "README.md": ("a0ff9e295aa3b2401702d4bfacb9011f1d3611b94169f9135d5edda92b47279d", 87),
}
CKPT_SHA256 = SOURCE_FILES["model.pt"][0]
#: github.com/microsoft/MoGe (MIT, Copyright (c) Microsoft Corporation; DINOv2's modules Apache-2.0): the last commit before the
#: MoGe-3 release, with MoGe-2's training update and the fix for the current `utils3d`. Its `moge/model/v2.py` is the reference.
UPSTREAM_URL = "https://github.com/microsoft/MoGe"
UPSTREAM_COMMIT = "07444410f1e33f402353b99d6ccd26bd31e469e8"
#: github.com/EasternJournalist/utils3d, the commit MoGe's `pyproject.toml` pins at UPSTREAM_COMMIT (the `utils3d` the authors require).
UTILS3D_URL = "https://github.com/EasternJournalist/utils3d"
UTILS3D_COMMIT = "3fab839f0be9931dac7c8488eb0e1600c236e183"

OUT_NAME = "moge_2_vits_normal.f16.safetensors"
FORMAT = "yellowmoon-moge2"
VERSION = "1"

HIDDEN = 384
LAYERS = 12
HEADS = 6
MLP = 4 * HIDDEN
PATCH = 14
POS_GRID = 37
TAPS = (5, 11)
#: The channels of the five levels of the neck and of the heads, and the residual blocks at each (0 means none).
LEVEL_CHANNELS = (384, 256, 128, 64, 32)
LEVEL_RES_BLOCKS = (0, 1, 1, 1, 0)
#: The heads and their output channels.
HEADS_OUT = {"points_head": 3, "normal_head": 3, "mask_head": 1}
EXPECTED_TENSORS = 337
EXPECTED_PARAMETERS = 35_103_662

#: The configuration stored in the checkpoint (`model_config`), as read on 2026-12-08. `check_config` compares with it.
EXPECTED_CONFIG = {
    "encoder": {"backbone": "dinov2_vits14", "intermediate_layers": [5, 11], "dim_out": 384},
    "neck": {
        "dim_in": [386, 2, 2, 2, 2],
        "dim_out": None,
        "dim_res_blocks": [384, 256, 128, 64, 32],
        "num_res_blocks": [0, 1, 1, 1, 0],
        "res_block_in_norm": "none",
        "res_block_hidden_norm": "none",
        "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
    },
    "points_head": {
        "dim_in": [384, 256, 128, 64, 32],
        "dim_out": [None, None, None, None, 3],
        "dim_res_blocks": [384, 256, 128, 64, 32],
        "num_res_blocks": [0, 1, 1, 1, 0],
        "res_block_in_norm": "none",
        "res_block_hidden_norm": "none",
        "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
    },
    "normal_head": {
        "dim_in": [384, 256, 128, 64, 32],
        "dim_out": [None, None, None, None, 3],
        "dim_res_blocks": [384, 256, 128, 64, 32],
        "num_res_blocks": [0, 1, 1, 1, 0],
        "res_block_in_norm": "none",
        "res_block_hidden_norm": "none",
        "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
    },
    "mask_head": {
        "dim_in": [384, 256, 128, 64, 32],
        "dim_out": [None, None, None, None, 1],
        "dim_res_blocks": [384, 256, 128, 64, 32],
        "num_res_blocks": [0, 1, 1, 1, 0],
        "res_block_in_norm": "none",
        "res_block_hidden_norm": "none",
        "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
    },
    "scale_head": {"dims": [384, 384, 384, 1]},
    "remap_output": "exp",
    "num_tokens_range": [1200, 3600],
}

#: What the authors' `infer` does, written out for the runtime and the model card (read from `moge/model/v2.py`).
PREPROCESS = {
    "input": "RGB float in [0, 1], shape [3, H, W], any size (the authors' command line reads an 8-bit file and divides by 255)",
    "num_tokens": "default int(1200 + (resolution_level / 9) * (3600 - 1200)) with resolution_level 9, i.e. 3600; the authors suggest 1200 to 2500",
    "token_grid": "aspect = W / H; base_h = round(sqrt(num_tokens / aspect)), base_w = round(sqrt(num_tokens * aspect)) (Python round, half to even)",
    "resize": "bilinear, align_corners false, antialias true, to (14 base_h, 14 base_w), straight from the [0, 1] picture",
    "normalise": "(x - mean) / std with the ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225) (the buffers image_mean and image_std)",
    "position_embedding": "pos_embed (37 x 37 + class) is resized to (base_h, base_w) with bicubic, no antialias, scale_factor ((base_h + 0.1) / 37, (base_w + 0.1) / 37) (DINOv2's interpolate_offset 0.1), except when the grid is exactly 37 x 37",
    "tokens": "class token first, then the base_h x base_w patch tokens; no register tokens",
    "taps": "blocks 5 and 11 (0-based), each through the final LayerNorm, class token dropped, each through its 1x1 output projection, then summed",
}
POSTPROCESS = {
    "uv": "normalized_view_plane_uv(width, height, aspect): u in +-aspect/sqrt(1+aspect^2) * (n-1)/n, v in +-1/sqrt(1+aspect^2) * (n-1)/n, concatenated as 2 channels to the five levels (level k at base * 2^k)",
    "neck": "ConvStack on [encoder features + uv (386 ch), uv, uv, uv, uv]; every head takes the neck's five outputs and returns its last level (16 x base grid)",
    "points": "head output [.., 3], resized bilinear (align_corners false, no antialias) to the picture size, then remap 'exp': xy * exp(z), exp(z) (an affine point map: scale and shift unknown)",
    "normal": "head output [.., 3], resized bilinear to the picture size, then normalised to unit length; OpenCV camera axes (x right, y down, z forward), facing the camera, the mask's pixels only after infer",
    "mask": "head output [.., 1], resized bilinear to the picture size, sigmoid; binary at > 0.5",
    "metric_scale": "scale_head(class token of the last tapped block, after the final norm) then exp; not used by Yellowmoon",
    "intrinsics": "points downsampled 64 x 64 (nearest) with the binary mask, scipy least_squares (Levenberg-Marquardt, x0 0, ftol 1e-3) for the z shift and the focal relative to the half diagonal; then fx = focal / 2 * sqrt(1 + aspect^2) / aspect, fy = focal / 2 * sqrt(1 + aspect^2), centre (0.5, 0.5), in units of the image width and height",
    "depth": "points z + shift; mask also requires depth > 0",
}


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB pieces."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_tensors() -> dict[str, tuple[int, ...]]:
    """Every tensor of the checkpoint and its shape, from the model's code (`moge/model/v2.py`, `modules.py`, `dinov2/`)."""
    c = HIDDEN
    shapes: dict[str, tuple[int, ...]] = {
        "encoder.image_mean": (1, 3, 1, 1),
        "encoder.image_std": (1, 3, 1, 1),
        "encoder.backbone.cls_token": (1, 1, c),
        "encoder.backbone.pos_embed": (1, POS_GRID * POS_GRID + 1, c),
        "encoder.backbone.mask_token": (1, c),
        "encoder.backbone.patch_embed.proj.weight": (c, 3, PATCH, PATCH),
        "encoder.backbone.patch_embed.proj.bias": (c,),
        "encoder.backbone.norm.weight": (c,),
        "encoder.backbone.norm.bias": (c,),
    }
    for n in range(LAYERS):
        p = f"encoder.backbone.blocks.{n}"
        for norm in ("norm1", "norm2"):
            shapes[f"{p}.{norm}.weight"] = (c,)
            shapes[f"{p}.{norm}.bias"] = (c,)
        shapes[f"{p}.attn.qkv.weight"] = (3 * c, c)
        shapes[f"{p}.attn.qkv.bias"] = (3 * c,)
        shapes[f"{p}.attn.proj.weight"] = (c, c)
        shapes[f"{p}.attn.proj.bias"] = (c,)
        shapes[f"{p}.ls1.gamma"] = (c,)
        shapes[f"{p}.ls2.gamma"] = (c,)
        shapes[f"{p}.mlp.fc1.weight"] = (MLP, c)
        shapes[f"{p}.mlp.fc1.bias"] = (MLP,)
        shapes[f"{p}.mlp.fc2.weight"] = (c, MLP)
        shapes[f"{p}.mlp.fc2.bias"] = (c,)
    for k in range(len(TAPS)):
        shapes[f"encoder.output_projections.{k}.weight"] = (c, c, 1, 1)
        shapes[f"encoder.output_projections.{k}.bias"] = (c,)

    def stack(prefix: str, dim_in: tuple[int, ...], output_channels: int | None) -> None:
        for level, (d_in, ch) in enumerate(zip(dim_in, LEVEL_CHANNELS)):
            shapes[f"{prefix}.input_blocks.{level}.weight"] = (ch, d_in, 1, 1)
            shapes[f"{prefix}.input_blocks.{level}.bias"] = (ch,)
        for level in range(4):
            a, b = LEVEL_CHANNELS[level], LEVEL_CHANNELS[level + 1]
            if level < 3:  # a transposed convolution of kernel and stride 2, then a 3 x 3 convolution
                shapes[f"{prefix}.resamplers.{level}.0.weight"] = (a, b, 2, 2)
                shapes[f"{prefix}.resamplers.{level}.0.bias"] = (b,)
            # the last resampler is a bilinear upsampling (no parameters) then the 3 x 3 convolution
            shapes[f"{prefix}.resamplers.{level}.1.weight"] = (b, b if level < 3 else a, 3, 3)
            shapes[f"{prefix}.resamplers.{level}.1.bias"] = (b,)
        for level, count in enumerate(LEVEL_RES_BLOCKS):
            ch = LEVEL_CHANNELS[level]
            for block in range(count):
                for index in (2, 5):  # the two 3 x 3 convolutions of a ResidualConvBlock (the norms are identities)
                    shapes[f"{prefix}.res_blocks.{level}.{block}.layers.{index}.weight"] = (ch, ch, 3, 3)
                    shapes[f"{prefix}.res_blocks.{level}.{block}.layers.{index}.bias"] = (ch,)
        if output_channels is not None:
            shapes[f"{prefix}.output_blocks.4.weight"] = (output_channels, LEVEL_CHANNELS[4], 1, 1)
            shapes[f"{prefix}.output_blocks.4.bias"] = (output_channels,)

    stack("neck", (386, 2, 2, 2, 2), None)
    for head, out in HEADS_OUT.items():
        stack(head, LEVEL_CHANNELS, out)
    for index, (a, b) in zip((0, 2, 4), ((c, c), (c, c), (c, 1))):
        shapes[f"scale_head.{index}.weight"] = (b, a)
        shapes[f"scale_head.{index}.bias"] = (b,)
    return shapes


def parameter_count(shapes: dict[str, tuple[int, ...]]) -> int:
    """The number of values in all the tensors."""
    total = 0
    for shape in shapes.values():
        n = 1
        for d in shape:
            n *= d
        total += n
    return total


def fetch_sources(cache: Path) -> Path:
    """Downloads the source files into `cache` unless files with the pinned hashes are already there; returns `cache`."""
    cache.mkdir(parents=True, exist_ok=True)
    for name, (sha, size) in SOURCE_FILES.items():
        path = cache / name
        if path.exists() and sha256_file(path) == sha:
            print(f"source: {name} cached, {path.stat().st_size:,} bytes, SHA-256 {sha}")
            continue
        part = path.with_name(path.name + ".part")
        url = f"{BASE_URL}/{name}"
        print(f"source: downloading {url}")
        with urllib.request.urlopen(url, timeout=300) as response, part.open("wb") as handle:  # noqa: S310 (a fixed https URL)
            while block := response.read(1 << 20):
                handle.write(block)
        got = sha256_file(part)
        if got != sha or part.stat().st_size != size:
            sys.exit(
                f"error: {url} gave {part.stat().st_size} bytes with SHA-256 {got}; expected {size} bytes and {sha}. "
                "The file changed, or the download was cut off."
            )
        part.replace(path)
        print(f"source: {name}, {size:,} bytes, SHA-256 {got}")
    return cache


def use_upstream(path: Path | None) -> Path:
    """Puts the authors' checkout on `sys.path` after checking that it is at the pinned commit (when it is a git checkout)."""
    import subprocess

    if path is None:
        sys.exit("error: --upstream (or $MOGE_SRC) must name a checkout of github.com/microsoft/MoGe at " + UPSTREAM_COMMIT)
    path = path.resolve()
    if not (path / "moge" / "model" / "v2.py").exists():
        sys.exit(f"error: {path} has no moge/model/v2.py")
    if (path / ".git").exists():
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        if head != UPSTREAM_COMMIT:
            sys.exit(f"error: {path} is at {head}; the pinned commit is {UPSTREAM_COMMIT}")
    sys.path.insert(0, str(path))
    return path


def load_checkpoint(cache: Path):
    """The checkpoint's dictionary (`model_config`, `model`), read without executing any pickled code."""
    import torch

    return torch.load(str(cache / "model.pt"), map_location="cpu", weights_only=True)


def build_reference(checkpoint: dict, state: dict | None = None):
    """The authors' `MoGeModel` on the CPU in eval mode, built from the checkpoint's configuration and `state` (default: the checkpoint's own).

    Unlike the authors' `from_pretrained` (`strict=False`) this loads with `strict=True`: no key may be missing or unexpected.
    """
    import torch

    from moge.model.v2 import MoGeModel

    model = MoGeModel(**json.loads(json.dumps(checkpoint["model_config"])))
    model.load_state_dict(checkpoint["model"] if state is None else state, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(torch.float32)


def load_exported(path: Path):
    """The authors' model built from an exported f16 file alone: its header's `model_config`, its tensors widened to f32 (strict)."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        config = json.loads(handle.metadata()["config"])["model_config"]
        state = {name: handle.get_tensor(name).float() for name in handle.keys()}
    return build_reference({"model_config": config, "model": state})


def write_safetensors(path: Path, tensors: dict, metadata: dict[str, str]) -> None:
    """Writes f16 tensors (numpy arrays) as a safetensors file, byte for byte the same on every run.

    Layout (https://github.com/huggingface/safetensors): an 8-byte little-endian header length, the JSON header
    (`__metadata__` first, then every tensor by name with `dtype`, `shape`, `data_offsets`), padded with spaces to a
    multiple of 8 bytes, then the tensor bytes in the order of the names. Tensors are stored little-endian f16.
    """
    import numpy as np

    header: dict = {"__metadata__": dict(sorted(metadata.items()))}
    offset = 0
    blobs = []
    for name in sorted(tensors):
        array = np.ascontiguousarray(tensors[name]).astype("<f2", copy=False)
        blob = array.tobytes()
        header[name] = {"dtype": "F16", "shape": list(array.shape), "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
        blobs.append(blob)
    raw = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        for blob in blobs:
            handle.write(blob)


def build_config(model, checkpoint: dict) -> dict:
    """What the runtime needs: the checkpoint's own configuration, what the library built from it, and the authors' processing."""
    backbone = model.encoder.backbone
    return {
        "model_config": checkpoint["model_config"],
        "derived": {
            "hidden_size": backbone.embed_dim,
            "num_hidden_layers": len(backbone.blocks),
            "num_attention_heads": backbone.num_heads,
            "mlp_ratio": 4,
            "layer_norm_eps": 1e-6,
            "hidden_act": "gelu (exact)",
            "layer_scale": True,
            "patch_size": backbone.patch_size,
            "num_register_tokens": backbone.num_register_tokens,
            "pos_embed_grid": [POS_GRID, POS_GRID],
            "interpolate_offset": backbone.interpolate_offset,
            "interpolate_antialias": backbone.interpolate_antialias,
            "tapped_blocks": list(model.encoder.intermediate_layers),
            "level_channels": list(LEVEL_CHANNELS),
            "level_scales": [1, 2, 4, 8, 16],
            "heads": {name: out for name, out in HEADS_OUT.items()},
            "padding_mode": "replicate (every 3 x 3 convolution of the neck and heads)",
            "activation": "relu",
            "residual_block": "relu, conv 3x3, relu, conv 3x3, plus the input (the norms are identities in this checkpoint)",
        },
        "preprocess": PREPROCESS,
        "postprocess": POSTPROCESS,
    }


def check_config(model, checkpoint: dict) -> None:
    """Fails unless the model is the one `docs/36` section 3.2 describes (and the runtime implements)."""
    backbone = model.encoder.backbone
    got = {
        "model_config": checkpoint["model_config"],
        "hidden": backbone.embed_dim,
        "layers": len(backbone.blocks),
        "heads": backbone.num_heads,
        "patch": backbone.patch_size,
        "registers": backbone.num_register_tokens,
        "taps": list(model.encoder.intermediate_layers),
        "heads_present": sorted(h for h in HEADS_OUT if hasattr(model, h)) + (["scale_head"] if hasattr(model, "scale_head") else []),
    }
    want = {
        "model_config": EXPECTED_CONFIG,
        "hidden": HIDDEN,
        "layers": LAYERS,
        "heads": HEADS,
        "patch": PATCH,
        "registers": 0,
        "taps": list(TAPS),
        "heads_present": sorted(HEADS_OUT) + ["scale_head"],
    }
    wrong = [f"{k}: {got[k]!r}, expected {v!r}" for k, v in want.items() if got[k] != v]
    if wrong:
        sys.exit("error: the model is not the one the runtime implements:\n  " + "\n  ".join(wrong))


def synthetic_picture(torch, height: int = 224, width: int = 308):
    """A fixed picture in [0, 1], [3, H, W]: smooth colour ramps and a few hard edges, no random numbers."""
    ys = torch.linspace(0.0, 1.0, height).view(height, 1)
    xs = torch.linspace(0.0, 1.0, width).view(1, width)
    r = (0.2 + 0.6 * xs + 0.0 * ys).expand(height, width)
    g = (0.8 - 0.5 * ys + 0.2 * torch.sin(12.0 * xs)).expand(height, width)
    b = (0.3 + 0.4 * ys * xs).expand(height, width)
    picture = torch.stack([r, g, b]).clamp(0.0, 1.0).clone()
    picture[:, height // 2 - 30 : height // 2 + 30, width // 3 : width // 3 + 50] = torch.tensor([0.8, 0.2, 0.2]).view(3, 1, 1)
    return picture


def angle_degrees(a, b, torch):
    """The angle between two fields of unit vectors [.., 3], in degrees (float64)."""
    dot = (a.double() * b.double()).sum(-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(dot))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("build/normal"), help="output directory (default build/normal)")
    parser.add_argument("--cache", type=Path, default=None, help="where the source files are kept (default OUT/cache)")
    parser.add_argument("--upstream", type=Path, default=os.environ.get("MOGE_SRC"), help="a checkout of microsoft/MoGe at the pinned commit (default $MOGE_SRC)")
    parser.add_argument("--skip-f16-check", action="store_true", help="skip the run that measures what f16 storage costs")
    args = parser.parse_args()
    if args.upstream is not None:
        args.upstream = Path(args.upstream)

    import numpy as np
    import safetensors
    import torch
    from safetensors import safe_open

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cache = fetch_sources(args.cache or out / "cache")
    use_upstream(args.upstream)
    import utils3d

    print(f"versions: torch {torch.__version__}, safetensors {safetensors.__version__}, numpy {np.__version__}, utils3d {getattr(utils3d, '__version__', '?')}")
    checkpoint = load_checkpoint(cache)
    model = build_reference(checkpoint)
    check_config(model, checkpoint)
    config = build_config(model, checkpoint)

    state = checkpoint["model"]
    shapes = expected_tensors()
    if parameter_count(shapes) != EXPECTED_PARAMETERS or len(shapes) != EXPECTED_TENSORS:
        sys.exit(f"error: expected_tensors() gives {len(shapes)} tensors and {parameter_count(shapes):,} values; the constants say {EXPECTED_TENSORS} and {EXPECTED_PARAMETERS:,}")
    wrong = sorted(set(state) ^ set(shapes))
    wrong += [f"{name}: {tuple(t.shape)}, expected {shapes[name]}" for name, t in state.items() if name in shapes and tuple(t.shape) != shapes[name]]
    if wrong:
        sys.exit("error: the checkpoint does not have the tensors the runtime reads:\n  " + "\n  ".join(wrong[:20]))
    total = sum(t.numel() for t in state.values())
    if total != EXPECTED_PARAMETERS:
        sys.exit(f"error: the checkpoint has {total:,} values; expected {EXPECTED_PARAMETERS:,}")

    f16 = {}
    worst_relative = 0.0
    largest = 0.0
    for name, tensor in sorted(state.items()):
        if tensor.dtype != torch.float32:
            sys.exit(f"error: {name} is {tensor.dtype}, expected float32")
        if not torch.isfinite(tensor).all():
            sys.exit(f"error: {name} has values that are not finite")
        narrow = tensor.to(torch.float16)
        if not torch.isfinite(narrow).all():
            sys.exit(f"error: {name} does not fit in f16")
        f16[name] = narrow.contiguous()
        largest = max(largest, float(tensor.abs().max()))
        nonzero = tensor != 0
        if nonzero.any():
            relative = (narrow.float() - tensor).abs()[nonzero] / tensor.abs()[nonzero]
            relative = relative[tensor.abs()[nonzero] > 6.2e-5]  # f16's smallest normal number; below it the grid is absolute
            if relative.numel():
                worst_relative = max(worst_relative, float(relative.max()))

    metadata = {
        "format": FORMAT,
        "version": VERSION,
        "dtype": "F16",
        "model": "moge_2_vits_normal",
        "source_url": f"https://huggingface.co/{REPO}",
        "source_revision": REVISION,
        "source_sha256": CKPT_SHA256,
        "source_license": "MIT (the model card's licence tag; the code's LICENSE: Copyright (c) Microsoft Corporation); DINOv2 modules Apache-2.0, Meta Platforms, Inc. and affiliates",
        "upstream_url": UPSTREAM_URL,
        "upstream_commit": UPSTREAM_COMMIT,
        "utils3d_commit": UTILS3D_COMMIT,
        "reference_implementation": f"moge/model/v2.py at {UPSTREAM_COMMIT[:12]}, torch {torch.__version__}",
        "kept": "every tensor of the checkpoint under its own name",
        "config": json.dumps(config, sort_keys=True, separators=(",", ":")),
    }
    target = out / OUT_NAME
    write_safetensors(target, {k: v.numpy() for k, v in f16.items()}, metadata)

    # Read it back with the safetensors library: the same names, shapes and bits, and the same header.
    with safe_open(str(target), framework="pt") as handle:
        if dict(handle.metadata()) != metadata:
            sys.exit("error: the header read back differs from the one written")
        if sorted(handle.keys()) != sorted(f16):
            sys.exit("error: the tensor names read back differ from the ones written")
        for name in f16:
            back = handle.get_tensor(name)
            if back.dtype != torch.float16 or back.shape != f16[name].shape or not torch.equal(back.view(torch.int16), f16[name].view(torch.int16)):
                sys.exit(f"error: {name} read back differs from what was written")
    digest = sha256_file(target)
    size = target.stat().st_size

    report = {
        "file": OUT_NAME,
        "bytes": size,
        "sha256": digest,
        "tensors": len(f16),
        "parameters": total,
        "largest_abs_value": largest,
        "worst_relative_f16_rounding": worst_relative,
        "source_sha256": CKPT_SHA256,
        "torch": torch.__version__,
        "safetensors": safetensors.__version__,
    }
    if not args.skip_f16_check:
        picture = synthetic_picture(torch)
        widened = build_reference(checkpoint, {name: t.float() for name, t in f16.items()})
        with torch.inference_mode():
            before = model.infer(picture, num_tokens=300, use_fp16=False, apply_mask=False)
            after = widened.infer(picture, num_tokens=300, use_fp16=False, apply_mask=False)
        angle = angle_degrees(after["normal"], before["normal"], torch)
        pts = (after["points"] - before["points"]).double().abs().max()
        report["f16_cost_on_a_synthetic_picture"] = {
            "normal_angle_mean_deg": float(angle.mean()),
            "normal_angle_max_deg": float(angle.max()),
            "points_largest_abs": float(pts),
            "mask_agree": float((after["mask"] == before["mask"]).double().mean()),
        }
        print(f"f16 cost: normals mean {float(angle.mean()):.4f} deg, largest {float(angle.max()):.4f} deg; points largest {float(pts):.3e}")
    (out / "export_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"kept {len(f16)} tensors: {total:,} values")
    print(f"largest weight {largest:.3f}; worst relative f16 rounding {worst_relative:.2e}")
    print(f"wrote {target}: {size:,} bytes ({size / 1e6:.1f} MB)")
    print(f"{digest}  {OUT_NAME}")


if __name__ == "__main__":
    main()
