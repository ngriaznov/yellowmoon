#!/usr/bin/env python3
"""Converts the authors' Big-LaMa checkpoint to f16 safetensors with every BatchNorm folded (OR-10, `docs/37` section 3.6).

Python is for converting weights and writing test fixtures only (`AGENTS.md` rule 6): this script runs in CI
(`.github/workflows/models.yml`, job `inpaint`) and on a developer's machine; neither the app nor `ym` runs it.

    python3 -m training.inpaint.export --upstream /path/to/lama --out build/inpaint [--cache DIR]

1. downloads the authors' `big-lama.zip` (Hugging Face `smartywu/big-lama`, Apache-2.0), checks its SHA-256, takes
   `big-lama/models/best.ckpt` out of it and checks that file's SHA-256 too (the pickle is unpickled only after both checks);
2. loads the generator with the authors' code at the pinned commit (`authors.py`; strict: every tensor must match);
3. folds every BatchNorm into its convolution in f64 (`folded.py`), rounds to f32, then to f16, and writes
   `big_lama.f16.safetensors` (F16, except the first three layers and the biases, which stay F32: see `stored_as_f32`): the tensors sorted by name, the architecture as JSON in the header (`architecture`), byte for byte
   the same on every run;
4. checks, on a synthetic picture with a hole, the authors' f32 model against (a) the folded f32 graph, which proves the fold and
   the architecture text, and (b) the folded graph with the f16 weights widened to f32, which is what the shipped file computes;
   the numbers go into `export_report.json` (the oracle repeats the check on photos).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.request
import zipfile
from pathlib import Path

ZIP_URL = "https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip"
ZIP_SHA256 = "f1b358ca24093b93a106183b98a3dea6e8ed09f3b43ea7251eb2c81e7b4575f6"
CKPT_MEMBER = "big-lama/models/best.ckpt"
CKPT_SHA256 = "fccb7adffd53ec0974ee5503c3731c2c2f1e7e07856fd9228cdcc0b46fd5d423"
CKPT_BYTES = 410_046_389
OUT_NAME = "big_lama.f16.safetensors"
#: What the pinned checkpoint holds (counted 2026-12-12): the generator's tensors without `num_batches_tracked`, and the folded file's.
EXPECTED_GENERATOR_PARAMETERS = 51_057_027
EXPECTED_FOLDED_TENSORS = 378
EXPECTED_FOLDED_PARAMETERS = 50_934_851
#: Tensors stored as F32 instead of F16: the first three layers and every bias. Measured on a photo (OR-10, 2026-12-12): with
#: everything in F16 the output differed from the authors' f32 model by up to 0.18 (46 steps of 8 bits) because the rounding of
#: `init` and `down.0` is amplified through the 18 blocks; with these in F32 it is up to 0.0023 (0.6 of a step). They are 0.42 M of
#: 50.9 M parameters (+0.8 MB).
F32_PREFIXES = ("init.", "down.0.", "down.1.")
F32_SUFFIXES = (".bias",)


def stored_as_f32(name: str) -> bool:
    """True for a tensor the file keeps in F32."""
    return name.startswith(F32_PREFIXES) or name.endswith(F32_SUFFIXES)


def write_safetensors(path: Path, tensors: dict, metadata: dict[str, str]) -> None:
    """Writes the tensors (f16 or f32 torch tensors) as a safetensors file, byte for byte the same on every run.

    Layout (https://github.com/huggingface/safetensors): an 8-byte little-endian header length, the JSON header
    (`__metadata__` first, then every tensor by name with `dtype`, `shape`, `data_offsets`), padded with spaces to a
    multiple of 8 bytes, then the tensor bytes in the order of the names, little-endian. The library's own writer serialises
    the metadata map in a hash order that changes from process to process, so the header is written here.
    """
    import numpy as np

    header: dict = {"__metadata__": dict(sorted(metadata.items()))}
    offset = 0
    blobs = []
    for name in sorted(tensors):
        array = np.ascontiguousarray(tensors[name].numpy())
        kind = {np.dtype(np.float16): ("F16", "<f2"), np.dtype(np.float32): ("F32", "<f4")}[array.dtype]
        blob = array.astype(kind[1], copy=False).tobytes()
        header[name] = {"dtype": kind[0], "shape": list(array.shape), "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
        blobs.append(blob)
    raw = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        for blob in blobs:
            handle.write(blob)


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in 1 MiB pieces."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_checkpoint(cache: Path) -> Path:
    """The authors' `best.ckpt` in `cache`, downloaded and unpacked unless a file with the pinned hash is already there."""
    cache.mkdir(parents=True, exist_ok=True)
    ckpt = cache / "best.ckpt"
    if ckpt.exists() and sha256_file(ckpt) == CKPT_SHA256:
        print(f"checkpoint: cached, {ckpt.stat().st_size:,} bytes, SHA-256 {CKPT_SHA256}")
        return ckpt
    archive = cache / "big-lama.zip"
    if not (archive.exists() and sha256_file(archive) == ZIP_SHA256):
        part = archive.with_name(archive.name + ".part")
        print(f"checkpoint: downloading {ZIP_URL}")
        with urllib.request.urlopen(ZIP_URL, timeout=300) as response, part.open("wb") as handle:  # noqa: S310 (a fixed https URL)
            while block := response.read(1 << 20):
                handle.write(block)
        got = sha256_file(part)
        if got != ZIP_SHA256:
            part.unlink()
            sys.exit(f"error: {ZIP_URL} gave SHA-256 {got}; expected {ZIP_SHA256}. The authors changed the file, or the download was cut off.")
        part.replace(archive)
    with zipfile.ZipFile(archive) as zipped, zipped.open(CKPT_MEMBER) as source, ckpt.with_name("best.ckpt.part").open("wb") as handle:
        while block := source.read(1 << 20):
            handle.write(block)
    part = ckpt.with_name("best.ckpt.part")
    got = sha256_file(part)
    if got != CKPT_SHA256 or part.stat().st_size != CKPT_BYTES:
        part.unlink()
        sys.exit(f"error: {CKPT_MEMBER} has SHA-256 {got}; expected {CKPT_SHA256} ({CKPT_BYTES} bytes).")
    part.replace(ckpt)
    print(f"checkpoint: {ckpt.stat().st_size:,} bytes, SHA-256 {got}")
    return ckpt


def synthetic_inputs(torch):
    """A deterministic picture and hole for the quick check: smooth colour ramps, a few edges, a rectangle and a disc of hole."""
    size = 512
    ys, xs = torch.meshgrid(torch.arange(size, dtype=torch.float32) / (size - 1), torch.arange(size, dtype=torch.float32) / (size - 1), indexing="ij")
    red = 0.2 + 0.6 * xs
    green = 0.3 + 0.4 * ys + 0.15 * torch.sin(xs * 40.0)
    blue = 0.5 + 0.3 * torch.cos((xs + ys) * 9.0) * (xs > 0.5).float()
    image = torch.stack([red, green, blue]).clamp(0, 1)[None]
    mask = torch.zeros(1, 1, size, size)
    mask[:, :, 180:330, 200:300] = 1.0
    mask[:, :, 100:140, 330:470] = 1.0
    disc = (xs - 0.2) ** 2 + (ys - 0.75) ** 2 < 0.08**2
    mask[0, 0][disc] = 1.0
    return image, mask


def compare(a, b) -> dict:
    """The differences of two outputs in [0, 1] (largest absolute, RMS, and the same in 8-bit steps of 1/255)."""
    diff = (a.double() - b.double()).abs()
    return {"max_abs": float(diff.max()), "rms": float((diff**2).mean().sqrt()), "max_abs_in_8bit_steps": float(diff.max()) * 255.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--upstream", type=Path, required=True, help="a checkout of github.com/advimman/lama at the pinned commit")
    parser.add_argument("--out", type=Path, default=Path("build/inpaint"), help="output directory (default build/inpaint)")
    parser.add_argument("--cache", type=Path, default=None, help="where the download is kept (default OUT/cache)")
    args = parser.parse_args()

    import numpy as np
    import safetensors
    import torch
    from safetensors import safe_open

    from training.inpaint import authors, folded

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ckpt = fetch_checkpoint(args.cache or out / "cache")
    print(f"versions: torch {torch.__version__}, safetensors {safetensors.__version__}, numpy {np.__version__}, lama commit {authors.LAMA_COMMIT}")

    state = authors.load_state(ckpt, args.upstream)
    generator = authors.load_generator(ckpt, args.upstream)
    parameters = sum(t.numel() for k, t in state.items() if not k.endswith("num_batches_tracked"))
    for name, tensor in state.items():
        if tensor.dtype not in (torch.float32, torch.int64) or (tensor.dtype == torch.float32 and not torch.isfinite(tensor).all()):
            sys.exit(f"error: {name} is {tensor.dtype} or not finite")

    tensors = folded.fold_state(state)
    f16 = {}
    largest = 0.0
    worst_relative = 0.0
    for name, tensor in sorted(tensors.items()):
        if not torch.isfinite(tensor).all():
            sys.exit(f"error: {name} is not finite after folding")
        if stored_as_f32(name):
            f16[name] = tensor.contiguous()
            continue
        narrow = tensor.to(torch.float16)
        if not torch.isfinite(narrow).all():
            sys.exit(f"error: {name} does not fit in f16 (largest {float(tensor.abs().max())})")
        f16[name] = narrow.contiguous()
        largest = max(largest, float(tensor.abs().max()))
        big = tensor.abs() > 6.2e-5  # f16's smallest normal number; below it the grid is absolute
        if big.any():
            worst_relative = max(worst_relative, float(((narrow.float() - tensor).abs()[big] / tensor.abs()[big]).max()))
    folded_parameters = sum(t.numel() for t in tensors.values())
    if parameters != EXPECTED_GENERATOR_PARAMETERS or len(tensors) != EXPECTED_FOLDED_TENSORS or folded_parameters != EXPECTED_FOLDED_PARAMETERS:
        sys.exit(f"error: the checkpoint has {parameters:,} parameters and the fold {len(tensors)} tensors with {folded_parameters:,}; expected {EXPECTED_GENERATOR_PARAMETERS:,}, {EXPECTED_FOLDED_TENSORS} and {EXPECTED_FOLDED_PARAMETERS:,}")
    f32_parameters = sum(t.numel() for n, t in tensors.items() if stored_as_f32(n))

    metadata = {
        "format": folded.FORMAT,
        "version": str(folded.VERSION),
        "dtype": "F16; F32 for init.*, down.0.*, down.1.* and every *.bias (the loader reads each tensor's own dtype)",
        "model": "big-lama",
        "source_url": ZIP_URL,
        "source_zip_sha256": ZIP_SHA256,
        "source_sha256": CKPT_SHA256,
        "source_license": "Apache-2.0, Samsung AI Center Moscow (github.com/advimman/lama); the model card of smartywu/big-lama says apache-2.0",
        "lama_commit": authors.LAMA_COMMIT,
        "training_data": "a subset of 4.5 M images of Places-Challenge (the authors' words); see data/models/inpaint/MODEL_CARD.md",
        "architecture": folded.header_json(),
    }
    target = out / OUT_NAME
    write_safetensors(target, f16, metadata)
    with safe_open(str(target), framework="pt") as handle:
        if dict(handle.metadata()) != metadata:
            sys.exit("error: the header read back differs from the one written")
        if sorted(handle.keys()) != sorted(f16):
            sys.exit("error: the tensor names read back differ from the ones written")
        for name in f16:
            back = handle.get_tensor(name)
            if back.dtype != f16[name].dtype or back.shape != f16[name].shape or not torch.equal(back.view(torch.int32 if back.dtype == torch.float32 else torch.int16), f16[name].view(torch.int32 if back.dtype == torch.float32 else torch.int16)):
                sys.exit(f"error: {name} read back differs from what was written")
    digest = sha256_file(target)
    size = target.stat().st_size

    # The check: the authors' f32 model against the folded f32 graph and against the folded graph with the f16 weights.
    image, mask = synthetic_inputs(torch)
    model_input = torch.cat([image * (1 - mask), mask], dim=1)
    with torch.inference_mode():
        reference = generator(model_input)
        folded_f32 = folded.forward(tensors, image, mask)
        folded_f16 = folded.forward({k: v.float() for k, v in f16.items()}, image, mask)
    known = (mask == 0).expand_as(reference)
    report = {
        "file": OUT_NAME,
        "bytes": size,
        "sha256": digest,
        "tensors": len(f16),
        "parameters_folded": folded_parameters,
        "parameters_in_checkpoint_generator": parameters,
        "parameters_stored_as_f32": f32_parameters,
        "largest_abs_weight": largest,
        "worst_relative_f16_rounding_of_the_f16_tensors": worst_relative,
        "source_zip_sha256": ZIP_SHA256,
        "source_sha256": CKPT_SHA256,
        "lama_commit": authors.LAMA_COMMIT,
        "torch": torch.__version__,
        "safetensors": safetensors.__version__,
        "check_picture": "synthetic 512 x 512 ramps and edges with three holes (training/inpaint/export.py:synthetic_inputs)",
        "folded_f32_vs_original_f32": compare(folded_f32, reference),
        "folded_f16_vs_original_f32": compare(folded_f16, reference),
        "folded_f16_vs_original_f32_in_the_hole": compare(folded_f16[~known].reshape(-1), reference[~known].reshape(-1)),
    }
    (out / "export_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if report["folded_f32_vs_original_f32"]["max_abs"] > 1e-4:
        sys.exit(f"error: the folded f32 graph differs from the authors' model by {report['folded_f32_vs_original_f32']['max_abs']:.2e}; the fold or the architecture text is wrong")

    print(f"folded {len(f16)} tensors, {folded_parameters:,} parameters (the generator has {parameters:,} with BatchNorm statistics)")
    print(f"largest weight {largest:.3f}; worst relative f16 rounding {worst_relative:.2e}")
    for key in ("folded_f32_vs_original_f32", "folded_f16_vs_original_f32", "folded_f16_vs_original_f32_in_the_hole"):
        v = report[key]
        print(f"{key}: largest {v['max_abs']:.2e} ({v['max_abs_in_8bit_steps']:.3f} of an 8-bit step), RMS {v['rms']:.2e}")
    print(f"wrote {target}: {size:,} bytes ({size / 1e6:.1f} MB)")
    print(f"{digest}  {OUT_NAME}")


if __name__ == "__main__":
    main()
