"""The two inpainting models of the bench, run with the authors' own code and weights on the CPU (docs/37 section 3.6, OR-02).

Evaluation tooling only: fetched by `tools/fetch/removal-bench.sh models` into `testdata/removal-bench/models/`, never
committed, bundled or shipped; neither the app nor `ym` ever runs Python. Both models are deterministic here: MI-GAN's
per-layer noise is a buffer stored in the checkpoint (no random draw at run time) and Big-LaMa has no noise input.

A model sees a square crop of the photo round the hole, resized to 512 px (how MI-GAN's own pipeline and IOPaint crop; the
whole photo is never an input) and returns a filled picture. `guide_for` returns that picture at the crop's own size.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image


def square_crop(hd: np.ndarray, margin_frac: float = 0.5, min_margin: int = 64) -> tuple[int, int, int, int]:
    """Square `(y0, y1, x0, x1)` round the filled area, with margin, kept inside the photo (clamped to its short side)."""
    ys, xs = np.nonzero(hd)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(max(y1 - y0, x1 - x0) + 2 * max(min_margin, margin_frac * max(y1 - y0, x1 - x0)))
    side = min(side, min(hd.shape))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    ty = int(np.clip(cy - side // 2, 0, hd.shape[0] - side))
    tx = int(np.clip(cx - side // 2, 0, hd.shape[1] - side))
    return ty, ty + side, tx, tx + side


class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Stands in for packages LaMa's modules import but the generator never uses (pytorch_lightning, kornia)."""

    ROOTS = ("pytorch_lightning", "kornia")

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        m = mock.MagicMock()
        m.__name__, m.__path__, m.__spec__ = spec.name, [], spec
        return m

    def exec_module(self, module):
        return None


class Inpainters:
    """Loads MI-GAN 512 and Big-LaMa once and fills a crop with either. `threads` fixes torch's thread count."""

    def __init__(self, models_dir: Path, threads: int = 2):
        import torch

        self.torch = torch
        torch.set_num_threads(threads)
        torch.manual_seed(0)
        self.dir = Path(models_dir)
        self._migan = None
        self._lama = None

    # -- loading ------------------------------------------------------------------------------------------------
    def _load_migan(self):
        sys.path.insert(0, str(self.dir / "MI-GAN"))
        from lib.model_zoo.migan_inference import Generator  # the authors' code

        m = Generator(resolution=512)
        m.load_state_dict(self.torch.load(self.dir / "migan_512_places2.pt", map_location="cpu"))
        m.eval()
        self._migan = m

    def _load_lama(self):
        sys.meta_path.insert(0, _Stub())
        sys.path.insert(0, str(self.dir / "lama"))
        from saicinpainting.training.modules.ffc import FFCResNetGenerator  # the authors' code

        # the authors' checkpoint (pinned by SHA-256 in the fetch script) is a Lightning pickle: it needs full unpickling
        ck = self.torch.load(self.dir / "big-lama" / "models" / "best.ckpt", map_location="cpu", weights_only=False)
        sd = {k[len("generator.") :]: v for k, v in ck["state_dict"].items() if k.startswith("generator.")}
        g = FFCResNetGenerator(
            4, 3, ngf=64, n_downsampling=3, n_blocks=18, add_out_act="sigmoid",
            init_conv_kwargs=dict(ratio_gin=0, ratio_gout=0, enable_lfu=False),
            downsample_conv_kwargs=dict(ratio_gin=0, ratio_gout=0, enable_lfu=False),
            resnet_conv_kwargs=dict(ratio_gin=0.75, ratio_gout=0.75, enable_lfu=False),
        )
        g.load_state_dict(sd)
        g.eval()
        self._lama = g

    # -- running ------------------------------------------------------------------------------------------------
    def _run(self, which: str, crop8: np.ndarray, hole: np.ndarray) -> np.ndarray:
        torch = self.torch
        s = crop8.shape[0]
        img = Image.fromarray(crop8).resize((512, 512), Image.BICUBIC if s < 512 else Image.LANCZOS)
        m = np.asarray(Image.fromarray((hole * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST)) > 127
        a = np.asarray(img, dtype=np.float32) / 255.0
        with torch.inference_mode():
            if which == "migan":
                if self._migan is None:
                    self._load_migan()
                known = torch.from_numpy((~m).astype(np.float32))[None, None]
                x = torch.from_numpy(a * 2 - 1).permute(2, 0, 1)[None]
                inp = torch.cat([known - 0.5, x * known], dim=1)
                y = self._migan(inp)[0]
                out = (y * 0.5 + 0.5).clamp(0, 1)
            else:
                if self._lama is None:
                    self._load_lama()
                mk = torch.from_numpy(m.astype(np.float32))[None, None]
                x = torch.from_numpy(a).permute(2, 0, 1)[None]
                inp = torch.cat([x * (1 - mk), mk], dim=1)
                out = self._lama(inp)[0]
        out8 = (out.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
        return np.asarray(Image.fromarray(out8).resize((s, s), Image.BICUBIC))

    def guide_for(self, which: str, comp8: np.ndarray, hd: np.ndarray) -> tuple[tuple[int, int, int, int], np.ndarray, float]:
        """`(crop box, the model's picture at the crop's size as uint8, seconds)` for `which` in {"migan", "lama"}."""
        box = square_crop(hd)
        y0, y1, x0, x1 = box
        t = time.perf_counter()
        pic = self._run(which, comp8[y0:y1, x0:x1], hd[y0:y1, x0:x1])
        return box, pic, time.perf_counter() - t
