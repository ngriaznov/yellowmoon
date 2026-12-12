"""Loads the authors' Big-LaMa generator (github.com/advimman/lama, Apache-2.0) for the export and the oracle.

Python is for converting weights and writing test fixtures only (`AGENTS.md` rule 6): nothing here runs in the app or in `ym`.

The authors' repository is not a package. `load_generator` puts a checkout at the pinned commit on `sys.path` and builds
`saicinpainting.training.modules.ffc.FFCResNetGenerator` with the arguments of `configs/training/big-lama.yaml`
(`generator: kind: ffc_resnet, input_nc: 4, output_nc: 3, ngf: 64, n_downsampling: 3, n_blocks: 18, add_out_act: sigmoid`,
`init_conv_kwargs` and `downsample_conv_kwargs` with `ratio_gin: 0, ratio_gout: 0, enable_lfu: False`, `resnet_conv_kwargs` with
`ratio_gin: 0.75, ratio_gout: 0.75, enable_lfu: False`). The checkpoint is a PyTorch Lightning pickle: `torch.load` needs the
full unpickler, which is safe only because the file is pinned by SHA-256 (`export.fetch_checkpoint`), and it imports
`pytorch_lightning`, which the generator never uses; a stand-in module answers for it, and for `kornia` that
`spatial_transform.py` imports.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from pathlib import Path
from unittest import mock

#: github.com/advimman/lama at the commit the OR-02 bench used (the last commit of the default branch).
LAMA_COMMIT = "786f5936b27fb3dacd2b1ad799e4de968ea697e7"


class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Answers for packages the authors' modules import but the generator never uses."""

    ROOTS = ("pytorch_lightning", "kornia")

    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in self.ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        module = mock.MagicMock()
        module.__name__, module.__path__, module.__spec__ = spec.name, [], spec
        return module

    def exec_module(self, module):
        return None


def load_state(checkpoint: Path, upstream: Path) -> dict:
    """The generator's state dict (`generator.` prefix removed) of the authors' Lightning checkpoint, f32."""
    import torch

    _install(upstream)
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return {k[len("generator."):]: v for k, v in loaded["state_dict"].items() if k.startswith("generator.")}


def _install(upstream: Path) -> None:
    if not any(isinstance(finder, _Stub) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Stub())
    path = str(upstream)
    if path not in sys.path:
        sys.path.insert(0, path)


def load_generator(checkpoint: Path, upstream: Path):
    """The authors' `FFCResNetGenerator` with the checkpoint's weights, in `eval()` mode (BatchNorm uses its running statistics)."""
    _install(upstream)
    from saicinpainting.training.modules.ffc import FFCResNetGenerator  # the authors' code

    generator = FFCResNetGenerator(
        4, 3, ngf=64, n_downsampling=3, n_blocks=18, add_out_act="sigmoid",
        init_conv_kwargs=dict(ratio_gin=0, ratio_gout=0, enable_lfu=False),
        downsample_conv_kwargs=dict(ratio_gin=0, ratio_gout=0, enable_lfu=False),
        resnet_conv_kwargs=dict(ratio_gin=0.75, ratio_gout=0.75, enable_lfu=False),
    )
    generator.load_state_dict(load_state(checkpoint, upstream))  # strict: raises on any missing or extra tensor
    generator.eval()
    return generator
