"""Tests of the parts of training/normal that need no torch, no network and no checkpoint (``python -m unittest training.normal.test_normal``)."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.normal import export, oracle


class ExpectedTensors(unittest.TestCase):
    def test_the_list_has_the_counts_of_the_checkpoint(self):
        shapes = export.expected_tensors()
        self.assertEqual(len(shapes), export.EXPECTED_TENSORS)
        self.assertEqual(export.parameter_count(shapes), export.EXPECTED_PARAMETERS)

    def test_the_patch_is_14_the_position_grid_37_and_there_are_no_registers(self):
        shapes = export.expected_tensors()
        self.assertEqual(shapes["encoder.backbone.patch_embed.proj.weight"], (384, 3, 14, 14))
        self.assertEqual(shapes["encoder.backbone.pos_embed"], (1, 37 * 37 + 1, 384))
        self.assertFalse([name for name in shapes if "register" in name])

    def test_every_block_has_the_same_tensors(self):
        shapes = export.expected_tensors()
        per_block = {name.split(".", 4)[4] for name in shapes if name.startswith("encoder.backbone.blocks.0.")}
        for n in range(1, export.LAYERS):
            self.assertEqual({name.split(".", 4)[4] for name in shapes if name.startswith(f"encoder.backbone.blocks.{n}.")}, per_block)
        self.assertEqual(len(per_block), 14)

    def test_the_three_heads_have_the_same_layout_and_the_neck_has_no_output_block(self):
        shapes = export.expected_tensors()
        heads = [{name.split(".", 1)[1] for name in shapes if name.startswith(h + ".")} for h in export.HEADS_OUT]
        self.assertEqual(heads[0].__len__(), heads[1].__len__())
        for other in heads[1:]:
            self.assertEqual({n for n in other if "output_blocks" not in n}, {n for n in heads[0] if "output_blocks" not in n})
        self.assertFalse([name for name in shapes if name.startswith("neck.output_blocks")])
        self.assertEqual(shapes["normal_head.output_blocks.4.weight"], (3, 32, 1, 1))
        self.assertEqual(shapes["mask_head.output_blocks.4.weight"], (1, 32, 1, 1))
        self.assertEqual(shapes["neck.input_blocks.0.weight"], (384, 386, 1, 1))

    def test_the_config_matches_the_levels_the_shapes_are_built_from(self):
        config = export.EXPECTED_CONFIG
        self.assertEqual(tuple(config["neck"]["dim_res_blocks"]), export.LEVEL_CHANNELS)
        self.assertEqual(tuple(config["neck"]["num_res_blocks"]), export.LEVEL_RES_BLOCKS)
        self.assertEqual(tuple(config["encoder"]["intermediate_layers"]), export.TAPS)
        for head, out in export.HEADS_OUT.items():
            self.assertEqual(config[head]["dim_out"][-1], out)


class WriteSafetensors(unittest.TestCase):
    def tensors(self):
        rng = np.random.default_rng(3)
        return {
            "b.weight": rng.normal(size=(3, 4)).astype(np.float32),
            "a.bias": rng.normal(size=(5,)).astype(np.float32),
            "c.scalar": np.array([0.5], np.float32),
        }

    def test_the_file_is_byte_identical_on_every_run_and_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Path(tmp) / "one", Path(tmp) / "two"
            meta = {"z": "1", "a": "2", "format": export.FORMAT}
            export.write_safetensors(one, self.tensors(), meta)
            export.write_safetensors(two, self.tensors(), dict(reversed(list(meta.items()))))
            self.assertEqual(one.read_bytes(), two.read_bytes())
            raw = one.read_bytes()
            (length,) = struct.unpack("<Q", raw[:8])
            self.assertEqual(length % 8, 0)
            header = json.loads(raw[8 : 8 + length])
            self.assertEqual(list(header["__metadata__"]), ["a", "format", "z"])
            self.assertEqual(sorted(k for k in header if k != "__metadata__"), ["a.bias", "b.weight", "c.scalar"])
            self.assertEqual(header["b.weight"]["dtype"], "F16")
            from safetensors.numpy import load_file

            back = load_file(str(one))
            for name, value in self.tensors().items():
                np.testing.assert_array_equal(back[name], value.astype(np.float16))


class Pins(unittest.TestCase):
    def test_the_pins_are_what_the_card_and_the_workflow_say(self):
        self.assertRegex(export.REVISION, r"^[0-9a-f]{40}$")
        self.assertRegex(export.UPSTREAM_COMMIT, r"^[0-9a-f]{40}$")
        self.assertRegex(export.UTILS3D_COMMIT, r"^[0-9a-f]{40}$")
        self.assertRegex(export.CKPT_SHA256, r"^[0-9a-f]{64}$")
        workflow = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "models.yml").read_text()
        self.assertIn(export.REVISION, workflow)
        self.assertIn(export.UPSTREAM_COMMIT, workflow)
        self.assertIn(export.UTILS3D_COMMIT, (Path(__file__).parent / "requirements.txt").read_text())

    def test_the_committed_sums_name_the_output_file(self):
        sums = (Path(__file__).resolve().parents[2] / "data" / "models" / "normal" / "SHA256SUMS").read_text().split()
        self.assertEqual(sums[1], export.OUT_NAME)
        self.assertRegex(sums[0], r"^[0-9a-f]{64}$")


class Oracle(unittest.TestCase):
    def test_the_photo_list_has_twenty_pinned_cc0_photos(self):
        listing = json.loads((Path(oracle.__file__).parent / "oracle_photos.json").read_text())["photos"]
        self.assertEqual(len(listing), oracle.PHOTO_COUNT)
        self.assertEqual(len({p["id"] for p in listing}), oracle.PHOTO_COUNT)
        for photo in listing:
            self.assertRegex(photo["sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(photo["license"], "CC0-1.0")
        self.assertEqual(sum(1 for p in listing if p.get("intermediates")), 3)

    def test_the_token_grid_follows_the_authors_rule(self):
        # forward(): base_h, base_w = round(sqrt(n / aspect)), round(sqrt(n * aspect)); a square picture of 3600 tokens is 60 x 60
        self.assertEqual(oracle.base_grid(512, 512, 3600), (60, 60))
        self.assertEqual(oracle.base_grid(768, 512, 1200), (28, 42))
        self.assertEqual(oracle.base_grid(512, 768, 1200), (42, 28))


if __name__ == "__main__":
    unittest.main()
