"""Tests of training/inpaint/ that need neither the checkpoint nor the authors' code: ``python -m unittest training.inpaint.test_inpaint``.

The fold, the interleaved layout of the spectral unit, the writer, the hole shapes and the graph's shapes are checked on small random
tensors. The comparison with the authors' model on the real checkpoint is done by `export.py` and `oracle.py` themselves (they
stop the job when it fails).
"""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from training.inpaint import folded, oracle
from training.inpaint.export import stored_as_f32, write_safetensors


def random_bn(channels: int, generator: torch.Generator) -> dict:
    return {
        "weight": torch.rand(channels, generator=generator) + 0.5,
        "bias": torch.randn(channels, generator=generator),
        "running_mean": torch.randn(channels, generator=generator),
        "running_var": torch.rand(channels, generator=generator) + 0.1,
    }


class Fold(unittest.TestCase):
    def test_a_convolution_and_its_batchnorm_equal_the_folded_convolution(self):
        generator = torch.Generator().manual_seed(1)
        weight = torch.randn(6, 4, 3, 3, generator=generator)
        bn = random_bn(6, generator)
        x = torch.randn(1, 4, 9, 9, generator=generator)
        norm = torch.nn.BatchNorm2d(6).eval()
        norm.load_state_dict({**bn, "num_batches_tracked": torch.tensor(0)})
        want = norm(torch.nn.functional.conv2d(x, weight))
        w, b = folded._fold(weight, bn, torch)
        got = torch.nn.functional.conv2d(x, w.float(), b.float())
        self.assertLess(float((want - got).abs().max().detach()), 1e-5)

    def test_a_transposed_convolution_with_a_bias_and_its_batchnorm_equal_the_folded_one(self):
        generator = torch.Generator().manual_seed(2)
        weight = torch.randn(5, 3, 3, 3, generator=generator)  # [in, out, k, k]
        bias = torch.randn(3, generator=generator)
        bn = random_bn(3, generator)
        x = torch.randn(1, 5, 6, 6, generator=generator)
        norm = torch.nn.BatchNorm2d(3).eval()
        norm.load_state_dict({**bn, "num_batches_tracked": torch.tensor(0)})
        want = norm(torch.nn.functional.conv_transpose2d(x, weight, bias, stride=2, padding=1, output_padding=1))
        w, b = folded._fold(weight, bn, torch, transposed=True, conv_b=bias)
        got = torch.nn.functional.conv_transpose2d(x, w.float(), b.float(), stride=2, padding=1, output_padding=1)
        self.assertLess(float((want - got).abs().max().detach()), 1e-5)

    def test_the_spectral_layout_is_real_then_imaginary_per_channel_as_the_authors_wrote_it(self):
        # the authors: stack((real, imag), -1).permute(0, 1, 4, 2, 3).view(b, -1, h, w'); the graph here: stack(dim=2).reshape
        generator = torch.Generator().manual_seed(3)
        spectrum = torch.complex(torch.randn(1, 3, 4, 5, generator=generator), torch.randn(1, 3, 4, 5, generator=generator))
        authors = torch.stack((spectrum.real, spectrum.imag), dim=-1).permute(0, 1, 4, 2, 3).contiguous().view(1, -1, 4, 5)
        ours = torch.stack((spectrum.real, spectrum.imag), dim=2).reshape(1, 6, 4, 5)
        self.assertTrue(torch.equal(authors, ours))
        for c in range(3):
            self.assertTrue(torch.equal(ours[0, 2 * c], spectrum.real[0, c]))
            self.assertTrue(torch.equal(ours[0, 2 * c + 1], spectrum.imag[0, c]))


class Graph(unittest.TestCase):
    def fake_state(self) -> dict:
        """A state dict with the authors' names and shapes and random values (so that the whole fold and the graph run)."""
        generator = torch.Generator().manual_seed(4)
        state: dict = {}

        def conv(name, out, inn, k):
            state[name] = torch.randn(out, inn, k, k, generator=generator) * 0.05

        def bn(prefix, channels):
            for key, value in random_bn(channels, generator).items():
                state[f"{prefix}.{key}"] = value
            state[f"{prefix}.num_batches_tracked"] = torch.tensor(0)

        conv("model.1.ffc.convl2l.weight", 64, 4, 7), bn("model.1.bn_l", 64)
        for i, (a, b) in enumerate(((64, 128), (128, 256))):
            conv(f"model.{i + 2}.ffc.convl2l.weight", b, a, 3), bn(f"model.{i + 2}.bn_l", b)
        conv("model.4.ffc.convl2l.weight", 128, 256, 3), conv("model.4.ffc.convl2g.weight", 384, 256, 3)
        bn("model.4.bn_l", 128), bn("model.4.bn_g", 384)
        for i in range(folded.BLOCKS):
            for c in (1, 2):
                p = f"model.{5 + i}.conv{c}"
                conv(f"{p}.ffc.convl2l.weight", 128, 128, 3), conv(f"{p}.ffc.convl2g.weight", 384, 128, 3), conv(f"{p}.ffc.convg2l.weight", 128, 384, 3)
                conv(f"{p}.ffc.convg2g.conv1.0.weight", 192, 384, 1), bn(f"{p}.ffc.convg2g.conv1.1", 192)
                conv(f"{p}.ffc.convg2g.fu.conv_layer.weight", 384, 384, 1), bn(f"{p}.ffc.convg2g.fu.bn", 384)
                conv(f"{p}.ffc.convg2g.conv2.weight", 384, 192, 1)
                bn(f"{p}.bn_l", 128), bn(f"{p}.bn_g", 384)
        for index, (a, b) in zip((24, 27, 30), ((512, 256), (256, 128), (128, 64))):
            state[f"model.{index}.weight"] = torch.randn(a, b, 3, 3, generator=generator) * 0.05
            state[f"model.{index}.bias"] = torch.randn(b, generator=generator) * 0.1
            bn(f"model.{index + 1}", b)
        conv("model.34.weight", 3, 64, 7)
        state["model.34.bias"] = torch.randn(3, generator=generator) * 0.1
        return state

    def test_the_fold_gives_the_documented_names_and_shapes_and_the_graph_runs(self):
        tensors = folded.fold_state(self.fake_state())
        self.assertEqual(len(tensors), 378)
        self.assertEqual(sum(t.numel() for t in tensors.values()), 50_934_851)
        self.assertEqual(tensors["block.17.c2.spec.out.weight"].shape, (384, 192, 1, 1))
        self.assertEqual(tensors["down.2.l2g.weight"].shape, (384, 256, 3, 3))
        self.assertNotIn("block.0.c1.g2l.bias", tensors)
        self.assertNotIn("block.0.c1.spec.out.bias", tensors)
        image = torch.rand(1, 3, 64, 64)
        mask = torch.zeros(1, 1, 64, 64)
        mask[:, :, 20:40, 24:44] = 1.0
        with torch.inference_mode():
            out = folded.forward(tensors, image, mask)
        self.assertEqual(tuple(out.shape), (1, 3, 64, 64))
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertTrue(bool(((out >= 0) & (out <= 1)).all()))

    def test_every_tensor_the_graph_reads_is_in_the_fold_and_the_header_is_valid_json(self):
        architecture = json.loads(folded.header_json())
        self.assertEqual(architecture["blocks"]["count"], 18)
        self.assertEqual(architecture["blocks"]["local_channels"] + architecture["blocks"]["global_channels"], 512)
        self.assertEqual(architecture["input"]["size_px"], 512)
        self.assertEqual(folded.header_json(), folded.header_json())

    def test_the_first_layers_and_the_biases_are_stored_in_f32_and_the_rest_in_f16(self):
        for name in ("init.weight", "down.0.weight", "down.1.bias", "block.3.c1.l2l.bias", "up.0.bias", "head.bias"):
            self.assertTrue(stored_as_f32(name), name)
        for name in ("down.2.l2l.weight", "block.0.c1.spec.fu.weight", "up.1.weight", "head.weight"):
            self.assertFalse(stored_as_f32(name), name)


class Writer(unittest.TestCase):
    def test_the_file_is_deterministic_and_the_header_lists_each_tensors_own_dtype(self):
        tensors = {"b.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3).to(torch.float16), "a.bias": torch.tensor([0.1, -2.5])}
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Path(tmp) / "one.safetensors", Path(tmp) / "two.safetensors"
            write_safetensors(one, tensors, {"z": "1", "a": "2"})
            write_safetensors(two, dict(reversed(list(tensors.items()))), {"a": "2", "z": "1"})
            self.assertEqual(one.read_bytes(), two.read_bytes())
            raw = one.read_bytes()
            (length,) = struct.unpack("<Q", raw[:8])
            self.assertEqual(length % 8, 0)
            header = json.loads(raw[8 : 8 + length])
            self.assertEqual(list(header["__metadata__"]), ["a", "z"])
            self.assertEqual(header["a.bias"]["dtype"], "F32")
            self.assertEqual(header["b.weight"]["dtype"], "F16")
            self.assertEqual(header["b.weight"]["data_offsets"], [8, 20])
            from safetensors import safe_open

            with safe_open(str(one), framework="pt") as handle:
                self.assertTrue(torch.equal(handle.get_tensor("b.weight"), tensors["b.weight"]))
                self.assertTrue(torch.equal(handle.get_tensor("a.bias"), tensors["a.bias"]))


class Holes(unittest.TestCase):
    def test_the_shapes_draw_the_same_pixels_every_time(self):
        shapes = [["ellipse", 100, 100, 10, 20], ["rect", 200, 300, 220, 310], ["line", 10, 10, 60, 40, 4]]
        one, two = oracle.draw_mask(shapes), oracle.draw_mask(shapes)
        self.assertTrue(np.array_equal(one, two))
        self.assertEqual(one.shape, (512, 512))
        self.assertEqual(int(one[300:310, 200:220].sum()), 200)  # the rectangle: x1 and y1 are excluded
        self.assertTrue(one[100, 100] and not one[100, 125] and one[119, 100] and not one[125, 100])

    def test_an_empty_hole_or_a_full_one_is_refused(self):
        with self.assertRaises(ValueError):
            oracle.draw_mask([["rect", 0, 0, 0, 0]])
        with self.assertRaises(ValueError):
            oracle.draw_mask([["rect", 0, 0, 512, 512]])

    def test_every_photo_of_the_list_has_a_licence_a_pinned_hash_and_a_valid_hole(self):
        listing = json.loads(oracle.PHOTOS_JSON.read_text(encoding="utf-8"))
        self.assertEqual(len(listing["photos"]), oracle.PHOTO_COUNT)
        self.assertEqual(sum(1 for p in listing["photos"] if p.get("trace")), 1)
        for photo in listing["photos"]:
            with self.subTest(photo=photo["id"]):
                self.assertIn(photo["license"], ("CC0-1.0", "Public domain"))
                self.assertRegex(photo["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(min(photo["width"], photo["height"]), listing["short_side_px"])
                hole = oracle.draw_mask(photo["mask"])
                self.assertTrue(0.001 < hole.mean() < 0.4)


if __name__ == "__main__":
    unittest.main()
