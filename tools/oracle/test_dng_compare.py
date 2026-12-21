"""Tests of the floating-point half of ``dng_compare.py`` (G1 for floats, DN-13b).

They write small float TIFFs with tifffile (photometric CFA, the way a DNG's raw IFD is marked) and a dump the way
``dng_dump --out`` writes it, then run ``compare_float``. They need numpy, rawpy, tifffile and imagecodecs and skip when
one is missing; they need no public file, so CI can run them: ``python3 -I -m unittest discover -s tools/oracle``.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

try:
    import imagecodecs  # noqa: F401
    import numpy as np
    import rawpy  # noqa: F401
    import tifffile

    HAVE = True
except ImportError:  # pragma: no cover
    HAVE = False

HERE = Path(__file__).resolve().parent
if HAVE:
    spec = importlib.util.spec_from_file_location("dng_compare", HERE / "dng_compare.py")
    dng_compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dng_compare)

W, H = 16, 12
CROP = [2, 2, 12, 8]


def samples():
    rng = np.random.default_rng(7)
    return (rng.random((H, W)) * 60000 + 2047).astype(np.float32)


def write_case(tmp: Path, ours: np.ndarray, **tiff_args) -> Path:
    path = tmp / "float.dng"
    tifffile.imwrite(path, samples(), photometric=tifffile.PHOTOMETRIC.CFA, **tiff_args)
    ours.astype("<f4").tofile(tmp / "float.f32")
    (tmp / "float.json").write_text(json.dumps({"width": W, "height": H, "spp": 1, "crop": CROP}))
    return path


@unittest.skipUnless(HAVE, "needs numpy, rawpy, tifffile and imagecodecs")
class FloatG1(unittest.TestCase):
    def run_case(self, ours, **tiff_args):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_case(Path(tmp), ours, **tiff_args)
            meta = json.loads((Path(tmp) / "float.json").read_text())
            return dng_compare.compare_float(Path(tmp), path, meta)

    def test_identical_samples_have_no_difference(self):
        self.assertEqual(self.run_case(samples())["diff"], 0)

    def test_the_floating_point_predictor_is_read(self):
        self.assertEqual(self.run_case(samples(), compression="zlib", predictor=3)["diff"], 0)

    def test_one_bit_inside_the_crop_is_a_difference(self):
        ours = samples()
        ours.view(np.uint32)[5, 5] ^= 1
        result = self.run_case(ours)
        self.assertEqual((result["diff"], result["margin"]), (1, 0))

    def test_one_bit_in_the_margin_is_counted_apart(self):
        ours = samples()
        ours.view(np.uint32)[0, 0] ^= 1
        result = self.run_case(ours)
        self.assertEqual((result["diff"], result["margin"]), (0, 1))

    def test_a_value_that_prints_the_same_but_differs_in_the_last_bit_is_found(self):
        ours = samples()
        ours[6, 6] = np.nextafter(ours[6, 6], np.float32(np.inf))
        self.assertEqual(self.run_case(ours)["diff"], 1)

    def test_samples_stored_in_the_other_byte_order_are_read_in_it(self):
        """A darktable 3.x HDR merge (DN-15): the header says one order and the floats are in the other. The exact reader's samples
        are swapped by the plain test, so ours (the true values) have no difference; LibRaw's reading is listed, not counted."""
        true = (np.random.default_rng(3).random((H, W)) * 0.9 + 0.05).astype(np.float32)
        stored = true.view(np.uint32).byteswap().view(np.float32)  # the file's bytes are the true values the other way round
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "float.dng"
            tifffile.imwrite(path, stored, photometric=tifffile.PHOTOMETRIC.CFA)
            true.astype("<f4").tofile(Path(tmp) / "float.f32")
            (Path(tmp) / "float.json").write_text(json.dumps({"width": W, "height": H, "spp": 1, "crop": CROP}))
            meta = json.loads((Path(tmp) / "float.json").read_text())
            result = dng_compare.compare_float(Path(tmp), path, meta)
        self.assertEqual(result["diff"], 0, result["notes"])
        self.assertTrue(any("other byte order" in n for n in result["notes"]), result["notes"])

    def test_plausible_samples_are_not_swapped(self):
        """A file whose header order is plausible keeps it: the swap is only for a file that is not."""
        ours = samples()
        ours[4, 4] += 1.0  # a real difference must not be hidden by a swap attempt
        self.assertEqual(self.run_case(ours)["diff"], 1)


if __name__ == "__main__":
    unittest.main()
