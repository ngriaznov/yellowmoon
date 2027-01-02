"""The tests of the check's own maths. ``python3 -m unittest discover -s tools/perspective``."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dng  # noqa: E402
import exif  # noqa: E402
import geometry as geo  # noqa: E402
import metrics  # noqa: E402
import sharpness  # noqa: E402


class ColorDifference(unittest.TestCase):
    def test_published_pairs(self):
        # Sharma, Wu and Dalal (2005), table 1
        pairs = [
            ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
            ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0),
            ((50, 2.5, 0), (73, 25, -18), 27.1492),
            ((50, 2.5, 0), (50, 3.1736, 0.5854), 1.0),
            ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
            ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
        ]
        for a, b, want in pairs:
            self.assertAlmostEqual(float(metrics.delta_e2000(np.array(a, float), np.array(b, float))), want, places=4)

    def test_white_is_l_100(self):
        np.testing.assert_allclose(metrics.lab(np.ones(3)), [100, 0, 0], atol=1e-3)


class Geometry(unittest.TestCase):
    def plan(self, w=1800, h=1200, f35=28, **kw):
        return geo.plan(geo.Settings(**kw), w, h, geo.focal_px(f35, w, h))

    def test_nothing_set_is_the_identity(self):
        np.testing.assert_allclose(self.plan().to_crop_canvas(), np.eye(3), atol=1e-9)

    def test_signs(self):
        def widths(p):
            q = p.outline()
            return q[1][0] - q[0][0], q[2][0] - q[3][0], q[2][1] - q[1][1], q[3][1] - q[0][1]

        top, bottom, _, _ = widths(self.plan(vertical=10))
        self.assertGreater(top, bottom)
        _, _, right, left = widths(self.plan(horizontal=10))
        self.assertGreater(right, left)
        narrow = self.plan(aspect=30).outline()
        self.assertLess(narrow[1][0] - narrow[0][0], narrow[3][1] - narrow[0][1])

    def test_amount_scales_the_angles(self):
        np.testing.assert_allclose(self.plan(vertical=20, amount=50).matrix, self.plan(vertical=10).matrix, atol=1e-12)

    def test_the_limits_scale_both_angles(self):
        p = self.plan(f35=24, vertical=30, horizontal=30, amount=120)
        self.assertLess(p.scale, 1)
        self.assertLessEqual(p.factor, geo.MAX_FACTOR + 1e-9)
        self.assertEqual(self.plan(vertical=5).scale, 1.0)

    def test_a_frame_inside_is_inside(self):
        p = self.plan(vertical=18, horizontal=-14)
        x, y, w, h = geo.inside_rect(p, size=0.999)
        to_photo = np.linalg.inv(p.to_crop_canvas())
        corners = [(x + i * w, y + j * h) for i in (0, 1) for j in (0, 1)]
        q = geo.apply(to_photo, np.array(corners) * [p.factor * 1800, p.factor * 1200])
        self.assertTrue((q > -1e-6).all() and (q <= [1800 + 1e-6, 1200 + 1e-6]).all())

    def test_where_the_kernel_switches(self):
        self.assertAlmostEqual(sharpness.switch_angle(16, 1800, 1200), 9.52, delta=0.02)
        self.assertIsNone(sharpness.switch_angle(85, 1800, 1200))

    def test_an_export_holds_whole_pixels(self):
        p = self.plan()
        self.assertEqual(p.window((0.2003, 0.2003, 0.6003, 0.6003)), (361, 240, 1081, 720))

    def test_lines_give_back_the_camera(self):
        width, height = 1800, 1200
        f = geo.focal_px(28, width, height)
        truth = (11.0, -7.0, 2.0)
        v, h, r = (math.radians(a) for a in truth)
        k = np.diag([f, f, 1.0])
        back = k @ (geo.rot_z(r) @ geo.rot_x(v) @ geo.rot_y(h)).T @ np.linalg.inv(k)
        world = [("vertical", (x, -300), (x, 300)) for x in (-400, 400)] + [("level", (-200, y), (200, y)) for y in (-250, 250)]
        lines = [(kind, *geo.apply(back, [a, b])) for kind, a, b in world]
        np.testing.assert_allclose(geo.solve_lines(lines, f), truth, atol=1e-3)


class Files(unittest.TestCase):
    def test_the_dng_holds_the_picture(self):
        picture = dng.textured_scene(64, 48)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.DNG"
            dng.write_dng(path, picture, orientation=6, f35=50)
            data = path.read_bytes()
        self.assertEqual(data[:4], b"II*\0")
        stored = np.frombuffer(data[-64 * 48 * 6 :], "<u2").reshape(48, 64, 3)
        np.testing.assert_allclose(stored / 65535, picture, atol=1e-4)
        tags = exif._tags(data)
        self.assertEqual(tags[exif.FOCAL_35], 50)

    def test_focal_length_order(self):
        self.assertEqual(exif.f35_of({exif.FOCAL_35: 24}), 24)
        sensor = {exif.FOCAL: 18.5, exif.RES_UNIT: 3, exif.PIXEL_X: 4896, exif.PIXEL_Y: 3264, exif.RES_X: 2075, exif.RES_Y: 2075}
        self.assertAlmostEqual(exif.f35_of(sensor), 28.2, delta=0.5)
        self.assertEqual(exif.f35_of({exif.FOCAL: 18.5}), 35.0)


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.picture = dng.textured_scene(400, 300)

    def test_the_identity_warp_with_one_sample_changes_nothing(self):
        out = metrics.warp(self.picture, np.eye(3), (400, 300), samples=1)
        np.testing.assert_allclose(out, self.picture, atol=1e-5)

    def test_a_known_shift_is_found(self):
        grey = self.picture.mean(axis=2)
        fy, fx = np.meshgrid(np.fft.fftfreq(300), np.fft.fftfreq(400), indexing="ij")
        moved = np.fft.ifft2(np.fft.fft2(grey) * np.exp(-2j * np.pi * (fx * 0.3 - fy * 0.2))).real
        d = metrics.patch_shift(grey, moved, 150, 100, 96)
        np.testing.assert_allclose(d, (0.3, -0.2), atol=0.02)

    def test_a_known_line_angle_is_found(self):
        tilt = math.tan(math.radians(0.1))
        line = ((200.0, 10.0), (200.0 + 280 * tilt, 290.0))
        grey = dng.line_scene(400, 300, [line])[..., 0]
        angle, off = metrics.line_angle(grey, *line)
        self.assertAlmostEqual(angle, 0.1, delta=0.005)
        self.assertLess(off, 0.05)

    def test_a_segment_is_clipped_to_the_picture(self):
        a, b = metrics.clip_segment((-50, 100), (500, 100), 400, 300)
        np.testing.assert_allclose([a, b], [(15, 100), (385, 100)])
        self.assertIsNone(metrics.clip_segment((-50, -10), (500, -10), 400, 300))


if __name__ == "__main__":
    unittest.main()
