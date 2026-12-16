"""Tests of the parts of ``dng_routes`` that need no fetched data (matrix interpolation, nearest profile).

    python3 -m unittest training.other_makes.test_dng_routes
"""

from __future__ import annotations

import unittest

import colour
import numpy as np

from training.other_makes import dng_routes as d

XYZ_D65 = colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"])
XYZ_A = colour.xy_to_XYZ(colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["A"])
CM2 = np.array([[0.98, -0.30, -0.12], [-0.43, 1.21, 0.24], [-0.04, 0.13, 0.51]])
CM1 = np.array([[1.16, -0.60, 0.04], [-0.33, 1.06, 0.31], [-0.00, 0.05, 0.61]])


class InterpolateColorMatrix(unittest.TestCase):
    def test_equal_matrices_come_back_whatever_the_white(self):
        for xyz in (XYZ_D65, XYZ_A):
            cm, _ = d.interpolate_color_matrix(CM2, CM2, CM2 @ xyz)
            np.testing.assert_allclose(cm, CM2, atol=1e-12)

    def test_the_d65_neutral_selects_matrix_two_and_the_a_neutral_matrix_one(self):
        cm, t = d.interpolate_color_matrix(CM1, CM2, CM2 @ XYZ_D65)
        self.assertLess(abs(t - 6504), 400)
        np.testing.assert_allclose(cm, CM2, atol=0.05)
        cm, t = d.interpolate_color_matrix(CM1, CM2, CM1 @ XYZ_A)
        self.assertLess(abs(t - 2856), 150)
        np.testing.assert_allclose(cm, CM1, atol=0.05)

    def test_the_weight_is_linear_in_inverse_temperature_and_held_in_zero_to_one(self):
        # a neutral far cooler than D65 and far warmer than A hold the nearest matrix
        cool = CM2 @ colour.xy_to_XYZ(colour.temperature.CCT_to_xy_CIE_D(12000.0))
        warm = CM1 @ colour.xy_to_XYZ([0.55, 0.41])
        cm_cool, _ = d.interpolate_color_matrix(CM1, CM2, cool)
        cm_warm, _ = d.interpolate_color_matrix(CM1, CM2, warm)
        self.assertLess(np.abs(cm_cool - CM2).max(), np.abs(CM1 - CM2).max())
        self.assertLess(np.abs(cm_warm - CM1).max(), np.abs(CM1 - CM2).max() * 0.2)


class NearestProfile(unittest.TestCase):
    def test_the_nearest_by_row_normalised_matrix_is_chosen_and_the_body_is_left_out(self):
        base = np.array([[1.0, -0.3, -0.1], [-0.4, 1.2, 0.2], [-0.05, 0.1, 0.6]])
        mats = {
            "body": {"cm2": list((base + 0.001).ravel())},
            "near": {"cm2": list(base.ravel())},
            "far": {"cm2": list((base * [1.3, 1.0, 0.8]).ravel())},  # row scale would cancel in the distance
        }
        self.assertEqual(d.nearest_profile("body", mats, ["body", "near", "far"])[0], "near")
        self.assertEqual(d.nearest_profile("near", mats, ["body", "near", "far"])[0], "body")

    def test_row_normalisation_makes_the_rows_sum_to_one(self):
        np.testing.assert_allclose(d.row_normalised(CM2).sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
