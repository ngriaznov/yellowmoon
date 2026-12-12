"""Known-answer tests of the removal bench's pieces (OR-02). Run: python3 -m pytest tools/eval/removal"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rm_fill as F  # noqa: E402
from rm_common import LOGC4_STOP, hash_noise, logc4_decode, logc4_encode  # noqa: E402


def periodic(h=160, w=160, period=8):
    y, x = np.mgrid[0:h, 0:w]
    v = 0.3 + 0.1 * np.sin(2 * np.pi * x / period) + 0.1 * np.sin(2 * np.pi * y / (period * 1.5))
    return np.repeat(v[..., None], 3, axis=2)


def disc(shape, cy, cx, r):
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    return (y - cy) ** 2 + (x - cx) ** 2 <= r * r


def test_logc4_round_trip_and_grey():
    x = np.array([0.0, 0.001, 0.18, 1.0, 50.0])
    assert np.allclose(logc4_decode(logc4_encode(x)), x, rtol=1e-9, atol=1e-12)
    assert abs(float(logc4_encode(0.18)) - 0.2784) < 1e-3


def test_hash_noise_is_pure_and_unit_variance():
    ys, xs = np.mgrid[0:300, 0:300]
    a = hash_noise(7, ys, xs, 1)
    assert np.array_equal(a, hash_noise(7, ys, xs, 1))
    assert not np.array_equal(a, hash_noise(8, ys, xs, 1))
    assert abs(a.mean()) < 0.02 and abs(a.std() - 1.0) < 0.02


def test_mvc_weights_sum_to_one_and_reproduce_linear_functions():
    poly = np.array([[0.0, 0.0], [0.0, 10.0], [10.0, 10.0], [10.0, 0.0]])
    nodes = np.array([[5.0, 5.0], [2.0, 7.0], [9.0, 1.0]])
    lam = F.mvc_weights(poly, nodes)
    assert np.allclose(lam.sum(axis=1), 1.0) and (lam > 0).all()
    assert np.allclose(lam @ poly, nodes)  # linear precision


def test_tone_correction_removes_a_constant_mismatch():
    base = periodic(120, 220, period=8)
    shift = 0.5 * LOGC4_STOP
    pic = base.copy()
    pic[:, 80:] += shift  # the source region is half a stop brighter than the hole's surround
    H = disc(pic.shape[:2], 60, 40, 12)
    hole = F.make_hole(H, 220)
    work = pic.copy()
    work[hole.Hd] = 0.9  # junk under the mark
    off = np.zeros(H.shape, np.int32)
    fld = F.Field(off.copy(), off.copy() + 64)  # 64 = 8 periods: the same pattern, 0.5 stop brighter
    out, info = F.apply_field(work, hole, fld, seed=1, grain=False)
    assert np.abs(out[H] - base[H]).max() < 0.02 * shift  # the mismatch is removed
    assert info["rim_delta_max_stops"] == pytest.approx(0.5, abs=0.05)


def test_outside_the_filled_area_keeps_its_bits():
    img = periodic()
    H = disc(img.shape[:2], 80, 80, 10)
    hole = F.make_hole(H, 160)
    fld = F.heal_field(img, hole)
    out, _ = F.apply_field(img, hole, fld, seed=3)
    assert np.array_equal(out[~hole.Hd], img[~hole.Hd])
    assert hole.w[H].min() == 1.0 and hole.w[~hole.Hd].max() == 0.0


def test_rim_search_finds_the_texture_period():
    img = periodic(200, 200, period=8)
    H = disc(img.shape[:2], 100, 100, 12)
    hole = F.make_hole(H, 200)
    work = np.where(hole.Hd[..., None], 0.0, img)
    best = F.rim_search(work, hole.Hd, hole.Hd, R_h=60.0, b_r=3.0, n_down=2)[0]
    dy, dx = best[0], best[1]
    # the pattern has period 8 in x and 12 in y: an exact source differs by a multiple of both
    assert dx % 8 == 0 and dy % 12 == 0
    assert max(abs(dy), abs(dx)) >= 24  # and clear of the hole


def test_heal_is_deterministic():
    img = periodic(200, 200)
    H = disc(img.shape[:2], 100, 100, 9)
    hole = F.make_hole(H, 200)
    a = F.heal_field(img, hole)
    b = F.heal_field(img, hole)
    assert np.array_equal(a.oy, b.oy) and np.array_equal(a.ox, b.ox)


def test_completion_continues_a_periodic_texture_and_a_constant_field():
    img = periodic(128, 128, period=8)
    H = disc(img.shape[:2], 64, 64, 14)
    work = np.where(H[..., None], 0.9, img)
    fld = F.complete_field(work, H)
    sy, sx = np.nonzero(H)
    src = work[sy + fld.oy[sy, sx], sx + fld.ox[sy, sx]]
    assert not H[np.clip(sy + fld.oy[sy, sx], 0, 127), np.clip(sx + fld.ox[sy, sx], 0, 127)].any()  # only allowed sources
    assert np.abs(src - img[sy, sx]).mean() < 0.03
    flat = np.full((96, 96, 3), 0.4)
    Hc = disc((96, 96), 48, 48, 10)
    fc = F.complete_field(flat, Hc)
    sy, sx = np.nonzero(Hc)
    assert np.allclose(flat[sy + fc.oy[sy, sx], sx + fc.ox[sy, sx]], 0.4)


def test_completion_is_deterministic_and_uses_no_random_source():
    img = periodic(128, 128)
    H = disc(img.shape[:2], 64, 64, 12)
    a = F.complete_field(img, H)
    b = F.complete_field(img, H)
    assert np.array_equal(a.oy, b.oy) and np.array_equal(a.ox, b.ox)
    src = Path(F.__file__).read_text()
    assert "np.random" not in src and "default_rng" not in src and "random(" not in src


def test_guided_search_points_at_photo_pixels_not_guide_pixels():
    img = periodic(128, 128, period=8)
    H = disc(img.shape[:2], 64, 64, 14)
    guide = np.where(H[..., None], img + 0.02, img)  # a smooth-ish guide close to the truth
    work = np.where(H[..., None], 0.9, img)
    fld = F.complete_field(work, H, guide=guide)
    hole = F.make_hole(H, 128)
    out, _ = F.apply_field(work, hole, fld, seed=1, grain=False)
    assert np.abs(out[H] - img[H]).mean() < 0.03
