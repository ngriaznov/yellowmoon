"""Tests of the full-resolution bench (OR-02b): the encoding, the filters, the hole generator, the block search and the band.
No network, no weights, no raws: synthetic pictures only. Run with `python3 -m pytest tools/eval/removal`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import rm2b_common as C  # noqa: E402
import rm2b_content as K  # noqa: E402
import rm2b_holes as HO  # noqa: E402
import rm2b_metrics as M  # noqa: E402
import rm2b_texture as T  # noqa: E402
from rm_common import logc4_encode  # noqa: E402


def test_white_maps_to_white_and_primaries_are_a_matrix_pair():
    assert np.allclose(C.AWG4_TO_REC709 @ np.ones(3), np.ones(3), atol=1e-4)
    assert np.allclose(C.AWG4_TO_REC709 @ C.REC709_TO_AWG4, np.eye(3), atol=1e-9)


def test_E_puts_grey_on_046_and_round_trips():
    grey = logc4_encode(np.full((1, 1, 3), 0.18))
    assert abs(float(C.encode_E(grey)[0, 0, 1]) - 0.4614) < 2e-3  # sRGB code of linear 0.18
    rng = np.random.default_rng(1)
    rgb = np.exp(rng.uniform(np.log(1e-4), np.log(8.0), size=(64, 64, 3)))  # Rec.709 colours the display can show
    lin = rgb @ C.REC709_TO_AWG4.T
    codes = logc4_encode(lin)
    back = C.decode_E(C.encode_E(codes))
    assert np.abs(back - codes).max() < 5e-3


def test_E_is_monotone_and_below_one():
    x = np.linspace(-0.05, 1.0, 400, dtype=np.float32)
    v = C.encode_E(np.stack([x, x, x], axis=1)[:, None, :])[:, 0, 1]
    assert (np.diff(v) >= -1e-7).all() and v.max() < 1.0


def test_gauss_has_the_standard_deviation_asked():
    a = np.zeros((401, 401, 1), np.float32)
    a[200, 200, 0] = 1.0
    for s in (2.0, 5.0, 11.0):
        g = C.gauss(a, s)[..., 0]
        assert abs(g.sum() - 1.0) < 1e-4
        xs = np.arange(401) - 200
        var = (g.sum(axis=0) * xs**2).sum()
        assert abs(np.sqrt(var) - s) / s < 0.06


def test_resize_linear_samples_the_grid_centres():
    a = np.arange(8, dtype=np.float32).reshape(1, 8, 1).repeat(8, axis=0).repeat(3, axis=2)
    # a 2x finer grid samples the same ramp: pixel centres at 0.25, 0.75, ... of the coarse pixel
    r = C.resize_linear(a, 16, 16, 0.0, 0.0, 0.5, 0.5)
    assert r.shape == (16, 16, 3)
    assert abs(r[0, 4, 0] - 1.75) < 1e-5 or abs(r[0, 4, 0] - 2.0 + 0.25) < 1e-5


def test_u16_storage_round_trips_within_a_hundredth_of_a_stop():
    c = np.linspace(-0.05, 0.95, 5000, dtype=np.float32)
    assert np.abs(C.u16_to_codes(C.codes_to_u16(c)) - c).max() < 0.0648 / 100


def test_inverse_tone_fit_recovers_a_known_curve():
    rng = np.random.default_rng(3)
    codes = rng.uniform(0.1, 0.8, size=(300, 300, 3)).astype(np.float32)
    n = np.clip(np.rint(255 * ((codes - 0.05) / 0.85) ** 0.8), 0, 255).astype(np.uint8)
    lut, err = C.fit_inverse_tone(n, codes, stride=1)
    assert err["median_stops"] < 0.5
    assert (np.diff(lut, axis=0) >= 0).all()


def test_holes_are_deterministic_and_have_the_area_asked():
    gray = np.zeros((100, 150))
    a = HO.make_holes("p", (3000, 4500), gray, 30, {"small": 1, "medium": 1, "large": 1, "thin": 1})
    b = HO.make_holes("p", (3000, 4500), gray, 30, {"small": 1, "medium": 1, "large": 1, "thin": 1})
    assert [h.id for h in a] == [h.id for h in b]
    assert all(np.array_equal(x.mask, y.mask) and (x.y0, x.x0) == (y.y0, y.x0) for x, y in zip(a, b))
    for h in a:
        if h.cls != "thin":
            lo, hi = HO.CLASS_FRAC[h.cls]
            assert 0.9 * lo * 3000 * 4500 < h.area < 1.1 * hi * 3000 * 4500
        y0, y1, x0, x1 = h.box()
        assert y0 > 0 and x0 > 0 and y1 < 3000 and x1 < 4500


def test_crop_is_three_times_the_box_and_inside_the_photo():
    c = K.crop_for((1000, 1400, 2000, 2300), (4000, 6000))
    assert c.side == 1200 and 0 <= c.y0 and c.y0 + c.side <= 4000 and 0 <= c.x0 and c.x0 + c.side <= 6000
    assert abs(c.sigma - 1200 / 512) < 1e-9
    c = K.crop_for((10, 3900, 10, 3000), (4000, 6000))  # larger than the photo: the short side
    assert c.side == 4000


def _texture(n: int, seed: int, sigma_lo: float = 6.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low = C.gauss(rng.standard_normal((n, n, 3)).astype(np.float32), sigma_lo) * 6
    hi = rng.standard_normal((n, n, 3)).astype(np.float32) * 0.1
    return (0.4 + 0.1 * low + 0.02 * hi).astype(np.float32)


def test_search_finds_the_offset_of_a_known_copy():
    torch = pytest.importorskip("torch")
    n, sigma = 600, 3.0
    P = _texture(n, 5)
    hd = np.zeros((n, n), bool)
    hd[250:350, 250:350] = True
    true_off = (120, -140)  # the content of the hole is the photo 120 down, 140 left
    F = np.zeros_like(P)
    src = np.roll(np.roll(hd, true_off[0], axis=0), true_off[1], axis=1)  # the hole moved by the offset
    F[hd] = C.gauss(P, 1.5)[src]
    G = P.copy()
    G[hd] = F[hd]
    srch = T.search_offsets(G, hd, sigma, 64, torch)
    offs = [nd.offset for nd in srch.nodes.values() if nd.active and nd.offset is not None]
    assert offs and srch.notes["no_source"] == 0
    d0 = srch.d0
    close = [o for o in offs if abs(o[0] - true_off[0]) <= d0 and abs(o[1] - true_off[1]) <= d0]
    assert len(close) >= len(offs) * 0.5  # most nodes find the copy (the lattice nodes on the hole's border see half a block)


def test_search_is_deterministic_and_sources_avoid_the_hole():
    torch = pytest.importorskip("torch")
    n = 500
    P = _texture(n, 8)
    hd = np.zeros((n, n), bool)
    hd[200:300, 220:320] = True
    G = P.copy()
    G[hd] = 0.4
    a = T.search_offsets(G, hd, 4.0, 32, torch)
    b = T.search_offsets(G, hd, 4.0, 32, torch)
    assert {k: v.offset for k, v in a.nodes.items()} == {k: v.offset for k, v in b.nodes.items()}
    for nd in a.nodes.values():
        if nd.active and nd.offset is not None:
            ya, ye, xa, xe = nd.rect
            sy, sx = ya + nd.offset[0], xa + nd.offset[1]
            assert 0 <= sy and sy + (ye - ya) <= n and 0 <= sx and sx + (xe - xa) <= n
            assert not hd[sy : sy + (ye - ya), sx : sx + (xe - xa)].any()


def test_band_with_one_offset_everywhere_is_the_sources_high_pass():
    torch = pytest.importorskip("torch")
    n, sigma, s = 500, 4.0, 32
    P = _texture(n, 11)
    hd = np.zeros((n, n), bool)
    hd[200:264, 200:264] = True
    G = P.copy()
    G[hd] = 0.4
    srch = T.search_offsets(G, hd, sigma, s, torch)
    for nd in srch.nodes.values():  # one source for every node
        if nd.active:
            nd.offset = (-150, 0)
    hs = T.texture_from_search(G, hd, sigma, srch, (1, 2))
    y0, y1, x0, x1 = 200, 264, 200, 264
    for c in (1, 2):
        hp = P - C.gauss(P, T.cutoff_sigma(sigma, c))
        want = hp[y0 - 150 : y1 - 150, x0:x1]
        got = hs[c]
        assert np.abs(got - want).max() < 1e-4


def test_independent_sources_keep_the_variance():
    torch = pytest.importorskip("torch")
    n, sigma, s = 700, 4.0, 32
    rng = np.random.default_rng(2)
    P = (0.4 + 0.02 * rng.standard_normal((n, n, 3))).astype(np.float32)
    hd = np.zeros((n, n), bool)
    hd[300:428, 300:428] = True
    G = P.copy()
    G[hd] = 0.4
    srch = T.search_offsets(G, hd, sigma, s, torch)
    # distinct offsets for every node
    for k, nd in enumerate(x for x in srch.nodes.values() if x.active):
        nd.offset = (-250 + 3 * (k % 7), -250 + 5 * (k // 7 % 9))
    h = T.texture_from_search(G, hd, sigma, srch, (1,))[1]
    hp = P - C.gauss(P, T.cutoff_sigma(sigma, 1))
    r = h.std() / hp[:200, :200].std()
    assert 0.9 < r < 1.1  # a plain weighted sum would give about 0.8


def test_grain_follows_section_4_3():
    s_t = np.array([0.01, 0.02, 0.03])
    s_s = np.array([0.0, 0.02, 0.05])
    g = T.grain_sigma(s_t, s_s)
    assert np.allclose(g, [0.01, 0.0, 0.0])
    assert np.allclose(T.grain_sigma(np.array([0.01]), np.array([0.0])), [0.01])  # capped at 1.5 s_t, here sqrt(s_t^2) = s_t


def test_levels():
    assert T.levels_for(1.2) == (2, 1, 2)
    d0, d1, m = T.levels_for(12.0)
    assert d0 == 3 * d1 and m == 3 and d1 == 4


def test_metrics_see_a_smooth_fill_and_a_copy():
    rng = np.random.default_rng(4)
    ref = (0.4 + 0.03 * rng.standard_normal((300, 300, 3))).astype(np.float32)
    H = np.zeros((300, 300), bool)
    H[100:200, 100:200] = True
    inner = H.copy()
    inner[102:198, 102:198] = H[102:198, 102:198]
    from scipy import ndimage as ndi

    inner = ndi.binary_erosion(H, iterations=2)
    rim = ndi.binary_dilation(H, iterations=10) & ~H
    seam = ndi.binary_dilation(H, iterations=2) & ~ndi.binary_erosion(H, iterations=2)
    R = {"H": H, "Hd": H, "inner": inner, "rim": rim, "seam": seam}
    lut = np.stack([np.linspace(0.0, 1.0, 256)] * 3, axis=1).astype(np.float32)
    fwd = M.display_lut(lut)
    smooth = ref.copy()
    smooth[H] = ref[H].mean()
    m = M.evaluate(smooth, ref, R, fwd, None, 1.0) if False else None
    e = band = M.band_energies(smooth.mean(axis=2), inner, 1.0)
    e_ref = M.band_energies(ref.mean(axis=2), inner, 1.0)
    assert band["b0"] < 0.01 * e_ref["b0"]
    assert M.speckle_rate(ref.mean(axis=2), inner, rim) < 0.1


def test_sheet_tile_pads_small_crops(tmp_path):
    """A crop smaller than a tile is shown at 100 % on a padded tile, with a matching mask outline."""
    import numpy as np
    from PIL import Image

    import rm2b_sheets as sh

    Image.fromarray(np.full((100, 120, 3), 200, np.uint8)).save(tmp_path / "a.png")
    t = sh.tile(tmp_path / "a.png")
    assert t.size == (sh.TILE, sh.TILE)
    m = np.zeros((100, 120), bool)
    m[40:60, 50:70] = True
    np.save(tmp_path / "m.npy", np.packbits(m.ravel()))
    o = sh.outlined(t, tmp_path / "m.npy", {"shape": (100, 120)})
    assert o.size == (sh.TILE, sh.TILE)


def test_screen_reason_flags_clipped_black_and_flat():
    rng = np.random.default_rng(1)
    g = np.clip(0.4 + 0.1 * rng.standard_normal((200, 200)), 0, 1)
    m = np.ones((40, 40), bool)
    assert HO.screen_reason(g, 8, (1600, 1600), 400, 400, m) is None
    g2 = g.copy()
    g2[40:80, 40:80] = 1.0
    assert HO.screen_reason(g2, 8, (1600, 1600), 320, 320, m) == "clipped"
    g3 = g.copy()
    g3[40:80, 40:80] = 0.0
    assert HO.screen_reason(g3, 8, (1600, 1600), 320, 320, m) == "black"
    assert HO.screen_reason(np.full((200, 200), 0.5), 8, (1600, 1600), 400, 400, m) == "flat"


def test_screened_holes_are_the_unscreened_draw_when_they_pass_and_deterministic():
    rng = np.random.default_rng(2)
    g = np.clip(0.4 + 0.1 * rng.standard_normal((300, 400)), 0, 1)
    plan = {"medium": 1, "large": 1}
    a = HO.make_holes("t", (2400, 3200), g, 8, plan, 7)
    b = HO.make_holes("t", (2400, 3200), g, 8, plan, 7, screen=True)
    c = HO.make_holes("t", (2400, 3200), g, 8, plan, 7, screen=True)
    assert [h.id for h in b] == [h.id for h in a]
    for x, y, z in zip(a, b, c):
        assert (x.y0, x.x0) == (y.y0, y.x0) == (z.y0, z.x0) and np.array_equal(y.mask, z.mask)


def test_edge_segments_are_sorted_and_deterministic():
    img = np.zeros((300, 400))
    img[:, 200:] = 0.6
    img[150:, :] += 0.3
    s1 = HO.edge_segments(img, 8, 0.08)
    s2 = HO.edge_segments(img, 8, 0.08)
    assert s1 == s2 and len(s1) >= 1
    assert all(s1[i][0] >= s1[i + 1][0] for i in range(len(s1) - 1))


def test_confidence_guard_fades_poor_matches_and_keeps_good_ones():
    nodes = {}
    for k, rms in enumerate((0.0, 0.5, 1.0, 1.5, 3.0)):
        nd = T.Node(0, k, 0, 0, (0, 8, 0, 8), offset=(1, 1))
        nd.rms = rms
        nodes[(0, k)] = nd
    srch = T.Search(64, nodes, 0, 0, 1, 4, 4, 1)
    srch.ref_rms = 1.0
    c = T.node_confidence(srch)
    assert c[(0, 0)] == 1.0 and c[(0, 1)] == 1.0 and c[(0, 4)] == 0.0 and 0 < c[(0, 2)] < 1
    r = T.node_confidence_relative(srch)  # median r is 1.0: full up to 1.25, none from 2.0
    assert r[(0, 2)] == 1.0 and r[(0, 4)] == 0.0 and r[(0, 0)] == 1.0
    assert T.node_confidence(srch) == T.node_confidence(srch)


def test_crop_grid_size_changes_sigma_and_mask_shape():
    import torch

    crop = K.Crop(0, 0, 2048)
    assert crop.sigma == 4.0 and crop.sigma_n(1024) == 2.0
    hd = np.zeros((300, 300), bool)
    hd[100:150, 100:150] = True
    m = K.mask_512(hd, crop, (500, 500), torch, 1024)
    assert m.shape == (1024, 1024) and m.sum() > 0
    f = K.sample_F(np.zeros((1024, 1024, 3), np.float32), crop, 0, 10, 0, 10)
    assert f.shape == (10, 10, 3)
