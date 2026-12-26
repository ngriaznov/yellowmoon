"""Tests of the OR-19 harness: no network, no `ym`, no weights, no photos."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import or19_common as O
import or19_composites as C

HERE = Path(__file__).resolve().parent


def picture(h=800, w=1200) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    base = 0.12 + 0.1 * x / w + 0.02 * np.sin(y / 3.0) * np.sin(x / 4.0)
    return np.repeat(base[..., None], 3, axis=2).astype(np.float32)


def test_photo_table_is_pinned():
    photos = O.photos()
    assert len(photos) >= 40
    assert {p.kind for p in photos.values()} == {"sony", "fuji", "fivek"}
    assert all(len(p.sha256) == 64 and p.url.startswith("https://") and p.licence for p in photos.values())


def test_fetch_refuses_a_wrong_hash(tmp_path):
    p = O.Photo("a", "sony", "x", "a.raw", "0" * 64, "https://example.invalid/a", "CC0")
    (tmp_path / "a.raw").write_bytes(b"x")
    with pytest.raises(ValueError):
        O.fetch(p, tmp_path)


def test_linear_dng_keeps_the_values(tmp_path):
    import tifffile

    x = picture(64, 96) * 3.0
    cm = [1.5, -0.25, -0.17, -0.49, 1.36, 0.14, 0.0, 0.0, 1.0]
    O.write_linear_dng(tmp_path / "a.dng", x, cm, cm)
    with tifffile.TiffFile(tmp_path / "a.dng") as tf:
        page = tf.pages[0]
        assert page.photometric == 34892
        assert np.array_equal(page.asarray(), x)


def test_orientation():
    a = np.arange(6).reshape(2, 3)
    assert O.orient(a, 6).tolist() == [[3, 0], [4, 1], [5, 2]]
    assert O.orient(a, 8).tolist() == [[2, 5], [1, 4], [0, 3]]
    assert O.orient(a, 3).tolist() == [[5, 4, 3], [2, 1, 0]]


@pytest.mark.parametrize("shape", [(60, 60), (8, 200), (3, 40)])
def test_brush_strokes_cover_the_mark_and_stay_near_it(shape):
    mask = np.zeros(shape, bool)
    mask[1:-1, 1:-1] = True
    frame, offset = (600, 900), (200, 300)
    strokes, painted = O.strokes_from_mask(mask, frame, offset, 900)
    full = np.zeros(frame, bool)
    full[offset[0] : offset[0] + shape[0], offset[1] : offset[1] + shape[1]] = mask
    assert (painted & full).sum() >= 0.97 * full.sum()
    from scipy import ndimage as ndi

    assert ndi.distance_transform_edt(~full)[painted].max() <= 4.0
    assert all(0.001 <= s["size"] <= 0.25 and s["hardness"] == 1.0 for s in strokes)


def test_settings_graph():
    s = O.node_settings([O.spot_removal(1, (0.5, 0.25), 0.004)])
    node = s["nodes"]["items"][0]
    assert node["kind"] == "removal" and node["removals"][0]["method"] == "auto"
    assert len(s["nodes"]["links"]) == 3
    assert O.with_method(node["removals"], "fill")[0]["method"] == "fill"
    json.dumps(s)


def test_filled_area_holds_the_hole_and_its_band():
    H = np.zeros((200, 200), bool)
    H[90:110, 90:110] = True
    a = O.filled_area(H, 20.0, 2000)
    assert a[H].all() and a[90, 90 - 9] and not a[90, 90 - 20]


def _objects(tmp_path) -> Path:
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    img = np.zeros((300, 300, 3), np.uint8)
    img[...] = (30, 120, 200)
    mask = np.zeros((300, 300), np.uint8)
    yy, xx = np.mgrid[0:300, 0:300]
    mask[(yy - 150) ** 2 + (xx - 150) ** 2 < 80**2] = 255
    Image.fromarray(img).save(tmp_path / "images" / "o1.jpg")
    Image.fromarray(mask).save(tmp_path / "masks" / "m1.png")
    return tmp_path


def test_class_items_are_seeded_sized_and_apart(tmp_path):
    images = _objects(tmp_path)
    x = picture()
    a = C.class_items(x, "p", [("o1", "m1.png")], images, ["medium", "small", "tiny", "thin", "identity"])
    b = C.class_items(x, "p", [("o1", "m1.png")], images, ["medium", "small", "tiny", "thin", "identity"])
    assert [i.id for i in a] == [i.id for i in b] and all(np.array_equal(i.H, j.H) for i, j in zip(a, b))
    by = {i.cls: i for i in a}
    frame = x.shape[0] * x.shape[1]
    assert C.AREA["medium"][0] * 0.9 <= by["medium"].mark.sum() / frame <= C.AREA["medium"][1] * 1.2
    assert abs(O.thickness(by["tiny"].mark) / max(x.shape[:2]) - C.THICK["tiny"]) < 0.002
    for i, p in enumerate(a):
        for q in a[i + 1 :]:
            assert not (p.H & q.H).any()
    comp = C.composite(x, a)
    assert np.array_equal(comp[by["identity"].H], x[by["identity"].H])
    assert not np.array_equal(comp[by["medium"].H], x[by["medium"].H])


def test_dust_disc_follows_the_model():
    d = C.dust_disc(diameter_px=10, blur_px=20, opacity=0.9)
    # a particle smaller than the blur is faint: peak = opacity (d / tau)^2
    assert d.max() == pytest.approx(0.9 * 0.25, rel=0.1)
    assert C.dust_disc(20, 2, 0.8).max() == pytest.approx(0.8, rel=0.01)
    x = picture(400, 400)
    items = C.dust_items(x, "p", "smooth", (0, 400, 0, 400), 36.0, 3)
    y = C.apply_dust(x, items)
    assert (y <= x).all() and (y != x).any()
    assert all(20 <= i["d_um"] <= 120 and 0.7 <= i["opacity"] <= 1.0 for i in items)


@pytest.mark.parametrize("kind", C.MARKS)
def test_skin_marks_stay_inside_their_mark(kind):
    x = picture(1000, 1000)
    it = C.skin_item(x, "p", kind, (0.5, 0.5), 400.0)
    y = C.composite(x, [it])
    changed = np.abs(y - x).sum(axis=2) > 0.01
    assert changed.any()
    window = np.zeros(changed.shape, bool)
    h, w = it.mark.shape
    window[it.y0 : it.y0 + h, it.x0 : it.x0 + w] = it.mark
    assert changed[window].sum() >= 0.98 * changed.sum()


def test_skin_seed_list():
    faces = json.loads((HERE / "or19-skin.json").read_text())["faces"]
    photos = O.photos()
    assert len(faces) >= 8 and len({f["tone_by_eye"] for f in faces}) >= 3
    for f in faces:
        assert f["photo"] in photos and set(f["marks"]) == set(C.MARKS)
        assert all(0 <= v <= 1 for p in f["marks"].values() for v in p)
        # no mark is put on an eye or the lips
        for u, v in f["marks"].values():
            assert not any(b[0] < u < b[2] and b[1] < v < b[3] for b in f["eyes"] + f["lips"])


def test_sheet_gestures_fit_their_panels():
    import or19_parts as P

    sheets = json.loads((HERE / "or19-sheets.json").read_text())["sheets"]
    photos = O.photos()
    assert 20 <= len(sheets)
    for s in sheets:
        assert s["photo"] in photos
        pw, ph = s["panel"]
        shape = (ph * 2, pw * 2)
        for i, g in enumerate(s["removals"]):
            assert all(0 <= x <= pw and 0 <= y <= ph for x, y in g["points"]), (s["photo"], g["what"])
            removal, painted = P.gesture(g, i + 1, s["panel"], shape)
            assert painted.any() and removal["method"] == "auto"
