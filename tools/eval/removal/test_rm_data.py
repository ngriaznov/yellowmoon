"""Tests of the seed list, the composites and the metrics of the removal bench (OR-02)."""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rm_composites import make_composite, read_seeds  # noqa: E402
from rm_metrics import evaluate, regions  # noqa: E402
from rm_common import dilate_disc  # noqa: E402

DATA = HERE.parent.parent.parent / "testdata" / "removal-bench"


def test_seed_list_is_complete_and_licence_clean():
    comps = read_seeds(HERE / "removal-bench-composites.tsv")
    imgs = list(csv.DictReader(open(HERE / "removal-bench-images.tsv"), delimiter="\t"))
    ids = {r["image_id"]: r for r in imgs}
    assert len(ids) == len(imgs)
    assert Counter(c["class"] for c in comps) == {k: 16 for k in ("small", "medium", "large", "thin", "structure", "identity", "tight")}
    assert len({c["id"] for c in comps}) == len(comps)
    for c in comps:
        assert c["background"] in ids
        if c["class"] != "thin":
            assert c["object"] in ids and c["mask"].startswith(c["object"])
    for r in imgs:
        assert r["license"] == "https://creativecommons.org/licenses/by/2.0/"
        assert len(r["sha256"]) == 64 and r["author"] and r["landing_url"].startswith("http")
    assert not {r["image_id"] for r in imgs if r["role"] == "object"} & {r["image_id"] for r in imgs if r["role"] == "background"}


@pytest.mark.skipif(not (DATA / "images").exists(), reason="run tools/fetch/removal-bench.sh first")
def test_composites_are_deterministic_and_keep_the_background_outside():
    rows = read_seeds(HERE / "removal-bench-composites.tsv")
    for cls in ("thin", "small"):
        row = next(r for r in rows if r["class"] == cls)
        a, b = make_composite(row, DATA), make_composite(row, DATA)
        assert np.array_equal(a.comp8, b.comp8) and np.array_equal(a.H, b.H)
        far = ~dilate_disc(a.H, 30)
        assert np.array_equal(a.comp8[far], a.gt8[far])
        assert a.H.any() and a.H.mean() < 0.08


def _toy():
    rng = np.random.default_rng(0)
    gt = rng.integers(60, 200, (96, 96, 3), dtype=np.uint8)
    H = np.zeros((96, 96), bool)
    H[40:56, 40:56] = True
    Hd = dilate_disc(H, 3)
    comp = gt.copy()
    comp[H] = 255
    return gt, comp, H, Hd


def test_metrics_perfect_fill_and_outside_assertion():
    gt, comp, H, Hd = _toy()
    res = comp.copy()
    res[Hd] = gt[Hd]
    m = evaluate(res, comp, gt, H, Hd, lp=None)
    assert m["hole_psnr"] > 80 and m["rim_log2_err"] == 0.0 and m["rim_de00"] == 0.0
    assert m["seam_ratio"] == pytest.approx(1.0)
    bad = res.copy()
    bad[5, 5] ^= 1  # one bit outside the filled area
    with pytest.raises(AssertionError):
        evaluate(bad, comp, gt, H, Hd, lp=None)


def test_metrics_signed_rim_error_has_the_right_sign():
    gt, comp, H, Hd = _toy()
    res = comp.copy()
    res[Hd] = gt[Hd]
    R = regions(H, Hd)
    res[R["rim"] & Hd] = np.clip(gt[R["rim"] & Hd].astype(int) * 1.3, 0, 255).astype(np.uint8)  # brighter inside the ramp
    m = evaluate(res, comp, gt, H, Hd, lp=None)
    assert m["rim_log2_err"] > 0
