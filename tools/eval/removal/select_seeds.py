#!/usr/bin/env python3
"""Choose the seed list of the removal bench (OR-02, docs/37 section 9.1) from the Open Images V7 validation metadata.

Run once by a developer to (re)make `removal-bench-images.tsv` and `removal-bench-composites.tsv`, which are committed (text
only: image ids, hashes, authors and landing pages, the composite plan). The images are never committed; `tools/fetch/
removal-bench.sh` downloads them by the list and checks every SHA-256.

    python3 -I tools/eval/removal/select_seeds.py [--per-class 16] [--seed 20261212]

Needs numpy, scipy, Pillow, scikit-image (evaluation tooling only). Every image of the validation split is listed CC BY 2.0
in `validation-images-with-rotation.csv` (Google disclaims the licence status, so each row is kept with its author and
landing page); the instance masks are CC BY 4.0. Backgrounds are images that carry no instance mask at all (so they are
mostly free of annotated objects); objects come from instance masks of other images. Images with a rotation attribute are skipped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
TESTDATA = Path(__import__("os").environ.get("YM_TESTDATA", ROOT / "testdata")) / "removal-bench"
GCS = "https://storage.googleapis.com/openimages"
S3 = "https://s3.amazonaws.com/open-images-dataset/validation"
CC_BY_2 = "https://creativecommons.org/licenses/by/2.0/"
CLASSES = ("small", "medium", "large", "thin", "structure", "identity", "tight")


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "yellowmoon-removal-bench/1 (evaluation; one connection)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - retry on any network error, then raise
            if attempt == 3:
                raise
    raise RuntimeError("unreachable")


def cached(url: str, path: Path) -> bytes:
    if path.exists():
        return path.read_bytes()
    data = get(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def line_score(gray: np.ndarray) -> tuple[float, tuple[int, int, int, int] | None]:
    """Length of the longest straight edge segment (px) and its end points, by a probabilistic Hough transform on Canny edges."""
    from skimage.feature import canny
    from skimage.transform import probabilistic_hough_line

    h, w = gray.shape
    edges = canny(gray, sigma=2.0, low_threshold=0.04, high_threshold=0.12)
    segs = probabilistic_hough_line(edges, threshold=10, line_length=int(0.3 * w), line_gap=4, rng=1)
    best, best_len = None, 0.0
    for (x0, y0), (x1, y1) in segs:
        ln = float(np.hypot(x1 - x0, y1 - y0))
        if ln > best_len:
            best, best_len = (x0, y0, x1, y1), ln
    return best_len, best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    meta = TESTDATA / "meta"
    scratch = TESTDATA / "select-cache"
    for name, url in (
        ("validation-images-with-rotation.csv", f"{GCS}/2018_04/validation/validation-images-with-rotation.csv"),
        ("validation-annotations-object-segmentation.csv", f"{GCS}/v5/validation-annotations-object-segmentation.csv"),
        ("class-descriptions-boxable.csv", f"{GCS}/v5/class-descriptions-boxable.csv"),
    ):
        cached(url, meta / name)
    images = {r["ImageID"]: r for r in csv.DictReader(open(meta / "validation-images-with-rotation.csv", newline=""))}
    segs = list(csv.DictReader(open(meta / "validation-annotations-object-segmentation.csv", newline="")))
    seg_ids = {r["ImageID"] for r in segs}
    classes = {r[0]: r[1] for r in csv.reader(open(meta / "class-descriptions-boxable.csv", newline=""))}

    def ok(img_id: str) -> bool:
        r = images.get(img_id)
        return bool(r) and r["License"] == CC_BY_2 and r["Rotation"] in ("", "0.0")

    per = args.per_class
    # ---- objects: instance masks, one per image, big enough to paste at the scales the classes need
    seg_ok = [r for r in segs if ok(r["ImageID"])]
    order = rng.permutation(len(seg_ok))
    objs, seen_img = [], set()
    zips: dict[str, zipfile.ZipFile] = {}
    for i in order:
        if len(objs) >= per * 6 + 24:
            break
        r = seg_ok[i]
        if r["ImageID"] in seen_img:
            continue
        seen_img.add(r["ImageID"])
        z = zips.get(r["MaskPath"][0])
        if z is None:
            data = cached(f"{GCS}/v5/validation-masks/validation-masks-{r['MaskPath'][0]}.zip", scratch / f"masks-{r['MaskPath'][0]}.zip")
            z = zips[r["MaskPath"][0]] = zipfile.ZipFile(io.BytesIO(data))
        try:
            m = np.array(Image.open(io.BytesIO(z.read(r["MaskPath"]))).convert("L")) > 127
        except KeyError:
            continue
        if not m.any():
            continue
        lab, n = ndi.label(m)
        sizes = ndi.sum(m, lab, range(1, n + 1))
        # native area is measured at the photo's size: the mask is stored at the box's resolution, scale it
        img_bytes = cached(f"{S3}/{r['ImageID']}.jpg", scratch / f"img-{r['ImageID']}.jpg")
        im = Image.open(io.BytesIO(img_bytes))
        bw = (float(r["BoxXMax"]) - float(r["BoxXMin"])) * im.width
        bh = (float(r["BoxYMax"]) - float(r["BoxYMin"])) * im.height
        frac_of_box = float(sizes.max()) / m.size
        area = frac_of_box * bw * bh
        if area < 1200 or n > 3 and sizes.max() / sizes.sum() < 0.8:
            continue
        objs.append((r, area, hashlib.sha256(img_bytes).hexdigest(), len(img_bytes)))
    print(f"objects: {len(objs)} candidates", file=sys.stderr)

    # ---- backgrounds: images with no instance mask, at least 900 x 600, with a straight-edge score
    bg_pool = [i for i in images if ok(i) and i not in seg_ids]
    order = rng.permutation(len(bg_pool))
    bgs = []
    for i in order:
        if len(bgs) >= per * 7 + 40:
            break
        img_id = bg_pool[i]
        try:
            data = cached(f"{S3}/{img_id}.jpg", scratch / f"img-{img_id}.jpg")
            im = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        if max(im.size) < 900 or min(im.size) < 600 or max(im.size) > 1100:
            continue
        gray = np.asarray(im.convert("L"), dtype=np.float64) / 255.0
        ln, _ = line_score(gray)
        bgs.append((img_id, ln / im.width, hashlib.sha256(data).hexdigest(), len(data)))
    print(f"backgrounds: {len(bgs)} candidates", file=sys.stderr)

    # ---- assign. structure takes the backgrounds with the longest straight edge; everything else the rest, in seeded order
    bgs_sorted = sorted(bgs, key=lambda t: -t[1])
    structure_bg = bgs_sorted[:per]
    rest = [b for b in bgs if b not in structure_bg]
    rest = [rest[i] for i in rng.permutation(len(rest))]
    objs_sorted = sorted(objs, key=lambda t: t[1])
    # large needs the biggest masks, small the smallest; the rest are drawn from the middle in seeded order
    large_obj = objs_sorted[-per:]
    remaining = objs_sorted[:-per]
    small_obj = remaining[:per]
    remaining = remaining[per:]
    mid = [remaining[i] for i in rng.permutation(len(remaining))]
    medium_obj, structure_obj, tight_obj, identity_obj = mid[:per], mid[per : 2 * per], mid[2 * per : 3 * per], mid[3 * per : 4 * per]
    plan = {
        "small": (small_obj, rest[:per]), "medium": (medium_obj, rest[per : 2 * per]), "large": (large_obj, rest[2 * per : 3 * per]),
        "thin": ([None] * per, rest[3 * per : 4 * per]), "structure": (structure_obj, structure_bg),
        "identity": (identity_obj, rest[4 * per : 5 * per]), "tight": (tight_obj, rest[5 * per : 6 * per]),
    }
    comp_rows, img_rows = [], {}
    for cls in CLASSES:
        obj_l, bg_l = plan[cls]
        if len(obj_l) < per or len(bg_l) < per:
            print(f"not enough candidates for {cls}: {len(obj_l)} objects, {len(bg_l)} backgrounds", file=sys.stderr)
            return 1
        for k in range(per):
            bg = bg_l[k]
            o = obj_l[k]
            seed = int(rng.integers(1, 2**31 - 1))
            comp_rows.append({"id": f"{cls}-{k:02d}", "class": cls, "background": bg[0], "object": o[0]["ImageID"] if o else "", "mask": o[0]["MaskPath"] if o else "", "seed": seed})
            img_rows[bg[0]] = ("background", bg[2], bg[3])
            if o:
                img_rows[o[0]["ImageID"]] = ("object", o[2], o[3])
    out = args.out_dir
    with open(out / "removal-bench-composites.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["id", "class", "background", "object", "mask", "seed"])
        for r in comp_rows:
            w.writerow([r["id"], r["class"], r["background"], r["object"], r["mask"], r["seed"]])
    with open(out / "removal-bench-images.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["image_id", "role", "sha256", "bytes", "license", "author", "landing_url", "title", "label"])
        for img_id in sorted(img_rows):
            role, sha, nbytes = img_rows[img_id]
            r = images[img_id]
            label = ""
            if role == "object":
                label = next((classes.get(s["LabelName"], s["LabelName"]) for s in segs if s["ImageID"] == img_id), "")
            w.writerow([img_id, role, sha, nbytes, r["License"], r["Author"], r["OriginalLandingURL"], r["Title"].replace("\t", " "), label])
    print(f"wrote {len(comp_rows)} composites and {len(img_rows)} images", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
