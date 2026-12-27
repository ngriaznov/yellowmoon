"""The dust (docs/37 section 9.2) and skin-mark (9.3) parts of OR-19; run through `or19_run.py`."""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.feature import match_template

import or19_common as O
import or19_composites as C
import or19_run as R
from rm_common import srgb8_to_lin

HERE = Path(__file__).resolve().parent
Y = np.array([0.2126, 0.7152, 0.0722])


def luma_lin(a16: np.ndarray) -> np.ndarray:
    v = a16.astype(np.float64) / 65535.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ Y


def renders(ctx, dng: Path, d: Path, removals: list[dict]):
    """The node renders with every removal on Auto, on Heal and on Fill, with the refusals of each."""
    res, refused = {}, {}
    for m in ("auto", "heal", "fill"):
        res[m], refused[m], _, _ = O.render_with_refusals(ctx.ym, dng, d / "r-node", O.with_method(removals, m))
    return res, refused


def comp_render(ctx, pid: str, x, cm, fm) -> tuple[Path, np.ndarray]:
    return ctx.render_clean(pid, x, cm, fm, name="comp")


# ---------------------------------------------------------------------------------------------------------------
# Dust
# ---------------------------------------------------------------------------------------------------------------


def regions(x: np.ndarray, tile: int) -> dict[str, list[tuple[int, int, int, int]]]:
    """Tiles of the picture sorted into smooth (the flattest tenth of the lit tiles) and textured (the busiest quarter)."""
    g = C.gray_of(x, 1)
    hp = g - ndi.uniform_filter(g, 9)
    rows = []
    for y0 in range(tile, g.shape[0] - 2 * tile, tile):
        for x0 in range(tile, g.shape[1] - 2 * tile, tile):
            v = g[y0 : y0 + tile, x0 : x0 + tile]
            if not (0.25 < np.median(v) < 0.95):
                continue
            rows.append((float(np.std(hp[y0 : y0 + tile, x0 : x0 + tile])), (y0, y0 + tile, x0, x0 + tile)))
    rows.sort()
    n = len(rows)
    return {"smooth": [b for _, b in rows[: max(1, n // 10)]], "textured": [b for _, b in rows[n - max(1, n // 4) :]]} if n else {}


def dust_of(x, pid: str, kind: str, camera: str, per_region: int) -> list[dict]:
    h, w = x.shape[:2]
    tile = max(160, max(h, w) // 20)
    sensor = C.SENSOR_WIDTH_MM["gfx" if "GFX" in camera else kind]
    items: list[dict] = []
    for region, boxes in regions(x, tile).items():
        rng = C.rng_of("or19-dust-tiles", C.SEED, pid, region)
        got = 0
        for i in rng.permutation(len(boxes)):
            if got >= per_region:
                break
            new = C.dust_items(x, f"{pid}-{int(i)}", region, boxes[int(i)], sensor, 1)
            items += new
            got += len(new)
    return items


def part_dust(ctx, ids: list[str]) -> None:
    out = ctx.out / "dust.jsonl"
    done = R.done_photos(out)
    for pid in ids:
        if pid in done:
            continue
        t0 = time.perf_counter()
        p = ctx.photos[pid]
        x, cm, fm = ctx.linear(pid)
        h, w = x.shape[:2]
        L = max(h, w)
        items = dust_of(x, pid, p.kind, p.camera, 12)
        if not items:
            continue
        d = ctx.work / pid
        _, gt = ctx.render_clean(pid, x, cm, fm)
        dng, comp = comp_render(ctx, pid, C.apply_dust(x, items), cm, fm)
        removals = [O.spot_removal(i + 1, ((it["cx"] + 0.5) / w, (it["cy"] + 0.5) / h), it["radius"]) for i, it in enumerate(items)]
        res, refused = renders(ctx, dng, d, removals)
        yy, xx = np.ogrid[0:h, 0:w]
        rows = []
        allowed = np.zeros((h, w), bool)
        boxes = []
        for it in items:
            r = it["radius"] * L
            m = int(2 * r + 0.006 * L) + 12
            y0, y1, x0, x1 = max(0, it["cy"] - m), min(h, it["cy"] + m + 1), max(0, it["cx"] - m), min(w, it["cx"] + m + 1)
            dist = np.hypot(yy[y0:y1] - it["cy"], xx[:, x0:x1] - it["cx"])
            allowed[y0:y1, x0:x1] |= dist <= r + min(0.005 * L, r) + 4
            boxes.append((y0, y1, x0, x1, dist, r))
        leak = {m: int(((v != comp).any(axis=2) & ~allowed).sum()) for m, v in res.items()}
        for i, (it, (y0, y1, x0, x1, dist, r)) in enumerate(zip(items, boxes)):
            g = luma_lin(gt[y0:y1, x0:x1])
            beta = np.zeros_like(g)
            b = it["beta"]
            n = b.shape[0] // 2
            by, bx = it["cy"] - n - y0, it["cx"] - n - x0
            beta[by : by + b.shape[0], bx : bx + b.shape[1]] = b
            inside = beta > 0.25 * it["peak"]
            hp = lambda a: (a - ndi.uniform_filter(a, 7))[inside]

            def stat(a16):
                a = luma_lin(a16[y0:y1, x0:x1])
                return {"level": float(np.mean(np.log2((a[inside] + 1e-4) / (g[inside] + 1e-4)))),
                        "var": float(np.var(hp(a)) / (np.var(hp(g)) + 1e-12)),
                        "rmse": float(np.sqrt(np.mean((a[inside] - g[inside]) ** 2)) / (g[inside].mean() + 1e-4))}

            row = {"photo": pid, "item": f"{pid}-dust{i}", "region": it["region"], "d_um": it["d_um"], "fnum": it["fnum"], "peak": it["peak"],
                   "diam_over_L": 2 * r / L, "leak": leak, "refused": {m: v.get(i + 1) for m, v in refused.items()},
                   "before": stat(comp), "m": {m: stat(v) for m, v in res.items() if (i + 1) not in refused[m]}}
            if (i + 1) not in refused["auto"]:
                a = res["auto"][y0:y1, x0:x1]
                row["auto_is"] = next((m for m in ("heal", "fill") if np.array_equal(a[dist <= r], res[m][y0:y1, x0:x1][dist <= r])), "other")
            rows.append(row)
            if i % 3 == 0:
                H = dist <= r
                dirp = ctx.out / "crops" / row["item"]
                full = np.zeros((h, w), bool)
                full[y0:y1, x0:x1] = H
                R.save_crops(dirp, (y0, y1, x0, x1), full, gt=gt, comp=comp, **res)
        with open(out, "a") as f:
            for r_ in rows:
                f.write(json.dumps(r_) + "\n")
        shutil.rmtree(d, ignore_errors=True)
        print(pid, len(rows), f"{time.perf_counter() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Skin marks
# ---------------------------------------------------------------------------------------------------------------


def frame_box(face: dict, b: list, shape) -> tuple[int, int, int, int]:
    h, w = shape
    cx0, cy0, cx1, cy1 = face["crop"]
    X = lambda u: int(round((cx0 + u * (cx1 - cx0)) * w))
    Y_ = lambda v: int(round((cy0 + v * (cy1 - cy0)) * h))
    return Y_(b[1]), Y_(b[3]), X(b[0]), X(b[2])


def frame_point(face: dict, p: list) -> tuple[float, float]:
    x0, y0, x1, y1 = face["crop"]
    return x0 + p[0] * (x1 - x0), y0 + p[1] * (y1 - y0)


def ita(rgb8: np.ndarray) -> float:
    """Individual typology angle of the median colour of the pixels (lighting-dependent; not a Fitzpatrick type)."""
    L_, _, b = rgb2lab(np.median(rgb8.reshape(-1, 3), axis=0)[None, None] / 255.0)[0, 0]
    return math.degrees(math.atan2(L_ - 50.0, b))


def find_source(res16, comp16, H, L: int):
    """Where the healed pixels came from: the offset whose high-pass content in the composite matches the result inside the
    hole (Heal copies texture exactly and only bends its tone). Returns `(score, dy, dx)`."""
    ys, xs = np.nonzero(H)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    R_ = int(0.14 * L)
    Y0, X0 = max(0, y0 - R_), max(0, x0 - R_)
    Y1, X1 = min(H.shape[0], y1 + R_), min(H.shape[1], x1 + R_)
    hp = lambda a: (lambda g: (g - ndi.gaussian_filter(g, 2.0)).astype(np.float32))(a.astype(np.float32).mean(axis=2) / 65535.0)
    big = hp(comp16[Y0:Y1, X0:X1])
    templ = hp(res16[y0:y1, x0:x1])
    s = match_template(big, templ)
    # not the hole itself
    s[max(0, y0 - Y0 - (y1 - y0) // 2) : y0 - Y0 + (y1 - y0) // 2 + 1, max(0, x0 - X0 - (x1 - x0) // 2) : x0 - X0 + (x1 - x0) // 2 + 1] = -1
    i, j = np.unravel_index(int(np.argmax(s)), s.shape)
    return float(s[i, j]), int(i + Y0 - y0), int(j + X0 - x0)


def skin_removals(items: list, shape: tuple[int, int], tips: bool = True) -> list[dict]:
    """The removal of each mark, ids from 1: a Spot for a mole, a Brush for the rest. Sets each item's painted mask `H`."""
    h, w = shape
    L = max(h, w)
    out = []
    for i, it in enumerate(items):
        if it.cls.startswith("mole"):
            r = (it.meta["width_px"] / 2 * 1.15 + it.meta["width_px"] * 0.1 + 3) / L
            centre = ((it.x0 + (it.mark.shape[1] - 1) / 2 + 0.5) / w, (it.y0 + (it.mark.shape[0] - 1) / 2 + 0.5) / h)
            out.append(O.spot_removal(i + 1, centre, r))
            ys, xs = np.ogrid[0:h, 0:w]
            it.H = np.hypot(ys + 0.5 - centre[1] * h, xs + 0.5 - centre[0] * w) <= r * L
        else:
            it.strokes, it.H = O.strokes_from_mask(it.mark, (h, w), (it.y0, it.x0), L, tips)
            out.append(O.brush_removal(i + 1, it.strokes))
    return out


def part_skin(ctx, ids: list[str]) -> None:
    out = ctx.out / "skin.jsonl"
    done = {json.loads(l)["face"] for l in out.read_text().splitlines()} if out.exists() else set()
    faces = json.loads((HERE / "or19-skin.json").read_text())["faces"]
    for face in faces:
        fid, pid = face["id"], face["photo"]
        if fid in done or (ids and fid not in ids and pid not in ids):
            continue
        t0 = time.perf_counter()
        x, cm, fm = ctx.linear(pid)
        h, w = x.shape[:2]
        L = max(h, w)
        face_w = face["face_width"] * (face["crop"][2] - face["crop"][0]) * w
        items = [C.skin_item(x, f"{pid}-{fid}", kind, frame_point(face, at), face_w) for kind, at in face["marks"].items()]
        removals = skin_removals(items, (h, w))
        d = ctx.work / f"{pid}-{fid}"
        _, gt = ctx.render_clean(f"{pid}-{fid}", x, cm, fm)
        dng, comp = comp_render(ctx, f"{pid}-{fid}", C.composite(x, items), cm, fm)
        res, refused = renders(ctx, dng, d, removals)
        allowed = np.zeros((h, w), bool)
        ts = [O.thickness(it.H[np.ix_(it.H.any(1), it.H.any(0))]) for it in items]
        for it, t in zip(items, ts):
            allowed |= O.filled_area(it.H, t, L)
        leak = {m: int(((v != comp).any(axis=2) & ~allowed).sum()) for m, v in res.items()}
        keep = {}
        for k in ("eyes", "brows", "lips"):
            for n, b in enumerate(face[k]):
                y0, y1, x0, x1 = frame_box(face, b, (h, w))
                keep[f"{k}{n}"] = (y0, y1, x0, x1)
        touched = {m: {k: int((v[y0:y1, x0:x1] != comp[y0:y1, x0:x1]).any(axis=2).sum()) for k, (y0, y1, x0, x1) in keep.items()} for m, v in res.items()}
        fy0, fy1, fx0, fx1 = frame_box(face, [0, 0, 1, 1], (h, w))
        skin8 = np.concatenate([O.to8(gt[it.H]) for it in items])
        lp = ctx.lpips()
        for i, (it, t) in enumerate(zip(items, ts)):
            box = R.crop_box(it.H)
            row = {"photo": pid, "face": fid, "item": it.id, "cls": it.cls, "tone": face["tone_by_eye"], "ita": ita(skin8), "face_w_px": face_w,
                   "t_over_L": t / L, "leak": leak, "touched": touched, "refused": {m: v.get(i + 1) for m, v in refused.items()}, "m": {}}
            pictures = {}
            for m in ("auto", "heal", "fill"):
                if (i + 1) in refused[m]:
                    continue
                pictures[m] = res[m]
                q = R.measure(res[m], comp, gt, it.H, allowed, lp, box)
                from skimage.color import deltaE_ciede2000

                a, b = (rgb2lab(O.to8(v[it.H])[None] / 255.0) for v in (res[m], gt))
                q["hole_de00"] = float(deltaE_ciede2000(a, b).mean())
                row["m"][m] = q
            row["before"] = R.measure(comp, comp, gt, it.H, allowed, lp, box)
            if (i + 1) not in refused["auto"]:
                row["auto_is"] = next((m for m in ("heal", "fill") if (i + 1) not in refused[m] and np.array_equal(res["auto"][it.H], res[m][it.H])), "other")
            if (i + 1) not in refused["heal"]:
                score, dy, dx = find_source(res["heal"], comp, it.H, L)
                ys, xs = np.nonzero(it.H)
                sy, sx = ys + dy, xs + dx
                on_keep = np.zeros(len(sy), bool)
                for y0, y1, x0, x1 in keep.values():
                    on_keep |= (sy >= y0) & (sy < y1) & (sx >= x0) & (sx < x1)
                off_face = (sy < fy0) | (sy >= fy1) | (sx < fx0) | (sx >= fx1)
                row["source"] = {"score": score, "dy": dy, "dx": dx, "on_eyes_brows_lips": float(on_keep.mean()), "outside_face_box": float(off_face.mean())}
            R.save_crops(ctx.out / "crops" / it.id, box, it.H, gt=gt, comp=comp, **pictures)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
        # the whole face, for looking at
        from PIL import Image

        dirp = ctx.out / "faces"
        dirp.mkdir(exist_ok=True)
        for name, v in {"gt": gt, "comp": comp, **res}.items():
            Image.fromarray(O.to8(v[fy0:fy1, fx0:fx1])).save(dirp / f"{fid}-{name}.png")
        shutil.rmtree(d, ignore_errors=True)
        print(fid, pid, f"{time.perf_counter() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Contact sheets (section 9.4)
# ---------------------------------------------------------------------------------------------------------------


def gesture(g: dict, rid: int, panel: list, shape: tuple[int, int]) -> tuple[dict, np.ndarray]:
    """A removal of `or19-sheets.json` as settings, with the mask it paints."""
    from PIL import Image, ImageDraw

    h, w = shape
    L = max(h, w)
    sx, sy = w / panel[0], h / panel[1]
    pts = [(p[0] * sx, p[1] * sy) for p in g["points"]]
    if g["kind"] == "spot":
        r = g["radius"] * sx / L
        cx, cy = pts[0]
        yy, xx = np.ogrid[0:h, 0:w]
        return O.spot_removal(rid, (cx / w, cy / h), r), np.hypot(yy + 0.5 - cy, xx + 0.5 - cx) <= r * L
    if g["kind"] == "line":
        size = max(0.001, g["width"] * sx / L)
        strokes = [{"size": round(size, 6), "hardness": 0.8, "erase": False,
                    "points": [[round(min(1.0, x / w), 6), round(min(1.0, y / h), 6)] for x, y in pts]}]
        return O.brush_removal(rid, strokes), O.painted(strokes, shape)
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).polygon(pts, fill=255)
    mask = np.asarray(img) > 0
    ys, xs = np.nonzero(mask)
    strokes, painted = O.strokes_from_mask(mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], shape, (int(ys.min()), int(xs.min())), L, brush=0.008)  # a person takes a big brush for a big thing
    return O.brush_removal(rid, strokes), painted


def part_sheets(ctx, ids: list[str]) -> None:
    """Every photo of `or19-sheets.json` with all its removals on Auto: `<out>/sheets/<photo>.png` holds before and after of
    each at 100 % (and the whole picture small); each removal alone on Heal and on Fill is not made here."""
    from PIL import Image, ImageDraw

    out = ctx.out / "sheets.jsonl"
    done = R.done_photos(out)
    sheets = json.loads((HERE / "or19-sheets.json").read_text())["sheets"]
    dirp = ctx.out / "sheets"
    dirp.mkdir(exist_ok=True)
    for s in sheets:
        pid = s["photo"]
        if pid in done or (ids and pid not in ids):
            continue
        t0 = time.perf_counter()
        x, cm, fm = ctx.linear(pid)
        h, w = x.shape[:2]
        L = max(h, w)
        d = ctx.work / f"sheet-{pid}"
        dng, before = ctx.render_clean(f"sheet-{pid}", x, cm, fm)
        made = [gesture(g, i + 1, s["panel"], (h, w)) for i, g in enumerate(s["removals"])]
        after, refused, wall, cpu = O.render_with_refusals(ctx.ym, dng, d / "r-node", [m[0] for m in made])
        allowed = np.zeros((h, w), bool)
        for _, H in made:
            allowed |= O.filled_area(H, O.thickness(H[np.ix_(H.any(1), H.any(0))]), L)
        leak = int(((after != before).any(axis=2) & ~allowed).sum())
        b8, a8 = O.to8(before), O.to8(after)
        rows = []
        for i, (g, (_, H)) in enumerate(zip(s["removals"], made)):
            y0, y1, x0, x1 = R.crop_box(H, 0.35, 80)
            pair = np.concatenate([b8[y0:y1, x0:x1], np.full((y1 - y0, 8, 3), 255, np.uint8), a8[y0:y1, x0:x1]], axis=1)
            Image.fromarray(pair).save(dirp / f"{pid}-{i + 1}.png")
            Image.fromarray((H[y0:y1, x0:x1] * 255).astype(np.uint8)).save(dirp / f"{pid}-{i + 1}-mask.png")
            rows.append({"n": i + 1, "what": g["what"], "refused": refused.get(i + 1), "hole_frac": float(H.mean()),
                         "t_over_L": O.thickness(H[np.ix_(H.any(1), H.any(0))]) / L, "box": [int(y0), int(y1), int(x0), int(x1)]})
        small = Image.fromarray(np.concatenate([b8, np.full((h, 16, 3), 255, np.uint8), a8], axis=1))
        small.thumbnail((2000, 2000))
        ImageDraw.Draw(small).text((4, 4), pid, fill=(255, 255, 0))
        small.save(dirp / f"{pid}-all.jpg", quality=90)
        with open(out, "a") as f:
            f.write(json.dumps({"photo": pid, "shape": [h, w], "wall_s": wall, "cpu_s": cpu, "leak": leak, "removals": rows}) + "\n")
        shutil.rmtree(d, ignore_errors=True)
        print(pid, f"{time.perf_counter() - t0:.0f}s", refused, flush=True)


# ---------------------------------------------------------------------------------------------------------------
# The thin class under 0.0015 L (docs/37 sections 3.4 and 15, OR-08): is `THIN_COPY_MAX_RIM` in the right place?
# ---------------------------------------------------------------------------------------------------------------


def thin_wires(x: np.ndarray, pid: str, per_region: int) -> list[dict]:
    """Short 2 px wires in smooth and textured places, each with the brush stroke (under `0.0015 L` wide) along it."""
    from PIL import Image, ImageDraw

    h, w = x.shape[:2]
    L = max(h, w)
    size_px = int(0.0015 * L) - 1
    tile = max(160, L // 20)
    out: list[dict] = []
    for region, boxes in regions(x, tile).items():
        rng = C.rng_of("or19-thin", C.SEED, pid, region)
        for i in rng.permutation(len(boxes))[:per_region]:
            y0, y1, x0, x1 = boxes[int(i)]
            length = float(rng.uniform(0.35, 0.7)) * tile
            ang = float(rng.uniform(0, math.pi))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            bend = float(rng.uniform(-0.08, 0.08)) * length
            pts = [(cx + length * s * math.cos(ang) - bend * (1 - 4 * s * s) * math.sin(ang),
                    cy + length * s * math.sin(ang) + bend * (1 - 4 * s * s) * math.cos(ang)) for s in np.linspace(-0.5, 0.5, 9)]
            img = Image.new("L", (w * 1, h * 1), 0)
            ImageDraw.Draw(img).line(pts, fill=255, width=2)
            out.append({"region": region, "points": pts, "wire": np.asarray(img) > 0, "tone": float(rng.choice([0.03, 0.6])), "size_px": size_px})
    return out


def part_thin(ctx, ids: list[str]) -> None:
    out = ctx.out / "thin.jsonl"
    done = R.done_photos(out)
    other = {name: O.Ym(ctx.out / f"ym-thin-{name}", ctx.ym.data, ctx.ym.threads) for name in ("copy", "diff")}
    for pid in ids:
        if pid in done:
            continue
        t0 = time.perf_counter()
        x, cm, fm = ctx.linear(pid)
        h, w = x.shape[:2]
        L = max(h, w)
        wires = thin_wires(x, pid, 8)
        if not wires or wires[0]["size_px"] < 5:
            continue
        d = ctx.work / f"thin-{pid}"
        _, gt = ctx.render_clean(f"thin-{pid}", x, cm, fm)
        comp_x = x.copy()
        for it in wires:
            comp_x[it["wire"]] = it["tone"] * C.EXPOSE
        dng, comp = comp_render(ctx, f"thin-{pid}", comp_x, cm, fm)
        removals, holes = [], []
        for i, it in enumerate(wires):
            strokes = [{"size": round(it["size_px"] / L, 6), "hardness": 1.0, "erase": False,
                        "points": [[round((p[0] + 0.5) / w, 6), round((p[1] + 0.5) / h, 6)] for p in it["points"]]}]
            removals.append(O.brush_removal(i + 1, strokes, "heal"))
            holes.append(O.painted(strokes, (h, w)))
        res, refused = {}, {}
        for name, ym in (("now", ctx.ym), ("copy", other["copy"]), ("diff", other["diff"])):
            res[name], refused[name], _, _ = O.render_with_refusals(ym, dng, d / "r-node", removals)
        lp = ctx.lpips()
        for i, (it, H) in enumerate(zip(wires, holes)):
            if any((i + 1) in r for r in refused.values()):
                continue
            box = R.crop_box(H)
            y0, y1, x0, x1 = box
            allowed = O.filled_area(H, O.thickness(H[y0:y1, x0:x1]), L)
            row = {"photo": pid, "item": f"{pid}-wire{i}", "region": it["region"], "t_over_L": O.thickness(H[y0:y1, x0:x1]) / L, "m": {}}
            for name in res:
                # other wires' fills are not this one's: outside this hole's area the composite stands
                q = R.measure(np.where(allowed[..., None], res[name], comp), comp, gt, H, allowed, lp, box)
                q["hole_rmse8"] = float(np.sqrt(np.mean((O.to8(res[name][H]).astype(float) - O.to8(gt[H])) ** 2)))
                row["m"][name] = q
            same = lambda a: np.array_equal(res["now"][H], res[a][H])
            row["now_is"] = "both" if same("copy") and same("diff") else "copy" if same("copy") else "diffusion" if same("diff") else "other"
            R.save_crops(ctx.out / "crops" / row["item"], box, H, gt=gt, comp=comp, copy=res["copy"], diff=res["diff"])
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
        shutil.rmtree(d, ignore_errors=True)
        print(pid, f"{time.perf_counter() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Refused removals, each rendered again alone in the node
# ---------------------------------------------------------------------------------------------------------------


def alone(ctx, dng: Path, d: Path, removal: dict, comp, gt, H, allowed, lp, box) -> tuple[dict, dict]:
    """One removal by itself on the same composite: the numbers of every method that is made, and the refusals."""
    made, refused = {}, {}
    for m in ("auto", "heal", "fill"):
        res, no, _, _ = O.render_with_refusals(ctx.ym, dng, d / "r-node", O.with_method([removal], m))
        refused[m] = no.get(removal["id"])
        if not refused[m]:
            made[m] = R.measure(res, comp, gt, H, allowed, lp, box)
    return made, refused


def part_refused(ctx, ids: list[str]) -> None:
    """Every row of classes.jsonl and skin.jsonl with a refusal, again with only its own removal: `<out>/refused.jsonl`."""
    rows = [r for name in ("classes", "skin") for r in R.load(ctx.out / f"{name}.jsonl") if any(r["refused"].values())]
    out = ctx.out / "refused.jsonl"
    done = {r["item"] for r in R.load(out)}
    objects = [tuple(l.split()) for l in (HERE / "or19-objects.tsv").read_text().splitlines() if not l.startswith("#")]
    faces = {f["id"]: f for f in json.loads((HERE / "or19-skin.json").read_text())["faces"]}
    for r in rows:
        if r["item"] in done or (ids and r["photo"] not in ids):
            continue
        pid = r["photo"]
        x, cm, fm = ctx.linear(pid)
        h, w = x.shape[:2]
        L = max(h, w)
        if "face" in r:
            face = faces[r["face"]]
            fw = face["face_width"] * (face["crop"][2] - face["crop"][0]) * w
            items = [C.skin_item(x, f"{pid}-{face['id']}", k, frame_point(face, at), fw) for k, at in face["marks"].items()]
            removals = skin_removals(items, (h, w))
        else:
            group = ["large"] if r["cls"] == "large" else R.CLASSES_A
            items = C.class_items(x, pid, objects, ctx.testdata / "removal-bench", group)
            removals = [O.brush_removal(i + 1, it.strokes) for i, it in enumerate(items)]
        i = next(n for n, it in enumerate(items) if it.id == r["item"])
        it, t = items[i], None
        t = O.thickness(it.H[np.ix_(it.H.any(1), it.H.any(0))])
        d = ctx.work / f"refused-{r['item']}"
        _, gt = ctx.render_clean(f"refused-{r['item']}", x, cm, fm)
        dng, comp = comp_render(ctx, f"refused-{r['item']}", C.composite(x, items), cm, fm)
        allowed = O.filled_area(it.H, t, L)
        made, refused = alone(ctx, dng, d, removals[i], comp, gt, it.H, allowed, ctx.lpips(), R.crop_box(it.H))
        with open(out, "a") as f:
            f.write(json.dumps({"item": r["item"], "photo": pid, "cls": r["cls"], "with_others": r["refused"], "alone": refused, "m": made,
                                "others": len(items) - 1}) + "\n")
        shutil.rmtree(d, ignore_errors=True)
        print(r["item"], refused, flush=True)
