"""Tables of the results of `or19_run.py`: medians, worst cases, what passes the starting thresholds, and whether Auto's rule
picked the better method. `python3 -I tools/eval/removal/or19_report.py <out dir>` prints Markdown."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

#: The starting proposals of docs/37 section 9.1 (not gates): |rim error| under 0.1 stop, texture and seam ratios 0.8 to 1.25.
RIM_STOPS, BAND = 0.1, (0.8, 1.25)
METHODS = ("auto", "heal", "fill")


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []


def values(q: dict) -> dict:
    return {"lpips": q["hole_lpips"], "rim": abs(q["rim_log2_err"]), "de": q["rim_de00"],
            "tex": q["tex_ratio"] / max(q["tex_ratio_gt"], 1e-9), "seam": q["seam_ratio"]}


def passes(v: dict) -> bool:
    return v["rim"] < RIM_STOPS and BAND[0] <= v["tex"] <= BAND[1] and BAND[0] <= v["seam"] <= BAND[1]


def summary(rows: list[dict], method: str) -> str | None:
    vs = [values(r["m"][method]) for r in rows if method in r["m"]]
    if not vs:
        return None
    a = {k: np.array([v[k] for v in vs]) for k in vs[0]}
    within = lambda x: np.mean((x >= BAND[0]) & (x <= BAND[1]))
    return (f"{len(vs)} | {np.median(a['lpips']):.3f} / {np.quantile(a['lpips'], 0.9):.3f} / {a['lpips'].max():.3f} "
            f"| {np.median(a['rim']):.3f} / {np.quantile(a['rim'], 0.9):.3f} / {a['rim'].max():.3f} "
            f"| {np.median(a['de']):.2f} / {a['de'].max():.1f} "
            f"| {np.median(a['tex']):.2f} ({100 * within(a['tex']):.0f}%) | {np.median(a['seam']):.2f} ({100 * within(a['seam']):.0f}%) "
            f"| {100 * np.mean([passes(v) for v in vs]):.0f}%")


HEAD = ("| {0} | method | n | hole LPIPS med / p90 / worst | rim error, stops med / p90 / worst | rim dE00 med / worst "
        "| texture vs truth med (in band) | seam med (in band) | all three |\n|---|---|---|---|---|---|---|---|---|")


def table(rows: list[dict], key: str, title: str) -> str:
    out = [HEAD.format(title)]
    for k in sorted({r[key] for r in rows}):
        sub = [r for r in rows if r[key] == k]
        for m in METHODS:
            s = summary(sub, m)
            if s:
                out.append(f"| {k} | {m} | {s} |")
        s = summary([dict(r, m={"before": r["before"]}) for r in sub if "before" in r], "before")
        if s:
            out.append(f"| {k} | untouched | {s} |")
    return "\n".join(out)


def choice(rows: list[dict], margin: float = 0.05) -> str:
    """Where both forced methods were made: how often Auto's choice is worse than the other by more than `margin` of LPIPS."""
    out = ["| class | Auto chose | both made | other better by > 0.05 LPIPS | Auto's better by > 0.05 | median LPIPS Auto - other |",
           "|---|---|---|---|---|---|"]
    for k in sorted({r["cls"] for r in rows}):
        for chose, other in (("heal", "fill"), ("fill", "heal")):
            d = [r["m"][chose]["hole_lpips"] - r["m"][other]["hole_lpips"] for r in rows
                 if r["cls"] == k and r.get("auto", r.get("auto_is")) == chose and chose in r["m"] and other in r["m"]]
            if d:
                d = np.array(d)
                out.append(f"| {k} | {chose} | {len(d)} | {int((d > margin).sum())} | {int((d < -margin).sum())} | {np.median(d):+.3f} |")
    return "\n".join(out)


def refusals_alone(rows: list[dict], again: list[dict]) -> str:
    """Each refused removal rendered again with no other removal in the node."""
    out = ["| class | method | refused with others in the node | of those, refused alone too | made alone: median / worst hole LPIPS |", "|---|---|---|---|---|"]
    for k in sorted({r["cls"] for r in again}):
        for m in METHODS:
            sub = [r for r in again if r["cls"] == k and r["with_others"].get(m)]
            if not sub:
                continue
            v = [r["m"][m]["hole_lpips"] for r in sub if m in r["m"]]
            made = f"{np.median(v):.3f} / {max(v):.3f}" if v else "none"
            out.append(f"| {k} | {m} | {len(sub)} | {sum(1 for r in sub if r['alone'].get(m))} | {made} |")
    return "\n".join(out)


def refusals(rows: list[dict]) -> str:
    out = ["| class | method | refused (with the other removals) | of |", "|---|---|---|---|"]
    for k in sorted({r["cls"] for r in rows}):
        sub = [r for r in rows if r["cls"] == k]
        for m in METHODS:
            n = sum(1 for r in sub if r["refused"].get(m))
            if n:
                out.append(f"| {k} | {m} | {n} | {len(sub)} |")
    return "\n".join(out)


def leaks(rows: list[dict]) -> str:
    worst = {m: max((r["leak"][m] for r in rows), default=0) for m in METHODS}
    return f"pixels changed outside the filled area, worst composite: {worst}"


#: A hole nearer than this (fraction of the long edge) to another removal's hole, or to the photo's edge, is reported apart:
#: the built node darkens such holes (`or19_near.py`).
NEAR = 0.01


def isolated(row: dict, gaps: dict) -> bool:
    g = gaps.get(row["item"])
    if g is None:
        raise KeyError(f"no distance for {row['item']}: run or19_gaps.py")
    return (g["gap"] is None or g["gap"] >= NEAR) and g["edge"] >= NEAR


def split(rows: list[dict], gaps: dict) -> list[tuple[str, list[dict]]]:
    """`(label, rows)` for the isolated holes and for the others (one unlabelled group when no distances are known)."""
    if not gaps:
        return [("", rows)]
    a = [r for r in rows if isolated(r, gaps)]
    b = [r for r in rows if not isolated(r, gaps)]
    return [(f"isolated: {len(a)}", a)] + ([(f"a neighbour or the edge within {NEAR} L: {len(b)}", b)] if b else [])


def dust(rows: list[dict]) -> str:
    out = ["| region | method | n | level error, stops med / p90 / worst | under 0.0072 (0.5 %) | variance ratio med | >= 0.95 |", "|---|---|---|---|---|---|---|"]
    for region in sorted({r["region"] for r in rows}):
        sub = [r for r in rows if r["region"] == region]
        for m in ("before", "auto", "heal", "fill"):
            vs = [r["before"] if m == "before" else r["m"].get(m) for r in sub]
            vs = [v for v in vs if v]
            if not vs:
                continue
            lv, var = np.abs([v["level"] for v in vs]), np.array([v["var"] for v in vs])
            out.append(f"| {region} | {m} | {len(vs)} | {np.median(lv):.4f} / {np.quantile(lv, 0.9):.4f} / {lv.max():.3f} "
                       f"| {100 * np.mean(lv <= 0.0072):.0f}% | {np.median(var):.2f} | {100 * np.mean(var >= 0.95):.0f}% |")
    ch = [r.get("auto_is") for r in rows]
    out.append(f"\nAuto took: {({k: ch.count(k) for k in set(ch)})}; refused: {sum(1 for r in rows if r['refused'].get('auto'))}; "
               f"spot diameter over L below 0.0015: {sum(1 for r in rows if r['diam_over_L'] < 0.0015)} of {len(rows)}")
    return "\n".join(out)


def skin(rows: list[dict]) -> str:
    out = ["| tone (by eye) | method | n | hole dE00 med / worst | rim dE00 worst | rim error, stops worst | texture vs truth worst low | seam worst high | hole LPIPS med / worst |",
           "|---|---|---|---|---|---|---|---|---|"]
    order = ["light", "intermediate", "tan", "brown", "dark"]
    for tone in [t for t in order if any(r["tone"] == t for r in rows)]:
        sub = [r for r in rows if r["tone"] == tone]
        for m in METHODS:
            vs = [r["m"][m] for r in sub if m in r["m"]]
            if not vs:
                continue
            v = [values(q) for q in vs]
            out.append(f"| {tone} | {m} | {len(vs)} | {np.median([q['hole_de00'] for q in vs]):.2f} / {max(q['hole_de00'] for q in vs):.1f} "
                       f"| {max(x['de'] for x in v):.1f} | {max(x['rim'] for x in v):.3f} | {min(x['tex'] for x in v):.2f} | {max(x['seam'] for x in v):.2f} "
                       f"| {np.median([x['lpips'] for x in v]):.3f} / {max(x['lpips'] for x in v):.3f} |")
    src = [r["source"] for r in rows if "source" in r and r["source"]["score"] > 0.6]
    out.append(f"\nHeal source located (match score > 0.6) for {len(src)} of {len(rows)} marks; source pixels on eyes, brows or lips boxes: "
               f"{sum(s['on_eyes_brows_lips'] > 0.02 for s in src)} marks over 2 %; outside the face box: {sum(s['outside_face_box'] > 0.02 for s in src)} over 2 %.")
    hit = {m: sum(1 for r in rows if any(r["touched"][m].values())) for m in METHODS if rows and m in rows[0]["touched"]}
    out.append(f"Marks whose render changed a pixel of an eye, brow or lip box: {hit}")
    return "\n".join(out)


def thin(rows: list[dict], better: float = 0.9) -> str:
    """Copy against diffusion on wires under 0.0015 L, by the hole's RMSE in 8-bit codes."""
    out = ["| region | n | product takes copy / diffusion | copy clearly better (RMSE under 0.9 x) | diffusion clearly better | product took the clearly worse one | median RMSE copy / diffusion / product |", "|---|---|---|---|---|---|---|"]
    for region in sorted({r["region"] for r in rows}):
        sub = [r for r in rows if r["region"] == region]
        c = np.array([r["m"]["copy"]["hole_rmse8"] for r in sub])
        d = np.array([r["m"]["diff"]["hole_rmse8"] for r in sub])
        n = np.array([r["m"]["now"]["hole_rmse8"] for r in sub])
        cb, db = c < better * d, d < better * c
        took = np.array([r["now_is"] for r in sub])
        wrong = int(((took == "copy") & db).sum() + ((took == "diffusion") & cb).sum())
        out.append(f"| {region} | {len(sub)} | {int((took == 'copy').sum())} / {int((took == 'diffusion').sum())} | {int(cb.sum())} | {int(db.sum())} | {wrong} "
                   f"| {np.median(c):.2f} / {np.median(d):.2f} / {np.median(n):.2f} |")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    out = Path(argv[0])
    gaps = json.loads((out / "gaps.json").read_text()) if (out / "gaps.json").exists() else {}
    again = load(out / "refused.jsonl")
    rows = load(out / "classes.jsonl")
    if rows:
        print(f"## Paste and recover ({len(rows)} composites, {len({r['photo'] for r in rows})} photos)\n")
        print(refusals(rows) + "\n")
        print(leaks(rows) + "\n")
        for label, sub in split(rows, gaps):
            print(f"### {label}\n\n" + table(sub, "cls", "class") + "\n\n" + choice(sub) + "\n")
    rows = load(out / "thin.jsonl")
    if rows:
        print(f"## Wires under 0.0015 L ({len(rows)}, {len({r['photo'] for r in rows})} photos)\n")
        print(thin(rows) + "\n")
    rows = load(out / "dust.jsonl")
    if rows:
        print(f"## Dust ({len(rows)} particles, {len({r['photo'] for r in rows})} photos)\n")
        print(leaks(rows) + "\n")
        for label, sub in split(rows, gaps):
            print(f"### {label}\n\n" + dust(sub) + "\n")
    rows = load(out / "skin.jsonl")
    if rows:
        print(f"## Skin ({len(rows)} marks, {len({r['face'] for r in rows})} faces)\n")
        print(refusals(rows) + "\n" + leaks(rows) + "\n")
        for label, sub in split(rows, gaps):
            print(f"### {label}\n\n" + skin(sub) + "\n")
            for k in sorted({r["cls"] for r in sub}):
                print(table([r for r in sub if r["cls"] == k], "cls", "mark") + "\n")
            print(choice(sub) + "\n")
    if again:
        print("## Refused removals rendered again alone\n\n" + refusals_alone(rows, again))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
