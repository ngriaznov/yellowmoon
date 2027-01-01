#!/usr/bin/env python3
"""Builds the pages of design/perspective/html/pages/ (task PC-02). The app's own DOM and CSS (base/, taken by capture/capture.mjs)
with real photos: the corrected pictures are the maths of docs/40 section 2 (geometry.py) applied to renders by `ym`.
Run: python3 -I build.py --renders DIR   (numpy, scipy, Pillow, bs4). Without --renders the pictures in assets/ are kept.
Design tooling only, not product code."""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
import numpy as np
from bs4 import BeautifulSoup
from PIL import Image
from geometry import Corr, solve, resolve_roll

AS = "../assets/"
ap = argparse.ArgumentParser()
ap.add_argument("--renders", help="folder with church_full.jpg, kitchen_full.jpg and tower_full.jpg")
ARGS = ap.parse_args()
PANELS = json.load(open(os.path.join(HERE, "base", "panels.json")))
Image.MAX_IMAGE_PIXELS = None

# The lines, in pixels of the photo at 2400 px wide (kitchen) or 2400 x 3600 (church): rough ends placed by eye on an edge,
# then moved onto the edge's strongest gradient by refine.py.
CHURCH = {"W": 2400, "H": 3600, "f35": 35, "file": "church_full.jpg",
          "V1": ((368.7, 1080.3), (300.1, 2059.4)),      # the left side of the lancet window
          "V2": ((2143.1, 2060.2), (2185.9, 2729.9)),    # the right buttress against the sky
          "G": ((1653.4, 422.4), (1842.3, 1000.2)),      # the slope of the gable (the mistake of page 5)
          "L1": ((1074.9, 1668.2), (1969.7, 2076.2)),    # the string course under the rose window
          "L2": ((1149.7, 2995.9), (1499.6, 2968.8))}    # the top of the plinth
KITCHEN = {"W": 2400, "H": 1600, "f35": 27, "file": "kitchen_full.jpg",
           "V1": ((1507.2, 180.0), (1498.1, 620.0)), "V2": ((935.7, 160.0), (926.7, 470.0)),
           "L1": ((945.4, 82.4), (1690.1, 176.1)), "L2": ((1249.7, 625.5), (1779.6, 650.2))}


def solved(photo, names):
    return solve([("v" if n[0] == "V" else "l", *photo[n]) for n in names], photo["W"], photo["H"], photo["f35"])


def corr(photo, v=0.0, h=0.0, roll=0.0, amount=100, aspect=0):
    return Corr(photo["W"], photo["H"], photo["f35"], v, h, roll, amount, aspect)


# the tower's file lies on its side: it is turned upright (Rotate 90°) before anything else
TOWER = {"W": 2400, "H": 3600, "f35": 28, "file": "tower_full.jpg",
         "V1": ((523.2, 1834.2), (143.0, 3044.1)),      # the lit face of the left buttress, its right edge
         "V2": ((2102.5, 1857.7), (2380.5, 2659.8))}    # the right buttress against the window bay
CH_V = solved(CHURCH, ["V1", "V2"])                 # vertical +14.5, horizontal 0, straighten -0.3
KI = solved(KITCHEN, ["V1", "V2", "L1", "L2"])      # +0.2, +14.5, -1.4
ASKED = solved(TOWER, ["V1", "V2"])                 # vertical +50.1, straighten -1.1: past the limit
LIMIT = (30.0, 0.0, resolve_roll([("v", *TOWER["V1"]), ("v", *TOWER["V2"])], TOWER["W"], TOWER["H"], TOWER["f35"], 30.0, 0.0))  # straighten solved again
VALUES = {"church_two_vertical": [round(float(x), 2) for x in CH_V], "kitchen_four": [round(float(x), 2) for x in KI],
          "tower_two_vertical_unlimited": [round(float(x), 2) for x in ASKED], "tower_limit": [round(float(x), 2) for x in LIMIT]}

_cache = {}


def render(name):
    if name not in _cache:
        _cache[name] = Image.open(os.path.join(ARGS.renders, name)).convert("RGB")
    return _cache[name]


def picture(asset, photo, c, long_px):
    """The crop canvas as the viewport would show it, at the screen's own pixels."""
    path = os.path.join(HERE, "assets", asset)
    if ARGS.renders:
        src = render(photo["file"])
        small = src.resize((round(src.width * min(1, 2 * long_px / max(src.size))), round(src.height * min(1, 2 * long_px / max(src.size)))), Image.LANCZOS)
        Image.fromarray(c.warp(small, long_px)).save(path, quality=86)
    return AS + asset


def fit(cw, ch, photo):
    ar = photo["W"] / photo["H"]
    if ar >= cw / ch:
        return (0.0, (ch - cw / ar) / 2, cw, cw / ar)
    return ((cw - ch * ar) / 2, 0.0, ch * ar, ch)


def pct(n):
    return f"{n * 100:.3f}%"


def crop_html(pic, cell, rect, drawing, overlay):
    """CropOverlay.tsx's own markup. rect is the frame in canvas fractions; while drawing it has no handles."""
    px, py, pw, ph = pic
    cw, ch = cell
    rx, ry, rw, rh = rect
    handles = ""
    if not drawing:
        atl, att = px <= 0.5 and rx <= 5e-4, py <= 0.5 and ry <= 5e-4
        atr, atb = px + pw >= cw - 0.5 and rx + rw >= 0.9995, py + ph >= ch - 0.5 and ry + rh >= 0.9995
        for n in ["nw", "n", "ne", "e", "se", "s", "sw", "w"]:
            x = 0 if "w" in n else 1 if "e" in n else 0.5
            y = 0 if "n" in n else 1 if "s" in n else 0.5
            st = f"left:{pct(x)};top:{pct(y)};"
            if "w" in n and atl: st += "margin-left:0;"
            if "e" in n and atr: st += "margin-left:calc(var(--crop-handle) * -1);"
            if "n" in n and att: st += "margin-top:0;"
            if "s" in n and atb: st += "margin-top:calc(var(--crop-handle) * -1);"
            handles += f'<button type="button" class="ym-crop__handle" style="{st}"></button>'
    return (f'<div class="ym-crop{" pc-drawing" if drawing else ""}">'
            f'<div class="ym-crop__image" style="left:{pct(px / cw)};top:{pct(py / ch)};width:{pct(pw / cw)};height:{pct(ph / ch)}">'
                        f'<div class="ym-crop__frame" style="left:{pct(rx)};top:{pct(ry)};width:{pct(rw)};height:{pct(rh)}">{handles}</div></div>'
            f'<svg class="pc-svg" viewBox="0 0 {cw} {ch}">{overlay}</svg></div>')


def to_cell(c, pic, p):
    f = c.canvas_frac(p)
    return (pic[0] + f[0] * pic[2], pic[1] + f[1] * pic[3])


def line_svg(a, b, kind="vertical", state="", ends=(True, True)):
    d = f'M{a[0]:.1f} {a[1]:.1f}L{b[0]:.1f} {b[1]:.1f}'
    r = 9 if state == "selected" else 6
    out = f'<g class="{"pc-" + state if state else ""}"><path class="pc-case" d="{d}"/><path class="pc-line" data-kind="{kind}" d="{d}"/>'
    for p, on in zip((a, b), ends):
        if on:
            out += f'<circle class="pc-end" cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="{r}"/><circle class="pc-endcase" cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="{r + 2.5}"/>'
    return out + "</g>"


def largest_frac(c, ratio):
    x, y, w, h = c.largest(ratio)
    return (x / c.cw, y / c.ch, w / c.cw, h / c.ch)


META = {"church": ("DSCF0076", "Fujifilm X100VI · DSCF0076 · ISO 125 · 1/110 · f/2.8", 2, CHURCH),
        "kitchen": ("DSCF6490", "Fujifilm X-E1 · DSCF6490 · ISO 500 · 1/38 · f/2.8", 3, KITCHEN),
        "tower": ("DSCF8848", "Fujifilm X70 · DSCF8848 · ISO 6400 · 1/13 · f/2.8", 4, TOWER)}


def app_page(name, which, state, pic_asset, c, rect, drawing=False, lines="", size=1440):
    """One screen: the captured app with this photo, this panel state and this crop layer."""
    photo = META[which][3]
    soup = BeautifulSoup(open(os.path.join(HERE, "base", f"crop-{size}.html")).read(), "html.parser")
    for t in soup(["script", "link", "style"]):
        t.decompose()
    for href in ("../base/app.css", "../pc.css"):
        soup.head.append(soup.new_tag("link", rel="stylesheet", href=href))
    soup.select_one(".ym-brand-name").string = "Buildings"
    soup.select_one(".ym-brand-sub").string = "2026-10-04 · 8 photos"
    cell = (1040, 693.328) if size == 1440 else (780, 520)
    pic = fit(*cell, photo)
    long_px = round(max(pic[2], pic[3]) * 2)
    src = picture(pic_asset, photo, c, long_px)
    zoom = round(pic[3] * 2 / (c.ch * (render(photo["file"]).height / photo["H"])) * 100) if ARGS.renders else None
    zooms = os.path.join(HERE, "assets", "zoom.json")
    z = json.load(open(zooms)) if os.path.exists(zooms) else {}
    if zoom:
        z[name] = zoom
        json.dump(z, open(zooms, "w"), indent=1)
    for node in soup.find_all(string=lambda s: s and s.startswith("Fit ")):
        node.replace_with(f"Fit {z.get(name, 24)}%")
    stem, camera, current, _ = META[which]
    soup.select_one(".ym-photo-cell__chip").string = "Signature · 100%"
    soup.select_one(".ym-photo-cell__camera").string = camera
    view = soup.select_one(".ym-photo-cell__view")
    view.clear()
    view["class"] = view["class"] + ["pc-ground"]
    px, py, pw, ph = pic
    place = f"left:{pct(px / cell[0])};top:{pct(py / cell[1])};width:{pct(pw / cell[0])};height:{pct(ph / cell[1])}"
    view.append(BeautifulSoup(f'<img class="pc-photo" alt="" src="{src}" style="{place}">', "html.parser"))
    overlay = soup.select_one(".ym-crop").parent
    soup.select_one(".ym-crop").replace_with(BeautifulSoup(crop_html(pic, cell, rect, drawing, lines), "html.parser"))
    items = soup.select(".ym-filmstrip__item")
    for i, it in enumerate(items):
        if i >= 8:
            it.decompose()
            continue
        it.select_one("img")["src"] = AS + f"thumb{i + 1}.jpg"
        it.select_one("img").attrs.pop("loading", None)
        it.select_one("button")["aria-current"] = "true" if i == current else "false"
        dot = it.select_one(".ym-filmstrip__picked")
        if dot:
            dot.extract()
        if i in (1, 2, 3):
            it.select_one("button").append(BeautifulSoup('<span class="ym-filmstrip__picked"></span>', "html.parser"))
    soup.select_one(".ym-filmstrip__caption").string = f"{current + 1} of 8 · 3 picked"
    soup.select_one("aside.ym-tools").replace_with(BeautifulSoup(PANELS[state], "html.parser"))
    write(name, str(soup))


def write(name, html):
    open(os.path.join(HERE, "pages", name + ".html"), "w").write(html if html.startswith("<!") else "<!doctype html>" + html)


# ------------------------------------------------------------------------------------------------------------------- the screens
flat_ch = corr(CHURCH)
full = (0, 0, 1, 1)


def page_rest():
    app_page("01", "church", "rest", "church-rest.jpg", flat_ch, full)


def page_drag():
    c = flat_ch
    pic = fit(1040, 693.328, CHURCH)
    end, start = CHURCH["V1"]
    p, q = to_cell(c, pic, end), to_cell(c, pic, start)
    # the magnifier: 168 px across, 100 % (one pixel of the photo to one pixel of the screen), up and to the left of the pointer
    R, mx, my = 84, p[0] - 130, p[1] - 92
    if ARGS.renders:
        src = render(CHURCH["file"])
        k = src.width / CHURCH["W"]
        x, y = end[0] * k, end[1] * k
        src.crop((round(x) - 168, round(y) - 168, round(x) + 168, round(y) + 168)).save(os.path.join(HERE, "assets", "lens.jpg"), quality=92)
    d = np.array(start) - np.array(end)
    d = d / np.linalg.norm(d) * R
    cross = lambda x, y, a, b: "".join(f'<path class="pc-case" style="stroke-width:{w1}" d="{dd}"/><path class="pc-line" style="stroke-width:{w2}" d="{dd}"/>'
                                       for w1, w2 in [(a, b)]
                                       for dd in [f"M{x - 13} {y}h8M{x + 5} {y}h8M{x} {y - 13}v8M{x} {y + 5}v8"])
    o = line_svg(q, p, ends=(True, False)) + cross(p[0], p[1], 4, 1.5)
    o += (f'<defs><clipPath id="lens"><circle cx="{mx:.1f}" cy="{my:.1f}" r="{R}"/></clipPath></defs>'
          f'<g clip-path="url(#lens)"><image href="{AS}lens.jpg" x="{mx - R:.1f}" y="{my - R:.1f}" width="{2 * R}" height="{2 * R}"/>'
          f'<path class="pc-case" style="stroke-width:3" d="M{mx:.1f} {my:.1f}l{d[0]:.1f} {d[1]:.1f}"/><path class="pc-line" style="stroke-width:1" d="M{mx:.1f} {my:.1f}l{d[0]:.1f} {d[1]:.1f}"/>'
          + cross(round(mx, 1), round(my, 1), 3, 1) +
          f'</g><circle class="pc-lens-out" cx="{mx:.1f}" cy="{my:.1f}" r="{R + 2}"/><circle class="pc-lens-rim" cx="{mx:.1f}" cy="{my:.1f}" r="{R}"/>')
    app_page("02", "church", "lines", "church-rest.jpg", c, full, True, o)


def lines_on(c, pic, photo, names, selected=()):
    return "".join(line_svg(to_cell(c, pic, photo[n][0]), to_cell(c, pic, photo[n][1]), "vertical" if n[0] == "V" else "level",
                            "selected" if n in selected else "") for n in names)


def page_placed():
    c = corr(CHURCH, *CH_V)
    pic = fit(1040, 693.328, CHURCH)
    app_page("03", "church", "placed", "church-placed.jpg", c, largest_frac(c, 2 / 3), True, lines_on(c, pic, CHURCH, ["V1", "V2"]))


def page_four():
    c = corr(KITCHEN, *KI)
    pic = fit(1040, 693.328, KITCHEN)
    app_page("04", "kitchen", "four", "kitchen-four.jpg", c, largest_frac(c, 1.5), True, lines_on(c, pic, KITCHEN, ["V1", "V2", "L1", "L2"]))


def page_cross():
    c = corr(CHURCH, *CH_V)
    pic = fit(1040, 693.328, CHURCH)
    (g0, g1), (v0, v1) = CHURCH["G"], CHURCH["V2"]
    a, b, d, e = map(np.array, (g0, g1, v0, v1))
    t = np.linalg.solve(np.array([b - a, d - e]).T, d - a)
    meet = a + t[0] * (b - a)
    m = to_cell(c, pic, meet)
    o = lines_on(c, pic, CHURCH, ["V1", "V2"], ("V1",))
    for s, t_ in ((g1, meet), (v0, meet)):
        p, q = to_cell(c, pic, s), to_cell(c, pic, t_)
        o += f'<path class="pc-extend" d="M{p[0]:.1f} {p[1]:.1f}L{q[0]:.1f} {q[1]:.1f}"/>'
    o += line_svg(to_cell(c, pic, g0), to_cell(c, pic, g1), "vertical", "refused")
    o += f'<path class="pc-cross" d="M{m[0] - 6:.1f} {m[1] - 6:.1f}l12 12M{m[0] + 6:.1f} {m[1] - 6:.1f}l-12 12"/>'
    app_page("05", "church", "cross", "church-placed.jpg", c, largest_frac(c, 2 / 3), True, o)


def page_limit(size=1440, name="06"):
    c = corr(TOWER, *LIMIT)
    pic = fit(*((1040, 693.328) if size == 1440 else (780, 520)), TOWER)
    app_page(name, "tower", "limit", f"tower-limit-{size}.jpg", c, largest_frac(c, 2 / 3), True, lines_on(c, pic, TOWER, ["V1", "V2"]), size)


# --------------------------------------------------------------------------------------------------------------------- the sheets
def sheet(name, title, lead, body):
    write(name, f'<!doctype html><html lang="en" class="dark" data-theme="dark"><head><meta charset="utf-8"><link rel="stylesheet" href="../base/app.css">'
                f'<link rel="stylesheet" href="../pc.css"><style>html,body{{height:auto!important;overflow:visible!important;background:#0f0f10!important}}</style></head>'
                f'<body><div class="pc-sheet"><h1>{title}</h1><p class="pc-lead">{lead}</p>{body}</div></body></html>')


def card_of(state):
    return str(BeautifulSoup(PANELS[state], "html.parser").select("section.ym-card")[1])


def sheet_states():
    app_page("07a", "church", "rest", "church-rest-1180.jpg", flat_ch, full, size=1180)
    page_limit(1180, "07b")
    mp = os.path.join(HERE, "assets", "panel-heights.json")
    h = json.load(open(mp)) if os.path.exists(mp) else None
    box = lambda t, s: f'<div class="pc-col"><h2>{t}</h2><aside class="ym-tools pc-cardbox" data-panel="crop">{card_of(s)}</aside></div>'
    body = f'<div class="pc-row" style="gap:48px">{box("At rest", "rest")}{box("Draw lines on, no line yet", "lines")}</div>'
    body += f'<div class="pc-row" style="gap:48px">{box("Filled in by two lines", "placed")}{box("At the limit", "limit")}</div>'
    if h:
        a, b = h["1180-rest"], h["1180-limit"]
        note = (f'At 1180 × 760 the cards have {a["client"]} px to scroll in and hold {a["scroll"]} px: {a["scroll"] - a["client"]} px are below the fold at rest, '
                f'{b["scroll"] - b["client"]} px with the limit note. Title block {a["title"]} px, Frame {a["frame"]} px, Perspective {a["persp"]} px '
                f'({b["persp"]} px with the note). At 1440 × 900: {h["1440-rest"]["client"]} px for {h["1440-rest"]["scroll"]} px.')
        fig = lambda f, t: f'<figure class="pc-fig pc-col"><img src="{AS}{f}"><figcaption><b>{t}</b></figcaption></figure>'
        body += f'<h2>1180 × 760, the smallest window: what scrolls</h2><p class="pc-lead">{note}</p><div class="pc-row">'
        body += fig("s1180-rest.jpg", "At rest, not scrolled") + fig("s1180-limit.jpg", "At the limit, scrolled to the end") + "</div>"
    sheet("07", "The Perspective card in every state", "The app’s own Card, Button, Slider, ResetLink, KeyHint and RowNote. A changed slider shows its Reset, so no state moves the rows; a note adds its own lines under Draw lines.", body)


def sheet_compare():
    cases = [("a", "Before", "As taken. The walls lean in.", flat_ch),
             ("b", "Full correction", f"Vertical {CH_V[0]:+.1f}°, Straighten {CH_V[2]:+.1f}°, Amount 100 %.".replace("-", "−"), corr(CHURCH, *CH_V)),
             ("c", "Amount 80 %", "The same two angles, four fifths of them. The walls still lean a little.", corr(CHURCH, *CH_V, amount=80)),
             ("d", "Aspect +12", "Full correction, then taller by 9 % and narrower by 8 %.", corr(CHURCH, *CH_V, aspect=12))]
    top, bottom = "", ""
    for key, title, text, c in cases:
        src = picture(f"cmp-{key}.jpg", CHURCH, c, 940)
        x, y, w, h = largest_frac(c, 2 / 3) if key != "a" else full
        ex = f"cmp-{key}-out.jpg"
        if ARGS.renders:
            im = Image.open(os.path.join(HERE, "assets", f"cmp-{key}.jpg"))
            im.crop((round(x * im.width), round(y * im.height), round((x + w) * im.width), round((y + h) * im.height))).resize((620, 930), Image.LANCZOS).save(os.path.join(HERE, "assets", ex), quality=85)
        frame = (f'<div style="position:relative;display:inline-block;line-height:0"><img src="{src}" style="height:450px;width:300px;border:0">'
                 f'<div style="position:absolute;left:{pct(x)};top:{pct(y)};width:{pct(w)};height:{pct(h)};border:1px solid #fff;box-shadow:0 0 0 1px #000a"></div></div>')
        top += f'<figure class="pc-fig pc-col">{frame}<figcaption><b>{title}</b>{text}</figcaption></figure>'
        bottom += f'<figure class="pc-fig pc-col"><img src="{AS}{ex}" style="width:300px;height:450px"><figcaption><b>{title}: the exported photo</b>{"The whole photo." if key == "a" else f"The largest 2:3 frame, {round(h * c.ch / CHURCH["H"] * 100)} % of the photo’s height."}</figcaption></figure>'
    sheet("08", "What happens to the photo", "One photo (35 mm equivalent), computed with docs/40 section 2. Above: the corrected photo on its canvas, the paper colour where there is no photo, with the frame. Below: what is exported.",
          f'<div class="pc-row">{top}</div><div class="pc-row">{bottom}</div>')


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "pages"), exist_ok=True)
    for f in (page_rest, page_drag, page_placed, page_four, page_cross, page_limit, sheet_states, sheet_compare):
        f()
    json.dump(VALUES, open(os.path.join(HERE, "assets", "values.json"), "w"), indent=1)
    print(json.dumps(VALUES))
