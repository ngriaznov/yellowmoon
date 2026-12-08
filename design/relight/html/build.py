#!/usr/bin/env python3
"""Builds the pages of design/relight/html/pages/ (tasks RL-03 and RL-03b). Same method as design/blur/html/build.py: the app's captured DOM and CSS (design/nodes/html/pages/,
imported through the Colour Uniform, skin and mixers builders), the graph and the panel rebuilt from the app's own classes. It adds the Relight node (kind `relight`,
docs/36). The pictures are the synthetic scenes of relight_demo.py with the maths of docs/36 section 4 applied by relight_ref.py. Run: python3 build.py (needs bs4). Not product code.
"""
import importlib.util
import json
import math
import os
import re
import sys

from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "colour-uniform", "html"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "skin", "html"))
spec = importlib.util.spec_from_file_location("cub", os.path.join(HERE, "..", "..", "colour-uniform", "html", "build.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
S, M = C.S, C.M
svg = M.svg
AS = "../assets/"
AS_DIR = os.path.join(HERE, "assets")
N = json.load(open(os.path.join(AS_DIR, "numbers.json")))
_PH = os.path.join(AS_DIR, "panel-heights.json")   # written by measure.mjs from the pages as they render at 1440 x 900 (0 on the first build)
PH = json.load(open(_PH)) if os.path.exists(_PH) else {}

RL_ICON = '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>'
M.ICON["relight"] = RL_ICON
CROSS = '<circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>'
LAYERS = '<path d="M12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83z"/><path d="M2 12a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 12"/>'
BULB = '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>'
INFO = C.INFO

TYPES = ["Directional", "Point", "Spot", "Fill"]
PERSON = '<circle cx="12" cy="7" r="4"/><path d="M5.5 21a6.5 6.5 0 0 1 13 0"/>'
DEPTH_ICON = '<line x1="4" x2="4" y1="20" y2="14"/><line x1="9" x2="9" y1="20" y2="8"/><line x1="14" x2="14" y1="20" y2="11"/><line x1="19" x2="19" y1="20" y2="4"/>'

TYPE_LINE = {"Directional": "The same light from one direction across the photo.", "Point": "A light at a point. It fades with distance.", "Spot": "A beam from one point to another.",
             "Fill": "Soft light from a whole side, like daylight from the sky or a window."}
STRENGTH_LINE = "Strength and colour are in the Light and Colour tabs."
TIPS = {
    "Azimuth": "Which way the light comes from, round the picture. 0° is the top.",
    "Elevation": "How high the light is. 0° skims the picture, 90° comes from the camera.",
    "Softness": "How softly the light wraps round surfaces.",
    "Height": "How far the light is in front of the surface.",
    "Reach": "How far the light reaches before it fades out.",
    "Beam angle": "How wide the beam opens.",
    "Beam edge": "How soft the edge of the beam is. 0 is a hard edge.",
    "Spread": "How far the light reaches round to surfaces that face away.",
    "Occlusion": "How much darker crevices and the space under things get.",
    "Radius": "How far a crevice looks for things above it.",
    "Pick position": "Click the photo to place the light. Esc stops.",
    "Pick target": "Click the photo to aim the beam. Esc stops.",
    "Show surface map": "Show which way each part of the photo faces.",
    "Show light": "Show where the light falls. White is full light.",
    "Light direction": "Drag the dot to move the light. Arrow keys move it 1°, Shift 10°.",
}


# ---------------------------------------------------------------------------------------------------------------- panel pieces
def segmented(labels, active, label):
    s = S.segmented(labels, active, 352, label)
    return s.replace("min-w-max flex-none", "flex-1")


def clone_toggle(label, icon, on, cls, aria=None):
    b = BeautifulSoup(M.FOOT, "html.parser").find("button")
    b.clear()
    b.append(BeautifulSoup(svg(icon, 16), "html.parser"))
    b.append(BeautifulSoup(f"<span>{label}</span>", "html.parser"))
    b["aria-pressed"] = "true" if on else "false"
    b["aria-describedby"] = ""
    b["data-state"] = "on" if on else "off"
    if aria:
        b["aria-label"] = aria
    if on:
        b["class"] = b.get("class", []) + [cls]
    if b.has_attr("aria-disabled"):
        del b["aria-disabled"]
    return str(b)


def direction_word(az):
    names = ["the top", "the upper right", "the right", "the lower right", "the bottom", "the lower left", "the left", "the upper left"]
    return names[int(((az % 360) + 22.5) // 45) % 8]


def ball_html(az, el, temp=0, focus=False, shot=None):
    """The light ball: the node's own shading as a picture, the puck at (sin az, -cos az) cos el of the radius, a dashed rim and a centre dot."""
    shot = shot or f"ball-{int(az)}-{int(el)}-{int(temp)}.png"
    r = 62.0
    px = 64 + math.sin(math.radians(az)) * math.cos(math.radians(el)) * r
    py = 64 - math.cos(math.radians(az)) * math.cos(math.radians(el)) * r
    puck = (
        f'<g transform="translate({px:.1f},{py:.1f})"><circle r="8" fill="none" stroke="#000" stroke-opacity=".55" stroke-width="5"/><circle r="8" fill="none" stroke="#fff" stroke-width="2.5"/><circle r="2.6" fill="#ffc20e"/></g>'
    )
    return (
        f'<div class="rl-ball" role="slider" tabindex="0" aria-label="Light direction" aria-valuetext="From {direction_word(az)}, {int(el)}° up" data-focus="{"true" if focus else "false"}">'
        f'<img alt="" src="{AS}{shot}"/>'
        '<svg viewBox="0 0 128 128" aria-hidden="true"><circle cx="64" cy="64" r="62.5" fill="none" stroke="#fff" stroke-opacity=".35" stroke-width="1.2" stroke-dasharray="2 4"/>'
        '<circle cx="64" cy="64" r="1.8" fill="#fff" fill-opacity=".55"/>'
        f'<path d="M64 64L{px:.1f} {py:.1f}" stroke="#fff" stroke-opacity=".45" stroke-width="1.2" stroke-dasharray="2 3"/>{puck}</svg></div>'
    )


def light_card(kind="Directional", az=315, el=45, temp=0, softness=20, height=25, reach=15, beam=50, beam_edge=40, spread=0, occ=60, radius=20, pick=None, pos_moved=False, tgt_moved=False,
               changed=False, focus=False, error=None):
    """The Light card of docs/36 section 2.2: the Type control, the type's own controls (Softness a row of its own for Directional, Point and Spot; Spread, Occlusion and
    Radius for Fill), the type's line and the line that points to the Light and Colour tabs. There is no Surface card and no Relief."""
    rows = ""
    if kind in ("Directional", "Fill"):
        shot = None if kind == "Directional" else f"ballf-{int(az)}-{int(el)}-{int(spread)}.png"
        what = f"From {direction_word(az)}"
        txt = f'<div class="rl-ballrow__text"><b>{what}</b>Drag the dot, or use the sliders. <kbd>←</kbd> <kbd>→</kbd> move it 1°, with Shift 10°.</div>'
        rows += f'<div class="rl-ballrow">{ball_html(az, el, temp, focus, shot)}{txt}</div>'
        d_az, d_el = (315, 45) if kind == "Directional" else (0, 0)
        rows += C.srow("Azimuth", az, 0, 359, d_az, f"{az}°")
        rows += C.srow("Elevation", el, 0, 90, d_el, f"{el}°")
        if kind == "Directional":
            rows += C.srow("Softness", softness, 0, 100, 20, f"{softness}")
        else:
            rows += C.srow("Spread", spread, 0, 100, 0, f"{spread}")
            rows += C.srow("Occlusion", occ, 0, 100, 60, f"{occ}")
            rows += C.srow("Radius", radius, 0, 100, 20, f"{radius}", disabled=(occ == 0))
    else:
        t1 = "Click the photo or drag the handle." if pick == "pos" else ("Moved from the start." if pos_moved else "Upper left of the photo.")
        rows += f'<div class="rl-pick">{clone_toggle("Pick position", CROSS, pick == "pos", "rl-pick-on")}<p>{t1}</p>{S.link_button("Reset") if pos_moved else ""}</div>'
        if kind == "Spot":
            t2 = "Click the photo or drag the handle." if pick == "tgt" else ("Moved from the start." if tgt_moved else "Lower right of the photo.")
            rows += f'<div class="rl-pick">{clone_toggle("Pick target", CROSS, pick == "tgt", "rl-pick-on")}<p>{t2}</p>{S.link_button("Reset") if tgt_moved else ""}</div>'
        rows += C.srow("Height", height, 0, 100, 25, f"{height}")
        rows += C.srow("Reach", reach, 0, 100, 15, f"{reach}")
        if kind == "Spot":
            rows += C.srow("Beam angle", beam, 10, 120, 50, f"{beam}°")
            rows += C.srow("Beam edge", beam_edge, 0, 100, 40, f"{beam_edge}")
        rows += C.srow("Softness", softness, 0, 100, 20, f"{softness}")
    err = ""
    if error:
        err = f'<div class="sk-note" role="note" style="margin-top:10px">{svg(INFO, 16)}<p>{error} {S.link_button("Try again")}</p></div>'
    note = f'<p class="ym-row-note" style="margin:8px 0 0">{TYPE_LINE[kind]}</p><p class="rl-strength">{STRENGTH_LINE}</p>{err}'
    reset = S.link_button("Reset") if changed else ""
    return (
        f'<section class="ym-card" data-last="false">{C.head_of("Light", None, "", reset)}<div class="rl-seg">{segmented(TYPES, TYPES.index(kind), "Light type")}</div>'
        f'<div class="sk-rows">{rows}</div>{note}</section>'
    )


def view_card(surface=False, light=False):
    t = clone_toggle("Show surface map", LAYERS, surface, "rl-view-on")
    u = clone_toggle("Show light", BULB, light, "rl-view-on")
    return f'<section class="ym-card" data-last="true">{C.head_of("View", None, "", "")}<div class="rl-views">{t}{u}</div></section>'


def relight_cards(kind="Directional", surface=False, light=False, **kw):
    return light_card(kind, **kw) + view_card(surface, light)


# the corrector's Light and Colour tabs on this node: its trims, built from the app's own row (docs/36 2.3)
def light_tab(ev=1.0):
    ev_s = f"{ev:+.1f} EV".replace("-", "−")
    exp = C.srow("Exposure trim", ev, -4, 4, 1.0, ev_s, bipolar=True) + C.srow("Contrast", 0, -100, 100, 0, "0", bipolar=True) + C.srow("Brightness", 0, -100, 100, 0, "0", bipolar=True)
    hdr = C.srow("Highlights", 0, -100, 100, 0, "0", bipolar=True) + C.srow("Shadows", 0, -100, 100, 0, "0", bipolar=True) + C.srow("White", 0, -100, 100, 0, "0", bipolar=True) + C.srow("Black", 0, -100, 100, 0, "0", bipolar=True)
    return (
        f'<section class="ym-card" data-last="false">{C.head_of("Exposure", None, "", "")}<div class="sk-rows">{exp}</div></section>'
        f'<section class="ym-card" data-last="true">{C.head_of("High dynamic range", None, "", "")}<div class="sk-rows">{hdr}</div></section>'
    )


def colour_tab(temp=0, tint=0):
    ts = lambda v: (f"{v:+d}".replace("-", "−") if v else "0")
    tt = C.srow("Temperature", temp, -100, 100, 0, ts(temp), bipolar=True) + C.srow("Tint", tint, -100, 100, 0, ts(tint), bipolar=True)
    bal = C.srow("Saturation", 0, -100, 100, 0, "0", bipolar=True)
    reset = S.link_button("Reset") if (temp or tint) else ""
    return (
        f'<section class="ym-card" data-last="false">{C.head_of("Temperature and tint", None, "", reset)}<div class="sk-rows">{tt}</div></section>'
        f'<section class="ym-card" data-last="true">{C.head_of("Colour balance", None, "", "")}<div class="sk-rows">{bal}</div>'
        '<p class="ym-row-note" style="margin:8px 0 0">The Colour warp card follows.</p></section>'
    )


def mask_tab(selected_row=0, mask_view=False):
    """The Mask tab: People (Add) and Depth (Subtract: the far part of the picture is cut out of the light), the People row's card, the View card."""
    s0 = BeautifulSoup(str(S.SOUP07.select_one("#ym-tabpanel-mask")), "html.parser")
    secs = s0.select_one("#ym-tabpanel-mask").find_all("section", recursive=False)
    masks, view = secs[0], secs[2]
    rows = masks.select(".nv-maskrow")
    def fill(r, name, sub, icon, label, sub_mode, selected):
        r["aria-label"] = label
        r["data-selected"] = "true" if selected else "false"
        r.select_one(".nv-maskrow__name").string = name
        r.select_one(".nv-maskrow__sub").string = sub
        g = r.find("svg")
        g.clear()
        g.append(BeautifulSoup(icon, "html.parser"))
        its = r.select('[data-slot="segmented-control-item"]')
        for it, on in zip(its, (not sub_mode, sub_mode)):
            it["data-state"] = "on" if on else "off"
            it["aria-checked"] = "true" if on else "false"
        seg = r.select_one('[data-slot="segmented-control"]')
        seg["aria-label"] = f"{name} mode"
        iw, wd = (its[0].get("style") or ""), 0
        seg["style"] = re.sub(r"--indicator-x: [\d.]+px; --indicator-w: [\d.]+px", "--indicator-x: 2px; --indicator-w: 82px" if not sub_mode else "--indicator-x: 84px; --indicator-w: 82px", seg.get("style", ""))
        if mask_view and selected:
            for b in r.select('button[aria-label="Show this mask"]'):
                b["aria-label"], b["aria-pressed"], b["data-state"] = "Hide this mask", "true", "on"
                b["class"] = b.get("class", []) + ["sk-eye-on"]
    fill(rows[0], "People", "Everyone", PERSON, "People mask, add", False, selected_row == 0)
    fill(rows[1], "Depth", "Far 55 to 100", DEPTH_ICON, "Depth mask, subtract", True, selected_row == 1)
    items = view.select('[data-slot="segmented-control-item"]')
    items[-1].decompose()
    if selected_row == 0:
        rows_html = C.srow("Refine edges", 50, 0, 100, 50, "50%") + C.srow("Feather", 8, 0, 100, 0, "8") + C.srow("Grow", 0, 0, 100, 0, "0") + C.srow("Opacity", 100, 0, 100, 100, "100%")
        card = f'<section class="ym-card" data-last="false">{C.head_of("People", None, "", S.link_button("Reset"))}<div class="sk-rows">{rows_html}</div></section>'
    else:
        rows_html = C.srow("Near", 55, 0, 100, 0, "55") + C.srow("Far", 100, 0, 100, 100, "100") + C.srow("Softness", 50, 0, 100, 50, "50") + C.srow("Opacity", 100, 0, 100, 100, "100%")
        card = f'<section class="ym-card" data-last="false">{C.head_of("Depth", None, "", S.link_button("Reset"))}<div class="sk-rows">{rows_html}</div></section>'
    return str(masks) + card + str(view)


# ---------------------------------------------------------------------------------------------------------------- tabs
_P05 = open(os.path.join(M.NODES, "05.html"), encoding="utf-8").read()
_TL = BeautifulSoup(_P05[_P05.find("<body"):], "html.parser").select_one("aside").select_one('[data-slot="tabs"]')
TAB_DEF = [("relight", "Relight", "light", "ym-tab-relight", "ym-tabpanel-relight"), ("light", "Light", "light", "ym-tab-light-light", "ym-tabpanel-light"), ("colour", "Colour", "color", "ym-tab-color-colour", "ym-tabpanel-color"),
           ("curve", "Curve", "curve", "ym-tab-curve-curve", "ym-tabpanel-curve"), ("mask", "Mask", "mask", "ym-tab-mask-mask", "ym-tabpanel-mask")]


def tabs5(active="relight"):
    t = BeautifulSoup(str(_TL), "html.parser")
    lst = t.select_one('[role="tablist"]')
    btns = lst.select('[role="tab"]')
    proto = str(btns[0])
    for b in btns:
        b.decompose()
    for key, label, dt, tid, pid in TAB_DEF:
        b = BeautifulSoup(proto, "html.parser").find("button")
        b.string = label
        on = key == active
        b["id"], b["aria-controls"], b["data-tab"] = tid, pid, dt
        b["aria-selected"] = "true" if on else "false"
        b["data-state"] = "active" if on else "inactive"
        b["tabindex"] = "0" if on else "-1"
        lst.append(b)
    dt = [d for k, _, d, _, _ in TAB_DEF if k == active][0]
    lst["data-tab"] = dt
    return str(t)


def aside(headhtml, cardshtml, active="relight"):
    k, label, dt, tid, pid = [d for d in TAB_DEF if d[0] == active][0]
    return (
        f'<aside aria-label="Tools" class="ym-tools" data-tab="{dt}">{headhtml}{tabs5(active)}'
        f'<div aria-labelledby="{tid}" class="ym-tools__scroll" data-tab="{dt}" id="{pid}" role="tabpanel">{cardshtml}</div>{M.FOOT}</aside>'
        '<div aria-live="polite" class="sr-only"></div></div></div>'
    )


def head(line, bypass_on=False, num="02"):
    h = M.head("relight", "Relight", line, pressed_on=bypass_on)
    return re.sub(r'<span class="ym-nodehead__chip">.*?</span>', f'<span class="ym-nodehead__chip" style="font-size:12px;font-weight:800">{num}</span>', h, count=1, flags=re.S)


# ---------------------------------------------------------------------------------------------------------------- the page
def page(title, inner):
    return (
        f'<!doctype html>\n{M.HTML_TAG}<head>\n<meta charset="utf-8"/>\n<meta content="width=device-width, initial-scale=1.0" name="viewport"/>\n<meta content="dark" name="color-scheme"/>\n'
        f'<title>Yellowmoon · {title}</title>\n<link href="../../../mixers/html/app.css" rel="stylesheet"/>\n<link href="../../../nodes/html/nv.css" rel="stylesheet"/>\n'
        f'<link href="../../../mixers/html/mixers.css" rel="stylesheet"/>\n<link href="../../../skin/html/skin.css" rel="stylesheet"/>\n<link href="../../../colour-uniform/html/cc.css" rel="stylesheet"/>\n<link href="../rl.css" rel="stylesheet"/>\n</head>\n{inner}\n{M.SCRIPT}</body></html>\n'
    )


def write(name, html):
    os.makedirs(os.path.join(HERE, "pages"), exist_ok=True)
    html = html.replace('data-tab="color"', 'data-tab="color"')
    with open(os.path.join(HERE, "pages", name), "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote", name, len(html))


def rl_card(g, key, x, y, num, thumb_, selected=False, bypass=False, dead=False, name="Relight", masked=True):
    g.corrector(key, name, x, y, num, thumb_, masks=("cu", "mask") if masked else ("cu",), selected=selected, bypass=bypass, dead=dead)
    h = g.html[-1]
    h = h.replace(f'data-glyph="cu">{M.HALF}', f'data-glyph="relight">{svg(RL_ICON, 14)}')
    g.html[-1] = h


def photo(src, overlay="", name="Portrait", sub="2026-12-08 · synthetic", chip=None):
    pre = S.photo_prefix("portrait", False, 28, name=name, sub=sub, overlay=overlay)
    pre = re.sub(r'(class="ym-photo-cell__image"[^>]*?src=")[^"]*(")', rf"\g<1>{AS}{src}\g<2>", pre)
    if chip:
        pre = pre.replace("Signature · 100%", chip)
    return pre


def graph(before, after, selected=True, bypass=False, dead=False, masked=True):
    g = M.Graph()
    mid = 160
    xs = [120, 334]
    g.marker("input", "Input", xs[0] - 86, mid)
    g.corrector("main", "Main", xs[0], mid - 56, "01", AS + before)
    rl_card(g, "rl", xs[1], mid - 56, "02", AS + after, selected=selected, bypass=bypass, dead=dead, masked=masked)
    g.marker("output", "Output", xs[1] + 150 + 86, mid)
    for a, b in (("input", "main"), ("main", "rl"), ("rl", "output")):
        g.link(a, b)
    return g


def node_page(name, title, src, cardshtml, before="head-base.jpg", thumb=None, overlay="", mask_on=False, bypass_on=False, active="relight", masked=True, extra="", line="Directional",
              pname="Portrait", chip=None):
    pre = photo(src, overlay, name=pname, chip=chip)
    g = graph(before, thumb or src, bypass=bypass_on, masked=masked)
    inner = pre + C.editor(g.render(h=327), mask_on, "light" if active != "mask" else "mask") + aside(head(line, bypass_on), cardshtml, active) + extra
    write(name, page(title, inner))


def callout(left, top, text, width=360):
    return f'<div class="sk-callout" style="left:{left}px;top:{top}px;max-width:{width}px">{text}</div>'


# ---------------------------------------------------------------------------------------------------------------- handles on the photo (1500 x 1000 scene units)
def _ring(x, y, r, dash="14 14", op=0.55):
    return f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.0f}" fill="none" stroke="#000" stroke-opacity="{op * 0.6}" stroke-width="6" stroke-dasharray="{dash}"/><circle cx="{x:.0f}" cy="{y:.0f}" r="{r:.0f}" fill="none" stroke="#fff" stroke-opacity="{op}" stroke-width="3" stroke-dasharray="{dash}"/>'


def source_handle(x, y):
    rays = "".join(
        f'<path d="M{math.cos(a) * 34:.1f} {math.sin(a) * 34:.1f}L{math.cos(a) * 50:.1f} {math.sin(a) * 50:.1f}"/>'
        for a in [i * math.pi / 4 for i in range(8)]
    )
    return (
        f'<g transform="translate({x:.0f},{y:.0f})" fill="none" stroke-linecap="round"><g stroke="#000" stroke-opacity=".5" stroke-width="7"><circle r="22"/>{rays}</g><g stroke="#fff" stroke-width="3.5"><circle r="22"/>{rays}</g>'
        '<circle r="5" fill="#ffc20e" stroke="none"/></g>'
    )


def target_handle(x, y):
    t = '<circle r="20"/><path d="M-36 0H-26M26 0H36M0 -36V-26M0 26V36"/>'
    return f'<g transform="translate({x:.0f},{y:.0f})" fill="none" stroke-linecap="round"><g stroke="#000" stroke-opacity=".5" stroke-width="7">{t}</g><g stroke="#fff" stroke-width="3.5">{t}</g><circle r="4" fill="#ffc20e" stroke="none"/></g>'


def overlay_svg(inner):
    return f'<svg class="sk-over" viewBox="0 0 1500 1000" preserveAspectRatio="xMidYMid meet">{inner}</svg>'


# ---------------------------------------------------------------------------------------------------------------- pages
def page01():
    node_page("01.html", "Relight node, Directional", "head-p1.jpg", relight_cards("Directional", az=315, el=45), line="Directional", masked=False,
              extra=callout(600, 600, "<b>A new node.</b> Directional from the upper left at +1.0 EV, on the whole photo (no mask yet). The face and the shoulder are lit by the way they face; the light ball shows the light and its dot moves it. Four types in one row, and Softness is a row of the Light card: there is no Surface card. Strength and colour are in the Light and Colour tabs.", 370))


def page02():
    ring = _ring(1170, 430, N["point_ring_radius_px"]) + source_handle(1170, 430)
    node_page("02.html", "Relight node, Point", "head-point.jpg", relight_cards("Point", height=5, reach=15, pick=None, pos_moved=True, changed=True), line="Point", masked=False, overlay=overlay_svg(ring),
              extra=callout(600, 600, f"<b>Point, Height 5, Reach 15 (the default).</b> The handle is the light; the dashed ring is where its reach ends on the wall ({N['point_ring_radius_px'] / 15:.0f} % of the long edge from the handle; Exposure trim +1.5 EV, Temperature +40). Height counts from the wall under the handle. It is a slider because a handle cannot move in depth on a flat photo. At the default Reach the light reaches {N['point_h5_r15_share_of_frame_with_L_over_0.05'] * 100:.0f} % of the frame: a pool.", 370))


def page03():
    cone = '<image href="../assets/street-spot-cone.png" x="0" y="0" width="1500" height="1000"/>'
    line = '<path d="M300 120L990 800" stroke="#000" stroke-opacity=".4" stroke-width="6" stroke-dasharray="12 12"/><path d="M300 120L990 800" stroke="#fff" stroke-opacity=".75" stroke-width="3" stroke-dasharray="12 12"/>'
    ov = overlay_svg(cone + line + source_handle(300, 120) + target_handle(990, 800))
    node_page("03.html", "Relight node, Spot", "street-spot.jpg", relight_cards("Spot", height=25, reach=90, beam=45, beam_edge=40, pos_moved=True, tgt_moved=True, changed=True), before="street-base.jpg", line="Spot", masked=False,
              overlay=ov, pname="Street",
              extra=callout(600, 600, "<b>Spot, Beam angle 45°, Beam edge 40.</b> Source (sun), target (cross), the line between them and the cone's outline on the ground: solid where the beam is full, dotted where it starts to fade. Exposure trim +2.0 EV.", 370))


def page03b():
    node_page("03b.html", "Relight node, Fill", "head-fill-o60.jpg", relight_cards("Fill", az=0, el=0, spread=0, occ=60, radius=20, changed=True), before="head-base.jpg", line="Fill", masked=True,
              extra=callout(600, 600, "<b>Fill, from above.</b> Soft light from the top, like the sky, on a People row, Exposure trim +1.0 EV. The tops of the head, the brows and the shoulders open up; what faces down gets little. Occlusion 60 takes a little more from the eye sockets, under the nose and chin and the creases at the arms. There is no handle on the photo: Fill has no place, only a side. The side-by-side with Occlusion 0 is on page 03c. The Relight tab is " + f"{PH.get('Fill', {}).get('content', 0)} of {PH.get('Fill', {}).get('client', 0)}" + " px high with Fill chosen.", 370))


def big(src, title, line):
    return f'<figure class="rl-tile rl-big"><img src="{AS}{src}" alt="{title}"><figcaption><b>{title}</b>{line}</figcaption></figure>'


def page03c():
    n = N
    rows = [("Forehead (open)", "forehead"), ("Cheek", "cheek"), ("Eye socket", "left_eye_socket"), ("Under the nose", "under_nose"), ("Under the chin", "under_chin"),
            ("Crease at the arm", "arm_body_crease"), ("Top of the shoulder (open)", "shoulder_top")]
    tr = "".join(
        f'<tr><td>{lab}</td><td class="n">{n[f"fill_{k}_v"]:.2f}</td><td class="n">{n[f"fill_{k}_L_o0"]:.2f}</td><td class="n">{n[f"fill_{k}_L_o60"]:.2f}</td><td class="n">{n[f"fill_{k}_L_o100"]:.2f}</td>'
        f'<td class="n">{n[f"fill_{k}_stops_o0"]:+.2f} → {n[f"fill_{k}_stops_o60"]:+.2f}</td></tr>' for lab, k in rows
    )
    table = (
        '<b>What the key is, at seven places on the head and shoulders</b><table><tr><th>Place</th><th>Sees</th><th>L, Occ 0</th><th>Occ 60</th><th>Occ 100</th><th>Stops at +1 EV</th></tr>'
        f'{tr}</table>"Sees" is the visibility <code>v</code>: the share of the sky the surface can see (1 is all of it). L is Fill\'s light map; the key is <code>m · L</code>, and the stops are the picture\'s own, through the Exposure trim. '
        f'On the person the strongest change from Occlusion 0 to 60 is {abs(n["fill_o60_vs_o0_stops_min_on_person"]):.2f} of a stop.'
    )
    street = (
        f'<b>The street</b><br>The ground sees {n["street_ground_v"]:.2f} of the sky, so Occlusion 60 changes its light from {n["street_ground_L_o0"]:.2f} to {n["street_ground_L_o60"]:.2f}: almost nothing, as it should be in the open. '
        f'The recessed windows and the foot of the facades are the dark parts of <code>v</code> (the lowest value on a surface is {n["street_vis_min"]:.2f}, and one pixel in twenty is below {n["street_vis_p5"]:.2f}). '
        'The sky is not a surface and gets no light.'
    )
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Relight · Fill, and what Occlusion adds</h1>'
        '<p class="mx-sheet__sub">Fill from above (Azimuth 0°, Elevation 0°), Spread 0, Radius 20, Exposure trim +1.0 EV, through a People row. <b>Only Occlusion differs</b> between the pictures. The visibility is the horizon search of '
        '<code>docs/36</code> §4.7 (12 slices, 8 steps a side, no noise) run by <code>relight_ref.py</code> on the scene\'s own heights, softened as a network\'s are; then the law of §4.2 and the node\'s grade through the key. Synthetic scene, nobody\'s likeness.</p>'
        '<section><h2>Occlusion 0 and Occlusion 60, the same Fill</h2><div class="rl-pair">'
        + big("head-fill-o0-big.jpg", "Occlusion 0", "The plain hemisphere law: every surface that faces the same way gets the same light, whatever is round it.")
        + big("head-fill-o60-big.jpg", "Occlusion 60 (the default)", "The same light with less of it in the eye sockets, under the nose and the chin, at the neck and where the arms meet the body.")
        + '</div></section>'
        '<section><h2>Closer: the face, the chin and the arm</h2><div class="rl-grid">'
        + tile("fill-crop-face-o0.jpg", "Eye sockets and nose, Occlusion 0", "Both sockets are as bright as the cheek beside them.")
        + tile("fill-crop-chin-o0.jpg", "Chin and neck, Occlusion 0", "The neck under the jaw is as bright as the neck below it.")
        + tile("fill-crop-arm-o0.jpg", "Arm and body, Occlusion 0", "The body beside the arm is as bright as the body in the open.")
        + tile("fill-crop-face-o60.jpg", "Occlusion 60", f"The sockets keep {n['fill_left_eye_socket_L_o60'] / n['fill_left_eye_socket_L_o0'] * 100:.0f} % of the light; under the nose {n['fill_under_nose_L_o60'] / n['fill_under_nose_L_o0'] * 100:.0f} %.")
        + tile("fill-crop-chin-o60.jpg", "Occlusion 60", f"Under the chin it keeps {n['fill_under_chin_L_o60'] / n['fill_under_chin_L_o0'] * 100:.0f} %, and the collar gets a little darker.")
        + tile("fill-crop-arm-o60.jpg", "Occlusion 60", f"The crease keeps {n['fill_arm_body_crease_L_o60'] / n['fill_arm_body_crease_L_o0'] * 100:.0f} %; the open shoulder and the forehead keep all of it.")
        + '</div></section>'
        '<section><h2>Show light, and what makes the difference</h2><div class="rl-grid">'
        + tile("head-fill-light-o60-crop.jpg", "Show light, Occlusion 60", "The key <code>m · L</code>: white where the grade is full. The occlusion is part of it: the sockets, the nose, the chin and the arms are darker grey.")
        + tile("head-fill-vis-crop.jpg", "The visibility plane v", "How much sky each point sees. White sees all of it. Made once per photo and Radius, not when the light moves.")
        + tile("head-fill-diff-crop.jpg", "What Occlusion 60 takes away", "Amplified: white is a quarter of a stop. On the real picture the biggest change is about " + f"{abs(n['fill_o60_vs_o0_stops_min_on_person']):.2f}" + " of a stop.")
        + '</div></section>'
        '<section><h2>Numbers</h2><div class="rl-grid"><div class="rl-card" style="grid-column: span 3; height:auto">' + table + '</div></div></section>'
        '<section><h2>The street under Fill</h2><div class="rl-grid">'
        + tile("street-base.jpg", "Before", "A low sun from the upper right; the right wall is in shade.")
        + tile("street-fill-o60.jpg", "Fill from above, Occlusion 60, +1.0 EV", "The ground and the awning\'s top catch the light; the walls, which face across, get half of it; the sky gets none.")
        + tile("street-fill-light-o60.jpg", "Show light", "The key. The windows and the foot of each wall are darker grey; the sky is black.")
        + tile("street-fill-vis.jpg", "The visibility plane v", "The windows are recessed and the foot of a wall sees less of the sky.")
        + tile("street-fill-diff.jpg", "What Occlusion 60 takes away", "Amplified: white is a quarter of a stop.")
        + f'<div class="rl-card">{street}</div>'
        '</div></section></div>'
    )
    write("03c.html", page("Fill and occlusion", inner))


def page04():
    node_page("04.html", "The Mask tab", "head-p1-people.jpg", mask_tab(0), line="Directional", active="mask",
              extra=callout(600, 600, "<b>A corrector's Mask tab.</b> A People row keeps the light on the person; a Depth row, subtracted, cuts the far wall out of it. The light is shaped by the surfaces and cut by the masks: the node's grade goes through both.", 370))


def page05():
    node_page("05.html", "Show surface map", "head-surface.jpg", relight_cards("Directional", surface=True), line="Directional", masked=False, chip="Surface map", mask_on=False,
              extra=callout(600, 600, "<b>Show surface map.</b> Red faces right, green faces down, blue faces the camera: a face reads as a sphere of colours. This is the surface the light is shaped by, after refining it to the photo. It is a stand-in for MoGe-2's normal map (the shapes' own normals, softened as a network's are), so the forehead is no longer flat. The sockets, the nose and the arms are real parts of the shape.", 370))


def page06():
    node_page("06.html", "Show light", "head-light.jpg", relight_cards("Directional", light=True), line="Directional", masked=True, chip="Light", before="head-base.jpg", thumb="head-p1-people.jpg",
              extra=callout(600, 600, "<b>Show light</b> is the node's key, <code>m · L</code>, as grey: white where the grade is applied in full. Here the People row is on, so the wall is 0. It is exactly what the Exposure trim, the colour trims and the rest of the grade go through.", 370))


def add_menu(highlight="Relight"):
    items = [
        ("Corrector", "corrector", "Grades all or part of the photo."),
        ("Film", "film", "Models a colour negative, a print and a scan."),
        ("Face Refinement", "face_refinement", "Refines each face: skin, under-eyes and teeth."),
        ("Colour Uniform", "color_uniform", "Pulls colours toward one colour."),
        ("Blur", "blur", "Soft, lens, motion or zoom blur."),
        ("Relight", "relight", "Directional, point, spot or fill light."),
        None,
        ("Parallel", "parallel", "Grade branches side by side."),
        ("Layer", "layer", "Blend one branch over another."),
        ("Splitter and combiner", "split-menu", "Split a picture, then join it again."),
    ]
    M.ICON.setdefault("color_uniform", C.CC_ICON)
    M.ICON.setdefault("blur", '<circle cx="12" cy="12" r="3"/><circle cx="12" cy="12" r="6.5" stroke-dasharray="2 2.6"/><circle cx="12" cy="12" r="10" stroke-dasharray="1.2 3.6"/>')
    M.ICON.setdefault("face_refinement", S.FACE_ICON)
    out = []
    for it in items:
        if it is None:
            out.append(M.SEP)
            continue
        nm, ic, line = it
        hl = ' style="background:color-mix(in oklch, var(--ink) 12%, transparent)"' if nm == highlight else ""
        out.append(
            f'<div class="{M.ITEM_CLASS}" data-slot="dropdown-menu-item" role="menuitem" tabindex="-1"{hl}>{svg(M.ICON[ic], 24)}'
            f'<span class="ym-menu-line"><span class="ym-menu-line__name">{nm}</span><span class="ym-menu-line__text">{line}</span></span></div>'
        )
    return (
        '<div data-radix-popper-content-wrapper="" style="position:fixed;left:12px;bottom:372px;z-index:50;">'
        f'<div aria-label="Add node" class="{M.MENU_CLASS} ym-add-node-menu" data-slot="dropdown-menu-content" data-state="open" role="menu" '
        f'style="width:356px;outline:none;--glass-liquid-opacity:90%;--glass-liquid-blur:22px">{"".join(out)}</div></div>'
    )


def page07():
    g = M.Graph()
    mid = 160
    xs = [120, 334]
    g.marker("input", "Input", xs[0] - 86, mid)
    g.corrector("main", "Main", xs[0], mid - 56, "01", AS + "head-base.jpg")
    g.corrector("c2", "Warmth", xs[1], mid - 56, "02", AS + "head-base.jpg", selected=True)
    g.marker("output", "Output", xs[1] + 150 + 86, mid)
    for a, b in (("input", "main"), ("main", "c2"), ("c2", "output")):
        g.link(a, b)
    pre = photo("head-base.jpg")
    aside06 = M.BODY06[M.BODY06.find("<aside"): M.BODY06.find("</aside>") + 8].replace('src="../assets/', 'src="' + S.A).replace("Mountain", "Warmth").replace("Corrector · 2 masks", "Corrector · whole photo")
    tail = '<div aria-live="polite" class="sr-only"></div></div></div>'
    inner = pre + M.editor(g.render(h=327), M.BAR06, False, add_open=True, mask_off=False) + aside06 + tail + add_menu()
    inner += callout(600, 600, "<b>One new item, after Blur.</b> Adds a Relight node after the selected one and selects it. A new node lights at once: Directional, Azimuth 315°, Elevation 45°, Exposure trim +1.0 EV (docs/36 §2.7). The line names all four types. Off at 64 nodes, with the usual tooltip.", 380)
    write("07.html", page("Add node menu", inner))


def page08():
    s = open(os.path.join(M.NODES, "04.html"), encoding="utf-8").read()
    s = s.replace('src="../assets/', 'src="' + S.A)
    s = s.replace('src="' + S.A + 'photo-graded.jpg"', f'src="{AS}head-p1.jpg"')
    s = s.replace("This photo has 4 nodes.", "This photo has 2 nodes.").replace("Provence", "Portrait")
    s = s.replace(S.A + "strip-2-graded.jpg", AS + "head-p1.jpg")
    s = re.sub(r"Sony A1 · A1M\d+ · ISO \d+ · 1/\d+ · f/[\d.]+", "Sony A1 · A1M02214 · ISO 200 · 1/250 · f/2.0", s)
    s = re.sub(r'(<link[^>]*href=")\.\./(app\.css|nv\.css)', lambda m_: m_.group(1) + ("../../../mixers/html/app.css" if m_.group(2) == "app.css" else "../../../nodes/html/nv.css"), s)
    s = s.replace("</head>", '<link href="../../../mixers/html/mixers.css" rel="stylesheet"/><link href="../../../skin/html/skin.css" rel="stylesheet"/><link href="../../../colour-uniform/html/cc.css" rel="stylesheet"/><link href="../rl.css" rel="stylesheet"/></head>', 1)
    s = s.replace("<title>Yellowmoon</title>", "<title>Yellowmoon · Simple view</title>")
    s = s.replace("</body>", '<div class="sk-callout" style="left:24px;top:132px;max-width:380px"><b>Simple view.</b> It has no Relight controls and no light ball. The photo shows the result; the notice counts the node, and Open nodes goes to the node view.</div></body>', 1)
    write("08.html", s)


SHEET_HEAD = '<body><div class="mx-sheet sk-sheet">'


def tile(src, title, line):
    return f'<figure class="rl-tile"><img src="{AS}{src}" alt="{title}"><figcaption><b>{title}</b>{line}</figcaption></figure>'


def page09():
    c = N
    table = (
        '<b>The left cheek, in linear light</b><table><tr><th></th><th>Value</th><th>Against before</th></tr>'
        f'<tr><td>Before</td><td class="n">{c["left_cheek_linear_base"]:.3f}</td><td class="n">1.00 ×</td></tr>'
        f'<tr><td>+1.0 EV</td><td class="n">{c["left_cheek_linear_plus1"]:.3f}</td><td class="n">{c["left_cheek_linear_plus1"] / c["left_cheek_linear_base"]:.2f} ×</td></tr>'
        f'<tr><td>−1.0 EV</td><td class="n">{c["left_cheek_linear_minus1"]:.3f}</td><td class="n">{c["left_cheek_linear_minus1"] / c["left_cheek_linear_base"]:.2f} ×</td></tr></table>'
        f'On this cheek the key <code>m · L</code> is {c["left_cheek_key_mean"]:.2f} on average, so +1 EV is about {c["left_cheek_key_mean"]:.2f} of a stop there: a key of 1 is exactly twice the light, and −1 EV exactly half (checked by <code>relight_ref.py</code>). +1 and −1 are exact opposites.'
    )
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Relight · the Exposure trim, +1 and −1 EV, with the same light</h1>'
        '<p class="mx-sheet__sub">Directional, Azimuth 315°, Elevation 45°, Softness 20, through a People row. The only difference between the two pictures is the sign of the Exposure trim. A negative trim is <b>shade</b>: a darkening that follows the surfaces and the light. Synthetic scene; the maths of <code>docs/36</code> §4 by <code>relight_ref.py</code>.</p>'
        '<section><div class="rl-grid">'
        + tile("head-base.jpg", "Before", "Open shade: a soft light from the right, nothing from the left.")
        + tile("head-p1-people.jpg", "Exposure trim +1.0 EV", "A fill from the upper left. The parts that face the light open up most: the left cheek, the brow, the left shoulder. The parts that face away change least.")
        + tile("head-m1-people.jpg", "Exposure trim −1.0 EV", "The same light as shade: the parts that face the light go down most, the parts that face away least. The wall is not through the mask, so it does not move.")
        + tile("head-light.jpg", "Show light, the same for both", "The key <code>m · L</code>. Only the sign of the grade differs.")
        + f'<div class="rl-card" style="grid-column: span 2">{table}</div>'
        '</div></section></div>'
    )
    write("09.html", page("Exposure trim, plus and minus one stop", inner))


def panel_fragment(headline, cardshtml, tab="light", bypass=False):
    return head(headline, bypass) + f'<div class="ym-tools__scroll" data-tab="{tab}" style="overflow:visible;height:auto">{cardshtml}</div>'


def sheet_card(caption, body, note="", tab="light"):
    n = f"<small>{note}</small>" if note else ""
    return f'<figure class="sk-cell"><div class="sk-cell__stage sk-panel ym-tools" data-tab="{tab}" style="width:400px">{body}</div><figcaption>{caption}{n}</figcaption></figure>'


def tabs_fragment(active):
    return tabs5(active)


def tabbed_panel(headline, active, cards, tab):
    return head(headline) + tabs5(active) + f'<div class="ym-tools__scroll" data-tab="{tab}" style="overflow:visible;height:auto">{cards}</div>'


def page09b():
    p1 = sheet_card("Relight tab", tabbed_panel("Directional", "relight", relight_cards("Directional"), "light"), "The light's type and place. The line at the bottom of the Light card says where its strength and colour are.")
    p2 = sheet_card("Light tab", tabbed_panel("Directional", "light", light_tab(1.0), "light"), "The Exposure trim is the light's strength: +1.0 EV on a new node. Negative takes light away (shade).")
    p3 = sheet_card("Colour tab", tabbed_panel("Directional", "colour", colour_tab(40, 0), "color"), "Temperature and Tint are the light's colour. Positive Temperature is warmer.", tab="color")
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Relight · where strength and colour are</h1>'
        '<p class="mx-sheet__sub">The node has no Strength or colour control of its own. It has a corrector\'s Light, Colour, Curve and Mask tabs, and they all go through the light (<code>docs/36</code> §2.3). The Relight tab is first; its Light card has one line that points to the others.</p>'
        f'<section><div class="rl-panels3">{p1}{p2}{p3}</div></section>'
        '<section><h2>What the trims do through the same light</h2><div class="rl-grid">'
        + tile("head-p1-people.jpg", "Exposure +1.0, Temperature 0", "Brighter along the light; the colour of the photo is kept.")
        + tile("head-warm-only.jpg", "Exposure 0, Temperature +40", f"A warm wash that adds no light: the left cheek is {N['warm_only_luma_ratio_on_cheek']:.2f} × as bright as before, and warmer. Through a key of 0.5 it would be half of it.")
        + tile("head-warm-both.jpg", "Exposure +1.0, Temperature +40", "Both together: the strength and the colour of the one light.")
        + '</div></section></div>'
    )
    write("09b.html", page("Light and Colour tabs on the Relight node", inner))


def page10():
    n = N
    rows = [
        ("Hair edge", "A depth map is soft at hair, and the guided filter snaps to what the picture has there.",
         [("fail-head-base-hair.jpg", "Before", "Flyaway hairs against the wall: thin, dark, no depth of their own."),
          ("fail-head-p1-hair.jpg", "+1.0 EV from the upper left", "A pale band follows the head's edge on the wall, and the flyaway hairs are lit as wall, as if they were part of it: the surface has no idea they stand in front."),
          ("fail-head-surface-hair.jpg", "The surface the node used", "The head's rim is a ramp, not an edge: the wall for a few pixels outside the hair takes the head's slope, and the flyaways are not in it at all.")]),
        ("Glasses", "Thin frames and glass have no depth of their own, so they are lit as the face behind them.",
         [("fail-head-base-glasses.jpg", "Before", "A frame standing out of the face, and the reflection of a window in each lens."),
          ("fail-head-p1-glasses.jpg", "+1.0 EV from the upper left", "The lens and the frame take the same light as the skin around them. Nothing marks the glass as glass: the reflection is already clipped, so it stays as it was while the skin beside it opens up."),
          ("fail-head-surface-glasses.jpg", "The surface the node used", "No frame, no lens: the two rings are gone from the surface, which runs over them smoothly.")]),
        ("Sky", "The sky is the far end: it gets no light by design, but its edge is only as good as the depth map's.",
         [("fail-street-base-sky.jpg", "Before", "A tower and a roofline against a bright sky."),
          ("fail-street-p1-sky.jpg", "+1.0 EV from the upper left", f"The sky itself is untouched, as intended. A thin bright fringe follows the tower and the roof, where the depth is soft: {n['fail_sky_share_changed'] * 100:.0f} % of the sky's pixels changed by more than 5 % in this picture."),
          ("fail-street-surface-sky.jpg", "The surface the node used (sky in grey-violet)", "The sky is the flat violet; its boundary is a soft ramp about a dozen pixels wide, and the roof's slope leaks into it.")]),
    ]
    body = ""
    for title, why, tiles in rows:
        body += f'<div class="rl-rowhead">{title}<small>{why}</small></div>'
        body += "".join(tile(s, t, c) for s, t, c in tiles)
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Relight · where the depth-derived surface goes wrong</h1>'
        '<p class="mx-sheet__sub"><b>History.</b> Drawn on the first plan\'s depth-derived surface (<code>docs/36</code> §3.8), before the owner chose MoGe-2 (2026-12-08); kept because a soft surface fails in these three places whatever makes it. MoGe-2\'s own faults are RL-19\'s to find. Drawn on purpose, as the failure gallery of <code>docs/36</code> §9.2 will be on real photographs. The surface here is made from a depth map with the faults of a network\'s (soft by about 7 pixels, blind to anything thin), then the light is the same Directional fill at +1.0 EV. The head\'s depth-derived normals are '
        f'{n["fail_head_mean_angular_error_deg"]:.1f}° from the true ones on average (against {n["head_mean_angular_error_deg"]:.1f}° with a clean depth map). Nobody\'s likeness; no photograph.</p>'
        f'<section><div class="rl-grid">{body}</div></section></div>'
    )
    write("10.html", page("Failure sheet", inner))


def node_cell(caption, note="", **kw):
    g = M.Graph()
    rl_card(g, "s", 47, 90, "02", AS + "head-p1.jpg", **kw)
    return f'<figure class="mx-cell" style="width:250px"><div class="mx-cell__stage" style="height:230px">{g.render(250, 230)}</div><figcaption>{caption}{("<small>" + note + "</small>") if note else ""}</figcaption></figure>'


def ball_fig(name, cap, small, **kw):
    az, el, temp = kw.get("az", 315), kw.get("el", 45), kw.get("temp", 0)
    return f'<figure><div class="sk-cell__stage" style="width:190px;height:170px;display:grid;place-items:center">{ball_html(az, el, temp, focus=kw.get("focus", False), shot=name)}</div><figcaption>{cap}<small>{small}</small></figcaption></figure>'


def states_page():
    cells = [
        node_cell("Normal", "numbered like Blur; the node's glyph (a small sun) sits beside the mask glyph"),
        node_cell("Selected", selected=True),
        node_cell("Bypassed", "half-strength thumbnail and the slash", bypass=True),
        node_cell("Dead", "not on a path to the Output: 45 %", dead=True),
    ]
    panels = [
        ("A new node", "Directional", relight_cards("Directional", az=315, el=45), "Directional, 315°, 45°; the Exposure trim is +1.0 EV in the Light tab. It lights at once"),
        ("Point, picking the position", "Point", relight_cards("Point", pick="pos", height=25, reach=15), "Pick position is on: click the photo or drag the handle; Esc ends it"),
        ("Spot", "Spot", relight_cards("Spot", pos_moved=True, tgt_moved=False, height=25, reach=90), "Pick position and Pick target, each with its own line and Reset"),
        ("Finding surfaces…", "Finding surfaces…", relight_cards("Directional", az=315, el=45), "The head says so; the light shows once the surface exists, and until then the node is the identity. The controls stay usable"),
        ("Can't be made", "Can't be made", relight_cards("Directional", error="The surface can't be made: the surface model did not finish."), "The head says so; the photo shows the input; the Light card says why, with a Try again link (the Surface card that held it is gone)"),
        ("Bypassed", "Bypassed", relight_cards("Directional"), "The head's Bypass is on; the node passes its picture through"),
        ("Show surface map on", "Directional", relight_cards("Directional", surface=True), "The toggle is lit; the photo shows the map with a SURFACE MAP chip. Turns off Show light, Show mask and Show depth"),
        ("Show light on", "Directional", relight_cards("Directional", light=True), "The same, for the key; the chip says LIGHT"),
        ("Fill", "Fill", relight_cards("Fill", az=0, el=0, spread=0, occ=60, radius=20, changed=True), "Four segments in one row. The ball starts with the dot on the top rim (0°, 0°). Spread, Occlusion and Radius in place of Softness"),
        ("Fill, Occlusion 0", "Fill", relight_cards("Fill", az=0, el=0, spread=0, occ=0, radius=20, changed=True), "Occlusion 0 is the plain hemisphere law, so Radius does nothing and its row is dimmed"),
        ("Fill, Spread 100", "Fill", relight_cards("Fill", az=0, el=0, spread=100, occ=60, radius=20, changed=True), "The ball shows the far side lit: a surface that faces away keeps half of the light"),
    ]
    pcells = [sheet_card(cap, tabbed_panel(line, "relight", ch, "light") if line != "Bypassed" else head(line, True) + tabs5("relight") + f'<div class="ym-tools__scroll" data-tab="light" style="overflow:visible;height:auto">{ch}</div>', note) for cap, line, ch, note in panels]
    balls = (
        ball_fig("ball-315-45-0.png", "315° · 45°", "A new node: from the upper left, half way up")
        + ball_fig("ball-90-20-0.png", "90° · 20°", "From the right, low: the dot is near the rim")
        + ball_fig("ball-0-90-0.png", "0° · 90°", "Straight on: the dot is in the centre and the whole ball is lit")
        + ball_fig("ball-270-8-0.png", "270° · 8°, Softness 0", "Grazing from the left: a thin lit crescent with a hard edge")
        + ball_fig("ball-200-70-0.png", "200° · 70°, Softness 60", "From above and a little left of the bottom: a wide, soft wrap")
        + ball_fig("ball-315-45-40.png", "315° · 45°, Temperature +40", "The ball is tinted by the colour trim")
        + ball_fig("ball-315-45-0.png", "Keyboard focus", "A yellow ring; arrows move the dot 1°, Shift 10°", focus=True)
        + ball_fig("ballf-0-0-0.png", "Fill · 0° · 0°", "The default: the dot starts on the top rim; lit by Fill's law, the far side is dark", az=0, el=0)
        + ball_fig("ballf-0-0-100.png", "Fill · 0° · 0°, Spread 100", "The far side keeps half of the light, so the ball is lit all round", az=0, el=0)
        + ball_fig("ballf-0-0-30.png", "Fill · 0° · 0°, Spread 30", "A little light reaches round to the far side", az=0, el=0)
        + ball_fig("ballf-270-30-0.png", "Fill · 270° · 30°", "Daylight from a window on the left", az=270, el=30)
    )
    tips = [("Add node › Relight", "Directional, point, spot or fill light."), ("Add node › Relight, at 64 nodes", "A photo can have up to 64 nodes."),
            ("Add node › Relight, no surface model", "Relight needs the surface model. Reinstall the app."), ("Light type", "Light type")]
    tips += [(k, v) for k, v in TIPS.items()]
    tips += [("Light › Reset", "Sets the type and the light's settings back to the defaults. The trims and the masks stay."),
             ("Pick position › Reset", "Puts the light back where a new node has it."), ("Pick target › Reset", "Puts the target back where a new node has it."),
             ("The Light card's line", STRENGTH_LINE), ("Directional, under the card", TYPE_LINE["Directional"]), ("Point, under the card", TYPE_LINE["Point"]), ("Spot, under the card", TYPE_LINE["Spot"]), ("Fill, under the card", TYPE_LINE["Fill"]),
             ("Head, while the surface is made", "Finding surfaces…"), ("Head, when it cannot be made", "Can't be made"),
             ("The Light card, when it cannot be made", "The surface can't be made: the surface model did not finish."), ("The Light card, Try again", "Try again"),
             ("The simple view's notice", "This photo has 2 nodes. These controls change the input, the output and node 1, Main.")]
    tip_html = "".join(f'<div class="mx-tiprow"><span>{a}</span>{M.tip(b)}</div>' for a, b in tips)
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Relight · states</h1>'
        '<p class="mx-sheet__sub">The panel is 400 px wide, as in the app. The pictures are synthetic scenes with the maths of docs/36 §4 applied to them.</p>'
        f'<section><h2>Node card</h2><div class="mx-row">{"".join(cells)}</div></section>'
        f'<section><h2>The light ball, as the node\'s own maths draws it</h2><div class="rl-balls">{balls}</div></section>'
        f'<section><h2>Panel</h2><div class="mx-row sk-grid">{"".join(pcells)}</div></section>'
        f'<section><h2>Copy for tooltips and notes (drafts)</h2><div class="mx-tips">{tip_html}</div></section></div>'
    )
    write("states.html", page("Relight states", inner))


if __name__ == "__main__":
    page01(); page02(); page03(); page03b(); page03c(); page04(); page05(); page06(); page07(); page08(); page09(); page09b(); page10(); states_page()
