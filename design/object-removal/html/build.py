#!/usr/bin/env python3
"""Builds the pages of design/object-removal/html/pages/ (task OR-03). Same method as design/relight/html/build.py: the app's captured DOM and CSS (design/nodes/html/pages/,
imported through the Colour Uniform, skin and mixers builders), the graph and the panel rebuilt from the app's own classes and glasscn's components (segmented control,
slider rows, toggles, the mask row, link buttons). It adds the Object Removal node (kind `removal`, docs/37). The pictures are the synthetic scenes of removal_demo.py with the
maths of docs/37 applied by removal_ref.py. Run: python3 build.py (needs bs4). Not product code.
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
_PH = os.path.join(AS_DIR, "panel-heights.json")   # written by measure.mjs from the pages as they render at 1440 x 900 (empty on the first build)
PH = json.load(open(_PH)) if os.path.exists(_PH) else {}

# ---------------------------------------------------------------------------------------------------------------- icons
# The card glyph: a dashed circle (the selection) with a stroke through it that runs past the ring, "\" (the Bypass glyph is a solid ring with "/" inside it).
RM_ICON = '<circle cx="12" cy="12" r="7.5" stroke-dasharray="3.3 2.7"/><path d="M4 4l16 16"/>'
RM_ICON_B = '<circle cx="12" cy="12" r="7.5" stroke-dasharray="3.3 2.7"/><path d="M8.5 8.5l7 7M15.5 8.5l-7 7"/>'   # the alternative drawn on `states`: a cross inside the ring
BYPASS_ICON = '<circle cx="12" cy="12" r="8"/><path d="m6 18 12-12"/>'
M.ICON["removal"] = RM_ICON
RL_ICON = '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>'
BL_ICON = '<circle cx="12" cy="12" r="3"/><circle cx="12" cy="12" r="6.5" stroke-dasharray="2 2.6"/><circle cx="12" cy="12" r="10" stroke-dasharray="1.2 3.6"/>'
OBJ_ICON = '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/><path d="M20 3v4"/><path d="M22 5h-4"/>'
BRUSH_ICON = '<path d="m9.06 11.9 8.07-8.06a2.85 2.85 0 1 1 4.03 4.03l-8.06 8.08"/><path d="M7.07 14.94c-1.66 0-3 1.35-3 3.02 0 1.33-2.5 1.52-2 2.02 1.08 1.1 2.49 2.02 4 2.02 2.2 0 4-1.8 4-4.04a3.01 3.01 0 0 0-3-3.02z"/>'
SPOT_ICON = '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="2.4" fill="currentColor"/>'
TRASH = '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/>'
EYE_OFF = '<path d="M10.733 5.076a10.744 10.744 0 0 1 11.205 6.575 1 1 0 0 1 0 .696 10.747 10.747 0 0 1-1.444 2.49"/><path d="M14.084 14.158a3 3 0 0 1-4.242-4.242"/><path d="M17.479 17.499a10.75 10.75 0 0 1-15.417-5.151 1 1 0 0 1 0-.696 10.75 10.75 0 0 1 4.446-5.143"/><path d="m2 2 20 20"/>'
REFRESH = '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>'
SPOTS_ICON = '<circle cx="7" cy="8" r="2"/><circle cx="16" cy="6" r="1.2"/><circle cx="12" cy="14" r="3"/><circle cx="18" cy="17" r="1.6"/><circle cx="6" cy="18" r="1.2"/>'
INFO = C.INFO
WARN = '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>'

KIND_ICON = {"spot": SPOT_ICON, "brush": BRUSH_ICON, "object": OBJ_ICON}
KIND_NAME = {"spot": "Spot", "brush": "Brush", "object": "Object"}

TOOLS = ["Click object", "Brush", "Spot"]
METHODS = ["Auto", "Heal", "Fill"]
LINE_EMPTY = "Click an object, paint over it, or place a spot."
TOOL_LINE = {"spot": "Click the photo to place a spot. Drag to set its size.", "brush": "Paint over what to remove. ⌥-drag takes a part away.",
             "object": "Click the photo to add to the object. ⌥-click to take a part away.", "object_remove": "Click the photo to take a part away from the object.", "object_box": "Drag a box around the object."}
AUTO_LINE = {"heal": "Auto: healing", "fill": "Auto: filling", "both": "Auto: healing and filling"}
HEAL_LINE = "Copies a nearby patch and matches its tone."
FILL_LINE = "Filled from the rest of the photo."
SKIN_LINE = "Copying from skin only."
SKIN_SMALL = "Face too small to find. Copying from the whole photo."
SRC_HINT = "Drag the second outline to choose the source yourself."
SENT = {
    "nosrc": "Nothing to copy from here. Mark a smaller area, or check that there is similar texture nearby.",
    "noskin": "Nothing to copy from on this face. Mark a smaller area.",
    "big": "This area is too big to remove. Mark a smaller part, or remove it in pieces.",
    "nofound": "Nothing found there. Click another part of the object, or draw a box.",
    "nomodel": "The removal model is missing. Reinstall the app.",
    "empty": "Click the object on this photo.",
    "export": "Removal 3 can't be made. Nothing to copy from here. Mark a smaller area, or delete the removal, and export again.",
}
TIPS = {
    "Click object": "Click an object to select it.",
    "Brush": "Paint over what to remove.",
    "Spot": "Click to place a spot. Drag to set its size.",
    "Method": "Auto heals small marks. It fills larger ones, and lines with detail around them.",
    "Refresh": "Try another source",
    "Reset source": "Go back to the automatic source.",
    "Eye, on": "Turn this removal off.",
    "Eye, off": "Turn this removal on.",
    "Delete": "Delete this removal.",
    "Grow": "How far the fix reaches past the edge of what you marked.",
    "Edge": "How softly the fix blends in at its edge.",
    "Show spots": "Stretch the contrast so that dust and marks stand out.",
    "Threshold": "How faint a mark has to be to show. Higher shows fainter marks.",
}


# ---------------------------------------------------------------------------------------------------------------- panel pieces
def segmented(labels, active, label):
    s = S.segmented(labels, active, 352, label)
    return s.replace("min-w-max flex-none", "flex-1")


def clone_toggle(label, icon, on, cls, aria=None, disabled=False):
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
    if disabled:
        b["aria-disabled"] = "true"
    elif b.has_attr("aria-disabled"):
        del b["aria-disabled"]
    return str(b)


def small_button(label, icon=None, disabled=False):
    b = BeautifulSoup(M.FOOT, "html.parser").find("button")
    b.clear()
    if icon:
        b.append(BeautifulSoup(svg(icon, 14), "html.parser"))
    b.append(BeautifulSoup(f"<span>{label}</span>", "html.parser"))
    b["aria-describedby"] = ""
    if disabled:
        b["aria-disabled"] = "true"
    elif b.has_attr("aria-disabled"):
        del b["aria-disabled"]
    return str(b)


def icon_button(icon, label, on=False, extra_cls=""):
    e = BeautifulSoup(str(S.EYE_BTN), "html.parser")
    b = e.find("button")
    b["aria-label"] = label
    b["aria-pressed"] = "true" if on else "false"
    b["data-state"] = "on" if on else "off"
    p = b.find("svg")
    p.clear()
    p.append(BeautifulSoup(icon, "html.parser"))
    e.select_one(".sr-only").string = label
    if extra_cls:
        b["class"] = b.get("class", []) + [extra_cls]
    return str(e)


def removal_row(n, kind, method, state="ready", selected=False, enabled=True, sub_extra=""):
    """One row of the Removals card: the kind's glyph, "Removal n", the method the row resolved to and (unless it is Ready) its state, an eye and a delete."""
    st = {"ready": "", "finding": " · Finding…", "bad": " · Can't be made", "empty": ""}[state]
    sub = SENT["empty"] if state == "empty" else f"{method}{st}"
    if sub_extra:
        sub = sub_extra
    cls = "or-bad" if state == "bad" else ""
    eye = icon_button(S.EYE if enabled else EYE_OFF, "Turn this removal off" if enabled else "Turn this removal on", on=False)
    dele = icon_button(TRASH, "Delete this removal")
    dim = "" if enabled else ' data-disabled="true"'
    return (
        f'<div aria-label="Removal {n}, {KIND_NAME[kind]}" class="nv-maskrow or-row" data-selected="{"true" if selected else "false"}"{dim} role="button">'
        f'{svg(KIND_ICON[kind], 18, "class=\"nv-maskrow__glyph or-glyph\"")}<div class="nv-maskrow__text"><span class="nv-maskrow__name">Removal {n}</span>'
        f'<span class="nv-maskrow__sub {cls}">{sub}</span></div>{eye}{dele}</div>'
    )


def tools_card(tool=0, obj=0, line=None, brush=(30, 50), changed=False):
    """Tools: Click object · Brush · Spot (one active), the active tool's own controls and its line (docs/37 2.1)."""
    kind = ["object", "brush", "spot"][tool]
    rows = ""
    if kind == "brush":
        rows += C.srow("Size", brush[0], 1, 100, 30, f"{brush[0]}") + C.srow("Hardness", brush[1], 0, 100, 50, f"{brush[1]}%")
    ob = ""
    if kind == "object":
        ob = f'<div class="or-sub">{S.segmented(["Add point", "Remove point", "Box"], obj, 352, "Object tool").replace("min-w-max flex-none", "flex-1")}</div>'
    tl = line or (TOOL_LINE["object"] if kind == "object" and obj == 0 else TOOL_LINE["object_remove"] if kind == "object" and obj == 1 else TOOL_LINE["object_box"] if kind == "object" else TOOL_LINE[kind])
    return (
        f'<section class="ym-card" data-last="false">{C.head_of("Tools", None, "", "")}<div class="or-seg">{segmented(TOOLS, tool, "Selection tool")}</div>{ob}'
        f'<p class="ym-row-note" style="margin:8px 0 {"4px" if rows else "0"}">{tl}</p><div class="sk-rows">{rows}</div></section>'
    )


def removals_card(rows, count=None, tag_text=None):
    n = len(rows) if count is None else count
    tag = tag_text if tag_text is not None else (str(n) if n else None)
    body = f'<div class="nv-maskrows or-rows">{"".join(rows)}</div>' if rows else '<p class="ym-row-note" style="margin:0">Nothing is marked yet. Each thing you mark is listed here.</p>'
    return f'<section class="ym-card" data-last="false">{C.head_of("Removals", tag, "", "")}{body}</section>'


def selected_card(method=0, auto="heal", kind="spot", source="auto", variant=0, grow=0, edge=30, error=None, skin=False, skin_small=False, note=None, title="Selected removal", n_pieces=None,
                  changed=None):
    """Selected removal: Method, the line under it, Source (Heal only), Grow and Edge (docs/37 2.3 and 2.4)."""
    seg = segmented(METHODS, method, "Method")
    if method == 0:
        line = AUTO_LINE[auto]
        heals = auto in ("heal", "both")
    elif method == 1:
        line, heals = HEAL_LINE, True
    else:
        line, heals = FILL_LINE, False
    if n_pieces and heals:
        line += f" · {n_pieces} pieces"
    if skin_small:
        line2 = SKIN_SMALL
    elif skin:
        line2 = SKIN_LINE
    else:
        line2 = ""
    err = f'<div class="sk-note or-err" role="note" style="margin:10px 0 0">{svg(WARN, 16)}<p>{error}</p></div>' if error else ""
    line_html = f'<p class="ym-row-note or-line" style="margin:8px 0 0">{line}</p>' + (f'<p class="ym-row-note or-line" style="margin:2px 0 0">{line2}</p>' if line2 else "")
    src = ""
    if heals:
        txt = {"auto": "Automatic", "hand": "By hand"}[source]
        reset = source != "auto" or variant != 0
        src = (
            f'<div class="or-source"><span class="or-source__lab">Source</span><span class="or-source__val">{txt}</span>'
            f'{small_button("Refresh", REFRESH)}{S.link_button("Reset source", disabled=not reset)}</div>'
            f'<p class="ym-row-note" style="margin:0 0 4px">{("Source " + str(variant + 1) + " of 8. " if variant else "") + SRC_HINT}</p>'
        )
    g_def = 20 if kind == "object" else 0
    rows = C.srow("Grow", grow, -100, 100, g_def, (f"{grow:+d}".replace("-", "−") if grow else "0"), bipolar=True) + C.srow("Edge", edge, 0, 100, 30, f"{edge}")
    reset_l = S.link_button("Reset") if (grow != g_def or edge != 30 or (changed if changed is not None else False)) else ""
    return f'<section class="ym-card" data-last="false">{C.head_of(title, None, "", reset_l)}<div class="or-seg">{seg}</div>{line_html}{err}{src}<div class="sk-rows">{rows}</div></section>'


def view_card(spots=False, thr=50):
    t = clone_toggle("Show spots", SPOTS_ICON, spots, "or-view-on")
    key = '<span title="M shows the mask"><kbd class="pointer-events-none inline-flex h-5 w-fit min-w-5 items-center justify-center gap-1 rounded-control-xs border border-glass-border bg-fill px-1 font-glass-sans text-xs font-medium text-muted-foreground select-none" data-slot="kbd">M</kbd></span>'
    thr_row = C.srow("Threshold", thr, 0, 100, 50, f"{thr}", disabled=not spots)
    return (
        f'<section class="ym-card" data-last="true">{C.head_of("View", None, key, "")}<div class="or-views">{t}</div>'
        f'<div class="sk-rows">{thr_row}</div><p class="ym-row-note" style="margin:6px 0 0">The Show mask view is the toolbar\'s and the key M.</p></section>'
    )


def cards(tool=2, obj=0, rows=None, sel=None, spots=False, thr=50, tools_line=None, tools=True, brush=(30, 50), count=None, tag_text=None, **selkw):
    out = ""
    if tools:
        out += tools_card(tool, obj, tools_line if tools_line else (LINE_EMPTY if not rows else None), brush)
    out += removals_card(rows or [], count, tag_text)
    if sel is not None:
        out += selected_card(**sel)
    out += view_card(spots, thr)
    return out


# ---------------------------------------------------------------------------------------------------------------- tabs
_P05 = open(os.path.join(M.NODES, "05.html"), encoding="utf-8").read()
_TL = BeautifulSoup(_P05[_P05.find("<body"):], "html.parser").select_one("aside").select_one('[data-slot="tabs"]')
TAB = ("removal", "Removal", "detail", "ym-tab-detail-removal", "ym-tabpanel-removal")


def tabs1():
    t = BeautifulSoup(str(_TL), "html.parser")
    lst = t.select_one('[role="tablist"]')
    btns = lst.select('[role="tab"]')
    proto = str(btns[0])
    for b in btns:
        b.decompose()
    key, label, dt, tid, pid = TAB
    b = BeautifulSoup(proto, "html.parser").find("button")
    b.string = label
    b["id"], b["aria-controls"], b["data-tab"] = tid, pid, dt
    b["aria-selected"], b["data-state"], b["tabindex"] = "true", "active", "0"
    lst.append(b)
    lst["data-tab"] = dt
    return str(t)


def aside(headhtml, cardshtml):
    key, label, dt, tid, pid = TAB
    return (
        f'<aside aria-label="Tools" class="ym-tools" data-tab="{dt}">{headhtml}{tabs1()}'
        f'<div aria-labelledby="{tid}" class="ym-tools__scroll" data-tab="{dt}" id="{pid}" role="tabpanel">{cardshtml}</div>{M.FOOT}</aside>'
        '<div aria-live="polite" class="sr-only"></div></div></div>'
    )


def head(line, bypass_on=False, num="02"):
    h = M.head("removal", "Object Removal", line, pressed_on=bypass_on)
    return re.sub(r'<span class="ym-nodehead__chip">.*?</span>', f'<span class="ym-nodehead__chip" style="font-size:12px;font-weight:800">{num}</span>', h, count=1, flags=re.S)


# ---------------------------------------------------------------------------------------------------------------- the page
def page(title, inner):
    return (
        f'<!doctype html>\n{M.HTML_TAG}<head>\n<meta charset="utf-8"/>\n<meta content="width=device-width, initial-scale=1.0" name="viewport"/>\n<meta content="dark" name="color-scheme"/>\n'
        f'<title>Yellowmoon · {title}</title>\n<link href="../../../mixers/html/app.css" rel="stylesheet"/>\n<link href="../../../nodes/html/nv.css" rel="stylesheet"/>\n'
        f'<link href="../../../mixers/html/mixers.css" rel="stylesheet"/>\n<link href="../../../skin/html/skin.css" rel="stylesheet"/>\n<link href="../../../colour-uniform/html/cc.css" rel="stylesheet"/>\n<link href="../or.css" rel="stylesheet"/>\n</head>\n{inner}\n{M.SCRIPT}</body></html>\n'
    )


def write(name, html, scroll=None):
    os.makedirs(os.path.join(HERE, "pages"), exist_ok=True)
    if scroll is not None:
        html = html.replace("</body>", f"<script>window.addEventListener('load',()=>setTimeout(()=>{{const s=document.querySelector('.ym-tools__scroll');if(s)s.scrollTop={scroll};}},60));</script></body>")
    with open(os.path.join(HERE, "pages", name), "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote", name, len(html))


def rm_card(g, key, x, y, num, thumb_, selected=False, bypass=False, dead=False, name="Object Removal"):
    g.corrector(key, name, x, y, num, thumb_, masks=("cu",), selected=selected, bypass=bypass, dead=dead)
    h = g.html[-1]
    h = h.replace(f'data-glyph="cu">{M.HALF}', f'data-glyph="removal">{svg(RM_ICON, 14)}')
    g.html[-1] = h


_NF = BeautifulSoup(open(os.path.join(M.NODES, "03.html"), encoding="utf-8").read()[open(os.path.join(M.NODES, "03.html"), encoding="utf-8").read().find("<body"):], "html.parser").select_one(".nv-found")


def pill(text, icon=OBJ_ICON):
    """The glass pill at the top centre of the photo (the Object found pill of docs/11)."""
    p = BeautifulSoup(str(_NF), "html.parser").find("span")
    p.clear()
    p.append(BeautifulSoup(svg(icon, 13) + text, "html.parser"))
    return str(p)


def photo(src, overlay="", name="Street", sub="2026-12-12 · synthetic scene", chip=None, camera="Sony A1 · A1M02214 · ISO 100 · 1/250 · f/8"):
    pre = S.photo_prefix("portrait", False, 28, name=name, sub=sub, overlay=overlay, camera=camera)
    pre = re.sub(r'(class="ym-photo-cell__image"[^>]*?src=")[^"]*(")', rf"\g<1>{AS}{src}\g<2>", pre)
    if chip:
        pre = pre.replace("Signature · 100%", chip)
    return pre


def graph(before, after, selected=True, bypass=False, dead=False):
    g = M.Graph()
    mid = 160
    xs = [120, 334]
    g.marker("input", "Input", xs[0] - 86, mid)
    g.corrector("main", "Main", xs[0], mid - 56, "01", AS + before)
    rm_card(g, "rm", xs[1], mid - 56, "02", AS + after, selected=selected, bypass=bypass, dead=dead)
    g.marker("output", "Output", xs[1] + 150 + 86, mid)
    for a, b in (("input", "main"), ("main", "rm"), ("rm", "output")):
        g.link(a, b)
    return g


def node_page(name, title, src, cardshtml, before=None, thumb=None, overlay="", mask_on=False, bypass_on=False, extra="", line="No removals", pname="Street", chip=None, scroll=None,
              dead=False, selected=True, camera="Sony A1 · A1M02214 · ISO 100 · 1/250 · f/8"):
    pre = photo(src, overlay, name=pname, chip=chip, camera=camera)
    g = graph(before or src, thumb or src, bypass=bypass_on, dead=dead, selected=selected)
    inner = pre + C.editor(g.render(h=327), mask_on, "detail") + aside(head(line, bypass_on), cardshtml) + extra
    write(name, page(title, inner), scroll)


def callout(left, top, text, width=360):
    left, top, width = 640, 590, 385     # the free part of the graph canvas, right of the Output marker
    return f'<div class="sk-callout" style="left:{left}px;top:{top}px;max-width:{width}px">{text}</div>'


# ---------------------------------------------------------------------------------------------------------------- outlines on the photo (1500 x 1000 scene units)
def ring_outline(cx, cy, r, sel=False):
    col = "#ffc20e" if sel else "#fff"
    return (f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="{r:.0f}" fill="none" stroke="#000" stroke-opacity=".55" stroke-width="{8 if sel else 7}"/>'
            f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="{r:.0f}" fill="none" stroke="{col}" stroke-width="{4.2 if sel else 3.2}"/>')


def path_outline(d, sel=False, shift=(0, 0), dash=None, op=1.0):
    col = "#ffc20e" if sel else "#fff"
    tr = f' transform="translate({shift[0]},{shift[1]})"' if shift != (0, 0) else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="{d}"{tr} fill="none" stroke="#000" stroke-opacity="{0.55 * op}" stroke-width="{8 if sel else 7}" stroke-linejoin="round"{da}/>'
            f'<path d="{d}"{tr} fill="none" stroke="{col}" stroke-opacity="{op}" stroke-width="{4.2 if sel else 3.2}" stroke-linejoin="round"{da}/>')


def join_line(p, q, dot=True):
    d = f'M{p[0]:.0f} {p[1]:.0f}L{q[0]:.0f} {q[1]:.0f}'
    s = (f'<path d="{d}" fill="none" stroke="#000" stroke-opacity=".55" stroke-width="7" stroke-linecap="round"/><path d="{d}" fill="none" stroke="#ffc20e" stroke-width="3.2" stroke-dasharray="10 8" stroke-linecap="round"/>')
    if dot:
        for x, y in (p, q):
            s += f'<circle cx="{x:.0f}" cy="{y:.0f}" r="6" fill="#ffc20e" stroke="#000" stroke-opacity=".55" stroke-width="2.5"/>'
    return s


def overlay_svg(inner):
    return f'<svg class="sk-over" viewBox="0 0 1500 1000" preserveAspectRatio="xMidYMid meet">{inner}</svg>'


def plus_marker(x, y, sign="+"):
    d = "M-9 0H9M0 -9V9" if sign == "+" else "M-9 0H9"
    fill = "#fff" if sign == "+" else "#222"
    stroke = "#ffc20e" if sign == "+" else "#fff"
    return (f'<g transform="translate({x:.0f},{y:.0f})"><circle r="19" fill="{fill}" fill-opacity="{0.95 if sign == "+" else 0.85}" stroke="{stroke}" stroke-width="4"/>'
            f'<path d="{d}" stroke="{"#111" if sign == "+" else "#fff"}" stroke-width="4" stroke-linecap="round" fill="none"/></g>')


# ---------------------------------------------------------------------------------------------------------------- pages
def sky_rows(sel=2, extra_state=None):
    rows = []
    for i in range(6):
        rows.append(removal_row(i + 1, "spot", "Heal", selected=(i == sel)))
    rows.append(removal_row(7, "brush", "Heal"))
    return rows


def sky_outlines(sel=2, with_source=True):
    out = ""
    for i, s in enumerate(N["sky"][:6]):
        out += ring_outline(s["cx"], s["cy"], s["r"] + 6, sel=(i == sel))
    out += path_outline(N["sky"][6]["path"], sel=False)
    if with_source:
        s = N["sky"][sel]
        dx, dy = s["off"]
        out += join_line((s["cx"], s["cy"]), (s["cx"] + dx, s["cy"] + dy), dot=False)
        out += ring_outline(s["cx"] + dx, s["cy"] + dy, s["r"] + 6, sel=True).replace('stroke-width="4.2"', 'stroke-width="3.4" stroke-dasharray="8 7"')
    return out


def page01():
    g = M.Graph()
    mid = 160
    xs = [120, 334]
    g.marker("input", "Input", xs[0] - 86, mid)
    g.corrector("main", "Main", xs[0], mid - 56, "01", AS + "street-before.jpg")
    g.corrector("c2", "Warmth", xs[1], mid - 56, "02", AS + "street-before.jpg", selected=True)
    g.marker("output", "Output", xs[1] + 150 + 86, mid)
    for a, b in (("input", "main"), ("main", "c2"), ("c2", "output")):
        g.link(a, b)
    pre = photo("street-before.jpg")
    aside06 = M.BODY06[M.BODY06.find("<aside"): M.BODY06.find("</aside>") + 8].replace('src="../assets/', 'src="' + S.A).replace("Mountain", "Warmth").replace("Corrector · 2 masks", "Corrector · whole photo")
    tail = '<div aria-live="polite" class="sr-only"></div></div></div>'
    inner = pre + M.editor(g.render(h=327), M.BAR06, False, add_open=True, mask_off=False) + aside06 + tail + add_menu()
    inner += callout(620, 596, "<b>One new item, after Relight.</b> Adds an Object Removal node <b>right after Main</b>, whatever is selected, and selects it with the Spot tool ready (docs/37 §5). The node is placed there because removal belongs first: later nodes change the picture it removes from. Off at 64 nodes, with the usual tooltip.", 420)
    write("01.html", page("Add node menu", inner))


def add_menu(highlight="Object Removal"):
    items = [
        ("Corrector", "corrector", "Grades all or part of the photo."),
        ("Film", "film", "Models a colour negative, a print and a scan."),
        ("Face Refinement", "face_refinement", "Refines each face: skin, under-eyes and teeth."),
        ("Colour Uniform", "color_uniform", "Pulls colours toward one colour."),
        ("Blur", "blur", "Soft, lens, motion or zoom blur."),
        ("Relight", "relight", "Directional, point, spot or fill light."),
        ("Object Removal", "removal", "Remove dust, marks and objects."),
        None,
        ("Parallel", "parallel", "Grade branches side by side."),
        ("Layer", "layer", "Blend one branch over another."),
        ("Splitter and combiner", "split-menu", "Split a picture, then join it again."),
    ]
    M.ICON.setdefault("color_uniform", C.CC_ICON)
    M.ICON.setdefault("blur", BL_ICON)
    M.ICON.setdefault("face_refinement", S.FACE_ICON)
    M.ICON.setdefault("relight", RL_ICON)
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
        '<div data-radix-popper-content-wrapper="" style="position:fixed;left:12px;bottom:366px;z-index:50;">'
        f'<div aria-label="Add node" class="{M.MENU_CLASS} ym-add-node-menu" data-slot="dropdown-menu-content" data-state="open" role="menu" '
        f'style="width:356px;outline:none;--glass-liquid-opacity:90%;--glass-liquid-blur:22px">{"".join(out)}</div></div>'
    )


def page02():
    cursor = ring_outline(880, 520, 9)   # the Spot tool's cursor: a ring at the starting radius of 0.4 % of the long edge
    node_page("02.html", "Object Removal, a new node", "street-before.jpg", cards(tool=2, rows=[]), line="No removals", overlay=overlay_svg(cursor),
              extra=callout(560, 600, "<b>A new node.</b> It has no removals and renders as the identity; the Spot tool is ready, so the first click on the photo makes a removal. The ring on the photo is the Spot tool's cursor at its starting size. One tab, four cards: Tools, Removals, Selected removal (when there is one) and View.", 400), scroll=0)


def page03():
    rows = sky_rows(2)
    sel = dict(method=0, auto="heal", kind="spot", source="auto")
    inner_over = overlay_svg(sky_outlines(2, True))
    node_page("03.html", "Dust on a sky", "sky-showmask.jpg", cards(tool=2, rows=rows, sel=sel, tools=True), before="sky-before.jpg", thumb="sky-after.jpg", overlay=inner_over,
              mask_on=True, line="7 removals", pname="Sky", chip="Removal · Spot", camera="Sony A1 · A1M02215 · ISO 100 · 1/200 · f/11", scroll=140,
              extra=callout(430, 600, "<b>Six spots and a wire.</b> Show mask is on: the pink is the union of the holes with their edge ramps, the key the node hands on. Each hole has its outline, the selected one in yellow with its source: a second outline of the same shape, joined to it by a line. Every spot is a Heal that Auto chose; the wire is a Brush.", 430))


def page04():
    f = N["face"]
    m = f["mole"]
    dx, dy = m["alt"]
    over = path_outline(f["hair"]["path"], sel=False) + ring_outline(m["cx"], m["cy"], m["r"] + 5, sel=True)
    over += join_line((m["cx"], m["cy"]), (m["cx"] + dx, m["cy"] + dy), dot=False)
    over += ring_outline(m["cx"] + dx, m["cy"] + dy, m["r"] + 5, sel=True).replace('stroke-width="4.2"', 'stroke-width="3.4" stroke-dasharray="8 7"')
    rows = [removal_row(1, "spot", "Heal", selected=True), removal_row(2, "brush", "Heal")]
    sel = dict(method=0, auto="heal", kind="spot", source="auto", variant=1, skin=True)
    node_page("04.html", "Heal on a face", "face-after-refresh.jpg", cards(tool=2, rows=rows, sel=sel, tools=True), before="face-before.jpg", overlay=overlay_svg(over), line="2 removals", pname="Portrait",
              chip="Removal · Spot", camera="Sony A1 · A1M02216 · ISO 100 · 1/250 · f/2.8", scroll=170,
              extra=callout(430, 600, "<b>A mole and a hair.</b> The hole is on skin, so Auto heals it and the source is kept on the same face's skin. The source outline (dashed) is joined to the hole by a line; Refresh took the second of the best eight candidates, so the note under Source reads \"Source 2 of 8\" and Reset source is on.", 430))


def page05():
    L_ = N["lane"]
    over = path_outline(L_["path"], sel=True)
    for s in L_["segs"]:
        cx, cy = s["c"]
        over += (f'<path d="M{s["xs"][0]} {cy - 22:.0f}v44" stroke="#000" stroke-opacity=".5" stroke-width="5"/><path d="M{s["xs"][0]} {cy - 22:.0f}v44" stroke="#fff" stroke-width="2.5"/>')
    # the source of each segment: its own strip, a dashed outline of the segment's place moved by its offset
    for s in L_["segs"]:
        dx, dy = s["off"]
        x0, x1 = s["xs"]
        ymid = s["c"][1] + dy
        over += (f'<path d="M{x0 + dx} {ymid - 9:.0f}H{x1 + dx}v18H{x0 + dx}z" fill="#ffc20e" fill-opacity=".14" stroke="#000" stroke-opacity=".5" stroke-width="5" stroke-dasharray="9 7"/>'
                 f'<path d="M{x0 + dx} {ymid - 9:.0f}H{x1 + dx}v18H{x0 + dx}z" fill="none" stroke="#ffc20e" stroke-width="2.6" stroke-dasharray="9 7"/>')
    rows = [removal_row(1, "brush", "Heal", selected=True)]
    sel = dict(method=0, auto="heal", kind="brush", source="auto", n_pieces=N["lane_segments"])
    node_page("05.html", "A thin stroke along a road marking", "street-lane-after.jpg", cards(tool=1, rows=rows, sel=sel, brush=(8, 50), tools_line=TOOL_LINE["brush"]), before="street-before.jpg",
              overlay=overlay_svg(over), line="1 removal", pname="Street", chip="Removal · Brush", scroll=0,
              extra=callout(430, 600, f"<b>A Brush stroke over a lane line.</b> The hole is {N['lane_t_px']:.0f} px thick, {N['lane_t_over_L'] * 100:.2f} % of the long edge, so it is small and Auto heals it, in {N['lane_segments']} short pieces of at most 0.10 of the long edge (the ticks). Each piece has its own source strip beside it (dashed); the tone is matched along the whole stroke.", 430))


def page06():
    over = path_outline(N["bin_path"], sel=True) + plus_marker(1100, 520, "+") + f'<g opacity=".0"></g>'
    over += f'<div></div>' if False else ""
    pill_html = f'<div class="or-pill">{pill("Object found · 0.4 s")}</div>'
    rows = [removal_row(1, "object", "Fill", state="finding", selected=True)]
    sel = dict(method=0, auto="fill", kind="object", source="auto", grow=20, edge=30)
    node_page("06.html", "An Object click on a bin", "street-before.jpg", cards(tool=0, obj=0, rows=rows, sel=sel), overlay=overlay_svg(over) + pill_html, line="Finding… (1 of 1)", pname="Street",
              chip="Removal · Object", scroll=60,
              extra=callout(430, 600, "<b>One click on the bin.</b> The pill is the Object tool's; the yellow outline is the hole, the mask grown by Grow 20 (0.2 % of the long edge) so it catches the edge. While the fix is found the node is the identity and the head says Finding…. Edge 30 is the blend outside the outline.", 430))


def page08():
    over = ""
    rows = sky_rows(2)
    node_page("08.html", "Show spots", "sky-spots-50.jpg", cards(tool=2, rows=rows, tools=False, spots=True, thr=50), before="sky-before.jpg", thumb="sky-after.jpg", overlay="", line="7 removals", pname="Sky",
              chip="Spots", camera="Sony A1 · A1M02215 · ISO 100 · 1/200 · f/11", scroll=0, selected=True,
              extra=callout(430, 600, "<b>Show spots</b> shows the node's input with its local contrast stretched, so six specks and the wire stand out as dark dots and a line (the clouds' edges come up too). It is a view: nothing is patched, copied or exported. Threshold 50 is 0.1 stop.", 430))


def page12():
    s = open(os.path.join(M.NODES, "04.html"), encoding="utf-8").read()
    s = s.replace('src="../assets/', 'src="' + S.A)
    s = s.replace('src="' + S.A + 'photo-graded.jpg"', f'src="{AS}street-bin-after.jpg"')
    s = s.replace("This photo has 4 nodes.", "This photo has 2 nodes.").replace("Provence", "Street")
    s = s.replace(S.A + "strip-2-graded.jpg", AS + "street-bin-after.jpg")
    for i, nm in zip((1, 3, 4, 5, 6, 7), ("sky-before", "fence-before", "face-before", "sky-after", "fence-after", "street-lane-after")):
        s = s.replace(S.A + f"strip-{i}.jpg", AS + nm + ".jpg")
    s = re.sub(r"Sony A1 · A1M\d+ · ISO \d+ · 1/\d+ · f/[\d.]+", "Sony A1 · A1M02214 · ISO 100 · 1/250 · f/8", s)
    s = re.sub(r'(<link[^>]*href=")\.\./(app\.css|nv\.css)', lambda m_: m_.group(1) + ("../../../mixers/html/app.css" if m_.group(2) == "app.css" else "../../../nodes/html/nv.css"), s)
    s = s.replace("</head>", '<link href="../../../mixers/html/mixers.css" rel="stylesheet"/><link href="../../../skin/html/skin.css" rel="stylesheet"/><link href="../../../colour-uniform/html/cc.css" rel="stylesheet"/><link href="../or.css" rel="stylesheet"/></head>', 1)
    s = s.replace("<title>Yellowmoon</title>", "<title>Yellowmoon · Simple view</title>")
    s = s.replace("</body>", '<div class="sk-callout" style="left:24px;top:132px;max-width:380px"><b>Simple view.</b> The Object Removal node has no controls here: the photo shows the result, and the notice counts the node. Open nodes goes to the node view, where the removals are made.</div></body>', 1)
    write("12.html", s)


# ---------------------------------------------------------------------------------------------------------------- sheets
SHEET_HEAD = '<body><div class="mx-sheet sk-sheet">'


def tile(src, title, line, cls=""):
    return f'<figure class="or-tile {cls}"><img src="{AS}{src}" alt="{title}"><figcaption><b>{title}</b>{line}</figcaption></figure>'


def panel_fragment(headline, cardshtml, bypass=False):
    return head(headline, bypass) + f'<div class="ym-tools__scroll" data-tab="detail" style="overflow:visible;height:auto">{cardshtml}</div>'


def tabbed_panel(headline, cardshtml, bypass=False):
    return head(headline, bypass) + tabs1() + f'<div class="ym-tools__scroll" data-tab="detail" style="overflow:visible;height:auto">{cardshtml}</div>'


def sheet_card(caption, body, note=""):
    n = f"<small>{note}</small>" if note else ""
    return f'<figure class="sk-cell"><div class="sk-cell__stage sk-panel ym-tools" data-tab="detail" style="width:400px">{body}</div><figcaption>{caption}{n}</figcaption></figure>'


def page07():
    n = N
    table = (
        '<b>Mean absolute error inside the hole, in LogC4 codes (one stop is 0.0648)</b><table><tr><th></th><th>Before</th><th>After the stand-in</th></tr>'
        f'<tr><td>Bin on the street</td><td class="n">{n["bin_error_before"]:.3f}</td><td class="n">{n["bin_error_after"]:.3f}</td></tr>'
        f'<tr><td>Bin in front of a fence</td><td class="n">{n["fence_error_before"]:.3f}</td><td class="n">{n["fence_error_after"]:.3f}</td></tr></table>'
        'The error is against the same scene drawn without the bin. It looks small for the fence because most of the hole is lawn and hedge; it does not see that the pickets are broken, which the picture does. The two numbers are the stand-in\'s, not the bench\'s.'
    )
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Object Removal · a Fill, and where Fill goes wrong</h1>'
        f'<p class="mx-sheet__sub"><b>These pictures are not the bench\'s.</b> The Fill method is chosen after OR-02 (<code>docs/37</code> §3.6); here Fill is a <b>stand-in</b> in <code>removal_ref.py</code> (<code>fill_standin</code>): each strip of ten rows of the hole copies one horizontal shift of the photo, chosen on a blurred rim, so it looks at colour and texture and not at structure. The seam is then matched by the tone membrane of §4.2 and the grain of §4.3, as every Fill is. The Object hole is the bin grown by Grow 20 ({n["bin_hole_share_pct"]} % of the frame); the interface does not change with the method. Synthetic scenes; nobody\'s likeness.</p>'
        '<section><h2>A bin in front of a wall, a pavement and a kerb: texture the photo has on both sides</h2><div class="or-grid3">'
        + tile("street-bin-crop-before.jpg", "Before", "A wheelie bin on the pavement. Object click, Grow 20, Edge 30; Auto chose Fill, as the hole is 164 px thick (0.109 of the long edge).")
        + tile("street-bin-crop-after.jpg", "After: Fill (stand-in)", "The wall courses, the pavement and the kerb run on. The pavement is a little flat and a soft step shows where the strips change shift: the stand-in's, not the bench's.")
        + tile("street-bin-crop-truth.jpg", "The same scene drawn without the bin", "What a perfect fill would give.")
        + '</div></section>'
        '<section><h2>The same bin in front of a fence: structure the photo only has on both sides</h2><div class="or-grid3">'
        + tile("fence-crop-before.jpg", "Before", "A weathered fence (pickets of 26 to 41 px, gaps of 12 to 29 px, two rails) with the bin standing in front of it.")
        + tile("fence-crop-after.jpg", "After: Fill (stand-in), the failure", "The fill has the fence's texture and not its structure: pickets end in the middle, doubled edges, a rail that does not meet. Fill works on texture, not on structure (<code>docs/37</code> §1, §3.6).")
        + tile("fence-crop-truth.jpg", "The same scene drawn without the bin", "The pickets run on behind the bin.")
        + f'</div><div class="or-note">{table}</div></section>'
        '<section><h2>What the person does about it</h2><div class="or-note">The panel says nothing about this: no score and no warning, because the node cannot tell a good fill from a bad one. The person looks, then marks less (the bin in two pieces), switches the Method to Heal for a part with a source they place by hand, or accepts it. <i>Question 6 in <code>mockup-notes.md</code>.</i></div></section></div>'
    )
    write("07.html", page("Fill and its failure", inner))


def page08b():
    n = N
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Object Removal · Show spots, the Threshold, and what it reads</h1>'
        '<p class="mx-sheet__sub">Show spots (<code>docs/37</code> §2.6): <code>d = Y − G<sub>σ</sub>(Y)</code>, <code>shown = clamp(0.5 + d / (2T), 0, 1)</code>, σ = 0.006 of the long edge (9 px on this 1500 px picture), <code>T = 0.0065 · 2<sup>(50 − slider)/25</sup></code> codes. The sky has six specks of 3 to 5 px radius that take 0.18 to 0.27 stop (12 to 17 %) off the signal, and a wire 3.2 px wide.</p>'
        '<section><h2>The photo, and Show spots at three Thresholds (what the app shows)</h2><div class="or-grid4">'
        + tile("sky-before.jpg", "The photo as the node receives it", "Six specks and a wire. At this size only the wire can be seen.", "or-small")
        + tile("sky-spots-25.jpg", f"Threshold 25 · T = {n['spots_T_25_codes']:.4f} codes ({n['spots_T_25_stops']:.2f} stop)", "Only the strongest marks leave grey; the clouds' edges are quiet.", "or-small")
        + tile("sky-spots-50.jpg", f"Threshold 50 (the default) · T = {n['spots_T_50_codes']:.4f} ({n['spots_T_50_stops']:.2f} stop)", f"{n['spots_seen_at_50']} of 6 specks read past 0.75 or below 0.25 grey. The wire is a black line.", "or-small")
        + tile("sky-spots-75.jpg", f"Threshold 75 · T = {n['spots_T_75_codes']:.4f} ({n['spots_T_75_stops']:.2f} stop)", "Everything fainter shows too: the grain and the cloud texture come up with the dust.", "or-small")
        + '</div></section>'
        '<section><h2>After the seven removals</h2><div class="or-grid4">'
        + tile("sky-after.jpg", "The photo after the node", "Six specks and the wire are gone; nothing outside the holes and their ramps has changed by a bit.", "or-small")
        + tile("sky-spots-after.jpg", "The same formula on the node's output (not a view the app has)", f"{n['spots_seen_at_50_after']} of 6 specks read as marks. <b>The app's Show spots reads the node's input, so it cannot show this.</b>", "or-small")
        + tile("sky-crop-before.jpg", "Crop, before", "The speck at the left of the sky, 3 times.", "or-small")
        + tile("sky-crop-after.jpg", "Crop, after", f"Healed from a patch of sky {abs(n['sky'][0]['off'][0])} px to the side; mean error in the hole {n['sky_mean_abs_error_in_holes_codes_before']:.4f} → {n['sky_mean_abs_error_in_holes_codes_after']:.4f} codes.", "or-small")
        + '</div><div class="or-note">The finding for the owner (question 1): after the dust is removed, Show spots as drawn in the spec still shows it, because it reads the node\'s <i>input</i>. A person who turns it on to check the work sees every speck they have just removed. Lightroom\'s Visualize Spots shows the picture as edited. Recommended: read the node\'s <i>output</i> with the removals on, and let the eye on a row turn one off to see what it did.</div></section></div>'
    )
    write("08b.html", page("Show spots thresholds", inner))


def page09():
    # the node card in four states, then the panel states
    def node_cell(caption, note="", **kw):
        g = M.Graph()
        rm_card(g, "s", 47, 90, "02", AS + "street-bin-after.jpg", **kw)
        return f'<figure class="mx-cell" style="width:250px"><div class="mx-cell__stage" style="height:230px">{g.render(250, 230)}</div><figcaption>{caption}{("<small>" + note + "</small>") if note else ""}</figcaption></figure>'

    cells = [node_cell("Normal", "numbered like Blur; the node's glyph beside the number"), node_cell("Selected", selected=True), node_cell("Bypassed", "half-strength thumbnail and the slash", bypass=True),
             node_cell("Not connected", "45 %, tooltip \"Not connected to the output.\"", dead=True)]
    R = removal_row
    ready3 = [R(1, "spot", "Heal"), R(2, "brush", "Heal"), R(3, "object", "Fill", selected=True)]
    panels = []

    def P(cap, line, cardshtml, note, bypass=False):
        panels.append(sheet_card(cap, tabbed_panel(line, cardshtml, bypass), note))

    P("Ready", "3 removals", removals_card(ready3) + selected_card(method=0, auto="fill", kind="object", grow=20), "Ready is not written on a row: it is the normal state. The head counts the removals")
    five = [R(1, "spot", "Heal"), R(2, "spot", "Heal"), R(3, "brush", "Heal", state="finding", selected=True), R(4, "object", "Fill", state="finding"), R(5, "spot", "Heal", state="finding")]
    P("Finding… (2 of 5)", "Finding… (2 of 5)", removals_card(five) + selected_card(method=0, auto="heal", kind="brush"), "The head counts the analyses; a row that is still being found says so and renders as the identity. The controls stay usable")
    bad = [R(1, "spot", "Heal"), R(2, "spot", "Heal", state="bad", selected=True)]
    P("Can't be made: no source", "Can't be made", removals_card(bad) + selected_card(method=0, auto="heal", kind="spot", error=SENT["nosrc"]), "In the viewer the removal is the identity; its row says why and the head says Can't be made")
    P("Can't be made: skin", "Can't be made", removals_card(bad) + selected_card(method=0, auto="heal", kind="spot", skin=True, error=SENT["noskin"]), "A hole on a face whose skin has nothing to copy from")
    P("Too big", "Can't be made", removals_card([R(1, "brush", "Fill", state="bad", selected=True)]) + selected_card(method=0, auto="fill", kind="brush", error=SENT["big"]), "One hole is at most 8 % of the photo, all the holes of a node together 25 % (starting values)")
    P("Nothing found", "Can't be made", removals_card([R(1, "object", "Fill", state="bad", selected=True)]) + selected_card(method=0, auto="fill", kind="object", grow=20, error=SENT["nofound"]), "An Object click that found no mask (Question 5)")
    P("An empty selection", "1 removal", removals_card([R(1, "object", "Fill", state="empty", selected=True)]) + selected_card(method=0, auto="fill", kind="object", grow=20), "A pasted Object removal arrives empty, and changes nothing. Click the object on this photo, as the mask row says")
    P("Model missing", "Can't be made", removals_card([R(1, "object", "Fill", state="bad", selected=True)]) + selected_card(method=2, auto="fill", kind="object", grow=20, error=SENT["nomodel"]), "Only when a model ships and its weights are absent. Heal is unaffected")
    P("Face too small", "2 removals", removals_card(ready3[:2]) + selected_card(method=0, auto="heal", kind="spot", skin_small=True), "A face under 200 px across is not found; the mole gets the plain rule")
    P("Bypassed", "Bypassed", removals_card(ready3) + selected_card(method=0, auto="fill", kind="object", grow=20), "The head's Bypass is on; the node passes its picture through, its key still carries the holes", bypass=True)
    P("Not connected", "Not connected", removals_card(ready3) + selected_card(method=0, auto="fill", kind="object", grow=20), "Not on a path to the Output: the card is at 45 % in the graph; the panel is unchanged")
    exp = (
        '<figure class="sk-cell"><div class="sk-cell__stage" style="width:400px;padding:18px 18px 20px;background:oklch(0.2 0 0)"><div style="font-weight:800;font-size:15px;margin-bottom:10px">Export</div>'
        '<div style="display:flex;justify-content:space-between;font-size:13px;margin-bottom:12px"><span>A1M02214.ARW</span><span style="color:var(--glass-label-secondary)">Not exported</span></div>'
        f'<div class="sk-note or-err" role="note" style="margin:0">{svg(WARN, 16)}<p>{SENT["export"]}</p></div></div>'
        '<figcaption>An export refused<small>The first removal that can\'t be made stops that photo, with its own sentence (ym: error kind). A removal that is only still Finding does not stop an export: the export makes its own analysis.</small></figcaption></figure>'
    )
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Object Removal · card and panel states</h1>'
        '<p class="mx-sheet__sub">Each sentence is the spec\'s (<code>docs/37</code> §6.2). The panel is 400 px wide, as in the app. The pictures are synthetic.</p>'
        f'<section><h2>Node card</h2><div class="mx-row">{"".join(cells)}</div></section>'
        f'<section><h2>Panel</h2><div class="mx-row sk-grid">{"".join(panels)}{exp}</div></section></div>'
    )
    write("09.html", page("States of the node and the panel", inner))


def page10():
    R = removal_row
    rows = [R(1, "object", "Fill", selected=True), R(2, "brush", "Heal"), R(3, "brush", "Heal and fill"), R(4, "spot", "Heal"), R(5, "spot", "Heal"), R(6, "spot", "Heal", enabled=False), R(7, "object", "Fill", state="finding"),
            R(8, "object", "Fill", state="empty")]
    over = path_outline(N["bin_path"], sel=True) + path_outline(N["lane"]["path"], sel=False)
    over += ring_outline(300, 190, 10) + ring_outline(1190, 120, 10) + ring_outline(560, 930, 10)
    sel = dict(method=0, auto="fill", kind="object", grow=20)
    node_page("10.html", "The Removals list", "street-before.jpg", cards(rows=rows, sel=sel, tools=False, count=8), before="street-before.jpg", thumb="street-both-after.jpg", overlay=overlay_svg(over), line="8 removals", pname="Street",
              chip="Removal · Object", scroll=0,
              extra=callout(430, 600, "<b>Eight rows.</b> Each has its kind's glyph, a number, what Auto resolved it to (Heal, Fill, Heal and fill), its state when it is not Ready, an eye and a delete. Row 6 is turned off (the eye is crossed, the row is dimmed); row 7 is being found; row 8 has no selection yet. The list keeps the order the removals were made in.", 430))


def page11():
    c1 = selected_card(method=0, auto="heal", kind="spot", skin=True) + ""
    c2 = selected_card(method=0, auto="fill", kind="object", grow=20)
    c3 = selected_card(method=0, auto="both", kind="brush", n_pieces=3)
    c4 = selected_card(method=1, kind="spot", source="hand")
    c5 = selected_card(method=2, kind="object", grow=20)
    c6 = selected_card(method=2, kind="object", grow=20, skin=True)
    cells = [
        sheet_card("Auto, healing", tabbed_panel("2 removals", c1), "Auto chose Heal for a small hole; on skin the line adds Copying from skin only."),
        sheet_card("Auto, filling", tabbed_panel("1 removal", c2), "A larger hole is filled: the line says so, and Source is not offered."),
        sheet_card("Auto, healing and filling", tabbed_panel("1 removal", c3), "A stroke with a thin part and a wide part is two pieces: the rule is applied to each."),
        sheet_card("Heal, a source moved by hand", tabbed_panel("1 removal", c4), "The source is the person's: Reset source is on."),
        sheet_card("Fill", tabbed_panel("1 removal", c5), "Filled from the rest of the photo. No Source row."),
        sheet_card("Fill on a face", tabbed_panel("1 removal", c6), "A Fill on skin is also skin-only."),
    ]
    ph = PH.get("method", {})
    fit = ""
    if ph:
        fit = (f'<p class="mx-sheet__sub">Measured in Chromium with the app\'s Figtree at 1440 × 900: the Method control is {ph["seg_width"]} px wide, each of the three segments {ph["seg"][0]["item_px"]} px; '
               f'the longest label, "{max(ph["seg"], key=lambda s: s["text_px"])["label"]}", is {max(s["text_px"] for s in ph["seg"])} px of text, so every segment has at least {min(s["free_px"] for s in ph["seg"])} px free. '
               f'The Tools control (Click object · Brush · Spot) is {PH["tools_seg_width"]} px wide with {min(s["free_px"] for s in PH["tools_seg"])} px free in its tightest segment. Nothing clips. WKWebView is a Mac check (M0-H4).</p>')
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Object Removal · the Method control and the line under it</h1>'
        '<p class="mx-sheet__sub">The Selected removal card in each state of Method (<code>docs/37</code> §2.3). Method is glasscn\'s segmented control, full width, three segments; the line under it says what Auto chose.</p>'
        + fit + f'<section><div class="mx-row sk-grid">{"".join(cells)}</div></section></div>'
    )
    write("11.html", page("Method control", inner))


def states_page():
    def node_cell(caption, note="", **kw):
        g = M.Graph()
        rm_card(g, "s", 47, 90, "02", AS + "street-bin-after.jpg", **kw)
        return f'<figure class="mx-cell" style="width:250px"><div class="mx-cell__stage" style="height:230px">{g.render(250, 230)}</div><figcaption>{caption}{("<small>" + note + "</small>") if note else ""}</figcaption></figure>'

    cells = [node_cell("Normal"), node_cell("Selected", selected=True), node_cell("Bypassed", bypass=True), node_cell("Not connected", dead=True)]

    def glyph_fig(icon, cap, small, size=56):
        return f'<figure><div class="or-glyphbox">{svg(icon, size, "style=\"stroke-width:1.6\"")}</div><figcaption>{cap}<small>{small}</small></figcaption></figure>'

    glyphs = (
        glyph_fig(RM_ICON, "The card glyph (drawn)", "A dashed ring, the selection, and a stroke through it that runs past the ring")
        + glyph_fig(BYPASS_ICON, "The Bypass glyph", "A solid ring with a slash inside it: what it must not be mistaken for")
        + glyph_fig(RM_ICON_B, "The alternative", "A cross inside the dashed ring: reads as delete, which the node does but the card is not")
        + glyph_fig(RM_ICON, "At card size (13 px)", "In the footer beside the number", 13)
        + glyph_fig(RM_ICON, "At head size (13 px)", "In the number chip's place on the Add node menu (24 px)", 24)
    )
    tips = [("Add node › Object Removal", "Remove dust, marks and objects."), ("Add node › Object Removal, at 64 nodes", "A photo can have up to 64 nodes.")]
    tips += list(TIPS.items())
    tips += [("Tools card, empty list", LINE_EMPTY), ("Tools card, Spot", TOOL_LINE["spot"]), ("Tools card, Brush", TOOL_LINE["brush"]), ("Tools card, Object", TOOL_LINE["object"]),
             ("Method line, Auto healing", AUTO_LINE["heal"]), ("Method line, Auto filling", AUTO_LINE["fill"]), ("Method line, Auto both", AUTO_LINE["both"]), ("Method line, Heal", HEAL_LINE), ("Method line, Fill", FILL_LINE),
             ("Method line, on skin", SKIN_LINE), ("Method line, a face too small", SKIN_SMALL), ("Source hint", SRC_HINT), ("Removals card, empty", "Nothing is marked yet. Each thing you mark is listed here."),
             ("Head, none", "No removals"), ("Head, several", "3 removals"), ("Head, working", "Finding… (2 of 5)"), ("Head, failed", "Can't be made"), ("Photo chip", "Removal · Spot / Brush / Object"), ("Photo chip, Show spots", "Spots"),
             ("Object pill", "Object found · 0.4 s"), ("Row, empty selection", SENT["empty"]), ("The simple view's notice", "This photo has 2 nodes. These controls change the input, the output and node 1, Main.")]
    tips += [(f"Sentence, {k}", v) for k, v in SENT.items() if k not in ("empty",)]
    tip_html = "".join(f'<div class="mx-tiprow"><span>{a}</span>{M.tip(b)}</div>' for a, b in tips)
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Object Removal · states</h1>'
        '<p class="mx-sheet__sub">The card, its glyph and the copy of every tooltip and note (drafts; the sentences marked as the spec\'s are <code>docs/37</code> §2 and §6.2, the others are ours).</p>'
        f'<section><h2>Node card</h2><div class="mx-row">{"".join(cells)}</div></section>'
        f'<section><h2>The card glyph, against the Bypass glyph</h2><div class="or-glyphs">{glyphs}</div></section>'
        f'<section><h2>Copy for tooltips, lines and notes (drafts)</h2><div class="mx-tips">{tip_html}</div></section></div>'
    )
    write("states.html", page("Object Removal states", inner))


if __name__ == "__main__":
    page01(); page02(); page03(); page04(); page05(); page06(); page07(); page08(); page08b(); page09(); page10(); page11(); page12(); states_page()
