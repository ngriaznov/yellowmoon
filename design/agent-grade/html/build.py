#!/usr/bin/env python3
"""Builds the pages of design/agent-grade/html/pages/ (task AG-02, docs/35). Same method as design/blur/html/build.py: it imports the builders of the earlier
mock-ups (reference-grade, colour-uniform, skin, mixers) for the app's captured DOM and CSS (header, photo cell, toolbar, panel head, tabs, cards, sliders, buttons,
the graph) and adds the Reference Grade container (kind `agent_grade`): its card, the breadcrumb, the inside view, the three tabs, the dialog. The pictures are the
synthetic drawings of reference-grade/html/assets/ (see make_assets.py); the values are illustrative; no agent was run. Run: python3 build.py  (needs bs4). Not product code.
"""
import importlib.util
import os
import re
import sys

from bs4 import BeautifulSoup

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("colour-uniform", "skin", "reference-grade"):
    sys.path.insert(0, os.path.join(HERE, "..", "..", sub, "html"))
spec = importlib.util.spec_from_file_location("rgb", os.path.join(HERE, "..", "..", "reference-grade", "html", "build.py"))
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
C, S, M = R.C, R.S, R.M
svg = M.svg
AS = "../assets/"

# ---------------------------------------------------------------------------------------------------------------- glyphs
# The container's glyph (proposal): a stack of three cards, so that it does not read as the Layer node's diamonds.
STACK = '<rect x="3" y="11" width="13" height="10" rx="2"/><path d="M7 7.5h11a2 2 0 0 1 2 2V16"/><path d="M11 4h8a2 2 0 0 1 2 2v1"/>'
M.ICON["agent_grade"] = STACK
CHEV_R = '<path d="m9 6 6 6-6 6"/>'
NODES_ICON = M.ICON["nodes"]
SPARK = '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>'
UNGROUP = '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="8.5" y="14" width="7" height="7" rx="1.5"/>'

CLAUDE = "Claude Code"
SUM = "A warm, low-key look with crushed blacks and muted greens; faces kept warm."
SAID = "Lowered the frame 0.3 EV and pulled the sky toward teal."
REF_NAME = "harbour-dusk.jpg"

# the five inner nodes: (chip, name, kind, note, glyphs, thumbnail, panel line)
NODES = [
    ("2·1", "Global look", "corrector", "Warm the frame and lower its key to the reference's.", (), "t-global.jpg", "Corrector · whole photo"),
    ("2·2", "Sky", "corrector", "Pull the sky toward the reference's teal and keep its clouds.", ("mask",), "t-mid.jpg", "Corrector · 2 masks"),
    ("2·3", "Foliage", "corrector", "Mute the greens and turn them a little yellow, as in the reference.", ("mask",), "t-mid.jpg", "Corrector · 1 mask"),
    ("2·4", "People", "corrector", "Keep the face warm and a little lighter than the frame.", ("ai", "mask"), "t-final.jpg", "Corrector · 1 mask"),
    ("2·5", "Grain", "film", "Add a fine grain, as the reference has.", ("film",), "t-final.jpg", "Film"),
]
ROUNDS = [  # newest first: (label, thumb, sentence, table summary, flags)
    ("Round 4", "r4.jpg", "Lifted the face 0.2 EV and added a fine grain.", "14 of 16 rows in tolerance; no flags", False),
    ("Round 3", "r3.jpg", "Pulled the sky toward teal and muted the greens.", "12 of 16 rows in tolerance; 1 flag", True),
    ("Round 2", "r2.jpg", "Warmed the frame and lowered its key by 0.3 EV.", "9 of 16 rows in tolerance; no flags", False),
    ("Round 1", "r1.jpg", "Matched the frame's tone first; colour comes next.", "6 of 16 rows in tolerance; 2 flags", True),
    ("Structure", "r0.jpg", "Read the look, paired sky, foliage and people, and made five nodes.", "No tables yet", False),
]


# ---------------------------------------------------------------------------------------------------------------- the container's card
BADGE = {
    "none": ("Not graded", "none"), "grading": ("Grading · 3 of 6", "grading"), "graded": ("Graded", "graded"),
    "stopped": ("Stopped", "stopped"), "error": ("Error", "error"),
}


def ag_card(g, key, x, y, num, thumb_, state="graded", count="5 nodes", selected=False, bypass=False, dead=False, name="Reference Grade"):
    """The container's card: a corrector's card with the number chip, the count ("5 nodes") and the stack glyph in the footer and the state badge on the picture."""
    g.corrector(key, name, x, y, num, thumb_, masks=(), selected=selected, bypass=bypass, dead=dead)
    h = g.html[-1]
    h = re.sub(r'(<span class="ym-gnode__num">[^<]*</span>)', rf'\1<span class="ag-count">{count}</span>', h, count=1)
    h = re.sub(r'(<span class="ym-gnode__tools">).*?(</span></div></div><span class="ym-gnode__ring")',
               rf'\1<span class="ym-gnode__mask" data-glyph="agent_grade">{svg(STACK, 14)}</span>\2', h, count=1, flags=re.S)
    label, st = BADGE[state]
    h = re.sub(r'(<div class="ym-gnode__thumb"><img[^>]*/>)', rf'\1<span class="ag-badge" data-state="{st}"><i></i>{label}</span>', h, count=1)
    g.html[-1] = h


def inner_card(g, key, x, y, idx, selected=False, ro=False, dead=False):
    chip, name, kind, note, glyphs, th, _ = NODES[idx]
    g.corrector(key, name, x, y, chip, AS + th, masks=tuple(glyphs[:2]) if kind == "corrector" else (), selected=selected, dead=dead)
    h = g.html[-1]
    if kind == "film":
        h = re.sub(r'(<span class="ym-gnode__tools">).*?(</span></div></div><span class="ym-gnode__ring")', rf'\1<span class="ym-gnode__mask" data-glyph="film" style="color:var(--glass-label-secondary)">{svg(M.ICON["film"], 14)}</span>\2', h, count=1, flags=re.S)
    g.html[-1] = h


def outer_graph(state="graded", count="5 nodes", thumb="t-final.jpg", selected=True, bypass=False, dead=False):
    g = M.Graph()
    mid = 160
    g.marker("input", "Input", 34, mid)
    g.corrector("main", "Main", 120, mid - 56, "01", AS + "t-main.jpg")
    ag_card(g, "ag", 334, mid - 56, "02", AS + thumb, state=state, count=count, selected=selected, bypass=bypass, dead=dead)
    g.marker("output", "Output", 570, mid)
    for a, b in (("input", "main"), ("main", "ag"), ("ag", "output")):
        g.link(a, b)
    return g


def inner_graph(sel=3, ro=False):
    g = M.Graph()
    mid = 160
    X0, P = 96, 180
    g.marker("input", "In", 40, mid)
    for i in range(5):
        inner_card(g, f"n{i}", X0 + i * P, mid - 56, i, selected=(i == sel))
    g.marker("output", "Out", X0 + 4 * P + 150 + 44, mid)
    keys = ["input"] + [f"n{i}" for i in range(5)] + ["output"]
    for a, b in zip(keys, keys[1:]):
        g.link(a, b)
    return g


def ungrouped_graph(sel=1):
    g = M.Graph()
    mid = 200
    X0, P = 96, 180
    g.marker("input", "Input", 40, mid)
    g.corrector("main", "Main", X0, mid - 56, "01", AS + "t-main.jpg")
    for i in range(5):
        chip, name, kind, note, glyphs, th, _ = NODES[i]
        inner_card(g, f"n{i}", X0 + (i + 1) * P, mid - 56, i, selected=(i == sel - 1))
        g.html[-1] = g.html[-1].replace(f'<span class="ym-gnode__num">{chip}</span>', f'<span class="ym-gnode__num">{i + 2:02d}</span>').replace(f"Node {chip} ", f"Node {i + 2:02d} ")
    g.marker("output", "Output", X0 + 5 * P + 150 + 44, mid)
    keys = ["input", "main"] + [f"n{i}" for i in range(5)] + ["output"]
    for a, b in zip(keys, keys[1:]):
        g.link(a, b)
    return g


# ---------------------------------------------------------------------------------------------------------------- the editor (toolbar + canvas)
def crumb():
    proto = BeautifulSoup(str(M.BAR06["delete"]), "html.parser")
    btn = proto.find("button")

    def mk(text, current=False):
        b = BeautifulSoup(str(btn), "html.parser").find("button")
        for sr in b.select(".sr-only"):
            sr.decompose()
        for a in ("aria-describedby", "aria-disabled", "title"):
            if b.has_attr(a):
                del b[a]
        b.clear()
        b.append(text)
        b["class"] = b.get("class", []) + ["ag-crumb__btn"]
        if current:
            b["aria-current"] = "page"
        return str(b)

    return (f'<nav aria-label="Graph path" class="ag-crumb">{mk("Graph")}{svg(CHEV_R, 14, "class=\"ag-crumb__sep\"")}{mk("Reference Grade", True)}</nav>')


def editor(graph_html, extra="", mask_on=False, inside=False, ro=False, zoom="100%", add_open=False, bypass_on=False):
    bar = M.BAR06
    add = str(bar["add"])
    if add_open:
        add = add.replace('aria-expanded="false"', 'aria-expanded="true"', 1)
    byp = M.pressed(str(bar["bypass"]), bypass_on)
    dele = str(bar["delete"])
    if ro:
        add, byp, dele = M.disable(add), M.disable(byp), M.disable(dele)
    msk = M.pressed(str(bar["mask"]), mask_on)
    if mask_on:
        msk = msk.replace('data-state="off"', 'data-state="on"')
    exp = M.pressed(str(bar["expand"]), False)
    z = M.ZOOM.replace("100%", zoom)
    cr = crumb() if inside else ""
    cls = " ag-ro" if ro else ""
    return (
        f'<section aria-label="Node editor" class="ym-filmstrip nv2-editor{cls}" data-tab="look"><div class="nv2-bar">{add}{byp}{dele}{cr}'
        f'<span class="nv2-bar__sp"></span>{bar["switcher"]}{msk}{exp}</div>'
        f'<div class="nv2-canvas" style="--cw:1040px;"{" data-inside=\"true\" role=\"region\" aria-label=\"Inside Reference Grade, 5 nodes\"" if inside else ""}>{graph_html}{z}{extra}</div></section>'
    )


def pill(text, spin=False):
    s = '<i class="sk-spin"></i>' if spin else ""
    return f'<div class="ag-pill">{s}<span>{text}</span></div>'


def tipbox(left, top, text):
    return f'<div class="ag-tipwrap" style="left:{left}px;top:{top}px">{M.tip(text)}</div>'


# ---------------------------------------------------------------------------------------------------------------- the panel
def tablist(tabs, active, cls="ag-tabs"):
    soup = BeautifulSoup(M.TABLIST, "html.parser")
    tl = soup.select_one('[data-slot="tabs-list"]')
    btns = tl.select('button[role="tab"]')
    proto = BeautifulSoup(str(btns[0]), "html.parser").find("button")
    for b in btns:
        b.decompose()
    tl["class"] = tl.get("class", []) + [cls]
    tl["data-tab"] = dict((k, c) for k, _, c in tabs)[active]
    for k, label, col in tabs:
        b = BeautifulSoup(str(proto), "html.parser").find("button")
        on = k == active
        b.string = label
        b["id"] = f"ym-tab-{k}-{label.lower()}"
        b["aria-controls"] = f"ym-tabpanel-{k}"
        b["aria-selected"] = "true" if on else "false"
        b["data-state"] = "active" if on else "inactive"
        b["data-tab"] = col
        b["tabindex"] = "0" if on else "-1"
        tl.append(b)
    return str(soup)


GTABS = [("grade", "Grade", "look"), ("rounds", "Rounds", "look"), ("nodes", "Nodes", "look")]
CTABS = [("light", "Light", "light"), ("color", "Colour", "color"), ("curve", "Curve", "curve"), ("mask", "Mask", "mask")]


def aside(headhtml, tabs, active, body, banner=""):
    col = dict((k, c) for k, _, c in tabs)[active]
    return (
        f'<aside aria-label="Tools" class="ym-tools" data-tab="{col}">{headhtml}{tablist(tabs, active)}'
        f'<div aria-labelledby="ym-tab-{active}-{active}" class="ym-tools__scroll" data-tab="{col}" id="ym-tabpanel-{active}" role="tabpanel">{banner}{body}</div>{M.FOOT}</aside>'
        '<div aria-live="polite" class="sr-only"></div></div></div>'
    )


def _head(chip, name, line, glyph, note=None, bypass_on=False, ro=False, inner=False):
    h = M.head(glyph, name, line, pressed_on=bypass_on)
    cls = ' ag-inner' if inner else ""
    sty = '' if inner else ' style="font-size:12px;font-weight:800"'
    h = re.sub(r'<span class="ym-nodehead__chip">.*?</span>', f'<span class="ym-nodehead__chip{cls}"{sty}>{chip}</span>', h, count=1, flags=re.S)
    if note:
        h = h.replace('<div class="ym-nodehead" ', '<div class="ym-nodehead ag-hasnote" ', 1)
        h = re.sub(r'(<p class="ym-nodehead__line">.*?</p>)', rf'\1<p class="ag-note">{note}</p>', h, count=1, flags=re.S)
    if ro:
        h = h.replace("<button ", '<button aria-disabled="true" ')
    return h


def container_head(line="5 nodes", bypass_on=False, ro=False):
    return _head("02", "Reference Grade", line, "agent_grade", bypass_on=bypass_on, ro=ro)


def node_head(idx, ro=False):
    chip, name, kind, note, glyphs, th, line = NODES[idx]
    return _head(chip, name, line, kind, note=note, ro=ro, inner=True)


# -- the Grade tab
def srow(label, value, lo, hi, default, text, disabled=False):
    return R.srow(label, value, lo, hi, default, text, disabled=disabled)


def reference_card(ref=True, busy=False, compact=False, menu_open=False, clear_on=None, tiny=False):
    top = R.thumb_box("reference-thumb.jpg" if ref else None, REF_NAME if ref else None, tall=56 if tiny else (88 if compact else 128))
    choose = R.glass_button("Choose reference…", icon=R.IMAGES, disabled=busy, pressed=True if menu_open else None, chevron=True)
    clear = R.glass_button("Clear", disabled=(not ref) or busy)
    return (f'<section class="ym-card rg-card" data-last="false">{C.head_of("Reference", None, "", "")}{top}'
            f'<div class="rg-fitrow">{choose}{clear}</div></section>')


def split_button(label="Grade again", disabled=False, menu_open=False):
    a = R.glass_button(label, disabled=disabled, cls="ag-grade")
    b = R.glass_button("", disabled=disabled, pressed=True if menu_open else None, cls="ag-caret")
    b = b.replace("<span></span>", "").replace("</button>", f'{svg(R.CHEV, 14)}</button>', 1) if "<svg" not in b else b
    b = b.replace("<button ", '<button aria-label="Grade again options" aria-haspopup="menu" ', 1)
    return f'<div class="ag-split" role="group" aria-label="Grade again">{a}{b}</div>'


def status(text, cls=""):
    return f'<div class="rg-statusgrp" role="status"><p class="ym-row-note rg-status {cls}">{text}</p></div>'


def grade_card(state="graded", ended="Graded in 4 rounds", error=None, strength=100, model_note=False, no_provider=False, ro=False, summary=SUM, menu_open=False, round_no=3, stage="Asking Claude Code", structure=False, said=SAID):
    """state: none | ready | graded | grading | error | stopped."""
    parts = [C.head_of("Grade", None, "", "")]
    if state in ("none", "ready"):
        dis = state == "none" or no_provider
        parts.append(f'<div class="ag-actions">{R.prominent("Grade", disabled=dis).replace("rg-fit", "rg-fit ag-grade")}</div>')
        if no_provider:
            parts.append(status("Reference Grade needs Claude Code or Antigravity. Choose one in Preferences › Auto grading."))
        elif state == "none":
            parts.append(status("Choose a picture to match."))
        else:
            parts.append(status("Press Grade to match the photo to this picture."))
    elif state == "grading":
        pct = 0 if structure else int((round_no - 0.5) / 6 * 100)
        head = "Reading the look" if structure else f"Round {round_no} of 6"
        parts.append(f'<div class="ag-prog-head"><b>{head}</b><span>about 4 minutes left at most</span></div>' if False else f'<div class="ag-prog-head"><b>{head}</b></div>')
        parts.append(R.progress(max(pct, 4), "Grade progress"))
        parts.append(f'<p class="ag-stage" role="status"><i class="sk-spin"></i><span>{stage}</span></p>')
        parts.append(f'<p class="ag-said">{said}</p>')
        parts.append(f'<div class="ag-busy-actions">{R.glass_button("Cancel (Esc)")}</div>')
    else:
        if error:
            parts.append(f'<div class="sk-note rg-error" role="alert">{svg(R.ALERT, 16)}<p>{error}</p></div>')
        parts.append(f'<div class="ag-actions">{split_button("Grade again", disabled=no_provider, menu_open=menu_open)}</div>')
        if no_provider:
            parts.append(status("Reference Grade needs Claude Code or Antigravity. Choose one in Preferences › Auto grading."))
        parts.append(f'<div class="rg-statusgrp"><p class="ag-sum">{summary}</p>' + (f'<p class="ag-end">{ended}</p>' if ended else "") + "</div>")
        parts.append(f'<div class="sk-rows rg-strength">{srow("Strength", strength, 0, 100, 100, f"{strength}%", disabled=ro)}</div>')
        parts.append(f'<div class="ag-showrow">{R.glass_button("Show nodes", icon=NODES_ICON)}</div>')
        if model_note:
            parts.append(f'<p class="ag-modelnote">{svg(R.INFO, 14)}<span>Claude Code answered with a small model. Grades are much better with Sonnet or Opus; change the model in Claude Code.</span></p>')
    return f'<section class="ym-card" data-last="true">{"".join(parts)}</section>'


def grade_tab(state="graded", ref=True, **kw):
    busy = state == "grading"
    return reference_card(ref=ref, busy=busy, compact=busy, menu_open=kw.pop("choose_open", False)) + grade_card(state=state, **kw)


# -- the Rounds tab
def rounds_tab(current=0, rows=ROUNDS, empty=False):
    if empty:
        return '<section class="ym-card" data-last="true"><div class="ym-card__header"><h3 class="ym-card__title">Rounds</h3></div><p class="ym-row-note" style="margin:4px 0 0">Rounds appear here while Reference Grade works.</p></section>'
    out = []
    for i, (lab, th, sent, tab, flags) in enumerate(rows):
        use = R.glass_button("In use", disabled=True) if i == current else R.glass_button("Use this round")
        tag = '<span class="ag-inuse">In use</span>' if i == current else ""
        out.append(
            f'<div class="ag-round"><img alt="" src="{AS}{th}"/><div><p class="ag-round__n">{lab}</p><p class="ag-round__s">{sent}</p><p class="ag-round__t" data-flags="{"true" if flags else "false"}">{tab}</p></div>'
            f'<div class="ag-round__btn">{use}</div></div>'
        )
    return (f'<section class="ym-card" data-last="true"><div class="ym-card__header"><h3 class="ym-card__title">Rounds</h3><span class="sk-count">this session</span></div>{"".join(out)}'
            '<p class="ag-rounds-note">Rounds are kept until you close this photo.</p></section>')


# -- the Nodes tab
def nodes_tab(hover=None, empty=False):
    if empty:
        return '<section class="ym-card" data-last="true"><div class="ym-card__header"><h3 class="ym-card__title">Nodes</h3></div><p class="ym-row-note" style="margin:4px 0 0">Nothing inside yet. Choose a reference and press Grade.</p></section>'
    rows = []
    for i, (chip, name, kind, note, glyphs, th, line) in enumerate(NODES):
        g = ""
        if kind == "film":
            g = svg(M.ICON["film"], 14)
        for k in glyphs:
            if k == "ai":
                g += svg(SPARK, 14)
            elif k == "mask":
                g += M.HALF
        cls = "ag-nrow__g" + ("" if g else " is-none")
        hv = ' data-hover="true"' if hover == i else ""
        sub = "Film" if kind == "film" else ""
        rows.append(
            f'<div class="ag-nrow" role="button" tabindex="0" aria-label="Show node {chip} {name} inside Reference Grade"{hv}><span class="ag-nrow__chip">{chip}</span>'
            f'<div><p class="ag-nrow__name">{name}{f"<small>{sub}</small>" if sub else ""}</p><p class="ag-nrow__note">{note}</p></div><span class="{cls}">{g or "&nbsp;"}</span></div>'
        )
    return (f'<section class="ym-card" data-last="true"><div class="ym-card__header"><h3 class="ym-card__title">Nodes</h3><span class="sk-count">in the order they run</span></div>{"".join(rows)}</section>')


# -- an inner node's ordinary corrector panel (Light tab, Mask tab)
def light_tab(exposure=0.2, ro=False):
    soup = BeautifulSoup(M.BODY06, "html.parser")
    p = soup.select_one("#ym-tabpanel-light")
    secs = p.find_all("section", recursive=False)
    th = secs[0].select_one('[data-slot="slider-thumb"]')
    lo, hi = float(th["aria-valuemin"]), float(th["aria-valuemax"])
    txt = f"{exposure:+.2f}".replace("-", "−") if exposure else "0.00"
    new = BeautifulSoup(f'<section class="ym-card" data-last="false">{C.head_of("Exposure", None, "", "")}<div class="sk-rows">{srow("Exposure trim", exposure, lo, hi, 0, txt, disabled=ro)}</div></section>', "html.parser")
    secs[0].replace_with(new)
    hdr = "".join(srow(n, 0, -100, 100, 0, "0", disabled=ro) for n in ("Highlights", "Shadows", "White", "Black"))
    secs[1].replace_with(BeautifulSoup(f'<section class="ym-card" data-last="true">{C.head_of("High dynamic range", None, "", "")}<div class="sk-rows">{hdr}</div></section>', "html.parser"))
    return "".join(str(c) for c in p.children)


def mask_tab(eye_on=False):
    """The Mask tab with one Object row (the whole person) and the Object card (Feather 1 on the screen's 0 to 100 scale, the stored 0.01), the View card on Overlay."""
    sec = BeautifulSoup(str(S.SOUP07.select_one("#ym-tabpanel-mask")), "html.parser")
    secs = sec.select_one("#ym-tabpanel-mask").find_all("section", recursive=False)
    masks, obj, view = secs[0], secs[1], secs[2]
    rows = masks.select(".nv-maskrow")
    row = rows[0]
    for r in rows[1:]:
        r.decompose()
    row["aria-label"] = "Object mask, the whole person"
    row.select_one(".nv-maskrow__name").string = "Object"
    row.select_one(".nv-maskrow__sub").string = "Whole person"
    if eye_on:
        for b in row.select('button[aria-label="Show this mask"]'):
            b["aria-label"], b["aria-pressed"], b["data-state"] = "Hide this mask", "true", "on"
            b["class"] = b.get("class", []) + ["sk-eye-on"]
        for sr in row.select("span.sr-only"):
            if sr.text == "Show this mask":
                sr.string = "Hide this mask"
    sl = obj.select("[data-slider]")
    anchor = sl[0].parent
    holder = BeautifulSoup(
        f'<div class="sk-rows">{C.srow("Refine edges", 60, 0, 100, 50, "60%")}{C.srow("Feather", 1, 0, 100, 0, "1")}{C.srow("Grow", 0, -100, 100, 0, "0")}{C.srow("Opacity", 100, 0, 100, 100, "100%")}</div>', "html.parser")
    for s in sl:
        w = s.parent if (s.parent is not obj and "sk-row" in (s.parent.get("class") or [])) else s
        w.decompose()
    obj.append(holder)
    items = view.select('[data-slot="segmented-control-item"]')
    if len(items) > 2:
        items[-1].decompose()
    return str(masks) + str(obj) + str(view)


# ---------------------------------------------------------------------------------------------------------------- page chrome
def page(title, inner):
    return (
        f'<!doctype html>\n{M.HTML_TAG}<head>\n<meta charset="utf-8"/>\n<meta content="width=device-width, initial-scale=1.0" name="viewport"/>\n<meta content="dark" name="color-scheme"/>\n'
        f'<title>Yellowmoon · {title}</title>\n<link href="../../../mixers/html/app.css" rel="stylesheet"/>\n<link href="../../../nodes/html/nv.css" rel="stylesheet"/>\n'
        f'<link href="../../../mixers/html/mixers.css" rel="stylesheet"/>\n<link href="../../../skin/html/skin.css" rel="stylesheet"/>\n<link href="../../../colour-uniform/html/cc.css" rel="stylesheet"/>\n'
        f'<link href="../../../reference-grade/html/rg.css" rel="stylesheet"/>\n<link href="../ag.css" rel="stylesheet"/>\n</head>\n{inner}\n{M.SCRIPT}</body></html>\n'
    )


def write(name, html):
    os.makedirs(os.path.join(HERE, "pages"), exist_ok=True)
    with open(os.path.join(HERE, "pages", name), "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote", name, len(html))


def photo(src, overlay="", pill_text=None, nodes_btn=True):
    pre = S.photo_prefix("portrait", False, 28, name="Lakeside", sub="2026-12-03 · synthetic", overlay=overlay)
    pre = re.sub(r'(class="ym-photo-cell__image"[^>]*?src=")[^"]*(")', rf"\g<1>{AS}{src}\g<2>", pre)
    if pill_text:
        pre = pre.replace("SIGNATURE · 100%", pill_text).replace("Signature · 100%", pill_text.title())
    return pre


def callout(left, top, text, width=360):
    return f'<div class="sk-callout" style="left:{left}px;top:{top}px;max-width:{min(width, 380)}px">{text}</div>'


def outer_page(name, title, src, graph, panel, tabs=GTABS, active="grade", head=None, extra="", canvas_extra="", mask_on=False, ro=False, add_open=False, bypass_on=False, banner=""):
    pre = photo(src)
    inner = pre + editor(graph.render(h=327), canvas_extra, add_open=add_open, bypass_on=bypass_on) + aside(head or container_head(), tabs, active, panel, banner) + extra
    write(name, page(title, inner))


# ---------------------------------------------------------------------------------------------------------------- pages
def p01():
    outer_page("01.html", "Closed card", "scene-fitted.jpg", outer_graph("graded"), grade_tab("graded"),
               extra=callout(640, 600, "<b>The container, closed.</b> One card: the stack glyph, “5 nodes” and the badge <i>Graded</i>. The photo above shows the whole graph. The Grade tab holds the reference, Grade again with its menu, the summary, Strength and Show nodes.", 440))


def p02():
    g = inner_graph(sel=3)
    tip = tipbox(446, 232, NODES[2][3])
    inner = (photo("scene-fitted.jpg") + editor(g.render(h=327), tip, inside=True) + aside(node_head(3), CTABS, "light", light_tab(0.2)) +
             callout(24, 120, "<b>Inside.</b> The breadcrumb, <i>In</i> and <i>Out</i>, chips 2·1 to 2·5. The hovered card (2·3) shows its note as the tooltip; the selected one (2·4) shows its note under the name in the panel.", 360))
    write("02.html", page("Inside", inner))


def p03():
    g = inner_graph(sel=3)
    over = (
        '<svg class="sk-over" viewBox="0 0 1500 1000" preserveAspectRatio="xMidYMid meet"><rect x="535" y="95" width="465" height="900" rx="10" fill="none" stroke="#fff" stroke-opacity=".75" stroke-width="3" stroke-dasharray="14 10"/>'
        '<circle cx="760" cy="640" r="20" fill="#000" fill-opacity=".45"/><circle cx="760" cy="640" r="14" fill="#ff6fd2" stroke="#fff" stroke-width="3.5"/></svg>'
    )
    pre = S.photo_prefix("portrait", False, 28, name="Lakeside", sub="2026-12-03 · synthetic", overlay=over)
    pre = re.sub(r'(class="ym-photo-cell__image"[^>]*?src=")[^"]*(")', rf"\g<1>{AS}show-mask-person.jpg\g<2>", pre)
    pre = pre.replace("SIGNATURE · 100%", "MASK · OBJECT").replace("Signature · 100%", "Mask · Object")
    inner = (pre + editor(g.render(h=327), "", mask_on=True, inside=True) + aside(node_head(3), CTABS, "mask", mask_tab(eye_on=True)) +
             callout(24, 120, "<b>Show mask, inside.</b> It works as outside a container: the person's Object mask on the photo, in the mask accent. Feather is stored as 0.01; the slider reads 1.", 380))
    write("03.html", page("Inside, Show mask", inner))


def p04():
    outer_page("04.html", "New node", "scene.jpg", outer_graph("none", count="Empty", thumb="t-main.jpg"), grade_tab("none", ref=False), head=container_head("Empty"),
               extra=callout(640, 600, "<b>Just added.</b> The card says <i>Not graded</i> and “Empty”; nothing is inside and the picture passes through. Grade stays off until a reference is chosen.", 420))


def choose_menu(top, left):
    return R.menu(True, top, left)


def p05():
    extra = choose_menu(424, 1066) + callout(640, 600, "<b>Choose reference…</b> is the old chooser: Image file… (the system dialog) or Photo in the strip (the strip becomes a chooser, as in docs/34 §9.2).", 420)
    outer_page("05.html", "Choose reference", "scene.jpg", outer_graph("none", count="Empty", thumb="t-main.jpg"), grade_tab("none", ref=False, choose_open=True), head=container_head("Empty"), extra=extra)


def p06():
    outer_page("06.html", "Grading", "scene-s50.jpg", outer_graph("grading", thumb="t-mid.jpg"), grade_tab("grading", round_no=3),
               extra=callout(640, 600, "<b>Round 3 of 6.</b> The photo and the card show the agent's latest round live. The stage reads Preparing, Asking Claude Code, Rendering or Measuring; below it, the agent's last sentence. Choose and Clear are off; Esc cancels.", 460))


def p07():
    g = inner_graph(sel=3)
    ro_banner = f'<div class="ag-ro-note"><i class="sk-spin"></i><span>Grading… Cancel to edit.</span>{R.glass_button("Cancel (Esc)")}</div>'
    inner = (photo("scene-s50.jpg") + editor(g.render(h=327), pill("Round 3 of 6 · Asking Claude Code", True), inside=True, ro=True) +
             aside(node_head(3, ro=True), CTABS, "light", light_tab(0.2, ro=True), banner=ro_banner) +
             callout(24, 120, "<b>Read-only while grading.</b> The cards and the panel show the agent's latest round; Add node, Bypass and Delete are off, the sliders are off and the panel says what to do. The breadcrumb still works.", 400))
    write("07.html", page("Inside while grading", inner))


def p08():
    err = "Stopped: Claude Code reported a rate limit. Your grade is back to round 3."
    outer_page("08.html", "Error", "scene-s50.jpg", outer_graph("error", thumb="t-mid.jpg"),
               reference_card() + grade_card("error", ended="Graded in 3 rounds", error=err, summary="A warm look with crushed blacks; faces kept warm."),
               extra=callout(640, 600, "<b>Back to round 3.</b> The inner graph is the last good round, so the card still has its nodes; the badge says <i>Error</i>. Grade again tries from there.", 420))


def p09():
    outer_page("09.html", "Rounds", "scene-fitted.jpg", outer_graph("graded"), rounds_tab(), active="rounds",
               extra=callout(640, 600, "<b>Rounds</b>, newest first. Each keeps a thumbnail, the agent's sentence and the table summary. <i>Use this round</i> puts that round's inner graph back (one undo step).", 420))


def p10():
    outer_page("10.html", "Nodes tab", "scene-fitted.jpg", outer_graph("graded"), nodes_tab(hover=3), active="nodes",
               extra=callout(640, 600, "<b>Nodes</b> in the order they run: chip, name, the agent's note and a mask glyph. A click goes inside with that node selected.", 420))


def consent_dialog():
    pr = BeautifulSoup(open(os.path.join(HERE, "..", "..", "presets", "html", "pages", "03.html"), encoding="utf-8").read(), "html.parser")
    ov = pr.select_one('[data-slot="dialog-overlay"]')
    dlg = pr.select_one('[data-slot="dialog-content"]')
    dlg["style"] = "width: 540px; max-width: calc(100% - 2rem); pointer-events: auto;"
    dlg.select_one('[data-slot="dialog-title"]').string = "Grade with Claude Code?"
    body = dlg.select_one('[data-slot="dialog-body"]')
    body.clear()
    body.append(BeautifulSoup(
        '<p class="ag-consent">Reference Grade sends Claude Code the reference picture, small copies of this photo as it is graded (768 pixels on the long side), pictures of its masks and measurements, up to seven times per grade. '
        'Claude Code sends them to Anthropic, or to the service it is set up to use, with your own sign-in. Yellowmoon itself makes no connection. Answers differ from run to run.</p>', "html.parser"))
    foot = dlg.select_one('[data-slot="dialog-footer"]')
    btns = foot.select("button")
    btns[1].string = "Grade with Claude Code"
    return str(ov) + str(dlg)


def p11():
    pre = photo("scene.jpg")
    inner = pre + editor(outer_graph("none", count="Empty", thumb="t-main.jpg").render(h=327)) + aside(container_head("Empty"), GTABS, "grade", grade_tab("ready")) + consent_dialog()
    write("11.html", page("Consent", inner))


def menu_shell(items, label, left=None, top=None, right=None, width=356, cls="", static=False):
    out = []
    for it in items:
        if it is None:
            out.append(M.SEP)
            continue
        nm, ic, line, hl = it
        hs = ' style="background:color-mix(in oklch, var(--ink) 12%, transparent)"' if hl is True else ""
        if hl == "off":
            hs = ' aria-disabled="true" data-disabled="" style="opacity:.45"'
        if line:
            out.append(f'<div class="{M.ITEM_CLASS}" data-slot="dropdown-menu-item" role="menuitem" tabindex="-1"{hs}>{svg(ic, 24)}<span class="ym-menu-line"><span class="ym-menu-line__name">{nm}</span><span class="ym-menu-line__text">{line}</span></span></div>')
        else:
            out.append(f'<div class="{M.ITEM_CLASS}" data-slot="dropdown-menu-item" role="menuitem" tabindex="-1"{hs}>{svg(ic, 18) if ic else ""}<span class="ym-menu-line"><span class="ym-menu-line__name">{nm}</span></span></div>')
    pos = "left:%dpx;" % left if left is not None else ""
    pos += "right:%dpx;" % right if right is not None else ""
    pos += "top:%dpx;" % top if top is not None else ""
    wrap = ' style="position:relative"' if static else f' style="position:fixed;{pos}z-index:50;"'
    return (f'<div data-radix-popper-content-wrapper=""{wrap}><div aria-label="{label}" class="{M.MENU_CLASS} {cls}" data-slot="dropdown-menu-content" data-state="open" role="menu" '
            f'style="width:{width}px;outline:none;--glass-liquid-opacity:90%;--glass-liquid-blur:22px">{"".join(out)}</div></div>')


ADD_ITEMS = lambda hl, line="Match a reference picture with Claude Code or Antigravity.": [
    ("Corrector", M.ICON["corrector"], "Grades all or part of the photo.", False),
    ("Film", M.ICON["film"], "Models a colour negative, a print and a scan.", False),
    ("Face Refinement", M.ICON["face_refinement"] if "face_refinement" in M.ICON else S.FACE_ICON, "Refines each face: skin, under-eyes and teeth.", False),
    ("Colour Uniform", C.CC_ICON, "Pulls colours toward one colour.", False),
    ("Blur", '<circle cx="12" cy="12" r="3"/><circle cx="12" cy="12" r="6.5" stroke-dasharray="2 2.6"/><circle cx="12" cy="12" r="10" stroke-dasharray="1.2 3.6"/>', "Soft, lens, motion or zoom blur.", False),
    ("Reference Grade", STACK, line, hl),
    None,
    ("Parallel", M.ICON["parallel"], "Grade branches side by side.", False),
    ("Layer", M.ICON["layer"], "Blend one branch over another.", False),
    ("Splitter and combiner", M.ICON["split-menu"], "Split a picture, then join it again.", False),
]


def p12(off=False):
    g = M.Graph()
    mid = 160
    g.marker("input", "Input", 34, mid)
    g.corrector("main", "Main", 120, mid - 56, "01", AS + "t-main.jpg", selected=True)
    g.marker("output", "Output", 400, mid)
    for a, b in (("input", "main"), ("main", "output")):
        g.link(a, b)
    aside06 = M.BODY06[M.BODY06.find("<aside"): M.BODY06.find("</aside>") + 8].replace('src="../assets/', 'src="' + S.A).replace("Mountain", "Main").replace("Corrector · 2 masks", "Corrector · Auto").replace('<span class="nv-num">02</span>', '<span class="nv-num">01</span>')
    tail = '<div aria-live="polite" class="sr-only"></div></div></div>'
    menu = menu_shell(ADD_ITEMS(True), "Add node", left=12, bottom=None, top=None) if False else None
    m = menu_shell(ADD_ITEMS("off", "Needs Claude Code or Antigravity. Choose one in Preferences › Auto grading.") if off else ADD_ITEMS(True), "Add node", left=12, top=300, cls="ym-add-node-menu")
    m = m.replace("position:fixed;left:12px;top:300px;", "position:fixed;left:12px;bottom:372px;")
    inner = photo("scene.jpg") + M.editor(g.render(h=327), M.BAR06, False, add_open=True, mask_off=False) + aside06 + tail + m
    if off:
        inner += callout(400, 560, "<b>No provider.</b> The entry is shown, off, with the sentence that says what to do. It turns on when Claude Code or Antigravity is the Auto provider (docs/35 §2.5). A document that already has the node still renders and edits.", 400)
    else:
        inner += callout(400, 560, "<b>One new item, after Blur.</b> Adds a Reference Grade after the selected node and selects it, on its Grade tab. It does not ask for a picture. Without a provider it is shown off: see 12b.", 400)
    write("12b.html" if off else "12.html", page("Add node menu, no provider" if off else "Add node menu", inner))


def more_items(hl="Ungroup nodes"):
    return [
        ("Rename", None, "", False),
        ("Ungroup nodes", None, "", hl == "Ungroup nodes"),
        None,
        ("Move earlier", None, "", False),
        ("Move later", None, "", False),
        None,
        ("Link picture to", None, "", False),
        ("Link key to", None, "", False),
        ("Remove link", None, "", False),
        None,
        ("Delete node", None, "", False),
    ]


def p13():
    m = menu_shell(more_items(), "More", right=18, top=118, width=232)
    outer_page("13.html", "Ungroup menu", "scene-fitted.jpg", outer_graph("graded"), grade_tab("graded"),
               extra=m + callout(640, 600, "<b>More › Ungroup nodes.</b> The five nodes become ordinary nodes of the photo's graph in the container's place; Strength below 100 % becomes a Layer node. One undo step; the rounds go with it.", 440))


def p14():
    g = ungrouped_graph(sel=1)
    s = 0.82
    gr = g.render(h=327)
    wrapped = f'<div class="ag-scale" style="transform:scale({s})">{gr}</div>'
    inner = (photo("scene-fitted.jpg") + editor(wrapped, "", zoom="82%") + aside(_head("02", "Global look", "Corrector · whole photo", "corrector", note=NODES[0][3], inner=False), CTABS, "light", light_tab(-0.6)) +
             callout(24, 120, "<b>After Ungroup.</b> Input → Main → five ordinary nodes → Output, numbered 02 to 06 in the container's place. The notes stay; the picture is the same, bit for bit. The view is at Fit (82 %).", 440))
    write("14.html", page("Ungrouped", inner))


# ---------------------------------------------------------------------------------------------------------------- the states sheet
SHEET_HEAD = '<body><div class="mx-sheet sk-sheet">'


def card_cell(caption, note="", **kw):
    g = M.Graph()
    st = kw.pop("state", "graded")
    count = kw.pop("count", "5 nodes")
    ag_card(g, "s", 47, 90, "02", AS + kw.pop("thumb", "t-final.jpg"), state=st, count=count, **kw)
    return f'<figure class="mx-cell" style="width:250px"><div class="mx-cell__stage" style="height:230px">{g.render(250, 230)}</div><figcaption>{caption}{("<small>" + note + "</small>") if note else ""}</figcaption></figure>'


def sheet_card(caption, body, note=""):
    n = f"<small>{note}</small>" if note else ""
    return f'<figure class="sk-cell"><div class="sk-cell__stage sk-panel ym-tools" data-tab="look" style="width:400px;padding:8px 0">{body}</div><figcaption>{caption}{n}</figcaption></figure>'


COPY = [
    ("add.item", "Add node menu", "Reference Grade · Match a reference picture with Claude Code or Antigravity."),
    ("add.item.off", "Add node menu, no provider", "Reference Grade · Needs Claude Code or Antigravity. Choose one in Preferences › Auto grading. (the entry is off)"),
    ("add.64", "Add node menu, 64 nodes", "A photo can have up to 64 nodes."),
    ("tab.grade / rounds / nodes", "Tabs", "Grade · Rounds · Nodes"),
    ("head.line", "Panel head", "5 nodes · Empty · Bypassed · Not connected"),
    ("card.badge", "Card", "Not graded · Grading · 3 of 6 · Graded · Stopped · Error"),
    ("card.count", "Card", "Empty · 1 node · 5 nodes"),
    ("ref.title", "Grade tab", "Reference"),
    ("ref.none", "Grade tab", "No reference"),
    ("ref.choose", "Grade tab", "Choose reference…"),
    ("ref.menu", "Choose menu", "Image file… · Photo in the strip"),
    ("ref.clear", "Grade tab", "Clear"),
    ("grade.button", "Grade tab", "Grade"),
    ("grade.again", "Grade tab", "Grade again"),
    ("grade.again.menu", "Grade again menu", "Start over"),
    ("grade.hint.none", "Grade tab", "Choose a picture to match."),
    ("grade.hint.ready", "Grade tab (draft)", "Press Grade to match the photo to this picture."),
    ("grade.hint.provider", "Grade tab", "Reference Grade needs Claude Code or Antigravity. Choose one in Preferences › Auto grading."),
    ("grade.round", "While grading", "Round 3 of 6"),
    ("grade.round0", "While grading (draft)", "Reading the look"),
    ("grade.stage", "While grading", "Preparing · Asking Claude Code · Asking Antigravity · Rendering · Measuring"),
    ("grade.cancel", "While grading", "Cancel (Esc)"),
    ("grade.end.done", "After", "Graded in 4 rounds · Graded in 1 round"),
    ("grade.end.cap.rounds", "After", "Stopped after 6 rounds"),
    ("grade.end.cap.time", "After", "Stopped after 20 minutes"),
    ("grade.end.cancel", "After (draft)", "Cancelled. Your grade is back to round 3."),
    ("grade.end.error", "After", "Stopped: Claude Code reported a rate limit. Your grade is back to round 3."),
    ("grade.end.error0", "After (draft)", "Stopped: Claude Code reported a rate limit. Your nodes are as they were before the grade."),
    ("grade.strength", "After", "Strength"),
    ("grade.show", "After", "Show nodes"),
    ("grade.model", "After, when it applies", "Claude Code answered with a small model. Grades are much better with Sonnet or Opus; change the model in Claude Code."),
    ("rounds.empty", "Rounds tab", "Rounds appear here while Reference Grade works."),
    ("rounds.title", "Rounds tab", "Round n · Structure (draft, round 0)"),
    ("rounds.summary", "Rounds tab", "14 of 16 rows in tolerance; no flags · 12 of 16 rows in tolerance; 1 flag"),
    ("rounds.use", "Rounds tab", "Use this round · In use (draft)"),
    ("rounds.note", "Rounds tab (draft)", "Rounds are kept until you close this photo."),
    ("nodes.empty", "Nodes tab (draft)", "Nothing inside yet. Choose a reference and press Grade."),
    ("nodes.row.aria", "Nodes tab (draft)", "Show node 2·4 People inside Reference Grade"),
    ("inside.crumb", "Toolbar", "Graph › Reference Grade (nav, “Graph path”)"),
    ("inside.region", "Screen readers", "Inside Reference Grade, 5 nodes"),
    ("inside.in / out", "Markers", "In · Out"),
    ("inside.ro", "While grading", "Grading… Cancel to edit."),
    ("more.ungroup", "More menu", "Ungroup nodes"),
    ("consent.title", "Dialog", "Grade with Claude Code?"),
    ("consent.body", "Dialog", "Reference Grade sends Claude Code the reference picture, small copies of this photo as it is graded (768 pixels on the long side), pictures of its masks and measurements, up to seven times per grade. Claude Code sends them to Anthropic, or to the service it is set up to use, with your own sign-in. Yellowmoon itself makes no connection. Answers differ from run to run."),
    ("consent.buttons", "Dialog", "Cancel · Grade with Claude Code (Antigravity: Grade with Antigravity)"),
]


def states_page():
    badges = [
        card_cell("Not graded", "count “Empty”", state="none", count="Empty", thumb="t-main.jpg"),
        card_cell("Grading · 3 of 6", "the ring spins; the picture is the latest round", state="grading", thumb="t-mid.jpg"),
        card_cell("Graded", "", state="graded"),
        card_cell("Stopped", "a cap or Cancel; the last good round stays", state="stopped"),
        card_cell("Error", "the run failed; the last good round stays", state="error"),
        card_cell("Selected", "", state="graded", selected=True),
        card_cell("Bypassed", "half-strength picture and the slash", state="graded", bypass=True),
        card_cell("One node", "count “1 node”", state="graded", count="1 node"),
    ]
    bar = (f'<div class="nv2-bar" style="position:static;width:560px;border:1px solid var(--rim);border-radius:14px">{M.BAR06["add"]}{M.BAR06["bypass"]}{M.BAR06["delete"]}{crumb()}</div>')
    crumb_cells = (
        f'<figure class="sk-cell"><div class="sk-cell__stage" style="width:600px;padding:10px">{bar}</div><figcaption>The breadcrumb<small>in the graph toolbar after Delete, before the photo switcher, inside only; “Graph” goes back, the current part is not a link</small></figcaption></figure>'
    )
    panels = [
        sheet_card("Grade, no provider", reference_card(tiny=True) + grade_card("graded", no_provider=True, ended="Graded in 4 rounds"), "Grade again is off and says why; the nodes still open and edit"),
        sheet_card("Stopped after 6 rounds", reference_card(tiny=True) + grade_card("stopped", ended="Stopped after 6 rounds") if False else reference_card(tiny=True) + grade_card("graded", ended="Stopped after 6 rounds"), "the last valid inner graph stays"),
        sheet_card("Graded, a small model", reference_card(tiny=True) + grade_card("graded", model_note=True), "the model notice of docs/35 §7.4; the grade went on"),
        sheet_card("Grading, structure pass", reference_card(tiny=True, busy=True) + grade_card("grading", structure=True, stage="Preparing", said="Looking at the photo and the reference."), "round 0, before any render"),
        sheet_card("Rounds, empty", rounds_tab(empty=True)),
        sheet_card("Nodes, empty", nodes_tab(empty=True)),
    ]
    menu = (f'<figure class="sk-cell"><div class="sk-cell__stage" style="width:260px;padding:10px;display:flex;justify-content:center">{menu_shell([("Start over", None, "", True)], "Grade again", width=200, static=True)}</div>'
            '<figcaption>Grade again menu<small>one item; it empties the inner graph, then grades</small></figcaption></figure>')
    rows = "".join(f"<tr><td>{k}</td><td>{w}</td><td>{t}</td></tr>" for k, w, t in COPY)
    inner = (
        SHEET_HEAD + '<h1 class="mx-sheet__title">Reference Grade · states and copy</h1>'
        '<p class="mx-sheet__sub">The container is the node of <code>docs/35</code>. Values are illustrative; no agent was run. The pictures are synthetic drawings (no photograph, no film still, nobody’s likeness).</p>'
        f'<section><h2>The card, in every state</h2><div class="mx-row">{"".join(badges)}</div></section>'
        f'<section><h2>The breadcrumb</h2><div class="mx-row">{crumb_cells}</div></section>'
        f'<section><h2>Panel states</h2><div class="mx-row sk-grid rg-grid">{"".join(panels)}{menu}</div></section>'
        f'<section><h2>Every sentence of the panel (draft copy)</h2><table class="ag-table"><thead><tr><th>Key</th><th>Where</th><th>Text</th></tr></thead><tbody>{rows}</tbody></table></section></div>'
    )
    write("states.html", page("Reference Grade states", inner))


if __name__ == "__main__":
    for f in (p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11, p12, lambda: p12(True), p13, p14, states_page):
        f()
