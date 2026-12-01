# calibrate.py <neutral-pair> <colour-pair> [run|report|validate|hue_map]: renders probe graphs and measures what every colour control does;
# writes effects.md and hue_map.json into the toolkit folder (the parent of tools/). Needs RG_WORK and YM (see env.sh).
#   <neutral-pair>  a pair (a line of $RG_WORK/raws.txt) with a neutral region and skin; REGIONS10 below are boxes on the photo it was written for (example: p10, a beach photo)
#   <colour-pair>   a pair with many saturated colours (example: p9, a colourful autumn garden)
#   run       render every probe not yet measured (3 at a time), measure, delete the render (default)
#   report    write effects.md from results.json
#   validate  render the hue-map validation graphs and the Colour range probes (needs run first)
# Renders and results.json are kept in $RG_WORK/calib/<neutral-pair>+<colour-pair>/, so a stopped run resumes. Inside, the two photos are called p10 (neutral) and p9 (colour).
# The tables, and effects.md after the report, say p10 and p9; the report writes the real pair names instead.
import sys, os, json, math, subprocess, time, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rgpaths
import numpy as np
import labtools as lt
from concurrent.futures import ThreadPoolExecutor

if len(sys.argv) < 3: sys.exit('usage: calibrate.py <neutral-pair> <colour-pair> [run|report|validate|hue_map]   (for example: calibrate.py p10 p9)')
NEUTRAL, COLOUR = sys.argv[1], sys.argv[2]      # the pairs; inside this tool the photos are called p10 (neutral) and p9 (colour)
K = rgpaths.K                                   # the toolkit folder: effects.md and hue_map.json are written here
YM = rgpaths.ym()
ENV = dict(os.environ)                          # YELLOWMOON_DATA passes through
CAL = f'{rgpaths.work()}/calib/{NEUTRAL}+{COLOUR}'
RES = f'{CAL}/results.json'
LONG = 512
RAWS = {'p10': rgpaths.raw_of(NEUTRAL), 'p9': rgpaths.raw_of(COLOUR)}
BASE_GRAPH = {"nodes": {"items": [{"id": 1}]}}
LINKS = [{"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
         {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
         {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}}]

# Regions of p10 (fractions of the picture): sand is the neutral region, skin the people's skin.
REGIONS10 = {'neutral': [[0.44, 0.62, 0.72, 0.93]], 'skin': [[0.81, 0.23, 0.93, 0.45], [0.165, 0.59, 0.235, 0.64]]}


def graph(node2):
    n = dict(node2); n['id'] = 2
    n.setdefault('kind', 'corrector')
    return {"nodes": {"items": [{"id": 1}, n], "links": LINKS}}


def corrector(name, trim=None, grade=None, masks=None):
    n = {"kind": "corrector", "name": name}
    if trim: n['trim'] = trim
    if grade: n['grade'] = grade
    if masks: n['masks'] = masks
    return n


def man(v): return {"kind": "manual", "value": v}


def jobs():
    """Returns {name: (photo, control, value-label, graph)} in a fixed order."""
    J = {}
    def add(photo, control, label, node):
        J[f'{photo}|{control}|{label}'] = (photo, control, label, graph(node))
    for ph in ('p10', 'p9'):
        for v in (-0.5, 0.5) if ph == 'p9' else (-1, -0.5, 0.5, 1):
            add(ph, 'exposure_ev', v, corrector('x', trim={'exposure_ev': v}))
        for k in ('temperature', 'tint'):
            for v in (-100, -50, -25, 25, 50, 100):
                add(ph, k, v, corrector('x', trim={k: v}))
        for v in (-100, -50, -25, 25, 50):
            add(ph, 'saturation', v, corrector('x', grade={'saturation': man(v)}))
    for k, vals in (('contrast', (-50, -25, 25, 50)), ('brightness', (-50, -25, 25, 50)),
                    ('highlights', (-100, -50, 50, 100)), ('shadows', (-100, -50, 50, 100)),
                    ('white', (-100, -50, 50, 100)), ('black', (-100, -50, 50, 100))):
        for v in vals:
            g = {k: v if k in ('brightness', 'white') else man(v)}
            add('p10', k, v, corrector('x', grade=g))
    for v in (-50, 50): add('p9', 'contrast', v, corrector('x', grade={'contrast': man(v)}))
    # colour-balance wheels: a = red against cyan, b = green against blue
    pts10 = [(0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5), (1, 0)]
    pts9 = [(0.5, 0), (0, 0.5), (-0.5, 0)]
    for ph, pts in (('p10', pts10), ('p9', pts9)):
        for wheel in ('shadows', 'midtones', 'highlights'):
            for a, b in pts:
                pt = [a, b]
                cb = {wheel: pt if wheel == 'midtones' else {"kind": "manual", "point": pt}}
                add(ph, f'wheel_{wheel}', f'{a},{b}', corrector('x', grade={'color_balance': cb}))
    # RGB curves: one control point moved at x (0.5 or the grey 0.2784), the ends fixed
    for ph, xs in (('p10', (0.5, 0.28)), ('p9', (0.5,))):
        for x in xs:
            for ch in ('red', 'green', 'blue'):
                for d in (0.01, 0.03, 0.06):
                    add(ph, f'curve_{ch}@{x}', d, corrector('x', grade={'curve': {ch: [[0, 0], [x, round(x + d, 4)], [1, 1]]}}))
    return J


SEED = 60                       # node hue the seeds are first pulled to (p9's colours lie within 90 degrees of it)
VARIANTS = ((4, 0.0), (2.5, 0.0), (8, 0.0), (4, 1.5))   # (target saturation, lightness_ev): the main table is the first (display chroma about 31, L* about 50)

def chain_nodes(h, sat, ev):
    """Colour Uniform nodes (hue 100 %, saturation 100 %, lightness 100 %) that pull every colour of the photo to the target colour (node hue h, saturation sat,
    lightness ev) in hops of at most 60 degrees: a pixel within 90 degrees of a target is pulled to it completely, and the chain keeps every pixel inside that
    reach. The result is a patch of ONE colour whose display hue is the node-hue -> display-hue map, free of the partial pulls a single node gives."""
    hops = [SEED]; cur = SEED
    d = ((h - SEED + 180) % 360) - 180
    n = int(math.ceil(abs(d) / 60)) if d else 0
    for i in range(1, n + 1): hops.append((SEED + d * i / n) % 360)
    out = []
    for i, hh in enumerate(hops):
        out.append({"id": 2 + i, "kind": "color_uniform", "name": f"u{i}", "target": {"hue_deg": round(hh, 3), "saturation": sat, "lightness_ev": ev},
                    "compress": {"hue": 100, "saturation": 100, "lightness": 100}})
    return out

def chain_graph(h, sat, ev):
    ns = chain_nodes(h, sat, ev); ids = [1] + [n['id'] for n in ns]
    links = [{"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}}]
    links += [{"from": {"node": a, "port": "picture"}, "to": {"node": b, "port": "picture"}} for a, b in zip(ids, ids[1:])]
    links.append({"from": {"node": ids[-1], "port": "picture"}, "to": {"node": "output", "port": "picture"}})
    return {"nodes": {"items": [{"id": 1}] + ns, "links": links}}

def hue_jobs():
    J = {}
    for sat, ev in VARIANTS:
        for h in range(0, 360, 30):
            J[f'p9|chain|{sat:g}|{ev:g}|{h}'] = ('p9', 'chain', h, chain_graph(h, sat, ev))
    return J


def range_jobs(r=0.07, w=0.03):
    J = {}
    for h in range(0, 360, 30):
        c = [round(r * math.cos(math.radians(h)), 5), round(r * math.sin(math.radians(h)), 5)]
        n = corrector('probe', trim={'exposure_ev': -4}, grade={'saturation': man(-100)},
                      masks={"items": [{"kind": "color_range", "center": c, "width": w, "softness": 0.3}]})
        J[f'p9|range|{h}'] = ('p9', 'range', h, graph(n))
    return J


def render(photo, g, name, long=LONG):
    os.makedirs(CAL, exist_ok=True)
    gp = f'{CAL}/{name}.json'; json.dump(g, open(gp, 'w'))
    out = f'{CAL}/{name}.jpg'
    if os.path.exists(out): os.remove(out)
    r = subprocess.run([YM, 'render', RAWS[photo], '--settings', gp, '--format', 'jpeg', '--quality', '95', '--long-edge', str(long),
                        '--out', CAL, '--name', name, '--overwrite'], env=ENV, capture_output=True, text=True)
    os.remove(gp)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(f'render {name} failed: {r.stderr[-300:]}')
    return out


def safe(name): return name.replace('|', '_').replace('@', 'at').replace(',', '_')


def delta_region(b, p, sel):
    """b, p: (L, A, B) of the base and the probe; sel: boolean. Mean-colour changes over the same pixels."""
    sb, sp = lt.stats(*b, sel), lt.stats(*p, sel)
    if not sb or not sp: return None
    return dict(dL=sp['Lmean'] - sb['Lmean'], da=sp['a'] - sb['a'], db=sp['b'] - sb['b'],
                dC=sp['mean_chroma'] - sb['mean_chroma'], dh=lt.hue_diff(sp['hue'], sb['hue']),
                dCm=sp['chroma'] - sb['chroma'])


def measure_effect(photo, base, lab):
    out = {}
    H, W = base[0].shape
    L = base[0]
    if photo == 'p10':
        for name, boxes in REGIONS10.items():
            out[name] = delta_region(base, lab, lt.box_weights((H, W), boxes) > 0.5)
    out['frame'] = delta_region(base, lab, np.ones((H, W), bool))
    out['frameL50'] = float(np.percentile(lab[0], 50) - np.percentile(base[0], 50))
    # per hue family of the base (chroma >= 8): the mean colour's hue shift and chroma change
    fam = {}
    for f in lt.HUE_FAMILIES:
        sel = lt.family_select(base[1], base[2], f) & (L > 10) & (L < 92)
        d = delta_region(base, lab, sel) if sel.sum() > 400 else None
        if d: d['share'] = float(sel.mean()); fam[f] = d
    out['families'] = fam
    return out


def circ_peak(h, wts, spread=15):
    """Peak of the weighted hue histogram (5-degree bins), refined by the weighted circular mean within +-spread; also the +-40 band's p25..p75."""
    hist, edges = np.histogram(h, bins=72, range=(0, 360), weights=wts)
    k = int(np.argmax(np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(5), 'valid')))
    peak = edges[k] + 2.5
    d = ((h - peak + 180) % 360) - 180
    sel = np.abs(d) <= spread
    ang = np.radians(h[sel]); w = wts[sel]
    mean = (math.degrees(math.atan2((np.sin(ang) * w).sum(), (np.cos(ang) * w).sum())) + 360) % 360
    band = np.abs(((h - mean + 180) % 360) - 180) <= 40
    dd = ((h[band] - mean + 180) % 360) - 180
    lo, hi = (np.percentile(dd, 25), np.percentile(dd, 75)) if band.sum() > 20 else (0, 0)
    return mean, float(lo), float(hi), float(sel.sum() / len(h))


def measure_uniform(base, lab):
    Lb, Ab, Bb = base; L, A, B = lab
    dE = np.sqrt((L - Lb) ** 2 + (A - Ab) ** 2 + (B - Bb) ** 2)
    cb = np.hypot(Ab, Bb)
    sel = (dE > 6) & (cb >= 8) & (Lb > 15) & (Lb < 90)
    if sel.sum() < 300: return None
    h = (np.degrees(np.arctan2(B[sel], A[sel])) + 360) % 360
    w = np.hypot(A[sel], B[sel])
    mean, lo, hi, frac = circ_peak(h, w)
    return dict(display_hue=mean, q25=lo, q75=hi, n=int(sel.sum()), share=float(sel.mean()), peak_frac=frac,
                chroma=float(np.hypot(A[sel], B[sel]).mean()), L=float(L[sel].mean()))


def measure_chain(base, lab):
    """The patch of one colour the chain makes: the densest cluster of (a*, b*) among pixels that changed; its mean colour and share."""
    Lb, Ab, Bb = base; L, A, B = lab
    ch = np.hypot(A, B); dE = np.sqrt((L - Lb) ** 2 + (A - Ab) ** 2 + (B - Bb) ** 2)
    sel = (dE > 6) & (ch >= 5)
    if sel.sum() < 300: return None
    a, b = A[sel], B[sel]
    H, xe, ye = np.histogram2d(a, b, bins=[np.arange(-130, 131, 2.0)] * 2)
    i, j = np.unravel_index(np.argmax(H), H.shape); ca, cb = xe[i] + 1, ye[j] + 1
    near = np.hypot(a - ca, b - cb) <= 5
    am, bm = float(a[near].mean()), float(b[near].mean())
    return dict(display_hue=lt.hue_of(am, bm), chroma=math.hypot(am, bm), L=float(L[sel][near].mean()), n=int(near.sum()),
                share=float(near.sum() / L.size), q25=0.0, q75=0.0, a=am, b=bm)

def measure_range(base, lab):
    """The Colour range probe is a -4 EV, grey-scale render, so the mask is read as in mask2img (dark probe): 1 - y_probe/y_base."""
    return None  # filled in by the caller, which has the base picture in sRGB


def luma(path):
    a = np.asarray(__import__('PIL.Image', fromlist=['Image']).open(path).convert('RGB'), dtype=np.float64) / 255.0
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return a @ [0.2126, 0.7152, 0.0722]


def load_res():
    return json.load(open(RES)) if os.path.exists(RES) else {}


def save_res(r):
    json.dump(r, open(RES + '.tmp', 'w'), indent=1); os.replace(RES + '.tmp', RES)


def ensure_base(photo):
    p = f'{CAL}/base-{photo}.jpg'
    if not os.path.exists(p):
        out = render(photo, BASE_GRAPH, f'base-{photo}')
    return p


def run_jobs(J, kind):
    res = load_res()
    todo = [k for k in J if k not in res]
    print(f'{len(todo)} of {len(J)} {kind} probes to render', flush=True)
    bases = {}
    for ph in {J[k][0] for k in todo}:
        bases[ph] = ensure_base(ph)
    blab = {ph: lt.load_lab(p) for ph, p in bases.items()}
    bluma = {ph: luma(p) for ph, p in bases.items()}
    t0 = time.time()

    def one(k):
        photo, control, label, g = J[k]
        out = render(photo, g, safe(k))
        try:
            if kind == 'effect':
                r = measure_effect(photo, blab[photo], lt.load_lab(out))
            elif kind == 'uniform':
                r = measure_uniform(blab[photo], lt.load_lab(out))
            elif kind == 'chain':
                r = measure_chain(blab[photo], lt.load_lab(out))
            else:  # range: mask from the dark probe; display hue of the base pixels it selects
                yb, yp = bluma[photo], luma(out)
                m = np.clip((1 - (yp + 1e-4) / (yb + 1e-4)) / 0.9375, 0, 1)
                ok = (yb > 0.03)
                sel = (m > 0.6) & ok
                Lb, Ab, Bb = blab[photo]
                r = None
                if sel.sum() > 150:
                    h = (np.degrees(np.arctan2(Bb[sel], Ab[sel])) + 360) % 360; w = np.hypot(Ab[sel], Bb[sel])
                    mean, lo, hi, frac = circ_peak(h, w, spread=30)
                    r = dict(display_hue=mean, q25=lo, q75=hi, n=int(sel.sum()), share=float(sel.mean()),
                             chroma=float(w.mean()), L=float(Lb[sel].mean()))
        finally:
            if os.path.exists(out): os.remove(out)
        return k, r
    with ThreadPoolExecutor(3) as ex:
        for i, (k, r) in enumerate(ex.map(one, todo)):
            res = load_res(); res[k] = r if r is not None else {'none': True}; save_res(res)
            print(f'  [{i+1}/{len(todo)}] {k} {int(time.time()-t0)}s', flush=True)


def cmd_run():
    run_jobs(jobs(), 'effect')
    run_jobs(hue_jobs(), 'chain')
    run_jobs(range_jobs(), 'range')


def hue_table(res, variant=0):
    """[(node_hue, display_hue, a, b, n)] from the chain probes of VARIANTS[variant]."""
    sat, ev = VARIANTS[variant]; rows = []
    for h in range(0, 360, 30):
        r = res.get(f'p9|chain|{sat:g}|{ev:g}|{h}')
        if r and 'display_hue' in r: rows.append((h, r['display_hue'], r['chroma'], r['L'], r['n']))
    return rows


def cmd_hue_map():
    res = load_res(); rows = hue_table(res)
    json.dump({'node_hue': [r[0] for r in rows], 'display_hue': [round(r[1], 2) for r in rows], 'chroma': [round(r[2], 1) for r in rows], 'L': [round(r[3], 1) for r in rows], 'pixels': [r[4] for r in rows],
               'note': 'Colour Uniform hue_deg (node hue) against the CIELAB hue of the display picture, measured with a hop chain on a colourful photo at target saturation 4, lightness 0 EV; see effects.md'},
              open(f'{K}/hue_map.json', 'w'), indent=1)
    print('wrote hue_map.json', len(rows), 'points')


VALIDATE = (20, 80, 110, 150, 200, 250, 300, 345)   # wanted display hues, chosen between the table's points

def val_jobs():
    import hue_map
    J = {}
    for d in VALIDATE:
        nh = round(hue_map.display_to_node(d), 1)
        J[f'p9|valchain|{d}'] = ('p9', 'valchain', d, chain_graph(nh, *VARIANTS[0]))
    for d in (40, 90, 125):    # a single node on the real photo (the colours it can reach are within 90 degrees of the target)
        nh = round(hue_map.display_to_node(d), 1)
        n = {"kind": "color_uniform", "name": "u", "target": {"hue_deg": nh, "saturation": 4, "lightness_ev": 0},
             "compress": {"hue": 100, "saturation": 0, "lightness": 0}}
        J[f'p9|valreal|{d}'] = ('p9', 'valreal', d, graph(n))
    return J

def cmd_validate():
    cmd_hue_map()
    J = val_jobs()
    run_jobs({k: v for k, v in J.items() if 'valchain' in k}, 'chain')
    run_jobs({k: v for k, v in J.items() if 'valreal' in k}, 'uniform')

if __name__ == '__main__':
    c = sys.argv[3] if len(sys.argv) > 3 else 'run'
    if c == 'run': cmd_run(); cmd_hue_map()
    elif c == 'hue_map': cmd_hue_map()
    elif c == 'validate': cmd_validate()
    elif c == 'report':
        import calibrate_report; calibrate_report.write()
    else: sys.exit('usage: calibrate.py <neutral-pair> <colour-pair> [run|report|validate|hue_map]')
