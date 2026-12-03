# Makes the fixtures of `crates/ym-color/tests/grade_check.rs` (docs/35 section 13, the Measurement row): small synthetic pictures
# with element masks, and the tables the proof of concept's Python (research/rg-agent/tools/gaps.py) gives for them, with full precision.
# Python is for test fixtures only (AGENTS.md rule 6): nothing here runs in the product and nothing in the product reads this script.
#
# Run it with a COPY of the proof of concept's tools (so no __pycache__ lands in the repository):
#   cp -r research/rg-agent/tools /some/scratch/poc
#   PYTHONDONTWRITEBYTECODE=1 python3 -I tools/agent-grade/make_grade_check_fixtures.py --poc /some/scratch/poc \
#       --out crates/ym-color/tests/fixtures/grade_check
# Needs numpy and Pillow. The pictures are drawn with a fixed seed, so a rerun writes the same files.
#
# The scene (192 x 128): sky above, a wall, ground below, a shaded red garment and a shaded skin disc. The reference is a different scene
# (teal sky, warm dark wall, a blue shirt elsewhere, darker skin). Two renders grade the before picture the same way; in the "shaded"
# one the garment is recoloured to the shirt's palette and keeps its folds, in the "flat" one it is filled with its own median colour.
import argparse, json, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--poc', required=True, help='a copy of research/rg-agent/tools')
ap.add_argument('--out', required=True)
args = ap.parse_args()
sys.path.insert(0, args.poc)
import labtools as lt

W, H = 192, 128
rng = np.random.RandomState(20261203)
yy, xx = np.mgrid[0:H, 0:W]

def disc(cx, cy, rx, ry): return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1
def rect(x0, y0, x1, y1): return (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)

# Element areas of the before picture (and of every render of it).
sky = rect(0, 0, W, 40)
ground = rect(0, 92, W, H)
garment = rect(70, 50, 140, 112)
skin = disc(40, 72, 15, 19)
wall = ~(sky | ground | garment | skin)
tiny = rect(2, 44, 12, 54)   # 100 pixels of wall: a mask with too few pixels to judge
shade = 0.62 + 0.38 * (0.5 + 0.5 * np.sin(xx / 3.2 + 0.8 * np.sin(yy / 9.0)))  # folds: 0.62 .. 1.0
noise = rng.normal(0, 1.2, (H, W, 1))

def paint(parts):
    img = np.zeros((H, W, 3))
    for m, col, sh in parts:
        c = np.array(col, float)[None, None, :] * (sh[..., None] if sh is not None else 1.0)
        img = np.where(m[..., None], c, img)
    return np.clip(img + noise, 0, 255)

def u8(a): return np.clip(np.rint(a), 0, 255).astype(np.uint8)
vgrad = 1.0 - 0.18 * (yy / 40.0)
before = paint([(wall, (170, 160, 140), None), (sky, (110, 150, 205), vgrad), (ground, (92, 78, 60), 0.8 + 0.2 * (xx / W)),
                (garment, (205, 60, 58), shade), (skin, (214, 160, 128), 0.8 + 0.2 * shade)])

# The reference: other places, other colours. Its shirt is the garment's palette; its skin and sky are its own.
r_sky = rect(0, 0, W, 34); r_ground = rect(0, 100, W, H)
r_shirt = rect(20, 46, 76, 108); r_skin = disc(120, 66, 13, 17)
r_wall = ~(r_sky | r_ground | r_shirt | r_skin)
ref = paint([(r_wall, (128, 104, 84), None), (r_sky, (70, 150, 160), 1.0 - 0.15 * (yy / 34.0)), (r_ground, (60, 48, 40), None),
             (r_shirt, (60, 90, 170), 0.62 + 0.38 * (0.5 + 0.5 * np.sin(yy / 5.0))), (r_skin, (186, 128, 98), 0.85 + 0.15 * (0.5 + 0.5 * np.sin(xx / 4.0)))])

# The render: the before picture graded toward the reference. Same folds on the garment (shaded), or a flat fill of its median (flat).
grade = lambda c, gain: np.array(c, float) * gain
shaded = paint([(wall, (150, 122, 100), None), (sky, (80, 156, 168), vgrad), (ground, (76, 62, 50), 0.8 + 0.2 * (xx / W)),
                (garment, (62, 96, 178), shade), (skin, (190, 134, 104), 0.8 + 0.2 * shade)])
flat_c = np.median(shaded[garment], axis=0)
flat = np.where(garment[..., None], flat_c[None, None, :], shaded)

os.makedirs(args.out, exist_ok=True)
for name, a in (('before', before), ('reference', ref), ('render_shaded', shaded), ('render_flat', flat)):
    Image.fromarray(u8(a)).save(f'{args.out}/{name}.png', optimize=True)
masks = {'sky': sky, 'ground': ground, 'garment': garment, 'skin': skin, 'tiny': tiny, 'missing': np.zeros((H, W), bool),
         'ref_sky': r_sky, 'ref_ground': r_ground, 'ref_shirt': r_shirt, 'ref_skin': r_skin}
for name, m in masks.items():
    Image.fromarray((m * 255).astype(np.uint8)).save(f'{args.out}/mask_{name}.png', optimize=True)

# The elements, in the form the Rust test reads. A side is a mask file, a box, or the frame narrowed by tone and hue.
spec = dict(regions=[
    dict(name='sky', render=dict(mask='mask_sky.png'), reference=dict(mask='mask_ref_sky.png')),
    dict(name='skin', render=dict(mask='mask_skin.png'), reference=dict(mask='mask_ref_skin.png')),
    dict(name='garment', pair='palette', render=dict(mask='mask_garment.png'), reference=dict(mask='mask_ref_shirt.png')),
    dict(name='ground', render=dict(mask='mask_ground.png'), reference=dict(frame=True, tone='shadows', hue='orange')),
    dict(name='wall box', render=dict(box=[0.0, 0.45, 0.30, 0.70]), reference=dict(box=[0.8, 0.40, 1.0, 0.75])),
    dict(name='tiny', render=dict(mask='mask_tiny.png'), reference=dict(box=[0.0, 0.4, 0.2, 0.8])),
    dict(name='missing', render=dict(mask='mask_missing.png'), reference=dict(mask='mask_ref_sky.png')),
])
json.dump(spec, open(f'{args.out}/spec.json', 'w'), indent=1)

# ---- The proof of concept's numbers, full precision. gaps.py runs main() on import, so its source is loaded without the last call.
src = open(f'{args.poc}/gaps.py').read()
assert src.rstrip().endswith('main()')
sys.argv = ['gaps.py']
tmp = tempfile.mkdtemp(prefix='ymfix')
os.environ['RG_WORK'] = tmp
for f in os.listdir(args.out):
    shutil.copy(f'{args.out}/{f}', tmp)
ns = {'__name__': 'gaps_poc', '__file__': f'{args.poc}/gaps.py'}
exec(compile(src.rstrip()[:-len('main()')], 'gaps.py', 'exec'), ns)
row, area, narrow, shade_f, box5, ratio_f, TOL, SHADE = (ns[k] for k in ('row', 'area', 'narrow', 'shade', 'box5', 'ratio', 'TOL', 'SHADE'))

def side_dict(s):
    return None if s is None else {k: s[k] for k in ('n', 'share', 'L10', 'L50', 'L90', 'a', 'b', 'hue', 'chroma')}

def gap_entry(name, sr, sf, palette=False):
    text, flags = row(name, sr, sf, '', palette)
    dh = None
    if sr and sf and min(sr['n'], sf['n']) >= 150 and sr['chroma'] > lt.CHROMA_MIN and sf['chroma'] > lt.CHROMA_MIN:
        dh = lt.hue_diff(sr['hue'], sf['hue'])
    return dict(name=name, render=side_dict(sr), reference=side_dict(sf), d_l=(sr['L50'] - sf['L50']) if sr and sf else None,
                d_hue=dh, d_chroma=(sr['chroma'] - sf['chroma']) if sr and sf else None, flags=['empty' if f == 'no pixels' else f.split()[0] for f in flags], text=text)

def tables(render_png):
    R, F, AU = lt.load_lab(f'{tmp}/{render_png}'), lt.load_lab(f'{tmp}/reference.png'), lt.load_lab(f'{tmp}/before.png')
    out = {}
    allr, allf = np.ones(R[0].shape, bool), np.ones(F[0].shape, bool)
    fr, ff = lt.stats(*R, allr), lt.stats(*F, allf)
    out['frame'] = dict(render=[fr['L10'], fr['L50'], fr['L90']], reference=[ff['L10'], ff['L50'], ff['L90']])
    def rank_sel(L, lo, hi):
        a, b = np.percentile(L, lo), np.percentile(L, hi)
        return (L >= a) & (L <= b)
    out['ranks'] = [gap_entry(n, lt.stats(*R, rank_sel(R[0], lo, hi)), lt.stats(*F, rank_sel(F[0], lo, hi)))
                    for n, lo, hi in (('shadows', 0, 30), ('midtones', 30, 70), ('highlights', 70, 100))]
    out['bands'] = [gap_entry(b, lt.stats(*R, lt.tone_select(R[0], b)), lt.stats(*F, lt.tone_select(F[0], b))) for b in ('shadows', 'midtones', 'highlights')]
    regs, shade_rows = [], []
    for r in spec['regions']:
        rs, fs = r['render'], r['reference']
        selr = narrow(rs, area(rs, R[0].shape), R); self_ = narrow(fs, area(fs, F[0].shape), F)
        pal = r.get('pair') == 'palette'
        regs.append(gap_entry(r['name'], lt.stats(*R, selr), lt.stats(*F, self_), pal)); shade_rows.append((r['name'], pal, selr))
    out['regions'] = regs
    RLb, ALb = box5(R[0]), box5(AU[0])
    fr_r, fr_a = shade_f(R[0], RLb, allr), shade_f(AU[0], ALb, allr)
    fsp = ratio_f(fr_r['spread'], fr_a['spread']); dfr = fr_r['p50'] - fr_a['p50']
    rows = []
    for name, pal, selr in shade_rows:
        sr_, sa_ = shade_f(R[0], RLb, selr), shade_f(AU[0], ALb, selr)
        if not sr_ or not sa_:
            rows.append(dict(name=name, judged=False, flags=[])); continue
        flags = []; rs = None; skip = sa_['spread'] < SHADE['min_auto_spread']
        if not skip:
            rs = ratio_f(sr_['spread'], sa_['spread'])
            if rs < SHADE['low'] * min(fsp, 1.0): flags.append('flattened')
            if rs > SHADE['high'] * max(fsp, 1.0): flags.append('harsher')
        d = None
        if pal:
            d = (sr_['p50'] - sa_['p50']) - dfr
            if abs(d) > SHADE['repaint']: flags.append('repainted')
        rows.append(dict(name=name, judged=True, spread_before=sa_['spread'], spread_render=sr_['spread'], ratio=rs, skipped_flat=skip, own_diff=d, flags=flags))
    out['shading'] = dict(frame_ratio=fsp, frame_move=dfr, rows=rows)
    n = sum(len(e['flags']) for e in out['ranks'] + out['regions']) + sum(len(r['flags']) for r in rows)
    n += sum(1 for k, a, b in zip(('p10', 'p50', 'p90'), out['frame']['render'], out['frame']['reference']) if abs(a - b) > TOL['L'])
    out['gaps'] = n
    # The unmodified gaps.py on the same files, as a cross-check of the replay above: its closing line gives the same count.
    sp = dict(spec, render=render_png, reference='reference.png', auto='before.png')
    json.dump(sp, open(f'{tmp}/spec_run.json', 'w'))
    txt = subprocess.run([sys.executable, '-I', f'{args.poc}/gaps.py', f'{tmp}/spec_run.json'], capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), check=True).stdout
    last = [l for l in txt.splitlines() if 'gap(s) beyond tolerance' in l][-1]
    assert last.startswith(f'{n} gap(s)'), (last, n)
    out['poc_text'] = txt
    return out

result = {'shaded': tables('render_shaded.png'), 'flat': tables('render_flat.png')}
json.dump(result, open(f'{args.out}/expected.json', 'w'), indent=1)
for k, v in result.items(): print(k, v['gaps'], 'gaps;', [(r['name'], r['flags']) for r in v['shading']['rows']])
