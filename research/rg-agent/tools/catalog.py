# catalog.py [settings.schema.json [catalog.md [examples.json]]]
# Defaults: the repository's crates/ym-core/schema/settings.schema.json, <toolkit>/catalog.md, $RG_WORK/examples.json (RG_WORK is needed only for that last default).
# Builds the node catalogue for the grading agent from the core's settings schema: every node kind and shared type with its fields,
# a JSON example of every node kind, mask kind and non-obvious field shape (generated from the schema), then catalog-additions.md (next to brief.md).
# The examples are also written to examples.json so tools/validate_examples.py can have `ym` check them.
import json, sys, os, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rgpaths
schema = sys.argv[1] if len(sys.argv) > 1 else os.path.join(rgpaths.REPO, 'crates', 'ym-core', 'schema', 'settings.schema.json')
outp = sys.argv[2] if len(sys.argv) > 2 else os.path.join(rgpaths.K, 'catalog.md')
exj = sys.argv[3] if len(sys.argv) > 3 else os.path.join(rgpaths.work(), 'examples.json')
s = json.load(open(schema)); D = s['$defs']

def ref(x): return x['$ref'].split('/')[-1] if '$ref' in x else None

# ---------- type descriptions (compact, with the shape of Auto/Manual unions and tuples spelt out) ----------
INLINE = {'exposure', 'white_balance', 'auto_percent', 'auto_disc_point', 'noise_reduction', 'sharpen', 'disc_point', 'chroma_point', 'curve', 'auto'}
def num(p):
    r = [str(p[k]) for k in ('minimum', 'maximum') if k in p]
    return ('number ' + '..'.join(r)) if r else 'number'
def typ(p, depth=0):
    if '$ref' in p:
        r = ref(p)
        return typ(D[r], depth) if r in INLINE else r
    if 'const' in p: return json.dumps(p['const'])
    if 'enum' in p: return '|'.join(json.dumps(x) if not isinstance(x, str) else '"%s"' % x for x in p['enum'])
    if 'oneOf' in p or 'anyOf' in p: return ' | '.join(typ(q, depth) for q in p.get('oneOf', p.get('anyOf')))
    t = p.get('type', '?'); t = '/'.join(t) if isinstance(t, list) else t
    if t in ('number', 'integer'): return num(p) if t == 'number' else 'integer ' + '..'.join(str(p[k]) for k in ('minimum', 'maximum') if k in p)
    if t == 'array':
        if 'prefixItems' in p: return '[' + ', '.join(typ(q, depth + 1) for q in p['prefixItems']) + ']'
        it = p.get('items', {}); n = f" (max {p['maxItems']})" if 'maxItems' in p else ''
        return f"[{typ(it, depth + 1)}, ...]{n}"
    if t == 'object' and 'properties' in p and depth < 2:
        return '{' + ', '.join(f"{k}: {typ(v, depth + 1)}" for k, v in p['properties'].items() if k not in ('id', 'pos')) + '}'
    return t

# ---------- examples generated from the schema ----------
OVERRIDE = {  # values the schema cannot know
    ('film', 'stock'): 'kodak_portra_400', ('look',): 'builtin:neutral',
}
def pick_num(p, name=''):
    lo, hi = p.get('minimum', -1e9), p.get('maximum', 1e9); d = p.get('default')
    if d not in (None, 0): return d
    if lo > -1e8 and hi < 1e8:
        if lo < 0 < hi: v = hi * 0.25
        elif lo >= 0: v = lo + (hi - lo) * 0.25
        else: v = hi + (lo - hi) * 0.25
        return int(v) if abs(v - round(v)) < 1e-9 and hi > 5 else round(v, 3)
    return 0
SKIP_KEYS = {'color_warp', 'curve', 'protect', 'faces', 'crop', 'white_pick', 'orientation'}   # shown under 'Field shapes'
def gen(p, path=(), depth=0, full=True):
    """A valid, non-default example value of the schema fragment p."""
    if '$ref' in p: return gen(D[ref(p)], path, depth, full)
    if 'const' in p: return p['const']
    if 'enum' in p: return p['enum'][0] if p['enum'][0] != 'auto' or len(p['enum']) == 1 else p['enum'][1]
    for key in ('oneOf', 'anyOf'):
        if key in p:
            opts = p[key]
            def rank(q):
                r = D[ref(q)] if '$ref' in q else q
                if r.get('type') == 'null': return 9
                if ref(q) == 'auto': return 8
                if r.get('type') == 'number': return 7      # the old plain-number form comes last
                return 0
            return gen(sorted(opts, key=rank)[0], path, depth, full)
    t = p.get('type'); t = [x for x in t if x != 'null'][0] if isinstance(t, list) else t
    if t == 'number':
        # feather and grow are fractions of the photo's long edge; a quarter of their range would be a halo, not an example
        if path and path[-1] in ('feather', 'grow') and p.get('default') in (None, 0): return {'feather': 0.01, 'grow': 0}[path[-1]]
        return pick_num(p)
    if t == 'integer': return p.get('default', p.get('minimum', 0))
    if t == 'boolean': return not p.get('default', False) if full and False else p.get('default', False)
    if t == 'string':
        return OVERRIDE.get(path[-2:], OVERRIDE.get(path[-1:], p.get('default', 'x')))
    if t == 'array':
        if 'prefixItems' in p: return [gen(q, path, depth + 1) for q in p['prefixItems']]
        if p.get('default'): return p['default']
        if path[-2:] == ('masks', 'items'): return []
        return [gen(p['items'], path, depth + 1)] if 'items' in p and full else p.get('default', [])
    if t == 'object':
        out = {}
        req = p.get('required', [])
        for k, v in p.get('properties', {}).items():
            if k in ('id', 'pos', 'kind') and not (k == 'kind' and 'const' in v): continue
            if k in SKIP_KEYS and depth > 0: continue
            if k in req or (depth < 3 and full):
                out[k] = gen(v, path + (k,), depth + 1, full)
        if 'kind' in p.get('properties', {}) and 'const' in p['properties']['kind']:
            out = {'kind': p['properties']['kind']['const'], **{k: v for k, v in out.items() if k != 'kind'}}
        return out
    return None

def node_of(defname, node_id):
    d = D[defname]
    n = gen(d, (), 0, True)
    kind = d['properties']['kind']['const']
    return {'id': node_id, **n}, kind

EXCLUDE = {'input': ('crop', 'white_pick', 'orientation'), 'film': (), 'face_refinement': ('faces', 'protect')}
def build_examples():
    ex = []   # {name, text, graph}
    def graph(nodes, links=None):
        g = {'nodes': {'items': nodes}}
        if links: g['nodes']['links'] = links
        return g
    def L(a, ap, b, bp): return {'from': {'node': a, 'port': ap}, 'to': {'node': b, 'port': bp}}
    chain = lambda ids: [L('input', 'picture', ids[0], 'picture')] + [L(a, 'picture', b, 'picture') for a, b in zip(ids, ids[1:])] + [L(ids[-1], 'picture', 'output', 'picture')]
    for dn in [k for k in D if k.endswith('_node')]:
        kind = D[dn]['properties']['kind']['const']
        if kind in ('input', 'output'):
            n = {'id': kind, **{k: v for k, v in gen(D[dn], (), 0, True).items() if k not in ('kind',) + EXCLUDE.get(kind, ())}}
        else:
            n, _ = node_of(dn, 2)
            n = {k: v for k, v in n.items() if k not in EXCLUDE.get(kind, ())}
        if kind in ('input', 'output'):
            ex.append(dict(name=f'node:{kind}', note=f'an item of `nodes.items` with `"id": "{kind}"` (the fixed Input and Output need not be listed; a listed one may be partial)', graph=graph([n], None)))
            continue
        if kind in ('parallel', 'layer'):
            a = {'id': 2, 'kind': 'corrector', 'name': 'Branch A', 'trim': {'exposure_ev': 0.5}}
            b = {'id': 3, 'kind': 'corrector', 'name': 'Branch B', 'grade': {'saturation': {'kind': 'manual', 'value': 30}}}
            n['id'] = 4
            links = [L('input', 'picture', 1, 'picture'), L(1, 'picture', 2, 'picture'), L(1, 'picture', 3, 'picture'),
                     L(2, 'picture', 4, 'picture.1'), L(3, 'picture', 4, 'picture.2'), L(4, 'picture', 'output', 'picture')]
            ex.append(dict(name=f'node:{kind}', note='two branches from Main into the mixer (inputs picture.1, picture.2)', graph=graph([{'id': 1}, a, b, n], links)))
            continue
        if kind == 'splitter':
            comb = {'id': 3, 'kind': 'combiner', 'name': 'Combiner'}
            red = {'id': 4, 'kind': 'corrector', 'name': 'Red only', 'grade': {'contrast': {'kind': 'manual', 'value': 20}}}
            links = [L('input', 'picture', 1, 'picture'), L(1, 'picture', 2, 'picture'), L(2, 'red', 4, 'picture'), L(4, 'picture', 3, 'red'),
                     L(2, 'green', 3, 'green'), L(2, 'blue', 3, 'blue'), L(3, 'picture', 'output', 'picture')]
            ex.append(dict(name='node:splitter + combiner', note='split Main into channels, grade the red one, join again', graph=graph([{'id': 1}, n, comb, red], links)))
            continue
        if kind == 'combiner': continue
        ex.append(dict(name=f'node:{kind}', note='node 2 after Main', graph=graph([{'id': 1}, n], chain([1, 2]))))
    # every mask kind, on a corrector
    for k in [x for x in D if x.startswith('mask_')]:
        row = gen(D[k], (), 0, True)
        if row['kind'] == 'object': row['points'] = [[0.3, 0.4, True]]; row.pop('box', None)
        ex.append(dict(name=f'mask:{row["kind"]}', note='a row of node 2 `masks.items`', row=row,
                       graph=graph([{'id': 1}, {'id': 2, 'kind': 'corrector', 'masks': {'items': [row]}}], chain([1, 2]))))
    return ex

# ---------- field-shape examples (non-obvious shapes), as the JSON a person writes ----------
def shapes():
    g = lambda name: gen(D[name], (name,), 0, True)
    inp = D['input_node']['properties']; gr = D['grade']['properties']
    S = []
    CH = [{'from': {'node': 'input', 'port': 'picture'}, 'to': {'node': 1, 'port': 'picture'}}, {'from': {'node': 1, 'port': 'picture'}, 'to': {'node': 2, 'port': 'picture'}}, {'from': {'node': 2, 'port': 'picture'}, 'to': {'node': 'output', 'port': 'picture'}}]
    def wrap(where, v):
        if where.startswith('Input'): return {'nodes': {'items': [{'id': 'input', **v}]}}
        if where.startswith('masks.items'): return {'nodes': {'items': [{'id': 1}, {'id': 2, 'kind': 'corrector', 'masks': {'items': [v]}}], 'links': CH}}
        if where.startswith('film'): return {'nodes': {'items': [{'id': 1}, {'id': 2, **v}], 'links': CH}}
        if where.startswith('color_uniform'): return {'nodes': {'items': [{'id': 1}, {'id': 2, 'kind': 'color_uniform', **v}], 'links': CH}}
        if where.startswith('nodes.links'):
            a, b = {'id': 2, 'kind': 'corrector'}, {'id': 3, 'kind': 'corrector'}
            if isinstance(v, list):   # mixer links
                m = {'id': 4, 'kind': 'parallel'}
                return {'nodes': {'items': [{'id': 1}, a, b, m], 'links': [{'from': {'node': 'input', 'port': 'picture'}, 'to': {'node': 1, 'port': 'picture'}}, {'from': {'node': 1, 'port': 'picture'}, 'to': {'node': 2, 'port': 'picture'}}, {'from': {'node': 1, 'port': 'picture'}, 'to': {'node': 3, 'port': 'picture'}}] + v + [{'from': {'node': 4, 'port': 'picture'}, 'to': {'node': 'output', 'port': 'picture'}}]}}
            if v['from']['port'] == 'key':
                return {'nodes': {'items': [{'id': 1}, {'id': 2, 'kind': 'corrector', 'masks': {'items': [{'kind': 'linear'}]}}, {'id': 3, 'kind': 'corrector', 'grade': {'saturation': {'kind': 'manual', 'value': -30}}}], 'links': [{'from': {'node': 'input', 'port': 'picture'}, 'to': {'node': 1, 'port': 'picture'}}, {'from': {'node': 1, 'port': 'picture'}, 'to': {'node': 2, 'port': 'picture'}}, {'from': {'node': 2, 'port': 'picture'}, 'to': {'node': 3, 'port': 'picture'}}, v, {'from': {'node': 3, 'port': 'picture'}, 'to': {'node': 'output', 'port': 'picture'}}]}}
            return {'nodes': {'items': [{'id': 1}, a], 'links': CH}}
        return {'nodes': {'items': [{'id': 1}, {'id': 2, 'kind': 'corrector', **v}], 'links': CH}}
    def add(title, where, value, note=''):
        S.append(dict(title=title, where=where, value=value, note=note, graph=wrap(where, value)))
    add('Input exposure (note: `ev`, not `value`)', 'Input item `exposure`', {'exposure': {'kind': 'manual', 'ev': -0.7}}, 'Auto is {"kind":"auto"}. Grade fields use `value`; the Input exposure uses `ev`; a corrector trim is the plain number `trim.exposure_ev`.')
    add('Input white balance', 'Input item `white_balance`', {'white_balance': {'kind': 'manual', 'kelvin': 5200, 'tint': 4}})
    add('Input white pick', 'Input item `white_pick`', {'white_pick': [0.5, 0.4]})
    add('Input crop', 'Input item `crop`', {'crop': {'rect': {'x': 0.1, 'y': 0.1, 'width': 0.8, 'height': 0.8}, 'angle_deg': 0, 'aspect': 'free'}})
    add('Input noise reduction / sharpen', 'Input items', {'noise_reduction': {'kind': 'manual', 'luminance': 30, 'color': 30, 'detail': 50}, 'sharpen': {'kind': 'manual', 'amount': 60, 'radius_px': 1.0}})
    add('Corrector trim (plain numbers)', 'corrector `trim`', {'trim': {'exposure_ev': -0.5, 'temperature': 20, 'tint': -10}}, 'Trims are plain numbers, never Auto/Manual objects.')
    add('Grade: Auto/Manual fields', 'corrector `grade`', {'grade': {'contrast': {'kind': 'manual', 'value': 20}, 'highlights': {'kind': 'manual', 'value': -30}, 'shadows': {'kind': 'manual', 'value': 15}, 'black': {'kind': 'manual', 'value': 10}, 'saturation': {'kind': 'manual', 'value': -20}, 'brightness': 5, 'white': -10}},
        '`contrast`, `highlights`, `shadows`, `black`, `saturation` are `{"kind":"manual","value":n}`; `brightness` and `white` are plain numbers. Outside Main, Auto reads as 0, so a field left out is 0.')
    add('Colour balance wheels', 'corrector `grade.color_balance`', {'grade': {'color_balance': {'shadows': {'kind': 'manual', 'point': [-0.3, 0.2]}, 'midtones': [0.1, 0], 'highlights': {'kind': 'manual', 'point': [0.2, -0.1]}}}},
        '`[a, b]` in the unit disc: a is red (+) against cyan (-), b is green (+) against blue (-). Shadows and highlights take `{"kind":"manual","point":[a,b]}`, midtones the bare point.')
    add('Curves (RGB and luma)', 'corrector `grade.curve`', {'grade': {'curve': {'red': [[0, 0], [0.5, 0.53], [1, 1]], 'blue': [[0, 0], [0.5, 0.47], [1, 1]]}}},
        'x and y are LogC4 code values in 0..1 (mid grey is x = 0.28, x = 0.5 is about 3.4 stops above it). Points are [x, y] with x increasing; give the ends. A channel you leave out stays the identity.')
    add('Colour warp pin', 'corrector `grade.color_warp`', {'grade': {'color_warp': {'pins': [{'source': [0.08, 0.04], 'target': [0.09, 0.02], 'range': 0.05}]}}},
        'source and target are chroma-plane points [a, b] (length at most 0.5; skin is about 0.05..0.10). Hue is the angle of [a, b]: red 0, yellow 60, green 120, cyan 180, blue 240, magenta 300 (node hue, not display hue).')
    add('Colour Uniform target and compress', 'color_uniform node', {'target': {'hue_deg': 60, 'saturation': 8, 'lightness_ev': 0}, 'compress': {'hue': 100, 'saturation': 40, 'lightness': 0}},
        '`hue_deg` is the NODE hue (see "Colour plane and hue" below and effects.md); `saturation` is 100 x chroma, 2..50; `lightness_ev` is stops from mid grey. Needs a target and at least one compress amount above 0 to do anything.')
    add('Masks object', 'any node with masks', {'masks': {'invert': False, 'combine': 'add', 'items': [{'kind': 'linear', 'center': [0.5, 0.3], 'angle_deg': 90, 'feather': 0.3}, {'kind': 'radial', 'mode': 'subtract', 'center': [0.7, 0.6], 'radii': [0.2, 0.3]}]}},
        'Rows add up; a `subtract` row cuts its selection out of the rows before it. `combine: "intersect"` keeps only where every row overlaps.')
    add('Object mask (points need a boolean)', 'masks.items row', {'kind': 'object', 'points': [[0.3, 0.4, True], [0.35, 0.6, True], [0.8, 0.2, False]], 'refine': 0.5},
        'Each point is `[x, y, positive]`: x and y in 0..1 of the photo, `positive` is `true` (inside the object) or `false` (outside). Not 1 and 0. Or a box: `"box": [x0, y0, x1, y1]`.')
    add('Object mask by box', 'masks.items row', {'kind': 'object', 'box': [0.1, 0.2, 0.5, 0.9]}, 'A box [x0, y0, x1, y1] (fractions of the photo) can replace or add to the points.')
    add('Colour range mask', 'masks.items row', {'kind': 'color_range', 'center': [0.06, 0.03], 'width': 0.03, 'softness': 0.4},
        '`center` is a chroma-plane point [a, b]: hue is its angle (NODE hue), saturation 100 x its length. Reads chroma only, not tone. Use effects.md / hue_map.py to turn a display hue into a centre.')
    add('Brightness range mask', 'masks.items row', {'kind': 'brightness_range', 'low': 0.35, 'high': 1.0, 'softness': 0.5},
        'low and high are LogC4 code values of the node\'s INPUT luma (mid grey 0.2784), not display brightness. See the brightness_range note in the additions.')
    add('Link', 'nodes.links', {'from': {'node': 1, 'port': 'picture'}, 'to': {'node': 2, 'port': 'picture'}}, 'node is an id, or "input" / "output". Giving `links` replaces the default chain, so list every link, Input to Output.')
    add('Mixer links', 'nodes.links', [{'from': {'node': 2, 'port': 'picture'}, 'to': {'node': 4, 'port': 'picture.1'}}, {'from': {'node': 3, 'port': 'picture'}, 'to': {'node': 4, 'port': 'picture.2'}}], 'Parallel and Layer inputs are `picture.1` .. `picture.8`, numbered from 1 with no gap.')
    add('Key link (a mask from another node)', 'nodes.links', {'from': {'node': 2, 'port': 'key'}, 'to': {'node': 3, 'port': 'key'}}, 'A node\'s key output carries its mask; linked to another node\'s key input it becomes one more region of that node\'s mask.')
    add('Film node', 'film node', {'kind': 'film', 'film': {'stock': 'kodak_portra_400', 'exposure_ev': 0}, 'print': {'paper': None, 'exposure_ev': 0, 'lights': {'c': 0, 'm': 0, 'y': 0}}, 'strength': 60}, 'Stock ids: `ym film list`.')
    add('Lens (Input)', 'Input item `lens`', {'lens': {'kind': 'classic', 'flares': 20, 'edges': 15, 'anamorphic': 0}})
    return S

def md_json(v): return '```json\n' + json.dumps(v, indent=None, separators=(', ', ': ')) + '\n```'

out = []
kinds = [k for k in D if k.endswith('_node')]
def block(name, d, indent=''):
    out.append(f"{indent}### {name}")
    if 'description' in d: out.append(f"{indent}{d['description']}")
    for k, v in d.get('properties', {}).items():
        if k in ('id', 'pos'): continue
        line = f"{indent}- `{k}`: {typ(v)}"
        if 'default' in v: line += f" (default {json.dumps(v['default'])})"
        if 'description' in v: line += f" — {v['description']}"
        out.append(line)
    out.append('')

out.append('# Node catalogue (generated from the settings schema, with examples)\n')
out.append('Node kinds: ' + ', '.join(D[k]['properties']['kind'].get('const', k) for k in kinds) + '\n')
out.append('A graph is `{"nodes":{"items":[...],"links":[...]}}`. Types below are spelt out: `{"kind":"manual","value": number}` means exactly that object. Example values show the SHAPE of a field, not a recommended value.\n')
EX = build_examples()
byname = {e['name']: e for e in EX}
def node_json(e):
    nodes = e['graph']['nodes']['items']
    return [n for n in nodes if n.get('id') not in (1,)] if len(nodes) > 1 else nodes
for k in kinds:
    block(k, D[k])
    kind = D[k]['properties']['kind']['const']
    key = {'splitter': 'node:splitter + combiner', 'combiner': 'node:splitter + combiner'}.get(kind, f'node:{kind}')
    if key in byname and not (kind == 'combiner'):
        e = byname[key]
        out.append(f"**Example** ({e['note']}):\n"); 
        out.append(md_json([e['graph']['nodes']['items'][-1]] if kind in ('input', 'output') else node_json(e)))
        if e['graph']['nodes'].get('links') and kind in ('parallel', 'layer', 'splitter'):
            out.append('with `links`:\n'); out.append(md_json(e['graph']['nodes']['links']))
        out.append('')
    elif kind == 'combiner': out.append('Example: see the Splitter above (a Splitter and a Combiner are used together).\n')
out.append('# Mask rows: one example of each kind\n')
out.append('Each is one item of a node\'s `masks.items`. Common fields: `mode` ("add"|"subtract"), `invert`, `enabled`, `opacity`.\n')
for e in EX:
    if e['name'].startswith('mask:'): out.append(f"- **{e['name'][5:]}**: `" + json.dumps(e['row'], separators=(', ', ': ')) + '`')
out.append('')
out.append('# Field shapes that are easy to get wrong\n')
for sh in shapes():
    out.append(f"### {sh['title']}\n_Where:_ {sh['where']}\n"); out.append(md_json(sh['value']))
    if sh['note']: out.append(sh['note'])
    out.append('')
out.append('# Shared types\n')
for k in sorted(D):
    if k.endswith('_node') or k in INLINE and k != 'auto' and False: continue
    if k.startswith('mask_'): block(k, D[k]); continue
    block(k, D[k])
add = open(os.path.join(rgpaths.K, 'catalog-additions.md')).read()
out.append(add)
text = '\n'.join(out)
open(outp, 'w').write(text)
# examples for validation: every node/mask example graph and every field-shape wrapped on Main/node 2
VAL = [dict(name=e['name'], graph=e['graph']) for e in EX] + [dict(name='shape:' + sh['title'], graph=sh['graph']) for sh in shapes()]
json.dump(VAL, open(exj, 'w'), indent=1)
print(len(text), 'chars;', len(VAL), 'examples ->', exj)
