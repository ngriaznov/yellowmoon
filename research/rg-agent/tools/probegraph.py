# probegraph.py <graph.json> <node-id> <outprefix>
# Writes five graphs that show what node <id>'s masks select, keeping everything upstream of it as it is (a Brightness or Colour range reads the node's INPUT):
#   <outprefix>-base.json  the node bypassed (its input picture)    <outprefix>-dark.json  the node's masks with -4 EV, grey    <outprefix>-bright.json  the same with +4 EV,
#   <outprefix>-darkfull.json / -brightfull.json  the same two probes with NO masks (and no key link), the full effect to compare with
# Only the node and what feeds it (by any link, key links too) are kept; the node is linked to the Output.
import json, sys, copy
g = json.load(open(sys.argv[1])); nid = int(sys.argv[2]); out = sys.argv[3]
items = {n['id']: n for n in g['nodes']['items']}
if nid not in items: sys.exit(f'node {nid} is not in the graph')
links = g['nodes'].get('links') or [
    {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
    {"from": {"node": 1, "port": "picture"}, "to": {"node": "output", "port": "picture"}}]
anc = {nid}; todo = [nid]
while todo:
    x = todo.pop()
    for l in links:
        if l['to']['node'] == x and l['from']['node'] not in anc and l['from']['node'] != 'input':
            anc.add(l['from']['node']); todo.append(l['from']['node'])
keep = [l for l in links if l['to']['node'] in anc and (l['from']['node'] in anc or l['from']['node'] == 'input')]
keep.append({"from": {"node": nid, "port": "picture"}, "to": {"node": "output", "port": "picture"}})
nodes = [copy.deepcopy(n) for n in g['nodes']['items'] if n['id'] in anc or n['id'] in ('input', 'output')]
nodes = [n for n in nodes if n['id'] != 'output']
def variant(fn, links=None):
    ns = copy.deepcopy(nodes)
    for i, n in enumerate(ns):
        if n['id'] == nid: ns[i] = fn(n)
    return {"nodes": {"items": ns, "links": links or keep}}
def probe(ev, masked=True):
    def f(n):
        p = {"id": nid, "kind": "corrector", "name": "Probe", "trim": {"exposure_ev": ev}, "grade": {"saturation": {"kind": "manual", "value": -100}}}
        if masked and n.get('masks'): p['masks'] = n['masks']
        return p
    return f
def bypass(n): n['bypass'] = True; return n
json.dump(variant(bypass), open(out + '-base.json', 'w'))
json.dump(variant(probe(-4)), open(out + '-dark.json', 'w'))
json.dump(variant(probe(4)), open(out + '-bright.json', 'w'))
nokey = [l for l in keep if not (l['to']['node'] == nid and l['to']['port'] == 'key')]
json.dump(variant(probe(-4, False), nokey), open(out + '-darkfull.json', 'w'))
json.dump(variant(probe(4, False), nokey), open(out + '-brightfull.json', 'w'))
