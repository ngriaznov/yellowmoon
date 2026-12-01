# validate_examples.py [--render <pair>] : checks every example of $RG_WORK/examples.json (written by catalog.py) with `ym`.
#   default: `ym render` on a file that does not exist, with --settings: the settings are read and checked first, so a bad example is reported
#            as "The settings file can't be used" and a good one as the missing-file error. Takes a second per example.
#   --render <pair>: also renders each node-kind example for real on that pair's raw (from $RG_WORK/raws.txt; for example p10), --long-edge 64, 3 at a time, and reports the time.
# Needs RG_WORK and YM (see env.sh); scratch files go to $RG_WORK/calib/val.
import sys, os, json, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rgpaths
from concurrent.futures import ThreadPoolExecutor
W = rgpaths.work(); YM = rgpaths.ym(); ENV = dict(os.environ)
DO_RENDER = '--render' in sys.argv
if DO_RENDER:
    i = sys.argv.index('--render')
    if i + 1 >= len(sys.argv): sys.exit('usage: validate_examples.py [--render <pair>]  (for example --render p10)')
    RAW = rgpaths.raw_of(sys.argv[i + 1])
if not os.path.exists(f'{W}/examples.json'): sys.exit(f'{W}/examples.json not found (write it with tools/catalog.py)')
ex = json.load(open(f'{W}/examples.json'))
tmp = f'{W}/calib/val'; os.makedirs(tmp, exist_ok=True)
def parse_only(e, i):
    f = f'{tmp}/e{i}.json'; json.dump(e['graph'], open(f, 'w'))
    r = subprocess.run([YM, 'render', f'{tmp}/nonexistent.ARW', '--settings', f, '--out', tmp], env=ENV, capture_output=True, text=True)
    msg = (r.stderr + r.stdout)
    ok = "settings file can't be used" not in msg and 'no file or folder' in msg.lower()
    return ok, msg.strip().splitlines()[0] if msg.strip() else ''
bad = 0
for i, e in enumerate(ex):
    ok, msg = parse_only(e, i)
    print(('ok   ' if ok else 'FAIL ') + e['name'] + ('' if ok else '  ' + msg)); bad += (not ok)
print(f'{len(ex) - bad} of {len(ex)} examples pass the settings check')
if DO_RENDER:
    def rend(a):
        i, e = a; f = f'{tmp}/e{i}.json'; t0 = time.time()
        r = subprocess.run([YM, 'render', RAW, '--settings', f, '--format', 'jpeg', '--long-edge', '64', '--out', tmp, '--name', f'r{i}', '--overwrite'], env=ENV, capture_output=True, text=True)
        ok = r.returncode == 0 and os.path.exists(f'{tmp}/r{i}.jpg')
        return e['name'], ok, int(time.time() - t0), (r.stderr.strip().splitlines() or [''])[-1]
    todo = [(i, e) for i, e in enumerate(ex) if e['name'].startswith(('node:', 'mask:')) or e['name'].startswith('shape:')]
    nb = 0
    with ThreadPoolExecutor(3) as pool:
        for n, ok, s, m in pool.map(rend, todo):
            print(('rendered ' if ok else 'RENDER FAIL ') + f'{n} {s}s ' + ('' if ok else m)); nb += (not ok)
    print(f'{len(todo) - nb} of {len(todo)} examples render')
