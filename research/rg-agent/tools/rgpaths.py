# rgpaths.py: where things are, for the Python tools (stdlib only; python3 -I scripts add their own folder to sys.path first).
#   K        the toolkit folder (this file's grandparent: tools/ is inside it); read-only except the generated tables catalog.md, effects.md, hue_map.json
#   REPO     the repository root (K is research/rg-agent/ in it)
#   work()   the work folder: the RG_WORK environment variable (required), the local data and everything a tool writes
#   ym()     the renderer: the YM environment variable, default `ym` on PATH (cargo build --release -p ym-cli gives target/release/ym)
#   find()   a picture or file named in a spec: as given, then under $RG_WORK/$RUN/, then under $RG_WORK/
#   raw_of() the raw file of a pair, from $RG_WORK/raws.txt (lines "<pair> <path to the raw file>")
# YELLOWMOON_DATA is the person's own setting and is passed through to `ym` unchanged (the Object and Depth masks need the model weights there).
import os, sys

K = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(K))


def work():
    w = os.environ.get('RG_WORK')
    if not w: sys.exit('RG_WORK is not set: set it to your local work folder (raws.txt, refs/, base/ and the run folders).')
    if not os.path.isdir(w): sys.exit(f'RG_WORK is not a folder: {w}')
    return w.rstrip('/') or '/'


def ym():
    return os.environ.get('YM') or 'ym'


def run_name():
    return os.environ.get('RUN', 'run')


def find(path, required=True):
    W = work()
    for c in (path, f'{W}/{run_name()}/{path}', f'{W}/{path}'):
        if os.path.exists(c): return c
    if not required: return None
    sys.exit(f'cannot find {path} (tried it as given, under {W}/{run_name()}/ and under {W}/)')


def raw_of(pair):
    f = f'{work()}/raws.txt'
    if not os.path.exists(f): sys.exit(f'{f} not found (lines "<pair> <path to the raw file>")')
    for l in open(f):
        p = l.split(None, 1)
        if len(p) == 2 and p[0] == pair: return p[1].strip()
    sys.exit(f'unknown pair {pair} (see {f})')
