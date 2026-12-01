# hue_map.py: converts between the hue you MEASURE (CIELAB hue of the display picture, what measure.py and gaps.py report)
# and the hue you TYPE (the node hue of Colour Uniform targets and Colour range centres: an angle in the pipeline's chroma plane).
# The table (hue_map.json) is measured by tools/calibrate.sh on a colourful photo (see effects.md); display hue also moves a little with a
# pixel's lightness and chroma, so after a render measure the result and correct once.
#
#   hue_map.py display2node <display_hue>              the node hue to type for a wanted display hue
#   hue_map.py node2display <node_hue>                 the display hue a node hue gives
#   hue_map.py uniform <display_hue> <saturation> <lightness_ev>   a Colour Uniform "target" JSON for a wanted display hue
#   hue_map.py range <display_hue> <saturation> [width]            a Colour range mask row JSON (centre = saturation/100 at the node hue)
#   hue_map.py table                                    the table
# In Python: sys.path.insert(0, tools); import hue_map; hue_map.display_to_node(124.0)
import sys, os, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); K = os.path.dirname(HERE)   # the toolkit folder; hue_map.json is in it

def _load():
    d = json.load(open(f'{K}/hue_map.json'))
    return d['node_hue'], d['display_hue']

def _interp(xs, ys, x):
    """Circular piecewise-linear interpolation: xs increasing over one turn (wrapping), ys unwrapped along with them."""
    n = len(xs); x %= 360
    ys = list(ys)
    for i in range(1, n):                       # unwrap the y's so they increase
        while ys[i] < ys[i - 1]: ys[i] += 360
    for i in range(n):
        x0 = xs[i]; x1 = xs[i + 1] if i + 1 < n else xs[0] + 360
        y0 = ys[i]; y1 = ys[i + 1] if i + 1 < n else ys[0] + 360
        xx = x if x >= x0 else x + 360
        if x0 <= xx <= x1: return (y0 + (y1 - y0) * (xx - x0) / (x1 - x0)) % 360
    return ys[0] % 360

def node_to_display(h):
    xs, ys = _load(); return _interp(xs, ys, h)

def display_to_node(h):
    xs, ys = _load()
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    # the display angles must go round once in the same direction as the node angles
    return _interp([ys[i] for i in order], [xs[i] for i in order], h)

if __name__ == '__main__':
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    c = a[0]
    if c == 'display2node': print(f'{display_to_node(float(a[1])):.1f}')
    elif c == 'node2display': print(f'{node_to_display(float(a[1])):.1f}')
    elif c == 'uniform':
        print(json.dumps({"hue_deg": round(display_to_node(float(a[1])), 1), "saturation": float(a[2]), "lightness_ev": float(a[3])}))
    elif c == 'range':
        h = math.radians(display_to_node(float(a[1]))); r = float(a[2]) / 100
        print(json.dumps({"kind": "color_range", "center": [round(r * math.cos(h), 4), round(r * math.sin(h), 4)], "width": float(a[3]) if len(a) > 3 else 0.03, "softness": 0.5}))
    elif c == 'table':
        xs, ys = _load()
        print('node hue -> display hue'); [print(f'{x:6.0f} -> {y:6.1f}') for x, y in zip(xs, ys)]
    else: sys.exit(__doc__)
