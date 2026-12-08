#!/usr/bin/env python3
"""Cross-check vectors for the Relight oracle (docs/36 sections 4.1 and 4.2, task RL-06).

Runs the design sketch `design/relight/html/relight_ref.py` (numpy; not product code) on a small seeded surface and writes the light
maps of the four types and the node's output for a few inputs to crates/ym-color/tests/fixtures/relight_ref.json.
`crates/ym-color/tests/relight.rs` compares `ym_color::relight` (f64) against them. Where the sketch and the spec differ, the Rust follows the spec: the cone's hair's breadth at Beam edge 0 is 1e-3 rad in the spec and
1e-6 in cosine in the sketch, so the fixture's Spot has a Beam edge of 40, where they agree to rounding; the Beam edge 0 edge is tested
on its own in the Rust.

Usage:  python3 -I tools/vectors/relight_ref_fixture.py
"""
import json
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.normpath(os.path.join(here, "..", ".."))
sys.path.insert(0, os.path.join(root, "design", "relight", "html"))
import relight_ref as rr  # noqa: E402

H, W = 12, 18
rng = np.random.default_rng(20261208)
ys, xs = np.mgrid[0:H, 0:W]
# A smooth height field with a bump and a ramp: depth in long edges toward the camera.
z = 0.04 * np.exp(-(((xs - 11) / 4.0) ** 2 + ((ys - 5) / 3.0) ** 2)) + 0.02 * ys / H
p, rho, _ = rr.points_from_depth(z)
gy, gx = np.gradient(z, 1.0 / W)
n = np.stack([-gx, -gy, np.ones_like(z)], axis=-1)
n /= np.linalg.norm(n, axis=-1, keepdims=True)
sky = np.zeros((H, W))
sky[0, :4] = 1.0

lights = {
    "directional": dict(type="directional", az=300.0, el=35.0, softness=20.0),
    "directional_hard": dict(type="directional", az=40.0, el=10.0, softness=0.0),
    "point": dict(type="point", pos=(0.55, 0.45), height=5.0, reach=40.0, softness=20.0),
    "spot": dict(type="spot", pos=(0.3, 0.2), target=(0.7, 0.7), height=25.0, reach=80.0, beam=60.0, beam_edge=40.0, softness=20.0),
    "fill": dict(type="fill", fill_az=20.0, fill_el=10.0, spread=35.0, occlusion=0.0),
}
out = {"h": H, "w": W, "f_tilde": rr.F_TILDE, "n": n.reshape(-1).tolist(), "p": p.reshape(-1).tolist(), "sky": sky.reshape(-1).tolist(), "lights": {}}
for name, light in lights.items():
    lm = rr.light_map(n, light, p=p, sky=sky)
    out["lights"][name] = {"light": {k: (list(v) if isinstance(v, tuple) else v) for k, v in light.items()}, "l": lm.reshape(-1).tolist()}

# The node: v_out = v + kappa (G(v) - v) in LogC4 for the Exposure trim alone (the sketch's grade; Temperature and Tint are a stand-in there).
lin = np.array([[0.0005, 0.002, 0.01], [0.05, 0.18, 0.5], [1.0, 2.0, 4.0], [0.3, 0.02, 0.9]])
steps = []
for ev in (1.0, -1.0, 0.6):
    for k in (0.0, 0.25, 0.5, 1.0):
        res = rr.apply_node(lin[None], np.full((1, 4), k), ev=ev)[0]
        steps.append({"ev": ev, "kappa": k, "in": lin.tolist(), "out": res.tolist()})
out["node"] = steps
dest = os.path.join(root, "crates", "ym-color", "tests", "fixtures", "relight_ref.json")
with open(dest, "w") as f:
    json.dump(out, f, separators=(",", ":"))
print("wrote", dest, os.path.getsize(dest), "bytes")
