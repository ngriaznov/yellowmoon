"""What gets generated: the recipes of the default (CI) set and of the ``--full`` set.

A recipe is one raw mosaic: scene, light, body, ISO, CFA phase and bit depth, plus the ARW variants ``golden synth``
writes from it. The recipe list is the single source of file names; the Rust writer and ``tools/golden/manifest.json``
derive theirs from it (``manifest()``), and a test keeps the committed manifest in step.

Default set (about 37 mosaics, 61 ARW files, under 300 MB, a few minutes):

=========  =========================================================================================  ======
group      what                                                                                       mosaics
=========  =========================================================================================  ======
lights     A7R IV, ISO 400, all eight lights and the mixed scene, lossless L                          9
bodies     six bodies, D 6500 K, ISO 400: every 14-bit variant (uncompressed, cRAW, lossless L and    5 (+1)
           M/S) and a 12-bit mosaic written as packed 12-bit                                          6
iso        A7R IV, D 6500 K, ISO 100, 800, 3200, 12800                                                4
cfa        A7R IV, D 6500 K, ISO 400, GRBG, BGGR, GBRG: uncompressed, lossless L and cRAW             3
cross      the other five bodies under tungsten 2850 K and LED-B3, ISO 400, the body's usual variant  10
=========  =========================================================================================  ======

``--full`` adds the 6240 x 4160 full-size scene (performance), the complete light x body cross product at ISO 400
(every light under every body, the body's usual variant) and the evaluation scene (99 CIE CES, 24 Ohta and 15 NIST
patches in the chart; CC BY-SA data, so those outputs live in ``testdata/`` only).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from training.synth import spectra as sp

#: Variants written from a 14-bit mosaic and from a 12-bit mosaic.
VARIANTS_14 = ("uncompressed14", "craw", "lossless-l", "lossless-ms")
VARIANTS_12 = ("packed12",)
ALL_VARIANTS = VARIANTS_14 + VARIANTS_12

SCENE_SCALE = {"chart": 1.0, "fullsize": 5.0, "eval": 1.0}
#: First capture time; each recipe is 7 s after the previous one, so no two files form a burst.
BASE_TIME = (2026, 10, 12, 12, 0, 0)


@dataclass(frozen=True)
class Recipe:
    """One raw mosaic and the ARW variants to write from it."""

    scene: str  # "chart" | "fullsize" | "eval"
    light: str  # a SceneLight token
    body: str  # EXIF model
    iso: int
    cfa: str = "RGGB"
    bits: int = 14
    variants: tuple[str, ...] = ()
    ev_comp: float = 0.0
    group: str = ""

    @property
    def stem(self) -> str:
        """File stem of the mosaic and the sidecar: ``scene__light__model__isoN__cfa__14b``."""
        return f"{self.scene}__{self.light}__{self.body}__iso{self.iso}__{self.cfa.lower()}__{self.bits}b"

    @property
    def tier(self) -> str:
        return "synthetic-eval" if self.scene == "eval" else "synthetic"

    def arw_names(self) -> list[str]:
        return [f"{self.stem}__{v}.ARW" for v in self.variants]

    def to_json(self) -> dict:
        d = asdict(self)
        d["variants"] = list(self.variants)
        return d


def _merge(recipes: list[Recipe]) -> list[Recipe]:
    """One recipe per stem, the variants of repeated ones united (in ``ALL_VARIANTS`` order)."""
    by_stem: dict[str, Recipe] = {}
    for r in recipes:
        if r.stem in by_stem:
            old = by_stem[r.stem]
            union = tuple(v for v in ALL_VARIANTS if v in set(old.variants) | set(r.variants))
            by_stem[r.stem] = Recipe(**{**asdict(old), "variants": union})
        else:
            by_stem[r.stem] = r
    return list(by_stem.values())


def default_recipes() -> list[Recipe]:
    """The default set (CI): see the module docstring."""
    lights = list(sp.single_lights()) + ["mixed"]
    a7r4 = "ILCE-7RM4"
    others = [m for m in sp.BODIES if m != a7r4]
    out: list[Recipe] = []
    out += [Recipe("chart", lt, a7r4, 400, variants=("lossless-l",), group="lights") for lt in lights]
    for model in sp.BODIES:
        out.append(Recipe("chart", "D6500", model, 400, variants=VARIANTS_14, group="bodies"))
        out.append(Recipe("chart", "D6500", model, 400, bits=12, variants=VARIANTS_12, group="bodies"))
    out += [Recipe("chart", "D6500", a7r4, iso, variants=("lossless-l",), group="iso") for iso in (100, 800, 3200, 12800)]
    out += [
        Recipe("chart", "D6500", a7r4, 400, cfa=cfa, variants=("uncompressed14", "lossless-l", "craw"), group="cfa")
        for cfa in ("GRBG", "BGGR", "GBRG")
    ]
    for model in others:
        for lt in ("bb2850", "LEDB3"):
            out.append(Recipe("chart", lt, model, 400, variants=(sp.BODIES[model].typical_variant,), group="cross"))
    return _merge(out)


def full_extra_recipes() -> list[Recipe]:
    """What ``--full`` adds: the full-size scene, the rest of the light x body cross product and the evaluation scene."""
    a7r4, a7m3 = "ILCE-7RM4", "ILCE-7M3"
    out = [
        Recipe("fullsize", "D5500", a7m3, 100, variants=("uncompressed14", "lossless-l", "craw"), group="full"),
        Recipe("fullsize", "D5500", a7m3, 3200, variants=("lossless-l",), group="full"),
        Recipe("fullsize", "D5500", a7m3, 100, bits=12, variants=("packed12",), group="full"),
    ]
    lights = list(sp.single_lights())
    # every light under every body (merged with the default set's share of the product)
    out += [
        Recipe("chart", lt, model, 400, variants=(body.typical_variant,), group="cross-full")
        for model, body in sp.BODIES.items()
        for lt in lights + ["mixed"]
    ]
    out += [Recipe("eval", lt, a7r4, 100, variants=("lossless-l",), group="eval") for lt in lights]
    for model in (m for m in sp.BODIES if m != a7r4):
        for lt in ("D6500", "bb2850"):
            out.append(Recipe("eval", lt, model, 100, variants=("lossless-l",), group="eval"))
    return _merge(out)


def recipes(full: bool = False) -> list[Recipe]:
    """The default recipes, then (with ``full``) the extra ones; a stem in both appears once, in its first place, with
    the variants of both (so adding ``--full`` never changes a default file or its capture time)."""
    return _merge(default_recipes() + (full_extra_recipes() if full else []))


def capture_time(index: int) -> str:
    """EXIF DateTime string of recipe number ``index``."""
    import datetime as dt

    t = dt.datetime(*BASE_TIME) + dt.timedelta(seconds=7 * index)
    return t.strftime("%Y:%m:%d %H:%M:%S")


def manifest_set(recipe: Recipe, variant: str, default_files: set[tuple[str, str]]) -> str:
    """Which ``synthetic.sh`` run writes the file: ``default`` (the CI set), ``full`` (only with ``--full``: the
    full-size scene and the rest of the light x body product) or ``eval`` (``--full``, CIE data, local only).
    A golden runner that selects ``set == "default"`` must find exactly the files of a plain ``synthetic.sh`` run."""
    if recipe.scene == "eval":
        return "eval"
    return "default" if (recipe.stem, variant) in default_files else "full"


def manifest(full: bool = True) -> dict:
    """The synthetic part of ``tools/golden/manifest.json`` as a dict (``entries``), one per ARW file."""
    default_files = {(r.stem, v) for r in default_recipes() for v in r.variants}
    entries = []
    for r in recipes(full):
        body = sp.BODIES[r.body]
        for variant in r.variants:
            name = f"{r.stem}__{variant}.ARW"
            entries.append(
                {
                    "id": f"synthetic/{r.stem}__{variant}",
                    "tier": r.tier,
                    "set": manifest_set(r, variant, default_files),
                    "group": r.group,
                    "file": f"synthetic/arw/{name}",
                    "sidecar": f"synthetic/scenes/{r.stem}.json",
                    "scene": r.scene,
                    "light": r.light,
                    "body": r.body,
                    "model_id": body.model_id,
                    "iso": r.iso,
                    "cfa": r.cfa,
                    "bits": r.bits,
                    "variant": variant,
                    "settings": {},
                    "expected_hash": "",
                    "reference": "",
                }
            )
    entries.extend(node_entries(entries))
    entries.extend(soft_blur_entries(entries))
    entries.extend(motion_blur_entries(entries))
    entries.extend(lens_blur_entries(entries))
    entries.extend(mask_intersect_entries(entries))
    entries.extend(agent_grade_entries(entries))
    entries.extend(relight_entries(entries))
    entries.extend(relight_placed_entries(entries))
    entries.extend(removal_entries(entries))
    return {"entries": entries}


# The golden entries with a node on (docs/32 section 8, CU-06): the same ARW file as an existing entry under settings that
# add one Colour Uniform node after Main, each with one Colour range row. They are new entries, so no existing hash moves;
# `expected.json` pins their pictures from the pipeline version that has the node. Plane coordinates are read off the scene's
# truth (LogC4 / AWG4 probes: chroma c = (e1.v, e2.v), see docs/32 section 3.1).
UNIFORM_BASE = "chart__D6500__ILCE-7RM4__iso400__rggb__14b"
UNIFORM_NODES = (
    # skin: the chart's skin patches (hue 17 to 33 degrees, chroma 0.04 to 0.11) pulled halfway to one orange (the example of docs/32 5.1)
    ("skin", "Skin", {"hue_deg": 26, "saturation": 9.7, "lightness_ev": -0.03}, {"hue": 60, "saturation": 60, "lightness": 0}, [0.0875, 0.0423], 0.05),
    # one hue: the saturated orange and yellow patches and the hue sweep's first patches (38 to 53 degrees, chroma 0.14 to 0.18) to 60 degrees, Hue only
    ("hue", "One hue", {"hue_deg": 60, "saturation": 15, "lightness_ev": 0}, {"hue": 100, "saturation": 0, "lightness": 0}, [0.106, 0.106], 0.07),
    # tone: the grey-brown ramp (the saturation gradient's first six steps and the chart's low-chroma browns, chroma 0.02 to 0.06) to +0.5 EV, Lightness only
    ("tone", "Tone", {"hue_deg": 40, "saturation": 4, "lightness_ev": 0.5}, {"hue": 0, "saturation": 0, "lightness": 100}, [0.0306, 0.0257], 0.02),
    # graded (docs/32 section 12a, CG-05): the skin node with the corrector's trim, grade and a luma curve run after the pull
    ("graded", "Graded", {"hue_deg": 26, "saturation": 9.7, "lightness_ev": -0.03}, {"hue": 60, "saturation": 60, "lightness": 0}, [0.0875, 0.0423], 0.05,
     {"trim": {"exposure_ev": 0.5, "temperature": 0, "tint": 0},
      "grade": {"contrast": {"kind": "manual", "value": 15}, "saturation": {"kind": "manual", "value": -20},
                "curve": {"luma": [[0, 0], [0.5, 0.55], [1, 1]]}}}),
)


def node_entries(entries: list[dict]) -> list[dict]:
    """The golden entries with a Colour Uniform node on: copies of the entry of ``UNIFORM_BASE`` with settings that add the node
    after Main. No sidecar (``golden truth`` measures the product against the scene's truth, which a node moves on purpose)."""
    base = next(e for e in entries if e["id"] == f"synthetic/{UNIFORM_BASE}__lossless-l")
    out = []
    for key, name, target, compress, center, width, *extra in UNIFORM_NODES:
        node = {
            "id": 2,
            "kind": "color_uniform",
            "name": name,
            "pos": [1, 0],
            "target": target,
            "compress": compress,
            "masks": {
                "invert": False,
                "items": [
                    {"kind": "color_range", "mode": "add", "invert": False, "enabled": True, "opacity": 1,
                     "center": center, "width": width, "softness": 0.5}
                ],
            },
        }
        for more in extra:
            node.update(more)
        links = [
            {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
            {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
            {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}},
        ]
        entry = {k: v for k, v in base.items() if k != "sidecar"}
        entry["id"] = f"synthetic/node-uniform-{key}__{UNIFORM_BASE}__lossless-l"
        entry["group"] = "node-uniform"
        entry["settings"] = {"nodes": {"items": [node], "links": links}}
        out.append(entry)
    return out


# The golden entries with a Soft Blur node on (docs/33 section 8, BL-06): the same ARW file as the entry of ``UNIFORM_BASE``
# under settings that add one Blur node of type Soft after Main with one inverted Radial row (the blur is everything but the
# middle): ``soft`` with Respect mask edges on and ``soft-off`` with it off, which pins the halo too. They are new entries, so no
# existing hash moves; `expected.json` pins their pictures from the pipeline version that has the node. Radius 50 is a Gaussian
# sigma of 0.01 of the long edge: 12.5 px on the 1248 px picture, on the coarse grid (cells of 4).
SOFT_BLUR_NODES = (
    ("soft", True),
    ("soft-off", False),
)


def soft_blur_entries(entries: list[dict]) -> list[dict]:
    """The golden entries with a Soft Blur node on: copies of the entry of ``UNIFORM_BASE`` with settings that add the node after
    Main. No sidecar (``golden truth`` measures the product against the scene's truth, which a node moves on purpose)."""
    base = next(e for e in entries if e["id"] == f"synthetic/{UNIFORM_BASE}__lossless-l")
    out = []
    for key, respect in SOFT_BLUR_NODES:
        node = {
            "id": 2,
            "kind": "blur",
            "name": "Soft",
            "pos": [1, 0],
            "type": "soft",
            "soft": {"radius": 50},
            "respect_mask_edges": respect,
            "masks": {
                "invert": False,
                "items": [
                    {"kind": "radial", "mode": "add", "invert": True, "enabled": True, "opacity": 1, "feather": 0.1}
                ],
            },
        }
        links = [
            {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
            {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
            {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}},
        ]
        entry = {k: v for k, v in base.items() if k != "sidecar"}
        entry["id"] = f"synthetic/node-blur-{key}__{UNIFORM_BASE}__lossless-l"
        entry["group"] = "node-blur"
        entry["settings"] = {"nodes": {"items": [node], "links": links}}
        out.append(entry)
    return out


# The golden entry with a Motion Blur node on (docs/33 section 8, BL-08): the same ARW file as the entry of ``UNIFORM_BASE`` under
# settings that add one Blur node of type Motion after Main, Length 45 (0.036 of the long edge: 45 px on the 1248 px picture) at 20
# degrees, with one inverted Radial row and Respect mask edges on. A new entry, so no existing hash moves.
def motion_blur_entries(entries: list[dict]) -> list[dict]:
    """The golden entry with a Motion Blur node on: a copy of the entry of ``UNIFORM_BASE`` with settings that add the node after
    Main. No sidecar (a node moves the picture from the scene's truth on purpose)."""
    base = next(e for e in entries if e["id"] == f"synthetic/{UNIFORM_BASE}__lossless-l")
    node = {
        "id": 2,
        "kind": "blur",
        "name": "Motion",
        "pos": [1, 0],
        "type": "motion",
        "motion": {"length": 45, "angle_deg": 20},
        "respect_mask_edges": True,
        "masks": {
            "invert": False,
            "items": [{"kind": "radial", "mode": "add", "invert": True, "enabled": True, "opacity": 1, "feather": 0.1}],
        },
    }
    links = [
        {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
        {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
        {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}},
    ]
    entry = {k: v for k, v in base.items() if k != "sidecar"}
    entry["id"] = f"synthetic/node-blur-motion__{UNIFORM_BASE}__lossless-l"
    entry["group"] = "node-blur"
    entry["settings"] = {"nodes": {"items": [node], "links": links}}
    return [entry]


# The golden entries with a Lens Blur node on (docs/33 section 8, BL-07): the same ARW file as an existing entry under settings that
# add one Blur node after Main, with a Radial row inverted (the node blurs outside the ellipse). Each type's task adds its entry
# to ``LENS_BLUR_NODES`` (one block), so a cut type loses its entry only. They are new entries, so no existing hash moves.
LENS_BLUR_BASE = "chart__D6500__ILCE-7RM4__iso400__rggb__14b"
LENS_BLUR_NODES = (
    # lens: Radius 50 (25 px on the 1248 px picture, a 4 px cell), 6 blades turned 15 degrees, Highlights 60, Respect mask edges on
    ("lens", "Lens",
     {"type": "lens", "lens": {"radius": 50, "blades": 6, "rotation_deg": 15, "highlights": 60}},
     {"center": [0.5, 0.5], "radii": [0.28, 0.22], "angle_deg": 0, "feather": 0.45}),
    # BL-09, zoom: Amount 100, the centre off the middle at (0.3, 0.4) (a line of up to 100 px read from cells of up to 4 px: levels 0 to
    # 2), Respect mask edges on, the same inverted Radial row
    ("zoom", "Zoom",
     {"type": "zoom", "zoom": {"amount": 100, "center": [0.3, 0.4]}},
     {"center": [0.5, 0.5], "radii": [0.28, 0.22], "angle_deg": 0, "feather": 0.45}),
)


def lens_blur_entries(entries: list[dict]) -> list[dict]:
    """The golden entries with a Blur node on: copies of the entry of ``LENS_BLUR_BASE`` with settings that add the node after Main.
    No sidecar (``golden truth`` measures the product against the scene's truth, which a node moves on purpose)."""
    base = next(e for e in entries if e["id"] == f"synthetic/{LENS_BLUR_BASE}__lossless-l")
    out = []
    for key, name, fields, radial in LENS_BLUR_NODES:
        node = {
            "id": 2,
            "kind": "blur",
            "name": name,
            "pos": [1, 0],
            **fields,
            "respect_mask_edges": True,
            "masks": {
                "invert": False,
                "items": [
                    {"kind": "radial", "mode": "add", "invert": True, "enabled": True, "opacity": 1, **radial}
                ],
            },
        }
        links = [
            {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
            {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
            {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}},
        ]
        entry = {k: v for k, v in base.items() if k != "sidecar"}
        entry["id"] = f"synthetic/node-blur-{key}__{LENS_BLUR_BASE}__lossless-l"
        entry["group"] = "node-blur"
        entry["settings"] = {"nodes": {"items": [node], "links": links}}
        out.append(entry)
    return out


# The golden entry with Mask Intersect on (MI-05, docs/23 section 4.2): the same ARW file as the entry of ``UNIFORM_BASE`` under
# settings that add one corrector after Main with an exposure trim of -1 EV and three rows that combine as an intersection
# (``masks.combine`` is ``"intersect"``): two overlapping Radial rows, the second at Opacity 60 %, and a Colour range at the
# neutral axis. So the picture is darkened only where both ovals and the greys overlap, with the second oval's edge half open.
# A new entry, so no existing hash moves; `expected.json` pins its picture from the pipeline version that has the field.
def mask_intersect_entries(entries: list[dict]) -> list[dict]:
    """The golden entry with Mask Intersect on: a copy of the entry of ``UNIFORM_BASE`` with settings that add the corrector after
    Main. No sidecar (a node moves the picture from the scene's truth on purpose)."""
    base = next(e for e in entries if e["id"] == f"synthetic/{UNIFORM_BASE}__lossless-l")
    node = {
        "id": 2,
        "kind": "corrector",
        "name": "Overlap",
        "pos": [1, 0],
        "trim": {"exposure_ev": -1.0},
        "masks": {
            "invert": False,
            "combine": "intersect",
            "items": [
                {"kind": "radial", "mode": "add", "invert": False, "enabled": True, "opacity": 1,
                 "center": [0.42, 0.5], "radii": [0.34, 0.3], "angle_deg": 0, "feather": 0.3},
                {"kind": "radial", "mode": "add", "invert": False, "enabled": True, "opacity": 0.6,
                 "center": [0.6, 0.5], "radii": [0.34, 0.3], "angle_deg": 0, "feather": 0.3},
                {"kind": "color_range", "mode": "add", "invert": False, "enabled": True, "opacity": 1,
                 "center": [0.0, 0.0], "width": 0.2, "softness": 0.5},
            ],
        },
    }
    links = [
        {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
        {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
        {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}},
    ]
    entry = {k: v for k, v in base.items() if k != "sidecar"}
    entry["id"] = f"synthetic/node-mask-intersect__{UNIFORM_BASE}__lossless-l"
    entry["group"] = "node-mask-intersect"
    entry["settings"] = {"nodes": {"items": [node], "links": links}}
    return [entry]


# The golden entries with a Directional Relight node on (RL-08, docs/36 section 15): the same ARW file as the entry of ``UNIFORM_BASE``
# under settings that add one Relight node after Main (Directional at azimuth 300, elevation 40, Softness 25, an exposure trim of
# +1 EV), with the surface an analytic scene (``YELLOWMOON_TEST_SURFACE``, the weights are not needed): a hemisphere and a plane.
# New entries, so no existing hash moves; `expected.json` pins their pictures from the pipeline version that has the device route.
RELIGHT_SCENES = (("hemisphere", "Hemisphere"), ("plane", "Plane"))


def relight_entries(entries: list[dict]) -> list[dict]:
    """The golden entries with a Directional Relight node on, one per analytic surface. No sidecar (a node moves the picture
    from the scene's truth on purpose). ``env`` names the surface for the renderer."""
    base = next(e for e in entries if e["id"] == f"synthetic/{UNIFORM_BASE}__lossless-l")
    links = [
        {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
        {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
        {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}},
    ]
    out = []
    for key, name in RELIGHT_SCENES:
        node = {
            "id": 2,
            "kind": "relight",
            "name": name,
            "pos": [1, 0],
            "trim": {"exposure_ev": 1.0},
            "light": {"type": "directional", "softness": 25, "directional": {"azimuth_deg": 300, "elevation_deg": 40}},
        }
        entry = {k: v for k, v in base.items() if k != "sidecar"}
        entry["id"] = f"synthetic/node-relight-{key}__{UNIFORM_BASE}__lossless-l"
        entry["group"] = "node-relight"
        entry["env"] = {"YELLOWMOON_TEST_SURFACE": key}
        entry["settings"] = {"nodes": {"items": [node], "links": links}}
        out.append(entry)
    return out


# The golden entries with a Fill, an occluded Fill, a Point and a Spot Relight node on (RL-08 to RL-10, RL-22, docs/36 section 15): the same file and the same analytic
# hemisphere as the Directional entry, a light that stands in front of the hemisphere's left shoulder (Point: Height 20, Reach 45,
# Softness 20; Spot: the same place aimed at the hemisphere's top, a 60 degree beam with Beam edge 40; Fill: a wrap-around fill, plain on the
# hemisphere and occluded on the groove), +1 EV. New entries, so no existing
# hash moves.
RELIGHT_PLACED = (
    ("fill", "Fill", {"type": "fill", "fill": {"azimuth_deg": 0, "elevation_deg": 0, "spread": 30, "occlusion": 0, "radius": 20}},
     "hemisphere"),
    ("fill-occluded", "Fill occluded",
     {"type": "fill", "fill": {"azimuth_deg": 0, "elevation_deg": 0, "spread": 30, "occlusion": 60, "radius": 20}}, "groove"),
    ("point", "Point", {"type": "point", "softness": 20,
                         "point": {"position": [0.36, 0.42], "height": 20, "reach": 45}}, "hemisphere"),
    ("spot", "Spot", {"type": "spot", "softness": 20,
                       "spot": {"position": [0.36, 0.42], "target": [0.5, 0.3], "height": 20, "reach": 70,
                                "beam_deg": 60, "beam_edge": 40}}, "hemisphere"),
)


def relight_placed_entries(entries: list[dict]) -> list[dict]:
    """The golden entries with a Point and a Spot Relight node on, on the analytic hemisphere. No sidecar (a node moves the picture
    from the scene's truth on purpose). ``env`` names the surface for the renderer."""
    base = next(e for e in entries if e["id"] == f"synthetic/{UNIFORM_BASE}__lossless-l")
    links = [
        {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
        {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
        {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}},
    ]
    out = []
    for key, name, light, surface in RELIGHT_PLACED:
        node = {"id": 2, "kind": "relight", "name": name, "pos": [1, 0], "trim": {"exposure_ev": 1.0}, "light": light}
        entry = {k: v for k, v in base.items() if k != "sidecar"}
        entry["id"] = f"synthetic/node-relight-{key}__{UNIFORM_BASE}__lossless-l"
        entry["group"] = "node-relight"
        entry["env"] = {"YELLOWMOON_TEST_SURFACE": surface}
        entry["settings"] = {"nodes": {"items": [node], "links": links}}
        out.append(entry)
    return out


# The golden entries with an Object Removal node on (OR-07, OR-12, OR-13; docs/37 section 9): the same ARW file as the entry of
# ``UNIFORM_BASE`` under settings that add one Removal node after Main. ``node-removal-heal`` is a Spot and a thin brush stroke
# on the chart (the real Heal search, no weights needed); ``node-removal-fill`` is a hole too big to heal, with the content of the
# Fill a constant by the analytic double (``YELLOWMOON_TEST_REMOVAL``: the Big-LaMa weights are not in the test data), so the
# kernel's tone membrane, grain and blend are what the entry pins. New entries, so no existing hash moves.
# The ``heal`` marks state their method: since OR-F16 Auto may choose Fill for a small mark with busy surroundings, and this
# entry pins the Heal search.
REMOVAL_ENTRIES = (
    ("heal", "Heal", None, [
        {"id": 1, "method": "heal", "select": {"kind": "spot", "center": [0.3, 0.4], "radius": 0.004}},
        {"id": 2, "method": "heal", "select": {"kind": "brush", "strokes": [{"size": 0.003, "points": [[0.55, 0.3], [0.72, 0.33]]}]}},
    ]),
    ("fill", "Fill", "const:0,0;fill:0.45,0.45,0.45", [
        {"id": 1, "select": {"kind": "spot", "center": [0.6, 0.55], "radius": 0.03}},
    ]),
)


# The golden entries of the synthetic DNGs (docs/38 sections 30 and 33; DN-09 and DN-13a): one file per route and per layout, written by
# `golden synth` (tools/golden/src/dng_layouts.rs) with no scene and no sidecar. Each row is (entry key, file key, what the cfa field says,
# the route or variant, the extra `ym render` arguments). `quad` is one file read twice: binned (the default) and at full resolution.
DNG_LAYOUTS = (
    ("xtrans", "xtrans", "X-Trans", "dng", ()),
    ("cygm", "cygm", "CYGM", "dng", ()),
    ("bayer-sony", "bayer-sony", "Bayer RGGB", "sony-route", ()),
    ("bayer-matrix", "bayer-matrix", "Bayer RGGB", "matrix-route", ()),
    ("own-export", "own-export", "LinearRaw 3 planes", "own-export", ()),
    ("quad-binned", "quad", "Quad Bayer", "matrix-route", ()),
    ("quad-full", "quad", "Quad Bayer", "matrix-route-full", ("--cfa-full",)),
    ("mono", "mono", "Monochrome", "matrix-route", ()),
    ("linear3", "linear3", "LinearRaw 3 planes", "matrix-route", ()),
    # DN-14: LinearRaw with four planes (16-bit integers; 32-bit floats)
    ("linear4", "linear4", "LinearRaw 4 planes", "matrix-route", ()),
    ("linear4-f32", "linear4-f32", "LinearRaw 4 planes, 32-bit float", "matrix-route", ()),
    ("stagger-2", "stagger-2", "Bayer RGGB, CFALayout 2", "matrix-route", ()),
    ("stagger-4", "stagger-4", "Bayer RGGB, CFALayout 4", "matrix-route", ()),
    ("stagger-7", "stagger-7", "Bayer RGGB, CFALayout 7", "matrix-route", ()),
    ("opcodes", "opcodes", "Bayer RGGB, opcode lists 1 to 3", "matrix-route", ()),
    # DN-13b: floating-point and wide-integer samples (file units, a disc past white, a corner below black)
    ("float16", "float16", "Bayer RGGB, 16-bit float", "matrix-route-float", ()),
    ("float24-deflate", "float24-deflate", "Bayer RGGB, 24-bit float, Deflate with the floating-point predictor", "matrix-route-float", ()),
    ("float32", "float32", "Bayer RGGB, 32-bit float", "matrix-route-float", ()),
    ("float32-deflate", "float32-deflate", "Bayer RGGB, 32-bit float, Deflate with the floating-point predictor", "matrix-route-float", ()),
    ("int24", "int24", "Bayer RGGB, 24-bit integer", "matrix-route-float", ()),
)

# Real cameras' DNGs from testdata/dng (tools/fetch/dng-samples.sh), CC0 per file: the matrix route and the readers on real files. Tier and set
# `dng-public`; an entry whose file is not on disk is skipped, so a machine without the download passes. Each row is (key, maker folder, file
# name, what it covers). One HDRMerge floating-point file stands for the float files (DN-13b); the generated float entries cover the rest.
DNG_PUBLIC = (
    ("pixel-6-pro", "Google", "Pixel_6_pro.dng", "Bayer GBRG, lossless JPEG, gain maps and a warp"),
    ("leica-m8-8bit", "Leica", "Leica_M8_8bit_uncompressed_3x2.dng", "8 bit with a LinearizationTable"),
    ("iphone-12-pro", "Apple", "iPhone_12_pro.dng", "LinearRaw 3 planes, lossless JPEG, a LinearizationTable"),
    ("pentax-k-5", "Pentax", "PENTAX K-5_RAW_ISO_160.DNG", "Bayer BGGR, lossless JPEG 14 bit"),
    ("sigma-fp-2k-12bit", "Sigma", "SIGMA_FP_651_20240229_000001_2k_12bit.DNG", "uncompressed, opcode list 3"),
    ("ricoh-gr-iv-mono", "Ricoh", "GR IV Monochrome.DNG", "monochrome, one plane"),
    ("samsung-s24-jxl", "Samsung", "Samsung_Galaxy_S24_12_MB_T_16bit_jpegxl.dng", "LinearRaw 3 planes, lossless JPEG XL"),
    ("dji-mini-3-pro", "DJI", "DJI_Mini-3-Pro_small.dng", "Bayer, uncompressed, a lens opcode list 3"),
    ("leica-cl", "Leica", "Leica_CL_14bit_uncompressed_3x2.dng", "Bayer, uncompressed 14 bit, opcode lists 1 and 3"),
    ("hdrmerge-fp32-deflate", "Canon", "hdrmerge-bayer-fp32-w-pred-deflate.dng", "Bayer, 32-bit float, Deflate with the floating-point predictor (HDRMerge)"),
)


def dng_layout_entries() -> list[dict]:
    """One entry per row of ``DNG_LAYOUTS``: a synthetic DNG under the default Auto settings, no sidecar. They are
    their own tier and set (``--set dng-layout``), not part of the 61-file ARW set, and ``write_manifest`` adds them."""
    out = []
    for key, file_key, name, variant, args in DNG_LAYOUTS:
        entry = {
            "id": f"synthetic/dng-layout__{key}",
            "tier": "dng-layout",
            "set": "dng-layout",
            "group": "dng-layout",
            "file": f"synthetic/dng/{file_key}__synthetic-scene.dng",
            "scene": "dng-layout",
            "light": "scene",
            "body": "DNG",
            "cfa": name,
            "variant": variant,
            "settings": {},
            "expected_hash": "",
            "reference": "",
        }
        if args:
            entry["args"] = list(args)
        out.append(entry)
    return out


def dng_public_entries() -> list[dict]:
    """One entry per row of ``DNG_PUBLIC``: a public DNG under the default Auto settings (tier and set ``dng-public``)."""
    return [
        {
            "id": f"dng-public/{key}",
            "tier": "dng-public",
            "set": "dng-public",
            "group": "dng-public",
            "file": f"dng/{maker}/{name}",
            "light": "scene",
            "body": maker,
            "cfa": covers,
            "variant": "dng",
            "settings": {},
            "expected_hash": "",
            "reference": "",
        }
        for key, maker, name, covers in DNG_PUBLIC
    ]


# The golden entries of the synthetic RAFs (docs/39 section 7; RF-08b), written by `golden synth` (tools/golden/src/raf_layouts.rs) with
# no scene and no sidecar. Each row is (key, what the cfa field says, the route).
RAF_LAYOUTS = (
    ("xtrans-uncompressed", "X-Trans, X-T3", "fujifilm-exact"),
    ("xtrans-lossless", "X-Trans, X-T4, lossless", "fujifilm-exact"),
    ("xtrans-lossy", "X-Trans, X-T30, lossy, no exposure offset, refused lens tables", "fujifilm-family"),
    ("xtrans-phase", "X-Trans at another phase, X-T10", "fujifilm-stand-in"),
    ("bayer-14", "Bayer RGGB, X-A5, 14 bit, 11-knot lens tables", "fujifilm-stand-in"),
    ("bayer-12-bggr", "Bayer BGGR, X10, 12 bit", "fujifilm-stand-in"),
    ("gfx-16", "Bayer RGGB, GFX 100, 16 bit, lossless", "fujifilm-exact"),
    ("gfx-50s", "Bayer RGGB, GFX 50S, 8-knot lens tables", "fujifilm-stand-in"),
    ("gfx-lossy-16", "Bayer RGGB, GFX100 II, 16 bit, lossy", "fujifilm-stand-in"),
    ("orientation", "X-Trans, X-T3, lossless, EXIF orientation 6", "fujifilm-exact"),
)

# The files of the set "ci" of tools/fetch/raf-samples.json, CC0 per file, in testdata/raf/. Each row is (key, file name, camera, what it covers).
RAF_PUBLIC = (
    ("x10", "X10_uncompressed_12.RAF", "X10", "Bayer BGGR, 12 bit"),
    ("x-t10", "X-T10_uncompressed_14.RAF", "X-T10", "X-Trans at another phase, uncompressed"),
    ("x-t200", "X-T200_uncompressed_14.RAF", "X-T200", "Bayer RGGB, uncompressed"),
    ("x-t3", "X-T3_lossless_14.RAF", "X-T3", "X-Trans, lossless"),
    ("x-s10", "X-S10_lossy_14.RAF", "X-S10", "X-Trans, lossy"),
    ("gfx-50s", "GFX_50S_lossless_14.RAF", "GFX 50S", "Bayer RGGB, lossless"),
    ("gfx100-ii", "GFX100_II_lossy_16.RAF", "GFX100 II", "Bayer RGGB, 16 bit, lossy"),
)


def raf_layout_entries() -> list[dict]:
    """One entry per row of ``RAF_LAYOUTS``: a synthetic RAF under the default Auto settings (tier and set ``raf-layout``)."""
    return [
        {
            "id": f"synthetic/raf-layout__{key}",
            "tier": "raf-layout",
            "set": "raf-layout",
            "group": "raf-layout",
            "file": f"synthetic/raf/{key}__synthetic-scene.raf",
            "scene": "raf-layout",
            "light": "scene",
            "body": "RAF",
            "cfa": name,
            "variant": variant,
            "settings": {},
            "expected_hash": "",
            "reference": "",
        }
        for key, name, variant in RAF_LAYOUTS
    ]


def raf_public_entries() -> list[dict]:
    """One entry per row of ``RAF_PUBLIC``: a public RAF under the default Auto settings (tier and set ``raf-public``)."""
    return [
        {
            "id": f"raf-public/{key}",
            "tier": "raf-public",
            "set": "raf-public",
            "group": "raf-public",
            "file": f"raf/{name}",
            "light": "scene",
            "body": body,
            "cfa": covers,
            "variant": "raf",
            "settings": {},
            "expected_hash": "",
            "reference": "",
        }
        for key, name, body, covers in RAF_PUBLIC
    ]


def removal_entries(entries: list[dict]) -> list[dict]:
    """The golden entries with an Object Removal node on, a Heal one and a Fill one. No sidecar (a node moves the picture
    from the scene's truth on purpose). ``env`` names the analytic double of the Fill."""
    base = next(e for e in entries if e["id"] == f"synthetic/{UNIFORM_BASE}__lossless-l")
    links = [
        {"from": {"node": "input", "port": "picture"}, "to": {"node": 1, "port": "picture"}},
        {"from": {"node": 1, "port": "picture"}, "to": {"node": 2, "port": "picture"}},
        {"from": {"node": 2, "port": "picture"}, "to": {"node": "output", "port": "picture"}},
    ]
    out = []
    for key, name, env, removals in REMOVAL_ENTRIES:
        node = {"id": 2, "kind": "removal", "name": name, "pos": [1, 0], "removals": removals}
        entry = {k: v for k, v in base.items() if k != "sidecar"}
        entry["id"] = f"synthetic/node-removal-{key}__{UNIFORM_BASE}__lossless-l"
        entry["group"] = "node-removal"
        if env:
            entry["env"] = {"YELLOWMOON_TEST_REMOVAL": env}
        entry["settings"] = {"nodes": {"items": [node], "links": links}}
        out.append(entry)
    return out


# The golden entry with a Reference Grade container (AG-04, docs/35 section 3.1): the same ARW file as the entry of ``UNIFORM_BASE``
# under settings that add one container after Main at Strength 70, with an inner graph of two correctors (an exposure and warmth
# trim, then a darkening trim under a Radial row). A new entry, so no existing hash moves; `expected.json` pins its picture from
# the pipeline version that has the kind (0.18.0).
def agent_grade_entries(entries: list[dict]) -> list[dict]:
    """The golden entry with a Reference Grade container: a copy of the entry of ``UNIFORM_BASE`` with settings that add the
    container after Main. No sidecar (a node moves the picture from the scene's truth on purpose)."""
    base = next(e for e in entries if e["id"] == f"synthetic/{UNIFORM_BASE}__lossless-l")
    pic = lambda a, b: {"from": {"node": a, "port": "picture"}, "to": {"node": b, "port": "picture"}}
    inner = [
        {"id": "input"},
        {"id": 1, "kind": "corrector", "name": "Warm", "pos": [1, 0], "trim": {"exposure_ev": 0.4, "temperature": 600}},
        {"id": 2, "kind": "corrector", "name": "Edge", "pos": [2, 0], "trim": {"exposure_ev": -0.8},
         "masks": {"invert": True, "items": [
             {"kind": "radial", "mode": "add", "invert": False, "enabled": True, "opacity": 1,
              "center": [0.5, 0.5], "radii": [0.4, 0.35], "angle_deg": 0, "feather": 0.4}]}},
        {"id": "output"},
    ]
    node = {
        "id": 2,
        "kind": "agent_grade",
        "name": "Matched",
        "pos": [1, 0],
        "strength": 0.7,
        "summary": "Warmer, with the edges pulled down.",
        "graph": {"items": inner, "links": [pic("input", 1), pic(1, 2), pic(2, "output")]},
    }
    links = [pic("input", 1), pic(1, 2), pic(2, "output")]
    entry = {k: v for k, v in base.items() if k != "sidecar"}
    entry["id"] = f"synthetic/node-agent-grade__{UNIFORM_BASE}__lossless-l"
    entry["group"] = "node-agent-grade"
    entry["settings"] = {"nodes": {"items": [node], "links": links}}
    return [entry]
