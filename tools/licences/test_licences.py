"""Tests of the THIRD-PARTY generator and the bundle check (stdlib only:
``python3 -I -m unittest discover -s tools/licences``).

Nothing here runs cargo-about, npm or cargo: the functions under test take the JSON those tools print, and the real
run is the CI job ``licences`` (``python3 tools/licences/generate.py``).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


generate = load("generate")
check_bundle = load("check_bundle")

MIT = "Copyright (c) 2020 Someone\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"
BSD3 = (
    "Copyright (c) 2016 Dropbox, Inc.\nAll rights reserved.\n\nRedistribution and use in source and binary forms,"
    "\nRedistributions in binary form must reproduce the above copyright notice, this list of conditions\n"
)
APACHE = "                                 Apache License\n                           Version 2.0, January 2004\n"
BSD_NOTICE = (
    "Copyright 2015 Colour Developers\nRedistributions in binary form must reproduce the above copyright notice\n"
    "Neither the name of the copyright holder nor the names of its contributors\n"
    "THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS \"AS IS\"\n"
    "Copyright (c) 2026 Tim Mikeladze\n"
    "The above copyright notice and this permission notice shall be included in all\n"
    "Copyright (c) Meta Platforms, Inc. and affiliates. https://github.com/facebookresearch/sam2\n"
    "Depth Anything V2-Small by Lihe Yang et al. https://github.com/DepthAnything/Depth-Anything-V2\n"
    "EoMT small by the Mobile Perception Systems Lab at TU/e https://github.com/tue-mps/eomt, DINOv2 https://github.com/facebookresearch/dinov2\n"
    "MoGe-2 ViT-S normal, Copyright (c) Microsoft Corporation https://github.com/microsoft/MoGe\n"
    "Big-LaMa, Copyright 2021 Samsung Research https://github.com/advimman/lama\n"
    "Copyright 2021 The MediaPipe Authors https://github.com/google-ai-edge/mediapipe\n"
    "spektrafilm by Andrea Volpato https://github.com/andreavolpato/spektrafilm data/film/spektrafilm/LICENSE\n"
    "International Commission on Illumination (CIE) data/film/cie/LICENSE and a table computed from it data/film/upsampling/LICENSE\n"
)
OFL = "Copyright 2022 The Figtree Project Authors\n\nSIL OPEN FONT LICENSE Version 1.1 - 26 February 2007\n"


def crate(name: str, version: str = "1.0.0", source: str | None = "registry+https://github.com/rust-lang/crates.io-index",
          repository: str | None = None) -> dict:
    return {"name": name, "version": version, "source": source, "repository": repository, "manifest_path": "/nowhere/Cargo.toml"}


def report(*entries: tuple[str, str, list[dict]]) -> dict:
    """What `cargo about generate --format json` prints: licences with the crates that use each text."""
    return {
        "licenses": [
            {"id": lid, "name": lid, "text": text, "used_by": [{"crate": c, "path": None} for c in crates]}
            for lid, text, crates in entries
        ],
        "crates": [],
    }


class Rust(unittest.TestCase):
    def test_the_same_text_from_two_reports_is_one_group_with_the_union_of_crates(self):
        app = report(("MIT", MIT, [crate("serde"), crate("anyhow")]))
        cli = report(("MIT", MIT, [crate("serde"), crate("clap", "4.6.7")]))
        groups = generate.collect_rust([app, cli])
        self.assertEqual(len(groups), 1)
        self.assertEqual([(p.name, p.version) for p in groups[0].packages], [("anyhow", "1.0.0"), ("clap", "4.6.7"), ("serde", "1.0.0")])

    def test_different_texts_of_one_licence_stay_apart_and_trailing_blanks_do_not_matter(self):
        a = report(("MIT", MIT, [crate("a")]), ("MIT", MIT.replace("Someone", "Else"), [crate("b")]))
        b = report(("MIT", MIT.replace("\n", "  \r\n") + "\n\n", [crate("c")]))
        groups = generate.collect_rust([a, b])
        self.assertEqual(sorted(len(g.packages) for g in groups), [1, 2])

    def test_our_own_crates_are_not_listed(self):
        groups = generate.collect_rust([report(("Apache-2.0", APACHE, [crate("ym-core", source=None), crate("rayon")]))])
        self.assertEqual([p.name for g in groups for p in g.packages], ["rayon"])

    def test_notice_files_of_the_crates_are_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "with").mkdir()
            (root / "with" / "Cargo.toml").write_text("")
            (root / "with" / "NOTICE").write_text("Attribution line\n")
            (root / "without").mkdir()
            (root / "without" / "Cargo.toml").write_text("")
            rep = {
                "licenses": [],
                "crates": [
                    {"package": {"name": "with", "version": "1.0.0", "source": "registry+x", "manifest_path": str(root / "with" / "Cargo.toml")}},
                    {"package": {"name": "without", "version": "1.0.0", "source": "registry+x", "manifest_path": str(root / "without" / "Cargo.toml")}},
                ],
            }
            notices = generate.collect_notices([rep])
        self.assertEqual(notices, {("with", "1.0.0"): "Attribution line"})


class Npm(unittest.TestCase):
    def test_every_licence_file_of_the_package_is_read_and_the_spdx_tag_file_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "node_modules" / "@scope" / "api"
            pkg.mkdir(parents=True)
            (pkg / "LICENSE_MIT").write_text(MIT)
            (pkg / "LICENSE_APACHE-2.0").write_text(APACHE)
            (pkg / "LICENSE.spdx").write_text("SPDX-License-Identifier: MIT OR Apache-2.0\n")
            (pkg / "README.md").write_text("not a licence")
            checker = {"@scope/api@2.1.0": {"licenses": "Apache-2.0 OR MIT", "repository": "https://github.com/x/y", "path": str(pkg)}}
            packages = generate.collect_npm(checker)
        self.assertEqual(len(packages), 1)
        self.assertEqual((packages[0].name, packages[0].version, packages[0].licenses), ("@scope/api", "2.1.0", "Apache-2.0 OR MIT"))
        self.assertEqual(sorted(packages[0].texts), sorted([generate.normalize(APACHE), generate.normalize(MIT)]))

    def test_a_tauri_plugin_without_licence_files_gets_the_texts_of_its_rust_crate(self):
        rust = generate.collect_rust([report(("MIT", MIT, [crate("tauri-plugin-dialog", "2.8.0")]), ("Apache-2.0", APACHE, [crate("tauri-plugin-dialog", "2.8.0"), crate("other")]), ("ISC", "ISC text", [crate("unrelated")]))])
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "plugin-dialog"
            pkg.mkdir()
            (pkg / "LICENSE.spdx").write_text("SPDX-License-Identifier: MIT\n")
            checker = {"@tauri-apps/plugin-dialog@2.8.2": {"licenses": "MIT OR Apache-2.0", "path": str(pkg)}}
            packages = generate.collect_npm(checker, rust)
        self.assertEqual(sorted(packages[0].texts), sorted([generate.normalize(APACHE), generate.normalize(MIT)]))
        self.assertIn("tauri-plugin-dialog", packages[0].note)

    def test_the_counterpart_rule_is_narrow(self):
        self.assertEqual(generate.rust_counterpart("@tauri-apps/plugin-updater"), "tauri-plugin-updater")
        self.assertIsNone(generate.rust_counterpart("react"))
        self.assertIsNone(generate.rust_counterpart("@tauri-apps/api"))

    def test_a_package_that_ships_no_licence_file_gets_its_saved_text_and_a_note_that_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            checker = {"react-remove-scroll-bar@2.3.8": {"licenses": "MIT", "path": tmp}}
            packages = generate.collect_npm(checker)
        self.assertEqual(len(packages[0].texts), 1)
        self.assertIn("Permission is hereby granted", packages[0].texts[0])
        self.assertIn("Anton Korzunov", packages[0].texts[0])
        self.assertIn("carries no LICENSE file", packages[0].note)

    def test_the_saved_texts_are_the_only_ones_and_each_names_a_file_that_exists(self):
        for name in generate.HAND_ADDED_TEXTS:
            self.assertTrue((generate.TEXTS_DIR / f"{name}.LICENSE").is_file(), name)
        self.assertEqual(sorted(p.name for p in generate.TEXTS_DIR.iterdir()), sorted(f"{n}.LICENSE" for n in generate.HAND_ADDED_TEXTS))
        self.assertIsNone(generate.hand_added_text("react"))

    def test_a_package_without_a_licence_file_is_an_error_not_a_silent_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            checker = {"bare@1.0.0": {"licenses": "MIT", "path": tmp}}
            with self.assertRaisesRegex(generate.GenerateError, "bare@1.0.0"):
                generate.collect_npm(checker)


class BuildToolOutput(unittest.TestCase):
    def test_tailwind_is_listed_with_its_licence_and_a_note_about_why(self):
        packages = generate.collect_build_tool_output()
        self.assertEqual([p.name for p in packages], ["tailwindcss"])
        self.assertIn("Tailwind Labs", packages[0].texts[0])
        self.assertIn("Permission is hereby granted", packages[0].texts[0])
        self.assertIn("stylesheet", packages[0].note)
        self.assertEqual(packages[0].licenses, "MIT")

    def test_a_missing_package_is_an_error_not_a_silent_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(generate.GenerateError, "tailwindcss is not installed"):
                generate.collect_build_tool_output(Path(tmp))

    def test_a_package_without_a_licence_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "tailwindcss"
            folder.mkdir()
            (folder / "package.json").write_text(json.dumps({"version": "4.0.0", "license": "MIT"}))
            with self.assertRaisesRegex(generate.GenerateError, "no LICENSE file"):
                generate.collect_build_tool_output(Path(tmp))


class Rendering(unittest.TestCase):
    def sample(self) -> str:
        rust = generate.collect_rust(
            [report(("MIT", MIT, [crate("serde", repository="https://github.com/serde-rs/serde")]), ("BSD-3-Clause", BSD3, [crate("brotli", "9.0.0")]))]
        )
        npm = [generate.NpmPackage("react", "19.3.0", "MIT", "https://github.com/facebook/react", [MIT.strip()])]
        return generate.render(rust, npm, [generate.Font("Figtree", ["figtree-latin-wght-normal.woff2"], OFL.strip())], {}, "cargo-about 0.9.2")

    def test_the_document_names_every_package_and_carries_every_text(self):
        text = self.sample()
        for needle in ("## Rust crates", "## JavaScript packages", "## Fonts", "serde 1.0.0", "brotli 9.0.0", "react 19.3.0",
                       "https://github.com/serde-rs/serde", "Redistributions in binary form must reproduce", "SIL OPEN FONT LICENSE Version 1.1",
                       "Permission is hereby granted", "cargo-about 0.9.2"):
            self.assertIn(needle, text)

    def test_the_output_is_deterministic(self):
        self.assertEqual(self.sample(), self.sample())

    def test_a_text_with_backticks_does_not_close_its_fence(self):
        rust = generate.collect_rust([report(("MIT", MIT + "\n````\nodd\n", [crate("a")]))])
        text = generate.render(rust, [], [], {}, "cargo-about test")
        self.assertIn("`````", text)

    def test_notices_are_listed_under_their_crate(self):
        rust = generate.collect_rust([report(("Apache-2.0", APACHE, [crate("a")]))])
        text = generate.render(rust, [], [], {("a", "1.0.0"): "Attribution line"}, "cargo-about test")
        self.assertIn("Attribution line", text)


class Verification(unittest.TestCase):
    def good(self) -> str:
        rust_entries = [("MIT", MIT.replace("Someone", f"Person {i}"), [crate(f"crate{i}")]) for i in range(300)]
        rust_entries += [("MIT", MIT, [crate(n) for n in ("serde", "tauri", "wgpu", "jpeg-encoder")]), ("BSD-3-Clause", BSD3, [crate("brotli")])]
        rust = generate.collect_rust([report(*rust_entries)])
        npm = [generate.NpmPackage(n, "1.0.0", "MIT", None, [MIT.strip()]) for n in ("react", "react-dom", "scheduler", "@tauri-apps/api", "a", "b")]
        return generate.render(rust, npm, [generate.Font("Figtree", ["f.woff2"], OFL.strip())], {}, "cargo-about test")

    def test_a_complete_document_passes(self):
        self.assertEqual(generate.verify(self.good()), [])

    def test_the_stub_file_starts_with_the_marker_verify_looks_for(self):
        self.assertTrue((HERE / "THIRD-PARTY.stub.md").read_text().startswith(generate.STUB_MARKER))

    def test_the_development_stub_is_refused(self):
        self.assertTrue(generate.verify(generate.STUB))
        self.assertTrue(any("stub" in p for p in generate.verify(generate.STUB)))

    def test_an_empty_or_short_document_is_refused(self):
        self.assertTrue(generate.verify(""))
        self.assertTrue(generate.verify("# Third-party licences\n"))

    def test_each_missing_part_is_named(self):
        full = self.good()
        for needle, expect in (("serde 1.0.0", "serde"), ("react 1.0.0", "react"), ("SIL OPEN FONT LICENSE", "OFL")):
            problems = generate.verify(full.replace(needle, "x"))
            self.assertTrue(any(expect in p for p in problems), (needle, problems))


class Config(unittest.TestCase):
    def test_cargo_about_accepts_what_cargo_deny_allows(self):
        about = tomllib.loads((HERE / "about.toml").read_text())
        deny = tomllib.loads((REPO / "deny.toml").read_text())
        self.assertEqual(sorted(about["accepted"]), sorted(deny["licenses"]["allow"]))

    def test_only_the_macos_targets_are_scanned(self):
        about = tomllib.loads((HERE / "about.toml").read_text())
        self.assertEqual(sorted(about["targets"]), ["aarch64-apple-darwin", "x86_64-apple-darwin"])


SAM2_WEIGHTS = "sam2.1_hiera_small.f16.safetensors"
DEPTH_WEIGHTS = "depth_anything_v2_vits.f16.safetensors"
EOMT_WEIGHTS = "eomt_coco_panoptic_small.f16.safetensors"
NORMAL_WEIGHTS = "moge_2_vits_normal.f16.safetensors"
INPAINT_WEIGHTS = "big_lama.f16.safetensors"
MEDIAPIPE_FILES = ("blaze_face_full_range.f16.safetensors", "face_mesh_v2.f16.safetensors", "selfie_multiclass_256.f32.safetensors")
#: A depth folder whose weights are fetched and match their pin (for the tests that are about SAM's weights).
DEPTH_READY = {"depth_sums": f"{hashlib.sha256(b'depth').hexdigest()}  {DEPTH_WEIGHTS}\n", "depth_weights": b"depth"}


class Bundle(unittest.TestCase):
    def tree(
        self,
        root: Path,
        *,
        resources: dict | None = None,
        notice: str | None = None,
        ofl: bool = True,
        sums: str | None = None,
        weights: bytes | None = None,
        card: str | None = "Apache-2.0, https://github.com/facebookresearch/sam2\n",
        ignore: str | None = "*.safetensors\n",
        film: bool = True,
        depth_sums: str | None = None,
        depth_weights: bytes | None = None,
        depth_card: str | None = "Apache-2.0, https://github.com/DepthAnything/Depth-Anything-V2\n",
        depth_ignore: str | None = "*.safetensors\n",
        mediapipe_card: str | None = "Apache-2.0, https://storage.googleapis.com/mediapipe-models/\n",
        mediapipe_ignore: str | None = "*.safetensors\n",
        mediapipe_sums: str | None = None,
        mediapipe_files: dict[str, bytes] | None = None,
        eomt_card: str | None = "MIT; DINOv2, Apache-2.0, https://github.com/facebookresearch/dinov2; https://github.com/tue-mps/eomt\n",
        eomt_ignore: str | None = "*.safetensors\n",
        eomt_sums: str | None = None,
        eomt_weights: bytes | None = None,
        normal_card: str | None = "MIT; DINOv2, Apache-2.0, https://github.com/facebookresearch/dinov2; https://github.com/microsoft/MoGe\n",
        normal_ignore: str | None = "*.safetensors\n",
        normal_sums: str | None = None,
        normal_weights: bytes | None = None,
        inpaint_card: str | None = "Apache-2.0, https://github.com/advimman/lama\n",
        inpaint_ignore: str | None = "*.safetensors\n",
        inpaint_sums: str | None = None,
        inpaint_weights: bytes | None = None,
    ) -> None:
        (root / "src-tauri").mkdir(parents=True, exist_ok=True)
        resources = (
            {
                "../NOTICE": "NOTICE",
                "../LICENSE": "LICENSE",
                "../THIRD-PARTY.md": "THIRD-PARTY.md",
                "../data/models": "data/models",
                "../data/film": "data/film",
            }
            if resources is None
            else resources
        )
        (root / "src-tauri" / "tauri.conf.json").write_text(json.dumps({"bundle": {"resources": resources}}))
        (root / "NOTICE").write_text(notice if notice is not None else BSD_NOTICE)
        (root / "LICENSE").write_text("Apache License")
        folder = root / "data" / "models" / "sam2"
        folder.mkdir(parents=True, exist_ok=True)
        if card is not None:
            (folder / "MODEL_CARD.md").write_text(card)
        if ignore is not None:
            (folder / ".gitignore").write_text(ignore)
        if sums is None:
            sums = f"TBD-after-first-run  {SAM2_WEIGHTS}\n"
        if sums:
            (folder / "SHA256SUMS").write_text(sums)
        if weights is not None:
            (folder / SAM2_WEIGHTS).write_bytes(weights)
        depth = root / "data" / "models" / "depth"
        depth.mkdir(parents=True, exist_ok=True)
        if depth_card is not None:
            (depth / "MODEL_CARD.md").write_text(depth_card)
        if depth_ignore is not None:
            (depth / ".gitignore").write_text(depth_ignore)
        if depth_sums is None:
            depth_sums = f"TBD-after-first-run  {DEPTH_WEIGHTS}\n"
        if depth_sums:
            (depth / "SHA256SUMS").write_text(depth_sums)
        if depth_weights is not None:
            (depth / DEPTH_WEIGHTS).write_bytes(depth_weights)
        eomt = root / "data" / "models" / "eomt"
        eomt.mkdir(parents=True, exist_ok=True)
        if eomt_card is not None:
            (eomt / "MODEL_CARD.md").write_text(eomt_card)
        if eomt_ignore is not None:
            (eomt / ".gitignore").write_text(eomt_ignore)
        if eomt_sums is None:
            eomt_sums = f"{hashlib.sha256(b'eomt').hexdigest()}  {EOMT_WEIGHTS}\n"
        if eomt_sums:
            (eomt / "SHA256SUMS").write_text(eomt_sums)
        if eomt_weights is not None:
            (eomt / EOMT_WEIGHTS).write_bytes(eomt_weights)
        normal = root / "data" / "models" / "normal"
        normal.mkdir(parents=True, exist_ok=True)
        if normal_card is not None:
            (normal / "MODEL_CARD.md").write_text(normal_card)
        if normal_ignore is not None:
            (normal / ".gitignore").write_text(normal_ignore)
        if normal_sums is None:
            normal_sums = f"{hashlib.sha256(b'normal').hexdigest()}  {NORMAL_WEIGHTS}\n"
        if normal_sums:
            (normal / "SHA256SUMS").write_text(normal_sums)
        if normal_weights is not None:
            (normal / NORMAL_WEIGHTS).write_bytes(normal_weights)
        inpaint = root / "data" / "models" / "inpaint"
        inpaint.mkdir(parents=True, exist_ok=True)
        if inpaint_card is not None:
            (inpaint / "MODEL_CARD.md").write_text(inpaint_card)
        if inpaint_ignore is not None:
            (inpaint / ".gitignore").write_text(inpaint_ignore)
        if inpaint_sums is None:
            inpaint_sums = f"{hashlib.sha256(b'inpaint').hexdigest()}  {INPAINT_WEIGHTS}\n"
        if inpaint_sums:
            (inpaint / "SHA256SUMS").write_text(inpaint_sums)
        if inpaint_weights is not None:
            (inpaint / INPAINT_WEIGHTS).write_bytes(inpaint_weights)
        mediapipe = root / "data" / "models" / "mediapipe"
        mediapipe.mkdir(parents=True, exist_ok=True)
        if mediapipe_card is not None:
            (mediapipe / "MODEL_CARD.md").write_text(mediapipe_card)
        if mediapipe_ignore is not None:
            (mediapipe / ".gitignore").write_text(mediapipe_ignore)
        if mediapipe_sums is None:
            mediapipe_sums = "".join(f"{hashlib.sha256(name.encode()).hexdigest()}  {name}\n" for name in MEDIAPIPE_FILES)
        if mediapipe_sums:
            (mediapipe / "SHA256SUMS").write_text(mediapipe_sums)
        for name, data in (mediapipe_files or {}).items():
            (mediapipe / name).write_bytes(data)
        if film:
            self.film_tree(root)

    def film_tree(self, root: Path) -> None:
        """The three film data folders as the update scripts and the generator leave them: LICENSE, ATTRIBUTION.md, data files, SHA256SUMS."""
        for folder, data in (("spektrafilm", "profiles/kodak_portra_400.json"), ("cie", "CIE_illum_D55.csv"), ("upsampling", "coeffs.f32"), ("oracle", "stage2.json")):
            base = root / ("crates/ym-film/tests/oracle" if folder == "oracle" else f"data/film/{folder}")
            (base / data).parent.mkdir(parents=True, exist_ok=True)
            (base / data).write_text("data " + data)
            (base / "LICENSE").write_text("Attribution-ShareAlike 4.0 International")
            (base / "ATTRIBUTION.md").write_text("by someone")
            lines = [f"{hashlib.sha256((base / name).read_bytes()).hexdigest()}  {name}\n" for name in (data, "LICENSE")]
            (base / "SHA256SUMS").write_text("".join(sorted(lines, key=lambda line: line.split()[1])))

    def test_a_complete_tree_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp))
            self.assertEqual(check_bundle.problems(Path(tmp)), [])

    def test_third_party_must_be_in_the_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), resources={"../NOTICE": "NOTICE", "../LICENSE": "LICENSE", "../data/models": "data/models"})
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("THIRD-PARTY.md" in p for p in problems), problems)

    def test_the_bsd_conditions_must_be_in_the_notice(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), notice="BSD 3-Clause, Copyright 2015 Colour Developers.\n")
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("Redistributions in binary form" in p for p in problems), problems)

    def test_the_glasscn_notice_must_be_in_the_notice(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), notice=BSD_NOTICE.replace("Tim Mikeladze", "Someone"))
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("Tim Mikeladze" in p for p in problems), problems)

    def test_meta_s_notice_and_the_link_must_be_in_the_notice(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), notice=BSD_NOTICE.replace("Meta Platforms, Inc. and affiliates", "Someone"))
            problems = check_bundle.problems(Path(tmp))
            self.assertTrue(any("Meta Platforms" in p for p in problems), problems)
            self.tree(Path(tmp), notice=BSD_NOTICE.replace("github.com/facebookresearch/sam2", "example.org"))
            problems = check_bundle.problems(Path(tmp))
            self.assertTrue(any("facebookresearch" in p for p in problems), problems)

    def test_the_models_folder_must_be_a_bundle_resource(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), resources={"../NOTICE": "NOTICE", "../LICENSE": "LICENSE", "../THIRD-PARTY.md": "THIRD-PARTY.md"})
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("data/models" in p and "SAM 2.1" in p for p in problems), problems)

    def test_the_model_card_the_ignore_file_and_the_sums_line_must_be_there(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), card=None, ignore=None, sums="")
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("MODEL_CARD.md" in p for p in problems), problems)
        self.assertTrue(any(".gitignore" in p for p in problems), problems)
        self.assertTrue(any("SHA256SUMS has no line" in p for p in problems), problems)

    def test_the_model_card_must_name_the_licence_and_the_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), card="A model.\n")
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("Apache-2.0" in p for p in problems), problems)
        self.assertTrue(any("facebookresearch" in p for p in problems), problems)

    def test_the_weights_must_not_be_committable(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), ignore="*.part\n")
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("safetensors" in p for p in problems), problems)

    def test_a_placeholder_pin_is_a_warning_without_the_flag_and_an_error_with_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp))
            self.assertEqual(check_bundle.problems(Path(tmp)), [])
            self.assertTrue(any("TBD-after-first-run" in w for w in check_bundle.warnings(Path(tmp))))
            problems = check_bundle.problems(Path(tmp), require_weights=True)
        self.assertTrue(any("not a SHA-256" in p for p in problems), problems)

    def test_the_fetched_weights_must_be_there_and_match_their_pin(self):
        data = b"weights"
        pin = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root, sums=f"{pin}  {SAM2_WEIGHTS}\n", **DEPTH_READY)
            self.assertEqual(check_bundle.warnings(root), [])
            missing = check_bundle.problems(root, require_weights=True)
            self.assertTrue(any("is missing" in p and "tools/fetch/sam2.sh" in p for p in missing), missing)
            self.tree(root, sums=f"{pin}  {SAM2_WEIGHTS}\n", weights=b"damaged", **DEPTH_READY)
            wrong = check_bundle.problems(root, require_weights=True)
            self.assertTrue(any("does not have the SHA-256" in p for p in wrong), wrong)
            self.tree(root, sums=f"{pin}  {SAM2_WEIGHTS}\n", weights=data, **DEPTH_READY)
            self.assertEqual(check_bundle.problems(root, require_weights=True), [])
            self.assertEqual(check_bundle.problems(root), [])

    def test_the_command_line_takes_the_flag_and_a_folder(self):
        data = b"weights"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root, sums=f"{hashlib.sha256(data).hexdigest()}  {SAM2_WEIGHTS}\n", weights=data, **DEPTH_READY)
            self.assertEqual(check_bundle.main([str(root)]), 0)
            self.assertEqual(check_bundle.main(["--require-weights", str(root)]), 0)
            (root / "data" / "models" / "sam2" / SAM2_WEIGHTS).unlink()
            self.assertEqual(check_bundle.main(["--require-weights", str(root)]), 1)
            self.assertEqual(check_bundle.main(["--nope", str(root)]), 2)

    def test_the_depth_notice_item_and_model_folder_are_checked_like_sams(self):
        for phrase in ("Depth Anything V2-Small", "Lihe Yang", "github.com/DepthAnything/Depth-Anything-V2"):
            with tempfile.TemporaryDirectory() as tmp:
                self.tree(Path(tmp), notice=BSD_NOTICE.replace(phrase, "x"))
                problems = check_bundle.problems(Path(tmp))
            self.assertTrue(any(phrase in p for p in problems), (phrase, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), depth_card=None, depth_ignore=None, depth_sums="")
            problems = check_bundle.problems(Path(tmp))
        for needle in ("data/models/depth/MODEL_CARD.md", "data/models/depth/.gitignore", "data/models/depth/SHA256SUMS has no line"):
            self.assertTrue(any(needle in p for p in problems), (needle, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), depth_card="A model.\n", depth_ignore="*.part\n")
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("depth/MODEL_CARD.md" in p and "Apache-2.0" in p for p in problems), problems)
        self.assertTrue(any("depth/MODEL_CARD.md" in p and "DepthAnything" in p for p in problems), problems)
        self.assertTrue(any("depth/.gitignore" in p for p in problems), problems)

    def test_the_depth_weights_are_required_unless_depth_pending(self):
        sam = b"sam"
        depth = b"depth"
        sam_sums = f"{hashlib.sha256(sam).hexdigest()}  {SAM2_WEIGHTS}\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # SAM fetched, the depth pin still the placeholder: required -> an error, --depth-pending -> fine, no flag -> a warning only.
            self.tree(root, sums=sam_sums, weights=sam)
            self.assertTrue(any("depth" in p and "not a SHA-256" in p for p in check_bundle.problems(root, require_weights=True)))
            self.assertEqual(check_bundle.problems(root, require_weights=True, depth_pending=True), [])
            self.assertEqual(check_bundle.problems(root), [])
            self.assertTrue(any("depth" in w and "TBD-after-first-run" in w for w in check_bundle.warnings(root)))
            self.assertEqual(check_bundle.main(["--require-weights", "--depth-pending", str(root)]), 0)
            self.assertEqual(check_bundle.main(["--require-weights", str(root)]), 1)
            self.assertEqual(check_bundle.main(["--depth-pending", str(root)]), 2)
            # A real pin: the file must be there and match.
            pin = f"{hashlib.sha256(depth).hexdigest()}  {DEPTH_WEIGHTS}\n"
            self.tree(root, sums=sam_sums, weights=sam, depth_sums=pin)
            missing = check_bundle.problems(root, require_weights=True)
            self.assertTrue(any("is missing" in p and "tools/fetch/depth.sh" in p for p in missing), missing)
            self.tree(root, sums=sam_sums, weights=sam, depth_sums=pin, depth_weights=b"damaged")
            self.assertTrue(any("does not have the SHA-256" in p and "depth" in p for p in check_bundle.problems(root, require_weights=True)))
            self.tree(root, sums=sam_sums, weights=sam, depth_sums=pin, depth_weights=depth)
            self.assertEqual(check_bundle.problems(root, require_weights=True), [])
            self.assertEqual(check_bundle.main(["--require-weights", str(root)]), 0)

    def test_the_mediapipe_notice_item_and_model_folder_are_checked(self):
        for phrase in ("MediaPipe Authors", "github.com/google-ai-edge/mediapipe"):
            with tempfile.TemporaryDirectory() as tmp:
                self.tree(Path(tmp), notice=BSD_NOTICE.replace(phrase, "x"))
                problems = check_bundle.problems(Path(tmp))
            self.assertTrue(any(phrase in p for p in problems), (phrase, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), mediapipe_card=None, mediapipe_ignore=None, mediapipe_sums="")
            problems = check_bundle.problems(Path(tmp))
        for needle in ("data/models/mediapipe/MODEL_CARD.md", "data/models/mediapipe/.gitignore"):
            self.assertTrue(any(needle in p for p in problems), (needle, problems))
        for name in MEDIAPIPE_FILES:
            self.assertTrue(any(f"data/models/mediapipe/SHA256SUMS has no line for {name}" in p for p in problems), (name, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), mediapipe_card="A model.\n", mediapipe_ignore="*.part\n")
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("mediapipe/MODEL_CARD.md" in p and "Apache-2.0" in p for p in problems), problems)
        self.assertTrue(any("mediapipe/MODEL_CARD.md" in p and "mediapipe-models" in p for p in problems), problems)
        self.assertTrue(any("mediapipe/.gitignore" in p for p in problems), problems)

    def test_the_mediapipe_files_are_required_only_with_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # The pins are real from the start; without the flag a missing file is no problem, with it each is an error.
            self.tree(root)
            self.assertEqual(check_bundle.problems(root), [])
            missing = check_bundle.problems(root, require_mediapipe=True)
            self.assertEqual(sum("is missing" in p and "tools/fetch/mediapipe.sh" in p for p in missing), 3, missing)
            self.assertEqual(check_bundle.main(["--require-mediapipe", str(root)]), 1)
            files = {name: name.encode() for name in MEDIAPIPE_FILES}
            self.tree(root, mediapipe_files={**files, MEDIAPIPE_FILES[1]: b"damaged"})
            wrong = check_bundle.problems(root, require_mediapipe=True)
            self.assertEqual(len(wrong), 1, wrong)
            self.assertIn("face_mesh_v2", wrong[0])
            self.tree(root, mediapipe_files=files)
            self.assertEqual(check_bundle.problems(root, require_mediapipe=True), [])
            self.assertEqual(check_bundle.main(["--require-mediapipe", str(root)]), 0)

    def test_the_eomt_notice_item_and_model_folder_are_checked(self):
        for phrase in ("Mobile Perception Systems Lab at TU/e", "github.com/tue-mps/eomt", "github.com/facebookresearch/dinov2"):
            with tempfile.TemporaryDirectory() as tmp:
                self.tree(Path(tmp), notice=BSD_NOTICE.replace(phrase, "x"))
                problems = check_bundle.problems(Path(tmp))
            self.assertTrue(any(phrase in p for p in problems), (phrase, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), eomt_card=None, eomt_ignore=None, eomt_sums="")
            problems = check_bundle.problems(Path(tmp))
        for needle in ("data/models/eomt/MODEL_CARD.md", "data/models/eomt/.gitignore", f"data/models/eomt/SHA256SUMS has no line for {EOMT_WEIGHTS}"):
            self.assertTrue(any(needle in p for p in problems), (needle, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), eomt_card="A model.\n", eomt_ignore="*.part\n")
            problems = check_bundle.problems(Path(tmp))
        for needle in ("Apache-2.0", "github.com/tue-mps/eomt", "MIT", "github.com/facebookresearch/dinov2"):
            self.assertTrue(any("eomt/MODEL_CARD.md" in p and needle in p for p in problems), (needle, problems))
        self.assertTrue(any("eomt/.gitignore" in p for p in problems), problems)

    def test_the_eomt_weights_are_required_only_with_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            self.assertEqual(check_bundle.problems(root), [])
            missing = check_bundle.problems(root, require_eomt=True)
            self.assertEqual(sum("is missing" in p and "tools/fetch/eomt.sh" in p for p in missing), 1, missing)
            self.assertEqual(check_bundle.main(["--require-eomt", str(root)]), 1)
            self.tree(root, eomt_weights=b"damaged")
            wrong = check_bundle.problems(root, require_eomt=True)
            self.assertEqual(len(wrong), 1, wrong)
            self.assertIn("does not have the SHA-256", wrong[0])
            self.tree(root, eomt_weights=b"eomt")
            self.assertEqual(check_bundle.problems(root, require_eomt=True), [])
            self.assertEqual(check_bundle.main(["--require-eomt", str(root)]), 0)

    def test_the_normal_notice_item_and_model_folder_are_checked(self):
        for phrase in ("Microsoft Corporation", "github.com/microsoft/MoGe"):
            with tempfile.TemporaryDirectory() as tmp:
                self.tree(Path(tmp), notice=BSD_NOTICE.replace(phrase, "x"))
                problems = check_bundle.problems(Path(tmp))
            self.assertTrue(any(phrase in p for p in problems), (phrase, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), normal_card=None, normal_ignore=None, normal_sums="")
            problems = check_bundle.problems(Path(tmp))
        for needle in ("data/models/normal/MODEL_CARD.md", "data/models/normal/.gitignore", f"data/models/normal/SHA256SUMS has no line for {NORMAL_WEIGHTS}"):
            self.assertTrue(any(needle in p for p in problems), (needle, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), normal_card="A model.\n", normal_ignore="*.part\n")
            problems = check_bundle.problems(Path(tmp))
        for needle in ("Apache-2.0", "github.com/microsoft/MoGe", "MIT", "github.com/facebookresearch/dinov2"):
            self.assertTrue(any("normal/MODEL_CARD.md" in p and needle in p for p in problems), (needle, problems))
        self.assertTrue(any("normal/.gitignore" in p for p in problems), problems)

    def test_the_normal_weights_are_required_only_with_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            self.assertEqual(check_bundle.problems(root), [])
            missing = check_bundle.problems(root, require_normal=True)
            self.assertEqual(sum("is missing" in p and "tools/fetch/normal.sh" in p for p in missing), 1, missing)
            self.assertEqual(check_bundle.main(["--require-normal", str(root)]), 1)
            self.tree(root, normal_weights=b"damaged")
            wrong = check_bundle.problems(root, require_normal=True)
            self.assertEqual(len(wrong), 1, wrong)
            self.assertIn("does not have the SHA-256", wrong[0])
            self.tree(root, normal_weights=b"normal")
            self.assertEqual(check_bundle.problems(root, require_normal=True), [])
            self.assertEqual(check_bundle.main(["--require-normal", str(root)]), 0)

    def test_the_inpaint_notice_item_and_model_folder_are_checked(self):
        for phrase in ("Samsung Research", "github.com/advimman/lama"):
            with tempfile.TemporaryDirectory() as tmp:
                self.tree(Path(tmp), notice=BSD_NOTICE.replace(phrase, "x"))
                problems = check_bundle.problems(Path(tmp))
            self.assertTrue(any(phrase in p for p in problems), (phrase, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), inpaint_card=None, inpaint_ignore=None, inpaint_sums="")
            problems = check_bundle.problems(Path(tmp))
        for needle in ("data/models/inpaint/MODEL_CARD.md", "data/models/inpaint/.gitignore", f"data/models/inpaint/SHA256SUMS has no line for {INPAINT_WEIGHTS}"):
            self.assertTrue(any(needle in p for p in problems), (needle, problems))
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), inpaint_card="A model.\n", inpaint_ignore="*.part\n")
            problems = check_bundle.problems(Path(tmp))
        for needle in ("Apache-2.0", "github.com/advimman/lama"):
            self.assertTrue(any("inpaint/MODEL_CARD.md" in p and needle in p for p in problems), (needle, problems))
        self.assertTrue(any("inpaint/.gitignore" in p for p in problems), problems)

    def test_the_inpaint_weights_are_required_only_with_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            self.assertEqual(check_bundle.problems(root), [])
            missing = check_bundle.problems(root, require_inpaint=True)
            self.assertEqual(sum("is missing" in p and "tools/fetch/inpaint.sh" in p for p in missing), 1, missing)
            self.assertEqual(check_bundle.main(["--require-inpaint", str(root)]), 1)
            self.tree(root, inpaint_weights=b"damaged")
            wrong = check_bundle.problems(root, require_inpaint=True)
            self.assertEqual(len(wrong), 1, wrong)
            self.assertIn("does not have the SHA-256", wrong[0])
            self.tree(root, inpaint_weights=b"inpaint")
            self.assertEqual(check_bundle.problems(root, require_inpaint=True), [])
            self.assertEqual(check_bundle.main(["--require-inpaint", str(root)]), 0)

    def test_the_film_notice_items_must_be_in_the_notice(self):
        for phrase in ("Andrea Volpato", "github.com/andreavolpato/spektrafilm", "data/film/spektrafilm/LICENSE"):
            with tempfile.TemporaryDirectory() as tmp:
                self.tree(Path(tmp), notice=BSD_NOTICE.replace(phrase, "x"))
                problems = check_bundle.problems(Path(tmp))
            self.assertTrue(any(phrase in p for p in problems), (phrase, problems))
        for phrase in ("International Commission on Illumination", "data/film/cie/LICENSE", "and a table computed from it", "data/film/upsampling/LICENSE"):
            with tempfile.TemporaryDirectory() as tmp:
                self.tree(Path(tmp), notice=BSD_NOTICE.replace(phrase, "x"))
                problems = check_bundle.problems(Path(tmp))
            self.assertTrue(any(phrase in p for p in problems), (phrase, problems))

    def test_the_film_folder_must_be_a_bundle_resource(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(Path(tmp), resources={"../NOTICE": "NOTICE", "../LICENSE": "LICENSE", "../THIRD-PARTY.md": "THIRD-PARTY.md", "../data/models": "data/models"})
            problems = check_bundle.problems(Path(tmp))
        self.assertTrue(any("data/film" in p for p in problems), problems)

    def test_each_film_folder_needs_its_licence_attribution_and_sums(self):
        for folder in ("data/film/spektrafilm", "data/film/cie", "data/film/upsampling", "crates/ym-film/tests/oracle"):
            for name in ("LICENSE", "ATTRIBUTION.md", "SHA256SUMS"):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    self.tree(root)
                    (root / folder / name).unlink()
                    problems = check_bundle.problems(root)
                self.assertTrue(any(f"{folder}/{name}" in p for p in problems), (folder, name, problems))

    def test_a_changed_oracle_fixture_must_match_its_sums_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            self.assertEqual(check_bundle.problems(root), [])
            (root / "crates" / "ym-film" / "tests" / "oracle" / "stage2.json").write_text("changed")
            problems = check_bundle.problems(root)
        self.assertTrue(any("oracle/stage2.json" in p and "does not match" in p for p in problems), problems)

    def test_a_film_file_must_have_a_matching_sums_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            (root / "data" / "film" / "cie" / "CIE_illum_D55.csv").write_text("changed")
            problems = check_bundle.problems(root)
        self.assertTrue(any("CIE_illum_D55.csv" in p and "does not match" in p for p in problems), problems)

    def test_a_changed_upsampling_table_must_match_its_sums_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            self.assertEqual(check_bundle.problems(root), [])
            (root / "data" / "film" / "upsampling" / "coeffs.f32").write_text("changed")
            problems = check_bundle.problems(root)
        self.assertTrue(any("upsampling/coeffs.f32" in p and "does not match" in p for p in problems), problems)

    def test_the_licence_must_be_listed_in_the_sums(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            sums = root / "data" / "film" / "spektrafilm" / "SHA256SUMS"
            sums.write_text("".join(line for line in sums.read_text().splitlines(True) if " LICENSE" not in line))
            problems = check_bundle.problems(root)
        self.assertTrue(any("LICENSE" in p and "SHA256SUMS" in p for p in problems), problems)

    def test_a_file_the_sums_do_not_list_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            (root / "data" / "film" / "spektrafilm" / "profiles" / "extra.json").write_text("{}")
            problems = check_bundle.problems(root)
        self.assertTrue(any("profiles/extra.json" in p and "not listed" in p for p in problems), problems)

    def test_a_line_for_a_missing_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.tree(root)
            (root / "data" / "film" / "cie" / "CIE_illum_D55.csv").unlink()
            problems = check_bundle.problems(root)
        self.assertTrue(any("CIE_illum_D55.csv" in p and "missing" in p for p in problems), problems)

    def test_the_repository_itself_passes_without_the_weights(self):
        self.assertEqual(check_bundle.problems(REPO), [])


if __name__ == "__main__":
    unittest.main()
