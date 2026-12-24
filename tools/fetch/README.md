# tools/fetch

Scripts that download test data into `testdata/` (git-ignored) and check it against SHA-256 hashes. Raw files, training data and other large test data are never committed (`AGENTS.md`). The spec is `docs/13-testing.md` (section Test data) and `docs/test-photo-sources.md`; the plan for every gate's data is `docs/validation-data.md`.

| File | What |
|---|---|
| `samples.sh` | The CC0 Sony ARW corpus from RawDB and raw.pixls.us, into `testdata/arw/<model>/` |
| `dng-samples.sh` | 48 public CC0 DNGs (1,366 MB; RawDB, and the hdrmerge floating-point set), with the licence and what each covers recorded per file, SHA-256 pinned in `dng-samples.json`, into `testdata/dng/<maker>/` (`--list`, `--id`, `--max-mb`, `--force`; tests in `test_dng_samples.py`). Used by `crates/ym-raw/tests/dng_public.rs` and `tools/oracle/dng_compare.py` (`docs/38` section 22) |
| `dng-open.sh` | 7 openly licensed real DNG files (231.7 MB of a 400 MB budget; CC0 1.0, CC BY 4.0 and CC BY-SA: Tier 2 of `docs/test-photo-sources.md`, usable in CI with attribution, never shipped) for the edge cases of the DNG input (DN-15, `docs/38` section 36): a GoPro `.GPR` (refused), an Insta360, two Olympus, a Fujifilm X-Pro2 HDR merge (X-Trans, 32-bit float) and two Sony DNGs. `dng-open.json` holds per file the download address, size, SHA-256, the licence token and the licence **as the source states it** (`license_statement`), the author, the page and what the file covers; a CC BY or CC BY-SA entry without author and page is refused when the table is loaded. They go into `testdata/dng-open/<maker>/`. Options as `dng-samples.sh` (`--list`, `--id`, `--max-mb`, `--force`) and `--attribution` (the attribution table). The logic is `dng_open.py`, which reuses `dng_samples.py`; the two tables never share a folder (`dng_public.rs` reads every file of `testdata/dng`). Tests: `test_dng_open.py` (a folder read through `file://`, no network). The converter files of the same task are not fetched: CI makes them (`tools/dng-convert/ci-files.sh`) and never publishes them |
| `raf-samples.sh` | Public CC0 Fujifilm RAFs from raw.pixls.us, SHA-256 pinned in `raf-samples.json` with source and licence per file, into `testdata/raf/` (flat). The set `ci` (default): 7 files, 264 MB; `--set nightly`: 24 more, 1.4 GB; `--set all` (`--list`, `--id`, `--max-mb`, `--force`; tests in `test_raf_samples.py`). `raf_samples.py` reuses the downloading and checking of `dng_samples.py`. Used by the RAF tests (`docs/39` section 7) |
| `golden.sh` | The golden photo set: tier 1 (CC0) and tier 2 (free licence, with attribution) from the manifest; tier 3 is a local-only list |
| `manifest.json` | The body list, the source definitions, and (once refreshed) one entry per file with size, SHA-256 and licence |
| `ymfetch.py` | The implementation, Python 3.8+ standard library only. The two `.sh` files are thin wrappers that run it with `python3 -I` |
| `test_ymfetch.py` | Unit tests against a local HTTP server; no network. `python3 -I -m unittest discover -s tools/fetch -p 'test_*.py'` |
| `spectral.sh` | Not part of this tool: fetches the spectral inputs (rawtoaces-data, aces-dev) for the colour scripts |
| `synthetic.sh` | Not part of this tool: generates the synthetic golden set (physically based ARW scenes with ALEXA ground truth) into `testdata/synthetic/` — the CI-safe stand-in while the CC0 corpus is unreachable (`training/synth/`, `tools/golden synth`) |
| `cubepp.sh` | Not part of this tool: Cube++ (CC BY 4.0) for the illuminant estimator's M1-06 gate; needs zenodo.org, unreachable from the build environment |
| `sam2.sh`, `sam2.sha256`, `test_sam2.py` | Not part of this tool: the SAM 2.1 small weights (`sam2.1_hiera_small.f16.safetensors`, 77.1 MB, Apache-2.0, Meta's checkpoint converted by `training/sam2/export.py`) into `data/models/sam2/` for the build (`release.yml`, `build.yml`), and with `--fixtures` the oracle fixtures of N-17's SAM gate (`sam2-oracle-fixtures-1.tar.zst`, about 0.6 GB) into `testdata/sam2/oracle-1/`. Both are assets of the prerelease `models-sam2.1-small-1` of this repository (made by `.github/workflows/models.yml`, never the "latest" release) and are checked against SHA-256 pins: the weights against `data/models/sam2/SHA256SUMS`, the fixtures against `sam2.sha256`; while a pin is the placeholder `TBD-after-first-run` the script stops with exit code 3. `--verify` checks the files on disk, `--accept-new` prints the hashes of a release's assets. The app and `ym` never download anything. Tests: `test_sam2.py` (a folder read through `file://`, no network) |
| `depth.sh`, `depth.sha256`, `test_depth.py` | Not part of this tool: the Depth Anything V2-Small weights (`depth_anything_v2_vits.f16.safetensors`, about 50 MB, Apache-2.0, the upstream checkpoint converted by `training/depth/export.py`) into `data/models/depth/` for the build (`release.yml`, `build.yml`), and with `--fixtures` the oracle fixtures of the D-03 gate (`depth-oracle-fixtures-1.tar.zst`) into `testdata/depth/oracle-1/`. Both are assets of the prerelease `models-depth-anything-v2-small-1` (made by the `depth` job of `.github/workflows/models.yml`, never the "latest" release), checked against SHA-256 pins (`data/models/depth/SHA256SUMS`, `depth.sha256`), with the same modes and exit codes as `sam2.sh`. The app and `ym` never download anything. Tests: `test_depth.py` |
| `multi-illumination.sh` | Not part of this tool: the test split of the MIT Multi-Illumination dataset (30 scenes x 25 flashes, JPEG mip 2, 215 MB, CC BY on the dataset page, CC BY-NC-SA in the paper's DSpace record, `docs/validation-data.md`) into `testdata/multi-illumination/` for the Relight bench (RL-02, `crates/ym-core/examples/relight_bench.rs`), checked against a SHA-256 pin; `--verify` checks the archive on disk. Evaluation only, never committed. No test file (it has one pin and no table). |
| `eomt.sh`, `test_eomt.py` | Not part of this tool: the EoMT small weights (`eomt_coco_panoptic_small.f16.safetensors`, 47,978,758 bytes, MIT on DINOv2's Apache-2.0 backbone, the authors' checkpoint converted by `training/eomt/export.py`) into `data/models/eomt/` for the build and the tests. An asset of the prerelease `models-eomt-small-1` (made by the `eomt` job of `.github/workflows/models.yml`, never the "latest" release; **not published yet**, so the script says "could not download" until the owner dispatches the job), checked against the SHA-256 pin in `data/models/eomt/SHA256SUMS` (already the hash of the file `export.py` makes, byte-identical on every run), with modes `--verify` and the exit codes of `sam2.sh`. There is no fixture asset: the parity fixture is small and committed (`crates/ym-ml/tests/data/eomt/`). |
| `normal.sh`, `normal.sha256`, `test_normal.py` | Not part of this tool: the MoGe-2 ViT-S normal weights (`moge_2_vits_normal.f16.safetensors`, 70,248,348 bytes, MIT on DINOv2's Apache-2.0 modules, the authors' checkpoint converted by `training/normal/export.py`) into `data/models/normal/` for the build, and with `--fixtures` the oracle fixtures of RL-B2's gate (`normal-oracle-fixtures-1.tar.zst`, the authors' code on 20 public photos) into `testdata/normal/oracle-1/`. Both are assets of the prerelease `models-moge-2-vits-normal-1` (made by the `normal` job of `.github/workflows/models.yml`, never the "latest" release; **not published yet**, so the script says "could not download" until the job is dispatched), checked against SHA-256 pins (`data/models/normal/SHA256SUMS`, already the hash of the file `export.py` makes, byte-identical on every run; `normal.sha256` holds the placeholder `TBD-after-first-run` for the fixtures, floats whose hash is copied from the first run), with the modes and exit codes of `depth.sh`. The small parity fixture is committed (`crates/ym-ml/tests/data/normal/`). The app and `ym` never download anything. Tests: `test_normal.py` |
| `inpaint.sh`, `inpaint.sha256`, `test_inpaint.py` | Not part of this tool: the Big-LaMa weights (`big_lama.f16.safetensors`, 102,753,884 bytes, Apache-2.0, the generator of the authors' checkpoint `smartywu/big-lama` with every BatchNorm folded in, converted by `training/inpaint/export.py`) into `data/models/inpaint/`, and with `--fixtures` the oracle fixtures of OR-11's gate (`big-lama-oracle-fixtures-1.tar.zst`, the authors' code on 6 public photos with their activations) into `testdata/inpaint/oracle-1/`. Both are assets of the prerelease `models-big-lama-1` (made by the `inpaint` job of `.github/workflows/models.yml`, never the "latest" release), checked against SHA-256 pins (`data/models/inpaint/SHA256SUMS`, the hash of the file `export.py` makes, byte-identical on every run; `inpaint.sha256`, the fixtures' hash, floats copied from the release run), with the modes and exit codes of `normal.sh`. Never committed. The app and `ym` never download anything. Tests: `test_inpaint.py` |
| `mediapipe.sh`, `mediapipe-photos.tsv`, `test_mediapipe.py` | Not part of this tool: the MediaPipe face networks (`blaze_face_full_range.f16.safetensors`, `face_mesh_v2.f16.safetensors`, `selfie_multiclass_256.f32.safetensors`, about 20 MB, Apache-2.0, Google's TFLite files converted by `tools/mediapipe/convert.py`) into `data/models/mediapipe/` for the build (`release.yml`, `build.yml`) and the BlazeFace tests, from the prerelease `models-mediapipe-faces-1` (the `mediapipe` job of `.github/workflows/models.yml`, never the "latest" release), checked against `data/models/mediapipe/SHA256SUMS` (real hashes from the start: the conversion is deterministic). `--only NAME` takes one network, `--verify` checks the files on disk, and `--photos` / `--photos-only` fetch the test photos of `crates/ym-ml/tests/blazeface.rs` listed in `mediapipe-photos.tsv` (id, SHA-256, URL, licence) into `testdata/mediapipe/photos/`. The app and `ym` never download anything. Tests: `test_mediapipe.py` (a folder read through `file://`, no network) |
| `teeth-photos.sh`, `teeth-photos.tsv`, `test_teeth_photos.py` | Not part of this tool: the public portraits of `crates/ym-core/tests/teeth_real.rs` (S-17, `docs/27`): 20 CC0 or public-domain photos (StockSnap and Flickr, found with Openverse) listed with id, SHA-256, URL and licence and what the test expects, fetched into `testdata/teeth/photos/`; a download with another hash is kept as `<id>.jpg.rejected`, never as the photo. `--verify` checks the files on disk. The photos are never committed. Tests: `test_teeth_photos.py` (a file read through `file://`, no network) |
| `real-eval.sh`, `real_eval.py` | Not part of this tool, and a different tier: **local-eval**. Nine real Sony ARW files from three public GitHub repositories (`arw/` of drewnoakes/metadata-extractor-images, `raw/RAW_SONY_A300.ARW` of AcademySoftwareFoundation/OpenImageIO-images, `formats/raw/Sony/` of immich-app/test-assets), each source at a pinned commit and each file at a pinned git blob id, into `testdata/real/<source>/`, linked as `testdata/real/files/<Model>.ARW` where the local-only tests read them. **No licence is clear**: local evaluation only, never committed, never in CI (the script refuses to run there), never redistributed. The `.sh` is a thin wrapper; the logic and the table of pins are in `real_eval.py`. Tests: `test_real_eval.py` (two local fixture repositories, no network) |
| `white-scale-photos.sh`, `white_scale_photos.py`, `white-scale-photos.json`, `test_white_scale_photos.py` | Not part of this tool: the 32 Play Raw files (discuss.pixls.us, posts under CC BY-SA, CC0 or Public Domain; a file whose post is NonCommercial or states no licence is not in the table) whose white-balance presets the white scales of the stand-in bodies were fitted on (`docs/03`, *White scale of stand-in bodies*), into `testdata/white-scale/play-raw/`. The table pins name, body, size, SHA-256, download address (the address the post's attachment link leads to; its file name is the SHA-1 of the file), post, poster and licence of each. Each file's size and SHA-256 are checked before it is written; `--list` verifies what is on disk without the network; a file that differs is left alone unless `--force`. Evaluation only: never committed, shipped or redistributed. Tests: `test_white_scale_photos.py` (a folder read through `file://`, no network) |
| `removal-bench.sh` | Not part of this tool: the Object Removal fill bench (OR-02, `docs/37` section 9.1). `removal-bench.sh` downloads the Open Images V7 validation photos (CC BY 2.0) and instance masks (CC BY 4.0) named by the seed list in `tools/eval/removal/` into `testdata/removal-bench/`, every file pinned by SHA-256; `removal-bench.sh models` fetches the authors' code and weights of MI-GAN 512 and Big-LaMa for the bench (never committed or shipped). Evaluation only |
| `removal-fullres.sh`, `removal-fullres-raws.tsv` (in `tools/eval/removal/`) | Not part of this tool: the 24 public Sony raws of the Object Removal full-resolution bench (OR-02b, `docs/37` section 3.6), 20 to 61 MP, from raw.pixls.us (CC0 1.0 per file, read from the site's licence column), into `testdata/removal-fullres/raw/`, each checked against its SHA-256; `--verify` checks the files on disk. Evaluation only: never committed, shipped or cached in CI. |
| `demosaic-sets.sh`, `demosaic_sets.py`, `demosaic-sets.json` | Not part of this tool: the demosaic evaluation sets for the M1-12 PSNR (`docs/05`) and the demosaic gate (`docs/13`): Kodak (24 images, `testsets/Kodak24` of cszn/FFDNet) and McMaster (18 images, `testsets/McMaster` of JingyunLiang/SwinIR) into `testdata/demosaic/{kodak,mcmaster}`. Each file is downloaded from raw.githubusercontent.com at a pinned commit and its size and SHA-256 are checked against `demosaic-sets.json` before it is written; `--list` verifies what is on disk without the network; a file that differs is left alone unless `--force`. Evaluation and local fitting only (the fit harness of `docs/29` RC-05, `tools/fit/`, reads them): never committed, never shipped. Tests: `test_demosaic_sets.py` (a folder read through `file://`, no network) |

## Status

**The manifest ships with an empty file list.** `rawdb.dnglab.org`, `raw.pixls.us` and `discuss.pixls.us` were unreachable from the environment that wrote these scripts. From there:

```
$ curl -sS -I https://rawdb.dnglab.org/api/sets/Sony/ILCE-7RM4
curl: (56) CONNECT tunnel failed, response 403
```

So the scripts were tested against a local mock server (answers shaped like the layout in `docs/test-photo-sources.md`), not against the real hosts. Until the manifest is filled, `samples.sh` and `golden.sh` stop with exit code 3 and say so; with the network refused they exit 4:

```
$ tools/fetch/samples.sh --refresh --body ILCE-7RM4
RawDB ILCE-7RM4
error: cannot reach rawdb.dnglab.org: Tunnel connection failed: 403 Forbidden
  The network, or a proxy in front of it, refuses this host. ...
```

### First run on a machine with open internet

1. `tools/fetch/samples.sh --refresh --dry-run` shows what the RawDB API returns without writing anything. The raw answers are also saved under `testdata/.cache/api/`.
2. If it fails with "has no download URL", look at the saved answer and set `sources.rawdb.file_url_template` in `manifest.json` (placeholders `{root}`, `{path}`, `{make}`). The code assumes the answer lists `path`, `size`, `sha256` and `license` per file (`docs/test-photo-sources.md`) and takes the download URL from a `url`-like field, an absolute `/path`, or the template. **That layout and the URL rule are unverified against the live site.** `--refresh` asks for one byte of the first file before it writes the manifest, so a wrong URL rule is caught there.
3. `tools/fetch/samples.sh --refresh` writes the manifest. Review the diff and commit it. Refresh refuses to change the hash of a file that is already pinned unless you pass `--accept-changed`.
4. `tools/fetch/samples.sh --refresh --source pixls` lists raw.pixls.us files under `pending`. The directory listing does not state a licence and some old files are CC BY-NC-SA, so nothing in `pending` is ever downloaded by a plain run. Check each file's licence on the site, then `tools/fetch/samples.sh --promote pixls:ILCE-7RM4/<name> --license "CC0 1.0" --checked-by "<who, where>"`. That downloads the file once, pins its hash and records who checked.
5. `tools/fetch/samples.sh --coverage` prints the body x variant table (Markdown) for `docs/STATUS.md`. The variant columns are hints guessed from file names and API text, not authoritative; `ym info` is.

## Usage

```
tools/fetch/samples.sh                      download and verify the corpus listed in the manifest
tools/fetch/samples.sh --verify             check what is on disk (no network); exit 1 on any difference
tools/fetch/samples.sh --body ILCE-7RM4     one camera model (repeatable)
tools/fetch/samples.sh --per-body 2 --max-file-mb 80     a small subset, for quick runs
tools/fetch/samples.sh --dry-run            show the plan
tools/fetch/samples.sh --list               one line per entry (id, size, licence, tier, variant hint)
tools/fetch/samples.sh --coverage           body x variant table
tools/fetch/samples.sh --refresh [--source rawdb|pixls|all] [--group required|sibling|recent|legacy] [--body M]
tools/fetch/samples.sh --promote ID --license CC0-1.0 --checked-by "..."

tools/fetch/golden.sh                       tier 1 and tier 2 (writes testdata/golden/ATTRIBUTION.md)
tools/fetch/golden.sh --tier 1              CC0 only
tools/fetch/golden.sh --verify
tools/fetch/golden.sh --tier3               print the local-only evaluation list
tools/fetch/golden.sh --index-tier3         record size and SHA-256 of the tier 3 files you downloaded by hand
tools/fetch/golden.sh --candidates [MODEL...]     search the Play Raw forum for UNREVIEWED tier 2 candidates
tools/fetch/golden.sh --add-tier2 URL --body ILCE-1 --license "CC BY-SA 4.0" --author NAME --source-url POST_URL [--title T] [--name FILE]
```

Common options: `--manifest`, `--dest` (default `testdata/`, or `$YM_TESTDATA`), `--delay` (seconds between requests, default 1), `--timeout`, `--retries`, `--allow-empty`.

Exit codes: 0 ok, 1 verification or licence failure, 2 usage error, 3 the manifest is empty or no entry matches, 4 the network is unreachable or refused.

### In CI

```yaml
- uses: actions/cache@v4
  with: { path: testdata, key: testdata-${{ hashFiles('tools/fetch/manifest.json') }} }
- run: tools/fetch/samples.sh        # and tools/fetch/golden.sh for the golden job
```

A cache hit makes the run a hash check only. The manifest has no timestamp, so the cache key only changes when the file list changes.

## Layout of `testdata/`

```
testdata/arw/<model>/<name>.ARW             corpus and golden tier 1 (CC0)
testdata/golden/tier2/<model>/<name>.ARW    golden tier 2 (free licence, attribution in ATTRIBUTION.md)
testdata/golden/tier3/<provider>/...        copyrighted, put there by hand, local only
testdata/.cache/api/                        raw API answers saved by --refresh
testdata/sources/                           spectral.sh checkouts
testdata/raf/<name>.RAF                     Fujifilm RAFs (raf-samples.sh)
testdata/real/files/<Model>.ARW                local-eval tier: links to the pinned files below (real-eval.sh); other files you put there are never touched
testdata/real/<source>/<path>               the pinned files at their path in the repository, one folder per source (metadata-extractor-images,
                                            OpenImageIO-images, immich-test-assets; 215 MB together) and a PINNED.txt with repository, commit and licence note
testdata/white-scale/play-raw/<name>.ARW    the Play Raw files behind the white scales (white-scale-photos.sh; 32 files, 800 MB)
```

`<name>` is the file's path inside the model's folder on the server with `/` replaced by `__`, other characters outside `A-Za-z0-9._+()-` replaced by `_`. This keeps names flat and unique, and means a manifest can never write outside `testdata/`.

## Manifest

```
schema_version  1
policy          the accepted licences (mirrors the constants in ymfetch.py, which enforces them)
sources         rawdb, pixls, playraw: base URLs, the hosts downloads and redirects may use, notes
bodies          model (RawDB/EXIF string, e.g. ILCE-7RM4), name, model_id (docs/03, null if unknown), group, note
files           one entry per downloadable file (below)
pending         raw.pixls.us candidates whose licence has not been checked
excluded        files seen by --refresh and rejected, with the reason (audit trail)
golden          tier1_bodies: bodies whose corpus files are also tagged golden; tier3: the local-only list
```

A `files` entry: `id` (`rawdb:ILCE-1/<name>`), `source`, `body`, `name`, `source_path`, `url`, `size`, `sha256`, `license` (SPDX-style), `license_source` (`rawdb-api`, `manual`, `forum-post`), `tier` (1 or 2), `sets` (`corpus`, `golden`), `variant_hint`, and for tier 2 an `attribution` object (`author`, `source_url`, `title`). The bodies are the 19 required by `docs/15` M0-09 (group `required`), the same-sensor siblings from `docs/03` (`sibling`), RX1R III and RX10 V (`recent`), and older bodies for the 12-bit and ARW 1.0 to 2.x paths (`legacy`).

## Rules the code enforces

- **Licence, per file:** the corpus and golden tier 1 take `CC0-1.0` only. Tier 2 takes CC0, CC BY 2.0 to 4.0 and CC BY-SA 2.0 to 4.0, and needs an author and a source URL. CC BY-NC, ND, unknown and unverified files are never downloaded, and a manifest that lists one fails validation before any request. Licence strings from the sites are normalised ("CC0 1.0" to `CC0-1.0`); a Creative Commons string without a version counts as unknown on purpose.
- **Polite:** one connection at a time, a descriptive User-Agent (`yellowmoon-fetch/<version> (+https://github.com/ngriaznov/yellowmoon; ...)`), a pause between requests, back-off on HTTP 429 and 5xx (honouring `Retry-After`), resumable downloads (`*.part` plus a `Range` request). raw.pixls.us disallows some automated fetchers: if it answers 403 the script says to download the file once in a browser and pin it by hand.
- **Safe:** https only (plain http only to loopback, for the tests); every download and every redirect must stay on a host named in `manifest.sources`; file names are validated; a file whose size or SHA-256 differs from the manifest is deleted, never kept.
- **Tier 3 is never fetched.** `golden.sh` has no code path that downloads it. The two providers (Photography Life, Imaging Resource) forbid republishing and allow downloads only from their own pages, so the list in the manifest holds page URLs and terms, nothing that could be requested. Download those files by hand into `testdata/golden/tier3/<provider>/`; never commit, upload or cache them in CI. `golden.sh --index-tier3` writes `testdata/golden/tier3/INDEX.json` (size and SHA-256) for local tools.

## Mykyta's own photos (`owner-photos.sh`)

The owner removed the `readme-photos` branch on 2026-12-06, so nothing fetches these photos any more and CI does not use them. `tools/fetch/owner-photos.sh` (with or without `--verify`) now only checks the files in `testdata/readme-photos/src/` against `tools/fetch/owner-photos.sha256`; a person who has the photos copies them there by hand. The photos are © Mykyta Griaznov, all rights reserved. The local tests that read that folder skip when it is missing.

CI uses one public Sony A1 file instead: `60282_DSC00636.ARW` from Play Raw post 60282 (CC BY-SA), pinned in `tools/fetch/white-scale-photos.json`. The workflows `ci.yml` (`golden-gpu`), `mac-gpu.yml` and `build.yml` download it with `curl` into `testdata/ci-photo/`, check its SHA-256 and cache it with `actions/cache`, keyed on the hash of `white-scale-photos.json`.

## Tier 2: finding Play Raw files

`golden.sh --candidates ILCE-1 ILCE-7RM5` queries the discuss.pixls.us search API (Play Raw category) and saves posts that have ARW attachments to `testdata/golden/tier2-candidates.json` with the licence words found in the post. These are candidates, marked `unreviewed`. A person reads each post's licence, then pins the file with `golden.sh --add-tier2 ...`, which downloads it, records the hash and attribution, and only accepts CC0, CC BY or CC BY-SA. If the forum refuses automated access, list the candidate posts in `docs/STATUS.md` and ask Mykyta to download them by hand.

## Local-eval tier: real files with unclear or restricted licences (`real-eval.sh`)

The CC0 corpus and the golden tiers need hosts this repository's build environment cannot always reach (`Status` above). For a look at real Sony files on a development machine there is one more source that works with plain `git`:

```
tools/fetch/real-eval.sh             fetch (or verify) the files and list them: model, size, where from
tools/fetch/real-eval.sh --list      list testdata/real/files; no network
tools/fetch/real-eval.sh --force     replace a file in testdata/real/files that is not the pinned one
```

It fetches nine files, 224.6 MB, in about 18 s on a good line (a shallow, blob-less fetch of each pinned commit, then exactly the pinned blobs; no working tree is checked out and the git folder is deleted afterwards, so the 215 MB on disk are the files themselves):

| Source (pinned commit) | Files, linked as | What the repository says about the licence |
|---|---|---|
| `drewnoakes/metadata-extractor-images` `651ad0e` (2026-02-02), `arw/` | `DSLR-A500.ARW`, `ILCE-5000.ARW`, `ILCE-7M3.ARW`, `ILCE-7M4.ARW`, `NEX-5N.ARW`, `NEX-7.ARW` (five cRAW, one Lossless L) | the README says "You are free to use these media files however you wish"; there is no `LICENSE` file, and no author or licence for the individual files, which third parties contributed |
| `AcademySoftwareFoundation/OpenImageIO-images` `d13e98f` (2026-08-25), `raw/RAW_SONY_A300.ARW` | `DSLR-A300.ARW` (ARW 1, Huffman) | `THIRD-PARTY.md` records `CC-BY-NC-SA-4.0` for `raw/`, taken from rawsamples.ch, whose own text (`raw/README.md`) says only "Creative Common License" with no variant. NonCommercial and ShareAlike: not redistributable by this project (the corpus rules above exclude CC BY-NC) |
| `immich-app/test-assets` `ec56cc6` (2026-06-03), `formats/raw/Sony/` | `ILCE-6300_craw.ARW` (cRAW), `ILCE-7M2_unc14.ARW` (14-bit uncompressed) | the README says "All assets are public domain"; the repository's `LICENSE` is AGPL-3.0 and names no assets; no author or origin is recorded for the two Sony files (one commit, "add formats") |

**None of the three clearly allows redistribution of these files**, so none is corpus data. The closest is the immich repository: a public-domain statement by the maintainers, but with no provenance and next to an AGPL `LICENSE`, so it is a claim nobody has verified. It could move to a CI tier later if the origin of the two files is confirmed (for example the same body and mode exists as a CC0 file on RawDB or raw.pixls.us, or the contributor says so); that is a decision for Mykyta and nothing here puts it in CI. Until then all nine are local evaluation only: never commit them, never use them in CI (the script exits with code 2 when `CI` or `GITHUB_ACTIONS` is `true`), never upload, cache or redistribute them or pictures made from them, and make no gate depend on them. `testdata/` is git-ignored, and `testdata/real/` is listed on its own line in `.gitignore` as well.

The table of pins (`SOURCES` in `real_eval.py`) is the source of truth: a file is accepted only if its git blob id is the one listed, a path that the pinned commit lists under another blob stops the run, and a file in `testdata/real/files` that is not the pinned one (your own, or from another source) is reported and left alone. A source that cannot be reached does not stop the others. Exit codes: 0 ok, 1 a file does not match the pin (or a link was left alone), 2 usage error, invalid table or CI, 3 nothing found (`--list`), 4 a source cannot be fetched. `YM_REAL_EVAL_SOURCES=table.json` replaces the table (the unit test does, with local repositories).
