# tools/eval/removal: bench of fill methods (OR-02)

Evaluation tooling for the planned Object Removal node (`docs/37` sections 3.6 and 9). Python 3 (numpy, scipy, Pillow, scikit-image; PyTorch CPU, `lpips` and `omegaconf` only for the two models and the LPIPS metric). **Nothing here ships**: neither the app nor `ym` runs Python, no weights, pictures, composites or result files are committed, and the authors' model code and weights are downloaded for the bench into `testdata/removal-bench/` (git-ignored).

```
tools/fetch/removal-bench.sh                 # photos + instance masks of the seed list, SHA-256 checked
tools/fetch/removal-bench.sh models          # MI-GAN 512 and Big-LaMa: authors' code and weights (needs gdown for MI-GAN's Drive file)
python3 -I tools/eval/removal/rm_bench.py --out testdata/removal-bench/run1 --threads 2     # every method, every composite, metrics, timings
python3 -I tools/eval/removal/rm_report.py testdata/removal-bench/run1 --markdown report.md # per-class median and worst, paired comparisons
python3 -I tools/eval/removal/rm_sheets.py classes --run testdata/removal-bench/run1 --out <dir>   # contact sheets per class
python3 -I tools/eval/removal/rm_real.py --out <dir>                                        # sheet on real photos, hand-written masks
python3 -I tools/eval/removal/rm_ab.py --run testdata/removal-bench/run1 --out <dir>        # the owner's 40 blind pairs and the key
python3 -m pytest tools/eval/removal                                                        # the tests (no network, no weights)
```

| File | What |
|---|---|
| `select_seeds.py` | Makes the committed seed list from the Open Images metadata (seeded); run once by a developer |
| `removal-bench-*.tsv` | The seed list: composites (ids and seeds), images (SHA-256, author, landing page, licence), mask zips and metadata pins |
| `rm_common.py` | Colour (sRGB, LogC4), masks, the integer-hash noise |
| `rm_composites.py` | Paste-and-recover composites (`docs/37` 9.1): small, medium, large, thin, structure, identity and tight-mask controls |
| `rm_fill.py` | The methods: Heal rim search, option A completion, the guided variant (B and C), the shared apply (gather, mean-value-coordinates tone correction, grain, blend) and the direct reference rows |
| `rm_models.py` | MI-GAN 512 and Big-LaMa run with the authors' code on the CPU |
| `rm_metrics.py` | Hole, rim, texture, seam metrics; outside bit-identical is asserted |
| `rm_bench.py`, `rm_report.py`, `rm_sheets.py`, `rm_real.py`, `rm_ab.py` | Runner, tables, contact sheets, the real-photo sheet, the blind pairs |

The methods follow the spec's rules: no random numbers, no PatchMatch-style propagation or random search, no Poisson solve (`docs/37` 3.7). Every method makes an **offset field**; the shared apply writes the picture; the models only guide a search and a model's own picture appears in the two "direct" reference rows only. The bench works on 8-bit sRGB JPEG photos of about 1 MP read as scene-linear and encoded in LogC4 codes; the limits are in `docs/STATUS.md`.

## OR-02b: the full-resolution bench on raws

`docs/37` section 3.6 step 4 and `docs/STATUS.md` hold the result. Same rules: local, nothing ships, nothing it writes is committed (raws, renders, weights, results and sheets stay in git-ignored `testdata/` and scratch).

```
tools/fetch/removal-fullres.sh                                             # 24 public Sony raws (raw.pixls.us, CC0 per file), SHA-256 checked
YELLOWMOON_DATA=data python3 -I tools/eval/removal/rm2b_prep.py --ym target/release/ym --only <ids> --neutral <ids>   # ym renders: DNG (Input picture) and, for some, the Neutral TIFF
python3 -I tools/eval/removal/rm2b_run.py --out <dir> [--photos ids] [--plan small=1,medium=1,...] [--primary E0|Eg|N]
python3 -I tools/eval/removal/rm2b_report.py <dir> --markdown report.md
python3 -I tools/eval/removal/rm2b_sheets.py <dir> --out <sheets dir>
python3 -m pytest tools/eval/removal/test_rm2b.py
```

| File | What |
|---|---|
| `removal-fullres-raws.tsv` | The raws: id, model, megapixels, SHA-256, URL (licence checked per file on the site) |
| `rm2b_common.py` | The encoding `E` and its inverse, box-filter Gaussians, DNG reading, the fitted `T^-1` of the Neutral picture |
| `rm2b_holes.py` | Seeded holes of the section 9.1 classes cut into real photos at full resolution |
| `rm2b_content.py` | The 512 crop, Big-LaMa with a float input, the content `F` on the photo's pixels |
| `rm2b_texture.py` | The deterministic block search, the texture band, the grain and the apply |
| `rm2b_metrics.py`, `rm2b_run.py`, `rm2b_report.py`, `rm2b_sheets.py`, `rm2b_prep.py` | Metrics, runner, tables, contact sheets, the `ym` renders |
| `rm2b_parity.py` | OR-12: dumps the crop, `H_d` and the reference's content `F` of chosen holes for `crates/ym-core/tests/fill_parity.rs` (`--exact-area` runs the reference network on our exact-area input and compares with the Rust content) |

**OR-02b extension** (same day): `rm2b_ext.py` runs the screened holes (`rm2b_holes.make_holes(screen=True, multi_edge=True)`) with the network at 512, 768 and 1024 and the band with three settings of the confidence guard (`rm2b_texture.node_confidence`, `node_confidence_relative`); `rm2b_report_ext.py` makes the tables; `rm2b_sheets.py --variants F512,B512,...` makes the sheets. Models are read from `testdata/removal-bench/models` (`lama` the authors' code, `big-lama` the checkpoint), as for OR-02.

## OR-19: the evaluation of the built node

Every number comes from `ym render` with a settings file that holds a Removal node. Real photos are read through our own
linear DNG (`ym`'s export DNG, re-opened as it is, would be darker: it ignores BaselineExposure). Against a direct raw render
of one 24 MP photo that route differs by 0.05 of an 8-bit code in the mean (99th percentile 0.14; one highlight region more
than 1 code). Lists and seeds are committed; photos, renders, sheets and result files are not. `<out>` is outside the
repository, `<ym>` a release build of `ym`.

| file | what |
|---|---|
| `or19-photos.tsv`, `or19-objects.tsv`, `or19-skin.json`, `or19-sheets.json` | photos (URL, SHA-256, licence), pasted objects, faces and marks, gestures of the sheets |
| `or19_common.py`, `or19_composites.py` | running `ym`, the DNG route, strokes; the seeded composites, dust model and skin marks |
| `or19_run.py <part>` (`or19_parts.py`) | `classes`, `dust`, `skin`, `sheets`, `thin`, `refused` |
| `or19_gaps.py`, `or19_report.py <out>` | distance of each hole to the next and to the edge; the tables |
| `or19_blind.py <out>` | the owner's blind pairs and detection set (never answered here) |
| `or19_speed.py` | one removal per class on 24 and 61 MP raws |
| `or19_near.py`, `or19_hair.py` | reproducers: holes near each other or at the edge; the refused hair |
| `test_or19.py` | tests of the harness |

```sh
O=/path/outside/the/repository
python3 -I tools/eval/removal/or19_run.py classes --ym <ym> --out $O      # likewise dust, skin, sheets, thin, then refused
python3 -I tools/eval/removal/or19_gaps.py --ym <ym> --out $O
python3 -I tools/eval/removal/or19_report.py $O
python3 -I tools/eval/removal/or19_near.py --ym <ym> --out $O
python3 -I tools/eval/removal/or19_hair.py --ym <ym> --out $O --faces f1,f3
python3 -I tools/eval/removal/or19_blind.py $O
python3 -I tools/eval/removal/or19_speed.py --ym <ym> --out $O            # on an idle machine
python3 -m pytest -q tools/eval/removal/test_or19.py
```

The thin part needs two more binaries, `<out>/ym-thin-copy` and `<out>/ym-thin-diff`: `ym` built with `THIN_COPY_MAX_RIM`
(`crates/ym-removal/src/heal.rs`) set to infinity and to minus infinity (restore the file afterwards). Parts skip what their
result file already holds. The `classes` run of 2026-12-26 used strokes without tip dabs (`tips=False`), as
`or19_composites.class_items` still asks, so that the same set can be run again.
