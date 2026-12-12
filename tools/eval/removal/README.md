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
