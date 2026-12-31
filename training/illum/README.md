# training/illum/

The illuminant estimator of `docs/02` (section Illuminant estimate), task M1-06: synthetic scenes, an FFCC-style
filter on log-chroma histograms, an as-shot prior and a class head, trained per camera profile. The Rust inference is
`crates/ym-color/src/illum.rs`; the shipped weights are `data/models/illum/<profile-id>.json` with `MODEL_CARD.md`.

Run from the repository root; needs `pip install -r training/illum/requirements.txt` (adds jax for the training) and
`tools/fetch/spectral.sh`.

| File | Role |
|---|---|
| `spectra.py` | lights (blackbody, CIE D, F, LED, generated near-white LED and fluorescent spectra), train / val / test splits by light, reflectances (rawtoaces 190 split, smooth random spectra, CES 99 for evaluation only), camera curves in the **published raw scale** |
| `scenes.py` | one synthetic preview (Voronoi layout, shading, specular, noise, clipping), the truth, the as-shot white balance, `Bv`, ISO |
| `features.py` | the log-chroma histograms (reference of `ym_color::illum::histogram`) |
| `model.py` | the model: filter, Gaussian fit, as-shot prior, class head, JSON file (reference of `ym_color::illum`) |
| `dataset.py` | datasets of scenes cached under `testdata/out/illum/cache` (git-ignored; delete freely) |
| `train.py` | JAX training of the filter, the class head, calibration |
| `baselines.py` | grey world, white patch, shades of grey, grey edge; the angular error |
| `evaluate.py`, `report.py` | metrics on held-out synthetic scenes (test, CES, gate lights, validation, cross-camera); the model report |
| `gate_estimated.py` | the M1-05 sensor-map gate with the light taken from the estimator |
| `eval_cubepp.py` | Cube++ evaluation on SimpleCube++ (the Canon photos mapped to each profile through the rawtoaces Canon EOS 600D curves); runs on GitHub Actions (`.github/workflows/cubepp.yml`), since zenodo.org is unreachable from the agents' cloud containers; `tools/fetch/cubepp.sh --only=SimpleCube++.zip` |
| `export_vectors.py` | test vectors for the Rust port (`crates/ym-color/tests/data/illum/`): a random-weight model with every stage, the A7R IV model, and the final outputs of all 14 shipped models |
| `eval_cubepp_camera.py` | the estimator against the camera's own white balance on the full Cube++ record's `markup.zip` (same workflow); reported beside the gate, not part of it |
| `run_all.py` | train, ship and report all 14 profiles (about 15 minutes each on 4 shared cores); `model_card.py` then writes `MODEL_CARD.md` and `SHA256SUMS` from the reports |
| `smoke_real.py` | gross-failure check on real ARW files (local only, no ground truth); passes `Bv` from the EXIF when `exiftool` is installed |
| `robust_prior_study.py` | review study: what a two-component (robust) as-shot prior would change on the shipped filters; not part of the shipped estimator (`docs/02`) |
| `requirements.txt` | adds jax to `training/requirements.txt` |
| `test_illum.py` | unit tests (`python3 -m unittest training.illum.test_illum`) |

## Data rules

* Training data is synthetic: rawtoaces patches (Apache-2.0) and smooth random spectra under CIE lights (blackbody, D
  series, FL1-FL12, FL3.1-FL3.15, LED-B1..V2; CC BY-SA 4.0 via colour-science, used at training time only, HUMAN M1-H4
  pending) and generated spectra. The 99 CES are evaluation only.
* No camera data of our own, no real photographs. The camera's sensitivities are the published Weta curves; noise
  parameters are nominal values for the sensor class.
* Splits by light **and** reflectance: `train`, `val` (calibration) and `test` (the gates) never share a light or a
  reflectance patch (`spectra.py`; `test_illum.py` checks it).

## The as-shot prior of the Fujifilm models

The camera's as-shot white balance enters as a Gaussian on `(u, v)`. The Sony models use a round one (sigma 0.05).
The three Fujifilm models state two sigmas, `fit.prior_sigma_along` (0.10) and `fit.prior_sigma_across` (0.03),
along and across the profile's light locus, and carry that locus as the tensor `prior_locus`
(`evaluate.prior_locus`). The sigma across was chosen on the train split of Cube++ (CC BY 4.0, Canon cameras;
`prior_study.py`), not on the synthetic scenes. The sigma along is the owner's choice after a side by side of
public photos; Cube++ train alone would pick 0.20 or wider (`docs/02`, *The Fujifilm prior*). The filters were trained with the round prior; the class head,
the confidence and the calibration are fitted with the elongated one:
`python3 -m training.illum.run_all --profiles fujifilm-x-t3 --filters-from <folder of model files>` keeps the filter
of a model and fits the rest.
