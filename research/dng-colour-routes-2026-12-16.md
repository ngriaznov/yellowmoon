# DNG colour routes: what the non-Sony matrix route costs, measured

*Research of 2026-12-16, for the owner's decision on DNG input (`docs/38-dng-input.md`). Background only: it changes no spec by itself. The harness is `training/other_makes/dng_routes.py`; the numbers are in `research/dng-colour-routes/` (`summary.csv`, `by_body.csv`, `by_light.csv`). Public data only; nothing was measured by us (`AGENTS.md`, V1 data rule).*

## Short answer

The owner's decision (2026-12-16) sends a DNG that is not from a Sony body through a **matrix route**: the file's own `ColorMatrix1/2` take camera RGB to XYZ, the published XYZ-to-AWG4 matrix takes it on, and the rest of the pipeline is unchanged. This note measures that route against two alternatives on the 37 non-Sony bodies whose spectral curves are published, for nine lights and 138 patches, in the same units the repository's earlier studies use (CIEDE2000 against the cinema sensor's own rendering).

**Route C (the file's matrices) is clearly the worst of the useful routes.** Its median error is 2.36, against 1.59 for the A7R IV stand-in (route A) and 0.59 for a body's own curves. Its 95th percentile is 5.35 against 4.35. It loses to the stand-in for 31 of 37 bodies and for every maker group. Even exact colorimetry against the target (route X) has a median of 1.82, because the target is not an observer's colour; so C is about 0.5 above the floor and A is below it. Choosing the nearest of the eleven Sony profiles by matrix distance (route B) is worse than A and is rejected.

**Recommendation:** for ordinary Bayer (CFA) DNGs of other makers, use route A (the A7R IV profile with a white scale taken from the file's D65 matrix, labelled as a stand-in, as for Sony stand-ins today). Keep route C for what route A cannot be tested on: LinearRaw and processed files, phones, and any file where the stand-in cannot be placed. The two routes share the CCT estimate and the matrix interpolation, so the choice is cheap to flip. This differs from the owner's decision text, so it is owner question Q1 of `docs/38`, and the spec carries both.

## Method

**Target.** The ALEXA-estimate rendering of the repository (`training.alexa.ssf_core`): the sensor curves behind the shipped sensor map, with the hue push moves of 2026-10-25 and 26. The error of a route is CIEDE2000 between what the route renders for a patch and what the target renders for it, after the same white balance, in the same space.

**Patches and lights.** 138 reflectances: the 99 CES, the 24 ColorChecker and the 15 NIST CQS patches. Nine lights: Tungsten A, studio tungsten, D55, D65, FL2, FL11, LED-B3, LED-BH1, LED-RGB1 (the repository's evaluation set; `training/sensor_map`). Each of 190 training patches fits the sensor map as before; the 138 are the scoring set.

**Bodies.** Every camera with published curves: 11 Sony, 22 Canon, 11 Nikon, 3 Fujifilm (two with X-Trans), 1 Panasonic, 1 Hasselblad L2D-20c. The Nikon D5100 has no raw channel scale and is left out of the white-scale and matrix routes (37 non-Sony bodies, 48 in all). The X-Trans bodies are kept as colour data although the product refuses their files (`docs/38` §6).

**Matrices.** Each body's `ColorMatrix1` (illuminant A) and `ColorMatrix2` (D65), from the bodies' published DNG colour matrices (48 of 49 matched; the Hasselblad L2D-20c came from a public CC0 sample file; the Canon 5D Mark III also carries `ForwardMatrix` and `CameraCalibration` from a converter sample). They stay outside the repository; the harness reads them from a path at run time (`--matrices PATH`) and holds none.

**Routes.**

| Route | What it does |
|---|---|
| own | the body's own curves, a per-light white-preserving 3 by 3 fitted as in the repository (the best a body gets; what the registry Sony bodies use) |
| A | the A7R IV profile's map, white taken as perfect (reproduces `research/canon-nikon-curves-2026-10-19.md`'s method) |
| A_ws | A with a white scale: the body's D65 matrix white put on the profile's D65 locus point; the scene light's Kelvin read as the nearest point of the profile's locus; the ARRI matrix and, for locus lights, the map shifted by the mired difference. This is `docs/03` reference (b) |
| A_lit | A with the scale read literally from the matrix white (a sensitivity) |
| B, B_ws | the nearest of the 11 Sony profiles by row-normalised D65 matrix distance, leave-one-out for Sony bodies; without and with the white scale |
| C | the matrix route: `ColorMatrix1/2` interpolated by CCT as in DNG chapter 6 (iterating CCT from the as-shot neutral), to XYZ, CAT02 to the ACES white, XYZ to AWG4, the ARRI-side rendering as the target does; the raw channels are gain-corrected so the curves' D65 white equals the matrix's |
| C_curve | C with the curves' own white (isolates the white placement) |
| C_plus, C_plus_curve | C followed by a fixed per-light white-preserving 3 by 3 fitted from ideal XYZ to the target on the 190 patches (an upper bound for any cheap "matrix then a correction") |
| C_opt | the same route with matrices fitted from the curves themselves at A and D65 (separates the matrix source's error from the route's) |
| C_fm | the `ForwardMatrix` path, for the one body that has one |
| X | exact colorimetry: XYZ of the patch under the light, rendered to the target space, versus the target (the floor of any colorimetric route) |

**Checks that the harness is right.** It reproduces `research/alexa-ssf/out/sony_profiles.csv` exactly (maximum absolute difference 0.0 over the 11 Sony bodies) and `check.py`'s `emulation_pairs` to 5e-5. With curve-optimal matrices route C lands at the exact floor (R5 1.72, D810 1.76, A7M3 1.68, GFX 1.90, against X 1.82), so the route's implementation is sound. The `ForwardMatrix` path for the 5D Mark III gives 1.47, the same as its `ColorMatrix` path (1.47).

## Results

Median / 95th percentile / maximum of the CIEDE2000 error over the patches and lights of each group (all nine lights). `C+` is `C_plus`.

| Group (bodies) | own | A | B | C | C+ | C opt | exact |
|---|---|---|---|---|---|---|---|
| Canon (22) | 0.58 / 2.21 / 4.82 | 1.66 / 4.52 / 10.48 | 2.16 / 5.99 / 14.01 | 2.17 / 4.86 / 10.65 | 1.91 / 4.75 / 12.40 | 1.38 / 4.31 / 11.00 | 1.82 / 4.69 / 6.85 |
| Nikon (10) | 0.58 / 1.81 / 4.49 | 1.27 / 4.36 / 10.37 | 1.73 / 4.92 / 12.22 | 2.31 / 5.10 / 9.68 | 2.03 / 4.36 / 7.81 | 1.43 / 4.89 / 8.84 | 1.82 / 4.69 / 6.85 |
| Fujifilm (3) | 0.57 / 2.01 / 3.97 | 1.61 / 3.87 / 6.10 | 2.00 / 4.27 / 6.96 | 3.65 / 6.21 / 11.40 | 3.45 / 6.43 / 9.60 | 1.70 / 5.06 / 8.34 | 1.82 / 4.69 / 6.85 |
| Panasonic (1) | 0.76 / 2.51 / 4.13 | 2.01 / 3.88 / 5.54 | 1.87 / 4.27 / 5.60 | 2.77 / 6.31 / 9.43 | 2.30 / 4.21 / 6.25 | 1.40 / 5.55 / 9.92 | 1.82 / 4.69 / 6.85 |
| Hasselblad (1) | 0.78 / 2.42 / 3.83 | 1.73 / 3.52 / 5.04 | 1.22 / 2.74 / 4.45 | 4.58 / 7.03 / 11.28 | 4.39 / 7.12 / 9.83 | 1.44 / 5.74 / 10.09 | 1.82 / 4.69 / 6.85 |
| non-Sony (37) | 0.59 / 2.12 / 4.82 | 1.59 / 4.35 / 10.48 | 1.99 / 5.46 / 14.01 | 2.36 / 5.35 / 11.40 | 2.09 / 5.07 / 12.40 | 1.42 / 4.61 / 11.00 | 1.82 / 4.69 / 6.85 |
| Sony (11) | 0.51 / 1.57 / 2.91 | 0.81 / 3.10 / 6.31 | 1.04 / 3.24 / 13.78 | 2.97 / 5.52 / 11.36 | 2.50 / 5.10 / 9.74 | 1.29 / 4.73 / 10.27 | 1.82 / 4.69 / 6.85 |
| all (48) | 0.57 / 2.00 / 4.82 | 1.38 / 4.12 / 10.48 | 1.74 / 5.14 / 14.01 | 2.51 / 5.39 / 11.40 | 2.18 / 5.08 / 12.40 | 1.40 / 4.64 / 11.00 | 1.82 / 4.69 / 6.85 |

At illuminant A (2856 K), median / p95 / max:

| Group (bodies) | own | A | B | C | C+ | C opt | exact |
|---|---|---|---|---|---|---|---|
| Canon (22) | 0.57 / 1.92 / 4.21 | 1.59 / 5.10 / 10.16 | 2.05 / 6.13 / 12.52 | 2.43 / 5.22 / 9.08 | 1.92 / 4.54 / 8.17 | 1.58 / 5.38 / 11.00 | 1.90 / 5.12 / 5.83 |
| Nikon (10) | 0.76 / 1.77 / 3.91 | 1.40 / 4.33 / 7.16 | 1.70 / 5.01 / 12.22 | 2.39 / 5.42 / 8.74 | 2.16 / 4.10 / 5.64 | 1.50 / 5.62 / 7.77 | 1.90 / 5.12 / 5.83 |
| Fujifilm (3) | 0.87 / 1.87 / 3.83 | 2.08 / 4.12 / 5.52 | 2.37 / 4.51 / 6.67 | 3.46 / 5.51 / 9.03 | 3.11 / 5.38 / 7.44 | 1.50 / 5.65 / 7.46 | 1.90 / 5.11 / 5.83 |
| Panasonic (1) | 1.01 / 2.29 / 3.02 | 2.16 / 3.73 / 4.26 | 2.17 / 4.19 / 4.80 | 2.80 / 7.49 / 9.43 | 2.42 / 4.07 / 5.38 | 1.34 / 6.36 / 9.15 | 1.90 / 5.11 / 5.83 |
| Hasselblad (1) | 0.90 / 2.18 / 3.16 | 1.89 / 3.36 / 3.88 | 1.32 / 2.81 / 4.44 | 4.50 / 7.04 / 7.65 | 4.41 / 6.89 / 7.79 | 1.35 / 6.39 / 8.98 | 1.90 / 5.11 / 5.83 |
| non-Sony (37) | 0.65 / 1.92 / 4.21 | 1.60 / 4.61 / 10.16 | 1.97 / 5.59 / 12.52 | 2.53 / 5.52 / 9.43 | 2.12 / 4.72 / 8.17 | 1.52 / 5.48 / 11.00 | 1.90 / 5.12 / 5.83 |
| Sony (11) | 0.62 / 1.79 / 2.66 | 0.94 / 3.21 / 6.31 | 1.21 / 3.81 / 13.78 | 3.11 / 5.79 / 11.36 | 2.50 / 5.05 / 7.64 | 1.51 / 5.57 / 9.47 | 1.90 / 5.12 / 5.83 |
| all (48) | 0.65 / 1.89 / 4.21 | 1.44 / 4.29 / 10.16 | 1.76 / 5.36 / 13.78 | 2.65 / 5.56 / 11.36 | 2.20 / 4.81 / 8.17 | 1.52 / 5.50 / 11.00 | 1.90 / 5.12 / 5.83 |

At D65:

| Group (bodies) | own | A | B | C | C+ | C opt | exact |
|---|---|---|---|---|---|---|---|
| Canon (22) | 0.89 / 2.60 / 4.50 | 1.80 / 4.81 / 8.32 | 2.66 / 7.59 / 13.61 | 2.00 / 4.31 / 6.34 | 1.82 / 4.12 / 6.09 | 1.15 / 2.93 / 7.26 | 1.48 / 3.62 / 4.97 |
| Nikon (10) | 0.97 / 2.57 / 4.49 | 1.82 / 4.67 / 10.37 | 2.32 / 5.14 / 11.22 | 2.27 / 4.25 / 6.72 | 2.08 / 4.06 / 5.66 | 1.13 / 3.65 / 5.11 | 1.48 / 3.62 / 4.97 |
| Fujifilm (3) | 1.08 / 3.11 / 3.97 | 2.53 / 4.73 / 6.10 | 2.85 / 4.65 / 6.96 | 3.52 / 6.23 / 8.46 | 3.51 / 6.55 / 8.93 | 1.37 / 3.58 / 5.79 | 1.48 / 3.49 / 4.97 |
| Panasonic (1) | 1.26 / 3.39 / 4.13 | 2.06 / 4.63 / 5.54 | 1.93 / 4.81 / 5.60 | 2.92 / 4.85 / 6.66 | 2.82 / 4.58 / 5.12 | 1.40 / 4.33 / 6.70 | 1.48 / 3.45 / 4.97 |
| Hasselblad (1) | 1.12 / 3.21 / 3.83 | 1.69 / 4.08 / 5.04 | 1.50 / 3.30 / 4.27 | 4.51 / 6.60 / 7.18 | 4.38 / 6.41 / 7.56 | 1.35 / 4.08 / 6.43 | 1.48 / 3.45 / 4.97 |
| non-Sony (37) | 0.94 / 2.70 / 4.50 | 1.88 / 4.74 / 10.37 | 2.54 / 6.49 / 13.61 | 2.22 / 4.78 / 8.46 | 2.04 / 4.70 / 8.93 | 1.18 / 3.28 / 7.26 | 1.48 / 3.62 / 4.97 |
| Sony (11) | 0.72 / 1.80 / 2.91 | 1.02 / 2.96 / 5.60 | 1.16 / 2.68 / 4.64 | 2.64 / 4.70 / 6.69 | 2.44 / 4.58 / 5.61 | 0.82 / 3.30 / 6.36 | 1.48 / 3.62 / 4.97 |
| all (48) | 0.89 / 2.55 / 4.50 | 1.62 / 4.54 / 10.37 | 2.12 / 6.01 / 13.61 | 2.32 / 4.76 / 8.46 | 2.14 / 4.65 / 8.93 | 1.10 / 3.30 / 7.26 | 1.48 / 3.62 / 4.97 |

Per body, median over its patches and lights (the A7R IV matrix distance is the metric `docs/03` uses to rank stand-ins):

| Body | own | A | C | C opt | A7R IV matrix distance |
|---|---|---|---|---|---|
| Canon Digital Rebel XTi | 0.88 | 2.12 | 2.33 | 1.52 | 0.29 |
| Canon EOS 100D | 0.36 | 1.21 | 1.37 | 1.29 | 0.45 |
| Canon EOS 200D | 0.60 | 2.49 | 1.99 | 1.40 | 0.49 |
| Canon EOS 200D II | 0.73 | 2.73 | 2.92 | 1.49 | 0.30 |
| Canon EOS 5D | 0.59 | 1.59 | 1.97 | 1.59 | 0.52 |
| Canon EOS 5D Mark II | 0.50 | 1.28 | 1.48 | 1.34 | 0.76 |
| Canon EOS 5D Mark III | 0.56 | 1.32 | 1.47 | 1.29 | 0.50 |
| Canon EOS 5D Mark IV | 0.67 | 2.67 | 1.88 | 1.38 | 0.55 |
| Canon EOS 5DS | 0.57 | 1.62 | 1.86 | 1.39 | 0.47 |
| Canon EOS 600D | 0.45 | 1.22 | 1.45 | 1.28 | 0.43 |
| Canon EOS M | 0.32 | 0.93 | 1.13 | 1.28 | 0.45 |
| Canon EOS R | 0.65 | 2.58 | 3.34 | 1.38 | 0.29 |
| Canon EOS R10 | 0.65 | 2.64 | 2.77 | 1.41 | 0.30 |
| Canon EOS R5 | 0.57 | 1.03 | 2.98 | 1.27 | 0.09 |
| Canon EOS R5m2 | 0.59 | 1.00 | 2.83 | 1.31 | 0.16 |
| Canon EOS R6 | 0.48 | 1.71 | 2.75 | 1.29 | 0.33 |
| Canon EOS R6m2 | 0.52 | 1.29 | 2.65 | 1.28 | 0.12 |
| Canon EOS RP | 0.54 | 1.41 | 2.63 | 1.29 | 0.23 |
| Canon EOS-1D X Mark II | 0.68 | 2.11 | 2.25 | 1.37 | 0.45 |
| Canon EOS-1Ds Mark II | 0.60 | 1.65 | 2.20 | 1.46 | 0.50 |
| Canon EOS-1Ds Mark III | 0.53 | 1.87 | 1.70 | 1.48 | 0.58 |
| Canon PowerShot S90 | 0.99 | 2.98 | 3.33 | 1.70 | 0.35 |
| Fujifilm GFX 100 | 0.60 | 1.69 | 4.01 | 1.73 | 0.84 |
| Fujifilm X-T3 | 0.54 | 1.57 | 3.51 | 1.68 | 0.49 |
| Fujifilm X-T4 | 0.56 | 1.58 | 3.50 | 1.70 | 0.49 |
| Hasselblad L2D-20c | 0.78 | 1.73 | 4.58 | 1.44 | 0.17 |
| Nikon D200 | 0.65 | 2.90 | 2.03 | 1.62 | 0.36 |
| Nikon D3300 | 0.59 | 0.92 | 2.38 | 1.41 | 0.35 |
| Nikon D5300 | 0.68 | 0.78 | 2.61 | 1.39 | 0.35 |
| Nikon D70 | 0.56 | 2.76 | 2.74 | 1.51 | 0.30 |
| Nikon D700 | 0.58 | 2.73 | 1.98 | 1.50 | 0.38 |
| Nikon D7000 | 0.52 | 0.83 | 1.20 | 1.39 | 0.21 |
| Nikon D800E | 0.60 | 0.68 | 1.79 | 1.38 | 0.26 |
| Nikon D810 | 0.57 | 0.71 | 3.01 | 1.39 | 0.07 |
| Nikon D850 | 0.57 | 2.10 | 2.35 | 1.30 | 0.16 |
| Nikon Z f | 0.56 | 0.92 | 3.31 | 1.41 | 0.12 |
| Panasonic DC-GX9 | 0.76 | 2.01 | 2.77 | 1.40 | 0.20 |

### Reading

1. **A beats C for 31 of 37 non-Sony bodies on the median** (Canon 19 of 22, Nikon 7 of 10, Fujifilm 3 of 3, Panasonic 1 of 1, Hasselblad 1 of 1). C beats A for six: Canon 200D, 5D Mark IV and 1Ds Mark III, Nikon D200, D70 and D700. The matrix distance to the A7R IV does not predict which; the best possible per-body choice of A or C would give a mean of 1.63 against A's 1.71.
2. **Maker groups.** Canon and Nikon sit close to the stand-in's quality (1.66 and 1.27 on the median). Fujifilm and Hasselblad are the weakest for C (3.65 and 4.58): their curves are far from what a D65 matrix describes. The largest single error of any route is 14.0 (B_ws, Canon).
3. **The white scale barely matters.** The mired shift of the Kelvin read at illuminant A is a median 7.9 (maximum 25); over all lights a median 15.2 (maximum 40). A, A_ws and A_lit agree to within about 0.02 in the pooled median (1.58, 1.59). It is still computed, because it is free and keeps the Kelvin readout and the light class sensible.
4. **B is worse than A.** Matrix distance is a poor predictor, as `docs/03` found for Sony bodies. B's choices are dominated by the A7S II (10 bodies) and the A7R III (7).
5. **The 0.9 of C's gap that is not the route.** With matrices fitted from the curves (C_opt) the non-Sony median is 1.42, below the exact floor and level with A. So about 0.9 of C's 2.36 is the difference between the *published matrix* and the *curves*, a mismatch of the data and not of the method. It cannot be split between curve error and matrix error without raw captures of the same bodies, which V1 does not take.
6. **A fixed correction (C_plus) closes part, not all** (2.09, p95 5.07, maximum 12.4). It is not recommended: it is one more thing to maintain for a gain that still leaves C above A.
7. **Sony bodies** (11): own 0.51, A (7R IV without the body's own profile) 0.81, C 2.97. A Sony DNG through the registry (the owner's decision 1) is worth keeping separate: C would cost about 5.8 times the own-curve error.
8. **Sensitivities.** Bradford instead of CAT02 for C: 2.24 / 5.26 / 12.10 against 2.36 / 5.35 / 11.40, so the choice moves the median by 0.12 (Bradford is the DNG specification's recommendation and `docs/38` takes it). C_curve (2.29 / 5.36 / 10.99) is within 0.07 of C: the white placement is not the cause.
9. **The target's own floor.** The ALEXA estimate differs from exact colorimetry by a median 1.82 (1.90 at A, 1.48 at D65); that is the hue push and the emulation's design, and any route that tries to be colorimetric inherits it.

## What this does not tell us

- **Curves against matrices.** The comparison scores each route against the target computed from the body's curves. A published DNG matrix is a camera-maker or converter fit and may be nearer the real sensor than the curves are. We cannot say which is wrong without captures. We report the error as a distance to the curves-based rendering.
- **No phones.** No phone or LinearRaw sensor has published curves, so A against C cannot be tested there. Route C is the only route that needs no camera model, and that is why the spec keeps it for those files.
- **No Sony DNG.** Sony bodies go through the registry (own curves, or the stand-in mechanism), not through the matrix route.
- **A stale old table.** `research/canon-nikon-curves/emulation.csv` predates the hue-push moves of 2026-10-25 and 26. Today's own and A medians are Canon 0.577 / 1.636 (then 0.565 / 1.583), Nikon 0.578 / 0.926 and Sony 0.519 / 0.701. The old numbers should not be quoted; these replace them. The old file is left as it was.
- **Nine lights, 138 patches.** Real scenes have colours outside the set; the p95 and maximum columns say how bad a route gets, not how often.
- **ΔE00 is a distance, not a verdict.** Greys are placed exactly by every route (white balance); the differences are in saturated colours. Whether 1.6 against 2.4 is visible on real photos is a look, not a number; it is for the owner to judge on the converter files (DN-H2).

## Reproduction

```
YM_TESTDATA=<dir> tools/fetch/spectral.sh
python3 -m training.other_makes.dng_routes --matrices <matrices.json> --out <dir>
python3 -W ignore -m unittest training.other_makes.test_dng_routes
```

`<matrices.json>` is `{"<Make Model>": {"cm1": [9], "cm2": [9], "fm1": [9], "fm2": [9], "cc1": [9], "cc2": [9]}}` (the last four optional), built by the person running it from the bodies' published DNG colour matrices (`docs/14` rule 8). The harness holds no third-party number. The committed CSVs hold only error statistics and derived scalars.
