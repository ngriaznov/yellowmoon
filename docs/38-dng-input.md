# 38 · DNG input

Yellowmoon opens DNG raw files. A DNG from a Sony body goes through the pipeline exactly as its ARW would. A DNG from any other camera is a plain linear raw: its own colour matrices take it to the working space, and the rest of the pipeline is unchanged. Nothing new is measured and nothing new is shipped as colour data.

**Status: planned (DN-01, 2026-12-16). Not built. The owner decided the two routes on 2026-12-16 (§2); the one question the experiment raises about the second route is §19 Q1.** Branch of the plan: `dn-01-dng-plan`. The study behind it is not in the repository; its claims are checked in §20. The experiment is `research/dng-colour-routes-2026-12-16.md`.

**In short.**

- **Two routes.** A DNG that is identifiable as from a Sony body is decoded and rendered exactly as its ARW (§4). Every other DNG goes through the **matrix route** (§5): camera RGB to XYZ by the file's own matrices, then the published XYZ-to-AWG4 matrix, then the pipeline as it is.
- **Colour for other makers is approximate and says so.** The photo is labelled as a stand-in is today (§5.8). The experiment (§16) measured the matrix route against the A7R IV stand-in on 37 non-Sony bodies: the matrix route is worse (median CIEDE2000 2.36, against 1.59). The spec carries both and recommends the stand-in for ordinary Bayer files (§19 Q1).
- **Decoding is ours.** Our own TIFF walker and lossless-JPEG decoder, `flate2` for Deflate, `zune-jpeg` for lossy JPEG, `jxl-oxide` for JPEG XL (§7, §12). No GPL, LGPL or AGPL code, and the DNG SDK, LibRaw and rawler stay test oracles in CI.
- **Strict about what it cannot read.** X-Trans, Quad Bayer, four-colour and every non-2 by 2 mosaic are refused with a sentence. The silent RGGB fallback in `cfa_pattern` becomes a refusal (§6).
- **Nothing is saved, nothing is sent.** Originals stay read-only, no sidecar, no network (`AGENTS.md` rules 4, 5, 7).
- **Not in this version:** extracting the original ARW that a converter can embed in its DNG (§4.4, §19 Q10), our own spectral profiles for other makers (V2 or phase 4, §17), Apple ProRAW's local tone mapping and semantic masks (ignored, §7.9), video DNG.

## 1. What and why

**The request (owner, 2026-12-16; "DMG" read as DNG).** Yellowmoon should open DNG files. Sony bodies keep their own treatment; other makers get a plain matrix route.

**Why it matters.**

- Many photographers keep DNGs: a converter's output, a Leica, Pentax, Ricoh, Hasselblad, DJI or Pixel file.
- Adobe's converter may read Sony ARW 6.0 (A7 V, A7R VI) files that we cannot decode today (`docs/04`, "ARW 6.0 Compressed RAW 2 (gated)"). Whether it does, and whether it keeps the mosaic, is unconfirmed (§19 Q10; DN-H2 checks it).
- `docs/00` lists "Non-Sony raw files" as out of scope. This spec, once approved, moves DNG input into scope; other raw formats stay out.

**What does not change.** The look of a Sony photo, the registry, the spectral profiles, the sensor map and the ARRI matrices. A DNG from a Sony body is the same bits in the pipeline as its ARW (§4.4).

## 2. Decisions

1. **Sony DNGs are Sony photos (owner, 2026-12-16).** A DNG identifiable as from a Sony body goes through the existing pipeline exactly as its ARW would. Registry bodies use their spectral profiles; other Sony bodies use the existing stand-in mechanism. It is identified from `Make` and `Model` and from the Sony maker note that Adobe's converter keeps in `DNGPrivateData` (`Adobe\0MakN`), which gives the model ID.
2. **Any other DNG is a plain linear raw through a matrix route (owner, 2026-12-16).** Camera RGB to XYZ by the file's own matrices (`ColorMatrix1` and `ColorMatrix2` interpolated by the white balance's CCT as in chapter 6 of the DNG specification, with `CameraCalibration`, `AnalogBalance`, `AsShotNeutral` and `ForwardMatrix` where present), then the published XYZ-to-AWG4 matrix already in the repository, then the unchanged rest of the pipeline. No spectral emulation. The photo is labelled as stand-ins are today. Nothing new is shipped or measured.
3. **Data rule (V1).** The route uses numbers that are in the file. We ship no table of other makers' matrices. A harness that compares routes reads published matrices from a path at run time and holds none (§16).
4. **Refuse what we cannot read (2026-12-16, ours).** Mosaics that are not a 2 by 2 Bayer pattern are refused, not read as RGGB (§6).
5. **Decoders are ours (2026-12-16, ours).** §7 and §12.
6. **Our own export is not re-opened as a raw (2026-12-16, ours; Q2).** A DNG with `UniqueCameraModel = "Yellowmoon AWG4"` is refused with a sentence that says it is an export (§10).
7. **Lens data from the file (2026-12-16, ours; Q3).** `GainMap`, `FixVignetteRadial` and `WarpRectilinear(2)` may become an optional lens source later; the first release ignores them and says so on the camera card (§8).
8. **One list of supported extensions** in `ym-core`, used by the session, the CLI, the app's dialog and the webview (§11).

## 3. Detection

A file is a DNG when its first IFD or any raw IFD has `DNGVersion` (0xC612). The check that returns `RawError::NotArw` for it (`crates/ym-raw/src/metadata.rs:398-400`) is replaced by a **kind** the probe returns: `Arw`, `Dng` or `ArqOrOther`. The error `NotArw` keeps its JSON `kind` string `not_arw` for files that are neither.

The probe reads, from the DNG:

- `Make`, `Model`, `UniqueCameraModel` (tag 0xC614), `DNGVersion`, `DNGBackwardVersion`, `NewSubFileType`;
- the raw IFD: the one with `NewSubFileType` 0 (full resolution, not a reduced or mask picture) and the largest area, and `PhotometricInterpretation` 32803 (CFA) or 34892 (LinearRaw);
- `DNGPrivateData` (0xC634) for the Sony block (§4.1).

**Sony or not.** A DNG is **a Sony photo** when (a) the maker note recovered from `Adobe\0MakN` is a Sony maker note, or (b) `Make` starts with "SONY" (case-insensitive, trimmed) and `Model` matches a registry body or a Sony model string. A file that satisfies neither is **other**. Hasselblad rebadges of Sony bodies (Lunar, Lusso, Stellar, HV) keep the rule they have today (`is_sony_family`, `metadata.rs:579`). `looks_like_sony` (`metadata.rs:435`) stays the ARW test; a DNG gets its own function so the ARW path cannot be loosened by accident.

**A file that is both.** If `Make` says Sony but the raw data are not CFA (a converter's "lossy" LinearRaw output), the file is a Sony photo for identity but takes the LinearRaw reader (§7.2) and the matrix route, because the registry's profile needs the mosaic the camera recorded (§4.3).

## 4. The Sony route

### 4.1 The maker note in `DNGPrivateData`

Adobe's converter writes a private block whose tag 0xC634 holds `Adobe\0` and sub-blocks. The one called `MakN` carries the maker note of the original file. Verified on a public Canon converter sample (2026-12-16): the bytes are `Adobe\0MakN`, a 4-byte big-endian length (68,546 there), a byte-order mark (`II`), then the maker note's data, whose offsets are relative to the block and not to the file. For Sony the layout is **inferred, not confirmed** (no Sony converter file was available to the study); DN-H2 provides them. The reader:

1. finds `Adobe\0` and walks the sub-blocks (4-character name, 4-byte big-endian length, data), refusing a length beyond the block;
2. takes `MakN`, reads the byte-order mark and the first 4 bytes of its length, and treats the rest as a TIFF-like maker-note directory with offsets rebased to the block;
3. reads tag 0xB001 (the Sony model ID, an inline SHORT) and ISO (0x9204-family tags are in the Exif IFD, not here), and nothing else from it in the first release.

Everything that fails to parse is a **miss**, not an error: the file falls back to the model string. A miss is logged at debug level only (no output of the kind that would change a byte).

### 4.2 Which Sony tables survive

The ARW path reads black and white levels, white balance, lens tables and the tone curve from Sony tags in the raw IFD and the SR2 private data. A converter file has the DNG equivalents (`BlackLevel`, `WhiteLevel`, `AsShotNeutral`) and may carry the Sony tables in `MakN` and, for older bodies, an `SR2 ` block. The rule is **DNG tags first for levels and white balance** (they are what the converter's data are consistent with), **Sony tables from `MakN` or `SR2 ` for lens data when they parse and are complete**, else the file has no lens data from us (§8).

### 4.3 Which files take the registry path

Only a CFA DNG whose mosaic the camera recorded: compression 1 (uncompressed), 7 (lossless JPEG) or, for completeness, 8 (Deflate). A LinearRaw (demosaiced) DNG from a Sony body goes through the matrix route with the body's identity kept for noise priors and the camera card, and the camera card says that the photo was demosaiced by the converter.

### 4.4 The equivalence rule

For a converter DNG made from an ARW and opened as a Sony photo, the decoded **raw samples after levels and crop** are the ARW's samples, and the render is the ARW's render within a tolerance the owner sets (§15). The tolerance is needed because the converter may rescale levels, crop to its `DefaultCrop` and write its own `AsShotNeutral`; every one of those is read from the DNG tags and is a difference in the *input*, not in our processing. Where the converter embeds the original ARW (`OriginalRawFileData`, tag 50828, chapter 3 of the specification: zlib blocks of 64 KB), the first release does **not** extract it (Q10).

### 4.5 Registry and stand-ins

A registry body (`ym-profiles` `body_by_model_id`, `registry.rs:666`, or `body_by_model_string`, `registry.rs:673`) renders with its profile and white scale, as it does for its ARW. A Sony body without an entry uses the A7R IV profile and a white scale of `[1, 1, 1]`, as it does for its ARW (`docs/03`). No new registry rows.

## 5. The matrix route

A DNG that is not from a Sony body is a **linear camera RGB image with a colour description in the file**. The route converts that description to the working space and skips the sensor map (C2) and the ARRI CCT matrices (C5), which belong to the cinema sensor emulation and need spectral data we do not have for it.

### 5.1 What the file gives

| Tag | Role |
|---|---|
| `ColorMatrix1`, `ColorMatrix2` (0xC621, 0xC622), `CalibrationIlluminant1/2` (0xC65A, 0xC65B) | XYZ to camera RGB at two illuminants (the colour matrices go from XYZ in D50-relative terms, as the specification defines) |
| `CameraCalibration1/2` (0xC623, 0xC624) | per-unit correction, interpolated like the colour matrix |
| `AnalogBalance` (0xC627) | diagonal, gain applied in the camera before the matrices |
| `AsShotNeutral` (0xC628) | the camera RGB of the white the photographer's white balance chose; or `AsShotWhiteXY` (0xC629) |
| `ForwardMatrix1/2` (0xC714, 0xC715) | camera RGB (white-balanced) to XYZ D50, preferred when present |
| `BaselineExposure` (0xC62A), `BaselineExposureOffset` | informational (§5.7) |
| `ProfileHueSatMapData`, `ProfileLookTable`, `ProfileToneCurve`, `ProfileGainTableMap` | Adobe's rendering recipe; **ignored** (§5.9) |

A file with neither `ColorMatrix1` nor `ForwardMatrix1` is refused: "This DNG has no colour information. Yellowmoon can't place its colours."

### 5.2 The calibration illuminants and the interpolation

Let `T1` and `T2` be the colour temperatures of the two calibration illuminants (EXIF `LightSource` codes: 17 standard light A 2856 K; 18 B 4874 K; 19 C 6774 K; 20 D55 5503 K; 21 D65 6504 K; 22 D75 7504 K; 23 D50 5003 K; unknown or 255 is read from `CalibrationIlluminant` temperature if the file gives it, else the file is treated as single-illuminant). Order them so `T1 < T2`. For a temperature `T`:

```
a(T)  = (1/T - 1/T2) / (1/T1 - 1/T2)            clamped to [0, 1]
CM(T) = a(T) CM1 + (1 - a(T)) CM2
CC(T) = a(T) CC1 + (1 - a(T)) CC2               (identity when absent)
FM(T) = a(T) FM1 + (1 - a(T)) FM2               (when present)
```

The interpolation is linear in inverse temperature, which is what chapter 6 of the specification says; outside `[T1, T2]` it holds the nearest matrix. A file with one illuminant uses that matrix at every temperature.

### 5.3 The CCT of the white, by iteration

The specification's rule, implemented as it is. Given a camera neutral `n` (the white, in camera RGB, `AsShotNeutral` or the one our white balance produces, §5.4) and `AB = diag(AnalogBalance)`:

```
T0 = 5000 K                                       (any start; the result must not depend on it)
repeat up to 20 times:
    XYZtoCamera = AB · CC(T) · CM(T)
    XYZ  = inverse(XYZtoCamera) · n
    (x, y) = chromaticity of XYZ
    T'  = CCT(x, y)                               (Robertson's method; our own implementation)
    stop when |T' - T| < 1 K;  T = T'
T = clamp(T, 1500 K, 20000 K)
```

Cheap and deterministic: the loop is in `f64`, a fixed iteration cap, no early exit that depends on the machine. If it does not converge (it can oscillate when the neutral is far from the locus) the result is the mean of the last two values and the photo gets the note "The light in this file is unusual. Its colours may be off." The tint (Duv) of `(x, y)` is kept as the Duv of the readout (`docs/02`, "Camera RGB ↔ CCT and Duv").

### 5.4 White balance and where the neutral comes from

The pipeline balances the mosaic with `g0 = 1 / w_scene_initial` (`docs/02` C1) and keeps a residual `g_res`. For the matrix route `w_scene_initial` is the file's neutral:

```
n_file  = AsShotNeutral                           (a neutral, so a gain is 1/n_file)
w_scene = n_file / n_file[G]                      (green = 1)
g0      = 1 / w_scene
```

If only `AsShotWhiteXY` is given, `n_file = XYZtoCamera(T) · XYZ(xy)` at the iterated temperature (one pass). If neither is given, the file is read as D50 (`n_file` from `XYZtoCamera(5003 K) · XYZ_D50`) and the camera card says "No white balance in this file."

Auto, Pick white, the light presets and the Kelvin and tint sliders all produce a **camera neutral** in the end (that is how they work today for the profile's locus, `docs/02` C1). In the matrix route they produce it the same way and the matrix route turns it into a temperature and a tint through §5.3. The *scale of the locus* section of `docs/02` does not apply: there is no locus; the readout is the CCT of §5.3. The light presets (daylight, shade, tungsten and so on) are written in Kelvin, so a preset converts a temperature to a neutral by the inverse of §5.3: `n = XYZtoCamera(T) · XYZ(T on the locus)`. The illuminant estimator (`docs/02`, "Illuminant estimate") is trained per profile and **is not used**; Auto white balance for a matrix-route file starts from `AsShotNeutral`. The first release has no estimator for these files: Auto is the as-shot white, and Pick white and the sliders work as for any photo (Q8).

### 5.5 The matrix

For a neutral `n` and the temperature `T` of §5.3:

```
without ForwardMatrix:
    C2X_scene = inverse(AB · CC(T) · CM(T))                    camera RGB to XYZ of the scene
    A         = CAT(white(x, y) -> D65)                        Bradford (3 x 3)
    M_route   = M_XYZ→AWG4 · A · C2X_scene
with ForwardMatrix:
    D         = inverse(diag(inverse(AB · CC(T)) · n))
    C2X_D50   = FM(T) · D · inverse(AB · CC(T))
    A         = CAT(D50 -> D65)                                Bradford
    M_route   = M_XYZ→AWG4 · A · C2X_D50
```

`M_XYZ→AWG4` is the inverse of the AWG4 to XYZ matrix of `docs/02` ("Gamuts"; computed from the primaries in `f64`; the white is D65, `x = 0.3127`, `y = 0.3290`). With the balanced mosaic (`g0 · raw`) the neutral `n` maps to `(1, 1, 1)`; `M_route` must therefore send `(1, 1, 1)` to the white of the AWG4 (D65), which the construction guarantees up to the CAT's rounding; the route **scales each row of `M_route` so that `(1, 1, 1)` maps to AWG4 `(1, 1, 1)` exactly**, the same white-preserving rule the sensor map follows (`docs/02` C2). The chromatic adaptation is Bradford (the specification recommends it); the experiment used CAT02 and measured a 0.12 median difference (§16).

### 5.6 Where it enters the pipeline

| Stage | Sony and stand-in photos | Matrix-route photos |
|---|---|---|
| C1 scene light | the profile's locus; Kelvin from the nearest point | `w_scene` from §5.4; Kelvin and tint from §5.3 |
| C2 sensor map | the profile's per-light 3 by 3 | **skipped** |
| C3 to C4 ALEXA white | the target white for the map's light | **skipped** (the matrix white-preserves) |
| C5 ARRI matrix | the 17 CCT matrices, interpolated by mired | **skipped** |
| C5 to C6 | AWG4 | `M_route` (§5.5), then AWG4 |
| exposure and everything after | as is | as is |

The route replaces one block, C2 to C5, by one `3 × 3`. The matrix is applied per frame as a uniform: the device kernel has a flag (as `NODE_REMOVAL` is a flag) that swaps the sensor-map and ARRI-matrix evaluation for one matrix multiply. The CPU reference is `ym_color::dng_matrix`, with a parity test against the kernel (`f64` on the CPU, `f32` on the device, the bound stated in the test).

### 5.7 Exposure and `BaselineExposure`

Auto exposure's constant `CAMERA_GAIN_EV = +1.11` was measured from Sony JPEG engines on nine Sony bodies (`docs/02`, "Auto exposure"). It is **not measured for any other maker**. For a matrix-route file the estimate is the same and is labelled so. `BaselineExposure` is the file's own statement of how far to lift the raw for a pleasant default (in stops; often +0.3 to +1.0 in converter files). Two rules, both owner choices (Q5):

- **Recommended:** keep the constant. It keeps one number for every photo and `BaselineExposure` is a renderer-specific hint. The *Before* view (§5.8) uses `BaselineExposure` instead of the constant, so it shows "the file's own" default.
- Alternative: `EV_auto = clamp(BaselineExposure + k, −3, +3)` with `k` fitted; needs a corpus and a gate, and the constant would no longer be one number.

### 5.8 Labelling and the Before view

The camera card says, for a matrix-route photo: "{Make} {Model}. Colours come from the matrices in the file." (the wording of a stand-in today is in `docs/11`; the same pattern, different words). The Kelvin readout works as for other bodies. **No claim of emulation accuracy** is made.

The Before view (`docs/02`, "The Before view") is "the photo as the camera would render it by default". For the matrix route it is the file's matrix to linear Rec.709, `BaselineExposure` in place of `CAMERA_GAIN_EV`, and the same per-channel tone curve (Sony's JPEG engine, labelled in the card: "Before shows a generic camera rendering"). Its `CM` is the interpolated `CM(T)` at the as-shot temperature, and the as-shot gains are `AsShotNeutral`'s.

### 5.9 What is ignored

`ProfileHueSatMapData`, `ProfileLookTable`, `ProfileToneCurve`, `ProfileGainTableMap(2)` and `ProfileEmbedPolicy` are Adobe's rendering recipe for the file. Yellowmoon renders its own tone and colour, so they are ignored. The camera card does not mention them. Deliberately: the file's `DefaultBlackRender` and `ProfileLookTableEncoding` are never read.

### 5.10 The stand-in alternative (route A of the experiment)

Q1 asks whether CFA files of ordinary Bayer bodies should take the A7R IV stand-in instead of §5.5. It would work as `docs/03` "White scale of stand-in bodies" does, with the scale derived from the file's D65 matrix (reference (b)):

```
w_body_d65 = inverse(AB · CC2 · CM2) · (1, 1, 1)^T   up to scale, G = 1     (the body's raw white under D65)
white_scale = w_profile_d65 / w_body_d65                                      (the profile's D65 locus point)
```

and every place `white_scale` acts (the table in `docs/03`) stays as it is. The CCT and the matrix interpolation of §5.2 and §5.3 are still needed (for the Kelvin readout and for the matrix route on other files), so the two routes share the code. The experiment (§16) shows the scale itself barely matters (it moves the Kelvin read a median 8 mired); what matters is that the map and the ARRI matrix are the cinema-emulation's.

## 6. Refusals

A file is refused, with a sentence and no partial render, when:

| Case | How it is found | Sentence |
|---|---|---|
| X-Trans (6 by 6) | `CFARepeatPatternDim` is 6 by 6, or a Fujifilm make with a mosaic that is not 2 by 2 | "This photo uses a colour filter Yellowmoon can't read (Fujifilm X-Trans). Open it as a Fujifilm raw in another program, or export a TIFF from there." |
| Quad Bayer or other non-2 by 2 | `CFARepeatPatternDim` is not 2 by 2 | "This photo uses a colour filter pattern Yellowmoon can't read." |
| Four colours (RGBE, CMYG, RGBW) | `CFAPlaneColor` has other than the three planes 0, 1, 2 | the same sentence as Quad Bayer |
| `PhotometricInterpretation` neither 32803 nor 34892 | the raw IFD | "This DNG holds a picture that is not a raw. Yellowmoon needs a raw file." |
| No colour information | §5.1 | as in §5.1 |
| Our own export | `UniqueCameraModel` = "Yellowmoon AWG4" or `ym:PipelineVersion` in the XMP (§10) | "This DNG was made by Yellowmoon. Open the original raw instead." |
| Compression we do not read (lossy JPEG on a CFA, or an unknown code) | §7 | "This DNG uses a compression Yellowmoon can't read." |
| Floating-point or 32-bit samples | `SampleFormat` 3 or `BitsPerSample` 32 | "This DNG stores its pixels in a format Yellowmoon can't read." |
| Transparency or depth-only IFD | `NewSubFileType` not 0 | the file's raw IFD is chosen first; only a file with none is refused |

**The fallback that must go.** `cfa_pattern` falls back to RGGB when it cannot parse the pattern (`crates/ym-raw/src/metadata.rs:995`, `parsed.unwrap_or(CfaPattern::RGGB)`). That fallback is correct for an ARW whose pattern tag is missing and wrong for a DNG, where a missing or odd pattern means a layout we do not know. The DNG reader reads `CFAPattern` (0x828E) with `CFARepeatPatternDim` (0x828D) and `CFAPlaneColor` (0xC616) and returns an error for anything but the four 2 by 2 orders of R, G, B (RGGB, GRBG, GBRG, BGGR). The ARW path keeps its fallback; the code that calls it takes the strict form for DNGs. A test feeds a 6 by 6 and a 2 by 4 pattern, and asserts the sentence.

## 7. Decoding

### 7.1 Container

Classic TIFF (little or big endian), as the repository's `tiff.rs` reads (magic 42 checked at line 479). BigTIFF (magic 43) is not part of the DNG specification and is refused. SubIFDs (tag 330) are walked to find the raw IFD; the picture with `NewSubFileType` 0 and the largest area is chosen. A file with `NewSubFileType` 65537 or other reduced-resolution pictures keeps them for thumbnails (the preview finder, `find_preview`, is generic).

### 7.2 CFA and LinearRaw

- **CFA** (photometric 32803): `SamplesPerPixel` 1, a 2 by 2 pattern. The mosaic path as it is.
- **LinearRaw** (photometric 34892): `SamplesPerPixel` 3 (or 1 for monochrome, refused here), already demosaiced, in camera RGB. It enters the existing `Layout::Ycbcr` ("reduced") entry of `layout.rs` (`DecodeKind`, line 294) with black and white levels in the order R, G, G, B of that path. The demosaic and denoise stage is skipped; the joint demosaic and denoise network is not run. The matrix route is the only route for these files.
- **Monochrome** DNGs (a Leica Monochrom, one sample, no CFA tag): refused with "This DNG is black and white. Yellowmoon can't render it yet." The matrix route needs colour.

### 7.3 Compression

| Code | Name | Reader |
|---|---|---|
| 1 | uncompressed | 8, 10, 12, 14 or 16 bits per sample, in the file's byte order; `FillOrder` 1 only |
| 7 | lossless JPEG (ITU T.81 lossless, process 14) | our decoder, `crates/ym-raw/src/decode/ljpeg.rs`, 2 to 16 bits, 1 to 4 components, predictors 1 to 7, restart intervals; streams in a DNG usually have **two** components of half width (the pairs of CFA samples) or three for LinearRaw; the reassembly differs from the Sony tiles and is new |
| 8 | Deflate (zlib) | `flate2` (MIT OR Apache-2.0), with the predictor of `Predictor` 2 (horizontal difference) and 3 (floating point, refused as §6 says) and 34892 to 34895 for the DNG 1.4 byte-delta variants when `SampleFormat` is integer |
| 34892 | lossy JPEG (DNG 1.4, 8-bit LinearRaw, the specification allows it only for 8-bit data and masks) | `zune-jpeg` 0.5 (already a dependency, SIMD off) |
| 52546 | JPEG XL (DNG 1.7.0.0) | `jxl-oxide` 0.12 (MIT OR Apache-2.0; no libjxl; §12) |

Everything else, including 34712 (JPEG 2000), is refused (§6).

### 7.4 Tiles and strips

`TileWidth`, `TileLength`, `TileOffsets`, `TileByteCounts` or `RowsPerStrip`, `StripOffsets`, `StripByteCounts`. Tiles need not divide the image: edge tiles are padded and cropped. The existing `tile_grid` takes the tile case; strips use the same code path with a tile as wide as the image. The sample limit of the LJPEG decoder (`DEFAULT_MAX_SAMPLES`, 64 Mi samples) is raised for a DNG to the image's size plus a margin, with an upper bound of 1 Gi samples, so a 100 MP strip decodes and a forged header cannot ask for gigabytes. Every length read from the file is checked against the file before use.

### 7.5 Levels

- `BlackLevel` (0xC61A) with `BlackLevelRepeatDim` (0xC619): a per-position black for the repeat; fractional rationals (Pixel files) are kept as `f32` and subtracted after the integer samples are widened. `BlackLevelDeltaH/V` are added. If absent, black is 0.
- `WhiteLevel` (0xC61D): SHORT or LONG, one per sample. The decoder scales the samples to the 0 to 1 range as the ARW path does; the pipeline clips at 1.0 per channel before the gains.
- `LinearizationTable` (0xC618): an index table from the stored value to a 16-bit linear value, applied while decoding (the ProRAW files use it: 12-bit samples to 16-bit linear). The white level is the table's output.
- `ActiveArea` (0xC68D): the rectangle of real pixels, cropped before anything else; the CFA phase moves with its top-left corner (an odd top or left shifts the pattern by one). A test builds both.
- `DefaultCropOrigin` and `DefaultCropSize` (0xC61F, 0xC620): the final crop, read as `crop` today. `DefaultUserCrop` is ignored.

### 7.6 Orientation

`Orientation` (0x0112, exif) as the ARW path reads it (`crates/ym-raw/src/exif.rs`). DNGs from phones carry 6 (rotate 90 degrees clockwise) or 3.

### 7.7 The converter's options

Adobe's converter offers uncompressed, lossless and "lossy" outputs, "linear" (demosaiced) outputs and "embed original raw". The first keeps the mosaic; lossy and linear outputs are LinearRaw (§7.2). The converter writes its own `ColorMatrix`, `AsShotNeutral`, `NoiseProfile` and `BaselineExposure`. A Sony file's maker note is in `DNGPrivateData` (§4.1).

### 7.8 What the decoder never does

It never writes to or beside the input (`AGENTS.md` rule 5); never follows an offset beyond the file; never allocates from an untrusted number without a ceiling (each of the above has one); never uses `unwrap` or `expect` on file data (`AGENTS.md` conventions). A fuzz target, as the ARW one (`fuzz/`), feeds the probe and the decoder with the sample files as seeds (DN-04).

### 7.9 ProRAW and the semantic masks

Apple ProRAW files are LinearRaw (§7.2) with Apple's processing applied before it reaches us (demosaic, noise reduction, local tone mapping via `ProfileGainTableMap`). They decode; the camera card says "Apple has already processed this photo; colour and noise follow its settings." The semantic masks in extra IFDs (sky, skin, hair; `NewSubFileType` 65540, lossy 8-bit JPEG) are read by the probe only to skip them. Using them as node masks is possible and out of scope (Q9).

## 8. Opcodes

`OpcodeList1`, `OpcodeList2` and `OpcodeList3` (tags 0xC51D, 0xC51E, 0xC51F) hold a binary list of opcodes; the lists act at different stages: List 1 on the raw samples as stored, List 2 after linearisation and before demosaic, List 3 after demosaic. A flag, bit 0, marks an opcode **optional**: a reader may skip it. Bit 1 marks it a "preview-skip": not applied for a reduced preview.

| ID | Name | List | First release |
|---|---|---|---|
| 1 | WarpRectilinear | 3 | **ignored**, with the note below |
| 2 | WarpFisheye | 3 | ignored |
| 3 | FixVignetteRadial | 2 or 3 | ignored |
| 4 | FixBadPixelsConstant | 1 | **applied** (replaces a constant value by a neighbour mean) |
| 5 | FixBadPixelsList | 1 | **applied** |
| 6 | TrimBounds | 3 | applied (a crop) |
| 7 | MapTable | 1, 2 or 3 | applied (a lookup per pixel), integer |
| 8 | MapPolynomial | 1, 2 or 3 | applied when the file is a lossy 34892 LinearRaw (it undoes the lossy encoding's gamma); otherwise ignored |
| 9 | GainMap | 2 or 3 | ignored in the first release |
| 10 | DeltaPerRow | 2 | ignored |
| 11 | DeltaPerColumn | 2 | ignored |
| 12 | ScalePerRow | 2 | ignored |
| 13 | ScalePerColumn | 2 | ignored |
| 14 | WarpRectilinear2 | 3 | ignored |

The rule: **an optional opcode we do not apply is skipped without a word**; a **mandatory** opcode we do not apply (flag bit 0 clear) puts the line **"The lens corrections in this file are not applied."** on the camera card, and the file still renders. The reasons for ignoring the lens opcodes are three. First, the repository has its own lens stages (R3 vignetting, R9 distortion, `docs/05`) built on Sony's sampled tables; a mapping layer from opcodes to those stages is the largest single unknown in the study (about 4 days for the Sony converter case and 5 more for a general source) and is better done once the Sony converter files are in hand. Second, ignoring a mandatory warp leaves visible distortion on some drones and phones, and the camera card says so. Third, the opcodes encode the *maker's* lens model, so applying them would quietly give DNG files a lens correction that an ARW from the same body gets from a different source (§19 Q3).

The opcode **reader** is built in DN-05 (the list is parsed, counted, checked for bounds and skipped), so that adding GainMap, FixVignetteRadial and WarpRectilinear as a lens source later is a mapping, not a parser. The camera card shows "Lens data: none read" when it ignores an opcode that a lens-correction setting would use.

## 9. The other per-camera parts

- **Noise priors.** The prior table (`crates/ym-noise/src/priors.rs`) is keyed by Sony model ID; any other string falls to `BodyClass::FullFrame` (line 587), which for a phone sensor is wrong by a wide margin. The estimator fits noise per image and stores nothing (`docs/06`), so the prior only seeds it. For a matrix-route file: keys become maker-qualified (`"Make Model"`), the class comes from the sensor's size (the EXIF crop factor, already used for pixel pitch in `pipeline/raw.rs`), and the file's `NoiseProfile` (tag 51041, pairs `(S, O)` of the model `variance = S · x + O` per channel, in the file's normalised units) seeds the estimator when present, after conversion by the black and white levels. `NoiseProfile` is present in converter files, Pixel, DJI and iPhone files and absent in some Ricoh files; its absence falls back to the class. Nothing is stored (rule 4).
- **Lens data from the file.** §8.
- **Faces, masks, SAM, Relight and the other models** run on the rendered picture and do not depend on the camera. The illuminant models are per profile (`data/models/illum/`) and are not used for matrix-route files (§5.4).
- **The joint demosaic and denoise network** was trained on Sony-like data (`docs/07`). On other Bayer sensors it should behave; on a phone sensor's much smaller photosites it is **not verified**. DN-09's gate measures it on the public Pixel file and reports the number; the classical fallback stays the fallback.
- **Thumbnails and the embedded preview.** `find_preview` is generic. A DNG's preview is a rendered picture, not scene-linear, which is fine for a thumbnail.
- **Pixel pitch for diffraction** (`docs/algorithms/03`) falls back to the EXIF crop factor, as for the unlisted Sony bodies.

## 10. Export from a DNG, and our own export

**Export from a DNG input** is unchanged: JPEG, TIFF 16, PNG 16 and DNG all start from the AWG4 picture the pipeline made. The DNG export (`crates/ym-export/src/dng.rs`) writes LinearRaw AWG4 pixels with `UniqueCameraModel = "Yellowmoon AWG4"` (line 101), copies Make, Model and lens into Exif and writes `ym:` XMP including `ym:PipelineVersion` and `ym:Settings`. A matrix-route input is written like any other; the XMP says nothing new. A converter DNG exported by us has a different `Make` and `Model` in the Exif than the AWG4 profile in the DNG tags, as an ARW export has.

**Re-opening our own export.** The output is already AWG4, display-referred in the sense that the look and the grade are baked in. As a raw it would be graded twice. **Recommended: refuse** (Q2): the probe sees `UniqueCameraModel` "Yellowmoon AWG4" or `ym:PipelineVersion` in the XMP and returns the sentence of §6. Alternative: open it as a picture with the identity pipeline (no grade, no look, no tone), which is a new "open a picture" feature and out of scope.

The file's `ym:Settings` is read by neither route. An album stores paths, not settings of a DNG input beyond what an ARW gets (§11).

## 11. The product's entry points

One list of **supported raw extensions** (`arw`, `dng`) lives in `ym-core` and is used by:

| Site | Today |
|---|---|
| `crates/ym-core/src/session.rs` `is_arw` (line 1148) and `NO_ARW_MESSAGE` (line 143) | the folder walk and `Session::open` |
| `crates/ym-cli/src/inputs.rs:75-78`, `info.rs:441-444`, `crates/ym-core/src/cli_preview.rs:193` | CLI inputs |
| `crates/ym-cli/src/develop.rs:291` | a settings key must end in `.arw`: becomes "a supported raw name" |
| `src-tauri/src/album.rs:26-29` (`OPEN_FILTER_EXTENSIONS`), `commands.rs:102` | the open dialog and the folder text |
| `src/components/useWindowDrop.ts`, `DropZone.tsx`, `src/screens/Start.tsx`, `Header.tsx`, `src/api/openMessages.ts` | the webview: drop, the Start screen, the open sentences |
| `crates/ym-core/src/reference.rs:368-371` | `dng` is listed among raw extensions to reject as a Reference Grade picture; **stays** (a reference is a picture) |

Copy changes: the product sentence in `README.md`, the cask, the About dialog and `docs/00`; the Start screen's "Open a folder of ARW files" becomes "Open a folder of raw files"; the open errors take a neutral not-raw error. A file-type association is **not** registered (`src-tauri/Info.plist` has none and gets none), so Yellowmoon never claims `.dng` from Preview or Lightroom.

`ym render` takes `.dng` files and folders. `ym info` prints the route ("Sony (registry)", "Sony (stand-in)", "Matrix") and the CCT and the opcodes it skipped. The JSON `kind` of a file that is not a supported raw stays `not_arw` for compatibility (the word is retained in the key; the human sentence says "raw").

## 12. Licences and patents

| Item | Licence | Verdict |
|---|---|---|
| Adobe DNG patent licence | royalty-free; "solely to permit the reading and writing of image files that comply with the DNG Specification"; requires "This product includes DNG technology under license by Adobe Systems Incorporated" in source and documentation | **allowed for a reader**: the licence text says a Compliant Implementation "reads or writes" files. The notice is already in `docs/14` and `docs/09`; DN-01 extends the sentence in `docs/14` to name input |
| The DNG specification text | Adobe copyright | we implement from it, never copy it |
| The DNG SDK | permissive, with an indemnity if distributed in a commercial product | **CI oracle only** (`dng_validate` as in `docs/09`) |
| LibRaw, rawler, rawspeed, dcraw, darktable, RawTherapee, the `dng` crate | GPL, LGPL, AGPL | never a dependency (`deny.toml` `[bans]`: `dng`, `rawler`, `rawloader`, `ljpeg`, `jpegxl-rs`); oracles in `tools/oracle` only |
| our TIFF walker and lossless-JPEG decoder | ours | yes |
| `flate2` 1.1.11 | MIT OR Apache-2.0 | yes; already used by `ym-export` with zlib-rs 0.6.10 (Zlib) |
| `miniz_oxide` 0.9.1 | MIT OR Zlib OR Apache-2.0 | yes |
| `zune-jpeg` 0.5.17 | MIT OR Apache-2.0 OR Zlib | yes; already a dependency |
| `jxl-oxide` 0.12.6 and its crates (`jxl-grid` 0.6.2, `jxl-frame` 0.13.3, `jxl-render` 0.12.4, `jxl-color` 0.11.0, `jxl-image` 0.13.0, `jxl-bitstream` 1.1.0, `jxl-threadpool` 1.0.0, `jxl-oxide-common` 1.0.0, `jxl-jbr` 0.2.1) | MIT OR Apache-2.0 | yes. `brotli-decompressor` 6.4.2 (BSD-3-Clause or MIT) is allowed by `deny.toml`. Today `jxl-oxide` is in `Cargo.lock` only through the oracle; it becomes a shipped dependency of `ym-raw` (DN-08) |
| `jpegxl-rs` (a libjxl binding) | GPL-3.0 | forbidden |

Licences were checked on crates.io on 2026-12-16 (versions above). DN-08 re-checks them with `cargo deny check` and records the result. The notice file gets a line per new shipped crate.

## 13. Test data

- **Public DNGs under CC0, fetched, never committed** (`AGENTS.md`). `tools/fetch/` gets a DNG set with SHA-256 pins: native DNGs from other makers (Leica, Pentax, Ricoh, Hasselblad, DJI, a Pixel), the iPhone LinearRaw and JPEG XL samples, and a converter set (one scene in lossless, lossy and uncompressed output). The licences are per file: each is checked and recorded next to its hash. Files that carry a licence other than CC0 or CC BY are not used (`docs/test-photo-sources.md`).
- **Converter files made by the owner (DN-H2, [HUMAN]).** Run Adobe's DNG Converter on a few CC0 Sony ARWs that `tools/fetch/samples.sh` already pins, one each of uncompressed, lossless, lossy and "embed original raw" output, including an ARW 6.0 file if one exists. These give us the Sony `MakN` layout (§4.1), the equivalence gate (§4.4) and the answer to Q10. They are derivatives of CC0 data; whether they may go in a CI bucket is Q7. **No ARW from the owner's own shoots is needed.**
- **Synthetic files.** `testgen` gains a CFA DNG builder (uncompressed and lossless, tiles and strips, an `ActiveArea`, the `MakN` block, every opcode) so that unit, fuzz and golden tests run without a download.
- **Matrices for the experiment** are not test data: they stay outside the repository (§16).

## 14. Determinism

Every route is integer or `f64` on the CPU reference and `f32` on the device (`AGENTS.md` conventions). Lossless JPEG, Deflate and uncompressed decoding are integer. Lossy JPEG with `zune-jpeg` SIMD off is already trusted for the Reference Grade pictures. **JPEG XL decoding uses floating point**; bit-identity between the Apple-silicon and Intel slices of the universal binary is not guaranteed. DN-08 decodes each JPEG XL sample on both slices and compares the integer output; **if they differ, JPEG XL stays out of the first release** and the file is refused with the sentence for an unknown compression (§6). The CLI and the app share the decoder, so their exports are bit-identical for the same file (`src-tauri/tests/app_cli_parity.rs`). A golden entry per DNG route is added (DN-10) and every existing hash stays as it is.

## 15. Gates

Numbers marked **(proposed)** need the owner's agreement; nothing here loosens an existing gate.

| Gate | Check | Number |
|---|---|---|
| G1 | decoded samples against LibRaw and rawler on every public DNG, after levels, crop and orientation | 0 differences (proposed) |
| G2 | converter DNG against its ARW (§4.4): decoded samples after levels and crop | identical; the render within the median CIEDE2000 of the same photo exported twice (proposed 0.05) |
| G3 | the matrix route against the DNG SDK's own rendering (`dng_validate`) of a public non-Sony file, white-balanced, neutral patches | median CIEDE2000 of the neutral axis under 0.5 (proposed): it must send the white to the white |
| G4 | the experiment's numbers reproduce (harness, §16) | the table of §16 within 0.05 (proposed) |
| G5 | white placement against `AsShotNeutral` on at least five makers | reported, not gated |
| G6 | `ym` and the app give bit-identical exports for a DNG | exact |
| G7 | refusals: X-Trans, a 2 by 4 CFA, a four-colour file, our own export, a file with no matrix | the sentence of §6 each |
| G8 | JPEG XL: the Apple-silicon and Intel slices decode to the same integers | exact (§14) |
| G9 | a fuzz run of the probe and the decoder for the CI budget | no panic, no hang, no allocation over the ceiling |
| G10 | `cargo deny check`, fmt, clippy `-D warnings`, `cargo test --workspace`, `npm test`, `npm run build`, e2e | pass |
| G11 | the joint demosaic and denoise network on the public Pixel (binned Bayer) file against the classical fallback | reported |

## 16. The experiment (2026-12-16)

The full method and tables are in `research/dng-colour-routes-2026-12-16.md`; the harness is `training/other_makes/dng_routes.py` and its numbers `research/dng-colour-routes/*.csv`. It scores each route against the cinema sensor's own rendering (CIEDE2000, 138 patches, nine lights) on the bodies with published curves, using the bodies' published DNG colour matrices read from a path at run time. No matrix is in the repository and nobody measured anything.

Pooled medians over the 37 non-Sony bodies (median / p95): own curves 0.59 / 2.12; **A7R IV stand-in with a white scale (route A) 1.59 / 4.35**; nearest Sony profile (B) 1.99 / 5.46; **the file's matrices (route C) 2.36 / 5.35**; exact colorimetry (the floor) 1.82 / 4.69. Per maker, A against C: Canon 1.66 against 2.17, Nikon 1.27 against 2.31, Fujifilm 1.61 against 3.65, Panasonic 2.01 against 2.77, Hasselblad 1.73 against 4.58. A beats C on 31 of 37 bodies. Sony bodies on the matrix route would be 2.97 against 0.51 for their own curves: decision 1 (§2) is strongly supported.

Caveats (full list in the report): the target is the curves' rendering, and a published matrix may be nearer the truth than the curves are; about 0.9 of C's gap is the published-matrix-against-curve mismatch (matrices fitted from the curves give 1.42) and cannot be split without captures; no phone or LinearRaw sensor has curves, so A against C is untested there; the old Canon and Nikon table in `research/canon-nikon-curves/` is stale (it predates the hue-push moves of 2026-10-25 and 26).

## 17. Phases

Estimates are agent-days on the scale of the ARW effort, plus or minus 35 %, re-derived from the study's list after the owner's decision removed the Sony-only reduction. They assume Q1's recommended default.

| Phase | Work | Days |
|---|---|---|
| 0 | this spec; edits to `docs/00`, `02`, `03`, `14`, `15`; the owner's answers | done in this branch; 0.5 to apply the answers |
| 1 | the central extension list and the neutral error kind (DN-02); the DNG probe and container reader, strict CFA, levels, `ActiveArea` and orientation (DN-03); fuzz and the synthetic builder (DN-04); the opcode reader and the cheap opcodes (DN-05) | 12 |
| 2 | the Sony route: `MakN`, registry lookup, equivalence gate (DN-06) | 4 (needs DN-H2) |
| 3 | the matrix route: CCT iteration, interpolation, `M_route`, white balance, device flag, Before view, labelling (DN-07) | 8 |
| 4 | the other decoders: Deflate, lossy JPEG, LinearRaw, JPEG XL with its determinism test (DN-08) | 7 |
| 5 | noise priors for non-Sony files, lens card text, the UI and CLI copy (DN-09) | 5 |
| 6 | fetch set, oracle, golden entries, gates, STATUS (DN-10) | 5 |
| Optional | GainMap, FixVignetteRadial, WarpRectilinear as a lens source (DN-11) | 9 |
| Optional | own profiles for makers with published curves (phase 4 of the study; `research/canon-nikon-curves-2026-10-19.md`) | 12 and training time, not in this plan |

**About 41 agent-days for the planned work** (the study counted 51 with the opcode mapping and the mask work; both are optional here). If Q1 is answered "stand-in", DN-07 grows by about 3 days (the white scale and the stand-in plumbing) and the matrix route stays for LinearRaw files.

## 18. Risks

1. **Converter files may lose Sony data.** The maker note's offsets may point outside its block; ExifTool warns that the converter mishandles this for some Sony notes. Mitigation: model-string fallback, DN-H2 early, a time-box.
2. **Quiet wrong colour.** The RGGB fallback (§6), the CFA phase after `ActiveArea`, and unmeasured colour for other sensors. Mitigation: strict readers, tests for each, the label.
3. **The matrix route is visibly worse than the stand-in for most Bayer bodies (§16).** Mitigation: Q1; the two routes share their code.
4. **Phones differ most:** tiny photosites, in-camera noise reduction, Apple's processing. Mitigation: label, no promise; the phone files are a separate phase.
5. **JPEG XL on the two architectures (§14).** Mitigation: the test, then refuse.
6. **Product identity.** The About, README and cask text say "Sony". `docs/14` rule 6 governs trademark wording for other makes (Q6).
7. **Test-file hygiene.** the licences of public sample sites are per file; converter files are not in raw.pixls.us.
8. **A converter's colour matrix is Adobe's, not the maker's.** For a Sony converter file the registry's profile applies, so this matters only for bodies without a registry entry.
9. **The scope creeps toward four thousand cameras.** The route is the same for all; no per-camera work is promised.

## 19. Questions for the owner, each with a recommended default

| # | Question | Recommended default |
|---|---|---|
| Q1 | **Which colour route for CFA DNGs from other makers?** Your decision of 2026-12-16 is the matrix route (C). The experiment (§16) found it worse than the A7R IV stand-in with a white scale (A) on 31 of 37 bodies (median 2.36 against 1.59, p95 5.35 against 4.35). | **A for ordinary Bayer (CFA) files, C for LinearRaw, processed and phone files and as the fallback.** Both are spec'd; DN-07 builds C, and A follows if you agree. If you keep C, nothing in §5 changes |
| Q2 | **Re-open Yellowmoon's own DNG export?** | **Refuse** with a sentence (§10) |
| Q3 | **Lens opcodes (GainMap, FixVignetteRadial, WarpRectilinear)?** | **Ignore in the first release;** the reader exists (DN-05), a lens source is DN-11 |
| Q4 | **X-Trans, Quad Bayer and four-colour files: a plain refusal?** | **Yes** (§6) |
| Q5 | **Auto exposure for matrix-route files: the constant +1.11 EV, or `BaselineExposure`?** | **The constant;** `BaselineExposure` only in the Before view (§5.7) |
| Q6 | **Product sentence and trademark line.** "Cinema colour for Sony raw files" becomes? | "Cinema colour for raw files. Made for Sony; other cameras open through the file's own colour matrices." and `docs/14`'s rule 6 list gets the DNG notice; the names of makers appear only as facts ("Opens DNG files from other cameras") |
| Q7 | **May the owner-made converter files go in a CI bucket?** They are derivatives of CC0 ARWs. | **Yes, if Adobe's terms for the converter's output allow it; otherwise the equivalence gate (G2) runs locally by the owner and its numbers are reported** |
| Q8 | **An illuminant estimate for non-Sony files?** | **No:** `AsShotNeutral` and the presets only; the estimator is trained per profile |
| Q9 | **Apple ProRAW and its semantic masks?** | **Decode and label; ignore the masks** |
| Q10 | **A converter DNG as the road for ARW 6.0 (A7 V, A7R VI)?** If Adobe's converter reads those files and keeps the mosaic, a one-line note in the open error ("Convert to DNG first") would give those bodies a way in. | **Check at DN-H2; if it works, add the line; do not extract `OriginalRawFileData`** |
| Q11 | **CAT for the matrix route: Bradford (the specification's) or CAT02 (what the experiment used)?** | **Bradford;** the experiment's difference is 0.12 in the median |
| Q12 | **Gate numbers (§15)** | **As proposed** |
| Q13 | **Own profiles for makers with published curves** (Canon, Nikon, Fujifilm GFX, Hasselblad, Panasonic): later? | **Not in this plan;** the experiment shows a body's own curves reach 0.59 against 1.59, so it is the largest colour gain, but it needs the owner's ruling on the sensor-map gate failures and on non-Sony names |

## 20. Claims checked from the study

The study (2026-12-16) is the source of the file-format facts below. I checked each against the repository or the sources named; where it was wrong or loose the line says so.

- `metadata.rs:398-400` rejects any file with `DNGVersion`: **confirmed**.
- `metadata.rs:435` `looks_like_sony`: **confirmed**.
- The silent CFA fallback: the study cited line 980; **the line is 995** (`parsed.unwrap_or(CfaPattern::RGGB)`), as the owner's brief says.
- `raw_ifd_params` at `metadata.rs:642` accepts any compression with photometric and samples read from the IFD: **confirmed**; the study's claim that it accepts only a one-sample CFA IFD, 3-sample YCbCr and ARQ is how `classify` (line 765) then uses it.
- `layout.rs:294` `DecodeKind`: **confirmed**. `tiff.rs` classic TIFF only (magic 42 at line 479): **confirmed**.
- `detect.rs:106` `is_sony`; `registry.rs:666, 673`: **confirmed**.
- `priors.rs` falls to `BodyClass::FullFrame`: **confirmed**.
- `deny.toml` bans `dng`, `rawler`, `rawloader`, `ljpeg`, `jpegxl-rs` and `tools/oracle` is outside it: **confirmed**.
- `zune-jpeg` 0.5 is already a dependency (ym-core, ym-agents, ym-color, ym-ml) and `flate2` 1.1 with zlib-rs is in ym-export: **confirmed**. `jxl-oxide` is in `Cargo.lock` only through the oracle: **confirmed**.
- Licences of the crates in §12: **confirmed** on crates.io, 2026-12-16.
- The Adobe patent licence covers reading: **confirmed** from the licence text (royalty-free; "reads and/or writes"; a Compliant Implementation "reads or writes computer files").
- The Sony maker note lives in `Adobe\0MakN`: **confirmed on a Canon converter sample** (`Adobe\0MakN`, length 68,546, byte order `II`); **not confirmed for Sony**.
- JPEG XL needs DNG 1.7.0.0; compression 34892 (lossy) is for 8-bit LinearRaw and masks: **confirmed** in the specification text.
- The interpolation and the iteration of §5.2 and §5.3: **read in the specification (chapter 6), implemented in the harness** and checked against curve-fitted matrices (§16).
- "Adobe's converter keeps `Make`, `Model`, Exif": **confirmed on the Canon sample**; for Sony it is expected.
- "`OriginalRawFileData` is off by default": **not verified**.
- "Adobe's converter reads ARW 6.0": **not verified** (Q10).
- "Phone sensors have no published curves": **confirmed** in the rawtoaces data listing the repository pins.

## 21. Decisions made while writing

- A DNG reader's strictness (§6, §7.5) is stricter than the ARW reader's: a missing CFA pattern is a refusal, not RGGB.
- The matrix is re-normalised so that `(1, 1, 1)` is white, as the sensor map is, so a white-balanced neutral is neutral whatever the file's matrices say (§5.5).
- A Sony DNG whose mosaic the converter demosaiced is a Sony photo for its name and noise and a matrix-route photo for its colour (§3).
- The Before view of a matrix-route file uses `BaselineExposure`, not the Sony constant (§5.8).
- The experiment's CAT is CAT02 and the spec's is Bradford; the difference is measured (§16).
