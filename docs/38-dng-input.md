# 38 · DNG input

Yellowmoon opens DNG raw files, every kind the DNG specification allows. A DNG from a Sony body goes through the pipeline exactly as its ARW would. Any other DNG is a linear raw whose own colour matrices take it to the working space; the rest of the pipeline is unchanged. Nothing new is measured and nothing new is shipped as colour data.

**Status: decided (owner, 2026-12-16; §19), not built.** The plan is in milestone DN of `docs/15-milestones.md`. Branch of the plan: `dn-01-dng-plan`. The experiment behind the colour route is `research/dng-colour-routes-2026-12-16.md`; the converter files study is `research/dng-converter-files-2026-12-16.md`. The study that started the plan is not in the repository; its claims are checked in §20.

**In short.**

- **Two routes.** A DNG that is identifiable as from a Sony body (and is not our own export) is decoded and rendered exactly as its ARW (§4). **Every other DNG goes through the matrix route** (§5): camera colours to XYZ by the file's own matrices, then the published XYZ-to-AWG4 matrix, then the pipeline as it is. The owner chose this over the A7R IV stand-in, which measured better; the stand-in stays in §5.10 as a measured alternative and is not built.
- **Any layout the DNG specification allows** (§6): 2 by 2 Bayer and its relabelled variants (RYYB), X-Trans, Quad Bayer and other block mosaics, four-colour mosaics (RGBE, CYGM, CMYG, RGBW), staggered layouts, LinearRaw with one to four planes, monochrome. Bayer keeps its adaptive ratio demosaic. Every other mosaic goes through one new generic demosaic of our own, a linear reconstruction whose filters are computed from the file's own matrices and a fitted prior (§6.4). The few cases we cannot render are listed in §6.6.
- **Decoding is ours.** Our own TIFF walker and lossless-JPEG decoder, `flate2` for Deflate, `zune-jpeg` for lossy JPEG, `jxl-oxide` for JPEG XL, integer and floating-point samples, tiles, strips, planar and chunky (§7, §12). No GPL, LGPL or AGPL code; the DNG SDK, LibRaw and rawler stay test oracles in CI.
- **The file's lens and sensor opcodes are applied** (§8): GainMap, FixVignetteRadial, WarpRectilinear, WarpFisheye and the rest, each at the stage where the DNG specification puts it, with one rule against correcting twice.
- **Yellowmoon's own DNG export re-opens** as a plain linear DNG with no make: the matrix route, never the Sony route (§10).
- **Nothing is saved, nothing is sent.** Originals stay read-only, no sidecar, no network (`AGENTS.md` rules 4, 5, 7).
- **Not in this plan:** extracting the original ARW that a converter can embed (§4.4), our own spectral profiles for other makers (V2, §17), Apple ProRAW's semantic masks (ignored, §7.9), an illuminant estimator for non-Sony files, a "convert to DNG first" line for ARW 6.0 bodies, and any change to the product sentence (§19, answers 6, 8, 10, 13).

## 1. What and why

**The request (owner, 2026-12-16; "DMG" read as DNG).** Yellowmoon should open DNG files. Sony bodies keep their own treatment; other makers get a plain matrix route. On 2026-12-16 the owner widened it: any DNG, every layout.

**Why it matters.**

- Many photographers keep DNGs: a converter's output, a Leica, Pentax, Ricoh, Hasselblad, DJI, Fujifilm or Pixel file.
- `docs/00` listed "Non-Sony raw files" as out of scope. DNG input is now in scope; other raw formats (CR3, NEF, RAF and the rest) stay out.

**What does not change.** The look of a Sony photo, the registry, the spectral profiles, the sensor map and the ARRI matrices. A DNG from a Sony body is the same bits in the pipeline as its ARW (§4.4). The product sentence, README, About and cask text stay as they are (§19, answer 6).

## 2. Decisions

1. **Sony DNGs are Sony photos (owner, 2026-12-16).** A DNG identifiable as from a Sony body goes through the existing pipeline exactly as its ARW would. Registry bodies use their spectral profiles; other Sony bodies use the existing stand-in mechanism. It is identified from `Make` and `Model` and from the Sony maker note that Adobe's converter keeps in `DNGPrivateData` (§4.1).
2. **Any other DNG goes through the matrix route (owner, 2026-12-16, answer 1).** Camera colours to XYZ by the file's own matrices (`ColorMatrix1` and `ColorMatrix2` interpolated by the white's CCT as in chapter 6 of the DNG specification, with `CameraCalibration`, `AnalogBalance`, `AsShotNeutral`, `ForwardMatrix` and `ReductionMatrix` where present), then the published XYZ-to-AWG4 matrix already in the repository, then the unchanged rest of the pipeline. No spectral emulation. The photo is labelled as stand-ins are today. Nothing new is shipped or measured. The A7R IV stand-in is **not built**.
3. **Data rule (V1).** The route uses numbers that are in the file. We ship no table of other makers' matrices. A harness that compares routes reads published matrices from a path at run time and holds none (§16). The converter files study records presence of tags, never matrix values.
4. **Every layout the specification allows (owner, answer 4).** §6 lists what is read and how it is demosaiced; §6.6 lists what is refused and why.
5. **Decoders and the generic demosaic are ours.** §7, §6.4 and §12. Papers may be read; no GPL or LGPL code is read, copied or ported.
6. **Our own export re-opens as a linear DNG with no make (owner, answer 2).** §10.
7. **The file's opcodes are applied, lens ones included (owner, answer 3).** §8.
8. **Bradford** is the chromatic adaptation of the matrix route (owner, answer 11).
9. **Auto exposure uses the constant** `CAMERA_GAIN_EV` (+1.11 EV); `BaselineExposure` is read only in the Before view (owner, answer 5).
10. **No illuminant estimate for non-Sony files** (owner, answer 8): `AsShotNeutral` and the light presets only.
11. **One list of supported extensions** in `ym-core`, used by the session, the CLI, the app's dialog and the webview (§11).

## 3. Detection

A file is a DNG when its first IFD or any raw IFD has `DNGVersion` (0xC612). The check that returns `RawError::NotArw` for it (`crates/ym-raw/src/metadata.rs:398-400`) is replaced by a **kind** the probe returns: `Arw`, `Dng` or `Other`. The error `NotArw` keeps its JSON `kind` string `not_arw` for files that are neither.

The probe reads, from the DNG:

- `Make`, `Model`, `UniqueCameraModel` (tag 0xC614), `DNGVersion`, `DNGBackwardVersion`, `ProfileName` (0xC6F8), `NewSubFileType`;
- the raw IFD: of all IFDs reached through IFD0 and `SubIFDs`, the one with `NewSubFileType` 0 (full resolution, not a reduced picture, mask or depth map) and the largest area whose `PhotometricInterpretation` is 32803 (CFA), 34892 (LinearRaw) or, for a monochrome file, 1 (§6.5);
- `DNGPrivateData` (0xC634) for the Sony block (§4.1);
- the XMP packet (tag 700) for `ym:PipelineVersion`.

**Order of the checks.**

1. **Our own export?** `UniqueCameraModel` is "Yellowmoon AWG4", or `ProfileName` is "Yellowmoon", or the XMP has `ym:PipelineVersion`. If so the file is **Own export**: `Make` and `Model` are ignored, as if absent, and the route is the matrix route (§10). Our export copies `Make` ("SONY") and `Model` into IFD0, so this test must come first.
2. **A Sony photo?** The maker note recovered from `Adobe\0MakN` is a Sony maker note, or `Make` starts with "SONY" (case-insensitive, trimmed) and `Model` matches a registry body or a Sony model string. Hasselblad rebadges of Sony bodies (Lunar, Lusso, Stellar, HV) keep the rule they have today (`is_sony_family`, `metadata.rs:579`). `looks_like_sony` (`metadata.rs:435`) stays the ARW test; a DNG gets its own function so the ARW path cannot be loosened by accident.
3. **Otherwise: other.**

**A file that is both Sony and not mosaic.** If `Make` says Sony but the raw data are LinearRaw (a converter's "linear" or "lossy" output), the file is a Sony photo for identity, noise priors and the camera card but takes the LinearRaw reader (§7.2) and the matrix route, because the registry's profile needs the mosaic the camera recorded (§4.3).

## 4. The Sony route

### 4.1 The maker note in `DNGPrivateData`

Adobe's converter writes a private block in tag 0xC634 that holds `Adobe\0` followed by sub-blocks of a 4-character name, a 4-byte big-endian length and the data. The sub-block `MakN` carries the maker note of the original file: **a 2-byte byte-order mark (`II` or `MM`), a 4-byte original offset, then the maker note**. The byte-order mark is that of the maker note's own directory (the converter files say `II`). **The original offset is big-endian whatever the mark says** (read as little-endian it gives absurd values and most entries fail; read as big-endian every offset of all 90 test files lands inside the note). The offsets inside the maker note are those of the original file, so a reader rebases them by subtracting the original offset (the position the note had in the ARW; 1006 to 5358 in the test files). The block called `SR2 ` carries the Sony SR2 private data of older bodies in the same way.

**What the converter files show** (workflow `dng-convert.yml`, run IDs and per-file numbers in `research/dng-converter-files-2026-12-16.md`; results only, no matrix values): in all nine option sets (default, uncompressed, linear, lossy, embed, old-compatibility, DNG 1.7, JPEG XL, newest-compatibility) and for all ten inputs (90 DNGs, converter 19.0), **the Sony maker note survives**.

- `DNGPrivateData` holds `Adobe\0` with two sub-blocks, `MakN` and `SR2 `, in every file; both lie inside the block.
- Our own walker (no ExifTool) parses the `MakN` note with the original offset applied, with **zero out-of-range offsets** in all 90 files, and finds the Sony model ID (tag 0xB001) equal to the ARW's and to ExifTool's (A1 384, A6000 312, A7 III 363, A7 IV 388, A7R V 390, A7R VI 410, A9 III 392, RX100 VII 374).
- Tags the route needs are present: the model ID and focus location 0x2027 in every file, the enciphered tag 0x9416 on the newer bodies (A1, A7 IV, A7R V, A7R VI, A9 III), tag 0x9405 on the older ones (A6000, A7 III, RX100 VII), and 0x9400, 0x9050, 0x2010 as the ARW path has them. Which of 0x9416 and 0x9405 a file has is the same as in its ARW.
- ExifTool reads every Sony tag of the ARW from the DNG (for example 176 of 176 for the A7 III, 136 of 136 for the A1): nothing is lost in the note.
- ARW 6.0 files (A7R VI, RAW-C and lossless) convert, keep the mosaic as a CFA (RGGB), and carry model ID 410, so a converter DNG is the way into the pipeline for them (§4.6).
- The note is the same for every option set of one input, so the option does not matter for the Sony route.

The reader:

1. finds `Adobe\0` and walks the sub-blocks, refusing a length beyond the block;
2. takes `MakN`, reads the byte-order mark and the original offset, and treats the rest as a Sony maker-note directory with offsets rebased;
3. reads what the ARW path reads from the maker note (`crates/ym-raw/src/makernote.rs`): tag 0xB001 (the Sony model ID, an inline SHORT), the enciphered ISO tables 0x9416 and 0x9405 and the focus location 0x2027 and 0x204A, with the same decipher.

Everything that fails to parse is a **miss**, not an error: the file falls back to the model string. A miss is logged at debug level only (nothing that would change a byte).

### 4.2 Which Sony tables survive

The ARW path reads black and white levels, white balance, lens tables and the tone curve from Sony tags in the raw IFD and the SR2 private data. A converter file has the DNG equivalents (`BlackLevel`, `WhiteLevel`, `AsShotNeutral`) and may carry the Sony tables in `MakN` and `SR2 `. The rule is **DNG tags first for levels and white balance** (they are what the converter's data are consistent with); **lens data from the file's opcodes when it has any (§8.3), else from the Sony tables when they parse and are complete**, else none.

**What the files show.**

- **Lens tables.** The Sony vignetting, distortion and chromatic-aberration tables are in the `MakN` note (and a second copy in `SR2 `), not in the raw IFD. They parse like the ARW's.
- **Opcodes.** A CFA DNG from the default, uncompressed, embed, DNG 1.7, JPEG XL and newest-compatibility sets has one `OpcodeList3` with one `WarpRectilinear` (three planes, centre 0.5, 0.5, tangential terms zero, the planes differ, so the converter folds distortion and chromatic aberration into it). It has **no `GainMap` and no `FixVignetteRadial`**, so vignetting is only in the Sony table. The `-lossy` output (JPEG XL, DNG 1.7, linear) has three `MapPolynomial` in `OpcodeList2` and no warp. The linear and old-compatibility outputs have no opcodes.
- **Against Sony's tables.** The converter's warp is close to the tables but not equal: at our knot radii the green-plane difference to the Sony distortion function is 0.007 to 0.05 of the radius, the red and blue ratios agree with the Sony chromatic-aberration table to about 1e-3. Gate G12 measures what that means in pixels.
- **Rule.** A converter Sony DNG takes distortion and chromatic aberration from the file's warp (the one-source rule, §8.3) and vignetting from the Sony table, because the file has no opcode of that kind. If the person's own lens corrections are on, the warp is not applied twice.
- **Levels, crop, colour.** Black level 512 (1024 for RAW-C and 800 for the RX100 VII), white level 16300 or 16383 (32800 for RAW-C), `DefaultCrop` as the ARW's usable area, `ActiveArea` the full sensor, `BaselineExposure` 0.15 to 0.35 (RX100 VII -0.25, A9 III 0.25). Two calibration illuminants (17 and 21), `ColorMatrix`, `ForwardMatrix`, `CameraCalibration`, `AsShotNeutral`, `AnalogBalance`, `NoiseProfile` present.
- **Options.** Default `-c` is DNG 1.4, lossless JPEG (compression 7), tiles of 256. `-u` is compression 1. `-l` and the old-compatibility set write LinearRaw (34892, compression 7, three planes, black level 2059): the converter demosaiced, so §4.3 sends them to the matrix route. `-lossy` writes LinearRaw with compression 52546 (JPEG XL) and DNG version 1.7; the other `-jxl` and `-dng1.7` options on the lossless CFA output change nothing visible. `-e` adds the digest tag and the original file (size grows by the ARW's).
- **Not tested here.** Whether our decoder's pixels equal the ARW's (gate G2; answered by DN-06, section 25); the licence of a converter's output (nothing is committed).

### 4.3 Which files take the registry path

Only a CFA DNG whose mosaic the camera recorded: compression 1 (uncompressed), 7 (lossless JPEG) or 8 (Deflate). A LinearRaw (demosaiced) DNG from a Sony body goes through the matrix route with the body's identity kept for noise priors and the camera card, and the camera card says that the photo was demosaiced by the converter.

### 4.4 The equivalence rule

For a converter DNG made from an ARW and opened as a Sony photo, the decoded **raw samples after levels and crop** are the ARW's samples, and the render is the ARW's render within the tolerance of gate G2 (§15). The tolerance is needed because the converter may rescale levels, crop to its `DefaultCrop` and write its own `AsShotNeutral`; every one of those is read from the DNG tags and is a difference in the *input*, not in our processing. Where the converter embeds the original ARW (`OriginalRawFileData`, tag 50828: zlib blocks of 64 KB), the first release does **not** extract it.

### 4.5 Registry and stand-ins

A registry body (`ym-profiles` `body_by_model_id`, `registry.rs:666`, or `body_by_model_string`, `registry.rs:673`) renders with its profile and white scale, as it does for its ARW. A Sony body without an entry uses the A7R IV profile and a white scale of `[1, 1, 1]`, as it does for its ARW (`docs/03`). No new registry rows.

### 4.6 ARW 6.0 bodies

An ARW 6.0 file (A7 V, A7R VI) is still not readable as an ARW (`docs/04`). Adobe DNG Converter 19.0 turns it into a readable CFA DNG with the Sony maker note kept (§4.1; both the RAW-C and the lossless file of the A7R VI). The product adds no line about it (owner, answer 10): a person who converts it opens the DNG like any other, as a Sony photo.

## 5. The matrix route

A DNG that is not from a Sony body is a **linear camera image with a colour description in the file**. The route converts that description to the working space and skips the sensor map (C2) and the ARRI CCT matrices (C5), which belong to the cinema sensor emulation and need spectral data we do not have for it.

### 5.1 What the file gives

Let `N` be the number of colour planes (`CFAPlaneColor` count or `SamplesPerPixel`): 3 for most files, 4 for four-colour mosaics, 1 for monochrome.

| Tag | Role |
|---|---|
| `ColorMatrix1`, `ColorMatrix2` (0xC621, 0xC622), `CalibrationIlluminant1/2` (0xC65A, 0xC65B) | XYZ to camera at two illuminants (`N` by 3; the specification defines the XYZ side in D50-relative terms) |
| `CameraCalibration1/2` (0xC623, 0xC624) | per-unit correction (`N` by `N`), interpolated like the colour matrix |
| `AnalogBalance` (0xC627) | diagonal (`N` values), gain applied in the camera before the matrices |
| `AsShotNeutral` (0xC628) | the camera colours (`N` values) of the white the photographer's white balance chose; or `AsShotWhiteXY` (0xC629) |
| `ForwardMatrix1/2` (0xC714, 0xC715) | white-balanced camera colours to XYZ D50 (3 by `N`), preferred when present |
| `ReductionMatrix1/2` (0xC625, 0xC626) | 3 by `N`, for `N` above 3 only (§5.11) |
| `BaselineExposure` (0xC62A), `BaselineExposureOffset` | read for the Before view only (§5.7) |
| `ProfileHueSatMapData`, `ProfileLookTable`, `ProfileToneCurve`, `ProfileGainTableMap` | Adobe's rendering recipe; **ignored** (§5.9) |

A colour DNG with neither `ColorMatrix1` nor `ForwardMatrix1` is refused: "This DNG has no colour information. Yellowmoon can't place its colours." A monochrome DNG needs none (§6.5).

### 5.2 The calibration illuminants and the interpolation

Let `T1` and `T2` be the colour temperatures of the two calibration illuminants (EXIF `LightSource` codes: 17 standard light A 2856 K; 18 B 4874 K; 19 C 6774 K; 20 D55 5503 K; 21 D65 6504 K; 22 D75 7504 K; 23 D50 5003 K; unknown or 255 is read from `CalibrationIlluminant` temperature if the file gives it, else the file is treated as single-illuminant). Order them so `T1 < T2`. For a temperature `T`:

```
a(T)  = (1/T - 1/T2) / (1/T1 - 1/T2)            clamped to [0, 1]
CM(T) = a(T) CM1 + (1 - a(T)) CM2
CC(T) = a(T) CC1 + (1 - a(T)) CC2               (identity when absent)
FM(T) = a(T) FM1 + (1 - a(T)) FM2               (when present)
RM(T) = a(T) RM1 + (1 - a(T)) RM2               (when present)
```

The interpolation is linear in inverse temperature, which is what chapter 6 of the specification says; outside `[T1, T2]` it holds the nearest matrix. A file with one illuminant uses that matrix at every temperature.

### 5.3 The CCT of the white, by iteration

The specification's rule, implemented as it is. Given a camera neutral `n` (the white, `N` values: `AsShotNeutral` or the one our white balance produces, §5.4) and `AB = diag(AnalogBalance)`:

```
T0 = 5000 K                                       (any start; the result must not depend on it)
repeat up to 20 times:
    XYZtoCamera = AB · CC(T) · CM(T)               (N x 3)
    XYZ  = C2X(T) · n                              C2X as in section 5.11 (the inverse for N = 3)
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
w_scene = n_file / n_file[G]                      (G = plane 1 for N = 3, the plane the Bayer path treats as green; else the plane with the largest n)
g0      = 1 / w_scene
```

If only `AsShotWhiteXY` is given, `n_file = XYZtoCamera(T) · XYZ(xy)` at the iterated temperature (one pass). If neither is given, the file is read as D50 (`n_file` from `XYZtoCamera(5003 K) · XYZ_D50`) and the camera card says "No white balance in this file."

Auto, Pick white, the light presets and the Kelvin and tint sliders all produce a **camera neutral** in the end (that is how they work today for the profile's locus, `docs/02` C1). In the matrix route they produce it the same way and the matrix route turns it into a temperature and a tint through §5.3. The *scale of the locus* section of `docs/02` does not apply: there is no locus; the readout is the CCT of §5.3. The light presets are written in Kelvin, so a preset converts a temperature to a neutral by the inverse of §5.3: `n = XYZtoCamera(T) · XYZ(T on the locus)`. The illuminant estimator (`docs/02`, "Illuminant estimate") is trained per profile and **is not used**; there is no estimator for these files (owner, answer 8). Auto white balance for a matrix-route file is the as-shot white; Pick white and the sliders work as for any photo.

### 5.5 The matrix

For a neutral `n` and the temperature `T` of §5.3:

```
without ForwardMatrix:
    C2X_scene = C2X(T)                                          camera (N) to XYZ of the scene (section 5.11)
    A         = CAT(white(x, y) -> D65)                        Bradford (3 x 3)
    M_route   = M_XYZ→AWG4 · A · C2X_scene                     (3 x N)
with ForwardMatrix:
    D         = inverse(diag(inverse(AB · CC(T)) · n))
    C2X_D50   = FM(T) · D · inverse(AB · CC(T))                (3 x N)
    A         = CAT(D50 -> D65)                                Bradford
    M_route   = M_XYZ→AWG4 · A · C2X_D50
```

`M_XYZ→AWG4` is the inverse of the AWG4 to XYZ matrix of `docs/02` ("Gamuts"; computed from the primaries in `f64`; the white is D65, `x = 0.3127`, `y = 0.3290`). With the balanced mosaic (`g0 · raw`) the neutral `n` maps to `(1, …, 1)`; `M_route` must therefore send `(1, …, 1)` to the white of the AWG4 (D65), which the construction guarantees up to the CAT's rounding; the route **scales each row of `M_route` so that `(1, …, 1)` maps to AWG4 `(1, 1, 1)` exactly**, the same white-preserving rule the sensor map follows (`docs/02` C2). The chromatic adaptation is **Bradford** (the specification recommends it; owner, answer 11); the experiment used CAT02 and measured a 0.12 median difference (§16).

### 5.6 Where it enters the pipeline

| Stage | Sony and stand-in photos | Matrix-route photos |
|---|---|---|
| C1 scene light | the profile's locus; Kelvin from the nearest point | `w_scene` from §5.4; Kelvin and tint from §5.3 |
| C2 sensor map | the profile's per-light 3 by 3 | **skipped** |
| C3 to C4 ALEXA white | the target white for the map's light | **skipped** (the matrix white-preserves) |
| C5 ARRI matrix | the 17 CCT matrices, interpolated by mired | **skipped** |
| C5 to C6 | AWG4 | `M_route` (§5.5), then AWG4 |
| exposure and everything after | as is | as is |

The route replaces one block, C2 to C5, by one `3 × N` matrix. The matrix is applied per frame as a uniform: the device kernel has a flag (as `NODE_REMOVAL` is a flag) that swaps the sensor-map and ARRI-matrix evaluation for one matrix multiply (a fourth column is zero for `N = 3`). The CPU reference is `ym_color::dng_matrix`, with a parity test against the kernel (`f64` on the CPU, `f32` on the device, the bound stated in the test).

### 5.7 Exposure and `BaselineExposure`

Auto exposure's constant `CAMERA_GAIN_EV = +1.11` was measured from Sony JPEG engines on nine Sony bodies (`docs/02`, "Auto exposure"). It is **not measured for any other maker**. **Decided (owner, answer 5, option A): a matrix-route file uses the same constant, labelled so.** `BaselineExposure` is the file's own statement of how far to lift the raw for a pleasant default (in stops; often +0.3 to +1.0 in converter files). It is read only for the *Before* view (§5.8). It never moves Auto.

### 5.8 Labelling and the Before view

The camera card says, for a matrix-route photo: "{Make} {Model}. Colours come from the matrices in the file." (the wording of a stand-in today is in `docs/11`; the same pattern, different words). The Kelvin readout works as for other bodies. **No claim of emulation accuracy** is made. A file with no `Make` shows the model alone, or "DNG" when it has neither. An exposure field that is 0 or absent (`FNumber`, `FocalLength`, `ExposureTime`, ISO) is left out of the photo's camera line and `ym info`, never shown as "f/0" (DN-12; the same bug shows today on an ARW from a manual lens).

The Before view (`docs/02`, "The Before view") is "the photo as the camera would render it by default". For the matrix route it is the file's matrix to linear Rec.709, `BaselineExposure` in place of `CAMERA_GAIN_EV`, and the same per-channel tone curve (Sony's JPEG engine, labelled in the card: "Before shows a generic camera rendering"). Its `CM` is the interpolated `CM(T)` at the as-shot temperature, and the as-shot gains are `AsShotNeutral`'s.

### 5.9 What is ignored

`ProfileHueSatMapData`, `ProfileLookTable`, `ProfileToneCurve`, `ProfileGainTableMap(2)` and `ProfileEmbedPolicy` are Adobe's rendering recipe for the file. Yellowmoon renders its own tone and colour, so they are ignored. The camera card does not mention them. Deliberately: the file's `DefaultBlackRender` and `ProfileLookTableEncoding` are never read.

### 5.10 The stand-in alternative (route A of the experiment): measured, not built

**The owner's decision (2026-12-16, answer 1): the matrix route for every DNG not routed to a Sony profile; the A7R IV stand-in is not built.** It stays here with its numbers so the choice can be revisited.

The stand-in would work as `docs/03` "White scale of stand-in bodies" does, with the scale derived from the file's D65 matrix (reference (b)):

```
w_body_d65 = inverse(AB · CC2 · CM2) · (1, 1, 1)^T   up to scale, G = 1     (the body's raw white under D65)
white_scale = w_profile_d65 / w_body_d65                                      (the profile's D65 locus point)
```

and every place `white_scale` acts (the table in `docs/03`) would stay as it is. The experiment (§16) measured both routes against the cinema sensor's own rendering on 37 non-Sony bodies with published curves: the stand-in with a white scale had a median CIEDE2000 of 1.59 (p95 4.35); the matrix route 2.36 (p95 5.35); the stand-in beat the matrix route on 31 of 37 bodies. The scale itself barely matters (it moves the Kelvin read a median 8 mired); what matters is that the map and the ARRI matrix are the cinema emulation's. The owner chose the matrix route knowing these numbers; it needs no sensor data, works for every layout and every number of colours, and says plainly what it is.

### 5.11 More than three colours

For `N = 4` (§6.3) the specification's 3 by `N` and `N` by 3 shapes apply. `XYZtoCamera = AB · CC(T) · CM(T)` is `N` by 3. The camera-to-XYZ matrix is:

```
with ReductionMatrix RM (3 x N):   C2X = inverse(RM · XYZtoCamera) · RM        (3 x N)
without:                           C2X = pseudo-inverse(XYZtoCamera)
                                       = inverse(XYZtoCameraᵀ · XYZtoCamera) · XYZtoCameraᵀ
```

The 3 by 3 inverses are done in `f64` by one fixed elimination order, so the result is the same on every machine. For `N = 3` both give the plain inverse. With `ForwardMatrix` (3 by `N`) the forward form of §5.5 is used and no inverse of a non-square matrix is needed. This is the specification's description read for our own implementation; gate G14 checks it against the DNG SDK's rendering of a synthetic four-plane file. A **monochrome** file (`N = 1`) has no matrices: its one plane is camera RGB `(v, v, v)` and `M_route` is the identity.

## 6. Layouts and demosaic

### 6.1 What the DNG specification allows

A raw IFD is either **CFA** (`PhotometricInterpretation` 32803: one sample per pixel, a repeating mosaic of colour filters) or **LinearRaw** (34892: `SamplesPerPixel` colour samples per pixel, already full resolution). The CFA is described by `CFARepeatPatternDim` (rows, columns of the repeat), `CFAPattern` (an index into `CFAPlaneColor` for each pixel of the repeat), `CFAPlaneColor` (0 red, 1 green, 2 blue, 3 cyan, 4 magenta, 5 yellow, 6 white; default 0, 1, 2) and `CFALayout` (1 rectangular; 2 to 9 staggered, where alternate rows or columns are shifted by half a pixel). A DNG has at most four colour planes.

### 6.2 The layout table

Every layout the specification allows has a row. "Path" is the decode and demosaic it takes.

| Layout | Example sources | Path |
|---|---|---|
| 2 by 2 mosaic, 3 planes, one plane twice (RGGB, GRBG, GBRG, BGGR, and RYYB, RGGB with other plane codes) | nearly every camera, phones; RYYB: some Huawei phones | **Bayer path** (adaptive ratio demosaic), the doubled plane in the green role. The pattern is read from `CFAPattern` and `CFAPlaneColor`, not assumed |
| 2 by 2 mosaic, 4 planes (RGBE, CYGM, CMYG, RGBW) | Sony DSC-F828, older Canon and Nikon compacts, some phones | **Generic demosaic** (§6.4), `N = 4`, matrix route §5.11 |
| Block mosaic: each colour in an `m` by `m` block over a Bayer arrangement (Quad Bayer `m = 2`, Nona `m = 3`, Hexadeca `m = 4`) | phone main cameras, some Sony compacts | **Binned** by default: each block averaged into one Bayer photosite, a Bayer image of `1/m` the size per side, then the Bayer path (§6.4). A full-resolution option runs the generic demosaic. Detected from the pattern, not from the make |
| Any other repeat up to 16 by 16, 3 planes (X-Trans 6 by 6, and unnamed patterns) | Fujifilm X and GFX series | **Generic demosaic** (§6.4) |
| Staggered `CFALayout` 2 to 9 | Fujifilm Super CCD | decoded as a rectangular array with its phases, **generic demosaic**, then a half-pixel shift of the shifted rows or columns in the final resample (§6.4) |
| LinearRaw, 3 planes | converter "linear" and "lossy" output, Apple ProRAW, HDR merges, our own export | no demosaic; `Layout::Ycbcr` entry (§7.2) |
| LinearRaw, 4 planes | four-colour cameras after a converter | no demosaic; matrix route with `N = 4` |
| LinearRaw or CFA with one plane | Leica Monochrom and the like | grey path (§6.5) |
| Multiple raw IFDs | bracketed or dual-pixel DNGs | the full-resolution IFD of largest area (§3); the others are ignored |

The repeat ceiling of 16 by 16 is a budget, not a limit of the format; nothing real exceeds 8 by 8. A larger repeat is refused (§6.6).

### 6.3 The CFA type

The ARW path has a four-entry pattern (`CfaPattern([CfaColor; 4])`, `crates/ym-raw/src/layout.rs:149`, and the 4-phase `Cfa` of `ym-gpu`). The DNG path adds `CfaLayout { rows, cols, plane_of: [u8; rows·cols], planes: N, plane_colors: [PlaneColor; N], stagger }`. The 2 by 2 three-plane case converts to the existing type, so the ARW path and its golden hashes do not change. Everything that indexed a photosite by `2·(y&1) + (x&1)` (levels in R1, the clip mask, the noise estimator, tiling) takes the phase `(y mod rows)·cols + (x mod cols)` instead; for 2 by 2 that is the same number.

### 6.4 The demosaic for everything that is not Bayer

**What we have.** The R6 demosaic of today is the adaptive ratio demosaic (`docs/algorithms/01`): a hand-written classical algorithm built on the Bayer checkerboard of greens. It is **not learned**. It cannot be extended to X-Trans, four-colour or block mosaics. The neural `jdd` network (`docs/07`) has a runtime, training code and parity tests but **no trained weights**, for Bayer or anything else; its input packing is 2 by 2 and its ground truth for Bayer is the CC BY 4.0 PixelShift200 set.

**What the literature publishes** (read for ideas; our code is our own):

- *Generic linear reconstruction.* Brainard (1994, Bayesian reconstruction from trichromatic samples) and Taubman (ICIP 2000, "Generalized Wiener reconstruction of images from colour sensor data using a scale invariant prior") derive reconstruction filters from a covariance prior for **any** periodic CFA. Alleysson, Süsstrunk and Hérault (IEEE Trans. Image Processing 2005) and Dubois (IEEE Signal Processing Letters 2005) explain the same filters in the frequency domain (luminance at baseband, chrominance modulated by the pattern) and give adaptive extensions. Hirakawa and Wolfe (2008) analyse the same model for CFA design.
- *Variational, any CFA.* Condat, "A generic variational approach for demosaicking from an arbitrary color filter array" (ICIP 2009): smoothness prior, consistent with the measurements, any layout including RGBW and X-Trans.
- *X-Trans.* Rafinazari and Dubois, "Demosaicking algorithm for the Fujifilm X-Trans color filter array" (ICIP 2014): the frequency-domain model for the 6 by 6 pattern, with non-adaptive and adaptive schemes. Kokkinos and Lefkimmiatis (2018, "Iterative joint image demosaicking and denoising using a residual denoising network") show a learned approach on X-Trans.
- *Quad Bayer.* The published work is learned: Zeng et al. (2023, "Inheriting Bayer's legacy: joint remosaicing and denoising for Quad Bayer image sensor"), Zheng et al. (AAAI 2024, dual encoder network) and the MIPI 2022 remosaic challenge report. The trained weights and datasets of these have their own licences and are not used.
- Markesteijn's X-Trans method lives only in GPL programs (dcraw, RawTherapee, darktable) and is **not read**.

**Our proposal: method G, a generalised linear (Wiener) demosaic with a fitted prior.** For a periodic CFA with phase `φ(x, y)` the mosaic is `m(x) = Σ_p s_p(x) u_p(x)` for sampling masks `s_p` and full planes `u_p`. Method G reconstructs `û_p(x) = Σ_k w[p, φ(x), k] · m(x + k)` over a window of at most 13 by 13, with one filter per output plane and per phase. The filters are the least-squares solution for a prior, **computed at file open from the file's own colour matrices**:

- The planes are linear in XYZ, `u = XYZtoCamera · v`. Model `v` in a luminance and two chrominance directions with covariance `Σ_v = diag(σ_L² ρ_L(d), σ_C² ρ_C(d), σ_C² ρ_C(d))`, where `ρ_L` and `ρ_C` are spatial autocorrelations (luminance decorrelates over a longer distance than chrominance). The covariance between two photosites of planes `p` and `q` follows from `XYZtoCamera`.
- Per phase, the normal equations are a symmetric positive-definite system of at most 169 unknowns; each is solved by Cholesky in `f64` in one fixed order. The cost is milliseconds per file; the tables are tiny; nothing is stored.
- The few prior parameters (`σ_C / σ_L`, the two correlation lengths, a noise ridge) are **fitted once, offline**, on public full-colour images: PixelShift200 (CC BY 4.0, as `docs/07`) and the Kodak and McMaster sets that `tools/fetch/demosaic-sets.sh` already pins (evaluation use only, as there). The committed result is a handful of numbers. No dataset, no weights and no pictures are committed (`AGENTS.md`).
- Because the filters are linear and indexed by phase, the device kernel is one convolution with a phase-indexed table (a storage buffer of `phases × planes × taps` floats), and the CPU reference is the same sum in the same tap order. Tiles start on multiples of the repeat so the phase is the frame's (§6.3); the halo is the window radius plus the repeat (as built, §30).

Quality is the open question, so it is measured before it is shipped (G13, §15). A linear method is expected to trail an adaptive one on edges: on Bayer it should be a few dB below the adaptive ratio demosaic, and the gate reports exactly that. For X-Trans and four-colour mosaics there is no alternative of ours to compare with, so the gate compares with bilinear interpolation and requires a clear margin. If the margin is missing, the next step is an adaptive version (three filter tables, for horizontal, vertical and flat regions, chosen per pixel by the gradient ratio, as in Dubois 2005) before any learned model.

**Can the network be trained for these patterns with public data?** Yes in principle, and not in this plan. `jdd` is a U-Net on a packed input; for a repeat `P` the packing becomes `P²` planes at `1/P` resolution and the output a pixel shuffle by `P` (36 channels in for X-Trans). Ground truth would be the PixelShift200 images mosaicked to the pattern by us, with the noise synthesis of `docs/07`; for four-colour mosaics the fourth plane is a fixed linear mix of R, G, B. Each pattern is one training run of hours on a CUDA GPU and needs the owner's GPU time (M2-H4); even the Bayer weights do not exist yet. It is a later, optional step that would sit behind the classical path (`decode.neural_demosaic`).

**Block mosaics (Quad Bayer and larger).** Default: bin each `m` by `m` same-colour block to one photosite (the mean, in the sample domain after levels), giving a Bayer mosaic. This is exact, deterministic, needs no demosaic of ours, lowers noise by `m` and cuts a 200-megapixel file to 12.5 megapixels. The output has `1/m²` of the sensor's pixels and the camera card says so ("Quad Bayer: binned to 12 MP"). A develop setting `raw.block_cfa` (`"bin"` default, `"full"`) and `ym render --cfa-full` run method G at full resolution instead; the app has no control for it in the first release.

**Staggered layouts.** Decoded as the stored rectangular array with its phase table; method G runs on that grid; the shifted rows or columns are then moved by half a pixel in the final resample (the R9 resample already is a bicubic one). `DefaultScale` (non-square pixels) is applied in the same resample.

**What the other stages do for non-Bayer mosaics.** R1 uses per-phase levels (§7.5). R5 (opposed-channel highlight recovery) and R5b (lateral CA on the mosaic) are written for the 2 by 2 superpixel and **do not run** for other mosaics in the first release: clipped photosites stay at their clip value (the `decode.highlight_recovery` switch has no effect on them, and the CA of an opcode runs in R9, §8). R6's denoise, R7 to R9 and everything after work on demosaiced planes and are unchanged. The noise estimator reads planes through the phase table; for a non-Bayer file it fits on `P` by `P` block means per plane.

**New work, in tasks.** The CPU reference `ym_gpu::cpu::cfa_demosaic` and its `Placement` handling; the WGSL kernel `shaders/cfa_demosaic.wgsl`; a parity test with a stated bound (CPU `f64` accumulation against device `f32`, proposed 2e-5 absolute on a unit-range tile) and a tile-equals-frame test; golden entries for X-Trans and a four-colour synthetic file; the prior fit script in `training/` (Python is allowed for fitting; the fit's output is constants in Rust); the evaluation harness for G13. DN-09 in `docs/15`.

### 6.5 Monochrome

A file with one plane (a CFA with `CFAPlaneColor` of one entry, or LinearRaw with `SamplesPerPixel` 1) has no colour description to place. It is rendered as a grey image: the plane is camera `(v, v, v)`, `M_route` is the identity, white balance is neutral and the colour sliders have no visible effect. The camera card says "Black and white raw. Colour controls do not apply." A single plane is not a mosaic, so no demosaic runs.

### 6.6 What is refused

Only what cannot be rendered. Each refusal has a test and the sentence below (gate G7).

| Case | How it is found | Sentence |
|---|---|---|
| No colour information in a colour file | no `ColorMatrix1` and no `ForwardMatrix1` | "This DNG has no colour information. Yellowmoon can't place its colours." |
| No raw image: the file holds only a processed picture (`PhotometricInterpretation` RGB 2 or YCbCr 6 as the main image) or only previews | the IFD choice of §3 finds no CFA, LinearRaw or monochrome IFD | "This DNG holds a picture that is not a raw. Yellowmoon needs a raw file." |
| More than four colour planes | `CFAPlaneColor` count or `SamplesPerPixel` above 4 (the specification's own ceiling) | "This DNG has more colour channels than Yellowmoon can read." |
| A repeat larger than 16 by 16 | `CFARepeatPatternDim` | "This photo uses a colour filter pattern Yellowmoon can't read." |
| A compression code the specification does not define (for example JPEG 2000 in a raw IFD) | `Compression` | "This DNG uses a compression Yellowmoon can't read." |
| A damaged file (a length or offset beyond the file, a stream that does not decode, a truncated strip) | the readers' bounds checks | "This DNG is damaged. Yellowmoon can't read it." |
| A file larger than the sample ceiling (§7.4) | image area | "This DNG is too large for Yellowmoon." |

Not refused any more (owner, answer 4): X-Trans, Quad Bayer and other non-2 by 2 mosaics, four-colour mosaics, monochrome, floating-point and 32-bit samples, BigTIFF, our own export. An unknown **mandatory** opcode is not a refusal: the file renders and the camera card says "A correction in this file is not applied." (§8).

**The silent fallback that goes.** `cfa_pattern` falls back to RGGB when it cannot parse the pattern (`crates/ym-raw/src/metadata.rs:995`, `parsed.unwrap_or(CfaPattern::RGGB)`). That is right for an ARW whose pattern tag is missing and wrong for a DNG, where a missing or odd pattern means a layout we have to read from the tags. The DNG reader builds the `CfaLayout` of §6.3 from `CFARepeatPatternDim`, `CFAPattern` and `CFAPlaneColor`, and a file whose pattern tag is missing or inconsistent with its dimensions is refused as damaged. The ARW path keeps its fallback. A test feeds the layouts of §6.2 and malformed patterns.

## 7. Decoding

### 7.1 Container

TIFF, little or big endian, classic (magic 42, as `tiff.rs` reads it) and BigTIFF (magic 43, 8-byte offsets; the specification does not use it but some tools write it, and reading it costs a day). SubIFDs (tag 330) are walked to find the raw IFD (§3). Reduced-resolution pictures are kept for thumbnails (the preview finder `find_preview` is generic). Every length and offset read from the file is checked against the file before use.

### 7.2 CFA and LinearRaw

- **CFA** (photometric 32803): `SamplesPerPixel` 1; the layout of §6.3.
- **LinearRaw** (34892): `SamplesPerPixel` 1 to 4, `PlanarConfiguration` 1 (chunky) or 2 (planar); already demosaiced, in camera colours. It enters the existing `Layout::Ycbcr` ("reduced") entry of `layout.rs` (`DecodeKind`, line 294) with black and white levels per plane. The demosaic and denoise stage is skipped; for 4 planes the planes are carried to the matrix of §5.5. The matrix route is the only route for LinearRaw files. R5 and R5b do not run (there is no mosaic).
- **Monochrome:** §6.5.

### 7.3 Samples and compression

| Code | Name | Reader |
|---|---|---|
| 1 | uncompressed | 8 to 16 and 32 bits per sample integer, 16, 24 and 32 bits floating point (`SampleFormat` 3; 24-bit is the specification's own format); the file's byte order; `FillOrder` 1 |
| 7 | lossless JPEG (ITU T.81 lossless, process 14) | our decoder `crates/ym-raw/src/decode/ljpeg.rs`, 2 to 16 bits, 1 to 4 components, predictors 1 to 7, restart intervals; streams in a DNG usually have **two** components of half width (pairs of CFA samples), or four for some bodies, or three or four for LinearRaw; the reassembly differs from the Sony tiles and is new |
| 8 | Deflate (zlib) | `flate2` (MIT OR Apache-2.0), with `Predictor` 2 (horizontal difference), 3 (floating point predictor) and 34892 to 34895 (the DNG byte-delta and floating-point variants) |
| 34892 | lossy JPEG (DNG 1.4, 8-bit LinearRaw and masks) | `zune-jpeg` 0.5 (already a dependency, SIMD off) |
| 52546 | JPEG XL (DNG 1.7.0.0) | `jxl-oxide` 0.12 (MIT OR Apache-2.0; no libjxl; §12, §14). **As built (DN-05): lossless (Modular) streams only**; a lossy (VarDCT, XYB) stream is refused with the unknown-compression sentence (§23) |

Any other code is refused (§6.6).

### 7.4 Tiles, strips, interleave

`TileWidth`, `TileLength`, `TileOffsets`, `TileByteCounts` or `RowsPerStrip`, `StripOffsets`, `StripByteCounts`. Tiles need not divide the image: edge tiles are padded and cropped. The existing `tile_grid` takes the tile case; strips use the same path with a tile as wide as the image. `RowInterleaveFactor` (0xC71F) and `SubTileBlockSize` (0xC71D) are undone after a tile is decoded. The sample limit of the LJPEG decoder (`DEFAULT_MAX_SAMPLES`, 64 Mi samples) is raised for a DNG to the image's size plus a margin, with an upper bound of 1 Gi samples, so a 100 MP strip decodes and a forged header cannot ask for gigabytes. Block mosaics are binned tile by tile as they decode, so a 200 MP Hexadeca file never holds its full-resolution plane at once in the default mode.

### 7.5 Levels

- `BlackLevel` (0xC61A) with `BlackLevelRepeatDim` (0xC619): a per-position black for the repeat (any repeat of §6.2); fractional rationals (Pixel files) are kept as `f32` and subtracted after the integer samples are widened. `BlackLevelDeltaH/V` are added. If absent, black is 0.
- `WhiteLevel` (0xC61D): one value per sample. The decoder scales the samples to the 0 to 1 range as the ARW path does; the pipeline clips at 1.0 per channel before the gains. For floating-point samples the white level is the specification's, values above it are kept and negative values are kept down to the same floor as R1.
- `LinearizationTable` (0xC618): an index table from the stored value to a 16-bit linear value, applied while decoding (ProRAW files use it). The white level is the table's output.
- `ActiveArea` (0xC68D): the rectangle of real pixels, cropped before anything else; the CFA phase moves with its top-left corner (for a 2 by 2 pattern an odd top or left shifts it by one; in general by the offset modulo the repeat). A test builds both.
- `DefaultCropOrigin` and `DefaultCropSize` (0xC61F, 0xC620): the final crop, read as `crop` today. `DefaultUserCrop` is ignored. `DefaultScale` is applied in the final resample (§6.4).

### 7.6 Orientation

`Orientation` (0x0112, exif) as the ARW path reads it (`crates/ym-raw/src/exif.rs`). DNGs from phones carry 6 (rotate 90 degrees clockwise) or 3.

### 7.7 The converter's options

Adobe's converter offers compressed (lossless), uncompressed and "lossy" outputs, "linear" (demosaiced) outputs and "embed original raw" (`research/dng-converter-files-2026-12-16.md` lists the options the study ran). The mosaic outputs keep the mosaic; lossy and linear outputs are LinearRaw (§7.2). The converter writes its own `ColorMatrix`, `AsShotNeutral`, `NoiseProfile` and `BaselineExposure`. A Sony file's maker note is in `DNGPrivateData` (§4.1).

### 7.8 What the decoder never does

It never writes to or beside the input (`AGENTS.md` rule 5); never follows an offset beyond the file; never allocates from an untrusted number without a ceiling (each of the above has one); never uses `unwrap` or `expect` on file data (`AGENTS.md` conventions). A fuzz target, as the ARW one (`fuzz/`), feeds the probe and the decoder with synthetic files as seeds (DN-04).

### 7.9 ProRAW and the semantic masks

Apple ProRAW files are LinearRaw (§7.2) with Apple's processing applied before it reaches us (demosaic, noise reduction, local tone mapping via `ProfileGainTableMap`). **They decode and are labelled** (owner, answer 9): "Apple has already processed this photo; colour and noise follow its settings." The semantic masks in extra IFDs (sky, skin, hair; `NewSubFileType` 65540, lossy 8-bit JPEG) are read by the probe only to skip them.

## 8. Opcodes and the lens

`OpcodeList1`, `OpcodeList2` and `OpcodeList3` (tags 51008, 51009 and 51022, that is 0xC740, 0xC741 and 0xC74E) hold a binary list of opcodes (count, then per opcode an ID, the DNG version that introduced it, flags, a byte count and the data, all big-endian). The lists act at different stages (DNG specification chapter 7): **List 1** on the raw samples as stored, before linearisation; **List 2** on the linearised mosaic (black subtracted, white at 1.0: our R1 output) before the demosaic; **List 3** on the demosaiced image in camera colours. Flag bit 0 marks an opcode **optional** (a reader may skip it); bit 1 marks it a "preview-skip".

**Decided (owner, answer 3): the opcodes are applied, the lens ones included, in the first DNG release.** All 14 opcodes of the specification (through DNG 1.7) are applied; none is ignored.

### 8.1 Where each runs

| ID | Name | List | Runs at | Notes |
|---|---|---|---|---|
| 4 | FixBadPixelsConstant | 1 | decode, on integer samples before levels | replaces a constant-valued pixel by the mean of its same-colour neighbours (the specification's rule, with `BayerPhase` for mosaics) |
| 5 | FixBadPixelsList | 1 | decode, before levels | the listed pixels and rectangles |
| 6 | TrimBounds | 1 to 3 | decode (crop) | intersected with `DefaultCrop` |
| 7 | MapTable | 1, 2, 3 | List 1: decode; Lists 2, 3: R1 and R6b below | a lookup per sample, integer; on a LinearRaw file also for lossy 34892 |
| 8 | MapPolynomial | 1, 2, 3 | as MapTable | undoes the lossy encoding's gamma on 34892 files; any other use is applied as written |
| 9 | GainMap | 1, 2, 3 | **List 2: R3's stage** (a 2-D gain on the mosaic); List 3: R6b | a grid of float gains over a region and planes, bilinear between map points; the map points span the whole image (the pixel centre `(col + 0.5) / width`), not the region. Phone lens shading and flat fields |
| 3 | FixVignetteRadial | 2 or 3 | **R3's stage** | `g(r) = 1 + k0 r² + k1 r⁴ + k2 r⁶ + k3 r⁸ + k4 r¹⁰` multiplies the sample; ours divides by the vignetting gain, so R3 divides by `g(r)`'s inverse form with the same radius rule (below). As built (§25): it multiplies, as the specification says; R3's stage runs the opcodes in the file's own direction |
| 10 to 13 | DeltaPerRow, DeltaPerColumn, ScalePerRow, ScalePerColumn | 2 | R1 | sensor banding corrections, per row or column |
| 1 | WarpRectilinear | 3 | **R9's stage** | per-plane radial polynomial and tangential terms; output position to source position |
| 14 | WarpRectilinear2 | 3 | R9's stage | the DNG 1.6 form (a different radial model with the same use) |
| 2 | WarpFisheye | 3 | R9's stage | radial polynomial in the angle form |

**R6b** is the name for "List 3 value operations after R6": it divides the balanced R6 output by `g0`, applies the operation on camera values, multiplies `g0` back, so MapTable, MapPolynomial and a List 3 GainMap act on unbalanced values as the specification says. Geometric operations (the warps) resample linearly and commute with a diagonal gain, so R9 applies them on balanced data. Each operation has a `region` (top, left, bottom, right), a plane range and a pitch; the reader checks them against the image.

**Radius rule.** The vignetting and warp opcodes normalise `r` by the distance from their optical centre `(cx, cy)` (normalised coordinates of the whole image, usually the middle) to the **farthest corner** of the image (checked against the SDK, §25). For a centred opcode this is the half-diagonal of the active area, which is also the radius unit of our R3 and R9 (`docs/05`). A decentred opcode is evaluated directly; no table is built.

**How the warps meet R9.** Our R9 evaluates a `LensGeometry` that maps an output position to a source position per colour plane from Sony's knot tables (distortion `F(r)` and per-colour CA `K_c(r)`). A `WarpRectilinear` is the same kind of object, a per-plane function `source = centre + (p − centre) · f_c(r) + tangential(p)`. The plan adds a second constructor, `LensGeometry::from_warp`, that evaluates the opcode's polynomial directly at each output pixel (no knots), with the same bicubic Catmull–Rom resample and the same valid-region crop. A `WarpFisheye` is another function in the same slot. The opcode's three planes give the distortion (green) and the lateral CA (red and blue differ from green): **where the CA of an opcode runs.** The DNG specification applies a warp after the demosaic, and that is where `from_warp` runs (R9). `docs/05` measured that a green-guided demosaic pulls red and blue towards green, so correcting a CA table after the demosaic over-corrects for Sony's own tables; for an opcode the first release followed the specification until G12 measured the residual CA on the converter files. **Measured in DN-10 (§25): correcting on the mosaic (R5b's route, using `K_c = f_c / f_green`) leaves a smaller residual by 0.1 px or more on two of three files, so the switch is made: the CA of a warp runs in R5b.** R5b does not run on files without a 2 by 2 mosaic (§6.4), so there the opcode CA stays in R9.

### 8.2 Opcodes that are not lens-related

Bad pixels, per-row and per-column corrections, tables and polynomials and the crop are **always applied** (they make the raw data right; the setting `decode.lens_corrections` does not touch them). Gain maps and radial vignetting are lens-related for our setting: they follow `decode.lens_corrections` (vignetting) and warps follow it for distortion and `decode.chromatic_aberration` for the CA part. A gain map that is really a sensor flat field cannot be told from lens shading and is treated as vignetting.

### 8.3 One correction of each kind: which source wins

Yellowmoon's own lens correction reads Sony tables (vignetting 0x7032, distortion 0x7037, CA 0x7035) from an ARW, or from a converter DNG's `MakN`, `SR2 ` block or raw IFD when they survive (§4.2). A DNG may also carry opcodes that describe the same corrections (a converter turns Sony's tables into `FixVignetteRadial` and `WarpRectilinear`; phones and other makers write `GainMap` and `WarpRectilinear` themselves). Applying both would correct twice. The rule, per kind of correction:

| Kind | Opcode source | Own source (Sony tables) |
|---|---|---|
| Vignetting | `GainMap` or `FixVignetteRadial` in List 2 or 3 | R3 |
| Distortion | `WarpRectilinear(2)` or `WarpFisheye` radial part | R9's distortion |
| Lateral CA | `WarpRectilinear(2)` plane difference | R5b / R9's CA |

1. **The file's opcodes win for their kind.** If the file has an opcode for a kind, that kind comes from the opcode and the Sony table of the same kind is not used, even if it parsed. Reason: the opcode is the file's own statement, in the file's own coordinates, after whatever the converter cropped or rescaled; a table from a maker note is only valid for the original frame.
   **The exception: the Sony route (owner, 2026-12-18, `docs/STATUS.md` question 50, option a).** On a file that takes the Sony route (`takes_sony_route`: a Sony make and model with the maker note and `SR2 ` data a converter keeps), **Sony's tables win for every kind the file still has a table for**, even if the file also has an opcode of that kind; the file's opcodes serve a kind the tables lack. Reason: the owner's rule that a photo we can see is Sony goes through the Sony pipeline, so a converter DNG renders like its ARW (G2, 0.05). On every other file (phones, DJI, Leica, Sigma, a matrix-route file of any make, and a Sony-route file without tables) the opcodes win as this rule says. The rule is one function, `LensPlan::new` in `dng::lens` (`LensPlan::of` for a probed file); the lens card, the plan (`RawPlan::new`) and `ym info` all read it. A kind still comes from one source only. An opcode left unused because Sony's tables win is not "a correction in this file is not applied": that sentence stays for a mandatory opcode of an unknown ID.
2. **A kind the file has no opcode for falls back to the Sony tables** when the file has them (a converter file that kept `MakN` but wrote no distortion opcode, for example).
3. **Kinds never mix:** vignetting from opcodes and distortion from tables is allowed (different kinds); half of one kind from each is not.
4. **The switches stay the person's:** `decode.lens_corrections = false` turns off vignetting and distortion from either source and `decode.chromatic_aberration = false` the CA, exactly as for an ARW.
5. **ARW photos are unchanged.** An ARW has no opcodes; its lens correction is the Sony tables, as today.

**The lens card.** For a DNG the camera card's lens line says where the corrections came from: "Lens corrections: from the file (vignetting, distortion)" or "from the file (vignetting) and Sony's tables (distortion)" or "Sony's tables" (every converter DNG of a Sony camera whose tables survive, whatever opcodes it carries) or "Lens data: none". A mandatory opcode we cannot apply (an ID we do not know) adds "A correction in this file is not applied." A file that is already lens-corrected by its maker and has no opcodes shows "Lens data: none"; the Before view never applies lens corrections beyond what `docs/02` says for an ARW.

### 8.4 Checks

Each applied opcode has a test against the DNG SDK's own rendering (`dng_validate`, as `docs/09`) of a synthetic DNG built in `testgen` that contains it (gate G12). Where the SDK stage cannot be extracted, the test compares the full render of a file with and without the opcode against an independent implementation written from the specification text.

## 9. The other per-camera parts

- **Noise priors.** The prior table (`crates/ym-noise/src/priors.rs`) is keyed by Sony model ID; any other string falls to `BodyClass::FullFrame` (line 587), which for a phone sensor is wrong by a wide margin. The estimator fits noise per image and stores nothing (`docs/06`), so the prior only seeds it. For a non-Sony file: keys become maker-qualified (`"Make Model"`), the class comes from the sensor's size (the EXIF crop factor, already used for pixel pitch in `pipeline/raw.rs`), and the file's `NoiseProfile` (tag 51041, pairs `(S, O)` of the model `variance = S · x + O` per plane, in the file's normalised units) seeds the estimator when present, after conversion by the black and white levels. `NoiseProfile` is present in converter files, Pixel, DJI and iPhone files and absent in some Ricoh files; its absence falls back to the class. Nothing is stored (rule 4).
- **Lens data from the file.** §8.
- **Faces, masks, SAM, Relight and the other models** run on the rendered picture and do not depend on the camera. The illuminant models are per profile (`data/models/illum/`) and are not used for matrix-route files (§5.4).
- **The joint demosaic and denoise network** has no trained weights (`docs/07`), so for every DNG the classical path runs. When the network is trained on Bayer data it will be measured on the public Pixel file before it is allowed to run on phone sensors (G11); the classical fallback stays the fallback.
- **Thumbnails and the embedded preview.** `find_preview` is generic. A DNG's preview is a rendered picture, not scene-linear, which is fine for a thumbnail.
- **Pixel pitch for diffraction** (`docs/algorithms/03`) falls back to the EXIF crop factor, as for the unlisted Sony bodies.

## 10. Export from a DNG, and our own export

**Export from a DNG input** is unchanged: JPEG, TIFF 16, PNG 16 and DNG all start from the AWG4 picture the pipeline made. The DNG export (`crates/ym-export/src/dng.rs`) writes LinearRaw AWG4 pixels with `UniqueCameraModel = "Yellowmoon AWG4"` (line 101), copies Make, Model and lens into Exif and writes `ym:` XMP including `ym:PipelineVersion` and `ym:Settings`. A matrix-route input is written like any other; the XMP says nothing new.

### 10.1 What our export writes

Read from `crates/ym-export/src/dng.rs` and `docs/09` ("DNG with the look baked in"): IFD0 with a thumbnail and the profile tags, a SubIFD raw IFD with `NewSubFileType` 0, `PhotometricInterpretation` 34892 (LinearRaw), three 16-bit unsigned samples per pixel, compression 1 (uncompressed strips), `BlackLevel` 0, `WhiteLevel` 65535, `NoiseReductionApplied` 1, `DefaultCropOrigin/Size`, `ActiveArea`, and a preview IFD. DNG version 1.4.0.0. The pixels are scene-linear **AWG4** after C1 to C11 with the look baked in, scaled as `stored = round(65535 · clamp(x / x_white))` with `BaselineExposure = log2(x_white / 16)`. IFD0 carries `UniqueCameraModel` "Yellowmoon AWG4", `ProfileName` "Yellowmoon", `ColorMatrix1` (D65, single illuminant, the inverse of AWG4 to XYZ), `ForwardMatrix1` (D50, white-preserving), `AsShotNeutral` 1, 1, 1, the fitted `ProfileToneCurve` and `ProfileLookTable`, and no opcodes. The Exif and XMP carry `Make` (copied, for example "SONY"), `Model`, the lens and `ym:PipelineVersion`.

### 10.2 Re-opening it (owner, answer 2)

**It is treated as any linear DNG with no make.** Detection is the first check of §3: `UniqueCameraModel` "Yellowmoon AWG4", `ProfileName` "Yellowmoon" or `ym:PipelineVersion` in the XMP. The `Make` in the file is **never** used, so a copied "SONY" does not send it to the Sony route (§4); its `Model` is ignored for the same reason, and the file carries no maker note, so the Sony route has nothing to read in any case.

**How it is decoded.** LinearRaw, three planes, chunky, uncompressed 16-bit, black 0 and white 65535 (§7.2 and §7.5). The route is the matrix route with `N = 3`: single illuminant (D65), `ForwardMatrix1` present, `AsShotNeutral` (1, 1, 1). §5.3 gives about 6504 K and Duv 0. §5.5's forward form builds `M_route = M_XYZ→AWG4 · Bradford(D50→D65) · ForwardMatrix1`, which is the identity up to the row scaling (and to the 10⁻⁷ rounding of the stored matrices), because `ForwardMatrix1` was built from the same AWG4 primaries and the same Bradford step. After the white-preserving row normalisation it is the identity within 10⁻⁶ (gate G15). The pixels therefore come out as the AWG4 values the file holds, divided by `x_white`; Auto exposure measures the picture and lifts it (§5.7: the constant, not `BaselineExposure`). `NoiseReductionApplied` is read by the noise estimator only as its prior; the file's pixels are already denoised, so the fit finds little noise. No opcodes, no lens tables: no lens correction runs. The embedded preview and thumbnail are used for the thumbnail grid as for any DNG.

**What the person sees.** The camera card line is "Yellowmoon export. Colours come from the matrices in the file." and a second line "The look and grade are already in this file; the pipeline applies its own on top." The Kelvin readout is 6500 K, tint 0. The photo is graded twice (the exported look and edits, then the look the person has chosen now), so the picture looks different from the exported one unless the person chooses the Neutral look (a plain choice in the look list); this is by design and the card says so. The Before view uses `BaselineExposure` and the file's matrix like any matrix-route file.

**Not a special case beyond detection:** no settings are read from `ym:Settings`; nothing is restored; it is not an album or a settings file. A test re-opens an exported DNG and checks the route, the label, the identity of `M_route` and the pixels (G15).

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

**Copy: facts only (owner, answer 6).** The product sentence ("Cinema colour for Sony raw files" and its relatives), `README.md`, the About dialog, the cask and `docs/00`'s description **stay as they are**. Only lines that must say what is accepted change: the open dialog's file types (`ARW` and `DNG`), the Start screen's and drop zone's "Open a folder of ARW files" becoming "Open a folder of raw files", the error for a file that is not a supported raw, the camera card lines of §5.8, §6.4, §6.5, §7.9, §8.3 and §10.2, and the CLI help. A file-type association is **not** registered (`src-tauri/Info.plist` has none and gets none), so Yellowmoon never claims `.dng` from Preview or Lightroom.

`ym render` takes `.dng` files and folders. `ym info` prints the route ("Sony (registry)", "Sony (stand-in)", "Matrix", "Own export"), the layout, the CCT and the opcodes applied. The JSON `kind` of a file that is not a supported raw stays `not_arw` for compatibility (the word is retained in the key; the human sentence says "raw").

## 12. Licences and patents

| Item | Licence | Verdict |
|---|---|---|
| Adobe DNG patent licence | royalty-free; "solely to permit the reading and writing of image files that comply with the DNG Specification"; requires "This product includes DNG technology under license by Adobe Systems Incorporated" in source and documentation | **allowed for a reader**: a Compliant Implementation "reads or writes" files. The notice is already in `docs/14` and `docs/09`; `docs/14` names input too |
| The DNG specification text | Adobe copyright | we implement from it, never copy it |
| The DNG SDK | permissive, with an indemnity if distributed in a commercial product | **CI oracle only** (`dng_validate` as in `docs/09`) |
| Adobe DNG Converter | free from Adobe under Adobe's terms shown at install | **test-time tool only**: run by hand in `dng-convert.yml`, never shipped, never a dependency of a shipped crate; its output files are not committed (`docs/14`) |
| LibRaw, rawler, rawspeed, dcraw, darktable, RawTherapee, dnglab, the `dng` crate | GPL, LGPL, AGPL | never a dependency (`deny.toml` `[bans]`: `dng`, `rawler`, `rawloader`, `ljpeg`, `jpegxl-rs`); oracles in `tools/oracle` only; **not read for the generic demosaic** |
| Papers: Brainard 1994, Taubman 2000, Alleysson 2005, Dubois 2005, Hirakawa and Wolfe 2008, Condat 2009, Rafinazari and Dubois 2014 | published methods | read for ideas; our code is ours. No patent clearance is claimed for any method or for the layouts' trademarks; the project does what every open raw reader does. The owner may ask for a legal check ([HUMAN], optional) |
| Deep demosaic weights and datasets of the Quad Bayer and X-Trans papers (DJRD, DRNet, MIPI 2022, the authors' released networks) | per project, mostly research-only | **not used** |
| PixelShift200 (fitting the prior) | CC BY 4.0 | allowed; attribution in `NOTICE` once a number fitted on it ships (as `docs/14` says for weights) |
| Kodak, McMaster (evaluating) | evaluation use (pinned by `tools/fetch/demosaic-sets.sh`) | never shipped, never committed |
| our TIFF walker and lossless-JPEG decoder | ours | yes |
| `flate2` 1.1.11 | MIT OR Apache-2.0 | yes; already used by `ym-export` with zlib-rs 0.6.10 (Zlib) |
| `miniz_oxide` 0.9.1 | MIT OR Zlib OR Apache-2.0 | yes |
| `zune-jpeg` 0.5.17 | MIT OR Apache-2.0 OR Zlib | yes; already a dependency |
| `jxl-oxide` 0.12.6 and its crates (`jxl-grid` 0.6.2, `jxl-frame` 0.13.3, `jxl-render` 0.12.4, `jxl-color` 0.11.0, `jxl-image` 0.13.0, `jxl-bitstream` 1.1.0, `jxl-threadpool` 1.0.0, `jxl-oxide-common` 1.0.0, `jxl-jbr` 0.2.1) | MIT OR Apache-2.0 | yes. `brotli-decompressor` 6.4.2 (BSD-3-Clause or MIT) is allowed by `deny.toml`. Today `jxl-oxide` is in `Cargo.lock` only through the oracle; it becomes a shipped dependency of `ym-raw` (DN-05) |
| `jpegxl-rs` (a libjxl binding) | GPL-3.0 | forbidden |

Licences of the crates were checked on crates.io on 2026-12-16 (versions above). DN-05 re-checks them with `cargo deny check` and records the result. The notice file gets a line per new shipped crate.

## 13. Test data

- **Converter files, made by us (was DN-H2).** `.github/workflows/dng-convert.yml` (by hand, `workflow_dispatch`) runs Adobe DNG Converter on a macOS runner over ten public CC0 Sony ARWs pinned in `tools/dng-convert/inputs.json` (RawDB, SHA-256 checked), once per option set (`tools/dng-convert/convert.sh`), then `tools/dng-convert/analyze.py` with ExifTool reports what each DNG keeps (`research/dng-converter-files-2026-12-16.md`). The DNGs are uploaded as a workflow artifact with a 3-day retention and are **never committed**; the report (no matrix values) has 30 days. The converter is downloaded from Adobe's official download host by the workflow, as the owner asked on 2026-12-16 (`docs/14`). The workflow is the test-file maker for DN-06's gate G2: dispatch it, download the artifact with `gh api`, run the gate locally or in a job.
- **Public DNGs under CC0, fetched, never committed** (`AGENTS.md`). `tools/fetch/` gets a DNG set with SHA-256 pins: native DNGs from other makers (Leica, Pentax, Ricoh, Hasselblad, DJI, a Pixel), an X-Trans DNG and a Quad Bayer DNG where RawDB lists one, the iPhone LinearRaw and JPEG XL samples. The licences are per file: each is checked and recorded next to its hash. Files with a licence other than CC0 or CC BY are not used (`docs/test-photo-sources.md`). RawDB lists Fujifilm and phone sets; the fetch task picks them.
- **Synthetic files.** `testgen` gains a DNG builder (CFA of every layout of §6.2 including X-Trans and four-colour, LinearRaw with 1 to 4 planes, float and 32-bit samples, uncompressed, lossless, Deflate, tiles and strips, planar and chunky, an `ActiveArea`, the `MakN` block, every opcode) so that unit, fuzz and golden tests run without a download. Our own export is a fixture too (it is written by `ym-export`).
- **Matrices for the experiment** are not test data: they stay outside the repository (§16). No test or note records a third-party matrix value.

## 14. Determinism

Every route is integer or `f64` on the CPU reference and `f32` on the device (`AGENTS.md` conventions). Lossless JPEG, Deflate and uncompressed decoding are integer; floating-point samples are read bit-exactly. Method G's filter synthesis (§6.4) is `f64` with a fixed elimination and summation order and no data-dependent branch; its application sums taps in a fixed order on both sides. Binning sums in a fixed order. Lossy JPEG with `zune-jpeg` SIMD off is already trusted for the Reference Grade pictures. **JPEG XL decoding uses floating point**; bit-identity between the Apple-silicon and Intel slices of the universal binary is not guaranteed. DN-05 decodes each JPEG XL sample on both slices and compares the integer output; **if they differ, JPEG XL stays out of the first release** and the file is refused (as built, DN-05: the lossless Modular path is identical on both and stays in; the lossy path differs and is refused, §23) with the sentence for an unknown compression (§6.6). The CLI and the app share the decoder, so their exports are bit-identical for the same file (`src-tauri/tests/app_cli_parity.rs`). A golden entry per route and per new layout is added (DN-13) and every existing hash stays as it is.

## 15. Gates

The owner accepted the gate numbers of the plan on 2026-12-16 (answer 12). Numbers marked **(proposed, new)** belong to scope that the owner's answers added (layouts, opcodes, four colours, own export); they need agreement when the task is reached. Nothing here loosens an existing gate.

| Gate | Check | Number |
|---|---|---|
| G1 | decoded samples against LibRaw and rawler on every public DNG, after levels, crop and orientation | 0 differences against LibRaw on every file it reads; 0 differences against rawler on files without a `LinearizationTable`, and on a file with one, rawler's value between the table's entry before our stored value's entry and the entry after it (both included; at the ends of the table the entry itself stands for the missing one, and the last entry may reach one step above), because rawler dithers the table's output with a window centred on the entry (the owner, 2026-12-19: "Recommended option"; the first wording, 2026-12-17, was "between the table's entries for our stored value and the next one", which fails about half of every table file because the window is centred). LibRaw applies the table without dither and already gives 0 differences on every table file. A dithered 65535 that rawler wraps round to a small value is rawler's overflow, counted and reported apart (2 samples on the iPhone 12 Pro) (the owner, 2026-12-17: "keep zero differences against LibRaw everywhere, as suggested"). Floating-point files: 0 differences against an exact float reader (tifffile with imagecodecs, or the DNG SDK's stage-1 output where tifffile cannot unpredict the file), and LibRaw, which truncates floats to whole file units, within its own step plus half of our code step (the owner, 2026-12-17: "use the exact reader for floats, as suggested") |
| G2 | converter DNG against its ARW (§4.4): decoded samples after levels and crop | identical; the render within the median CIEDE2000 of the same photo exported twice (0.05), against the ARW decoded without the quantisation plane of a lossy-compressed ARW, which a DNG cannot carry (the owner, 2026-12-18; §25) |
| G3 | the matrix route against the DNG SDK's own rendering (`dng_validate`) of a public non-Sony file, white-balanced, neutral patches | median CIEDE2000 of the neutral axis under 0.5: it must send the white to the white |
| G4 | the experiment's numbers reproduce (harness, §16) | the table of §16 within 0.05 |
| G5 | white placement against `AsShotNeutral` on at least five makers | reported, not gated |
| G6 | `ym` and the app give bit-identical exports for a DNG | exact |
| G7 | refusals: the cases of §6.6 | the sentence of §6.6 each |
| G8 | JPEG XL: the Apple-silicon and Intel slices decode to the same integers | exact (§14) |
| G9 | a fuzz run of the probe and the decoder for the CI budget | no panic, no hang, no allocation over the ceiling |
| G10 | `cargo deny check`, fmt, clippy `-D warnings`, `cargo test --workspace`, `npm test`, `npm run build`, e2e | pass |
| G11 | the joint demosaic and denoise network on the public Pixel (binned Bayer) file against the classical fallback | reported (when weights exist) |
| G12 | every applied opcode (§8.1) against `dng_validate` or the independent implementation (§8.4); and the residual lateral CA of an opcode warp on the converter files (§8.1) | integer operations exact; warps and gain maps within 2e-4 of white at 1.0 (proposed, new); CA residual reported |
| G13 | method G (§6.4) on Kodak and McMaster mosaicked to X-Trans, RGBE, CYGM and Quad Bayer (full resolution), noise-free: PSNR against bilinear; and on Bayer against the adaptive ratio demosaic | G at least 3 dB above bilinear on every one of those four patterns, read over Kodak and McMaster together (42 images; the owner, 2026-12-18, question 53) (proposed, new); the gap to the adaptive ratio demosaic on Bayer reported |
| G14 | the four-colour matrix route (§5.11) against the DNG SDK's rendering of a synthetic four-plane DNG, neutral patches | median CIEDE2000 of the neutral axis under 0.5 (proposed, new) |
| G15 | our own export re-opened (§10.2): route is Matrix, label as specified, `M_route` is the identity, decoded pixels equal the exported samples | `M_route` within 1e-6 of identity; pixels exact (proposed, new) |
| G16 | kernel parity: matrix route, `cfa_demosaic`, the opcode kernels, each against its CPU reference; tile equals frame | bounds stated in the tests, proposed 2e-5 absolute (proposed, new) |

## 16. The experiment (2026-12-16)

The full method and tables are in `research/dng-colour-routes-2026-12-16.md`; the harness is `training/other_makes/dng_routes.py` and its numbers `research/dng-colour-routes/*.csv`. It scores each route against the cinema sensor's own rendering (CIEDE2000, 138 patches, nine lights) on the bodies with published curves, using the bodies' published DNG colour matrices read from a path at run time. No matrix is in the repository and nobody measured anything.

Pooled medians over the 37 non-Sony bodies (median / p95): own curves 0.59 / 2.12; **A7R IV stand-in with a white scale (route A) 1.59 / 4.35**; nearest Sony profile (B) 1.99 / 5.46; **the file's matrices (route C, the owner's choice) 2.36 / 5.35**; exact colorimetry (the floor) 1.82 / 4.69. Per maker, A against C: Canon 1.66 against 2.17, Nikon 1.27 against 2.31, Fujifilm 1.61 against 3.65, Panasonic 2.01 against 2.77, Hasselblad 1.73 against 4.58. A beats C on 31 of 37 bodies. Sony bodies on the matrix route would be 2.97 against 0.51 for their own curves: decision 1 (§2) is strongly supported.

Caveats (full list in the report): the target is the curves' rendering, and a published matrix may be nearer the truth than the curves are; about 0.9 of C's gap is the published-matrix-against-curve mismatch (matrices fitted from the curves give 1.42) and cannot be split without captures; no phone or LinearRaw sensor has curves, so A against C is untested there; the old Canon and Nikon table in `research/canon-nikon-curves/` is stale (it predates the hue-push moves of 2026-10-25 and 26). The experiment covers three-plane Bayer bodies only; X-Trans, four-colour and LinearRaw files have no curves to score against.

## 17. Phases

Estimates are agent-days on the scale of the ARW effort, plus or minus 35 %, **re-cut on 2026-12-16 for the owner's answers**: every layout (answer 4), the opcodes in the first release (answer 3), our own export (answer 2), the converter files made by us (answer 7). The previous plan had 41 agent-days for Bayer-only input with the lens opcodes left out.

| Phase | Tasks (`docs/15`) | Work | Days |
|---|---|---|---|
| 0 | DN-01, DN-01b | this spec, the experiment, the converter files study, edits to `docs/00`, `02`, `03`, `14`, `15`, STATUS | done |
| 1 | DN-02, DN-03, DN-04 | extension list and neutral error (1.5); probe, TIFF and BigTIFF walker, IFD choice, compression 1 and 7, tiles, strips, interleave, planar, levels, `ActiveArea`, orientation, own-export detection (8); synthetic builder and fuzz (3.5) | 13 |
| 2 | DN-05 | Deflate and predictors, lossy JPEG, JPEG XL with its determinism test, floating-point and 24 and 32-bit samples | 8 |
| 3 | DN-06 | the Sony route from the converter findings: `MakN`, `SR2 `, registry lookup, equivalence gate | 5 |
| 4 | DN-07 | the matrix route: CCT iteration, interpolation, `M_route` with and without `ForwardMatrix`, `N = 4`, white balance, presets, device flag, Before view, labels, own export | 10 |
| 5 | DN-10 | all opcodes: reader, List 1 and 2 operations, GainMap and FixVignetteRadial in R3's stage, the warps in R9, the one-source rule, lens card, SDK checks | 20 |
| 6 | DN-08, DN-09, DN-11 | generic layouts: `CfaLayout`, per-phase levels, tiling by repeat, plane relabel (RYYB), monochrome, block binning (7); method G with prior fit, CPU reference, kernel, parity and gates (14); staggered layouts and `DefaultScale` (4) | 25 |
| 7 | DN-12 | noise priors, camera cards, entry points and facts-only copy | 5 |
| 8 | DN-13 | fetch set, oracle, golden entries, gates, STATUS | 6 |
| Not in the plan | | own profiles for makers with published curves (the study's phase 4; `research/canon-nikon-curves-2026-10-19.md`); a trained `jdd` per CFA family; the A7R IV stand-in | 12 and training time |

**About 92 agent-days (range 60 to 125).** **One release with every layout (the owner, 2026-12-16: "let's include everything in DMG plan"):** the first DNG release is phases 1 to 8, every layout and every opcode. Phases 1 to 5 (every Bayer DNG with its opcodes) are 56 days, phase 6 (the other layouts) 25, phases 7 and 8 (entry points and tests) 11. Phase 3 needs nothing more from the owner now that the converter files exist. [HUMAN] checks remain: a Mac pass over the Metal behaviour of the new kernels and the open dialog (DN-H3), and an optional legal look at layout patents (§12).

## 18. Risks

1. **Converter files may lose Sony data.** The maker note's offsets may point outside its block (ExifTool warns that the converter mishandles this for some Sony notes). Mitigation: model-string fallback; the study measured it (§4.1).
2. **Quiet wrong colour.** The CFA phase after `ActiveArea` and a repeat larger than 2, unmeasured colour for other sensors. Mitigation: strict readers, tests for each layout, the label.
3. **The matrix route is visibly worse than the stand-in for most Bayer bodies (§16).** Accepted by the owner. Mitigation: the label; §5.10 keeps the alternative.
4. **Method G may be too soft.** A linear reconstruction trails adaptive ones on edges. Mitigation: gate G13 measures it before it ships; the adaptive three-table version is the next step (§6.4).
5. **Phones differ most:** tiny photosites, in-camera noise reduction, Apple's processing, Quad Bayer and larger blocks. Mitigation: label, binning by default, no promise.
6. **JPEG XL on the two architectures (§14).** Mitigation: the test, then refuse.
7. **Opcodes double-correct or mis-order.** Mitigation: the one-source rule (§8.3), SDK checks (G12), the lens card says where the data came from.
8. **Test-file hygiene.** The licences of public sample sites are per file; converter files are our own derivatives made in a workflow, kept 3 days, never committed.
9. **A converter's colour matrix is Adobe's, not the maker's.** For a Sony converter file the registry's profile applies, so this matters only for bodies without a registry entry.
10. **The scope reaches toward every camera.** The route is the same for all; no per-camera work is promised.
11. **Patents on layouts.** Not assessed (§12).

## 19. Answers of the owner (2026-12-16)

The owner answered the thirteen questions of the plan on 2026-12-16. Each answer and what it changed:

| # | Question | Answer | Consequence |
|---|---|---|---|
| 1 | Colour route for other makers' CFA DNGs | **B: the matrix route for every DNG not routed to a Sony profile** | the stand-in is not built; §5.10 keeps it as a measured alternative with the experiment's numbers; §16 |
| 2 | Re-open our own DNG export | **yes, as any linear DNG without make** | detected first, never the Sony route, matrix route; §3, §10 |
| 3 | Lens opcodes | **apply, if possible** | all 14 opcodes applied in the first DNG release; former DN-11 is DN-10; §8 |
| 4 | X-Trans, Quad Bayer, four-colour | **extend the plan to support them, any DNG** | every layout, generic demosaic (method G), N-colour matrix; the few refusals are in §6.6; §6, §5.11 |
| 5 | Auto exposure | **A: the constant** | `CAMERA_GAIN_EV`; `BaselineExposure` only in the Before view; §5.7 |
| 6 | Product sentence | **no change in wording for the DNG release** | README, About, cask and `docs/00` description stay; only factual lines change; §11 |
| 7 | Converter files | **install Adobe DNG or an OSS alternative and do it yourself** | workflow `dng-convert.yml`, study note, no DN-H2 [HUMAN] task; §13 |
| 8 | Illuminant estimate for non-Sony | **no** | `AsShotNeutral` and presets only; §5.4 |
| 9 | Apple ProRAW | **yes: decode and label, ignore the masks** | §7.9 |
| 10 | "Convert to DNG first" line for ARW 6.0 | **do not add the line** | dropped; §4.6 |
| 11 | CAT | **option A: Bradford** | §5.5 |
| 12 | Gate numbers | **yes, as proposed** | §15; new gates are marked proposed |
| 13 | Own profiles for other makes | **not in this plan** | §17 |

## 20. Claims checked from the study

The study (2026-12-16) is the source of the file-format facts below. Each is checked against the repository or the sources named; where it was wrong or loose the line says so.

- `metadata.rs:398-400` rejects any file with `DNGVersion`: **confirmed**.
- `metadata.rs:435` `looks_like_sony`: **confirmed**.
- The silent CFA fallback: the study cited line 980; **the line is 995** (`parsed.unwrap_or(CfaPattern::RGGB)`).
- `raw_ifd_params` at `metadata.rs:642` accepts any compression with photometric and samples read from the IFD: **confirmed**; `classify` (line 765) then uses it.
- `layout.rs:294` `DecodeKind`: **confirmed**. `tiff.rs` classic TIFF only (magic 42 at line 479): **confirmed**.
- `detect.rs:106` `is_sony` treats an empty `Make` as Sony: **confirmed**, which is why the own-export check comes first (§3).
- `registry.rs:666, 673`: **confirmed**. `priors.rs` falls to `BodyClass::FullFrame`: **confirmed**.
- `deny.toml` bans `dng`, `rawler`, `rawloader`, `ljpeg`, `jpegxl-rs` and `tools/oracle` is outside it: **confirmed**.
- `zune-jpeg` 0.5 is already a dependency and `flate2` 1.1 with zlib-rs is in `ym-export`: **confirmed**. `jxl-oxide` is in `Cargo.lock` only through the oracle: **confirmed**.
- Licences of the crates in §12: **confirmed** on crates.io, 2026-12-16.
- The Adobe patent licence covers reading: **confirmed** from the licence text.
- The Sony maker note lives in `Adobe\0MakN`: see §4.1 (confirmed on Canon in the first check, and measured on Sony in the converter study).
- JPEG XL needs DNG 1.7.0.0; compression 34892 (lossy) is for 8-bit LinearRaw and masks: **confirmed** in the specification text.
- The interpolation and the iteration of §5.2 and §5.3: **read in the specification (chapter 6), implemented in the harness** and checked against curve-fitted matrices (§16). The `N > 3` forms of §5.11 are read from the specification and are checked by G14.
- Our export's tags (§10.1): **read from `crates/ym-export/src/dng.rs` lines 600 to 700** and `docs/09`.
- "Phone sensors have no published curves": **confirmed** in the rawtoaces data listing the repository pins.
- The literature of §6.4: titles, venues and years were checked against search results on 2026-12-16 (Condat ICIP 2009, Rafinazari and Dubois ICIP 2014, the Quad Bayer papers, Kokkinos and Lefkimmiatis 2018); Brainard 1994, Taubman 2000, Alleysson 2005, Dubois 2005 and Hirakawa and Wolfe 2008 are cited from memory of the standard references and are to be re-read when DN-09 starts. Whether Gharbi et al. 2016 trained an X-Trans model is **not verified** and is not claimed.
- "`OriginalRawFileData` is off by default": see the study note.

## 21. Decisions made while writing

- A DNG reader's strictness (§6.6, §7.5) is stricter than the ARW reader's: a missing or inconsistent CFA pattern is damage, not RGGB.
- The matrix is re-normalised so that `(1, …, 1)` is white, as the sensor map is, so a white-balanced neutral is neutral whatever the file's matrices say (§5.5).
- A Sony DNG whose mosaic the converter demosaiced is a Sony photo for its name and noise and a matrix-route photo for its colour (§3).
- The Before view of a matrix-route file uses `BaselineExposure`, not the Sony constant (§5.8).
- The experiment's CAT is CAT02 and the spec's is Bradford; the difference is measured (§16).
- **Own export first.** The own-export test precedes the Sony test because our export copies `Make` "SONY" (§3, §10.2). The camera card line for it is mine: "Yellowmoon export. Colours come from the matrices in the file." with a second line about the grade.
- **Block mosaics are binned by default** and full resolution is a setting without an app control (§6.4). Reason: exact, deterministic, quiet, 4 to 16 times less memory; the owner may ask for full resolution as the default once gate G13 shows how method G does on Quad Bayer.
- **Monochrome files render as grey** instead of being refused (§6.5): the owner's rule is to refuse only what cannot be rendered.
- **BigTIFF is read** (§7.1) for the same reason.
- **An unknown mandatory opcode renders with a line** instead of refusing (§8), for the same reason.
- **All opcodes are applied, not only the lens ones** (§8): a file's bad-pixel, banding and table opcodes are part of getting the raw data right.
- **No cut between releases** (§17): the agent's first reading shipped Bayer DNGs first and the other layouts in a later beta; the owner, 2026-12-16: "let's include everything in DMG plan", so the first DNG release has every layout (phases 1 to 8).
- **`raw.block_cfa` is a decode option** (`DecodeOptions::block_cfa`, `ym render --cfa-full`), not a field of the photo's settings: it changes what is decoded (section 27).
- **Black levels that a Bayer layout cannot hold are folded into the samples** (`BlackLevelDeltaH` and `V`, a black pattern larger than 2 by 2), section 27.
- **Staggered layouts and `DefaultScale` (DN-11, section 31).** (1) Layouts 2 to 5 are the honeycomb: the shifted axis has half the pitch, so the usual `DefaultScale` is 1 by 2 for layouts 2 and 3 and 2 by 1 for 4 and 5 (the specification's "differ by a factor of 2"); the shift is half a stored pixel on that axis. (2) Layouts 6 to 9 are read literally and separably (rows by parity in y, columns by parity in x, a half pixel each); the specification's text does not say more and no public file has these layouts, but the DNG SDK's renderer reads them the same way (measured, numbers in section 31). (3) Rows and columns are numbered from the `ActiveArea` corner, as the pattern is, and the specification's "even" (one-based) is the zero-based odd. (4) The scale is applied inside the one R9 resample (not as a second pass), the output is `round(crop * scale)` in integers, and the ratio is the nearest one with a numerator up to 2^15 and a denominator up to 2^13. (5) In the fit view the stagger is the mean offset of a bin, not per-photosite. (6) No camera-card sentence is added for a staggered layout: section 6 specifies none (DN-10 added no lens sentence for the same reason).
- **The `dng-convert.yml` workflow had a push trigger on the plan branch** only so that GitHub registered it for dispatch from a branch; the trigger was removed before the plan was merged, and the workflow runs by hand only (`docs/14`).

- **As built, DN-02 (2026-12-17).** The list is `ym_core::raw_files` (`RAW_EXTENSIONS`, `is_raw_path`, `is_raw_name`). The session's `NO_ARW_MESSAGE` ("No ARW files in what you dropped.") and the `NotArw` sentence stay as they were: the owner's brief for DN-02 is that an unknown extension gets the same sentence as today. The webview keeps the names `isArwPath` and `filterArwPaths`, with `.dng` added. The open filter lists both cases of each extension, as before.
- **Lossless JPEG category 16 follows `DNGVersion` (DN-13a, 2026-12-19; the coordinator, under the rule "pick the simplest reading", for `Xiaoyi_YIAC3_16bit_4x3.dng`).** In a DNG whose `DNGVersion` is below 1.1.0.0 the lossless JPEG difference category SSSS = 16 is followed by 16 extra bits, read like the extra bits of any other category (`v` if `v >= 32768`, else `v - 65535`); at 1.1.0.0 and above, and in every ARW, ITU-T T.81's reading stays (no extra bits, the difference is 32768). The decoder takes it as `ljpeg::Options::sixteen_extra_bits` (default false); only the DNG reader sets it, from the file's `DNGVersion`. The evidence is that the stream of the one public file that needs it is then consumed to its last byte and equals LibRaw's samples (§33).

## 22. As built: DN-03 (2026-12-17, branch `dn-03-reader`)

The reader is `crates/ym-raw/src/dng/` (`container.rs`, `probe.rs`, `cfa.rs`, `levels.rs`, `read.rs`, `adapter.rs`, `refusal.rs`). A DNG enters through the same `metadata::probe_source` and `decode_with_metadata` as an ARW, with `DecodeKind::Dng` and the whole description in `RawMetadata::dng`. The ARW path is untouched (every ARW test and golden hash is unchanged; `PIPELINE_VERSION` did not move). Decisions the sections above left open:

- **Our own walker.** `dng::container` walks classic TIFF and BigTIFF in both byte orders and the SubIFD and EXIF directories, with limits (4,096 entries a directory, 64 directories, depth 3, 8 roots, 64 MiB a value, 256 MiB of reads in all). `crate::tiff` is not changed, so the ARW reader cannot move. A BigTIFF is sent to the DNG reader at once: an ARW is never BigTIFF.
- **The reject is gone.** A file with `DNGVersion` is probed by `dng::probe_source`; any other TIFF without it is still `NotArw`.
- **Kind.** Own export (`UniqueCameraModel` "Yellowmoon AWG4", `ProfileName` "Yellowmoon", or `ym:PipelineVersion` in the first MiB of the XMP) is tested first; then Sony (a `Make` that starts with SONY and a model string with an ILCE-, ILCA-, ILME-, ILX-, NEX-, DSC-, DSLR-, SLT-, ZV- or UMC- prefix, or a Hasselblad rebadge); else other. DN-06 added the `Adobe\0MakN` test and the registry lookup (section 25).
- **Raw IFD.** `NewSubFileType` 0 and photometric 32803 or 34892, the largest area. BlackIsZero (1) is a candidate only when there is no CFA or LinearRaw IFD and the IFD has more than 8 bits or raw-only tags (a monochrome raw, not a preview). A file with no candidate is "not a raw".
- **The pattern is anchored at the stored origin (0, 0), not at the `ActiveArea` corner.** `CfaLayout::shifted(left, top)` gives the phase seen from the active corner; levels shift the same way. This is how the DNG specification defines `CFAPattern` and what LibRaw and rawler do (checked on the public files).
- **Strict `CfaLayout`.** A missing, short or long pattern, an index with no plane, a plane no index uses, an unknown colour code (0 to 6) or layout code (1 to 9): damaged, never RGGB. More than 4 planes: too many planes. A repeat above 16 by 16: pattern too large. `CfaLayout::bayer_2x2()` is the only bridge to the ARW `CfaPattern` and answers only for a rectangular 2 by 2 mosaic of red, green (twice) and blue; RYYB, four-colour, X-Trans, Quad Bayer and staggered layouts were `NotYet` at the adapter in DN-03; DN-08 and DN-09 (§27, §30) built them.
- **Levels.** `BlackLevelRepeatDim` with `BlackLevel` (`rows * cols * planes` values; any other count is damage), `BlackLevelDeltaH` and `V`, and a `WhiteLevel` per plane are read per phase and combined with the CFA repeat over the least common multiple. A lone `1` in `BlackLevelRepeatDim` is read as 1 by 1 (the Ricoh GR IV Monochrome writes it so); any other lone value is damage. Without `WhiteLevel` the default is `2^bits - 1`, and 65,535 when there is a `LinearizationTable`.
- **`LinearizationTable`** is applied while decoding, a plain lookup. A sample past the end of a short table takes the last entry; a table of 0 entries, more than 65,536 entries or a value above 65,535 is damage.
- **`ActiveArea` and `DefaultCrop`.** An `ActiveArea` that is empty or outside the image is damage. `DefaultCropOrigin` and `Size` are relative to the active corner and rounded to whole pixels; a crop that does not fit, or has a value that is not finite, is ignored (the active area is the crop). The orientation is the root IFD's `Orientation`, else the raw IFD's; a value outside 1 to 8 is upright.
- **Storage.** The strip and tile offset and count lists must have exactly the expected length, and every chunk must lie inside the file; otherwise damaged. Strips and tiles are one mechanism; planar files are interleaved after decoding; `RowInterleaveFactor` is undone per tile (a value of 0 or above the tile height is damage).
- **Compression 1.** 8 to 16 bits, rows padded to bytes, packed MSB first, 16-bit samples in the file's byte order. Narrower samples are `NotYet`.
- **Compression 7.** Our own decoder in `decode::ljpeg`. A stream with `N` components is put back as the number of samples of a pixel (LinearRaw, or one component of a mosaic); as a mosaic stored `N` times narrower (2 or 4 components: component `c` of frame pixel `j` is tile column `N * j + c`); or as the quad layout (4 components in a frame half as wide and half as high: component `c` of pixel `(j, i)` is tile sample `(2j + (c & 1), 2i + (c >> 1))`). Anything else is damage. A chunk may not decode to more samples than its nominal size.
- **Sample ceiling.** 1 Gi samples over all planes (too large), checked before any allocation. Chunks are decoded in rayon batches of 32 so memory stays near one image.
- **`NotYet` (typed, with the sentence "Yellowmoon can't read this kind of DNG yet.", `kind()` "unsupported")** for what later tasks read: Deflate, lossy JPEG, JPEG XL, floating point, samples above 16 bits or in different depths, uncompressed samples below 8 bits, `FillOrder` 2. **`SubTileBlockSize` other than 1 by 1 is `NotYet` too**: no public file has it and the specification's wording on how the blocks are ordered is not clear enough to implement without one. At the adapter: the mosaics above, LinearRaw with other than 3 planes, `BlackLevelDelta` tags and a black level pattern that does not fit 2 by 2.
- **Colour.** `ColorMatrix`, `ForwardMatrix`, `CameraCalibration`, `ReductionMatrix`, `AnalogBalance`, `AsShotNeutral`, `AsShotWhiteXY` and the illuminants are read with exact counts (`3N`, `N * N`, `N`; else damaged) and kept, unused. A file with more than one plane needs a `ColorMatrix1` or `ForwardMatrix1`, else "no colour information"; a one-plane (monochrome) file does not. `DNGPrivateData` and the three opcode lists are kept as raw bytes.
- **Errors.** `RawError::Dng(DngRefusal)` carries the sentence of section 6.6; `kind()` is "corrupt" for damage and "unsupported" for the rest; the detail for the log is in `detail()`.
- **Adapter.** A 2 by 2 RGB mosaic becomes `Layout::Bayer` with `black` and `white` in raster order and the crop and active area in readout coordinates (`None` when they are the whole readout); a 3-plane LinearRaw becomes `Layout::Ycbcr` 4:4:4 with interleaved data and levels in R, G, G, B order. The generic reader (`dng::decode`) returns any layout the probe accepts, and DN-08 will feed it to the pipeline.
- **Oracles (G1).** Samples (the whole stored image, after the table) are compared with LibRaw through `tools/oracle/dng_libraw_samples.py` (test `crates/ym-raw/tests/dng_public.rs`, which skips when `testdata/dng` is absent) and with rawler through `cargo run -p oracle --example dng_rawler`; `tools/oracle/dng_compare.py` also compares the CFA colour of every pixel, the levels, the orientation and the crop. Two oracle conventions differ from the file and are not ours to copy: LibRaw adds per-camera margins and evens the crop origin (the Pentax K-5 and K-7 and the Sigma fp differ from the tags by 10 columns, 2 rows and 1 row); rawler **dithers** the output of a `LinearizationTable` (up to one table step of noise, and a dithered 65,535 can wrap to a small value). The DNG specification and LibRaw do a plain lookup, and so do we. rawler's crop, active area, levels and orientation equal ours on all 19 files.
- **Not covered by a public file:** an `ActiveArea` with an odd corner (the public files have corners at 0 or even offsets), planar files, `RowInterleaveFactor` and BigTIFF. These have synthetic tests (`dng/tests.rs`); DN-04's builder and fuzz extend them.

## 23. As built: DN-05 (2026-12-17, branch `dn-05-decoders`)

The other decoders, in `crates/ym-raw/src/dng/` (`samples.rs`, `jpeg.rs`, `jxl.rs`, `read.rs`, `probe.rs`). The ARW path is untouched and `PIPELINE_VERSION` does not move.

**Read now:** Deflate (compression 8, `flate2` 1.1 with the pure-Rust `miniz_oxide` backend) with `Predictor` 2, 3 and 34892 to 34895 (the step in samples is the column step times the samples per pixel; the floating-point predictor is TIFF Technical Note 3 and gives big-endian sample groups whatever the file's byte order); lossy JPEG (34892, `zune-jpeg` 0.5 with `set_use_unsafe(false)`, 8 bits, 1 or 3 components); floating point of 16, 24 (sign, 7 exponent bits with bias 63, 16 mantissa bits) and 32 bits, raw, Deflate or JPEG XL; integers of 1 to 16, 24 and 32 bits; `FillOrder` 2 for uncompressed data. Inflate stops at the expected size, so a bomb is not expanded.

**Decisions**

- **Floats and wide integers.** `DngImage.data` and the pipeline's `RawImage` hold `u16`, and widening them would touch every ARW stage, so a float or wider-than-16-bit file is mapped into 16-bit **codes** by one affine map per file (`SampleMap { scale, offset }`, `code = round(v * scale + offset)`, clamped, NaN to 0). The map comes from the file's levels only, never from the pixels, so it is deterministic and the same for every tile. `span` is white minus the lowest black; the span becomes 16384 codes (14 bits; for an integer file of at most 14 bits the scale is 1), and black sits at code 2048, so there is about 1/8 span of floor under black and **about 2.9 spans of headroom above white**: highlights above the file's white survive, up to about 3.9 times white, and values beyond clamp at 65535. The probe rescales `levels` into codes, and `DngInfo.sample_map` records the map. **The precision cost** is 14 bits between black and white (a step of 1/16384 of the span), not the 24 bits of an fp32 mantissa. The six public float files (white 15488, black 2048, scale 1.219) lose at most 0.41 file units. No public file has a sample above its white level (the highest code equals white), so the headroom is covered by unit tests only. A default `WhiteLevel` is 1.0 for floats and `2^bits - 1` for wide integers. If a later task needs the full float range, `RawImage` must grow a sample type; DN-08 and DN-10 should read this first.
- **Predictors apply to Deflate only** and are ignored for other compressions, as the DNG specification has it; a float predictor on integers, or a horizontal one on floats, is damage.
- **An empty `LinearizationTable`** (count 0, as Apple writes it) is no table. **Mixed bit depths** per pixel are damaged, not `NotYet` as in DN-03. **`SubTileBlockSize`** other than 1 by 1 stays `NotYet`.
- **JPEG XL: lossless only.** `jxl-oxide` 0.12.6 is used without its thread pool, with an allocation limit. A lossless Modular stream is integer-exact and equal to libjxl's output (both Samsung Galaxy S24 files: 0 differences of 36,000,000 samples each) and decodes to the same f32 bits on x86-64 and on aarch64. A lossy VarDCT/XYB stream (Apple iPhone 15 Pro) differs between the two architectures (the f32 and the 16-bit hashes of a tile differ), and `jxl-oxide` also tone-maps such a stream when its `intensity_target` is above 255 (the Apple file's 1000 nits come out about 3.9 times darker in the low tones than libjxl's output). So the decoder accepts only a stream made of one full-size Modular frame without XYB, YCbCr, upsampling, Gabor-like or edge-preserving filters, noise, patches, splines or crop, and refuses the rest with "This DNG uses a compression Yellowmoon can't read." (`DngRefusal::UnknownCompression`). A truncated or broken stream is damaged. This is a narrower exit than §14's whole-JPEG-XL-out, flagged to the owner in `docs/STATUS.md`.
- **Lossy JPEG** is read to within the codec's own tolerance (the unit tests allow 6 codes on synthetic gradients). No public file has compression 34892; the converter's `-lossy` files would be the first (the coordinator can dispatch `dng-convert.yml`).

**Gates**

- **G1** (new files, against LibRaw 0.22.2 through `rawpy` and against tifffile with imagecodecs and libjxl as an exact oracle; the rawler numbers are in `docs/STATUS.md`): the six Canon 5D Mark III float files (`hdrmerge-bayer-fp16/24/32`, uncompressed and Deflate with predictor 34894), 23,384,000 samples each: against tifffile's exact floats mapped by the same map, **0 differences** for five files (tifffile cannot unpredict the Deflate fp24 file). Against LibRaw, which reads floats as 16-bit integers in file units: within 0.41 units (half a code) for the uncompressed files and fp16, and within 1.4 units for the Deflate fp24 and fp32 files, because LibRaw truncates in its Deflate float path (ours is exact against tifffile). G1 asks for 0 differences against LibRaw everywhere (the owner, 2026-12-17), which a float file cannot meet: LibRaw truncates the floats to whole file units and we round them to 14-bit codes, so the two disagree by up to one LibRaw step plus half a code. The owner answered on 2026-12-17 ("use the exact reader for floats, as suggested"): for floats G1 is 0 differences against an exact float reader, and LibRaw within one of its steps plus half a code. The test checks 1.5 file units today; DN-13 sets the bound per file from its map and adds the exact reader for the Deflate fp24 file (the DNG SDK's stage-1 image). The Samsung Galaxy S24 JPEG XL files (LinearRaw, 16 bits): LibRaw cannot read them; against libjxl 0 differences of 36,000,000 samples each; the SHA-256 of our decoded samples is pinned in `crates/ym-raw/tests/dng_public.rs`. The Apple iPhone 15 Pro file is refused (lossy).
- **G8**: lossless JPEG XL (the committed 48 by 32 by 3 fixture `src/dng/fixtures/lossless_48x32x3_u16.jxl` with its pinned SHA-256, and the Samsung stream) gives identical f32 bits on x86-64 and on aarch64 (run under qemu-user; the Apple-silicon Mac run is DN-H3). Lossy fails the test and is refused.
- `cargo deny check` passes (advisories, bans, licenses, sources ok); the crates and their licences are in `docs/14` and `NOTICE` item 18.

## 24. As built: DN-04 (2026-12-17, branch `dn-04-builder`)

The synthetic builder, the round trips and the fuzz targets of gate G9. The ARW path is untouched, no render changes and `PIPELINE_VERSION` does not move.

**The builder** is `crates/ym-raw/src/testgen/dng.rs` (`ym_raw::testgen::dng::DngBuilder`, behind the `testgen` feature like `ArwBuilder`, and only ever a dev-dependency). It is written from the DNG 1.7 and TIFF 6 specifications and shares nothing with the reader but the lossless JPEG encoder of `testgen::ljpeg_enc` and `flate2`: its own tag numbers, bit packing, predictors, 24-bit float, opcode layouts and sample map. It also says what a reader must give back (`DngBuilder::truth`: the stored image as 16-bit codes, and the map), so every test compares samples, not "does not fail".

| Knob | What it writes | Reader today |
|---|---|---|
| container | classic TIFF and BigTIFF, both byte orders, raw IFD in IFD0 or a SubIFD (with a preview decoy) | read |
| mosaics (`DngCfa`) | 2 by 2 Bayer in four phases, RYYB, RGBE (cyan stands in for the emerald: the plane codes stop at 6), CYGM, RGBW, X-Trans 6 by 6, Quad Bayer, Nona, Hexadeca, a 3 by 5 unnamed repeat, a 16 by 16 repeat, a one-plane mosaic, `CFALayout` 2 to 9 | read by `dng::decode`; at the pipeline entry every mosaic opens (Bayer by the ARW code, the rest by method G, §30; staggered layouts by §31) |
| LinearRaw | 1 to 4 planes, chunky and planar, plane colours in `CFAPlaneColor` | read; 1 and 3 planes at the pipeline entry; 2 planes the reader refuses; 4 planes `NotYet` (§30) |
| grey | `PhotometricInterpretation` 1 with `WhiteLevel` | read |
| samples | integers of 1 to 16, 24 and 32 bits (`FillOrder` 2 too); floats of 16, 24 and 32 bits | read; wide and float through the sample map, checked against the builder's own formula |
| compression | uncompressed; lossless JPEG with predictors 1 to 7 and one component, two or four columns, the 2 by 2 quad, or one per sample; Deflate with `Predictor` 1, 2, 3, 34892 to 34895; any other code through a `ChunkEncoder` closure (lossy JPEG 34892 in `gen_seeds` with `jpeg-encoder`, JPEG XL with the DN-05 fixture) | read; a predictor that does not fit the samples is damage |
| storage | strips (a short last strip) and tiles (padded edge tiles), `RowInterleaveFactor`, `SubTileBlockSize` | read; `SubTileBlockSize` other than 1 by 1 is `NotYet` |
| levels | `BlackLevel` with any `BlackLevelRepeatDim`, `BlackLevelDeltaH` and `V`, `WhiteLevel` per plane, `LinearizationTable`, `ActiveArea` (odd corners too), `DefaultCropOrigin` and `Size`, `DefaultScale`, `Orientation` | read |
| colour | `ColorMatrix1/2`, `CalibrationIlluminant1/2`, `CameraCalibration1/2`, `ForwardMatrix1/2`, `AnalogBalance`, `AsShotNeutral`, `AsShotWhiteXY`, `BaselineExposure`, `NoiseProfile`, and none at all | kept; none is `NoColourInfo` for a colour file |
| private data | `Adobe\0` with `MakN` (`II`, the original offset big-endian, the maker note of an `ArwBuilder` laid out at that offset) and further blocks (`SR2 `) | kept raw (DN-06 reads it) |
| opcodes | all 14 opcodes of §8.1, each with its payload as the specification lays it out, in any of the three lists with any flags, and an unknown ID | kept raw (DN-10 reads them); `parse_opcode_list` checks that a list is well formed |
| escape hatches | `raw_tag`, `root_tag`, `remove_raw_tag` replace, add or drop any tag, for the refusal tests | |

**Decisions.** (1) The `MakN` sub-block is written as §4.1 describes the converter's (the maker note offsets are absolute in a file of its own, so `ArwBuilder::maker_note_bytes(at)` lays the note out at the stated original offset). (2) `WarpRectilinear2` (opcode 14) is written as planes, then 15 coefficients per plane, then the centre; the byte layout is my reading of the DNG 1.6 text and DN-10 confirms it against `dng_validate` before it reads the opcode. The other 13 follow chapter 7 of the specification. (3) The plane codes of a mosaic are the distinct colours in code order, so `BGGR` is the pattern 2 1 1 0 over red, green, blue, which is how real files state it. (4) `DngBuilder::random(seed)` makes a valid file from a seed, at most 40 by 40; it feeds the sweep, the fuzz seeds and the mutation test, so the three agree on what a valid file is.

**Round trips** (`crates/ym-raw/tests/dng_builder.rs`, 28 tests, 1.9 s): 2,000 random configurations decode to exactly the samples written (a tally asserts the sweep reaches every layout, codec, sample type and storage at least five times); every layout of §6.2 is read back with its repeat, pattern, plane colours, `CFALayout` and phase; the lossless component layouts, 1 to 4 plane LinearRaw in every storage and codec, integers of every width in every codec and container, floats of 16, 24 and 32 bits through the sample map, levels, crops, the colour tags, the kind, the `MakN` block and all 14 opcodes in all three lists. The refusals are exact: `NoColourInfo`, `TooManyPlanes` (a five-plane mosaic and `SamplesPerPixel` 5), `PatternTooLarge`, `UnknownCompression` (four codes), `NotARaw`, `TooLarge`, `NotYet` for `SubTileBlockSize`, and some twenty cases of `Damaged` (a missing, short, long or out-of-range pattern, an inverted active area, chunks past the file, wrong level counts, a predictor that does not fit the samples, mixed bit depths) with no pattern ever read as RGGB. At the pipeline entry (`metadata::probe_bytes`, `decode::decode_bytes`) a layout is either held and decodes to the builder's codes or is `NotYet`; the test does not pin which, so DN-08 removes the `NotYet` cases without touching it.

**Fuzz (G9).** Two targets in `crates/ym-raw/fuzz`: `dng_probe` (`dng::probe_bytes`, `dng::sniff`, the ARW-shaped probe; a success must describe a consistent file) and `dng_decode` (`dng::decode_bytes` and `decode::decode_bytes`; a success has exactly `width * height * samples` samples), with the dictionary `fuzz/dictionaries/dng.dict` (header, tag, compression, predictor, opcode and `MakN` tokens). `gen_seeds --fuzz-root` writes 48 random builder files, one per layout, a Sony `MakN` file, a lossy JPEG and a JPEG XL file into both corpora (and eight into `probe`, `tiff_walker` and `decode_any`, which reach the DNG path too); nothing is committed. Both are in the nightly `fuzz` matrix with the same flags as the others (`-max_total_time=600 -rss_limit_mb=2048 -timeout=20`); the allocation ceiling is that 2 GiB RSS limit. The stable stand-in `tests/dng_mutation.rs` runs in every `cargo test`: 160 builder files mutated (byte flips, whole fields set to 0, 1, 0xFFFF, 2^20, 2^30, 0xFFFFFFFF, truncation, spans removed or doubled, the byte-order mark flipped) through every entry point, with a counting global allocator (a case that has 512 MiB requested at once fails: a quarter of the fuzz limit, for files under 10 KB) and a 10 second watchdog per case; 25 seconds by default, `YM_MUTATION_SECONDS` lengthens it. Numbers are in `docs/STATUS.md`.

**Reader fixes found by G9** (behaviour for every valid file is unchanged; `tests/dng_mutation.rs` holds the regression, which failed before the fix with "a 986 byte file had 2048 MiB requested at once"). A header that claims an image near the sample ceiling (1 Gi samples, 2 GiB of codes) in a file of a few hundred bytes made `decode_pixels` allocate and zero the whole output before it had read a strip, so one 1 KB file cost 2 GiB of resident memory and over a second, which is over the fuzz job's `-rss_limit_mb=2048`. Three places, each minimal: `decode_pixels` allocates the output after the first batch of chunks has decoded; `decode_deflate` reserves no more than 1,032 times the compressed length (the most Deflate can expand) and lets a real stream grow the buffer; `reassemble` decides how the components go back before it allocates the chunk. No panic and no hang was found.

## 25. As built: DN-06, the Sony route (2026-12-17, branch `dn-06-sony`)

- **Readers.** `ym_raw::dng::sony` reads `Adobe\0MakN` (a byte-order mark, the big-endian offset the note had in the ARW, then the note) through the ARW parser (`makernote::parse_at`, the same code with the offsets rebased) and `SR2 ` (mark, original offset, the SR2Private IFD and the encrypted sub-IFD) through `sr2::read_embedded`. There is no second Sony parser. The converter copies only `SR2SubIFDLength` bytes of the sub-IFD, so its last bytes are missing; the reader decrypts what is there (the cipher runs forward). The SR2 block gives black, white, white balance and the lens tables (the converter's raw IFD has none of them).
- **Kind.** A `MakN` note with a model ID or a file format makes a DNG Sony even without Make or Model; the own-export test is still first. The Sony route is: kind Sony, a CFA layout and compression 1, 7 or 8. A Sony LinearRaw file (the `linear` and `lossy` option sets) is Sony for its identity and takes the matrix route (DN-07).
- **Fields.** Model ID, ARW version, focus, AF area and ISO come from the note, so the registry lookup and the camera card match the ARW's (`raw_mode` is "DNG" by nature; DN-12 owns the sentences).
- **Levels (a decision; section 4.2 said DNG tags first).** The DNG black equals the SR2 black. The SR2 white (15360 on every body) is used when the SR2 black equals the DNG black at every position and the SR2 white is above the black and not above the DNG white; otherwise the DNG's. The converter writes white 16300 or 16383, and using it would expose the photo 0.09 EV differently from the ARW.
- **White balance.** `AsShotNeutral` first (gain 1024 times the green neutral over the plane's neutral, equal to the SR2 gains to rounding), SR2 as the fallback.
- **Lens (section 8.3).** `dng::lens` finds which kinds the opcode lists carry (vignetting ids 3 and 9, distortion ids 1, 2 and 14; chromatic aberration when the warp's coefficient blocks differ per plane). Per kind the file's opcodes win, else the Sony tables, else none. Opcodes are applied by DN-10; until then `OPCODE_LENS_APPLIED` is false and the Sony tables are used for every kind, so the photo is corrected once rather than not at all. The converter's CFA files carry only a `WarpRectilinear`.
- **Route switch.** `ym_core::dng_route` (`route_of`, `check`): the Sony branch is built, every other DNG gave `NotYet` for the matrix route in `Media::new`'s probe and decode until DN-07 built it (§26); since then the app and CLI open non-Sony and own-export DNGs.
- **Quirks** (the registry of section 10) are not applied to DNGs; the registry is empty.
- **Gate G2** (`crates/ym-core/tests/dng_sony_g2.rs`; skips when `testdata/dng-converter` is absent, fails instead when `YM_REQUIRE_DNG_CONVERTER` is set; release build, `YELLOWMOON_DATA` set). Per converter file: (1) identity, ISO and camera card equal the ARW's; (2) the samples inside the DNG crop equal the ARW's after clipping at white (the converter clamps to 14 bits), with black, white, white balance and lens equal; (3) both are rendered (the ARW reframed to the DNG's frame, estimates recomputed for each) and compared in median, p99 and max CIEDE2000, median gate 0.05. Files of the other option sets are rendered only when their input differs from the default set's (none did: uncompressed, embed, dng17, jxl and cr16 carry the same samples, levels, white balance, lens and identity as the default set). The `oldcompat` set (`-cr2.4 -dng1.1`) comes out demosaiced (LinearRaw, 3 planes): it is Sony for its identity, takes the matrix route (DN-07), and is checked for model ID only. The a7rm6 files are ARW 6.0 and have no ARW reader; they are checked for model ID 410 only.
- **Lossy cRAW.** The ARW decoder adds a quantisation-step plane for lossy cRAW files (a6000, a7m3_comp, a7rm5_lossy, a9m3_lossy, rx100m7); a DNG cannot carry it. **G2 compares the DNG with the ARW decoded without that plane** (the owner, 2026-12-18, question 49: "go with recommendation"), and against it every file meets the gate (0.0000). The difference against the ARW as read is information a converter DNG lacks, recorded here and printed by the test as an extra column: median 0.1175 (a6000), 0.7168 (a7m3_comp), 0.3401 (a9m3_lossy), 0.1159 (rx100m7) and 0.0341 (a7rm5_lossy). Rebuilding the plane from the samples is not in this plan; a person who has the ARW can open it.
- **G2 numbers (default set, median / p99 / max CIEDE2000, ARW decoded without the quantisation plane).** a1_lossless 0.0000 / 0.0001 / 1.65; a6000 0.0000 / 0.0001 / 0.42; a7m3_comp 0.0000 / 0.0129 / 6.37; a7m3_unc 0.0000 / 0.0001 / 1.94; a7m4_lossless 0.0001 / 0.0003 / 0.15; a7rm5_lossy 0.0000 / 0.0001 / 0.56; a9m3_lossy 0.0000 / 0.0074 / 2.29; rx100m7 0.0000 / 0.0357 / 6.61. Against the ARW as read (with the quantisation plane) the five lossy files give median 0.1175 (a6000), 0.7168 (a7m3_comp), 0.0341 (a7rm5_lossy), 0.3401 (a9m3_lossy) and 0.1159 (rx100m7). The a7rm6 files have no ARW to compare.

## 26. As built: DN-07 (2026-12-17, branch `dn-07-matrix`)

The maths is `crates/ym-color/src/dng_matrix.rs` (f64, no unsafe, one fixed elimination order); the fused chain is `FusedChain::build_matrix_route` in `chain.rs`; the switch and the card text are `crates/ym-core/src/dng_route.rs`. Numbers are in `docs/STATUS.md`. Decisions the specification left open:

- **The device flag is data.** The colour kernel multiplies by one fused 3 by 3 (C1 to C6 are fused on the CPU, `FusedChain`). The matrix route is another such matrix, so there is no second kernel path and no flag in the shader. The parity test (`crates/ym-gpu/tests/gpu_matrix_route.rs`) takes the route's matrices through `PreparedChain` and compares the C6 output with the f64 reference. The fourth column of `RouteMatrix` is for `N` = 4 and reaches the pipeline with DN-08, which supplies a four-plane input; `build_matrix_route` refuses any other plane count than three with `DngColorError::Planes` until then.
- **The switch.** `dng_route::uses_matrix_route(info)` is `!ym_raw::dng::sony::takes_sony_route(info)` (DN-06's rule: a Sony photo with a mosaic stored uncompressed, as lossless JPEG or as Deflate takes the Sony route; every other DNG, our own export and a Sony LinearRaw take the matrix route). DN-06's enum and entry points stay in the same module: `DngRoute`, `dng_route_of(meta)` (renamed from its `route_of`, which now returns the `MatrixRoute`), `check` and `require_built`. `Media` calls them unchanged; the matrix route is built, so `check` now refuses only a matrix-route file whose colour tags make no matrix or that has other than three planes (the reader's adapter refuses one and four planes first), with the `NotYet` sentence (a refusal DN-08 and DN-09 later cut down to four-plane LinearRaw and a `SubTileBlockSize` other than 1 by 1, §30). `route_of(meta)` is called inside `AutoEstimates::compute_scaled` and `PhotoCamera::new`; the route is held in `AutoEstimates.route` and is constant for a photo, so `ColorKey` is unchanged. The Sony branch is untouched and every ARW render is byte-identical; `PIPELINE_VERSION` did not move.
- **The chain.** `M = 2^EV * M_route(n_user) * diag(w_scene_initial / n_user)`. `n_user` is the as-shot white for Auto, the picked white for Pick white, `neutral_at_cct` through the file's matrices at 5500, 7500 and 3200 K for Day, Shade and Tungsten, `manual_neutral(kelvin, tint)` for Manual (tint scales the non-green planes by `2^(-t/100)`); LED and Fluorescent keep the as-shot white. Every stage of the Sony route between the camera and AWG4 is an identity, and `arri_native_to_awg3` carries `M_route` into AWG4.
- **Readout.** Kelvin is the CCT rounded to 50 K and held in 2000 to 11000 K; tint is `-50 log2(product of the non-green n_i / n_locus_i)` at that Kelvin, held in -50 to 50, so `Manual` at the readout reproduces Auto up to the rounding (tested).
- **The CCT.** Robertson's method with our own isotherm table, generated from the Krystek (1985) approximation of the Planckian locus in CIE 1960 `uv` (1 mired steps, 20 to 720 mired, perpendicular isotherms). Duv is positive towards magenta, as `SceneLight::duv`. The locus used for tint and presets is the blackbody below 4000 K and CIE daylight from 4000 K (`display::trim::daylight_xy`), as `WhiteBalance::Manual` already means. A white that does not converge in 20 passes returns the mean of the last two values and `converged = false`.
- **Illuminant codes.** 17 = 2856 K, 3 = 2850, 18 = 4874, 19 = 6774, 20 = 5503, 21 = 6504, 22 = 7504, 23 = 5003, 24 = 3200; the EXIF codes 1, 4 and 9 = 5500; 2 = 4200; 10 = 6500; 11 = 7500; 12 = 6400; 13 = 5000; 14 = 4200; 15 = 3450. Unknown codes or two equal temperatures give one illuminant (the first matrix holds). A file with a `ForwardMatrix` and no `ColorMatrix` takes the pseudo-inverse of its `ForwardMatrix` as the `ColorMatrix`.
- **Brightness convention.** The route divides by the as-shot neutral scaled to green 1, as the Sony route does with its white. The DNG SDK scales the neutral to its largest plane. They differ by the factor `max(n)` for a file whose neutral peaks under 1 (3 percent for the Pentax K-x); this is the exposure convention, not colour, and auto exposure is measured on the picture, so it is not adjusted. The G3 test uses the SDK's convention on both sides.
- **The Before view.** `CameraDefault::from_matrix(camera_to_rec709, gain_ev)` with `route.before_matrix(n_as_shot) * diag(w_init / n_as_shot)` and `BaselineExposure + BaselineExposureOffset` as the gain (`ym_core::pipeline::color::matrix_route_camera_default`). Auto exposure keeps `CAMERA_GAIN_EV`.
- **No estimator.** `AutoEstimates` for the route takes the light from the file (`matrix_route_light`): the as-shot neutral with the fallback classes and `FALLBACK_CONFIDENCE`; a file with no white balance gets confidence 0 and the default daylight.
- **Labels (section 5.8).** `dng_route::copy_of`: detected body "Make Model" (or "Yellowmoon export", or "DNG"), profile row "Matrices in the file", automatic row "{name} . file matrices", `stand_in` false. The note holds "{name}. Colours come from the matrices in the file." and, on separate lines and only when they apply, the own-export line, "Before shows a generic camera rendering.", "No white balance in this file." and "The light in this file is unusual. Its colours may be off." (the CCT iteration of the as-shot white did not settle in 20 passes).
- **Our own export** has `UniqueCameraModel` "Yellowmoon AWG4", one D65 illuminant, `ForwardMatrix1` and `AsShotNeutral` 1,1,1, so `M_route` is the identity to 7.3e-8 (G15). The decoded pixels equal the codes the writer stored exactly, all w*h*3 samples (`round(65535 * clamp(x / x_white, 0, 1))` in f64, `x_white` from the `DngReport`); the exact equality applies to the stored codes, not to the scene floats. The make of the exported photo stays in the file and does not route it.
- **Not built here.** Four-plane and monochrome input to the pipeline (the maths and its unit tests are here, the plumbing is DN-08 and DN-09); the cards' noise priors and the f/0 fix (DN-12).

## 27. As built: DN-08 (2026-12-17, branch `dn-08-cfa`)

Generic CFA plumbing: every layout of section 6.2 now leaves the adapter as a `Layout`, and the raw stages up to the demosaic take it. **Bayer files take exactly the code they took before** (every ARW test and golden hash is unchanged).

- **`Layout` has two new variants** (`crates/ym-raw/src/layout.rs`): `Cfa { cfa: CfaLayout, levels: PhaseLevels, active_area, crop }` for a mosaic of any other repeat, and `Linear { planes, plane_colors, gray, levels, active_area, crop }` for LinearRaw. `Layout` is `Clone` and no longer `Copy` (the new variants own tables). `RawImage::is_reduced()` is true for `Ycbcr` and for `Linear` with three planes; `channels()` is the plane count. The interim "LinearRaw as `Ycbcr` 4:4:4" is gone; a three-plane LinearRaw has the same path as before, and now also keeps its active area and crop.
- **Which layout a file gets** (`dng/adapter.rs`): (1) the repeat is first reduced to its smallest period (a plain RGGB written as 4 by 4 is 2 by 2); (2) a block mosaic is binned (below); (3) a 2 by 2 mosaic of three planes with one plane twice is `Layout::Bayer` (`CfaLayout::bayer_roles()`): the doubled plane takes the green role, of the other two the lower plane index takes red and the higher blue. For RGB planes the roles are the colours; for RYYB and the like (`relabelled`) `BayerRoles::planes` names the file's plane in each role, so that DN-07 can put the columns of the colour matrices in the same order; (4) one plane (a one-plane mosaic or one-plane LinearRaw) is the grey path: the plane is copied to three, `Layout::Linear { planes: 3, gray: true }`, which takes the camera-RGB path (`M_route` is the identity there, DN-07); (5) any other mosaic, four colours included, is `Layout::Cfa`; (6) LinearRaw keeps its planes.
- **Block mosaics.** `CfaLayout::block_factor()` finds the largest `m` of 2 or more for which every `m` by `m` block of the repeat is one plane (Quad Bayer 2, Nona 3, Hexadeca 4), from the pattern alone. By default (`BlockCfa::Bin`) each block is averaged into one photosite: the integer mean rounded half up, over whole blocks anchored at the top-left pixel; the remainder rows and columns are dropped; the black level of a binned photosite is the mean of its block's black levels (so the mean of the samples has it) and the white level is the plane's. The active area and crop become the largest rectangle of whole blocks inside them. The result has the layout of the blocks' own pattern (Bayer for Quad Bayer). `BlockCfa::Full` keeps the mosaic as stored (`Layout::Cfa`). **The setting is `DecodeOptions::block_cfa`, not a field of the photo's `Settings`**: it changes what is decoded, a settings change does not decode again, and the first release has no control for it. The CLI sets it with `ym render --cfa-full` (`CoreSettings::block_cfa`, `CoreOptions::block_cfa`, `Media::with_block_cfa`). Binning happens after the whole image is decoded, not tile by tile as section 7.4 wishes: a 200 MP file holds its full-resolution plane once, at decode time (open for DN-05, which owns the decoders).
- **Levels.** A `Layout::Cfa` and a `Layout::Linear` carry `PhaseLevels` (black per phase of the least common multiple of the mosaic's and the black level's repeat; white per plane). A `Layout::Bayer` carries four numbers (`RawImage::black` and `white`, per position of the 2 by 2 raster, as for an ARW), so a black level that the four numbers cannot hold is **folded into the samples**: the sample becomes `round(sample - extra)`, clamped to 0 to 65,535, where `extra` is `BlackLevelDeltaH` plus `V` of its column and row (zero outside the active area) and, for a black pattern larger than 2 by 2, the black of its phase minus the black of its position. This is exact for integer levels. A saturated sample then reads `extra` below the white level, which the 0.5 % margin of the clip rule absorbs for any real file (a row delta larger than 0.5 % of the range would not be). The deltas are folded for every layout; the pattern only for Bayer. These removed the three `NotYet` cases of the adapter (a black pattern larger than 2 by 2, `BlackLevelDeltaH` and `V`, LinearRaw with other than three planes) and the mosaics.
- **The pipeline** (`crates/ym-core/src/pipeline/raw.rs`, `graph.rs`). `FrameData::beyond` (`Beyond::Mosaic { map, levels }` or `Beyond::Planes(n)`) is set for a frame the 2 by 2 stages cannot hold; `FrameData::cfa` is then a placeholder. The pattern and the levels are shifted to the image area's corner, as the Bayer pattern is. R1 for such a mosaic is `ym_gpu::cpu::phases::normalize_phases` (the phase `(y mod rows) * cols + (x mod cols)`; `PhaseMap`, `PhaseLevels`, the clip mask; the same expressions as `normalize`, so a 2 by 2 mosaic gives its bits, tested for the four Bayer orders, with and without `qstep`); tiling by the repeat is `PhaseMap::aligned_tile` (a tile whose corner is a multiple of the repeat has the frame's phases). `RawPlan::new` checks the levels of every phase, sets `has_clipped` false (R5 does not run) and leaves the CA to R9 (R5b does not run). `generic_r1` runs R1 and the clip mask; `generic_demosaic` is the placeholder of method G and returns `RenderError::NotYet` ("Yellowmoon can't develop this kind of photo yet. Skip it and open the others."); `DN-09` replaces its body. The raw group (`Job::group_backing`) runs R1 and stops there; the sigma plane, the full chain and the raw prefetch refuse such a frame before they read it as a 2 by 2 mosaic.
- **The noise estimator's plane reader** is `ym_noise::estimate::U16Phases` (a `PlaneSource` that normalises per phase and per plane; `plane_block_means(plane)` gives the `P` by `P` block means the estimator fits on for a mosaic that is not 2 by 2). The estimator itself is not changed; DN-12 wires it to a file.
- **The automatic estimates** (`auto.rs`) read a `Layout::Cfa` through the phase table (a plane that is not red, green or blue adds to no channel of the preview) and take `Linear` with three planes as camera RGB; LinearRaw with two or four planes is `AutoError::BadImage`, which is not reached: the reader refuses two planes and `dng_route::check` refuses four (§30).
- **The camera card** gets `CameraCard::layout_note` (`ym_raw::dng::layout_line`): "Quad Bayer: binned to 12 MP" (also "Nona" and "Hexadeca"; under 1 MP one decimal; with `BlockCfa::Full`, "Quad Bayer: full resolution", which the card cannot show for a run of `ym render --cfa-full` because the card is made from the probe) and "Black and white raw. Colour controls do not apply." for one plane. No line for a mosaic that is not a block mosaic: the spec gives none.
- **Tests.** `crates/ym-raw/src/dng/tests.rs` (the layouts, the roles, binning, the levels and the folds), `ym-gpu` `cpu::phases` (5), `ym-noise` `U16Phases` (3), `crates/ym-core/tests/cfa_layouts.rs` (synthetic X-Trans, RGBE and Quad Bayer DNGs through decode, `FrameData`, `RawPlan`, R1 and the stop).

## 28. As built: DN-10 (2026-12-17, branch `dn-10-opcodes`)

**Fixes to DN-03 and DN-04 found here.** The opcode list tags are 51008, 51009 and 51022 (0xC740, 0xC741, 0xC74E); DN-03's reader and DN-04's builder used 0xC51D, 0xC51E and 0xC51F, so no opcode of any file was ever read before this task. DN-04's `WarpRectilinear2` layout was wrong; it is now per plane 15 radial coefficients (powers of `r`) plus 2 tangential plus 2 valid-range numbers, then the centre (2 doubles) and a `u32` reciprocal flag, and `dng_validate` 1.7.1 accepts the files. `DngBuilder::with_raw_opcode_bytes` writes damaged lists for the fuzz tests.

**Reader.** `crates/ym-raw/src/dng/opcodes.rs` parses the three lists (big-endian, every length and offset checked, no panic on truncation or any flipped byte) into typed opcodes; `WarpRectilinear` merges IDs 1 and 14 (version 1 `kr0..kr3` are the powers `r^0, r^2, r^4, r^6`, valid range 0 to 1). Region, plane range and pitch are checked against the image; an opcode that does not fit is not applied. A mandatory opcode with an unknown ID, a bad size or a wrong list is not applied and counted in `OpcodeLists::not_applied` (the lens card sentence); an optional one is skipped without a word. The preview-skip bit is read and never acted on.

**Where each runs, as built.**

| Opcode | Stage |
|---|---|
| List 1: `MapTable`, `MapPolynomial`, `Scale*`, `Delta*`, `GainMap`, `FixBadPixelsConstant`, `FixBadPixelsList`, `TrimBounds` | decode, on the integer samples before levels (`ym_raw::dng::opcodes::apply_list1`); a List 1 `TrimBounds` is applied to `DefaultCrop` in stored coordinates (the SDK ignores it there) |
| List 2: `Delta*`, `Scale*`, `MapTable`, `MapPolynomial` | after R4: the gains `g0` are taken out of the balanced mosaic, the operations run, the gains go back (`OpcodeStage::apply_mosaic`, carried in the `VignetteProfile`); the values the opcodes see are the levels' output, as the SDK's |
| List 2 and 3: `GainMap`, `FixVignetteRadial` | the same stage as the value operations of their list (vignetting), CPU and kernel; the opcode kernel interprets the ordered list, so the order of the file is kept |
| List 3: `MapTable`, `MapPolynomial`, `Scale*`, `Delta*` | R6b: divide by `g0`, apply, multiply back, straight after the demosaic (`Chain::apply_r6b`; on the device `StageGains::planes`) |
| `WarpRectilinear`, `WarpRectilinear2`, `WarpFisheye` | `LensGeometry::from_warp` in R9; the CA part (planes that differ) runs on the mosaic in R5b |

**Conventions fixed against `dng_validate`.** Warp positions are pixel indices; centre is `c * (W, H)`; `maxDist` is the farthest corner of `[0,W] x [0,H]` of the whole image; `r` is clamped to 1 and to the valid range; the tangential terms are `dxTan = 2 kt0 dx dy + kt1 (r^2 + 2 dx^2)`, `dyTan = 2 kt1 dx dy + kt0 (r^2 + 2 dy^2)`; the reciprocal form divides by the polynomial; the fisheye ratio is `(kr0 a + kr1 a^3 + kr2 a^5 + kr3 a^7) / r` with `a = atan(r)`. `GainMap` map points span the whole image at pixel centres, bilinear, clamped. `FixVignetteRadial` takes the centre and `maxDist` from the whole image and the pixel centre `+ 0.5`. Lists 2 and 3 use coordinates relative to `ActiveArea`, List 1 the stored ones. Delta units are codes over 65535 for integer images and normalised for float images. List 1 arithmetic is done in f32 as the SDK does (`x = v / max`, the operation, clamp, `(x * max + 0.5)` truncated) so integer results are exact.

**Where the engine differs from the spec text, on purpose.** List 2 value operations run after R4 on the mosaic with the gains taken out and put back around them, so they see the levels' output; with black levels other than 0 and white other than 65535 they act on normalised values (the SDK's own stage 3 does the same). **The device runs every opcode stage** (see "On the device" below); a DNG with opcodes renders and exports on the device like any photo, with no CPU route and no note. The warp's CA on the mosaic uses the radial curves along the horizontal (the same one-dimensional `K_c(r)` the Sony path uses), so a decentred or tangential CA is only corrected approximately there. List 1 `MapPolynomial` follows the specification; the SDK's output saturates to 65535 on an irregular subset of pixels (a SDK quirk). `FixBadPixelsList` rectangles and the mean-of-neighbours rule are our own reading of the specification text; listed points match the SDK exactly, rectangles do not.

**A warp that does not bend green is not a distortion (a decision the spec did not settle).** The converter writes a `WarpRectilinear` whose green polynomial is exactly `1` (and tangential terms 0) for a1, a6000, a7m3 and a7m4: only red and blue differ from green (a lateral CA), and the Sony distortion table is the only distortion in the file. Taking the warp as "the file's distortion" would drop a 30 to 85 px edge correction that the ARW of the same photo gets (measured with `warp_against_sony_table`, ignored, local: a1 32 px, a6000 86 px, a7m3 75 px, a7m4 37 px at 95 percent of the half diagonal; the rx100m7 warp does bend green and is within 2 px of its table). So `OpcodeLists::lens_kinds` counts distortion only when the green plane (or the only plane) of a rectilinear warp differs from the identity (`warp_has_distortion`; a fisheye warp always counts), and the CA when the planes differ. A warp with identity green and different planes is the CA source of that file and Sony's table stays the distortion source. `dng::lens::OPCODE_LENS_APPLIED` is now true and `DngInfo::lens` is built from these kinds.

**One source per kind (§8.3), and the Sony route.** `RawPlan::new` asks `LensPlan::of` (`dng::lens`, one place) which source serves each kind: on the Sony route Sony's tables for every kind the file has a table for, the file's opcodes for a kind it lacks; on every other file the opcodes for their kinds and Sony's tables (when there are any) for the rest. The tags of a kind the opcodes serve are cleared (when the switch is on) and a kind Sony's tables serve loses its opcodes (a vignetting opcode's operations are dropped from the stage, a warp from the plan; the warp that stays keeps only the kind it serves). `decode.lens_corrections` and `decode.chromatic_aberration` keep their meaning for both sources. Tested with tables put into a decoded file by hand (`tests/dng_lens_source.rs`: the opcode rule on a generic file, the Sony-route rule on a file marked `DngKind::Sony`, and the converter's identity-green warp).

**The lens card wording** (`LensLine` in `crates/ym-core/src/camera.rs`, used by the app's camera card and by `ym info` and `ym info --json`, DNG only): "Lens corrections: from the file (vignetting, distortion)", "Lens corrections: from the file (vignetting) and Sony's tables (distortion)", "Lens corrections: Sony's tables", "Lens data: none"; the kinds are named vignetting, distortion, chromatic aberration. A Sony-route file whose tables win reads "Lens corrections: Sony's tables" even when the file carries opcodes, and a file whose tables lack a kind its opcodes carry reads the mixed wording. When a mandatory correction was not applied the note "A correction in this file is not applied." follows. One test per wording. The camera card has no TypeScript twin yet, so no bindings were regenerated.

**G12 (against the SDK's own rendering, `dng_validate` 1.7.1; `tests/dng_opcodes_sdk.rs`).** List 1 (SDK stage 2, 3072 samples each): `MapTable`, `ScalePerColumn`, `DeltaPerRow`, `FixBadPixelsConstant`, `FixBadPixelsList` (points): 0 differing samples. List 2 and 3 value operations (stage 3, units of white at 1.0): `GainMap` 7.7e-6, `FixVignetteRadial` 1.7e-5 (bound 2e-4); `ScalePerRow`, `ScalePerColumn`, `DeltaPerRow`, `DeltaPerColumn`, `MapPolynomial` 7.7e-6, `MapTable` 3.0e-8 (bound 3e-5). Warps against the SDK on a smooth scene: `WarpRectilinear`, tangential off-centre, per-plane CA, `WarpRectilinear2`, reciprocal and `WarpFisheye` 1.3e-4 to 1.4e-4 (bound 2e-4). The SDK's own warp resample puts its positions 0.06 to 0.07 px from the exact ones, so against the analytic scene (the written fallback of §8.4: an implementation from the specification text, no SDK) our error is 9.4e-6 to 9.6e-6 for every warp.

**On the device (rework, 2026-12-18).** The raw chain on the device runs every opcode stage, in the CPU's stages and order, with no CPU route and no graph note (`OPCODES_NOT_ON_DEVICE_NOTE` is gone, and so is the fallback of `reduced_params`). `kernels::opcode` holds two kernels. `opcode_stage.wgsl` is an interpreter of the ordered list (kinds `DeltaPerRow`, `DeltaPerColumn`, `ScalePerRow`, `ScalePerColumn`, `MapTable`, `MapPolynomial`, `GainMap`, `FixVignetteRadial`; a header of 21 words per opcode in a storage buffer; `StageGains` says whether the gains `g0` are unwrapped per mosaic position, per plane or not at all); `warp.wgsl` is R9's warp. The chain (`ym_gpu::chain`): the list 2 stage runs after the prep kernel (R1, R3, R4) and before R5, so the highlight reconstruction and R5b see what the CPU's see; R6b runs on the demosaiced planes before the denoise; R9 is the warp kernel when the geometry is a warp (`LensKernel::Warp`) and the table kernel when it is Sony's (`LensKernel::Table`). A geometry that needs both in R9 (a warp's CA in R9 and Sony's distortion table) is refused by the kernels (`GpuError::InvalidInput`) and the CPU makes it; the Sony-route rule never makes one, because a kind has one source and the warp's CA runs on the mosaic in R5b. The prep kernel's vignetting is skipped when the profile carries no Sony table (`VignetteProfile::is_flat`). **The fit view** (the reduced path, `GpuReduced`, CPU `reduced_bayer`) applies lists 1 and 2 and the warp at `1/k` exactly as the full render does (list 1 at decode; list 2 on each slab after prep; the warp through `plan.lens_at(k)`), on the device and on the CPU. List 3's smooth vignetting (`GainMap`, `FixVignetteRadial`) is applied on the mosaic with list 2 (`VignetteProfile::fit_stage`), before the binning; at this scale that is R6b's result to within the binning's blur. It does **not** apply list 3's other value operations (`Delta*`, `Scale*`, `MapTable`, `MapPolynomial`): they are defined at photosite positions after the demosaic, and the fit view bins `k` by `k` photosites before it makes a colour picture, so a per-row or per-column operation has no row or column to act on and a table or polynomial applied to the mean of a bin is not the mean of the operation (the difference is of the order of the operation's curvature times the variance inside a bin). The 100 percent view and every export apply them all. No converter or public file has such a list 3 operation (the converter's list 3 holds the warp; the phones' and DJI's hold `GainMap` and `FixVignetteRadial`).

**Mosaics of another repeat and linear files (method G, DN-09; merged 2026-12-18).** A frame that takes the generic path (X-Trans, four colours, a block mosaic, monochrome) or is camera-processed RGB has no R3, R5, R5b or clip mask, and its opcodes are applied where the stage exists instead of being dropped: list 1 at decode as everywhere; list 2 (every value kind, `GainMap` and `FixVignetteRadial` included) on each tile's normalised buffer before method G (`OpcodeStage::apply_samples`, by absolute position, so a tile equals the frame; with no gains around it, the values being the levels' output; the host does this for the CPU and the device alike, and the cached full image is keyed by the list 2 stage); list 3 on the demosaiced image after the gains (R6b, `apply_rgb`) and the warp in R9 after the tail, with the warp's CA in R9 because there is no 2 by 2 mosaic for R5b. A linear file's list 2 acts on the image like its list 3. **Fixed on the way:** these frames never ran R9, so a file with a warp had a render of the full frame next to a plan of the cropped size; both are now consistent. At 1/`k` (`k > 1`) only the vignetting kinds run on the binned image, `GainMap` and `FixVignetteRadial` of list 3 (and of list 2 for a linear file), each evaluated at the full-resolution position of the bin's centre, `(place + index) * k + k / 2` (`OpcodeStage::apply_rgb_binned`); the other kinds are left out, as in the Bayer fit view above, and a method G frame's list 2 is exact at every `k` because it runs at full resolution before the demosaic. At `k = 1` (100 percent and exports) every operation runs, exactly. Tests: `cpu::opcode` (the bin-centre positions, the kinds left out, `k = 1` equal to `apply_rgb`) and, in `dng_lens_source.rs`, an X-Trans file with a list 3 `FixVignetteRadial` and a linear file with a list 2 `GainMap`: the `k = 4` render equals the `k = 1` render box-binned by 4 to 2.7e-3 and 2.1e-3 (bound 5e-3, the lift's change over a bin times the texture inside it); the earlier placement, in binned pixels, missed by 1.6e-1 and 8.1e-2. Nothing is left unapplied on these layouts, so no lens-card sentence is added; LinearRaw of two or four planes still waits for the colour route and is refused before any opcode matters. Test: `crates/ym-core/tests/dng_opcodes_gpu.rs` (`opcodes_apply_on_an_x_trans_mosaic_and_the_device_matches_the_cpu`: a 600 by 504 X-Trans file with a list 2 `GainMap` and a list 3 warp with differing planes: the render is smaller (586 by 492, the warp's crop) and darker (mean 0.280 against 0.307) than the same file without opcodes, and the device's method G agrees with the CPU's to 5.1e-7 worst and 4.9e-8 mean, bound 2e-5).

**G16 (opcode part, CPU against kernel, lavapipe).** The bound is 2e-5 absolute. Warp kernel against the CPU: rectilinear cases (radial, barrel, tangential off-centre, valid range, reciprocal, CA planes, CA on the mosaic, a frame inside a larger image, binned by 2) 3.6e-7, fisheye 6.4e-6. Opcode stage kernel, all eight kinds in one list (a per-row delta, a per-column scale, a table, a polynomial, a gain map, the radial fix), against the CPU: three planes with the gains unwrapped 2.4e-7, an area with a pitch 1.5e-7, no gains 1.2e-7, a mosaic 1.5e-7. Tile equals frame: warp tiles of 32, 64 and 100 px are bit-equal to the whole output (3.0e-7 from the CPU); the stage's mosaic tiles of 32 and 50 px are bit-equal to the frame. **Whole chain** (`crates/ym-core/tests/dng_opcodes_gpu.rs`: a synthetic 700 by 520 RGGB DNG with a list 1 `DeltaPerColumn`, a list 2 `GainMap` and `FixVignetteRadial`, a list 3 `ScalePerRow` and a `WarpRectilinear` with different red, green and blue planes, rendered in 256 px tiles through the session): the device reports one range `R1..R9` on the device and no note about the opcodes; the display-linear picture differs from the CPU's by 4.4e-4 at the worst and 3.2e-7 on average (bounds 2e-3 and 1e-5: the 2e-3 is the allowance `render_gpu.rs` states for the same chain with no opcodes, whose one tie-flipped demosaic sample makes the worst difference; the opcodes add under 2e-5); the same render in one tile of the whole frame is bit-identical to the tiled render; the fit view is within 1 code of 8 bits of the CPU's. Tests: `crates/ym-gpu/tests/gpu_opcode.rs` (6), `cpu::warp` (10), `cpu::opcode` (9), `kernels::opcode` (2), `dng_opcodes_gpu` (1).

**CA placement measurement** (`crates/ym-core/src/pipeline/raw/dng_ca_placement.rs`, ignored, local; converter files, red and blue rms displacement against green in px over the patches of the output, `lateral_ca_residual`):

| File | CA on the mosaic (R5b) red / blue | CA in R9 red / blue | Distortion only red / blue |
|---|---|---|---|
| a6000 | 0.266 / 0.359 | 0.313 / 0.504 | 0.252 / 0.375 |
| rx100m7 | 0.335 / 0.458 | 0.452 / 0.592 | 0.533 / 0.534 |
| a7m3 (uncompressed) | 0.067 / 0.075 | 0.147 / 0.092 | 0.132 / 0.083 |

R5b is better in all three files, by 0.05 to 0.15 px on average and by up to 0.6 px in the outermost radius band (a6000 blue 1.02 to 0.43); the threshold of §8.1 (0.1 px) is met on blue in a6000, on both in rx100m7 and on red in a7m3, so the render uses R5b for a warp's CA. In R9 it is still used when the file has no 2 by 2 mosaic.

**G2 after DN-10 (the render of a converter DNG against its ARW, `dng_sony_g2`; the gate is as written, a median CIEDE2000 of 0.05 for every file, and `G2_MEDIAN_DELTA_E_OWN_OPCODES` is gone).** On the Sony route Sony's tables win for every kind (§8.3), so the converter DNG's lens tables, its levels and its white balance equal the ARW's again and the two renders have the same size (the full frame is compared, no common centre). Default render mode (`YM_G2_RENDER` unset, release, `YM_REQUIRE_DNG_CONVERTER=1`, 70 rows in seven sets of ten; the `default` set is shown), median / p99 / max CIEDE2000: a1_lossless 0.0000 / 0.0001 / 1.6496 (8578 x 5718); a6000 0.0000 / 0.0001 / 0.4202 (5838 x 3892); a7m3_comp 0.0000 / 0.0129 / 6.3678 (5870 x 3914); a7m3_unc 0.0000 / 0.0001 / 1.9352 (5860 x 3906); a7m4_lossless 0.0001 / 0.0003 / 0.1537 (6942 x 4628); a7rm5_lossy 0.0000 / 0.0001 / 0.5585 (6240 x 4160); a9m3_lossy 0.0000 / 0.0074 / 2.2860 (3912 x 2616); rx100m7 0.0000 / 0.0357 / 6.6066 (5472 x 3648); the a7rm6 files have no ARW reader (identity only). **Met on every file** (every median is 0.0000 or 0.0001; the other six sets repeat the default set's input in other containers and are identical by construction; the `oldcompat` set is checked for identity). Zero samples differ in every file. An earlier run of this rework with the file's own warp as the lens source (before the Sony-route rule) gave medians of 0.01 to 0.32 and, before the identity-green rule, 3.9 to 5.2 (owner's question 50, `docs/STATUS.md`).

**Public files.** Parsed with the reader: Google Pixel 3a and 4a (four List 2 `GainMap` and a List 3 `WarpRectilinear`: vignetting and distortion), DJI Mini 3 Pro and Sigma fp x3 (List 3 `WarpRectilinear` and `GainMap`: vignetting and distortion), Leica X2 (List 3 `WarpRectilinear` with per-plane differences: distortion and CA), iPhone 6s Plus (List 3 `FixVignetteRadial`: vignetting). The two Samsung S24 files carry four optional `GainMap`s whose area (columns to 5327) is larger than the stored 4000 by 3000 image, so they are not applied (optional, silent). The other public files carry no opcodes. No file has a mandatory opcode of an unknown ID. The converter files carry a List 3 warp (distortion and CA, three planes) and, for lossy ones, a List 2 `MapPolynomial`.

## 29. As built: DN-12 (2026-12-18, branch `dn-12-cards`)

Noise priors, camera cards, the `ym info` route lines and the missing-exposure-data fix. No ARW render changes by a bit and `PIPELINE_VERSION` does not move: an ARW's noise key, prior and card are the ones it had.

**Noise keys.** An ARW and a DNG from a Sony body keep the unqualified model string as the key their estimates pool under (`ym_core::auto::pool_key`), so a Sony DNG is keyed and seeded as its ARW. Every other DNG is keyed "Make Model" (`ym_noise::priors::qualified_model`; the make is not repeated when the model starts with it: "PENTAX K-5"); a file with no make is "DNG Model", and our own export is "Yellowmoon export" (its `Make` and `Model` are those of the photo it came from, and it is never read as a Sony body). In `PriorStore::prior_for` a body of another maker never matches a Sony model ID or a Sony model string (`CameraContext::make`, `is_sony_or_unknown`), so a Pentax or a phone can no longer fall into a Sony class by a lucky model string.

**Sensor class.** From the EXIF crop factor, as pixel pitch gets it (`FocalLengthIn35mmFilm / FocalLength`, both stated and above zero): the sensor's diagonal is 43.27 mm over the crop factor, and 34 mm and up is full frame (medium format included), 19 mm and up APS-C (Four Thirds is 21.6), 12 mm and up a 1-inch type (15.9), anything smaller the new class `BodyClass::Compact` (a 6.2 by 4.6 mm sensor at 12 MP for the class prior: phones and small compacts; round-number assumptions, as the other classes). A file with no crop factor gets full frame, as every non-Sony file did before. The probe does not read `FocalPlaneXResolution`, so a file that has only that stays at the default; reading it is a later refinement. Measured on the public files: iPhone 6s, Pixel 3a and 4a and iPhone 12 and 16 are Compact; the DJI Mini 3 Pro and the Parrot Bebop 2 are 1-inch; Leica X2, M8 and the Pentax bodies are APS-C; the M9 and (no crop factor) the M Typ 240 and the Sigma fp are full frame.

**`NoiseProfile` seeding.** For a DNG that is not from a Sony body and has the tag, `FileNoise::from_profile` takes the mean of the pairs (one per plane, or one for all; pairs with `S` not above zero are skipped, a negative `O` is read as 0) and `prior_for` centres the prior on it: `log a` normal around `S` with sigma 0.4 (`FILE_SIGMA_LOG_A`, a little wider than the 0.25 of a public-data prior because the figure is a maker's or a converter's), `b` Gaussian around `O` with relative sigma 0.6, the class's log-uniform range when `O` is not above zero (`PriorSource::File(class)`). It needs no ISO, so a file with a profile and no ISO gets a prior where it used to get none. **Units:** the profile is taken as written, in the file's normalised signal (black to white), with no rescaling: on Pixel 4a and Sigma fp (12 bit) its `S` is within 10 to 50 percent of what the estimator fits (6.6e-5 and 3.1e-5 against 6.1e-5; 7.9e-6 against 5.3e-6), which is what the DNG specification says it should be. Some files state it in other units (iPhone 6s: `S` 5.7e-3 against a fit of 1.5e-4; Sigma fp at 10 and 8 bit: 1.9e-5 against 1.1e-6 and 1.5e-6); the data outweigh a seed that is wrong, as the table shows. A Sony photo, ARW or DNG, never uses the file's profile: it gets the prior its ARW gets (a test compares the keys and the prior's source; ISO-for-ISO equality of a converter file's prior with its ARW's is checked by gate G2's card and identity checks, which read the ISO from the maker note).

**Done when, measured** (`crates/ym-core/tests/dng_noise.rs`, release build; `testdata/dng`). The comparison is the owner's answer of 2026-12-18 (`docs/STATUS.md`, question 51): the estimate seeded by the file's `NoiseProfile` is compared with the **data-only estimate** (`NoisePrior::none()`), within the estimator's own spread, for every file. The estimator reports no standard error, so its spread is measured: the mosaic is cut into four quadrants, each is estimated alone with the default prior (the class prior of the sensor size, the file's profile removed), and the spread at a signal level is the standard deviation over the four of `ln` of the model's variance there. This overstates the scatter of the whole-image estimate (a quadrant has a quarter of the data; the whole image scatters by about half of it). The estimates are compared at normalised signals 0.02, 0.1 and 0.4 as `|ln var_file - ln var_data|`. **Met on all 21 public DNGs with a mosaic that open.** A file with no profile is seeded by the class prior of its sensor size only, so its row also shows how far that prior sits from the data. Not measurable: the two Apple LinearRaw files (three planes, no mosaic: the prior alone is used), and the files the reader does not open yet (the Leica Monochrom and the Ricoh GR IV Monochrome wait on DN-08 and DN-09; the Samsung and Apple JPEG XL files wait on the JPEG XL decoder). Each cell lists the three levels.

| file | profile | file vs data only | spread | default vs data only |
|---|---|---|---|---|
| iPhone_6s_plus.dng | yes | 0.001, 0.001, 0.002 | 0.040, 0.039, 0.040 | 0.004, 0.002, 0.003 |
| hdrmerge-bayer-fp16-uncompressed.dng | no | 0.000, 0.000, 0.000 | 0.005, 0.021, 0.026 | 0.000, 0.000, 0.000 |
| hdrmerge-bayer-fp16-w-pred-deflate.dng | no | 0.000, 0.000, 0.000 | 0.004, 0.020, 0.025 | 0.000, 0.000, 0.000 |
| hdrmerge-bayer-fp24-uncompressed.dng | no | 0.001, 0.000, 0.000 | 0.006, 0.018, 0.023 | 0.001, 0.000, 0.000 |
| hdrmerge-bayer-fp24-w-pred-deflate.dng | no | 0.000, 0.000, 0.000 | 0.003, 0.019, 0.023 | 0.000, 0.000, 0.000 |
| hdrmerge-bayer-fp32-uncompressed.dng | no | 0.001, 0.000, 0.000 | 0.006, 0.018, 0.023 | 0.001, 0.000, 0.000 |
| hdrmerge-bayer-fp32-w-pred-deflate.dng | no | 0.000, 0.000, 0.000 | 0.004, 0.019, 0.024 | 0.000, 0.000, 0.000 |
| DJI_Mini-3-Pro_small.dng | yes | 0.001, 0.000, 0.001 | 0.257, 0.339, 0.357 | 0.305, 0.379, 0.392 |
| Pixel_3a.dng | yes | 0.000, 0.000, 0.000 | 0.034, 0.038, 0.040 | 0.000, 0.000, 0.000 |
| Pixel_4a.dng | yes | 0.015, 0.022, 0.024 | 0.308, 0.334, 0.339 | 0.003, 0.005, 0.005 |
| Leica_M8_8bit_uncompressed_3x2.dng | no | 0.000, 0.000, 0.000 | 0.490, 0.725, 0.782 | 0.000, 0.000, 0.000 |
| Leica_M9_8bit_compressed.dng | no | 0.000, 0.000, 0.000 | 0.013, 0.029, 0.035 | 0.000, 0.000, 0.000 |
| Leica_M_Typ_240_16bit_compressed_3x2.dng | no | 0.005, 0.001, 0.001 | 0.270, 0.276, 0.277 | 0.005, 0.001, 0.001 |
| Leica_X2_12bit_3x2.dng | no | 0.022, 0.001, 0.003 | 0.072, 0.076, 0.078 | 0.022, 0.001, 0.003 |
| Parrot_Bebop 2_16bit_4x3.dng | no | 0.000, 0.000, 0.000 | 0.032, 0.031, 0.039 | 0.000, 0.000, 0.000 |
| PENTAX K-5_RAW_ISO_160.DNG | no | 0.003, 0.008, 0.010 | 0.014, 0.013, 0.013 | 0.003, 0.008, 0.010 |
| PENTAX K-x_RAW_ISO_2000.DNG | no | 0.000, 0.001, 0.002 | 0.045, 0.035, 0.052 | 0.000, 0.001, 0.002 |
| Pentax_K7_dng.DNG | no | 0.001, 0.031, 0.041 | 0.091, 0.077, 0.073 | 0.001, 0.031, 0.041 |
| SIGMA_FP_651_20240229_000001_2k_12bit.DNG | yes | 0.052, 0.070, 0.075 | 0.096, 0.108, 0.111 | 0.055, 0.075, 0.079 |
| SIGMA_FP_652_20240229_000001_2k_10bit.DNG | yes | 0.007, 0.128, 0.509 | 0.091, 0.407, 0.767 | 0.005, 0.111, 0.451 |
| SIGMA_FP_653_20240229_000001_2k_8bit.DNG | yes | 0.007, 0.183, 0.681 | 0.081, 0.462, 0.817 | 0.004, 0.161, 0.611 |

On the DJI Mini 3 Pro the class prior (a 1-inch full-well guess) sits 0.31 to 0.39 from the data: a known limit of the class prior for a non-Sony file without a `NoiseProfile`; the file's profile removes it.

**Camera cards.** The cards are `ym_core::dng_route::copy_of` (DN-07's) with these lines added, built by one function (`matrix_note`) in this order: the first line ("{Make} {Model}. Colours come from the matrices in the file."), then only those that apply: the own-export line (§10.2), "The converter demosaiced this photo." for a Sony photo on the matrix route (§3, §4.3), "Apple has already processed this photo; colour and noise follow its settings." for an Apple LinearRaw (§7.9; `is_proraw`), "This sensor has four colour channels." (mine: §5.11 gives no sentence), then "Before shows a generic camera rendering.", "No white balance in this file." and the unusual-light line. A monochrome file's first line is "{name}. Black and white raw. Colour controls do not apply." (§6.5; it has no matrices, so it does not say "Colours come from the matrices" and does not ask for a white balance). A Sony DNG on the Sony route has the card of its ARW (the registry's words, a stand-in's note, no matrix lines; `raw_mode` "DNG"). A file with no make shows its model, one with neither shows "DNG" (§5.8). The lens lines of §8.3 belong to DN-10, and the Quad Bayer and staggered lines to DN-09 and DN-11 (they need the binned size and the layout those tasks build). The monochrome and four-colour lines are tested on the text (`dng_route` unit tests): DN-08 and DN-09 have since built those layouts, so a file reaches a card with them (§27, §30). No wire type changed (`CameraCard` is the same struct with other text); `src/bindings.ts` is unchanged.

**`ym info`.** A DNG prints a **Route** row ("Sony (registry)", "Sony (stand-in)", "Matrix", "Own export") after Profile, and `--json` has `route` (`sony_registry`, `sony_stand_in`, `matrix`, `own_export`; the key is absent for an ARW, so no existing snapshot moved). The Profile row of a matrix-route file says "Matrices in the file" and no longer "stand-in: no profile of its own". The layout is the Image row's arrangement and the colour temperature is the Auto white row, both as for an ARW; the opcode line is DN-10's. `ym grade` and `ym looks bake --preview` say "raw file (ARW or DNG)" where they said "ARW file" (help snapshots updated). The one-line description of `ym --help` ("Develop and export Sony ARW photos ...") is left as it is: it is the product sentence's relative (owner, answer 6).

**Missing exposure data.** A field that is 0 or not a finite positive number is absent, never "f/0" or "0 mm": `ym info` (the Exposure row and the JSON, where `aperture`, `shutter_s` and `focal_length_mm` are `null` and a zero `iso` is `null`), the photo's camera line (`cameraLine` in `src/state/photo.ts`, new `exposureParts`) and the Light tab's histogram caption (`LightHistogram`, which showed "ISO 0 · f/0" and an empty shutter). The core already sends 0 for an absent field (`PhotoSummary`), so the wire is unchanged. Exposure time and ISO of 0 get the same treatment (an ISO 0 and a shutter 0 were shown as "ISO 0" and as an empty slot between dots). The ARW reader keeps `Some(0.0)` for a 0/10 aperture (diffraction already treats it as off); the DNG reader already drops non-positive values.

**G11.** Not run: `data/models/jdd/` does not exist and `docs/07` says the network has no trained weights (it needs GPU time and PixelShift200, M2-H4). It is reported when weights exist.

**Tests.** `crates/ym-noise/src/priors.rs` (qualified keys, no Sony lookup for another maker, crop-factor classes, the profile seed, Sony untouched); `crates/ym-core/tests/dng_noise.rs` (the measurement above; keys and seeds on synthetic files); `crates/ym-core/tests/dng_cards.rs` and `dng_route` unit tests (the cards); `crates/ym-cli/tests/info.rs` (the zero aperture and focal length, the route rows); `src/state/photo.test.ts` and `src/screens/tools/LightTab.test.tsx`.

## 30. As built: DN-09, method G (2026-12-18, branch `dn-09-demosaic`)

The generic demosaic for every mosaic that is not Bayer, on the CPU reference path and on the device. **Bayer files and ARWs take exactly the code they took before**: no existing golden hash moved and `PIPELINE_VERSION` did not move.

- **Where it lives.** `ym_gpu::cpu::cfa_demosaic` (the reference: `Prior`, `opponent_responses`, `FilterBank::synthesize`, `FilterBank::bilinear`, `fold_index`, `cfa_demosaic`, and `eval` with the five test patterns), `crates/ym-gpu/src/shaders/cfa_demosaic.wgsl` with `kernels::cfa_demosaic` (`KernelId::CfaDemosaic`, 113 kernels now), `ym_color::dng_matrix::MatrixRoute::three_plane`, and `ym_core::pipeline::raw` (`generic_demosaic`, `generic_demosaic_device`, `mosaic_rgb`).
- **The prior.** The components of the colour are the luminance `L = Y` and two chrominances `C1 = X / Xw - Y`, `C2 = Z / Zw - Y` (white D65, `PRIOR_WHITE`). Each has the spatial covariance `s_c^2 (exp(-d / len_c) + dc)`, `s_L = 1`, `s_C = chroma_ratio`; a white-noise ridge `noise * mean variance` goes on the diagonal. The large `dc` (1e3) makes a flat colour pass exactly (tested: every pattern reproduces a constant colour to 2e-3). `Prior::FITTED` = `{ chroma_ratio 0.2169, luma_len 40, chroma_len 40, noise 1e-4, dc 1e3 }`; the fit is `training/cfa_prior/fit.py` (note in `training/cfa_prior/README.md`).
- **The fit and its data.** Nelder-Mead on the logs of the three free numbers, maximising the mean PSNR of the five patterns (Bayer, X-Trans, Quad Bayer at full resolution, RGBE, CYGM) on full-colour crops of public Sony raw files: 41 crops of 192 by 192 from seven ARWs (the CC0 samples and the DN converter's ARWs: ILCE-7C, a7S, a230, a6000, a1, a7 III, RX100 VII), each pixel a 4 by 4 raw bin (`CROP_BIN=2` of `cfa_prior_crops`, white balanced, linear light), the sensor noise thereby down 4 times. A first fit on 2 by 2 bins (noisy truth) chose a smooth prior (`chroma_len` 1292) that lost 2.5 dB on Kodak: **a prior fitted on noisy ground truth is a smoothing prior**, and G13 is noise-free. The fit on the 4 by 4 bins finds a broad flat optimum (held out 42.15 dB at the start `0.3, 6, 10`, 42.16 dB at the result; the score changes by 0.01 dB across a long valley) and the search is bounded at 1 for the ratio and 40 photosites for the lengths so that it cannot drift along the valley without end. **The result is therefore almost the start**, and the margin of G13 does not depend on it: every pattern gains the same within 0.1 dB over the start. Kodak and McMaster are not in the fit. PixelShift200 was not used (no fetch script exists in the repository for it and the sets above were at hand).
- **The window** is 11 by 11 (`DEFAULT_RADIUS` 5) for every pattern; 13 by 13 measured the same (every pattern within 0.1 dB on both sets) and costs a fifth more. The synthesis accepts 1 to 6.
- **Synthesis** (`FilterBank::synthesize`, `f64`): per phase one Cholesky (fixed order, forward and back substitution for three right-hand sides) of the covariance of the window's photosites, `n = (2R + 1)^2` at most 169, with the planes' responses from the file's matrices; the three outputs are `P u` for a 3 by 4 projection `P`. A system that is not positive definite is an error ("filter synthesis"), not a guess. The table is `[phase][out][tap]` in `f32`, built once per file open (`FrameData::new`: 36 Cholesky solves for X-Trans, milliseconds).
- **Four planes and one plane reach the pipeline as three** (`MatrixRoute::three_plane`, `PipelineRoute`). The chain carries three planes, so the file's `N` planes are collapsed by a fixed projection `P = M_rec709 * C2X(T_ref)` (the three planes the file's matrices see best at the reference temperature: the as-shot CCT, else D50), the demosaic outputs `v = P u`, and each calibration entry becomes `cm_v = P * AB * CC * CM`, the neutral `P n`; `ForwardMatrix` and `ReductionMatrix` are dropped (the route then uses the `ColorMatrix` form, section 5.3). This is exact for colours in the span of the file's matrices and a projection otherwise; a unit test shows equal XYZ for every colour the matrices make. A three-plane file keeps its own route (identity projection, bit for bit). **A monochrome file** gets a synthetic three-plane route (`ColorMatrix` = XYZ to AWG4, D65, neutral 1, 1, 1: `M_route` the identity). `ym_core::dng_route::pipeline_route_of` is that, and `auto.rs` reads it; the camera card (`camera.rs`) still reads the file's own `N`-plane route (so it says "Black and white raw" for one plane).
- **Tiles.** Cores start on multiples of the repeat (`PhaseMap::aligned_tile`) and are 1024 photosites rounded up to the repeat; the buffer is the core grown by `FilterBank::halo()` = radius + the larger side of the repeat, clamped to the frame, and started and ended on the repeat. A window that leaves the frame is folded back with `fold_index`: a mirror that then moves to the nearest index with the same phase (`i mod period`), so that the tap reads the colour its filter was made for; for a frame narrower than two repeats it is the plain mirror. The same function runs in WGSL. **Tile equals frame bit for bit** on the CPU at seven tile positions for each of the five patterns, and exactly on the device.
- **Parity (the demosaic part of G16).** `crates/ym-gpu/tests/gpu_cfa_demosaic.rs`: the device (`f32`, taps in row-major order) against the CPU reference (`f64` accumulation), bound **2e-5 absolute** on a unit-range tile, on all five patterns, on the three device types of the test (`F32`, `F16Packed`, `F16Native` storage of the pool; the kernel reads and writes `f32` buffers, so they are one result). Measured worst difference per pattern on lavapipe: Bayer 6.6e-7, X-Trans 7.2e-7, Quad Bayer 8.3e-7, RGBE 5.4e-7, CYGM 5.4e-7. The device renders of the three files of `cfa_layouts.rs` agree with the host renders within 8.4e-7 of the colour pass's output.
- **In the pipeline.** A `Beyond::Mosaic` frame now carries its `FilterBank` (`Beyond::Mosaic { map, levels, bank }`). It takes the **reduced path's stages** from a full-resolution colour image (`RawPlan::reduced` is true for it; the lens tags are zero as for a camera-processed file): R1 runs per tile on the host (`phases::normalize_phases_tile`, which floors at `NEGATIVE_FLOOR`), method G runs per tile on the device (`GpuRoute::run_job`, one job: the tap table is uploaded once, then per tile the upload, the dispatch and the readback; `GpuStages::RAW_FRONT`) or, when there is no device or it fails (`group_gpu_failed`: a note, and the strict policy fails the request), on the CPU reference. The demosaiced image is kept once per photo (`GraphState::generic`, in the ledger, released with the groups); `mosaic_rgb` then bins it `k` by `k` (negatives floored), applies the gains `g0` and runs the tail of `reduced_rgb` (noise sigma, light denoise, and at full resolution the chroma filter, detail injection and capture sharpening, now `reduced_tail`). The colour pass, the sampler, the sharpening and the encode are the device stages every photo uses. R5 (highlight reconstruction) and R5b do not run for these mosaics; the clip mask is not used; R3 (vignetting) is not applied; the CA stays in R9 as section 6.4 said. `require_known_layout` is `Ok` for a mosaic and `NotYet` for `Beyond::Planes` (LinearRaw of four planes); the sigma plane and the 2 by 2 full chain call `require_two_by_two`, which is `NotYet` for any beyond frame.
- **What opens now** (`dng_route::check`): every mosaic, monochrome files, and LinearRaw of one, two (not built: the reader refuses it) or three planes. **Still `NotYet`: LinearRaw with four planes** (`Beyond::Planes`): it has no demosaic to run and `DngInfo.layout` is `Linear` there; the collapse of `three_plane` would carry it, the pixel plumbing is not built. `crates/ym-core/tests/cfa_layouts.rs` opens synthetic X-Trans, RGBE, CYGM and monochrome DNGs through `Session` (`Media`), renders them in full on the CPU and on the device (strict policy, `fell_back_to_cpu` false, `device_groups` 1), and keeps the refusal of four-plane LinearRaw; `crates/ym-cli/tests/render.rs` renders a synthetic Quad Bayer file with `--cfa-full` (96 by 64 out; without the flag the file is binned).
- **G13** (`cargo run -p ym-gpu --release --example cfa_gate`; Kodak 24 and McMaster 18 mosaicked to each pattern, noise free, PSNR with a border of 10 pixels, values as stored, the convention of `tests/cpu_demosaic.rs`; `CFA_LINEAR=1` linearises them). Mean PSNR in dB:

| pattern | Kodak G | Kodak bilinear | gap | McMaster G | McMaster bilinear | gap | all 42: G | bilinear | gap |
|---|---|---|---|---|---|---|---|---|---|
| Bayer | 37.19 | 29.82 | +7.37 | 33.03 | 32.31 | +0.71 | 35.41 | 30.89 | **+4.52** |
| X-Trans | 36.57 | 29.15 | +7.42 | 32.77 | 31.41 | +1.36 | 34.94 | 30.12 | **+4.82** |
| Quad Bayer (full) | 32.68 | 26.48 | +6.20 | 30.70 | 27.69 | +3.01 | 31.83 | 27.00 | **+4.83** |
| RGBE | 36.92 | 28.82 | +8.10 | 33.05 | 31.36 | +1.69 | 35.26 | 29.91 | **+5.35** |
| CYGM | 36.51 | 27.67 | +8.84 | 32.65 | 30.05 | +2.60 | 34.86 | 28.69 | **+6.17** |

  On Bayer the adaptive ratio demosaic gets 36.09 (Kodak) and 33.17 (McMaster): **method G is 1.10 dB above it on Kodak, 0.14 dB below it on McMaster, 0.57 dB above over the 42 images** (34.84 against 35.41). In linear light (`CFA_LINEAR=1`) the pooled gaps are about 0.2 dB smaller than above (Kodak: Bayer +4.97, X-Trans +5.26, Quad +4.98, RGBE +5.79, CYGM +6.76; McMaster +0.73, +1.40, +2.93, +1.65, +2.47). **Reading of the gate.** G13 asks for 3 dB over bilinear "on Kodak and McMaster" on X-Trans, RGBE, CYGM and Quad Bayer (Bayer is compared with the adaptive ratio demosaic and only reported), and **the owner decided on 2026-12-18 (question 53, "52 go with recommendation", option (a)) that it is read over the 42 images together**; on that reading every pattern passes by at least 1.5 dB. The per-set numbers stay reported. **McMaster alone is below 3 dB on X-Trans, RGBE and CYGM (Quad Bayer reaches +3.01), and no demosaic gets there**: on McMaster Bayer the adaptive ratio demosaic itself is only 0.86 dB above bilinear (33.17 against 32.31), because McMaster's colours are saturated and its texture is low, and bilinear does well there. This is stated and not hidden. A per-set reading would miss on McMaster and make §6.4's adaptive three-table version the next step; the owner chose the pooled reading, so it was not built, and the method is already above the adaptive ratio demosaic on Bayer.
- **Golden entries** (`tools/golden`): `golden synth` also writes `testdata/synthetic/dng/{xtrans,cygm}__synthetic-scene.dng` (`tools/golden/src/dng_layouts.rs`: a smooth colour scene mosaicked to the pattern, written with `DngBuilder`, deterministic, no Python), and `training/synth/recipes.py` lists two entries, `synthetic/dng-layout__xtrans` and `synthetic/dng-layout__cygm` (tier and set `dng-layout`, no sidecar; their own set, so the default set stays the 61 ARW files, and CI checks them with `golden check --set dng-layout --require-all` in the `golden` job); `expected.json` has their hashes. No other hash changed. Quad Bayer at full resolution is not a golden entry because a golden render does not pass `--cfa-full`; the `ym-cli` test above covers it.
- **Public monochrome files.** The Leica M Typ 246 Monochrom (12 bit) and the Ricoh GR IV Monochrome (`testdata/dng`, `tools/fetch/dng-samples.sh`) now open and render through `ym render` on the CPU path (about 30 s each at full size): grey pictures (the Ricoh's red, green and blue differ by at most 1 code of 255), plausible tone, no colour cast, no refusal.
- **Decisions the spec did not settle.** (1) The prior's white is D65 and the responses are taken at the reference CCT, whatever the file's light. (2) A file with a mosaic and no colour description is refused with "This photo's mosaic has no colour description." at `FrameData::new`. (3) The demosaiced image is kept at full resolution per photo (12 bytes a pixel: 600 MB at 50 MP) and the group is made from it, so a fit view of a large X-Trans file holds both; the ledger counts the first and the group cache the second. A later task may demosaic at a reduced scale by binning the mosaic first. (4) R3, R5 and R5b are not run for these mosaics. (5) The device error path is the one of a reduced group: one failed job ends the route for the photo and the CPU makes the image.
- **Left open.** LinearRaw with four planes (above). Fitting on PixelShift200 and on more bodies (the plateau of the fit says it matters little). The adaptive three-table version, if the owner wants G13 per set. The noise of a demosaiced mosaic is not modelled (the sigma is the one of a camera-processed file); DN-12.

## 31. As built: DN-11, staggered layouts and `DefaultScale` (2026-12-19, branch `dn-11-staggered`)

`CFALayout` 2 to 9 and `DefaultScale` are applied in R9's resample, on the CPU and on the device, for every DNG (Bayer, other mosaics, monochrome, LinearRaw). **A file with a rectangular layout and a `DefaultScale` of 1 (every ARW and every file before this task) takes the code it took before, bit for bit: no golden hash moved and `PIPELINE_VERSION` did not move.** No refusal had to be removed: a staggered file already reached method G as a rectangular array and `DefaultScale` was read and ignored; the only `NotYet`s left are the ones of section 30 (four-plane LinearRaw) and `SubTileBlockSize`.

- **The layout reading (section 21).** The stored array is read as stored; the layout says where each photosite sat. Rows and columns are counted from the `ActiveArea` corner, as the CFA pattern is, so "even" in the specification's one-based words is the zero-based odd. The frame's first row and column may sit on either parity (an odd `ActiveArea` or `DefaultCropOrigin`): the parity is `(corner - ActiveArea) & 1`, and a tile's origin is added to it. Layouts 2 and 3 move the odd columns down or up by half a row; 4 and 5 move the odd rows right or left by half a column. Layouts 6 to 9 are read literally and separably: the row parity moves the photosite in y and the column parity moves it in x, by half a pixel each (6 is rows up, columns left; 7 rows up, columns right; 8 rows down, columns left; 9 rows down, columns right).
- **`DefaultScale`** is the pair of the file, horizontal then vertical, found as a ratio `num / den` by continued fractions (`num` at most 2^15, `den` at most 2^13: the builder writes denominators of 65536, so 0.7071 is held as the nearest such ratio). The output is `round(crop * scale)` pixels in each direction, in integer arithmetic (`Ratio::extent`). `BestQualityScale` is not read (section 6.4: the photo is rendered at one quality).
- **The order of the coordinate maps** (one function, `LensGeometry::output_positions`, used by the CPU resample, the fit view, the crop tool's point maps and `pick_point_at`; the kernels reproduce it in the same order): (1) output pixel centre `x + 1/2` in the scaled picture to the stored position `crop + (x + 1/2) / scale`, exact in integers; (2) the lens maps in stored-pixel units, unchanged (the warp opcode, Sony's distortion table, the CA placements; `DefaultCropOrigin` is already in stored units, as the specification says); (3) for a binned frame (the fit view, k above 1), minus the mean stagger offset (below); (4) the sample, Catmull-Rom with each tap weighted by its photosite's physical position. The scale is therefore applied in the same single resample as the shift and the lens; nothing is resampled twice.
- **The sample** (`ym_gpu::cpu::grid::sample_staggered`, and `grid.wgsl` for the device): the taps of the 4 by 4 window sit at their physical positions, uneven on the shifted axis; the weights are those of the non-uniform Catmull-Rom spline (the Barry-Goldman pyramid), which on even nodes is `catmull_rom_weights` exactly. Rows are interpolated first when the row parity moves x only (layouts 4 and 5, and 6 to 9 whose column shift is separable), columns first when the column parity moves y (2 and 3). The base pixel and the fraction are formed from exact integers on the device (`n = (2a + 1) den - num`), so a tile and the whole frame get the same bits.
- **The fit view (k above 1)** averages `k` by `k` photosites, so the half-pixel stagger becomes a uniform offset: the mean shift (`PixelGrid::mean_shift`, half of the sum of the row and column offsets over `k`) is subtracted from the source position and the sample is the ordinary uniform one. The scale stays a ratio. `plan.lens_at(k)` serves it, so the fit view, the 100 percent view, the tiles and the export have one geometry; `RawPlan::new` sets the output size, and `meta_image_size` (the session's width and height, the export estimate) and `ym info` read the same function.
- **Where it shows.** `ym info` adds an "Output size" row and `dimensions.output` in `--json` only for a file whose grid is not trivial (an ARW's output is unchanged). The auto crop, the orientation, the crop tool and the Object Removal heal coordinates work in the output picture, so they see the scaled size (the crop tool's points go through `output_point`); the auto crop skips its distortion measurement for a grid that is not a lens.
- **Tests (done when).** `crates/ym-core/tests/dng_staggered.rs` is the independent implementation: a smooth analytic scene (wavelengths 70 and 90 px) is written at each photosite's physical position scaled by `DefaultScale` into one-plane mosaics (no demosaic, so the geometry is alone), and the render is compared with the scene itself, not with our own sampler. All of layouts 2 to 9 with their usual scales, with an odd `ActiveArea` and an odd `DefaultCropOrigin`, a scale alone on a rectangular layout, `1 / sqrt 2` scales, LinearRaw, and the fit view at k = 2. **With the shift: worst 2.55e-5 and mean 5.4e-6 of white over layouts 2 to 9 (bound 6e-4); with the shift taken out of the geometry (the test replaces the plan's grid by the same grid without the stagger) the smallest worst is 9.2e-3 and the largest 1.85e-2 (the test requires at least 4e-3), mean 2.8e-3 to 3.4e-3.** A scale alone (a rectangular layout, nothing to shift) is 1.5e-5 either way. Fit view at k = 2: 6.0e-4 (layout 1), 8.4e-4 (2), 1.2e-3 (4), 8.9e-5 (6), bound 2.5e-3. A coloured RGGB mosaic goes through method G, which does not know the stagger, so its own error (2.0e-2 worst on layout 2) hides the shift (2.5e-2 without it): that test only bounds the chain at 3e-2 and prints both. `crates/ym-gpu/tests/gpu_grid.rs`: the grid kernels (layouts 2 to 9 at three origins with the usual scales, plain scales 3/2 by 1, 1/2 by 5/7 and 1.414, Sony's distortion with a scale, Sony's with layout 4, the warp with layouts 2 and 7, a binned frame) against the CPU **at most 3.6e-7 (bound 2e-5)**; tiles of 32, 64 and 100 px **bit-equal** to the whole output. `crates/ym-core/tests/dng_staggered_gpu.rs`: the whole chain on the device against the CPU on four files (layout 2 at 1 by 2; layout 4 at 2 by 1 rotated by orientation 6 to 480 by 1280; layout 7; layout 1 at 3/2 by 5/7 rotated by orientation 8): worst 8.3e-7 to 1.9e-4 and mean at most 2e-7 in display-linear light, the tiled render bit-equal to the one-tile render, the fit view within one code. `crates/ym-cli/tests/render.rs` and `info.rs`: a rotated staggered file with a 2 by 1 scale exports at 48 by 128 and `ym info` says the same. Existing tests unchanged: `gpu_lens`, `gpu_opcode`, `cpu_lens`, `ym-gpu` lib (447), `dng_opcodes_gpu` and the goldens.
- **Against the DNG SDK** (`dng_validate`, the test oracle of section 25; `crates/ym-core/tests/dng_staggered_sdk.rs`, skipped without the binary): the same grey scene stored at its photosites' positions (RGGB, 128 by 96) rendered to the SDK's interpolated stage. The SDK's stage 3 never applies `DefaultScale`: for layouts 2 to 5 it doubles the shifted axis whatever the scale (128 by 192 for layouts 2 and 3, 256 by 96 for 4 and 5), and layouts 1 and 6 to 9 stay at the stored size. Only the final render (`-16 -tif`) applies `DefaultScale`, and its size equals ours for layouts 1 to 9 at their usual scales, and for layout 2 at 1 by 1, layout 6 at 2 by 2 and layout 9 at 2 by 1 (`round(stored size x scale)`). Its error against the scene is 4.9e-4 on layout 1, 7.1e-3 on layouts 2 and 3 and 5.4e-3 on layouts 4 and 5 (the unshifted reading is about 1.3e-2 on this scene); our own coloured chain on the same files is 2.0e-2 on the larger gradient of the Bayer test above. The SDK is not the reference of the geometry (its demosaic and ours differ by more than the shift on a mosaic of three colours); it confirms the sizes and the direction of the shift. **Layouts 6 to 9** (scale 1): stage 3 stored with our reading has worst error 7.0e-4 (mean 1.9e-4) on each of 6, 7, 8 and 9; stored rectangular 5.6e-3, about 8 times more (an axes swap, the other parity, rows only, columns only or negated signs are all worse: 4.4e-3 to 1.1e-2, measured once by a scratch probe). The test asserts our reading is under a third of the unshifted error. No SDK code was read or copied.
- **Decisions the spec did not settle** are in section 21. **Open:** no public file still has layouts 6 to 9; the reading is the SDK's renderer's (measured above); no public file in `testdata/dng` carries a `DefaultScale` other than 1 or a staggered layout (the set has none from Fujifilm), so no real file's size changed, and no real staggered file has been rendered; `BestQualityScale` is not used.

## 33. As built: DN-13a, the fetch set, the oracle comparison and the golden entries (2026-12-19, branch `dn-13a-fetch-oracle`)

The first half of DN-13 (§21 gate G1 and the golden entries). **Nothing in the product changed:** the work is test tooling, data tables, golden entries and docs; every existing golden hash is identical (the default set: 80 entries, 61 ARW files, all identical) and `PIPELINE_VERSION` did not move. Floating-point files, G2 to G16 and the release step are DN-13b.

### The fetch set (`tools/fetch/dng-samples.json`)

48 files, 1,366.25 MB (the budget is 1.5 GB), every one from RawDB (raw.pixls.us, `rawdb.dnglab.org`) with the licence RawDB gives the file recorded per file: **all 48 are CC0 1.0**. RawDB holds 87 DNG files in all (all CC0; the 96 CC BY-NC-SA sets have none). Each file has its SHA-256; `dng-samples.sh` verifies it and `test_dng_samples.py` (9 tests) checks the table is CC0 per file and within the budget. Twenty files were added in DN-13a:

| File | MB | Licence | What it adds |
|---|---|---|---|
| Hasselblad L2D-20c (`L2D-20c_4x3_16bit.dng`) | 43.6 | CC0 1.0 | a maker not in the set; uncompressed 16 bit; a lens opcode list 3 of 12.5 kB |
| Xiaoyi YDXJ 2 (`Xiaoyi_YDXJ2_16bit_4x3.dng`) | 12.7 | CC0 1.0 | a maker not in the set; an action camera, lossless JPEG 16 bit |
| Xiaoyi YIAC 3 (`Xiaoyi_YIAC3_16bit_4x3.dng`) | 16.5 | CC0 1.0 | lossless JPEG written with the SSSS bug (RawDB tag dng-ssss-bug) |
| DJI FC6310 (`DJI_FC6310_3x2_16bit.dng`) | 40.2 | CC0 1.0 | opcode lists 1 (an empty list) and 3; uncompressed 16 bit |
| Leica CL (`Leica_CL_14bit_uncompressed_3x2.dng`) | 44.5 | CC0 1.0 | opcode list 1 (28 bytes) and list 3; uncompressed 14 bit; no CFAPlaneColor |
| Google Pixel 2 XL (`Pixel_2_xl.dng`) | 24.5 | CC0 1.0 | uncompressed; an ActiveArea that starts 8 rows down; opcode lists 2 and 3 |
| Google Pixel 6 Pro (`Pixel_6_pro.dng`) | 11.9 | CC0 1.0 | a GBRG phase; gain maps (list 2) and a warp (list 3) |
| Google Pixel 8 Pro (`Google_Pixel 8 Pro.dng`) | 58.0 | CC0 1.0 | a phone sensor at 50 megapixels (the vendor writes it as a 2 by 2 Bayer mosaic, not Quad Bayer); gain maps and a warp |
| Apple iPhone SE (`iPhone_SE.dng`) | 11.1 | CC0 1.0 | a BGGR phase; FixVignetteRadial in list 3 |
| Pentax K10D (`PENTAX K10D_RAW_ISO_100.DNG`) | 16.9 | CC0 1.0 | uncompressed 12 bit |
| Pentax K-3 (`PENTAX K-3_RAW_ISO_100.DNG`) | 31.6 | CC0 1.0 | lossless JPEG 14 bit; an ActiveArea with margins on every side |
| Pentax KP (`PENTAX KP_RAW_ISO_400.DNG`) | 32.7 | CC0 1.0 | lossless JPEG 14 bit; an ActiveArea 28 rows and 54 columns in |
| Pentax K-S1 (`PENTAX K-S1_RAW_ISO_200.DNG`) | 20.5 | CC0 1.0 | lossless JPEG 12 bit |
| Pentax 645D (`PENTAX 645D_RAW_ISO_200.DNG`) | 64.3 | CC0 1.0 | a medium-format sensor, 40 megapixels |
| Canon EOS 5D Mark III (`compress.dng`) | 1.5 | CC0 1.0 | Magic Lantern; lossless JPEG 14 bit; 1920 by 818 |
| Canon EOS 5D Mark III (`M24-1221_000202.dng`) | 1.8 | CC0 1.0 | Magic Lantern; 16 bit; 1920 by 1080 |
| Sigma SIGMA fp (`SIGMA_FP_650_20240229_000001_4k_8bit.DNG`) | 8.4 | CC0 1.0 | a 256-entry LinearizationTable (8 bit) |
| Sigma SIGMA fp (`SIGMA_FP_6k_14bit.DNG`) | 34.7 | CC0 1.0 | lossless JPEG 14 bit; a gain map (list 2) and a warp (list 3) |
| Samsung Galaxy S25 (`Samsung_Galaxy_S25.dng`) | 141.4 | CC0 1.0 | LinearRaw, 3 planes, lossless JPEG 12 bit, 8160 by 6120; a gain map (list 2) |
| Parrot Anafi (`Parrot_Anafi_16bit_4x3.dng`) | 43.0 | CC0 1.0 | uncompressed 16 bit; a 51 kB opcode list 2 |

The 28 earlier files (DN-03 to DN-12) are the Apple, DJI, Google, Leica, Parrot, Pentax, Ricoh, Samsung and Sigma files named in §22 to §30, plus six floating-point files of the hdrmerge set.

**What RawDB does not have, found by walking the IFDs of all 87 DNGs** (a stdlib TIFF reader, ranged reads): no X-Trans DNG, no Quad Bayer DNG (the Pixel 8 Pro and DJI Mini 3 Pro full-resolution files are vendor-remosaiced 2 by 2 Bayer), no four-colour CFA (every CFA DNG has `CFARepeatPatternDim` 2 by 2 and plane colours 0, 1, 2), no `CFALayout` other than 1, and no DNG from Sony. Samsung S24 and S25 are three-plane LinearRaw. These are covered by the synthetic builder (below). What it does have and the set now carries: `LinearizationTable` (iPhone 12 Pro 4096 entries, iPhone 16 Pro Max 1024, Leica M8 and M9, Sigma fp 8-bit, 256 each), opcode list 1 (Leica CL, DJI FC6310), list 2 (Pixels, Samsung, Parrot, Sigma 6k) and list 3 (iPhones, DJI, Sigma, Hasselblad), a new maker each (Hasselblad, Xiaoyi), a GBRG file (Pixel 6 Pro), a BGGR file (iPhone SE), an `ActiveArea` offset (Pixel 2 XL), and a three-plane lossless JPEG LinearRaw (Samsung S25).

### G1 against LibRaw and rawler, every public integer file

`tools/oracle/dng_compare.py` (LibRaw through rawpy) and `cargo run -p oracle --release --example dng_rawler` (rawler 0.8; `tools/oracle` is excluded from the workspace and a dependency of no shipped crate) read every file. Both skip the six floating-point files (DN-13b). The gate on the visible crop (`DefaultCrop`): **0 differences from LibRaw on every file both read: 39 files, 0 differences inside the crop**; **0 differences from rawler on 31 of the 34 files without a `LinearizationTable` that both read**; the other three are the Leica CL (905 differences, all outside the crop, below), the Samsung S25 and the Xiaoyi YIAC 3 (rawler's faults, below). On the six table files the gate is rawler's value between the entry before and the entry after ours (the owner, 2026-12-19: "Recommended option"): **0 samples outside on all six**, with the iPhone 12 Pro's 2 samples that rawler wraps from 65535 to a small value reported apart (rawler's overflow); LibRaw, which applies tables without dither, has 0 differences on all six. rawler's 40 files include the six table files. The numbers (the "values compared" of LibRaw count samples and the metadata items of `dng_compare.py`; rawler's are samples):

| File | LibRaw: samples, differences | rawler: samples, differences (table files: outside the owner's wording / outside both neighbours) |
|---|---|---|
| `Apple_iPhone16_pro_max_ljpeg_by_procam.dng` | 36578311, 0 | 36578304; 18175597 / 0 (table 1024) |
| `iPhone_12_pro.dng` | 36578311, 0 | 36578304; 18083855 / 0 (table 4096) |
| `iPhone_6s_plus.dng` | 24385546, 0 | 12192768, 0 |
| `DJI_Mini-3-Pro_small.dng` | 18289162, 0 | 9144576, 0 |
| `Pixel_3a.dng` | 24385546, 0 | 12192768, 0 |
| `Pixel_4a.dng` | 24385546, 0 | 12192768, 0 |
| `Leica_M8_8bit_uncompressed_3x2.dng` | 20681930, 0 | 10340960; 5127119 / 0 (table 256) |
| `Leica_M9_8bit_compressed.dng` | 36219914, 0 | 18109952; 8997175 / 0 (table 256) |
| `Leica_M_Typ_240_16bit_compressed_3x2.dng` | 47872010, 0 | 23936000, 0 |
| `Leica_M_Typ_246_Monochrom_12bit_3x2.dng` | 23936007, 0 | 23936000, 0 |
| `Leica_X2_12bit_3x2.dng` | 32353546, 0 | 16176768, 0 |
| `Parrot_Bebop 2_16bit_4x3.dng` | 27197450, 0 | 13598720, 0 |
| `PENTAX K-5_RAW_ISO_160.DNG` | 32787466, 0 | 16393728, 0 |
| `PENTAX K-x_RAW_ISO_2000.DNG` | 24963082, 0 | 12481536, 0 |
| `Pentax_K7_dng.DNG` | 29704202, 0 | 14852096, 0 |
| `GR IV Monochrome.DNG` | 26628103, 0 | 26628096, 0 |
| `SIGMA_FP_651_20240229_000001_2k_12bit.DNG` | 4220490, 0 | 2110240, 0 |
| `SIGMA_FP_652_20240229_000001_2k_10bit.DNG` | 4220490, 0 | 2110240, 0 |
| `SIGMA_FP_653_20240229_000001_2k_8bit.DNG` | 4220490, 0 | 2110240; 934460 / 0 (table 256) |
| `Apple_iPhone15_pro_jpegxl_linear_no_opcodes.dng` | not compared: our reader refused it, and LibRaw cannot decode it either (LibRawOutOfOrderCallError) | not compared: ours refused it: This DNG uses a compression Yellowmoon can't read. |
| `hdrmerge-bayer-fp16-uncompressed.dng` | not compared: floating-point samples (compared in DN-13b against an exact reader) | not compared: floating-point samples (DN-13b) |
| `hdrmerge-bayer-fp16-w-pred-deflate.dng` | not compared: floating-point samples (compared in DN-13b against an exact reader) | not compared: floating-point samples (DN-13b) |
| `hdrmerge-bayer-fp24-uncompressed.dng` | not compared: floating-point samples (compared in DN-13b against an exact reader) | not compared: floating-point samples (DN-13b) |
| `hdrmerge-bayer-fp24-w-pred-deflate.dng` | not compared: floating-point samples (compared in DN-13b against an exact reader) | not compared: floating-point samples (DN-13b) |
| `hdrmerge-bayer-fp32-uncompressed.dng` | not compared: floating-point samples (compared in DN-13b against an exact reader) | not compared: floating-point samples (DN-13b) |
| `hdrmerge-bayer-fp32-w-pred-deflate.dng` | not compared: floating-point samples (compared in DN-13b against an exact reader) | not compared: floating-point samples (DN-13b) |
| `Samsung_Galaxy_S24_12_MB_T_16bit_jpegxl.dng` | not compared: LibRaw cannot decode it (LibRawOutOfOrderCallError) | 36000000, 0 |
| `Samsung_Galaxy_S24_24_MB_UW_16bit_jpegxl.dng` | not compared: LibRaw cannot decode it (LibRawOutOfOrderCallError) | 36000000, 0 |
| `L2D-20c_4x3_16bit.dng` | 42534922, 0 | rawler cannot read it ("unpack_16le(): buffer too short (41775360 < 41782272)") |
| `Xiaoyi_YDXJ2_16bit_4x3.dng` | 24000010, 0 | 12000000, 0 |
| `Xiaoyi_YIAC3_16bit_4x3.dng` | 24000010, 0 | 12000000, 907042 (rawler's fault: LibRaw equals ours) |
| `DJI_FC6310_3x2_16bit.dng` | 39923722, 0 | 19961856, 0 |
| `Leica_CL_14bit_uncompressed_3x2.dng` | 49155850, 0 (905 differences outside the visible crop) | 24577920, 905 |
| `Pixel_2_xl.dng` | 24450058, 0 | 12225024, 0 |
| `Pixel_6_pro.dng` | 25067530, 0 | 12533760, 0 |
| `Google_Pixel 8 Pro.dng` | 100270090, 0 | 50135040, 0 |
| `iPhone_SE.dng` | 24385546, 0 | 12192768, 0 |
| `PENTAX K10D_RAW_ISO_100.DNG` | 20656138, 0 | 10328064, 0 |
| `PENTAX K-3_RAW_ISO_100.DNG` | 49029130, 0 | 24514560, 0 |
| `PENTAX KP_RAW_ISO_400.DNG` | 49629450, 0 | 24814720, 0 |
| `PENTAX K-S1_RAW_ISO_200.DNG` | 40333322, 0 | 20166656, 0 |
| `PENTAX 645D_RAW_ISO_200.DNG` | 82436106, 0 | 41218048, 0 |
| `compress.dng` | 3141130, 0 | 1570560, 0 |
| `M24-1221_000202.dng` | 4147210, 0 | 2073600, 0 |
| `SIGMA_FP_650_20240229_000001_4k_8bit.DNG` | 16735050, 0 | 8367520; 3697609 / 0 (table 256) |
| `SIGMA_FP_6k_14bit.DNG` | 49021386, 0 | 24510688, 0 |
| `Samsung_Galaxy_S25.dng` | 149817607, 0 | 149817600, 149619362 |
| `Parrot_Anafi_16bit_4x3.dng` | 42923018, 0 | 21461504, 0 |

**Files LibRaw or rawler cannot read, or that we cannot read:**

- LibRaw cannot decode the two Samsung S24 JPEG XL files and the iPhone 15 Pro lossy JPEG XL (`LibRawOutOfOrderCallError`). rawler reads the two S24 files: 36,000,000 samples each, 0 differences from ours. The iPhone 15 Pro file is lossy VarDCT, which our reader refuses by design (§23).
- **Three files LibRaw read and our reader refused when DN-13a first ran; all three are read now.** The fixes are generic rules in `crates/ym-raw/src/dng/read.rs` (codec and strip code only), each with its tests; no file or camera is named in the code.
  - `compress.dng` (Canon 5D Mark III, Magic Lantern; lossless JPEG 14 bit, one strip 1920 by 818): the stream's frame is 3840 samples by 409 lines, the same 1,570,560 samples as the strip. **Rule:** a frame of any shape and any number of components that holds exactly as many samples as the chunk (`N * width * height = chunk width * rows * samples per pixel`) is read in raster order (row by row, the components of a pixel in turn) into the chunk; the earlier rules (one component per sample, column pairs and quadruples, the Sony quad) come first, so every file they read is read as before, and a count that differs is `Damaged` before anything is allocated. **What the standards say:** the layouts above are the ones this document (§7) took from the DNG specification; I found no rule for a frame of another shape, but I have no copy of the 1.7.1 text in this checkout, so that is not a quotation and not checked against it. ITU-T T.81 describes the frame as the unit of coding and leaves the meaning of its geometry to the application. The raster reading is the only one that keeps every sample next to the sample it had in the strip, and the data confirm it: LibRaw's samples equal it exactly (3,141,130 values compared, 0 differences) and so do rawler's (1,570,560 samples, 0 differences). A shape that is also a defined layout (four components, half the width and half the height) is read by that layout, as before. Tests: `a_frame_of_another_shape_with_the_chunks_sample_count_is_read_in_raster_order` (frames of 1, 2 and 4 components of six widths, strips and tiles, 12 and 14 bits, and a three-plane LinearRaw) and `a_frame_whose_sample_count_differs_from_the_chunks_is_damaged` (one and three frame rows too many, in two shapes).
  - `L2D-20c_4x3_16bit.dng` (Hasselblad; uncompressed 16 bit): `ImageWidth` is 5376, `ImageLength` 3956, one strip of 3956 rows; `StripByteCounts` is 41,775,360 = 5280 (the `ActiveArea` width) by 3956 by 2, but the strip starts at 1,036,288 and the file ends exactly 42,534,912 = 5376 by 3956 by 2 bytes later. The file's own tags disagree (`ImageWidth` against `StripByteCounts`); the data length agrees with `ImageWidth`. **Rule:** the size of an uncompressed strip or tile is fixed by its geometry (TIFF 6.0: `ImageWidth` or `TileWidth`, `BitsPerSample`, `SamplesPerPixel`, the rows), so when its byte count is smaller than that and the file holds the geometry's bytes between the chunk's offset and the next chunk's offset (or the end of the file), the geometry decides and the whole chunk is read; if the bytes are not there (the file is cut short, or the next chunk starts too soon) it is `Damaged` as before, and another chunk's data is never read. Compressed chunks are untouched. LibRaw's samples equal it: 42,534,922 values compared, 0 differences. rawler cannot read the file (it stops on the same count: "buffer too short (41775360 < 41782272)"). Tests: in `g7_damaged_files_are_refused_and_a_bad_pattern_is_never_rggb` the short count with the rows present now reads and equals the expected samples, and the same count with the strip starting 10 bytes before the end of the file is `Damaged`. This replaced the earlier assertion that a short count alone is damage (that test patched only the count and was named a cut file); a real cut file stays damage.
  - **`Xiaoyi_YIAC3_16bit_4x3.dng` is read by a rule of the file's `DNGVersion` (decision in §21).** The file is `DNGVersion` 1.0.0.0, lossless JPEG 16 bit, two components, predictor 1, 256 by 256 tiles (RawDB tag `dng-ssss-bug`). Its two Huffman tables are valid under T.81 (11 symbols each, Kraft sum below 1) and lack categories 1 to 6, which the scan does not use: decoding tile 0 by T.81 with my own scratch decoder, every difference is 0 or a multiple of 64 in category 7 to 15, and the first 122 rows decode and equal LibRaw's. At row 122 the stream reaches a category 16 code. T.81 says the 16-bit difference (SSSS = 16) has **no** additional bits; this stream follows it with **16 more bits**. A T.81 decoder meets an unassigned code ("code not in the Huffman table"); our check was not stricter than T.81. Reading 16 more bits decodes the whole tile **exactly**: all 256 by 256 samples equal LibRaw's, and the stream is consumed to the last byte (756,862 of 756,864 bits, the two left are padding), which a wrong rule would not do. LibRaw's whole image is smooth (a street scene, no streaks). **Rule (the coordinator's decision):** for a DNG whose `DNGVersion` is below 1.1.0.0, SSSS 16 is followed by 16 bits; at 1.1.0.0 and above and in every ARW, T.81 stays. It is `ljpeg::Options::sixteen_extra_bits`, set by the DNG reader only (`read.rs`), so no ARW and no newer DNG changes. I take it for a convention of the earliest DNG writers, which I could not check against a specification. Tests: `category_16_has_no_extra_bits_unless_asked_to` (the decoder: a stream written as T.81 says reads with the default and not with the flag, a stream written with the 16 bits reads with the flag and not without) and `a_difference_of_category_16_follows_the_dng_version` (files at versions 1.0.0.0 and 1.0.9.9, written the early way, and at 1.1.0.0 and 1.4.0.0, written the T.81 way, one and two components, strips and tiles: each reads back exactly, and the same samples written in the other convention never read back as the right ones under that version).
- `crates/ym-raw/tests/dng_public.rs` has an empty `KNOWN_UNREAD` now (it asserts the refusal of any entry, so a later gap is listed there); all three files are compared with LibRaw like the others. Every existing golden hash (the default set 80 of 80, `dng-layout` 13 of 13, `dng-public` 9 of 9; the device 13 of 13 within the gates) and every JPEG XL SHA pin are unchanged by both rules.
- **rawler does not read `Xiaoyi_YIAC3_16bit_4x3.dng` as LibRaw and we do:** 907,042 of 12,000,000 samples differ from ours (the file needs the category 16 rule of §21), while LibRaw equals ours exactly. Listed, not counted against us.
- **rawler mis-decodes `Samsung_Galaxy_S25.dng`:** 149,619,362 of 149,817,600 samples differ (the first rows are identical, then a smooth ramp of about -15 per pixel), while LibRaw and our reader agree with each other. A single-strip, untiled three-plane lossless JPEG of 8160 by 6120; the fault is rawler's. Listed, not counted against us.
- The Leica CL has 905 samples that differ from both LibRaw and rawler, all in the masked right margin (columns 6048 and up), outside the `ActiveArea` and the crop: the file holds junk there and LibRaw writes 0. The gate counts the visible crop; `dng_compare.py` and `dng_public.rs` print the margin count apart (905 in both).

**The `LinearizationTable` files and rawler's dither (answered 2026-12-19).** rawler adds a pseudo-random offset to a sample read through a table, so its value is not ours. The first wording (2026-12-17) was "between the table's entries for our stored value and the next one"; the owner then chose the window from the entry before to the entry after ("Recommended option", 2026-12-19), which is the gate in section 15 now. The measurements behind it. Measured on the six table files, rawler's window is **centred on the entry**: about half of its samples are below ours, so against "our entry and the next" about half of every table file fails (the first count of each table file above: 18,175,597 of 36,578,304 on the iPhone 16 Pro Max, and so on). Against "the entry before to the entry after" (`tools/oracle/src/table_step.rs`; rawler's overflow of a dithered 65535 to a small value told apart) **0 samples are outside on all six files** (the iPhone 12 Pro has 2 wrapped samples, counted apart): the gate as now worded is met. The tighter windows measured for the owner, in samples outside (`dng_rawler` prints them; the same counts are in the `G1-RAWLER` lines):

| File | Midpoint window, tolerance 0 / 1 / 2 | the same, of which at the first or last table entry | the same with the last entry's missing neighbour one step above it, tolerance 0 / 1 / 2 | Half-step window, tolerance 0 / 1 / 2 |
|---|---|---|---|---|
| iPhone 16 Pro Max (1024) | 238,160 / 0 / 0 | 0 / 0 / 0 | 238,160 / 0 / 0 | 0 / 0 / 0 |
| iPhone 12 Pro (4096) | 114,714 / 0 / 0 | 0 / 0 / 0 | 114,714 / 0 / 0 | 2 / 1 / 1 (and 2 wrapped) |
| Leica M8 (256) | 416,155 / 253,027 / 244,476 | 261,661 / 253,027 / 244,476 | 154,494 / 0 / 0 | 0 / 0 / 0 |
| Leica M9 (256) | 643,210 / 357,423 / 345,361 | 369,378 / 357,423 / 345,361 | 273,832 / 0 / 0 | 0 / 0 / 0 |
| Sigma fp 650 (256) | 21,166 / 7,140 / 4,210 | 4,566 / 4,325 / 4,068 | 16,600 / 2,815 / 142 | 0 / 0 / 0 |
| Sigma fp 653 (256) | 5,647 / 1,722 / 988 | 1,062 / 1,004 / 958 | 4,585 / 718 / 30 | 0 / 0 / 0 |

The midpoint window is, for the stored code `s` whose entry is `t[s]`, the interval from `(t[s-1] + t[s]) / 2` to `(t[s] + t[s+1]) / 2`. **Integer rounding stated:** the lower end is rounded up and the upper end down (the integers inside the real interval, tolerance 0); a tolerance of `k` widens each end by `k` codes, so tolerance 1 is the interval with its ends rounded outward. A value that occurs at several codes (a flat table) takes the widest of its windows. The ends of the table use `t[s]` itself for the missing neighbour, as asked. **Result: the midpoint window is not met at tolerance 2 as specified.** Two things break it. (1) At the first and last entries of the Leica tables rawler reaches about a whole step beyond the entry, not half a step (244,476 samples of the M8 are still outside at tolerance 2, all at the ends); if the last entry's missing neighbour is taken one step above it, the iPhones and both Leicas are met at **tolerance 1** and none at 0. (2) The Sigma fp tables are not met even then: they need **tolerance 10** (the extended window; 18 without extending), because their steps change from 16 to 73 codes along the curve and rawler's spread follows the step above the entry, not each side's midpoint: at the entry 3584, whose step below is 32 and above 73, rawler goes down to 3558.

A third reading, found from that, fits every file: **the half-step window**, `[t[s] - h, t[s] + h]` with `h` the step to the next entry `t[s+1] - t[s]` halved and rounded up (the last entry takes the step below it). Its width is the step, the same as the original wording's "our entry to the next entry", centred instead of one-sided: a correction of how rawler's dither was described, not a loosening. It has **0 samples outside at tolerance 0 on five of the six files**; the iPhone 12 Pro has 3 samples in 36.6 million: the 2 wrapped to 65535 and one sample at the top of the table (ours 65529, rawler 65514, window 65526 to 65532), which is within 15 codes of the end. The tighter windows are measurements, not gates; `dng_rawler` prints them and its exit status follows the entry-before-to-entry-after gate.

### The golden entries (`tools/golden`)

`golden synth` writes twelve synthetic DNGs (`tools/golden/src/dng_layouts.rs`; `DngBuilder`, deterministic, no Python) of one smooth scene, and `training/synth/recipes.py` lists thirteen `dng-layout` entries (a manifest entry may now carry `args`, extra `ym render` arguments):

| Entry | Route | Layout |
|---|---|---|
| `xtrans`, `cygm` (unchanged hashes) | matrix | X-Trans 6 by 6, CYGM |
| `bayer-sony` | Sony (`ILCE-7RM4`, uncompressed) | Bayer |
| `bayer-matrix` | matrix | Bayer |
| `own-export` | the real writer's DNG re-opened (`UniqueCameraModel` "Yellowmoon AWG4"; kind OwnExport) | matrix route, three-plane LinearRaw |
| `quad-binned`, `quad-full` | matrix | Quad Bayer, the default binned and `--cfa-full` |
| `mono` | matrix | monochrome |
| `linear3` | matrix | three-plane LinearRaw |
| `stagger-2`, `stagger-4`, `stagger-7` | matrix | `CFALayout` 2 (shifted rows, `DefaultScale` 1 by 2), 4 (shifted columns, 2 by 1) and 7 (1 by 1) |
| `opcodes` | matrix | Bayer with opcodes in lists 1, 2 and 3 (`DeltaPerColumn`; `GainMap`, `FixVignetteRadial`; `ScalePerRow`, `FixVignetteRadial`, `WarpRectilinear` with CA) |

A new set, `dng-public` (tier and set `dng-public`), has nine entries on public CC0 files of `testdata/dng` (the Pixel 6 Pro GBRG, Leica M8 with a table, iPhone 12 Pro as three-plane LinearRaw with a table, Pentax K-5, Sigma fp 12-bit with opcode list 3, Ricoh GR IV Monochrome, Samsung S24 JPEG XL lossless, DJI Mini 3 Pro, Leica CL with opcodes). An entry whose file is absent is skipped, so CI, which does not fetch the public files, does not run the set; it runs where `tools/fetch/dng-samples.sh` has been. No float entries (DN-13b).

Results, CPU (`golden check`, release `ym`): the default set 80 of 80 identical (61 ARW files); `--set dng-layout` 13 of 13 identical; `--set dng-public` 9 of 9 identical; the 22 new pictures are all different hashes from each other. On the device (Mesa lavapipe, `--device gpu --set dng-layout`): 13 of 13 rendered on the device and within the gates, worst ΔE00 median 0.0000, p99 0.0014 (gate 0.069), max 0.0104 (gate 6.5), samples more than 8 codes off 2.25e-3 (gate 4e-2), the largest difference 87 codes (`bayer-matrix`).

### Decisions the spec did not settle

(1) The G1 gate counts the visible crop, not the masked margins (the Leica CL). (2) A float file is skipped by both oracle scripts with the reason "DN-13b", not failed. (3) A file our reader refuses and an oracle reads is a failure of G1 in `dng_compare.py` (listed, not silenced) and a known refusal in `dng_public.rs`. (4) The golden `own-export` file is made by the real exporter (`golden` now depends on `ym-export`), so a writer change shows in the hash. (5) The public golden entries use named files, not a manifest of everything in `testdata/dng`, so the set is stable when the fetch table grows. (6) A lossless JPEG frame of another shape with the chunk's sample count is read in raster order (a generic rule, above), and an uncompressed chunk whose `StripByteCounts` is below its geometry is read by its geometry when the file holds the bytes before the next chunk. (7) The Xiaoyi file's SSSS 16 convention is read for `DNGVersion` below 1.1.0.0 (§21).

### Left for DN-13b

G1 for the six floating-point files against the exact reader and, for the Deflate fp24 file, against the DNG SDK's stage-1 image; the per-file float bound against LibRaw; golden entries for float files; the G1 to G16 report; and the `PIPELINE_VERSION` step, asked of the owner with the release number.
