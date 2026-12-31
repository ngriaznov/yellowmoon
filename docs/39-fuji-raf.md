# 39 · Fujifilm RAF input

Status: **decided by the owner 2026-12-24**; built (RF-01 to RF-08, pipeline 0.22.0), not yet released. Gate results in section 6: **RF-G5 fails**, and the three profiles miss the sensor-map gate. The owner's answers to the four questions of `research/fuji-raf-2026-12-24.md`: fix the X-Trans faults now as 0.3.1 ("1 - yes"; tasks DN-16 to DN-18 of `docs/15`), RAF comes into scope with our own colour profiles for Fujifilm ("2 - yes"), the decoder is our own ("3 - own"), Fujifilm DNGs use the same profiles ("4 - yes"). Tasks: milestone RF of `docs/15`. The measurements behind this spec are in the research note.

## 1. What and why

Yellowmoon opens `.raf` files of Fujifilm's X and GFX cameras, next to `.arw` and `.dng`. A RAF is rendered the way an ARW is: through spectral sensor curves and a sensor map, not through colour matrices, because X and GFX files carry none. Three bodies have published curves (X-T3, X-T4, GFX 100; rawtoaces-data, Apache-2.0). Every other body borrows one of them and the photo says so.

**In scope:** every X and GFX body since 2012 (X-Pro, X-T, X-E, X-H, X-S, X-M, X-A, X100 and later, X70, XF10, X10/X20/X30, XQ, XF1, X-S1, GFX), X-Trans and Bayer, 12, 14 and 16 bits; uncompressed, lossless compressed and lossy compressed. **Refused:** FinePix, EXR and Super CCD bodies and the GX680 back. `docs/00` and the V1 data rule of `AGENTS.md` are amended; the rule's substance (published measurements only, none of our own) is unchanged.

## 2. The reader (`ym_raw::raf`)

Everything here is our own reading of public CC0 files (`research/nikon-fuji-raw/fuji_raf_xtrans.md` sections 1 and 6; the survey of 121 files in the 2026-12-24 note). Copyleft decoders are not a source for code (`AGENTS.md` hard rule 1).

- **Header, big-endian.** Bytes 0 to 15 `FUJIFILMCCD-RAW `; the model is NUL-padded ASCII at byte 28 (32 bytes); at byte 84 six `u32`: offset and length of the JPEG, of the tag block and of the CFA block; at byte 108 the compression mode (0 uncompressed, 2 lossless, 3 lossy). The mode is read from here, never guessed from the pixel data.
- **Tag block, big-endian.** A `u32` count, then `u16` tag, `u16` length, payload. Used: 0x0100 full size (height, width), 0x0110 crop origin (top, left), 0x0111 crop size, 0x0115 aspect, 0x0130 colour filter layout (4 bytes), 0x0131 X-Trans table (36 bytes), 0x9650 exposure offset (two `i16`: numerator, denominator).
- **CFA block: a little-endian TIFF** whose tag 0xF000 points to the private directory. Used: 0xF001 and 0xF002 full width and height, 0xF003 bits, 0xF007 and 0xF008 strip offset (from the start of the CFA block) and length, 0xF00A black level (36 values on X-Trans, 4 on Bayer), 0xF00C the camera's whites for two standard lights, 0xF00E as-shot white (green, red, blue), 0xF00B, 0xF00F and 0xF010 the lens tables. A file with no such TIFF, or without 0xF00E, is refused.
- **The mosaic.** X-Trans: the colour at raw `(y, x)` is entry `35 - ((y mod 6) * 6 + x mod 6)` of 0x0131, with 0 red, 1 green, 2 blue. Bayer: from 0x0130; `0a 0b 09 08` is RGGB at raw (0, 0); `08 09 0b 0a` is BGGR at raw (0, 0), accepted only for a stored image under 8 megapixels (see *As built*); X-Trans files carry `0c 0c 0c 0c`. Any other layout is refused. Geometry, crop and phase change per file (compression mode, aspect), so nothing is taken from a camera table.
- **EXIF and maker note** come from the embedded JPEG (offset 148): the JPEG's APP1 is walked and handed to the existing EXIF reader. The JPEG is also the preview (`JpegRef`). Dynamic range: 0x1403 when 0x1402 is 1 (manual), otherwise 0x140B; shown in `ym info`, not used for the pixels.
- **White level** is in no tag: `2^bits - 1` for every body and depth (the evidence is in *As built*).
- **Output.** `Layout::Cfa` for X-Trans (the path of `docs/38` §6 and §30, with the levels per phase) and `Layout::Bayer` for the rest, so the pipeline sees nothing new. `DecodeKind` gets one RAF variant with its mode. `RawMetadata` gets a `raf` part beside `dng`.

### 2.1 Uncompressed

The packing is decided by the strip length against the image size, not by the camera:

| Strip length | Samples | Seen on |
|---|---|---|
| `width * height * 2` | little-endian 16-bit words | 14-bit X-Trans, 16-bit GFX |
| `width * height * 12 / 8` (12 bits) | little-endian bit stream, first sample in the low bits | X-Pro1, X-A1, X10, X20, XF1, X-S1 |
| `width * height * 14 / 8` (14 bits) | 32-bit little-endian words, read from the top bit down | X-T200 |

A strip that fits none is `Corrupt`.

### 2.1a As built (RF-02)

`ym_raw::raf` (`probe`, `uncompressed`, `compressed`, the adapter). Settled from public CC0 files and the oracles:

- **Models.** A header model that does not begin with `X` or `GFX`, compared without blanks, case and a leading `FinePix`, is refused (the other FinePix, EXR and Super CCD bodies, `DBP for GX680`). The first X100 writes `FinePix X100` and is read (RF-06, 2026-12-25; one rule, `ym_raw::raf::is_x_or_gfx`, for the RAF reader and the DNG route). Its public 12-bit file renders; its samples are not compared with LibRaw.
- **X10, X-S1, XF1.** Their sensors are EXR types, but the files surveyed hold the half-resolution readout (2944 x 2144), which is a plain BGGR mosaic: the two green positions agree to 0.4%, the diagonal neighbours are closer than those two apart, and the colour agrees with the camera's JPEG (correlation 0.6 to 0.96; RGGB gives a negative one). They are read. A larger readout with these layout bytes is refused: no such file was seen, and it would not be a Bayer mosaic.
- **Phase.** The X-Trans formula above gives the same colour as LibRaw at every photosite on every X-Trans file except the two 16:9 crop-mode files (X-T5, X-M5), where LibRaw's own colour index is inconsistent; there the camera's JPEG confirms the formula.
- **Crop.** The tags' crop is both the active area and the crop (the borders hold zeros). LibRaw rounds the origin up to the period (6 or 2) and keeps the far edges; that is the only difference.
- **Orientation** is the EXIF orientation of the embedded JPEG.
- **Black** is 0xF00A in raster order at raw (0, 0). All 36 X-Trans values are equal on every file seen, so their order is not verified.
- **White** is `2^bits - 1`. Public files pile up at 4094 and 4095 (12 bits: X-Pro1, X-A1, X20), and at 16382 and 16383 (14 bits: X-H1, X100F, X-T200, X70, GFX 50S II, GFX100RF). The one code of shortfall is far inside the pipeline's clip threshold. Checked on 55 files (2026-12-24): every file with a clipped area clips at 0.98 of `2^bits - 1` or more (X-A1, X-Pro1, XF1, X20, X-T100, X-T200, X100F, X-H1, X-Pro3, X-S20, X100VI, X70, GFX 50S II, GFX 50R). Not proven: the 16-bit GFX files and the 102 MP bodies, which have no clipped area in the set. (LibRaw reports 15872 for 14-bit GFX; the data go to 16383.)
- **Compressed files** are decoded by `raf::codec` (section 2.2), reached through `raf::compressed::decode`. An X-Trans table at another phase than the two the codec knows (X-T1, X-T10, X70, X20: seen only in uncompressed files) stays refused when compressed, with the second sentence of section 5 (RF-04; it was `Corrupt`, which called a sound file damaged).
- **Opened** by every entry point since RF-08a (section 5).
- **Checks.** `tools/oracle/raf_compare.py` (LibRaw), `cargo run -p oracle --release --example raf_rawler`, `crates/ym-raw/tests/raf.rs` (synthetic) and `raf_real.rs` (real files when present). On 32 public files (the survey set of 24 and 8 more, all three modes, 12, 14 and 16 bits): every sample through `decode` equals LibRaw and rawler; black, as-shot white, pattern and crop (by the rule above) equal LibRaw.

### 2.2 Compressed: our own decoder

The description of step 1 is [`docs/39a-raf-codec.md`](39a-raf-codec.md) (written 2026-12-24). Step 2 works from it.

The stream is big-endian: a 16-byte header (signature, lossless flag, X-Trans flag, bits, height, padded width, width, block width 768, blocks per row, number of six-row lines), a table of block sizes padded to 16 bytes, for lossy files a table of one quantiser byte per block and line, then one independent adaptive-Rice stream per block. The sources for the algorithm are the prose record `crates/raw/docs/raf-compression.md` of github.com/storytold/craft-libs (MIT or Apache-2.0), Fabian's post on capnfabs.net (read for understanding), and sample files.

**Process: two people.** (1) One agent writes the description of the format into this section, in our own words: bit reader, line and column order, predictors, contexts, adaptation, escapes, the lossy quantiser. It may read any source to understand the format (hard rule 1 allows that) and copies no code, names or comments. (2) A different agent, who has seen no decoder source, writes the decoder from this section and sample files only. If the text is not enough, it asks, and the text is corrected. (3) No code of craft-libs, LibRaw, rawspeed or rawler is copied, translated or used as a template, and none of them is a dependency. (4) LibRaw and rawler run in CI only (`tools/oracle`). The codec is integer arithmetic, so the gate is equality of every sample. Blocks decode in parallel; every offset, size and count from the file is checked; damaged data is an error, never a panic.

**As built (RF-03, 2026-12-24).** `ym_raw::raf::codec` is the decoder of step 2, written from `docs/39a` and the sample files; its author opened no other decoder's source. The text of 39a needed no change. The module stands alone (`decode(strip, &CodecParams)`); the reader's `raf::compressed::decode` calls it.
- **RF-G1, compressed modes:** 0 differences against LibRaw 0.22.2 on every sample of all 16 compressed files (`tools/oracle/raf_reference.py` writes the references, `tests/raf_codec_files.rs` compares and skips without them). No 12-bit compressed camera file is known: round trips with the test encoder (`testgen::RafCodecEncoder`) are the only evidence for it, and both sides are our reading of the text. 16-bit lossless had the same gap until RF-04 pinned GFX 100 and GFX100 II files of that kind: 0 differences there too (with all 19 compressed files of the fetch sets).
- **Beyond section 12 of 39a:** a block stream shorter than 4608 bits per band cannot fill its columns (a band decodes 4608 samples of at least one bit each), so it is refused before the image is allocated. The image is also held to the reader's 120 MP limit. The header allows a width up to 16896 and at most 16 blocks, so no width above 12288 can pass.
- **Memory:** the blocks write straight into their columns of the one output plane; each adds about 40 KB of tracks and statistics, and four level tables of 8 KB.
- **Speed:** one thread 43 to 55 MP/s, four threads 48 to 78 MP/s (40.9 MP X-Trans lossless 0.96 s and 0.77 s, lossy 0.93 s and 0.85 s; 103 MP Bayer lossy 2.0 s and 1.45 s), release build on four 2.1 GHz Xeon virtual cores that other jobs kept loaded (load 6 to 7), so these are floors and the thread scaling is not measured. Not measured on a Mac. About 195 instructions per sample decoded (lossless X-Trans, callgrind). The level tables saved 7 % of the instructions; keeping the bit reader by value in the pass (cold paths take and return it) read 5 to 15 % faster in interleaved runs, within what the noise allows one to claim.

## 3. Colour

- **Profiles.** `fujifilm-x-t3`, `fujifilm-x-t4`, `fujifilm-gfx-100`, built by the same scripts as the Sony profiles (`training/sensor_map/`) from rawtoaces-data at the pinned commit.
- **Which body gets which.** Exact: the three bodies. Sensor family: X-T30, X-T30 II, X-Pro3, X-S10, X-E4 and X100V take the X-T3 (their published matrices are within the 0.02 of `docs/03`); GFX 100S takes the GFX 100. Every other GFX: the GFX 100 as a stand-in. Every other X body: the X-T3 as a stand-in. An unknown Fujifilm model is treated the same way by its name (`GFX` or not). **A Fujifilm file never takes the A7R IV.** The distances are used to choose, and are not stored as matrices.
- **What it costs**, CIEDE2000 median / p95 / max: own curves 0.57 / 2.01 / 3.97; a borrowed Fujifilm profile 0.63 to 0.88 / 1.89 to 2.37 / 3.56 to 4.32 over the six pairs that can be tested; the A7R IV 1.61 / 3.86 / 6.10. No figure is claimed for a body without curves: only two sensor designs are measured.
- **Registry and detection.** A body gets a `make`; Sony bodies keep their model ID, Fujifilm bodies are found by make and model string. `ProfileStore::detect` chooses the default by maker.
- **White scale of a stand-in.** (A converter's DNG takes the same whites from a table per model, section 3.1.) 0xF00C holds the camera's own white for illuminant A (code 17) and for daylight (code 21). EXIF calls code 21 D65, but the stored white is that of a daylight near 5500 K: fitted to the published curves it is 5569 K (X-T3), 5510 K (X-T4) and 5651 K (GFX 100) with 0.1 to 1.2 % left over, while D65 misses the red by 8 to 9 % (computed twice, independently, 2026-12-24). It is read as **D55**. The ratio between the file's daylight white and the profile's D55 white is the white scale of `docs/03`, taken from the photo itself; no third-party number is needed. A file without the pair uses 1, 1, 1.
- **The light.** As on a Sony photo: the profile's illuminant model reads the preview, with the as-shot white (0xF00E) as its prior (`docs/02`, *The Fujifilm prior*; RF-09, pipeline 0.23.0). Until 0.22.2 the as-shot white itself was used. A mosaic Fujifilm DNG on the profiles takes the same path.
- **The mosaic path.** Method G and the mosaic white balance take their responses from the DNG's matrices today (`pipeline_route_of`). For a RAF they come from the profile's curves: the least-squares XYZ-to-camera matrix of the profile at the photo's light.
- **Exposure.** The camera gain of a RAF is minus the exposure offset 0x9650 plus `FUJI_ENGINE_GAIN_EV` (0.24 EV), used as the Before view's gain and the start of auto exposure. The offset is read per file: it moves with the dynamic range setting. An offset that is exactly 0, missing, damaged or out of range is not stated and is read as -0.72, what the X bodies write at DR100. 0.24 is the median, over 16 bodies that state an offset, of the engine's own gain (`tools/eval/autoexp.py`, as for `CAMERA_GAIN_EV`) minus `-offset`; range -0.05 to 0.53. The guard and the clamp of auto exposure are unchanged.
- **The camera card.** Exact: as for Sony. Family: "Uses the X-T3 profile, a camera with the same published colour data." Stand-in: "No measured profile for this camera. Its colours are borrowed from the Fujifilm X-T3, so they are an estimate." (GFX 100 where that is the one used).

**As built, first half (RF-05, 2026-12-24).** Curves, the three profiles, the registry's `named_bodies` and `maker_defaults`, detection, card sentences, the white-scale function and the mosaic matrices are in; `docs/03` "Fujifilm bodies" has the list and the numbers. RF-G4 passes (largest difference 0.019). The three profiles fail the sensor-map gate (8, 8 and 9 of 9 lights). The white under code 21 is read as **D55**, not D65, because on the three measured bodies D65 gives a scale of about 0.92 / 1.09 where 1 is true and D55 gives 1 within 2 %. Borrowed bodies: the X-Trans and GFX ones come out between 0.80 and 1.14 and the two lights agree within 7 %; the Bayer X-A bodies, X-T100, X-T200, XF10 and the small-sensor ones disagree between the two lights by up to 21 %, so for them the scale is rough. The render path, the exposure offset and the card's place in the app are the second half.

**As built, second half (RF-05b, 2026-12-24).** A RAF renders.

- **One switch.** `ym_core::dng_route::color_route_of` gives `Sony`, `Fujifilm` or `Matrix`; the estimates, the Before view, the card, `ym info` and the render read it.
- **Path.** Bayer RAFs take the Bayer path. X-Trans RAFs run method G with `mosaic_responses`: the profile's XYZ-to-camera matrix at the as-shot light, rows divided by the white scale; the planes' projection is the identity. After the demosaic they take the spectral profile path. `--profile` with a profile that has no matrices shapes the filters with the A7R IV's D65 matrix.
- **White scale.** `PhotoCamera::new` fills `CameraMatch::white_scale` from tag 0xF00C for a body that borrows a profile.
- **Exposure.** `camera_gain_ev` is the rule above (a file off the Fujifilm profiles keeps `CAMERA_GAIN_EV`). A DNG off the Fujifilm profiles keeps `CAMERA_GAIN_EV` (`docs/38` §5.7); on them, §3.1. G3 (our exposure against the camera's) on four files: X-T3 +0.09, X-T200 +0.17, X-H2S -0.09, GFX 50S II -0.12 EV. The default render still sits under the camera's JPEG (G2, median -0.72 EV on those four) by what the cine rendering puts Sony photos under theirs (`research/auto-exposure-2026-10-14.md`).
- **Noise.** No model ID, so the sensor class comes from the model name (GFX as full frame, the nearest class; the small-sensor X bodies compact; X half one inch; other X APS-C); base ISO stays the default 100.
- **Lens.** See §4.3.
- **Caches.** The raw fingerprint of a RAF covers its lens tables, whites, exposure offset, crop and mosaic.

**Open, found on the 31 files (2026-12-24).** On the X-T3 with the XF35 F2 the blue CA table is larger than what the file's edges show: in the render, outer edges go from 3.1 px (blue against green) to -1.8 px, while red goes from -3.3 to -0.2 px. The table is applied as written.

### 3.1 Fujifilm DNGs

A DNG whose make is Fujifilm, that holds a mosaic of red, green and blue and whose model is an X or GFX (the rule of section 2) takes the profile route: same profile, same light, the DNG's own levels and `AsShotNeutral`. This changes the owner's answer of 2026-12-16 (every non-Sony DNG by its matrices) for Fujifilm only. A Fujifilm LinearRaw keeps the matrix route, as a Sony LinearRaw does: a converter may already have changed its colour. The other FinePix models keep it too. The gate is the pair test: a RAF and the DNG made from it by Adobe's converter render alike (RF-G5).

**Exposure.** Adobe's converter keeps the RAF's tag block in `DNGPrivateData`: `Adobe\0`, then records of a 4-character name, a big-endian length and the body, padded to even. The body of `RAF ` is `MM`, a length and the start of the RAF header, then a length and the tag block, read by the RAF reader's own parser. Only 0x9650 is taken from it, and it goes into the rule of section 3 as a RAF's does (0, damaged or over 5 EV reads as -0.72). All twelve converter DNGs of RF-G5 hold their RAF's value. Without a record, or one that cannot be read, or one without the tag, `BaselineExposure` is read back as the offset, `-(BaselineExposure + 0.57)`; a value that is absent or 0, implies an offset within 0.01 of 0, or is out of range is not stated. That fallback is inexact: the converter adds a constant per body (0.57, 0.65, 0.50, 0.78 and 0.15 seen). Another maker's private data is not read.

**White scale.** A converter's DNG has no 0xF00C. Since RF-09 the estimate of the light reads the preview on the profile's scale, so two white scales give two estimates, and a DNG must get its RAF's (RF-G5). The whites of a model are a constant of the camera, the same in every file of it, so they are read from the cameras' own RAFs and kept per model in `data/cameras/fujifilm-whites.json` (embedded in `ym-profiles`; `training/white_scale/file_whites.py` writes it from CC0 RAFs of raw.pixls.us and names the files; 58 models, 122 shots). A DNG with the camera's as-shot white whose model is in the table takes those whites through the RAF's function (`file_white::white_scale`), whatever a RAF of that body would do: every match but `Exact`, sensor family included. Without `AsShotNeutral` (an HDR merge) the scale is 1, 1, 1.

**Firmware.** One model states two sets: the X-T5 with 1.00 ([302, 390, 810, 17, 302, 658, 473, 21], 3 shots) and with 2.03 ([302, 381, 842, ..., 646, 494, 21], 1 shot; the file is also a 16:9 DR400 shot, but other bodies state one set over their crops and DR settings). The firmware is bytes 60 to 63 of the RAF header (equal to the EXIF `Software` version in all 55 files that have both), and the DNG's `RAF ` record holds the header, so the DNG says which: a firmware from 2.03 takes the later set, anything else the usual one. **Limit:** where between 1.00 and 2.03 the values changed is not known; a later firmware of any body may state others again. The X-A3 and X-A10 state no firmware there; they are rows as any other.

**The X-A10** states a daylight white far from the X-A3's (256, 453, 507 against 256, 547, 381). Its as-shot white of the same file agrees with it (256, 460, 475), so the reading is taken as the camera's; one file, not rendered in full. The RAF path gives it [0.870, 1, 1.232] on the X-T3 profile (the X-A3: [1.051, 1, 0.926]), inside the usable range, and its two lights disagree by 21 %; the DNG gets the same.

**A model that is not in the table** (a body newer than the table) keeps the earlier rule: a stand-in reads the matrix of calibration illuminant 21, with `CameraCalibration` and `AnalogBalance`, against the profile's D55 white (scale = profile's white at 5503 K over the body's white for D65), and a family body uses 1, 1, 1. Without such a matrix, or outside the registry's range, 1, 1, 1. Its DNG and its RAF can then read the light differently. Why D55: the published matrices call that light D65, as code 21 of 0xF00C does. Compared on 19 bodies with LibRaw's copy of the matrices (local evaluation only), read as D65 the matrix scale is off by a median of 0.93 in red and 1.07 in blue, the measured X-T3 and X-T4 included (0.930 / 1.008), so it is a shift in the matrices. Worst-channel error against the camera's own 0xF00C on 16 borrowed bodies:

| Rule | Median | Largest | Over 5 % |
|---|---|---|---|
| 1, 1, 1 | 7.3 % | 19 % (X70) | 10 of 16 |
| matrix at D65 | 8.9 % | 22 % (X-T200) | 14 of 16 |
| matrix at D55 | 4.7 % | 14 % (X-T200) | 7 of 16 |

**As built (RF-06, 2026-12-25).** `ym_raw::dng::fuji` says which files these are and reads `AsShotNeutral`; `color_route_of` has its Fujifilm arm; noise takes the sensor class of the model name, as for a RAF, and keeps the file's `NoiseProfile`. PIPELINE_VERSION is unchanged (RF-08).

**RF-G5 fails.** Twelve RAFs against their DNGs from Adobe DNG Converter 19.0, 1600 px, CPU, median CIEDE2000 (measured 2026-12-25 with the exposure offset from the RAF record). "Default" is every setting as `ym` sets it; "lens off" is `--no-lens --no-ca`.

| Body | White scale RAF / DNG (red, blue) | Default | Lens off | Default passes | Lens off passes |
|---|---|---|---|---|---|
| X-T3 | 1 1 / 1 1 | 0.13 | 0.00 | yes | yes |
| X-T4 | 1 1 / 1 1 | 0.11 | 0.00 | yes | yes |
| X-T1 | 1.078 0.869 / 1.130 0.871 | 0.19 | 0.18 | yes | yes |
| GFX 50S | 0.974 0.925 / 1.011 0.885 | 0.23 | 0.09 | yes | yes |
| X-Pro3 | 1.029 0.995 / 1 1 | 0.28 | 0.03 | yes | yes |
| X20 | 0.974 1.024 / 0.993 1.056 | 0.38 | 0.17 | yes | yes |
| X-T200 | 1.074 1.035 / 1.014 0.932 | 0.46 | 0.02 | yes | yes |
| X-A1 | 0.992 0.978 / 1.066 0.966 | 0.72 | 0.27 | no | yes |
| X-Pro1 | 1.076 0.941 / 1.111 0.907 | 0.91 | 0.22 | no | yes |
| X70 | 1.135 0.824 / 1.175 0.822 | 1.86 | 0.65 | no | no |
| GFX100S | 1.009 0.991 / 1 1 | 3.61 | 0.03 | no | yes |
| X-H2S | 1.034 1.013 / 1.045 0.982 | 5.95 | 0.05 | no | yes |

Exposure gains are equal in every pair. By default 7 of 12 pass; with lens off 11 of 12. The threshold stands. What the converter left out or wrote differently, on the five that miss ("CA off" leaves vignetting and distortion; "CA only" is `--no-lens`):

- **GFX100S and X-H2S.** The DNG carries a chromatic-aberration warp only: no vignetting and no distortion, both of which the RAF's tables give. CA off 3.65 and 5.60; CA only 0.03 and 0.05.
- **X-Pro1.** The DNG has a one-plane warp: distortion and no CA correction. The RAF's CA correction also zooms the frame (up to 0.8 px at 1600 px). CA only 0.86. Its distortion differs from the table as well: CA off 0.76, against 0.22 with lens off.
- **X-A1.** The converter wrote its own CA and distortion as one warp. CA only 0.89 (the two CA corrections zoom the frame differently), CA off 0.62, against 0.27 with lens off.
- **X70.** The converter writes a black level of 1024 where the RAF says 1020, and no warp at all, so no CA correction. With 1020 patched into the DNG: lens off 0.02, CA off 0.23, CA only 0.76, default 1.33.

Black level, white level and lens data came from the DNG when this was measured. Since RF-10 they are read as section 3.2 says; the table of section 6.2 replaces the one above.

**HDR merges.** The public HDRMerge X-Pro2 file holds XYZ to sRGB as its matrix for D65 and no `AsShotNeutral`. It takes no white scale and renders neutral; 0.3.0 (matrix route) rendered it cyan-green.

### 3.2 The camera's block in a converter's DNG (RF-10)

A converter's DNG has no CFA directory, so no tables of section 4 and no 0xF00A. It does carry the RAF's tag block (section 3.1), and tag **0xC000** of that block holds the camera's own development parameters, a finer copy of the lens tables among them. The format was read from public CC0 RAFs only (122 files of 58 models: the header, the tag block and the CFA directory fetched from raw.pixls.us). `ym_raw::raf::block` reads it; nothing is listed per model. A RAF is not affected: it keeps reading its public tables.

| Block length | Vignetting | CA red, blue | Distortion |
|---|---|---|---|
| 21952, 21984 | 21178 | 21246, 21302 | 21376 |
| the same, `u16` at 21236 is 0x0100 | 21180 | 21244, 21300 | 21380 |
| 58648 (X-Pro1, X-E1; `01 01` at 39718) | 21186 | 39722, 39778 | none |

Little-endian. Vignetting is 28 gains (`u16`, 2048 = 1), CA 28 factors minus one per colour (`i16` / 65536), distortion 31 factors (`i32`, 65536 = 1). Sample `i` is at `r = sqrt(i / 24)`. Sections marked `WRTS` at byte 4 state the sensor's whole image at bytes 20 and 24 (`u32`), whose half-diagonal is the public tables' `c n`. A table of zeros states that the camera corrects nothing of that kind.

**The public form.** Bodies whose public tables have nine knots at `sqrt(k / 8)` (GFX, or generation byte 2 of the block at 0x5d or above) take every third sample. The camera's own rounding gives the public numbers exactly: percent = `(factor - 65536) * 10000 / 95` over 65536, cut towards zero; light = `2048 * 2048 * 100 / gain` over 2048, cut down; CA the sample over 65536. **On every file of those bodies in the survey the rebuilt correction is equal to the RAF's, bit for bit** (the GFX 50S and 50R, with eight knots, are equal in value up to `r = 1`).

Older bodies (public knots at 0, 0.1, .. 1) are resampled linear in `r^2`. This is close, not exact: the block has samples only at r = 0, 0.204, 0.289, 0.354, .. near the centre, where the public table has knots every 0.1, so the RAF's table is the better one. Largest difference at full size over the files (`r` to 1):

| Kind | Largest | Files over 3 px of distortion or 0.2 px of CA |
|---|---|---|
| distortion | 16.7 px | XQ1 16.7 px, XQ2 3.3 px, X30 3.1 px |
| lateral CA | 0.20 px | X-T20 0.203 px |
| vignetting | 2.7 % of the light (X-Pro2; X-E1 2.4, X-T10 2.0, X-A1 1.7, X70 1.5) | |

The three over 3 px are zoom compacts with strong barrel distortion (the XQ1's table reaches 12.6 %), which a sample every 0.2 of the radius near the centre cannot follow. **X-Pro1 and X-E1 have no distortion table in the block.** Where the DNG's warp has one plane or three, is centred and has no tangential term, its distortion (the green plane, without the zoom `f(0)`) is read into the table: on the X-Pro1 pair it lies **1.5 px** (of 2944) from the RAF's. A warp that cannot be stated this way leaves the file as it is.

**The 4096 byte block** (X-A3, X-A5, X-A7, X-A10, X-T100, X-T200, XF10) holds one radial table in another form: `u16` 2048 at 2244, 19 `u16` at 2248 (32768 = 1), `u16` 0 and `u16` 2048 at 2286 and 2288. Sample `i` is the **corrected radius over the raw radius** at raw radius `(i - 1) / 16`, the camera's framing included. So sample 1, the centre, is the magnification `a` the camera frames with (its zoom is `1 / a`: 1 on the X-T100 and X-A5, 0.9899 X-T200, 0.9985 X-A3, 0.9530 X-A7), and `a / sample - 1` is the distortion. Against the public tables of the six bodies with distortion the largest difference, linear between the samples, is **0.024 %**; the XF10's table is all ones, as its public one. The framing is checked against the cameras' own JPEGs (section 4.3). The table that follows it (at 2292, the inverse over the corrected radius) is not read.

**CA of this block is not read.** Two tables of 19 `i32` at 2340 and 2416 follow red and blue (roughly `-4096 * r * ca(r)` in pixels) on six bodies, but with a scale that wanders (1.2e7 to 1.5e7 where the pixel count predicts 1.5e7), residuals up to a quarter of the value on the X-A7, and nothing of the kind on the XF10. Vignetting: eight `u16` at 2492 look like the gain minus one over 1024 at `r = k / 8`, but they disagree with the public table (X-T100: 85 % of the light at the corner against 82.7 %) and the XF10's last value does not fit. Both are left to the file.

**No tables in the block.** The blocks of 24176 (X10, XF1, X-S1), 22192 (the first X100), any unknown length, and a record without a block: the distortion and CA of the file's own `WarpRectilinear` are restated as tables (below), so that the RAF's framing rule applies. A 4096 byte block gives the distortion and the framing and takes the CA from the warp. The vignetting opcode stays. The warp must have one plane or three, be centred and have no tangential term, and every plane's raw radius must rise all the way to the radius read, which with barrel distortion lies beyond the one the polynomial was fitted over; otherwise the file renders as before. Green's `f(r) / f(0) - 1` is the distortion at the raw radius, and each other plane's radius against green's is its CA. A block with sampled tables that fail their checks changes nothing of the lens.

A second, different set of values sits elsewhere in the block of each body (inside the `STDR` section, raw distortion only); it is not used, so there is no cross-check of one copy against another.

**White.** No RAF tag states it (section 2); a converter states 4000, 4094 or 16383 for the same sensor. For a file of this route with the RAF's record, integer samples, no linearization table and one white for all, the white is the RAF reader's `2^n - 1`: the smallest that is not below the stated one. The XF1 clips near 4037; rendering its clipped highlights both ways gave the same neutral picture.

**Output size.** A file of this route with the RAF's record, whose default crop is the record's crop within 1/64, is not scaled by its `DefaultScale`: it is exported at the RAF's size. The converter's DNGs of the X10 and XF1 (EXR sensors read at half resolution, crop 2816 x 2116) state 4000/2816 by 3000/2116, which gives 4000 x 3000 and squeezes the picture vertically by 0.19 %. The camera's own JPEG is a 4:3 crop with square pixels, not a squeeze: its horizontal scale over its vertical scale against our render is 0.9993 ± 0.0002 (XF1) and 0.9990 ± 0.0001 (X-S1). A crop gives 1.0000 and the converter's squeeze 1.0019; bodies with known square pixels scatter up to 0.0016 in this measurement. Another maker's file, a Fujifilm DNG without the record and a file cut to another size keep their `DefaultScale`.

**Black.** The block holds the camera's black as a run of exactly eight equal words, of 16 or of 32 bits, on the older and middle bodies. It is taken where the DNG states one whole number for every photosite and there is **one single** such run within 8 codes of it, either way (twice the largest difference seen between a converter's `BlackLevel` and 0xF00A, 4 on the X70 and X-T10; symmetric, since the converter is above the camera on the X70 and below on the X-T10). Over the 122 files against 0xF00A: **found and right 23, found and wrong 0, not found 99**; with the stated black moved from -8 to +8 codes, never wrong. Runs of other lengths are not read: the X-Pro1's block has many runs of 256 (true black 255), most of them longer, several of eight, so none is taken. No word before the run is common to the bodies, so there is no anchor. A file with two black values (GFX 100: 62 and 63) is left alone.

**The camera's whites (0xF00C) are not in the block** in any order or width searched; the white scale is the rule of section 3.1.

**In a DNG.** With sampled tables that pass, the DNG takes its lens correction from it, and the file's `WarpRectilinear`, `WarpFisheye` and `FixVignetteRadial` opcodes are dropped, also where the camera states no correction (the DNG then renders like the RAF). Other opcodes stay. The card says "Lens corrections: from the file (...)" or "Lens data: none" as for a RAF. A sampled block passes when its length is known, gains start at 2048 and lie in 1024 to 40960, CA is within 0.02, factors start at 65536 and lie within 38 %, the DNG's default crop is the tag block's crop within 1/64, and every stated table passes the rules of section 4.1. Otherwise (and on a crop these rules do not correct) the file renders as before RF-10.

## 4. Lens

The CFA block's private directory holds three tables of signed rationals: 0xF00B distortion, 0xF00F lateral chromatic aberration (CA), 0xF010 vignetting. `ym_raw::raf::FujiLensCorrection` reads them (`RafInfo::lens_correction`), and the render path applies them (section 4.3).

### 4.1 Format

`r` is the distance from the centre of the image over the half-diagonal of the camera's crop (the whole image). `x[k]` are knot radii.

| Tag | Layout | Meaning |
|---|---|---|
| 0xF00B | `c, x[n], d[n]` | distortion in percent: the raw holds at radius `r` what belongs at `r / (1 + d(r)/100)` in the corrected image. Negative is barrel |
| 0xF00F | `c, x[m], red[m], blue[m]` (`c` again at the end when `m` = 9) | a fraction: red (blue) holds at `(1 + v(r)) r` what green holds at `r` |
| 0xF010 | `c, x[n], v[n]` | percent of light reaching radius `r` of the raw; the gain is `100 / v` |

| Bodies seen | n / m | counts | knots | between knots |
|---|---|---|---|---|
| up to X-Trans III, X-A, X-T100, X-T200 | 11 / 10 | 23, 31, 23 | 0, 0.1 to 1 (CA from 0.1) | linear in `r` |
| X-Trans IV and 5, GFX 50S II, GFX 100 | 9 / 9 | 19, 29, 19 | `sqrt(k/8)`, k = 1 to 9 | linear in `r²`, from no distortion and full light at the centre |
| GFX 50S, 50R | 8 / 8 | 17, 25, 17 | `sqrt(k/8)`, k = 1 to 8 | the same |

Beyond the last knot the value is held. `c` is a half-diagonal in pixels over the number of knots.

- **Crop modes.** The radii are the whole sensor's: an X-T5 1.25x crop states the full image's half-diagonal, and is corrected with its radii scaled by crop over stated. **The 26 MP bodies of the X-Processor 5** (X-S20, X-M5, X-T30 III) state the 40 MP half-diagonal on their full image; their tables are relative to their own. So a crop at least 0.9 of the readout's width is taken as the whole image, and so is one whose half-diagonal is the stated one (GFX 50S, whose image is narrower than 0.9 of its readout). A crop mode of those 26 MP bodies gets no correction: the one file seen (X-M5, 16:9) cannot say what its radii are.
- **Shape.** Only 3:2 and 4:3 images are corrected. No file surveyed had another shape: the aspect settings did not change the raw's crop.
- **Refused** (that table is dropped, never the photo): a count not in the table above, a zero denominator, a value that is not finite, knot radii off their layout, distortion over 40 %, CA over 0.02, light outside 5 to 200 %, a warp that folds back. A table that corrects nothing reads as none.

### 4.2 Evidence

Every table has two independent kinds. The estimators are the study's (not in the repository) and `crates/ym-raw/tests/raf_lens_real.rs` (in it). No converter or darktable output is committed.

**Adobe DNG Converter as a black box** (X-Pro1 with the XF10-24 at 24 mm, X20). Its `WarpRectilinear` equals `s (1 + d(r))` with `s` about 0.98, relative rms residual 0.00012 to 0.00023; the other sign gives 0.012 to 0.015. Its vignetting gain (X-Pro1; the X20's table is all 100 and it writes none) equals `100 / v` within 0.45 %. It writes no CA.

**darktable 4.6.1 as a separate program** (as `docs/05` R9), rms difference between its source coordinates and ours:

| File | distortion | CA red, blue (before → after) | vignetting exponent |
|---|---|---|---|
| X-A1, XC16-50 at 16 mm | 0.10 px (4.3 with the radius taken as the corrected one) | 0.16 → 0.04, 1.18 → 0.06 px | 1.00 |
| X-T3, XF35 F2 | 0.18 px (3.8) | 2.55 → 0.11, 2.88 → 0.12 px | table all 100 |
| X-H2S, XF16-80 at 27.5 mm | 0.05 px (0.68) | 1.05 → 0.07, 0.44 → 0.07 px | 0.98 |
| X70 | table all 0 | 0.77 → 0.10, 0.81 → 0.07 px | 1.00 |

It disagrees on the X-T5 crop mode (it does not scale the radii as the camera does), has no effect on the GFX 50S (8 knots) and cannot decode the X-S20 lossy file.

**The camera's JPEG, distortion** (`raf_lens_real.rs`; median distance in raw pixels between JPEG patches and the raw, after a fitted zoom and centre, with the table and without):

| File, lens, focal length | table, at most | with | without |
|---|---|---|---|
| X-A1, XC16-50, 16 mm | 10.2 % | 4.15 | 42.95 |
| X-S20, XF16-80, 16 mm | 8.6 % | 2.21 | 27.87 |
| X-T5, XF18 F2 (lossless / lossy) | 6.7 % | 0.93 / 1.20 | 18.8 / 38.9 |
| X-T4, XF16-55, 16 mm | 6.3 % | 1.53 | 31.83 |
| X-T3, XF35 F2 | 6.3 % | 1.57 | 10.00 |
| X-Pro3, XF35 F2 | 6.3 % | 0.44 | 4.06 |
| X-H2S, XF16-80, 27.5 mm | 3.7 % | 0.97 | 13.34 |
| GFX100S, GF45 | 3.2 % | 0.17 | 28.09 |
| GFX100 II, GF63 | 3.1 % | 0.26 | 3.39 |
| GFX 50S, GF63 | 2.8 % | 0.63 | 16.27 |
| X-Pro1, XF10-24, 24 mm | 1.9 % | 1.62 | 6.73 |
| X20 | 1.8 % | 0.16 | 4.37 |
| X-E3, XF50 F2 | 1.0 % | 0.25 | 2.37 |
| X-Pro2, XF50 F2 | 1.0 % | 0.21 | 4.51 |
| X-T200, XC15-45, 26 mm | 1.0 % | 0.15 | 0.99 |
| GFX 50S II, GF110 | 0.1 % | 0.08 | 0.52 |
| X-T10, XF18-55, 26.5 mm | 0.5 % | 0.18 | 0.15 (too little to judge) |
| X10 | 5.1 % | 5.72 | 5.66 (**not judged**: the matching fails) |

The part left over in the wide files is mostly the estimator (a free polynomial leaves about the same). A finer matcher also puts the radius at the raw position: on the X-A1 2.1 px against 6.1 with the corrected one, on the X30 (7.1 mm) 0.48 px against 2.33. The X-H2S is the one file whose JPEG prefers the corrected radius (0.17 against 0.37 px, trimmed rms); darktable says the raw radius there. The X-S20, X-T30 III and X-T5 crop files tell the scale of `r` apart (4.1): X-S20 0.34 px at its own half-diagonal against 5.9 at the stated one.

**The camera's JPEG, vignetting** (fit of the raw's log against the JPEG's tone and `alpha ln(100/v)`; 1 confirms, 0 is no correction, -1 the inverse): `alpha` 0.95 to 1.05 on X70, X-Pro2, X-T10, X100F, X-T4, X-T5, X-S20, X-A1, GFX 50S II, GFX 100S, GFX 50S, X-H1 and X-T200; 1.14 on the X-Pro1. On the X-T5 crop mode 0.955 with the whole sensor's radius and 0.60 with the crop's.

**CA in the raw itself** (median radial shift of red or blue patches against green, raw px, before → after sampling where the table says; `raf_lens_real.rs`). Summed over 24 files and both colours, 34.6 → 17.6 px (31 files: below); the floor of the estimator is about 0.1 to 0.4 px. Where the table is 2 px or more:

| File, lens | red | blue |
|---|---|---|
| X-T3, XF35 F2 | 2.44 → 0.45 | 3.30 → 0.78 |
| X-S20, XF16-80 at 16 mm | 1.74 → 0.13 | (small) |
| X-T4, XF16-55 at 16 mm | (small) | 1.57 → 0.32 |
| X-T5, XF18 F2 | 1.49 → 0.39 | **0.54 → 1.54** |

- **The test's rule (2026-12-24).** Where a table is 2 px or more at 0.7 of the radius, the share of it that the raw shows must be 0.2 to 1.4. The share is the median, over patches where the table says 1 px or more, of measured over predicted radial shift: sampling at that share of the table leaves no signed shift in the middle patch. It replaces "each such file must gain" and its one exception by lens name. Summed over all 31 files and both colours the shifts still fall, 46.6 to 25.6 px.

| File, lens | red | blue |
|---|---|---|
| X-T3, XF35 F2 (lossless / uncompressed) | 0.95 / 0.90 | 0.80 / 0.78 |
| X-T4, XF16-55 at 16 mm | (table under 2 px) | 0.88 |
| X-T100 | (under 2 px) | 0.50 |
| X-A1, XC16-50 at 16 mm | (under 2 px) | 0.49 |
| X-T5, XF18 F2 (three files, one scene) | (under 2 px) | 0.28, 0.28, 0.29 |

- **Measured:** the direction of every large table is right, and blue shows less of its table than red, on the XF18 F2 least. A second estimator (patch regression on green and its radial derivative, not in the repository) agrees on the X-T3 and gives 0.7, 0.75 and 0.45 for the X-T100, X-A1 and XF18 blue: the block matcher reads low on some files. The X-T5's own JPEG is over-corrected in blue as well; the X-T3's and X-T4's are nearly free of it. So the XF18's blue (0.54 px before, 1.54 px with the whole table) is the strongest case of a general overshoot. The darktable comparison above reads the tag the same way. **The correction is applied as the file states it.**
- **Only a guess:** that the light's spectrum in the wide blue band differs between these scenes and whatever the camera's table was made for.
- **What the rule can tell.** Wrong readings on the same files: opposite sign, the negative of each share; percent taken as a fraction, 0.01, or the reverse, 27 or more; red and blue swapped, -0.99 to -0.73 on the X-T3; a table half the size, up to 1.9; twice the size, 0.14 on the XF18. All are rejected (twice the size only by the XF18's narrow margin). **It cannot tell** a radius taken as twice (0.34 to 1.02) or half (0.55 to 1.05), or linear in r for linear in r squared (within 0.01 of the right reading); distortion and the darktable comparison settle those.
- Small shifts (under 1 px) are mixed: several files lose a few tenths, among them the small sensors and the X-T200's blue. The camera's JPEG cannot judge CA (its chroma shows no shift even where the raw and the table agree on one).

### 4.3 The types of the lens stages (as built, 2026-12-24)

Sony's knots are at `(i + 0.5)/(n - 1)`, linear in `r`, so these tables did not fit (resampled onto 32 such knots the distortion is off by up to 3.2 px). Added:

- **CPU.** `LinearKnots::at_radii(radii, values, linear_in_square)` beside `LinearKnots::sony`; `LensGeometry::from_knots(w, h, distortion, [red, blue])` and `VignetteProfile::from_table`. The Sony and DNG constructors and their arithmetic are as before.
- **Device.** The kernels `PrepRadii`, `BinRadii`, `BinSigmaRadii` and `LensRadii` (`front_vig_radii.wgsl`, `lens_radii.wgsl`) upload the knot radii beside the values. They are chosen from the table itself, so the chain is unchanged. The other kernels' WGSL is byte for byte what it was, in all three storage modes (the shader files were split for that). `PrepRadii` takes 16-bit words only.
- **Conversion.** `ym_core::pipeline::fuji_lens::fuji_lens_stages(&lens, w, h, switches)` gives `FujiStages { vignette, geometry }`. Vignetting is the file's table at the raw radius. Distortion and CA are tabulated over the output radius (`FujiLensCorrection::over_output`, at most 21 knots); the mosaic CA curves come from the geometry as for Sony.

Against the f64 evaluation at 102 MP, the three layouts, 8 % barrel: distortion within 0.072 px (test bound 0.15; 0.12 px on the surveyed tables), red and blue against green 0.001 px (0.01), the mosaic CA curves 0.12 px (0.2); the gain is the file's to 1e-12. Device against CPU on lavapipe, with the Sony path's bounds (`ym-gpu/tests/gpu_lens_knots.rs`): vignetting, binning and binned sigma bit-equal; the resample 5.4e-7 on small frames (bound 6e-6), 3.5e-5 at the corner of 102 MP with 3.5 % of distortion and 4.5e-5 at 40 MP with 9 % (6e-5). The error follows the displacement in pixels: at 9 % of 102 MP, which no surveyed lens has, it is 8e-5, and 6.5e-5 on Sony's path.

**The frame holds the whole corrected raw (2026-12-25).** A Fujifilm table has no zoom, and with barrel distortion the corrected raw is larger than the frame. `fuji_lens_stages` scales the output radius, `F'(r) = s F(s r)` and `K'(r) = K(s r)`, by the largest `s >= 1` at which no border pixel of any colour is sampled outside the frame (`FujiStages::zoom`; 1 for pincushion, where the auto crop shrinks as before). Vignetting stays at the raw radius; the output keeps the crop's size; Sony and DNG geometry are unchanged. Framing against the camera's JPEG, ours tighter when positive: X-A1 +0.01 %, X-T3 +0.12 %, X-T4 +0.04 % (before 4.2, 1.5, 2.8 %). **Some cameras do not do this.** The seven bodies with the 4096 byte block state their framing in it (section 3.2), and it is taken as the zoom, for a RAF and its DNG; where that would reach past the raw it is lowered to the largest that does not (below 1 for pincushion). No other RAF changes. Against the camera's own JPEG, the share by which the JPEG shows more than ours, before and after: X-T100 -3.99 to +0.03 %, X-A5 -3.98 to +0.04 %, X-A3 -0.44 to +0.05 %, X-A7 +0.10 to +0.07 %, XF10 +0.13 to +0.13 %, X-T200 to +0.10 %, X-A10 to -0.1 % (too few corners to match, so a sweep of scales, with a weak peak). The XF1, XQ1 and XQ2 also frame their JPEG as the unscaled correction (we show 5.1, 4.2 and 0.9 % more), and no statement of it was found in their files.

**Wired (RF-05b).** `RawPlan` keeps the file's tables (`file_lens`) and takes its R3 profile and geometry from `fuji_lens_stages`; The zoom is searched on the full frame only, kept in the plan, and `lens_at` builds the binned geometry with it (`fuji_lens_stages_at`): binned source positions times `k` equal the full ones within 1e-8 px where the frame divides by `k`. CA moves to the mosaic for Bayer only. On X-Trans the vignetting gain is applied once, to the demosaiced (and binned) image and its noise sigma, on the host, for the CPU and device paths alike. The card reads "Lens corrections: from the file (...)" or "Lens data: none".

## 5. Entry points and copy

`raf` joins `RAW_EXTENSIONS`; every entry point follows. `ym info` shows the compression mode, the mosaic and the profile route. The refusal: "This Fujifilm camera's raw files are not supported. Yellowmoon reads the X and GFX cameras." A compressed file of a camera that is read, with an X-Trans table the compressed data cannot hold: "Yellowmoon can't read this compressed Fujifilm file. It reads this camera's uncompressed files." The wording of README, About, the cask, the start screen, `ym --help` and `docs/00` for the RAF release (RF-H2) was accepted by the owner 2026-12-25 and is applied.

**As built (RF-08a, 2026-12-25).** `RAW_EXTENSIONS` has `raf` (any case), so the session, folder walk, drop zone, the open dialog (filter name unchanged: "Photos and albums"), albums, settings keys and `ym` take RAFs. No file type is registered with macOS. Lines that say what is accepted name RAF; the wrong-type sentence is "This isn't a raw file Yellowmoon can open. It opens ARW, DNG and RAF files." and the drop notice "No ARW, DNG or RAF files in what you dropped."
- **The app's card.** `CameraInfo` carries `note` and `lens_line` for a maker with words of its own (Fujifilm); Sony photos carry neither. The RAW tab shows them, strips "Fujifilm" from the short name and does not print "Fujifilm X-T3 (X-T3)".
- **`ym info`** shows the compression in the Image row (and `raw.decode`), the mosaic (`raw.cfa`), the route (`fujifilm_registry` or `fujifilm_stand_in`), the card sentence, the lens line, dynamic range and exposure offset (`--json`: `raf.dynamic_range_percent`, `raf.exposure_offset_ev`).
- **Tests.** `ym-cli/tests/raf.rs` (three modes, X-Trans and Bayer, snapshot, refusals, originals untouched), `ym-core/tests/session.rs` and `album.rs`, `src-tauri/tests/app_cli_parity.rs` (a lossless X-Trans and a lossy Bayer RAF, eleven formats, byte for byte), `RawTab.test.tsx`, `DropZone.test.tsx`.

## 6. Gates

Proposed here; they need the owner's agreement only if one is to be loosened.

| Gate | Check | Number |
|---|---|---|
| RF-G1 | decoded samples against LibRaw and rawler, every fetched RAF, all three modes, X-Trans and Bayer, 12, 14 and 16 bits | 0 differences |
| RF-G2 | mosaic phase, black levels, crop and as-shot white against LibRaw on every fetched file | equal |
| RF-G3 | refusals: FinePix, EXR, Super CCD, GX680, damaged files | the sentence of §5, no panic |
| RF-G4 | the colour table of §3 reproduced by the shipped profiles through the Rust path | within 0.05 |
| RF-G5 | a RAF against the DNG the converter makes of it, both rendered by `ym` | median CIEDE2000 under 0.5 |
| RF-G6 | device against CPU; tile against frame; `ym` against the app | the bounds of `docs/38` G16; the last exact |
| RF-G7 | fuzzing of probe and decoder for the CI budget | no panic, hang or oversized allocation |
| RF-G8 | every existing golden hash | unchanged, except Fujifilm DNGs (§3.1) |

### 6.1 Report (RF-08b, 2026-12-25)

"Here" is a 4-core Linux machine with Mesa lavapipe; every check named passed or failed there unless the row says otherwise. CI has not run this branch; "CI" in the last column names the job that runs the check once it does.

| Gate | Result | Number | Command |
|---|---|---|---|
| RF-G1 | pass | 0 differences against LibRaw and rawler on all 32 files of both fetch sets | `tools/oracle/raf_ci.sh all` (CI: `oracle`; the set `ci` on a push) |
| RF-G2 | pass | pattern, black, as-shot white, crop and orientation equal LibRaw on the same 32 files | the same |
| RF-G3 | pass | FinePix, EXR, Super CCD, GX680 and damaged synthetic files give the sentence of section 5, no panic | `cargo test -p ym-raw --test raf`; `-p ym-cli --test raf` |
| RF-G4 | pass | the table of section 3 within 0.05 (largest difference 0.019) | `cargo test -p ym-profiles --test sensor_map_eval` |
| RF-G5 | **fail** | with RF-10: 27 of 28 pairs under median CIEDE2000 0.5 by default (the XF1 0.51), 28 with lens off (section 6.2). With RF-09 and the table of whites: 12 of the 28 pairs measured again, all under 0.5 by default; the other sixteen DNGs were not at hand (section 6.2) | as section 6.2; not in CI |
| RF-G6 | pass | see below | see below |
| RF-G7 | pass here | RF-03 and RF-04: 5 to 10 minutes per target, no crash, timeout or allocation above 64 MB; not run again here | `cargo fuzz run raf_probe` (also `raf_decode`, `raf_codec`); CI: nightly `fuzz`, not yet run |
| RF-G8 | pass | every hash identical: `synthetic` 80, `dng-layout` 20, `dng-public` 10, `dng-open` 6, `dng-converted` 16 of 24 (the other 8 files are not on this machine; CI makes them). The Fujifilm DNG hashes are those RF-06 logged; RF-10 moves two, `dng-converted/default-xpro1` and `default-x20`, and one RAF, `raf-public/x-t200` (its framing, section 4.3) | `golden check --set <set> --require-all` (CI: `golden`) |

**RF-G6.** Device against CPU: `golden check --device gpu --set raf-layout` (10 of 10 on the device, worst median 0.0000, p99 0.0048, maximum 0.42 against gates 0.00022, 0.069, 6.5); `golden device-check --long-edge 1500` on X-T3 (lossless X-Trans), X-T200 (Bayer) and X-T10 (X-Trans with lens tables): maximum 0.030, 6.3e-5 of samples more than 8 codes off against 4e-2; `cargo test -p ym-core --test raf_render` and `-p ym-gpu --test gpu_lens_knots` with `YM_REQUIRE_GPU=1` pass. Tile against frame: `raf_render` `a_tile_is_the_frame` and the knot tiles of `gpu_lens_knots`. `ym` against the app, byte for byte: `cargo test -p yellowmoon-app --test app_cli_parity` (CI: the parity job).

**The sensor-map gate of `docs/03` fails** for `fujifilm-x-t3`, `fujifilm-x-t4` and `fujifilm-gfx-100`: 8 of 9 lights over on the X-T3 and X-T4, 9 of 9 on the GFX 100 (RF-05). The threshold stands. The owner, 2026-12-25: these misses do not hold the release (asked "should they hold it?", answer "no"). The gate stays reported as failed.

**Not proven by any gate:** 12-bit compressed files (no camera file known), the white level of 16-bit GFX and 102 MP files, the XF1, XQ1 and XQ2 framing (section 4.3), the speed on a Mac. The owner tried RAF files on a Mac on 0.4.0-beta.1 (RF-H1, 2026-12-26: "RAF looks fine").

### 6.2 RF-G5 with the camera's block (RF-10, 2026-12-25)

28 pairs: the twelve of section 3.1 and sixteen more bodies (`tools/dng-convert/inputs-fuji-2.json`), converter 19.0, `ym` on the CPU, 1600 px, median CIEDE2000. "Before" is the build without RF-10 (for the first twelve, the table of section 3.1). Bold is a miss. Only the RAFs of the seven bodies with the 4096 byte block render differently (their framing, section 4.3).

| Body | Default before | Default after | Lens off before | Lens off after |
|---|---|---|---|---|
| X-T3 | 0.13 | 0.00 | 0.00 | 0.00 |
| X-T4 | 0.11 | 0.00 | 0.00 | 0.00 |
| X-T1 | 0.19 | 0.17 | 0.18 | 0.17 |
| X-Pro3 | 0.28 | 0.03 | 0.03 | 0.03 |
| X-Pro1 | **0.91** | 0.30 | 0.22 | 0.21 |
| X20 | 0.38 | 0.30 | 0.17 | 0.17 |
| X70 | **1.86** | 0.06 | **0.65** | 0.02 |
| X-A1 | **0.72** | 0.42 | 0.27 | 0.27 |
| X-T200 | 0.46 | 0.06 | 0.02 | 0.02 |
| GFX 50S | 0.23 | 0.10 | 0.09 | 0.09 |
| GFX100S | **3.61** | 0.02 | 0.03 | 0.03 |
| X-H2S | **5.95** | 0.04 | 0.05 | 0.05 |
| X-T10 | **0.59** | 0.16 | **0.52** | 0.16 |
| X10 | **0.81** | 0.02 | **0.83** | 0.03 |
| X-T5 | **3.16** | 0.24 | 0.24 | 0.24 |
| X100F | **1.14** | 0.04 | 0.02 | 0.02 |
| X-H1 | 0.12 | 0.09 | 0.08 | 0.08 |
| X-S20 | **4.63** | 0.07 | 0.07 | 0.07 |
| X100VI | **1.97** | 0.13 | 0.12 | 0.12 |
| X-E3 | 0.34 | 0.06 | 0.04 | 0.04 |
| GFX50S II | **5.61** | 0.07 | 0.06 | 0.06 |
| GFX100 II | **0.69** | 0.16 | 0.16 | 0.16 |
| X-Pro2 | **1.59** | 0.23 | 0.15 | 0.15 |
| X-S10 | **3.47** | 0.05 | 0.05 | 0.05 |
| X-T100 | **3.60** | 0.29 | 0.21 | 0.21 |
| XF1 | **3.03** | **0.51** | **1.98** | 0.10 |
| GFX 50R | 0.32 | 0.22 | 0.22 | 0.22 |
| GFX 100 | 0.43 | 0.09 | 0.10 | 0.10 |

**Default: 11 of 28 before, 27 after. Lens off: 24 before, 28 after.** RF-G5 still **fails**, on one body.

- **XF1** (default 0.51; lens off 0.10). Its block has no table, so distortion and CA are the converter's warp restated. What is left is the converter's own polynomial: it gives -9.09 % where the camera's table says -9.76 % at 0.8 of the radius, and -14.25 % against -16.39 % at the corner. On the X10 the two agree within 0.014 %. The file holds nothing closer. The owner decided on 2026-12-26 that this miss does not hold the release; the limit is unchanged.

**With RF-09 (pipeline 0.23.0), default settings.** 12 of the 28 pairs measured again; the other sixteen DNGs were not at hand (the XF1, the one miss above, is among them). The light estimate reads the preview on the profile's scale, so a DNG needs its RAF's white scale. Without the table of section 3.1, 6 of the 12 were under 0.5; with it, 12 of 12.

| Body | 0.4.0 | RF-09 without the table | RF-09 with it |
|---|---|---|---|
| X-T3 | 0.00 | 0.00 | 0.00 |
| X-T4 | 0.00 | 0.00 | 0.00 |
| GFX100S | 0.02 | 0.12 | 0.01 |
| GFX 50S | 0.10 | 0.27 | 0.00 |
| X-T1 | 0.17 | 0.30 | 0.02 |
| X-Pro1 | 0.30 | 0.39 | 0.27 |
| X-Pro3 | 0.03 | **0.57** | 0.00 |
| X-T200 | 0.06 | **0.58** | 0.04 |
| X-A1 | 0.42 | **0.60** | 0.46 |
| X-H2S | 0.04 | **0.60** | 0.01 |
| X70 | 0.06 | **0.66** | 0.02 |
| X20 | 0.30 | **1.33** | 0.28 |

On the same 12 pairs `ym info` reads the same Kelvin for the RAF and its DNG (before: up to 300 K apart). That the white scale of a DNG equals its RAF's is tested for every model of the table, so also for the sixteen bodies, but their pictures were not compared.

The X-T100, the other miss of the first build of RF-10 (3.60), passes at 0.29 with its framing and distortion from the 4096 byte block (section 3.2); the X-T200 went from 0.46 to 0.06. The X10 went from 0.49 to 0.34 and the XF1's lens-off figure from 0.65 to 0.46 with the white read as the RAF's, and to 0.03 and 0.10 with the output size of section 3.2.

**Found on the way, and fixed.** The DNGs of the X10 and XF1 hold two samples per photosite. Sample 1, not sample 0, is value for value the frame the RAF starts with (`docs/38` section 36.1); reading it took the X10 from 0.83 to 0.50 and the XF1 from 1.98 to 0.65 with lens off.

## 7. Test files

CC0 files of raw.pixls.us with their SHA-256 (`tools/fetch/raf-samples.sh`), at least one per sensor generation and mode, Bayer and X-Trans, 12, 14 and 16 bits, chosen for different scenes; the CC BY-NC-SA FinePix files are not used. Synthetic RAFs come from a `RafBuilder` in `testgen`, with an encoder for both compressed modes. No RAF is committed.

### 7.1 As built (RF-04)

- **Builder.** `testgen::raf::RafBuilder` writes both compressed modes (through `RafCodecEncoder`), 12, 14 and 16 bits, every shift of the X-Trans table, exposure offset, dynamic range, the three lens tables, the whites, orientation and a 16:9 crop; `damaged()` gives cut, inconsistent and over-counted variants, and every block of a compressed strip truncated or moved.
- **RF-G3** runs on synthetic files in `tests/raf.rs`: the header models of the survey (FinePix, EXR, Super CCD, GX680), with and without a readable CFA directory, and the damaged variants. No FinePix file is fetched.
- **RF-G1 and RF-G2 in CI:** `tools/oracle/raf_ci.sh` in the `oracle` job, set `ci` on every push and pull request, both sets nightly. On the 31 files of both sets: 0 differences against LibRaw and rawler.
- **RF-G7:** `raf_codec`, `raf_probe` and `raf_decode` in the nightly fuzz job; the last two fail on any single allocation above 64 MB.
- **The first X100** (`FinePix X100`, CC0 on raw.pixls.us, 2026-12-25) is in the nightly set, which is now 25 files (1.4 GB).

### 7.2 Golden entries (RF-08b)

- **`raf-layout`:** ten synthetic RAFs of 768 x 516 written by `golden synth` into `testdata/synthetic/raf` (X-Trans uncompressed, lossless, lossy and at another phase; Bayer 14 bit, 12 bit BGGR, GFX 16 bit, GFX 50S, lossy 16 bit; one with an orientation). Between them: an exact body, a family body and stand-ins with the white scale, the exposure offset stated and not, the three lens layouts and a refused table. The scenes have no dither: with it, the X-Trans renders showed a faint weave in blue that was the dither's, not the render's.
- **`raf-public`:** the seven `ci` files at full size (about 6 minutes of one-core time here; up to 3.3 GB of memory for the 102 MP file).
- **Size and time:** the reference pictures of `raf-public` are about 1 GB, so the golden job's cache grows from about 280 MB. By the times measured here the `golden` job grows by about 8 minutes (13 on the last run, limit 90) and `golden-gpu` by about 4 (20, limit 120).
- **CI:** `golden` checks both sets, `golden-gpu` checks `raf-layout` and compares three real files (device against CPU). The `oracle`, `golden` and `golden-gpu` jobs share `.github/actions/raf-files`.
