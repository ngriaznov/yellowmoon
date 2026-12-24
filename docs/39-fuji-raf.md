# 39 · Fujifilm RAF input

Status: **decided by the owner 2026-12-24**, not built. The owner's answers to the four questions of `research/fuji-raf-2026-12-24.md`: fix the X-Trans faults now as 0.3.1 ("1 - yes"; tasks DN-16 to DN-18 of `docs/15`), RAF comes into scope with our own colour profiles for Fujifilm ("2 - yes"), the decoder is our own ("3 - own"), Fujifilm DNGs use the same profiles ("4 - yes"). Tasks: milestone RF of `docs/15`. The measurements behind this spec are in the research note.

## 1. What and why

Yellowmoon opens `.raf` files of Fujifilm's X and GFX cameras, next to `.arw` and `.dng`. A RAF is rendered the way an ARW is: through spectral sensor curves and a sensor map, not through colour matrices, because X and GFX files carry none. Three bodies have published curves (X-T3, X-T4, GFX 100; rawtoaces-data, Apache-2.0). Every other body borrows one of them and the photo says so.

**In scope:** every X and GFX body since 2012 (X-Pro, X-T, X-E, X-H, X-S, X-M, X-A, X100S and later, X70, XF10, X10/X20/X30, XQ, XF1, GFX), X-Trans and Bayer, 12, 14 and 16 bits; uncompressed, lossless compressed and lossy compressed. **Refused:** FinePix, EXR and Super CCD bodies and the GX680 back. `docs/00` and the V1 data rule of `AGENTS.md` are amended; the rule's substance (published measurements only, none of our own) is unchanged.

## 2. The reader (`ym_raw::raf`)

Everything here is our own reading of public CC0 files (`research/nikon-fuji-raw/fuji_raf_xtrans.md` sections 1 and 6; the survey of 121 files in the 2026-12-24 note). Copyleft decoders are not a source for code (`AGENTS.md` hard rule 1).

- **Header, big-endian.** Bytes 0 to 15 `FUJIFILMCCD-RAW `; the model is NUL-padded ASCII at byte 28 (32 bytes); at byte 84 six `u32`: offset and length of the JPEG, of the tag block and of the CFA block; at byte 108 the compression mode (0 uncompressed, 2 lossless, 3 lossy). The mode is read from here, never guessed from the pixel data.
- **Tag block, big-endian.** A `u32` count, then `u16` tag, `u16` length, payload. Used: 0x0100 full size (height, width), 0x0110 crop origin (top, left), 0x0111 crop size, 0x0115 aspect, 0x0131 X-Trans table (36 bytes), 0x9650 exposure offset (two `i16`: numerator, denominator).
- **CFA block: a little-endian TIFF** whose tag 0xF000 points to the private directory. Used: 0xF001 and 0xF002 full width and height, 0xF003 bits, 0xF007 and 0xF008 strip offset (from the start of the CFA block) and length, 0xF00A black level (36 values on X-Trans, 4 on Bayer), 0xF00C the camera's whites for two standard lights, 0xF00E as-shot white (green, red, blue), 0xF00B, 0xF00F and 0xF010 the lens tables. A file with no such TIFF, or without 0xF00E, is refused.
- **The mosaic.** X-Trans: the colour at raw `(y, x)` is entry `35 - ((y mod 6) * 6 + x mod 6)` of 0x0131, with 0 red, 1 green, 2 blue. Bayer: from 0x0130; `0a 0b 09 08` is RGGB at raw (0, 0); the second Bayer layout seen in the survey is confirmed against the oracles in RF-02 before it is accepted. Geometry, crop and phase change per file (compression mode, aspect), so nothing is taken from a camera table.
- **EXIF and maker note** come from the embedded JPEG (offset 148): the JPEG's APP1 is walked and handed to the existing EXIF reader. The JPEG is also the preview (`JpegRef`). Dynamic range: 0x1403 when 0x1402 is 1 (manual), otherwise 0x140B; shown in `ym info`, not used for the pixels.
- **White level** is in no tag. `2^bits - 1` is the nominal value; RF-02 measures where public files clip, per bit depth and family, from our own decode of CC0 files, and keeps the smallest rule that fits (a margin below the nominal value, if one is needed). GFX is open: no surveyed GFX file clips.
- **Output.** `Layout::Cfa` for X-Trans (the path of `docs/38` §6 and §30, with the levels per phase) and `Layout::Bayer` for the rest, so the pipeline sees nothing new. `DecodeKind` gets one RAF variant with its mode. `RawMetadata` gets a `raf` part beside `dng`.

### 2.1 Uncompressed

12-bit files are packed; 14 and 16-bit files are little-endian 16-bit words. The packing is decided by the strip length against `width * height * bits`, and a strip that fits neither is `Corrupt`.

### 2.2 Compressed: our own decoder

The description of step 1 is [`docs/39a-raf-codec.md`](39a-raf-codec.md) (written 2026-12-24). Step 2 works from it.

The stream is big-endian: a 16-byte header (signature, lossless flag, X-Trans flag, bits, height, padded width, width, block width 768, blocks per row, number of six-row lines), a table of block sizes padded to 16 bytes, for lossy files a table of one quantiser byte per block and line, then one independent adaptive-Rice stream per block. The sources for the algorithm are the prose record `crates/raw/docs/raf-compression.md` of github.com/storytold/craft-libs (MIT or Apache-2.0), Fabian's post on capnfabs.net (read for understanding), and sample files.

**Process: two people.** (1) One agent writes the description of the format into this section, in our own words: bit reader, line and column order, predictors, contexts, adaptation, escapes, the lossy quantiser. It may read any source to understand the format (hard rule 1 allows that) and copies no code, names or comments. (2) A different agent, who has seen no decoder source, writes the decoder from this section and sample files only. If the text is not enough, it asks, and the text is corrected. (3) No code of craft-libs, LibRaw, rawspeed or rawler is copied, translated or used as a template, and none of them is a dependency. (4) LibRaw and rawler run in CI only (`tools/oracle`). The codec is integer arithmetic, so the gate is equality of every sample. Blocks decode in parallel; every offset, size and count from the file is checked; damaged data is an error, never a panic.

**As built (RF-03, 2026-12-24).** `ym_raw::raf::codec` is the decoder of step 2, written from `docs/39a` and the sample files; its author opened no other decoder's source. The text of 39a needed no change. The module stands alone (`decode(strip, &CodecParams)`); the reader's `raf::compressed::decode` calls it when the branches are joined.
- **RF-G1, compressed modes:** 0 differences against LibRaw 0.22.2 on every sample of all 16 compressed files (`tools/oracle/raf_reference.py` writes the references, `tests/raf_codec_files.rs` compares and skips without them). No 12-bit compressed camera file is known: round trips with the test encoder (`testgen::RafCodecEncoder`) are the only evidence for it, and both sides are our reading of the text. 16-bit lossless had the same gap until RF-04 pinned GFX 100 and GFX100 II files of that kind: 0 differences there too (with all 19 compressed files of the fetch sets).
- **Beyond section 12 of 39a:** a block stream shorter than 4608 bits per band cannot fill its columns (a band decodes 4608 samples of at least one bit each), so it is refused before the image is allocated. The image is also held to the reader's 120 MP limit. The header allows a width up to 16896 and at most 16 blocks, so no width above 12288 can pass.
- **Memory:** the blocks write straight into their columns of the one output plane; each adds about 40 KB of tracks and statistics, and four level tables of 8 KB.
- **Speed:** one thread 43 to 55 MP/s, four threads 48 to 78 MP/s (40.9 MP X-Trans lossless 0.96 s and 0.77 s, lossy 0.93 s and 0.85 s; 103 MP Bayer lossy 2.0 s and 1.45 s), release build on four 2.1 GHz Xeon virtual cores that other jobs kept loaded (load 6 to 7), so these are floors and the thread scaling is not measured. Not measured on a Mac. About 195 instructions per sample decoded (lossless X-Trans, callgrind). The level tables saved 7 % of the instructions; keeping the bit reader by value in the pass (cold paths take and return it) read 5 to 15 % faster in interleaved runs, within what the noise allows one to claim.

## 3. Colour

- **Profiles.** `fujifilm-x-t3`, `fujifilm-x-t4`, `fujifilm-gfx-100`, built by the same scripts as the Sony profiles (`training/sensor_map/`) from rawtoaces-data at the pinned commit.
- **Which body gets which.** Exact: the three bodies. Sensor family: X-T30, X-T30 II, X-Pro3, X-S10, X-E4 and X100V take the X-T3 (their published matrices are within the 0.02 of `docs/03`); GFX 100S takes the GFX 100. Every other GFX: the GFX 100 as a stand-in. Every other X body: the X-T3 as a stand-in. An unknown Fujifilm model is treated the same way by its name (`GFX` or not). **A Fujifilm file never takes the A7R IV.** The distances are used to choose, and are not stored as matrices.
- **What it costs**, CIEDE2000 median / p95 / max: own curves 0.57 / 2.01 / 3.97; a borrowed Fujifilm profile 0.63 to 0.88 / 1.89 to 2.37 / 3.56 to 4.32 over the six pairs that can be tested; the A7R IV 1.61 / 3.86 / 6.10. No figure is claimed for a body without curves: only two sensor designs are measured.
- **Registry and detection.** A body gets a `make`; Sony bodies keep their model ID, Fujifilm bodies are found by make and model string. `ProfileStore::detect` chooses the default by maker.
- **White scale of a stand-in.** 0xF00C holds the camera's own white for illuminant A (code 17) and D65 (code 21). The ratio between the file's D65 white and the profile's D65 white is the white scale of `docs/03`, taken from the photo itself; no third-party number is needed. A file without the pair uses 1, 1, 1. RF-05 checks it on the three measured bodies, where the answer is known.
- **The light.** As-shot white (0xF00E) through the profile's locus. An illuminant model per profile (`training/illum/`, synthetic scenes from the same curves) is RF-09.
- **The mosaic path.** Method G and the mosaic white balance take their responses from the DNG's matrices today (`pipeline_route_of`). For a RAF they come from the profile's curves: the least-squares XYZ-to-camera matrix of the profile at the photo's light.
- **Exposure.** Minus the exposure offset 0x9650 is the file's baseline exposure, used where a DNG's `BaselineExposure` is (the Before view, the start of auto exposure). It is read per file: it moves with the dynamic range setting and is not a constant of the body.
- **The camera card.** Exact: as for Sony. Family: "Uses the X-T3 profile, a camera with the same published colour data." Stand-in: "No measured profile for this camera. Its colours are borrowed from the Fujifilm X-T3, so they are an estimate." (GFX 100 where that is the one used).

**As built, first half (RF-05, 2026-12-24).** Curves, the three profiles, the registry's `named_bodies` and `maker_defaults`, detection, card sentences, the white-scale function and the mosaic matrices are in; `docs/03` "Fujifilm bodies" has the list and the numbers. RF-G4 passes (largest difference 0.019). The three profiles fail the sensor-map gate (8, 8 and 9 of 9 lights). One departure: the white under code 21 is read as **D55**, not D65, because on the three measured bodies D65 gives a scale of about 0.92 / 1.09 where 1 is true and D55 gives 1 within 2 %. Borrowed bodies: the X-Trans and GFX ones come out between 0.80 and 1.14 and the two lights agree within 7 %; the Bayer X-A bodies, X-T100, X-T200, XF10 and the small-sensor ones disagree between the two lights by up to 21 %, so for them the scale is rough. The render path, the exposure offset and the card's place in the app are the second half.

### 3.1 Fujifilm DNGs

A DNG whose make is Fujifilm, that holds a mosaic and whose model is in scope takes the profile route: same profile, same light, the DNG's own levels, `AsShotNeutral` and `BaselineExposure`. This changes the owner's answer of 2026-12-16 (every non-Sony DNG by its matrices) for Fujifilm only. A Fujifilm LinearRaw keeps the matrix route, as a Sony LinearRaw does: a converter may already have changed its colour. The gate is the pair test: a RAF and the DNG made from it by Adobe's converter render alike (RF-G5).

## 4. Lens

The three tables are signed rationals over the image radius: 0xF00B distortion, 0xF00F lateral chromatic aberration, 0xF010 vignetting (23, 31 and 23 values up to X-Trans III; 19, 29 and 19 on later bodies). Layout as read so far: one leading value, the knot radii, then the values at the knots. The meaning of the leading value and the units are confirmed before anything is applied: against the camera's JPEG geometry of the same file, and against darktable-cli run as a separate program, as for Sony (`docs/05` R9). Until then the card says "Lens data: none". The tables become a `LensGeometry` (`docs/38` §8), on the CPU and the device alike.

## 5. Entry points and copy

`raf` joins `RAW_EXTENSIONS`; every entry point follows. `ym info` shows the compression mode, the mosaic and the profile route. The refusal: "This Fujifilm camera's raw files are not supported. Yellowmoon reads the X and GFX cameras." README, About and the cask name Sony today; their wording for the RAF release is asked of the owner before the release.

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

## 7. Test files

CC0 files of raw.pixls.us with their SHA-256 (`tools/fetch/raf-samples.sh`), at least one per sensor generation and mode, Bayer and X-Trans, 12, 14 and 16 bits, chosen for different scenes; the CC BY-NC-SA FinePix files are not used. Synthetic RAFs come from a `RafBuilder` in `testgen`, with an encoder for both compressed modes. No RAF is committed.
