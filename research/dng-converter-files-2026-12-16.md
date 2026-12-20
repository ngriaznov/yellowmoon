# Adobe DNG Converter output: what it keeps from a Sony ARW (2026-12-16)

Results of task DN-H2 (`docs/38-dng-input.md` §4 and §13). The owner asked on 2026-12-16 that we make converter files ourselves. This note holds results only: no colour matrix or other third-party calibration value is recorded here or anywhere in the repository, and no raw file or DNG is committed.

## Method

- Workflow `.github/workflows/dng-convert.yml` on a GitHub-hosted macOS 15 runner. It downloads Adobe DNG Converter 19.0 from Adobe's official download host, installs it, fetches ten public CC0 Sony ARW files from RawDB (SHA-256 pinned in `tools/dng-convert/inputs.json`), converts each with nine option sets (`tools/dng-convert/convert.sh`), and analyses the DNGs with ExifTool and `tools/dng-convert/analyze.py` (our own TIFF and `DNGPrivateData` walker and an opcode reader). The DNGs stay in a workflow artifact for three days.
- Inputs: RX100 VII, A6000, A7 III (compressed and uncompressed), A1 (lossless), A7 IV (lossless), A9 III (lossy), A7R V (lossy, APS-C crop), A7R VI (ARW 6.0, RAW-C and lossless).
- Option sets: default (`-c`), uncompressed (`-u`), linear (`-l`), lossy (`-c -lossy`), embed (`-c -e`), old compatibility (`-c -cr2.4 -dng1.1`), DNG 1.7 (`-c -dng1.7`), JPEG XL (`-c -dng1.7.1 -jxl`), newest compatibility (`-c -cr16.0`).
- Runs: **49795922862** (first analyser; read the wrong IFD and could not read the private block; superseded), **49798827245** (improved analyser; the original offset read with the wrong byte order, so its out-of-range counts are not valid), **49803046533** (final: 90 DNGs, all conversions exit 0, 3 to 14 seconds each; analysis artifact kept 30 days, DNGs 3 days).

## Results

**The Sony maker note survives in all 90 files.**

| Question | Answer |
|---|---|
| `DNGPrivateData` (tag 0xC634) | `Adobe\0`, then `MakN` and `SR2 ` sub-blocks (4-character name, 4-byte big-endian length, data), both inside the block, in every file |
| `MakN` layout | 2-byte byte-order mark (`II` in all files), 4-byte original offset, maker note. The offset is **big-endian whatever the mark says**; it is 1006 to 5358 in the files. Rebased by it, no maker-note offset is out of range in any file |
| Sony model ID (tag 0xB001) | parsed by our walker, equal to ExifTool's and to the ARW's, in all 90 files |
| Needed tags | model ID and focus location 0x2027 everywhere; 0x9416 on A1, A7 IV, A7R V, A7R VI, A9 III; 0x9405 on A6000, A7 III, RX100 VII; 0x9400, 0x9050 on all; 0x2010 on the older bodies. Identical across option sets of one input |
| Sony tags kept | ExifTool reads every Sony tag of the ARW from the DNG (136 of 136 A1, 164 of 164 A6000, 176 of 176 A7 III, 145 of 145 A7 IV, 146 of 146 A7R V and A7R VI, 133 of 133 A9 III, 159 of 159 RX100 VII) |
| Lens tables | vignetting, distortion and chromatic-aberration tables are in the maker note (and an SR2 group), none in the raw IFD |
| ARW 6.0 | A7R VI RAW-C and lossless both convert; CFA kept, model ID 410, all tags kept |
| Output form | default, uncompressed, DNG 1.7, JPEG XL, newest compatibility, embed: CFA DNG (photometric 32803, RGGB, 2 by 2), DNG version 1.4 (backward 1.3), compression 7 or 1, tiles of 256. Linear and old compatibility: LinearRaw (34892), three 16-bit planes, lossless JPEG. Lossy: LinearRaw with compression 52546 (JPEG XL), DNG version 1.7 |
| Opcodes | CFA outputs: `OpcodeList3` with one `WarpRectilinear` (three planes, centre 0.5, 0.5, tangential zero; planes differ). No `GainMap`, no `FixVignetteRadial`. Lossy: `OpcodeList2` with three `MapPolynomial`. Linear and old compatibility: none |
| Warp against Sony's tables | green-plane distortion differs from the Sony table by 0.007 to 0.05 at the table's knot radii (A1 0.008, A6000 0.036, A7 III 0.028, A7 IV 0.010, A7R V 0.011, A7R VI 0.050, A9 III 0.007); red and blue ratios agree with the Sony chromatic-aberration table to about 1e-3 or better, and the ratios differ from 1 by under 1e-3 |
| Present tags (presence only) | `AnalogBalance`, `AsShotNeutral`, `CameraCalibration1/2`, `ColorMatrix1/2`, `ForwardMatrix1/2`, `NoiseProfile`, `OriginalRawFileName`, `ProfileHueSatMapData1/2`, `ProfileLookTableData`; the embed set adds `OriginalRawFileDigest` |
| Illuminants, exposure | `CalibrationIlluminant1` 17 and `2` 21 everywhere; `BaselineExposure` between -0.25 and 0.35 depending on the body |
| Levels and crop | black 512 (1024 RAW-C, 800 RX100 VII); white 16300, 16383 or 32800 (RAW-C); `ActiveArea` the full sensor; `DefaultCrop` the ARW's usable area |
| Identity | `Make` SONY, `Model` the body, `UniqueCameraModel` "Sony <model>" |
| Size | CFA lossless 26 to 66 MB, lossy 3 to 16 MB, linear 40 to 216 MB; embed adds the ARW |

## What this means for the plan

- The Sony route works from the maker note alone; the model string is the fallback (`docs/38` §4.1).
- A converter Sony DNG has distortion and chromatic aberration in its warp opcode and vignetting only in the Sony table; the one-source rule (§8.3) uses each for its kind.
- A linear or lossy output of a Sony body is demosaiced by the converter and goes through the matrix route (§4.3).
- ARW 6.0 bodies are reachable through a converter DNG.

## Four-colour cameras, run 50604617902 (2026-12-20)

`dng-convert.yml` takes two more inputs: `inputs_file` (the list of inputs; default `tools/dng-convert/inputs.json`) and `only_sets` (semicolon-separated option sets to run; default all). `tools/dng-convert/inputs-four-colour.json` lists four public CC0 files from RawDB (Sony DSC-F828 RGBE, Nikon E5700, Canon PowerShot G1 and Pro70, all CYGM). The run converted each with `-c` (four-colour mosaic) and `-l` (LinearRaw); all eight returned 0. Tag presence only, no matrix value:

- **`-l`:** raw IFD Photometric 34892, four 16-bit samples, lossless JPEG in 128 by 128 tiles, `WhiteLevel` for each plane. Not written: `CFAPlaneColor`, `CFAPattern`, `BlackLevel`, `ActiveArea`, any opcode list, `NoiseProfile`. IFD0: 4 by 3 `ColorMatrix1` and `2`, 3 by 4 `ForwardMatrix1` and `2`, `AnalogBalance` (4), calibration illuminants 17 and 21, `DefaultCrop`, `DNGPrivateData`; `AsShotNeutral` only for the G1; an RGB preview.
- **`-c`:** Photometric 32803, one sample, lossless JPEG; `CFAPlaneColor` and a `CFAPattern` of colour codes (not plane indices), the F828 with an `ActiveArea` whose left is odd.
- The planes of `-l` follow the sensor's colour order (RGBE for the F828, confirmed by plane means).
- The SDK (`dng_validate -2`) reads all four `-l` files; its stage 2 has four planes and our R1 equals it sample for sample.

## Limits

- Pixel equality between our DNG decode and the ARW decode (gate G2) is not run here; it needs the decoder of DN-06.
- Whether the converter's licence says anything about its output files is not assessed; the DNGs are never committed.
- One converter version (19.0), one runner image; the files of other versions may differ.
- The `-jxl` and `-dng1.7` options had no visible effect on the lossless CFA output; only `-lossy` wrote JPEG XL.
