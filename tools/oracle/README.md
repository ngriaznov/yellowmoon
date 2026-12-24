# Oracles

Test-only helpers that compare Yellowmoon with independent tools. Nothing here is linked into a
shipped crate or bundled in the app (`docs/14-licensing.md`): LibRaw (LGPL/CDDL), rawler (LGPL)
and ExifTool (Perl) run as separate programs, or, for rawler, from the excluded `oracle` crate.

| Tool | What it does |
|---|---|
| `rawpy_meta.py FILE [--pixels] [--thumb-tail N]` | Prints LibRaw's view of a file as one JSON object: make, model, ISO, shutter, aperture, raw size, CFA pattern, black and white levels, white balance, an SHA-256 of `raw_image`, and the tail of the extracted thumbnail. Needs `rawpy` (`pip install rawpy`). |
| `compare_metadata.py FILE_OR_DIR...` | Runs `ym info --json`, `rawpy_meta.py` and (optionally) ExifTool on each file and reports every field that differs. This is the M0-04 corpus gate. Exit 0 = no differences. |
| `rawpy_compare.py FILE --out RAW.bin` | Writes LibRaw's `raw_image` (undithered, the whole sensor, little-endian `u16`) and prints its levels as JSON. For Lossless M and S it writes LibRaw's pseudo-raw RGB (see below). |
| `libjpeg_dump.py FILE --out RAW.bin` | Decodes the Lossless L tiles with libjpeg (`pip install pylibjpeg-libjpeg numpy`), a third implementation that has nothing in common with LibRaw or rawler. Covers every predictor and restart interval. |
| `src/main.rs` (crate `oracle`) | `oracle --corpus DIR --report FILE` compares ym-raw's decode of every `*.ARW` with LibRaw, libjpeg (Lossless L) and rawler (in process) and writes a JSON report plus a table; `oracle dump FILE --out RAW.bin` writes our decode and a JSON sidecar (never committed). |
| `dng_compare.py OUT_DIR testdata/dng` | G1 of the DNG reader against LibRaw: samples, CFA colours, levels, orientation, crop. Reads what `cargo run -p ym-raw --release --example dng_dump -- --out OUT_DIR testdata/dng/*/*` wrote (`.u16` for integers, `.f32` in file units for floats and wide integers). Floating-point files are compared bit for bit in `f32` against tifffile with imagecodecs (needs `pip install tifffile imagecodecs`), or, where tifffile cannot unpredict the file (fp24 Deflate), against the stage-1 image of `dng_validate -1` (`YM_DNG_VALIDATE=/path/to/dng_validate`), and against LibRaw within 1.0 file unit; `test_dng_compare.py` tests that half on small generated TIFFs. `dng_libraw_samples.py` is the one-file helper of `crates/ym-raw/tests/dng_public.rs`. |
| `examples/dng_rawler.rs` (crate `oracle`) | G1 against rawler: `cargo run -p oracle --release --example dng_rawler -- testdata/dng/*/*`. Prints the samples compared per file and the differences, in two counts for a file with a `LinearizationTable` (rawler dithers it: its value lies within a step of the table entry, so the gate is rawler's value between the entry before and the entry after ours (the owner, 2026-12-19) and the run also prints the old one-sided count; `src/table_step.rs` holds the rule, tested), with its crop, levels and orientation next to ours, also counts them against the midpoint window and the half-step window at tolerance 0, 1 and 2 (`table_step.rs`; `docs/38` §33), and ends with `G1-RAWLER` tab-separated lines. `YM_RAWLER_DUMP=DIR` writes rawler's samples. Floating-point files are read and reported for information (rawler reads the six HDRMerge files bit for bit as ours; not gated, the float gate is `dng_compare.py`); files our reader refuses are listed and the run goes on. `dng_compare.py` gates on the visible crop (differences in masked margins are counted apart) and prints `G1-LIBRAW` lines. |
| `ci.sh` | What the CI `oracle` job runs (see below). |
| `test_compare_metadata.py` | Unit tests of `compare_metadata.py`'s command line (stdlib only; the `fetch-tools` CI job runs them): `python3 -I -m unittest discover -s tools/oracle` |

## The decoder oracle (M0-05)

```
cargo run -p ym-raw --features testgen --release --example gen_corpus -- testdata/oracle-synthetic
cargo run -p oracle --release -- --corpus testdata/oracle-synthetic --report oracle-synthetic.json
cargo run -p oracle --release -- --corpus testdata/real/files --report oracle-real.json   # real files, if any
```

Exit code 0: every comparison passed; 1: a pixel, level or white balance mismatch or a file we could not read; 2: LibRaw could not run (rawpy is missing) or a usage error. Options: `--no-libraw`, `--no-libjpeg`, `--no-rawler`, `--keep DIR` (keep LibRaw's dumps), `--python`, `--script`.

What counts as a pass, per variant:

| Variant | LibRaw 0.22.1 | rawler 0.8 |
|---|---|---|
| uncompressed 14-bit, packed 12-bit, ARW 1, Lossless L | identical samples, identical black, white and white balance | identical samples (ARW 1: its 8 extra rows are dropped; its white level is not compared) |
| cRAW | identical samples and levels (cRAW is exact in LibRaw) | within rawler's dither window: `base + ((delta * r + 1024) >> 12)`, `r` in 0..2048, around the undithered value; `delta` is the curve step per code |
| Lossless M and S | identical to its pseudo-raw RGB (`sony_ycbcr_load_raw`) when decoded with replicated chroma and the white balance left in; black 1024 and maximum 17536 equal | information only (its matrix and chroma interpolation differ) |
| Lossless L | also libjpeg: identical samples | |

Differences that are the oracle's, not ours, are reported as `oracle_error` or `informational`, never as mismatches: LibRaw does not read 4:4:4 M/S, restart intervals of more than one row with a two-dimensional predictor, or a Lossless L file of a model that is not `ILCE-1`, `ILCE-7*` or `ILCE-9*`; it takes a file with exactly four tile offsets for a Sinar 4-shot file; it keeps 14-bit-scale levels for 12-bit words. rawler assumes 512 x 512 tiles that cover the image and predictor 1 without restarts, and panics otherwise. LibRaw 0.22.1 reaches its YCbCr loader only for Compression 6, so `rawpy_compare.py` decodes a temporary copy of an M/S file with that one value changed (`"input_patched": true`).

### Conventions that differ between the tools

- **cRAW and the 14-bit scale.** LibRaw 0.22.1 (`sony_arw2_load_raw`) and rawler return the tone-curve output unshifted: `curve[code << 1]`, on the 14-bit scale of the other ARW modes (black 512; the white level is the SR2 value, 15360 on the real files; values up to 17204 are legal and not clamped). The 12-bit scale of dcraw and old LibRaw releases (`>> 2`, black 128, white 4095) is not used by either. ym-raw returns the same numbers, so for cRAW the samples, black and white are compared for equality with LibRaw (`raw_image`; LibRaw does not dither). rawler adds a dither of up to about a quarter of the local curve step, so against rawler cRAW is compared inside that window (`base + ((delta * r + 1024) >> 12)`, `r` in 0..2048). Six real cRAW files confirm both statements.
- **Lossless M and S against LibRaw.** The file holds white-balanced, demosaiced, chroma-subsampled YCbCr. LibRaw's `raw_image` for it is already RGB (`sony_ycbcr_load_raw`: replicated chroma, BT.601 `ycc2rgb`, black 1024, maximum 17536, white balance still in the data). ym-raw's shipped default differs on purpose (linear chroma, white balance divided out, camera RGB). The oracle therefore decodes ours with `ChromaUpsampling::Replicate` and `undo_white_balance: false` for the comparison, which must be bit-identical; `oracle dump --replicate-chroma --keep-white-balance` writes that variant, and a plain `oracle dump` writes the shipped default. Whether LibRaw's scale and ceiling match a real camera is not verified: no real M or S file was available (HUMAN, `docs/04`).

The CI job (`oracle` in `.github/workflows/ci.yml`; it runs on every push and pull request and on the nightly schedule) installs ExifTool
(`libimage-exiftool-perl`), rawpy, numpy and pylibjpeg-libjpeg and runs `tools/oracle/ci.sh`. The script refuses to run without any of
them: with `YM_REQUIRE_ORACLE=1` a missing oracle is a failure and not a skipped test. It also needs Rust. The `oracle` binary alone skips the
libjpeg column when the module is missing. The nightly run adds the real corpus once `tools/fetch/samples.sh` can fill it.

```
pip install rawpy numpy pylibjpeg-libjpeg
tools/oracle/ci.sh                      # synthetic corpus, the Rust oracle tests (LibRaw and ExifTool, and `cargo test -p oracle`), then testdata/arw if it holds *.ARW files
ORACLE_OUT=out tools/oracle/ci.sh --synthetic    # synthetic corpus only; reports go to out/ (default: the current folder)
```

The script sets `YM_REQUIRE_ORACLE=1`, regenerates `testdata/oracle-synthetic`, writes `oracle-synthetic.json` and (with a real corpus) `oracle-report.json`, and exits with the code of `oracle`.
The synthetic corpus is 48 files: ARW 1, packed 12-bit, 12-bit and 14-bit uncompressed, cRAW, Lossless L (every predictor, restart intervals, three tile sizes, partial tiles, skewed Huffman tables) and Lossless M/S (4:2:0, 4:2:2, 4:4:4), on several bodies.

Rust integration tests that use the same oracles on synthetic files:

- `crates/ym-raw/tests/oracle_decode.rs` (pixels of every decoder variant against LibRaw; skips without `python3` + `rawpy`; its ignored test `real_files_match_libraw` runs on `testdata/real/files` and `testdata/arw`: `cargo test -p ym-raw --test oracle_decode --release -- --ignored`)
- `tools/oracle/tests/report.rs` (the `oracle` binary: reports, `dump`, the rawler and LibRaw comparisons)
- `crates/ym-raw/tests/oracle_libraw.rs` (skips without `python3` + `rawpy`)
- `crates/ym-raw/tests/oracle_exiftool.rs` (skips without ExifTool; set `YM_EXIFTOOL` to the path of
  an `exiftool` script from a clone of github.com/exiftool/exiftool to run it with `perl`)

`YM_REQUIRE_ORACLE=1` turns a skip into a failure (the `oracle` CI job sets it through `ci.sh`; the `dng` job sets it for `oracle_exiftool`).

```
# synthetic files, then compare
cargo run -p ym-raw --features testgen --example gen_arw -- ILCE-7RM4 128 96 /tmp/a.ARW iso=800
cargo build -p ym-cli
python3 tools/oracle/compare_metadata.py --report /tmp/report.json /tmp/a.ARW   # --ym PATH selects the binary (default target/debug/ym)
```

## The RAF oracle (docs/39, RF-G1 and RF-G2)

`tools/oracle/raf_ci.sh [ci|all]` runs on the public files of `tools/fetch/raf-samples.sh`, which must be there: it verifies their
SHA-256 (a missing file fails), compares every sample, black level, white balance, mosaic, crop and orientation with LibRaw
(`raf_compare.py` with `examples/raf_dump` of `ym-raw`), the samples with rawler (`examples/raf_rawler.rs`) and runs
`ym-raw`'s `raf_real` test with `YM_REQUIRE_RAF=1`. The `oracle` CI job runs it with the set `ci` on every push and pull request
and with `all` on the nightly schedule. `raf_compare.py` covers the compressed files that `tests/raf_codec_files.rs` compares,
so the job does not write that test's reference files.

```
tools/fetch/raf-samples.sh
tools/oracle/raf_ci.sh
```

## Real files without the corpus

While `testdata/arw` is empty (the corpus hosts are unreachable from the build machine), nine real ARW
files are available from public GitHub repositories. `tools/fetch/real-eval.sh` fetches them at pinned
commits into `testdata/real/files` (the local-evaluation tier; licences and sources in `tools/fetch/README.md`
and `docs/validation-data.md`). Use them for local evaluation only: never commit them, never copy them
elsewhere, never use them in CI (the script refuses to run there).


Result (M0-05): all nine decode; eight are bit-identical to LibRaw 0.22.1 (six cRAW, one Lossless L, one
14-bit uncompressed), the ninth (ARW 1) too after its extra rows are dropped; the Lossless L file is also
bit-identical to libjpeg and rawler; the six cRAW files are inside rawler's dither window. They caught
three defects in the container reader that the synthetic files could not (docs/04): the maker note has
no `SONY DSC` header, cRAW says BitsPerSample 12 and the first-thumbnail choice. ISO differs by design: ours is
the camera's measured `SonyISO`, LibRaw's is the nominal EXIF value (the ILCE-9 dump in lclevy/sony_raw: 2619 against 2500), so the
script allows a third of a stop.
