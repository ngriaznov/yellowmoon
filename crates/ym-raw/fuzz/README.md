# ym-raw fuzz targets

`cargo-fuzz` project for the ARW container and the pixel decoders. It is its own workspace (nightly toolchain, not a
member of the root workspace). Property for every target: no panic and no unbounded allocation for
any input.

| Target | Exercises |
|---|---|
| `tiff_walker` | TIFF header, directory chains, SubIFD/EXIF/GPS pointers, every typed value reader, headerless directories with and without a value-offset bias |
| `sr2` | the pad cipher (twice is the identity), the decrypted SR2 parser, the encrypted-block path, level fitting |
| `probe` | the whole metadata probe: container, EXIF, maker note, SR2, raw IFD choice, storage checks, preview reader |
| `craw` | the cRAW block decoder and qstep map: arbitrary payload bytes and tone-curve knots, a short payload must be an error, a decoded block must be inside the curve and the qstep map the size of the image |
| `ljpeg` | the lossless JPEG decoder: headers, Huffman tables, restart intervals, predictors 1 to 7, point transform, subsampled components, the Sony 4:2:0 quirk; bounded by a sample budget |
| `ycbcr` | Lossless M and S: the fuzz input replaces the tile payload of a valid synthetic file (4:2:0, 4:2:2 or 4:4:4), decoded with both chroma modes |
| `decode_any` | `decode::decode_bytes` on arbitrary bytes: container, probe and every pixel decoder; a success has consistent sizes, a failure a typed error |
| `dng_probe` | the DNG probe (`dng::probe_bytes`, `dng::sniff`) and the ARW-shaped probe a DNG enters through: classic TIFF and BigTIFF walker, raw IFD choice, `CfaLayout`, levels, storage lists, colour tags, opcode and private-data blobs; a success describes a consistent file (gate G9 of `docs/38`) |
| `dng_decode` | `dng::decode_bytes` and `decode::decode_bytes` on a DNG: every decoder (uncompressed, lossless JPEG, Deflate and its predictors, lossy JPEG, JPEG XL) for every layout; a success has exactly `width * height * samples` samples (gate G9) |
| `raf_codec` | the decoder of the compressed RAF stream (`docs/39a`): either the input is the strip as it is, or the harness writes a sound header and size table and feeds the rest to the quantizers and bit streams, repeated to length; both mosaics, lossless and lossy (gate G7 of `docs/39`) |
| `raf_probe` | the RAF probe (`raf::probe_bytes`) and the common probe a RAF enters through: header, tag block, private TIFF directory, EXIF of the embedded JPEG; a success describes a consistent file (gate G7) |
| `raf_decode` | `decode::decode_bytes` on a RAF: the three uncompressed packings and the compressed stream; a success has at most eight samples per input byte. Run with `-malloc_limit_mb=64`, so that a small file that makes a large allocation fails |

```
rustup toolchain install nightly --profile minimal
cargo install cargo-fuzz

# seed the corpus with valid synthetic files (the corpus is git-ignored)
cargo run -p ym-raw --features testgen --example gen_seeds -- crates/ym-raw/fuzz/corpus/probe
cp crates/ym-raw/fuzz/corpus/probe/* crates/ym-raw/fuzz/corpus/tiff_walker/
# seeds for every decoder target at once (probe, tiff_walker, decode_any, ljpeg, craw, ycbcr)
cargo run -p ym-raw --features testgen --example gen_seeds -- --fuzz-root crates/ym-raw/fuzz/corpus

cd crates/ym-raw
cargo +nightly fuzz run tiff_walker -- -max_total_time=600 -dict=fuzz/dictionaries/tiff.dict
cargo +nightly fuzz run sr2        -- -max_total_time=600
cargo +nightly fuzz run probe      -- -max_total_time=600 -dict=fuzz/dictionaries/tiff.dict
cargo +nightly fuzz run craw       -- -max_total_time=600
cargo +nightly fuzz run ljpeg      -- -max_total_time=600
cargo +nightly fuzz run ycbcr      -- -max_total_time=600
cargo +nightly fuzz run decode_any -- -max_total_time=600 -dict=fuzz/dictionaries/tiff.dict
cargo +nightly fuzz run dng_probe  -- -max_total_time=600 -dict=fuzz/dictionaries/dng.dict
cargo +nightly fuzz run dng_decode -- -max_total_time=600 -dict=fuzz/dictionaries/dng.dict
# one thread: the pool's own work is not under test, and runs are about three times as fast
RAYON_NUM_THREADS=1 cargo +nightly fuzz run raf_codec -- -max_total_time=600 -dict=fuzz/dictionaries/raf.dict
RAYON_NUM_THREADS=1 cargo +nightly fuzz run raf_probe  -- -max_total_time=600 -dict=fuzz/dictionaries/raf.dict -malloc_limit_mb=64
RAYON_NUM_THREADS=1 cargo +nightly fuzz run raf_decode -- -max_total_time=600 -dict=fuzz/dictionaries/raf.dict -malloc_limit_mb=64
```

The DNG seeds are files of `testgen::dng::DngBuilder` (`gen_seeds` writes 48 random configurations, one file per layout of `docs/38` section 6.2, a Sony file with the `MakN` block, a lossy JPEG and a JPEG XL file; nothing is committed). The allocation ceiling is `-rss_limit_mb=2048`, as for every target. `cargo test -p ym-raw --test dng_mutation` is the same property on the stable toolchain: mutations of builder files through the same entry points, a counting allocator that fails a case that has 512 MiB requested at once, a watchdog that fails a case over 10 seconds (`YM_MUTATION_SECONDS` lengthens the run).

The nightly CI job (`fuzz` in `.github/workflows/ci.yml`, schedule only) runs each target for 10 minutes, one matrix entry per target, with the flags above plus `-rss_limit_mb=2048 -timeout=20`; it seeds the corpus with `gen_seeds`, continues from the previous night's corpus (cache) and uploads `fuzz/artifacts/<target>/` when a target crashes. `crates/ym-color/fuzz` (`cube_parse`, `look_json`) is in the same job.

 `cargo fuzz build` builds
every target at once; `cargo fuzz run` takes one target at a time. A crash is saved under
`fuzz/artifacts/<target>/`; turn it into a unit test in the crate before fixing it.
