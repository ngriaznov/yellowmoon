# cfa_prior: the prior of method G

Offline fit of the five numbers behind the generic demosaic (`docs/38-dng-input.md` section 6.4 and section 30).
Python is for this fit only: the app and the CLI never run it, and no picture or weight is committed. The output is one
line of constants, `Prior::FITTED` in `crates/ym-gpu/src/cpu/cfa_demosaic.rs`.

What is fitted: the three numbers `chroma_ratio`, `luma_len` and `chroma_len` of the stationary prior
`cov_c(d) = s_c^2 (exp(-d / len_c) + dc)` over the luminance and the two chrominances of the colour
(`L = Y`, `C1 = X / Xw - Y`, `C2 = Z / Zw - Y`). `noise` (1e-4, a ridge that keeps the solve well posed) and `dc`
(1e3, a large constant so that a flat colour passes exactly) are set, not fitted.

Data: full-colour crops of public Sony raw files (the CC0 samples of `tools/fetch/samples.sh`, 2 x 2 binned, white
balanced, normalised to 0..1, linear light), written by
`cargo run -p ym-gpu --release --example cfa_prior_crops -- OUT_DIR file.ARW...`. Kodak and McMaster
(`tools/fetch/demosaic-sets.sh`) are the evaluation of gate G13 and are never fitted.

```
python3 -I training/cfa_prior/fit.py OUT_DIR [--radius 5] [--encode linear|srgb] [--evaluate]
cargo run -p ym-gpu --release --example cfa_gate        # the numbers of G13 with the constants in Rust
```

The script repeats the synthesis (`FilterBank::synthesize`) and the application in numpy for Bayer, X-Trans, Quad
Bayer at full resolution, RGBE and CYGM, and maximises the mean PSNR of the five patterns by Nelder-Mead over the
logarithms of the three numbers. A quarter of the crops fit, half are held out and reported. The Rust code is the
reference; the script is the search.
