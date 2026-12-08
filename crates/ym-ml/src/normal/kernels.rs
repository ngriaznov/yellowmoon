//! The numerical kernels of the MoGe-2 runtime: a packed product whose every output element is one fused multiply-add chain,
//! a vectorisable `exp`, the softmax and one attention head.
//!
//! # Determinism
//!
//! The depth and SAM 2 kernels (`sam2/kernels.rs`) avoid fused multiply-adds so that one source gives the same bits on every
//! instruction set. This network is four times the cost, and the unfused chain wastes half of the multiply-add units, so
//! these kernels use `f32::mul_add` instead, and that is deterministic as well: a fused multiply-add is correctly rounded, so
//! the hardware instruction (AVX2 with FMA, NEON) and the portable fallback (a software `fmaf`, slow, used only on a CPU
//! without FMA) give the same bits. The rest follows the same rule as the other kernels: every output element is one chain
//! `bias, then the inputs in index order` whatever the tile, the threads or the instruction set; sums that are not a product
//! use a fixed number of lanes in a fixed order, then `f64`.

use rayon::prelude::*;

use crate::sam2::kernels::{Act, NR, Packed, Residual, gelu, relu};

/// Rows of the register tile (six rows of two AVX2 registers: twelve accumulators).
const MR: usize = 6;

/// How the inputs of a product are laid out: `rows` output rows, whose inputs are `runs` runs of `run_len` values.
///
/// Output row `r` reads `a[r * ld + run * run_stride + i]` for `run < runs`, `i < run_len`, against weight row
/// `run * run_len + i`. A plain product is one run (`run_stride` 0). A 3 x 3 convolution of a padded map is three runs of
/// `3 * cin` values (one run per kernel row; the three taps of a row are contiguous), `ld` is `cin` (the next pixel) and
/// `run_stride` a row of the map.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Layout {
    /// Distance between the inputs of two consecutive output rows.
    pub ld: usize,
    /// Number of runs.
    pub runs: usize,
    /// Distance between the starts of two runs.
    pub run_stride: usize,
    /// Values in a run.
    pub run_len: usize,
}

impl Layout {
    /// One run of `k` values per row, rows `ld` apart.
    pub(crate) fn plain(k: usize, ld: usize) -> Self {
        Self {
            ld,
            runs: 1,
            run_stride: 0,
            run_len: k,
        }
    }

    /// The 3 x 3 convolution of a map of `cin` channels stored with rows of `padded_w` pixels.
    pub(crate) fn conv3(cin: usize, padded_w: usize) -> Self {
        Self {
            ld: cin,
            runs: 3,
            run_stride: padded_w * cin,
            run_len: 3 * cin,
        }
    }

    fn k(&self) -> usize {
        self.runs * self.run_len
    }

    /// The smallest input length that holds `m` rows.
    pub(crate) fn needed(&self, m: usize) -> usize {
        (m.saturating_sub(1)) * self.ld + (self.runs - 1) * self.run_stride + self.run_len
    }
}

/// One register tile: `R` rows against one panel. The chain of every element is the bias, then the inputs in order.
#[inline(always)]
fn micro<const R: usize>(
    a: &[f32],
    lay: &Layout,
    panel: &[f32],
    bias: &[f32],
) -> [[f32; NR]; R] {
    let mut acc = [[0.0f32; NR]; R];
    for row in &mut acc {
        row.copy_from_slice(&bias[..NR]);
    }
    let mut kw = 0;
    for run in 0..lay.runs {
        let base = run * lay.run_stride;
        let rows: [&[f32]; R] =
            std::array::from_fn(|r| &a[base + r * lay.ld..base + r * lay.ld + lay.run_len]);
        let wrun = &panel[kw * NR..(kw + lay.run_len) * NR];
        for (i, w) in wrun.chunks_exact(NR).enumerate() {
            for r in 0..R {
                let av = rows[r][i];
                for j in 0..NR {
                    acc[r][j] = av.mul_add(w[j], acc[r][j]);
                }
            }
        }
        kw += lay.run_len;
    }
    acc
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store<const R: usize>(
    acc: &[[f32; NR]; R],
    cols: usize,
    act: Act,
    res: Option<Residual<'_>>,
    row0: usize,
    col0: usize,
    out: &mut [f32],
    ldc: usize,
) {
    for (r, a) in acc.iter().enumerate() {
        let dst = &mut out[(row0 + r) * ldc + col0..][..cols];
        let src = res.map(|res| &res.data[(row0 + r) * res.ld + col0..][..cols]);
        match (act, src) {
            (Act::None, None) => dst.copy_from_slice(&a[..cols]),
            (Act::Relu, None) => {
                for (d, &v) in dst.iter_mut().zip(a) {
                    *d = relu(v);
                }
            }
            (Act::Gelu, None) => {
                for (d, &v) in dst.iter_mut().zip(a) {
                    *d = gelu(v);
                }
            }
            (Act::None, Some(s)) => {
                for ((d, &v), &s) in dst.iter_mut().zip(a).zip(s) {
                    *d = v + s;
                }
            }
            (Act::Relu, Some(s)) => {
                for ((d, &v), &s) in dst.iter_mut().zip(a).zip(s) {
                    *d = relu(v) + s;
                }
            }
            (Act::Gelu, Some(s)) => {
                for ((d, &v), &s) in dst.iter_mut().zip(a).zip(s) {
                    *d = gelu(v) + s;
                }
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tile<const R: usize>(
    a: &[f32],
    lay: &Layout,
    r0: usize,
    panel: &[f32],
    bias: &[f32],
    cols: usize,
    col0: usize,
    act: Act,
    res: Option<Residual<'_>>,
    out: &mut [f32],
    ldc: usize,
) {
    let acc = micro::<R>(&a[r0 * lay.ld..], lay, panel, bias);
    store::<R>(&acc, cols, act, res, r0, col0, out, ldc);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gemm_impl(
    a: &[f32],
    lay: &Layout,
    m: usize,
    w: &Packed,
    act: Act,
    res: Option<Residual<'_>>,
    out: &mut [f32],
    ldc: usize,
) {
    let k = w.k;
    for p in 0..w.n.div_ceil(NR) {
        let panel = &w.data[p * k * NR..(p + 1) * k * NR];
        let bias = &w.bias[p * NR..(p + 1) * NR];
        let cols = (w.n - p * NR).min(NR);
        let col0 = p * NR;
        let mut r0 = 0;
        while r0 + MR <= m {
            tile::<MR>(a, lay, r0, panel, bias, cols, col0, act, res, out, ldc);
            r0 += MR;
        }
        match m - r0 {
            0 => {}
            1 => tile::<1>(a, lay, r0, panel, bias, cols, col0, act, res, out, ldc),
            2 => tile::<2>(a, lay, r0, panel, bias, cols, col0, act, res, out, ldc),
            3 => tile::<3>(a, lay, r0, panel, bias, cols, col0, act, res, out, ldc),
            4 => tile::<4>(a, lay, r0, panel, bias, cols, col0, act, res, out, ldc),
            _ => tile::<5>(a, lay, r0, panel, bias, cols, col0, act, res, out, ldc),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
fn gemm_avx2(
    a: &[f32],
    lay: &Layout,
    m: usize,
    w: &Packed,
    act: Act,
    res: Option<Residual<'_>>,
    out: &mut [f32],
    ldc: usize,
) {
    gemm_impl(a, lay, m, w, act, res, out, ldc);
}

/// `out[r][c] = act(bias[c] + sum_i a[r][i] * w[i][c]) + res[r][c]` for `m` rows on the calling thread, with the inputs laid
/// out as `lay` says, `out` rows `ldc` apart (`w.n` values each).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm(
    a: &[f32],
    lay: &Layout,
    m: usize,
    w: &Packed,
    act: Act,
    res: Option<Residual<'_>>,
    out: &mut [f32],
    ldc: usize,
) {
    if m == 0 || w.n == 0 {
        return;
    }
    debug_assert_eq!(lay.k(), w.k);
    debug_assert!(a.len() >= lay.needed(m));
    debug_assert!(out.len() >= (m - 1) * ldc + w.n);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the CPU supports AVX2 and FMA (checked just above), the only requirements of `gemm_avx2`.
            unsafe { gemm_avx2(a, lay, m, w, act, res, out, ldc) };
            return;
        }
    }
    gemm_impl(a, lay, m, w, act, res, out, ldc);
}

/// [`gemm`] of `m` plain rows of `w.k` values over all the threads of the pool; `out` has `m` rows of `w.n`.
pub(crate) fn gemm_par(
    a: &[f32],
    m: usize,
    w: &Packed,
    act: Act,
    res: Option<Residual<'_>>,
    out: &mut [f32],
) {
    const ROWS_PER_TASK: usize = 48;
    let (k, n) = (w.k, w.n);
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(out.len(), m * n);
    if m == 0 || n == 0 {
        return;
    }
    out.par_chunks_mut(ROWS_PER_TASK * n)
        .enumerate()
        .for_each(|(i, chunk)| {
            let rows = chunk.len() / n;
            let r0 = i * ROWS_PER_TASK;
            let res = res.map(|r| Residual {
                data: &r.data[r0 * r.ld..],
                ld: r.ld,
            });
            gemm(
                &a[r0 * k..],
                &Layout::plain(k, k),
                rows,
                w,
                act,
                res,
                chunk,
                n,
            );
        });
}

// ---- exp and softmax ---------------------------------------------------------------------------

/// `e^x` for `x <= 0` (a softmax's shifted scores), with a relative error under 2e-7: Cephes' `expf` (the argument cut into
/// `n ln 2 + r`, a degree-5 polynomial of `r`, then the scale `2^n` put into the exponent), written with `mul_add` so that it
/// vectorises and gives the same bits everywhere. Below `-87.3` the result is a tiny number, not a denormal.
#[inline(always)]
pub(crate) fn exp_nonpositive(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    // ln 2 split so that n * LN2_HI is exact for the |n| <= 126 reached here.
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    const C: [f32; 6] = [
        1.987_569_15e-4,
        1.398_199_950_7e-3,
        8.333_451_907_3e-3,
        4.166_579_589_4e-2,
        1.666_666_545_9e-1,
        5.000_000_120_1e-1,
    ];
    let x = x.max(-87.3);
    let n = (x * LOG2E).round_ties_even();
    let r = (-n).mul_add(LN2_LO, (-n).mul_add(LN2_HI, x));
    let mut p = C[0];
    p = p.mul_add(r, C[1]);
    p = p.mul_add(r, C[2]);
    p = p.mul_add(r, C[3]);
    p = p.mul_add(r, C[4]);
    p = p.mul_add(r, C[5]);
    let y = p.mul_add(r * r, r) + 1.0;
    let scale = f32::from_bits(((n as i32 + 127) as u32) << 23);
    y * scale
}

/// The lanes of the partial sums of the softmax's denominator.
const SUM_LANES: usize = 16;

/// `s = exp(s * scale - max)` in place (the scores are scaled first) and the denominator: the sum of the exponentials in
/// [`SUM_LANES`] interleaved `f32` partial sums, added in lane order in `f64`.
pub(crate) fn exp_shifted_sum(s: &mut [f32], scale: f32) -> f64 {
    let mut max = f32::NEG_INFINITY;
    for v in s.iter() {
        let t = *v * scale;
        if t > max {
            max = t;
        }
    }
    let mut lanes = [0.0f32; SUM_LANES];
    let mut chunks = s.chunks_exact_mut(SUM_LANES);
    for c in &mut chunks {
        for (l, v) in lanes.iter_mut().zip(c) {
            let e = exp_nonpositive(*v * scale - max);
            *v = e;
            *l += e;
        }
    }
    for (l, v) in chunks.into_remainder().iter_mut().enumerate() {
        let e = exp_nonpositive(*v * scale - max);
        *v = e;
        lanes[l] += e;
    }
    lanes.iter().map(|&l| f64::from(l)).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn exp_shifted_sum_avx2(s: &mut [f32], scale: f32) -> f64 {
    exp_shifted_sum(s, scale)
}

fn softmax_numerators(s: &mut [f32], scale: f32) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 and FMA are supported (checked just above).
            return unsafe { exp_shifted_sum_avx2(s, scale) };
        }
    }
    exp_shifted_sum(s, scale)
}

// ---- attention ---------------------------------------------------------------------------------

/// The keys and values of one attention head, packed for [`attend`].
#[derive(Debug, Default)]
pub(crate) struct HeadKv {
    /// The keys transposed: the product `q . kt` gives the scores (`hd` inputs, `nk` outputs).
    kt: Packed,
    /// The values: `probabilities . vp` gives the output (`nk` inputs, `hd` outputs).
    vp: Packed,
    nk: usize,
}

impl HeadKv {
    /// Packs `nk` keys and values of `hd` values each; row `j` of `k` starts at `j * ldk` (the same for `v`).
    pub(crate) fn pack(
        k: &[f32],
        ldk: usize,
        v: &[f32],
        ldv: usize,
        nk: usize,
        hd: usize,
    ) -> Self {
        let mut kt = Packed::zeros(hd, nk);
        for j in 0..nk {
            let (panel, lane) = (j / NR, j % NR);
            for (d, &x) in k[j * ldk..j * ldk + hd].iter().enumerate() {
                kt.data[(panel * hd + d) * NR + lane] = x;
            }
        }
        let mut vp = Packed::zeros(nk, hd);
        for j in 0..nk {
            for (d, &x) in v[j * ldv..j * ldv + hd].iter().enumerate() {
                vp.data[((d / NR) * nk + j) * NR + d % NR] = x;
            }
        }
        Self { kt, vp, nk }
    }
}

/// One attention head for `nq` queries (`hd` values each, rows `ldq` apart): the scores against the packed keys, the softmax
/// with `scale`, then the weighted values into `out` (rows `ldo` apart). `scores` is scratch.
///
/// The probabilities are not normalised before the second product: the output is divided by the denominator after it (the
/// same value, `hd` divisions a query instead of `nk`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend(
    q: &[f32],
    ldq: usize,
    nq: usize,
    kv: &HeadKv,
    scale: f32,
    scores: &mut Vec<f32>,
    out: &mut [f32],
    ldo: usize,
) {
    let hd = kv.kt.k;
    let nk_pad = kv.nk.div_ceil(NR) * NR;
    scores.resize(nq * nk_pad, 0.0);
    gemm(
        q,
        &Layout::plain(hd, ldq),
        nq,
        &kv.kt,
        Act::None,
        None,
        scores,
        nk_pad,
    );
    let mut inv = Vec::with_capacity(nq);
    for row in scores.chunks_exact_mut(nk_pad) {
        let sum = softmax_numerators(&mut row[..kv.nk], scale);
        inv.push((1.0 / sum) as f32);
    }
    gemm(
        scores,
        &Layout::plain(kv.nk, nk_pad),
        nq,
        &kv.vp,
        Act::None,
        None,
        out,
        ldo,
    );
    for (r, &i) in inv.iter().enumerate() {
        for v in &mut out[r * ldo..r * ldo + hd] {
            *v *= i;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32 * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The definition: bias, then `mul_add` over the inputs in order.
    fn naive(a: &[f32], lay: &Layout, m: usize, wt: &[f32], n: usize, bias: &[f32]) -> Vec<f32> {
        let k = lay.k();
        let mut out = vec![0.0; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = bias[c];
                for i in 0..k {
                    let (run, j) = (i / lay.run_len, i % lay.run_len);
                    let x = a[r * lay.ld + run * lay.run_stride + j];
                    acc = x.mul_add(wt[c * k + i], acc);
                }
                out[r * n + c] = acc;
            }
        }
        out
    }

    #[test]
    fn the_product_is_the_chain_of_the_definition_bit_for_bit() {
        let mut rng = Lcg(7);
        let plain = |k, ld| Layout::plain(k, ld);
        let conv = Layout {
            ld: 4,
            runs: 3,
            run_stride: 40,
            run_len: 12,
        };
        for (m, n, lay) in [
            (1, 1, plain(1, 1)),
            (6, 16, plain(8, 8)),
            (13, 17, plain(33, 40)),
            (7, 31, plain(96, 96)),
            (100, 100, plain(150, 150)),
            (9, 48, conv),
        ] {
            let a = rng.vec(lay.needed(m) + 5);
            let k = lay.k();
            let wt = rng.vec(n * k);
            let bias = rng.vec(n);
            let want = naive(&a, &lay, m, &wt, n, &bias);
            let packed = Packed::from_nk(&wt, n, k, Some(&bias));
            let mut got = vec![f32::NAN; m * n];
            gemm(&a, &lay, m, &packed, Act::None, None, &mut got, n);
            assert_eq!(bits(&got), bits(&want), "m {m} n {n} k {k}");
            let mut generic = vec![f32::NAN; m * n];
            gemm_impl(&a, &lay, m, &packed, Act::None, None, &mut generic, n);
            assert_eq!(bits(&generic), bits(&want), "generic build, m {m} n {n}");
        }
    }

    #[test]
    fn the_parallel_product_cuts_nothing() {
        let mut rng = Lcg(9);
        let (m, n, k) = (150, 40, 70);
        let a = rng.vec(m * k);
        let wt = rng.vec(n * k);
        let bias = rng.vec(n);
        let packed = Packed::from_nk(&wt, n, k, Some(&bias));
        let want = naive(&a, &Layout::plain(k, k), m, &wt, n, &bias);
        let mut got = vec![0.0; m * n];
        gemm_par(&a, m, &packed, Act::None, None, &mut got);
        assert_eq!(bits(&got), bits(&want));
    }

    #[test]
    fn the_activation_and_the_residual_follow_the_product() {
        let mut rng = Lcg(3);
        let (m, n, k) = (9, 20, 12);
        let a = rng.vec(m * k);
        let wt = rng.vec(n * k);
        let bias = rng.vec(n);
        let res = rng.vec(m * n);
        let plain = naive(&a, &Layout::plain(k, k), m, &wt, n, &bias);
        let packed = Packed::from_nk(&wt, n, k, Some(&bias));
        for act in [Act::None, Act::Relu, Act::Gelu] {
            let mut got = vec![0.0; m * n];
            gemm(
                &a,
                &Layout::plain(k, k),
                m,
                &packed,
                act,
                Some(Residual { data: &res, ld: n }),
                &mut got,
                n,
            );
            for i in 0..m * n {
                let v = match act {
                    Act::None => plain[i],
                    Act::Relu => relu(plain[i]),
                    Act::Gelu => gelu(plain[i]),
                };
                assert_eq!(got[i].to_bits(), (v + res[i]).to_bits());
            }
        }
    }

    #[test]
    fn exp_is_accurate_over_the_softmax_range() {
        let mut worst = 0.0f64;
        let mut x = -87.0f32;
        while x <= 0.0 {
            let want = f64::from(x).exp();
            let got = f64::from(exp_nonpositive(x));
            worst = worst.max(((got - want) / want).abs());
            x += 0.0137;
        }
        assert!(worst < 3e-7, "worst relative error {worst:.2e}");
        assert_eq!(exp_nonpositive(0.0), 1.0);
        assert!(exp_nonpositive(-1000.0) < 1e-37);
        assert!(exp_nonpositive(f32::NEG_INFINITY) < 1e-37);
    }

    #[test]
    fn attention_matches_a_direct_evaluation() {
        let mut rng = Lcg(21);
        let (nq, nk, hd, ldq, ldk) = (5, 70, 64, 80, 70);
        let q = rng.vec(nq * ldq);
        let k = rng.vec(nk * ldk);
        let v = rng.vec(nk * ldk);
        let scale = 1.0 / (hd as f32).sqrt();
        let kv = HeadKv::pack(&k, ldk, &v, ldk, nk, hd);
        let mut out = vec![0.0; nq * hd];
        attend(&q, ldq, nq, &kv, scale, &mut Vec::new(), &mut out, hd);
        for i in 0..nq {
            let mut s: Vec<f64> = (0..nk)
                .map(|j| {
                    (0..hd)
                        .map(|d| f64::from(q[i * ldq + d]) * f64::from(k[j * ldk + d]))
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let max = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = s.iter().map(|x| (x - max).exp()).sum();
            for x in &mut s {
                *x = (*x - max).exp() / sum;
            }
            for d in 0..hd {
                let want: f64 = (0..nk).map(|j| s[j] * f64::from(v[j * ldk + d])).sum();
                assert!(
                    (f64::from(out[i * hd + d]) - want).abs() < 2e-6,
                    "query {i} channel {d}"
                );
            }
        }
    }
}
