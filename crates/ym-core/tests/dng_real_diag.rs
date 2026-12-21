//! Diagnostic, not a gate (docs/38 section 36): device against CPU per file, where the differences are, and whether they are
//! knife-edge values (the CPU's own range under settings nudged by 1e-5 of their range, the rule of `judge_view` in
//! `any_graph.rs`). `YM_DIAG_FILES=a.ARW:b.dng cargo test -p ym-core --release --test dng_real_diag -- --nocapture`, with
//! `WGPU_BACKEND=vulkan` on lavapipe. Without the variable the test returns at once. Slow: ten full-size renders per file.
mod common;

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use common::nudge::{COMBINED_NUDGES, NUDGE_SEED, nudge_leaves, set_number};
use common::{base_env, settle};
use ym_color::display::OutputTarget;
use ym_core::app::gpu::GpuStages;
use ym_core::pipeline::{FullImage, FullRequest, FullTarget, PhotoSource, RenderOptions, Renderer};
use ym_core::session::{OpenOptions, Session};
use ym_core::settings::DevelopSettings;
use ym_gpu::device::{Gpu, GpuConfig};
use ym_gpu::queue::CancelToken;
use ym_raw::testgen::SplitMix64;

fn say(s: &str) {
    let _ = writeln!(std::io::stderr(), "{s}");
}

fn renderer(gpu: Option<&Arc<Gpu>>) -> Renderer {
    Renderer::new(
        Arc::new(ym_core::pipeline::NeutralOnly),
        RenderOptions {
            gpu: gpu.map(Arc::clone),
            gpu_stages: GpuStages::ALL,
            gpu_strict: gpu.is_some(),
            full_tile_px: 1024,
            ..RenderOptions::default()
        },
    )
    .expect("render thread")
}

fn full(r: &Renderer, src: &PhotoSource) -> FullImage {
    r.render_full(
        src,
        &FullRequest {
            target: FullTarget::DisplayLinear(OutputTarget::Srgb),
        },
        &CancelToken::new(),
    )
    .expect("render")
}

#[test]
fn diag() {
    let Ok(list) = std::env::var("YM_DIAG_FILES") else {
        return;
    };
    let gpu = Arc::new(Gpu::start(GpuConfig::default()).expect("gpu"));
    for path in list.split(':').map(PathBuf::from) {
        let session = Session::new(base_env());
        let out = session.open(std::slice::from_ref(&path), OpenOptions::default());
        settle(&session);
        let id = out.added[0];
        let view = session.view(id).expect("view");
        let raw = session.raw_image(id).expect("raw");
        let src = PhotoSource::from_view(&view, raw);
        let cpu = renderer(None);
        let dev = renderer(Some(&gpu));
        let a = full(&cpu, &src);
        let b = full(&dev, &src);
        let n = a.rgb.len();
        let w = a.width;
        let d: Vec<f32> = a
            .rgb
            .iter()
            .zip(&b.rgb)
            .map(|(x, y)| (x - y).abs())
            .collect();
        let max = d.iter().cloned().fold(0.0f32, f32::max);
        let o2 = d.iter().filter(|v| **v > 2e-3).count();
        let o1 = d.iter().filter(|v| **v > 1e-3).count();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        say(&format!(
            "[DIAG] {name}: {w}x{} max {max:.3e}, over 2e-3 {o2}, over 1e-3 {o1} of {n}",
            a.height
        ));
        if o1 == 0 {
            continue;
        }
        // where: CPU value classes and local gradient
        let (mut hi_cnt, mut edge_cnt, mut blocks) =
            (0usize, 0usize, std::collections::BTreeSet::new());
        let mut worst: Vec<(f32, usize)> = Vec::new();
        for (i, v) in d.iter().enumerate() {
            if *v > 1e-3 {
                let px = i / 3;
                let (x, y) = (px % w, px / w);
                blocks.insert((x / 64, y / 64));
                let c = a.rgb[i];
                if c > 0.5 {
                    hi_cnt += 1;
                }
                let at = |xx: usize, yy: usize| {
                    a.rgb[3 * (yy.min(a.height - 1) * w + xx.min(w - 1)) + i % 3]
                };
                let g = (at(x + 1, y) - at(x.saturating_sub(1), y))
                    .abs()
                    .max((at(x, y + 1) - at(x, y.saturating_sub(1))).abs());
                if g > 0.02 {
                    edge_cnt += 1;
                }
            }
            if *v > 2e-3 {
                worst.push((*v, i));
            }
        }
        worst.sort_by(|p, q| q.0.total_cmp(&p.0));
        say(&format!(
            "[DIAG] {name}: over 1e-3: {hi_cnt} on CPU values above 0.5, {edge_cnt} where the CPU gradient is above 0.02, in {} of {} 64-px blocks",
            blocks.len(),
            w.div_ceil(64) * a.height.div_ceil(64)
        ));
        for (v, i) in worst.iter().take(4) {
            let px = i / 3;
            say(&format!(
                "[DIAG] {name}:   worst at x {} y {} ch {}: cpu {:.5} device {:.5} d {:.2e}",
                px % w,
                px / w,
                i % 3,
                a.rgb[*i],
                b.rgb[*i],
                v
            ));
        }
        // nudged CPU range
        let doc = serde_json::to_value(&src.settings).expect("json");
        let leaves = nudge_leaves(&doc);
        let mut lo = a.rgb.clone();
        let mut hi = a.rgb.clone();
        let mut rng = SplitMix64(NUDGE_SEED);
        let mut renders = 0;
        for _ in 0..COMBINED_NUDGES {
            let mut nd = doc.clone();
            for leaf in &leaves {
                let s = if rng.below(2) == 0 { 1.0 } else { -1.0 };
                set_number(&mut nd, &leaf.at, leaf.nudged(s));
            }
            let Some(valid) = serde_json::from_value::<DevelopSettings>(nd)
                .ok()
                .and_then(|s| s.validated().ok())
            else {
                continue;
            };
            let m = full(&cpu, &src.with_settings(valid.0));
            if m.rgb.len() != n {
                continue;
            }
            renders += 1;
            for (i, v) in m.rgb.iter().enumerate() {
                lo[i] = lo[i].min(*v);
                hi[i] = hi[i].max(*v);
            }
        }
        let mut inside2 = 0usize; // over 2e-3 and device inside CPU's range
        let mut outside_max = 0.0f32;
        let mut outside_over = 0usize;
        let mut wide = 0usize; // CPU's range wider than 1e-3
        for i in 0..n {
            if hi[i] - lo[i] > 1e-3 {
                wide += 1;
            }
            if d[i] > 2e-3 {
                let out = (lo[i] - b.rgb[i]).max(b.rgb[i] - hi[i]).max(0.0);
                if out == 0.0 {
                    inside2 += 1
                } else {
                    outside_over += 1
                }
                outside_max = outside_max.max(out);
            }
        }
        say(&format!(
            "[DIAG] {name}: {} leaves, {renders} nudged CPU renders; CPU range wider than 1e-3 at {wide} values; of {o2} values over 2e-3: {inside2} with the device inside the CPU's nudged range, {outside_over} outside, farthest outside by {outside_max:.2e}",
            leaves.len()
        ));
    }
}
