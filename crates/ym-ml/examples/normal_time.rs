//! Times MoGe-2 ViT-S normal on a synthetic picture of the given size at several token counts (best of N runs), with the time
//! of each part. `cargo run -p ym-ml --release --example normal_time -- [tokens,...] [runs] [width] [height]`
//! (defaults `3600,2500,1800,1200`, 3 runs, 512 x 341). The weights are `data/models/normal/`.

use std::path::Path;
use std::time::Instant;

use ym_ml::normal::NormalNet;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let tokens: Vec<usize> = args.first().map_or_else(
        || vec![3600, 2500, 1800, 1200],
        |s| s.split(',').filter_map(|t| t.parse().ok()).collect(),
    );
    let runs: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);
    let w: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let h: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(341);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let net = NormalNet::load_bundled(&root).expect("the weights (tools/fetch/normal.sh)");
    let rgb: Vec<f32> = (0..w * h * 3)
        .map(|i| {
            let (x, y) = ((i / 3) % w, (i / 3) / w);
            ((x as f32 / w as f32) * 0.6 + (y as f32 / h as f32) * 0.3 + 0.1 * ((i % 3) as f32))
                .clamp(0.0, 1.0)
        })
        .collect();
    println!("threads {}", rayon::current_num_threads());
    for t in tokens {
        let mut best = f64::MAX;
        let mut parts = None;
        for _ in 0..runs {
            let started = Instant::now();
            let (maps, timings) = net.infer_timed(&rgb, w, h, t).expect("runs");
            let secs = started.elapsed().as_secs_f64();
            if secs < best {
                best = secs;
                parts = Some((maps.base_h, maps.base_w, timings));
            }
        }
        let (bh, bw, tm) = parts.expect("at least one run");
        println!(
            "tokens {t} (grid {bh} x {bw}): best of {runs} {best:.2} s (encoder {:.2}, neck {:.2}, heads {:.2}, post {:.2})",
            tm.encoder, tm.neck, tm.heads, tm.post
        );
    }
}
