//! Times Big-LaMa (`ym_ml::inpaint`) on a synthetic 512 px picture with a round hole: the load, and the best of N runs with the
//! time at the points the observer reports (the encoder `down2`, block 0, 8 and 17, `up0`, `head_in`, the end).
//! `cargo run -p ym-ml --release --example inpaint_time -- [runs] [side]` (defaults 3 runs, 512 px). The weights are
//! `data/models/inpaint/` (`tools/fetch/inpaint.sh`).

use std::path::Path;
use std::time::Instant;

use ym_ml::inpaint::InpaintNet;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let runs: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(3);
    let side: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(512);
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    let started = Instant::now();
    let net = InpaintNet::load_bundled(&root).expect("the weights (tools/fetch/inpaint.sh)");
    println!(
        "threads {}, load {:.2} s",
        rayon::current_num_threads(),
        started.elapsed().as_secs_f64()
    );
    let rgb: Vec<f32> = (0..side * side * 3)
        .map(|i| {
            let (x, y) = ((i / 3) % side, (i / 3) / side);
            (0.5 + 0.3 * ((x as f32 / 23.0).sin() * (y as f32 / 31.0).cos())
                + 0.05 * ((i % 3) as f32))
                .clamp(0.0, 1.0)
        })
        .collect();
    let r = side as f32 / 6.0;
    let hole: Vec<bool> = (0..side * side)
        .map(|p| {
            let (x, y) = (
                (p % side) as f32 - side as f32 / 2.0,
                (p / side) as f32 - side as f32 / 2.0,
            );
            x * x + y * y < r * r
        })
        .collect();
    let mut best: Option<(f64, Vec<(String, f64)>)> = None;
    for _ in 0..runs {
        let t0 = Instant::now();
        let mut marks: Vec<(String, f64)> = Vec::new();
        net.infer_observed(&rgb, &hole, side, &|| false, &mut |name, _, _| {
            marks.push((name.to_owned(), t0.elapsed().as_secs_f64()));
        })
        .expect("runs");
        let total = t0.elapsed().as_secs_f64();
        if best.as_ref().is_none_or(|b| total < b.0) {
            marks.push(("end".to_owned(), total));
            best = Some((total, marks));
        }
    }
    if let Some((total, marks)) = best {
        println!("{side} px, best of {runs}: {total:.2} s");
        let mut last = 0.0;
        for (name, t) in marks {
            println!("  {name:16} at {t:6.2} s (+{:.2})", t - last);
            last = t;
        }
    }
}
