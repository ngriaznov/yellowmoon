//! Times the decoder of the compressed RAF stream on real files.
//!
//! `cargo run --release -p ym-raw --example raf_codec_bench -- THREADS RUNS FILE.RAF...`

#[path = "../tests/raf_strip/mod.rs"]
mod raf_strip;

use std::hint::black_box;
use std::time::Instant;

use ym_raw::raf::codec::decode;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let threads = args.next().ok_or("THREADS RUNS FILE...")?.parse()?;
    let runs: usize = args.next().ok_or("THREADS RUNS FILE...")?.parse()?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    for path in args {
        let file = std::fs::read(&path)?;
        let (strip, params) = raf_strip::strip_of(&file).ok_or("not a compressed RAF")?;
        let mut best = f64::INFINITY;
        for _ in 0..runs.max(1) {
            let start = Instant::now();
            black_box(pool.install(|| decode(black_box(strip), &params))?);
            best = best.min(start.elapsed().as_secs_f64());
        }
        let megapixels = (params.width * params.height) as f64 / 1e6;
        println!(
            "{path}: {megapixels:.1} MP, {threads} threads, {:.0} ms, {:.0} MP/s",
            best * 1e3,
            megapixels / best
        );
    }
    Ok(())
}
