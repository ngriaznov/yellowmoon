//! Writes the training crops of the prior fit of method G (`training/cfa_prior/fit.py`, `docs/38`
//! section 30): full-colour linear pictures from the public Sony raw files of `tools/fetch/samples.sh`.
//!
//! Each Bayer 2 by 2 block of the raw file becomes one pixel, red, the mean of the two greens and
//! blue, balanced with the file's as-shot white balance and scaled to `0..1` between black and white:
//! a full-colour picture of a real camera at half resolution. `CROPS` crops of 192 by 192 pixels are
//! taken from a fixed grid of positions, the textured ones (the largest variance of the luma) first.
//! The result is one little-endian `f32` file per raw file: `u32` count, `u32` width, `u32` height,
//! then the crops, each three planes (R, G, B) row-major. The files are training data, never committed.
//!
//! `CROP_BIN=n` bins `n` by `n` of those pixels again (default 1): the sensor's noise falls by `n`, and
//! the picture's statistics come closer to the clean, downsampled pictures the demosaic is judged on.
//!
//! ```text
//! cargo run -p ym-gpu --release --example cfa_prior_crops -- OUT_DIR file.ARW...
//! ```

use std::io::Write as _;
use std::path::PathBuf;

const SIDE: usize = 192;
const CROPS: usize = 12;

fn main() {
    let mut args = std::env::args().skip(1);
    let out_dir = PathBuf::from(args.next().expect("an output directory"));
    std::fs::create_dir_all(&out_dir).expect("create the output directory");
    for path in args {
        let path = PathBuf::from(path);
        let raw = match ym_raw::decode::decode(&path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{}: cannot decode: {e}", path.display());
                continue;
            }
        };
        let (pw, ph) = (raw.data.width(), raw.data.height());
        let (blk, wht) = (f64::from(raw.black[0]), f64::from(raw.white[0]));
        let wb = raw.wb_as_shot.unwrap_or([1024.0; 4]);
        let g = f64::from(wb[1]);
        let gains = [f64::from(wb[0]) / g, 1.0, f64::from(wb[3]) / g];
        let bin: usize = std::env::var("CROP_BIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|n| *n >= 1)
            .unwrap_or(1);
        let (bw, bh) = (pw / 2 / bin, ph / 2 / bin);
        let at = |x: usize, y: usize| match &raw.data {
            ym_raw::decode::Samples::U16(p) => f64::from(p.data[y * pw + x]),
            ym_raw::decode::Samples::F32(p) => f64::from(p.data[y * pw + x]),
        };
        // A pixel of the binned picture, balanced and normalised.
        let pixel = |x: usize, y: usize| -> [f32; 3] {
            let (mut r, mut gg, mut b) = (0.0, 0.0, 0.0);
            for sy in 0..bin {
                for sx in 0..bin {
                    let (rx, ry) = (2 * (x * bin + sx), 2 * (y * bin + sy));
                    r += at(rx, ry);
                    gg += 0.5 * (at(rx + 1, ry) + at(rx, ry + 1));
                    b += at(rx + 1, ry + 1);
                }
            }
            let n = (bin * bin) as f64;
            [
                ((r / n - blk) / (wht - blk) * gains[0]) as f32,
                ((gg / n - blk) / (wht - blk) * gains[1]) as f32,
                ((b / n - blk) / (wht - blk) * gains[2]) as f32,
            ]
        };
        // The grid of candidate crops; keep those that are not clipped or black, most textured first.
        let mut cands = Vec::new();
        let step = SIDE * 3 / 2;
        let mut y0 = SIDE / 2;
        while y0 + SIDE + SIDE / 2 <= bh {
            let mut x0 = SIDE / 2;
            while x0 + SIDE + SIDE / 2 <= bw {
                let mut sum = 0.0f64;
                let mut sum2 = 0.0f64;
                let mut hot = 0usize;
                for y in (y0..y0 + SIDE).step_by(3) {
                    for x in (x0..x0 + SIDE).step_by(3) {
                        let p = pixel(x, y);
                        let l = f64::from(0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]);
                        sum += l;
                        sum2 += l * l;
                        hot += usize::from(p.iter().any(|v| *v > 0.98));
                    }
                }
                let n = SIDE.div_ceil(3).pow(2) as f64;
                let mean = sum / n;
                let var = sum2 / n - mean * mean;
                if hot == 0 && mean > 0.03 && mean < 0.6 {
                    cands.push((var, x0, y0));
                }
                x0 += step;
            }
            y0 += step;
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        cands.truncate(CROPS);
        let mut bytes = Vec::new();
        for v in [cands.len() as u32, SIDE as u32, SIDE as u32] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for &(_, x0, y0) in &cands {
            for c in 0..3 {
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        bytes.extend_from_slice(&pixel(x0 + x, y0 + y)[c].to_le_bytes());
                    }
                }
            }
        }
        let name = path
            .file_stem()
            .map_or_else(|| "raw".into(), |s| s.to_string_lossy().into_owned());
        let dest = out_dir.join(format!("{name}.crops"));
        std::fs::File::create(&dest)
            .and_then(|mut f| f.write_all(&bytes))
            .expect("write the crops");
        println!(
            "{}: {} crops -> {}",
            path.display(),
            cands.len(),
            dest.display()
        );
    }
}
