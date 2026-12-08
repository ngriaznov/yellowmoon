//! MoGe's own validity mask (the sky plane) against the far group of its own depth, as `docs/36` section 12 item 45 asks RL-19 to
//! compare with the depth map's far group. **Local and evaluation-only.** Stand-in: the Depth Anything V2 weights are not on the
//! machine this ran on, so the "far group" is the network's own depth over the median of the pixels the mask keeps, above a cut. Prints per
//! photo the share of sky, the share of far pixels, how much of the sky is far and how much of the far group is sky, and writes a
//! PPM tile (red: sky and far, yellow: sky not far, blue: far but kept by the mask) per photo.
//!
//! `cargo run --release -p ym-core --example relight_mask_far -- <data root> <out dir> <far rho> <photo.jpg>...`

use std::fs;
use std::io::Write as _;
use std::path::Path;

use ym_color::relight_surface::{SurfaceModel, SurfacePicture, SurfacePlanes};
use ym_ml::normal::NormalNet;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

fn read_jpeg(path: &Path) -> Fallible<(usize, usize, Vec<u8>)> {
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let bytes = fs::read(path)?;
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(&bytes), options);
    let rgb = dec
        .decode()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let info = dec.info().ok_or("no JPEG info")?;
    Ok((usize::from(info.width), usize::from(info.height), rgb))
}

fn main() -> Fallible<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        return Err("usage: <data root> <out dir> <far rho> <photo.jpg>...".into());
    }
    let net = NormalNet::load(&Path::new(&args[0]).join("models/normal"))?;
    let out_dir = Path::new(&args[1]);
    fs::create_dir_all(out_dir)?;
    let far: f64 = args[2].parse()?;
    for path in &args[3..] {
        let name = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("p");
        let (w, h, rgb) = read_jpeg(Path::new(path))?;
        let out = net.run(
            &SurfacePicture {
                width: w,
                height: h,
                rgb: &rgb,
            },
            &|| false,
        )?;
        let planes = SurfacePlanes::from_model(&out, None, 1)?;
        let n = planes.width * planes.height;
        // The raw depth of every pixel (the model gives one for the sky too) over the median of the pixels the mask keeps.
        let z = |i: usize| f64::from(out.points[i][2]);
        let mut kept: Vec<f64> = (0..n)
            .filter(|&i| out.mask[i] >= 0.5 && z(i) > 0.0)
            .map(z)
            .collect();
        kept.sort_by(f64::total_cmp);
        let med = kept
            .get(kept.len().saturating_sub(1) / 2)
            .copied()
            .unwrap_or(1.0);
        let (mut sky, mut farn, mut both, mut near_sky) = (0usize, 0usize, 0usize, 0usize);
        let mut tile = vec![0u8; n * 3];
        for i in 0..n {
            let is_sky = out.mask[i] < 0.5;
            let is_far = z(i) > far * med || (z(i).is_nan());
            sky += usize::from(is_sky);
            farn += usize::from(is_far);
            both += usize::from(is_sky && is_far);
            near_sky += usize::from(is_sky && !is_far);
            let (x, y) = (i % planes.width, i / planes.width);
            let src = ((y * h / planes.height) * w + x * w / planes.width) * 3;
            for c in 0..3 {
                let v = f64::from(rgb[src + c]);
                // Red: sky and far; yellow: sky but not far; blue: far but kept by the mask.
                let tint = match (is_sky, is_far) {
                    (true, true) => [1.0, 0.0, 0.0],
                    (true, false) => [1.0, 1.0, 0.0],
                    (false, true) => [0.0, 0.3, 1.0],
                    _ => [0.0, 0.0, 0.0],
                };
                tile[i * 3 + c] = if is_sky || is_far {
                    (v * 0.45 + 255.0 * 0.55 * tint[c]) as u8
                } else {
                    v as u8
                };
            }
        }
        let mut f = fs::File::create(out_dir.join(format!("{name}.ppm")))?;
        write!(f, "P6\n{} {}\n255\n", planes.width, planes.height)?;
        f.write_all(&tile)?;
        let pct = |a: usize, b: usize| {
            if b == 0 {
                f64::NAN
            } else {
                100.0 * a as f64 / b as f64
            }
        };
        println!(
            "{name}: sky (mask < 0.5) {:.1} %, far (depth > {far} x median) {:.1} %; of the sky, far {:.0} %; of the far group, sky {:.0} %; sky that is not far {:.1} % of the photo",
            pct(sky, n),
            pct(farn, n),
            pct(both, sky),
            pct(both, farn),
            pct(near_sky, n)
        );
    }
    Ok(())
}
