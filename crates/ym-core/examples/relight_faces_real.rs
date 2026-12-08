//! The face prior of the Relight node on real weights and a real portrait (`docs/36-relight.md` section 3.4, task RL-11): the
//! surface network (MoGe-2) and the face models run on a photo, and the mean angle inside the skin is reported between the
//! network's normals (B), the normals with the prior (B plus prior) and the mesh's own. Prints; asserts nothing.
//!
//! `cargo run --release -p ym-core --example relight_faces_real -- <data root> <photo.jpg>...` where the data root holds
//! `models/normal/` and `models/mediapipe/`. The photos are public files of `testdata/` and are not committed.

use std::path::Path;

use ym_color::relight_face::face_raster;
use ym_color::relight_surface::{SurfaceModel, SurfacePicture, SurfacePlanes, normal_of};
use ym_core::pipeline::FaceModel;
use ym_ml::normal::NormalNet;
use ym_retouch::face_topology::TRIANGLES;

/// The long edge the picture is made at, as the surface worker's (`OBJECT_PICTURE_PX`).
const LONG_EDGE: usize = 1024;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

fn read_jpeg(path: &Path) -> Fallible<(usize, usize, Vec<u8>)> {
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let bytes = std::fs::read(path)?;
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(&bytes), options);
    let rgb = dec
        .decode()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let info = dec.info().ok_or("no JPEG info")?;
    Ok((usize::from(info.width), usize::from(info.height), rgb))
}

/// A box-filter reduction to at most [`LONG_EDGE`] on the long side.
fn shrink(w: usize, h: usize, rgb: &[u8]) -> (usize, usize, Vec<u8>) {
    let k = (w.max(h) as f64 / LONG_EDGE as f64).max(1.0);
    let (nw, nh) = (
        ((w as f64 / k).round() as usize).max(1),
        ((h as f64 / k).round() as usize).max(1),
    );
    let mut out = vec![0u8; nw * nh * 3];
    for y in 0..nh {
        for x in 0..nw {
            let (x0, x1) = (
                (x as f64 * k) as usize,
                (((x + 1) as f64 * k) as usize)
                    .clamp(1, w)
                    .max((x as f64 * k) as usize + 1)
                    .min(w),
            );
            let (y0, y1) = (
                (y as f64 * k) as usize,
                (((y + 1) as f64 * k) as usize)
                    .max((y as f64 * k) as usize + 1)
                    .min(h),
            );
            for c in 0..3 {
                let mut s = 0u32;
                let mut n = 0u32;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        s += u32::from(rgb[(yy * w + xx) * 3 + c]);
                        n += 1;
                    }
                }
                out[(y * nw + x) * 3 + c] = (s / n.max(1)) as u8;
            }
        }
    }
    (nw, nh, out)
}

fn angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

fn main() -> Fallible<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = Path::new(args.first().ok_or("usage: <data root> <photo.jpg>...")?);
    let net = NormalNet::load(&root.join("models/normal"))?;
    // The floor is relaxed: the pictures are small public portraits, not 24 MP files.
    let faces = FaceModel::probe_with(root, 60).ok_or("no face models in the data root")?;
    for path in &args[1..] {
        let (w0, h0, rgb0) = read_jpeg(Path::new(path))?;
        let (w, h, rgb) = shrink(w0, h0, &rgb0);
        let out = net.run(
            &SurfacePicture {
                width: w,
                height: h,
                rgb: &rgb,
            },
            &|| false,
        )?;
        let list = faces.prior_faces(&rgb, w, h, (w0, h0))?;
        let raster = face_raster((out.width, out.height), (w, h), &TRIANGLES, &list);
        let b = SurfacePlanes::from_model(&out, None, 1)?;
        let Some(raster) = raster else {
            println!("{path}: {} faces, no prior", list.len());
            continue;
        };
        let bp = SurfacePlanes::from_model(&out, Some(&raster), 1)?;
        let (vb, vbp) = (b.view(), bp.view());
        let (mut n, mut sum_b, mut sum_bp, mut sum_shift, mut dimmed) =
            (0usize, 0.0, 0.0, 0.0, 0usize);
        for i in 0..out.width * out.height {
            dimmed += usize::from(bp.sky[i] > 0 && bp.sky[i] < 65535);
            let m = raster.normal[i].map(f64::from);
            if raster.skin[i] > 0.5 && m != [0.0; 3] {
                n += 1;
                sum_b += angle(vb.normal(i), m);
                sum_bp += angle(vbp.normal(i), m);
                sum_shift += angle(vb.normal(i), vbp.normal(i));
            }
        }
        let _ = normal_of;
        let mean = |s: f64| if n == 0 { f64::NAN } else { s / n as f64 };
        println!(
            "{path}: {} face(s); inside skin ({n} grid pixels): B to mesh {:.1} deg, B plus prior to mesh {:.1} deg, B to B plus prior {:.1} deg; {dimmed} eye/mouth pixels dimmed",
            list.len(),
            mean(sum_b),
            mean(sum_bp),
            mean(sum_shift),
        );
    }
    Ok(())
}
