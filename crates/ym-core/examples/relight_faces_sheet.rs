//! The face prior against the network alone, as pictures and numbers (`docs/36-relight.md` section 3.4, task RL-19). Local and
//! evaluation-only: for each JPEG it runs the surface network (MoGe-2) and the face models, makes the refined planes **twice**
//! (the network's normals alone, and with the face prior at `FACE_BLEND_WEIGHT`), lights each with the node's Directional light
//! (Exposure +1 EV through the key, which the oracle gives as `2^L` in linear light), and writes binary PPM tiles for a sheet
//! maker to assemble: `NAME.photo.ppm`, `NAME.nb.ppm` and `NAME.np.ppm` (the normals, `n * 0.5 + 0.5`), `NAME.lb.ppm` and
//! `NAME.lp.ppm` (lit), `NAME.diff.ppm` (the angle between the two normals, 0 to 30 degrees, black to white). It prints, per
//! photo, the mean angle inside the skin to the mesh for each, the mean shift, and how many faces were found. Nothing is committed.
//!
//! `cargo run --release -p ym-core --example relight_faces_sheet -- <data root> <out dir> <az> <el> <photo.jpg>...`

#![allow(clippy::needless_range_loop)]

use std::fs;
use std::io::Write as _;
use std::path::Path;

use rayon::prelude::*;
use ym_color::logc::logc4_encode;
use ym_color::mask::PhotoFrame;
use ym_color::mask_raster::{Area, PlaneJob};
use ym_color::relight::{Directional, Light, LightMap};
use ym_color::relight_face::face_raster;
use ym_color::relight_surface::{PlaneView, SurfaceModel, SurfacePicture, SurfacePlanes};
use ym_core::pipeline::FaceModel;
use ym_ml::normal::NormalNet;
use ym_retouch::face_topology::TRIANGLES;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

const LONG: usize = 1024;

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

fn shrink(w: usize, h: usize, rgb: &[u8], tw: usize, th: usize) -> Vec<u8> {
    let mut out = vec![0u8; tw * th * 3];
    for y in 0..th {
        let (y0, y1) = (y * h / th, ((y + 1) * h / th).max(y * h / th + 1).min(h));
        for x in 0..tw {
            let (x0, x1) = (x * w / tw, ((x + 1) * w / tw).max(x * w / tw + 1).min(w));
            for c in 0..3 {
                let (mut s, mut n) = (0u32, 0u32);
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        s += u32::from(rgb[(yy * w + xx) * 3 + c]);
                        n += 1;
                    }
                }
                out[(y * tw + x) * 3 + c] = (s / n.max(1)) as u8;
            }
        }
    }
    out
}

fn size_for(w: usize, h: usize) -> (usize, usize) {
    let s = (LONG as f64 / w.max(h) as f64).min(1.0);
    (
        ((w as f64 * s).round() as usize).max(1),
        ((h as f64 * s).round() as usize).max(1),
    )
}

fn srgb_decode(v: u8) -> f64 {
    let c = f64::from(v) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_encode(l: f64) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let c = if l <= 0.003_130_8 {
        12.92 * l
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (c * 255.0).round().clamp(0.0, 255.0) as u8
}

fn ppm(path: &Path, w: usize, h: usize, rgb: &[u8]) -> Fallible<()> {
    let mut f = fs::File::create(path)?;
    write!(f, "P6\n{w} {h}\n255\n")?;
    f.write_all(rgb)?;
    Ok(())
}

fn angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

fn main() -> Fallible<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 5 {
        return Err("usage: <data root> <out dir> <az> <el> <photo.jpg>...".into());
    }
    let (root, out_dir) = (Path::new(&args[0]), Path::new(&args[1]));
    let (az, el): (f64, f64) = (args[2].parse()?, args[3].parse()?);
    fs::create_dir_all(out_dir)?;
    let net = NormalNet::load(&root.join("models/normal"))?;
    let faces = FaceModel::probe_with(root, 60).ok_or("no face models in the data root")?;
    let light = Light::Directional(Directional {
        azimuth_deg: az,
        elevation_deg: el,
        softness: 20.0,
    });
    for path in &args[4..] {
        let name = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("photo")
            .to_owned();
        let (w0, h0, rgb0) = read_jpeg(Path::new(path))?;
        let (w, h) = size_for(w0, h0);
        let rgb = shrink(w0, h0, &rgb0, w, h);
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
        let guide: Vec<f64> = (0..w * h)
            .map(|i| {
                let l = [0, 1, 2].map(|c| srgb_decode(rgb[i * 3 + c]));
                logc4_encode((0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]).max(0.0))
            })
            .collect();
        let whole = Area::whole(w, h);
        let pos = move |x: usize, y: usize| {
            Some([(x as f64 + 0.5) / w as f64, (y as f64 + 0.5) / h as f64])
        };
        let refine = |with: Option<&ym_color::relight_surface::FaceRaster>| -> Fallible<(Vec<[f64; 3]>, Vec<f64>)> {
            let planes = SurfacePlanes::from_model(&out, with, 1)?;
            let set = planes.raster_set(None);
            let refined = set.planes(&PlaneJob {
                photo: PhotoFrame::new(w as f64, h as f64, 1.0),
                grown: whole,
                frame: whole,
                window: whole,
                position: &pos,
                guide: Some(&guide),
            });
            let view = PlaneView::of_refined(&refined, planes.f_tilde, planes.view().frame);
            let map = LightMap::new(&light, &view);
            let n: Vec<[f64; 3]> = (0..w * h).map(|i| view.normal(i)).collect();
            let l: Vec<f64> = (0..w * h)
                .into_par_iter()
                .map(|i| map.at(n[i], [0.0; 3], view.sky_at(i), None))
                .collect();
            Ok((n, l))
        };
        let (nb, lb) = refine(None)?;
        let (np, lp) = match raster.as_ref() {
            Some(r) => refine(Some(r))?,
            None => (nb.clone(), lb.clone()),
        };
        let lit = |l: &[f64]| -> Vec<u8> {
            (0..w * h)
                .flat_map(|i| {
                    let gain = (l[i]).exp2();
                    (0..3).map(move |c| (i, c, gain))
                })
                .map(|(i, c, gain)| srgb_encode(srgb_decode(rgb[i * 3 + c]) * gain))
                .collect()
        };
        let nmap = |n: &[[f64; 3]]| -> Vec<u8> {
            n.iter()
                .flat_map(|v| v.map(|c| ((c * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8))
                .collect()
        };
        let diff: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let g = (angle(nb[i], np[i]) / 30.0 * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                [g, g, g]
            })
            .collect();
        ppm(&out_dir.join(format!("{name}.photo.ppm")), w, h, &rgb)?;
        ppm(&out_dir.join(format!("{name}.nb.ppm")), w, h, &nmap(&nb))?;
        ppm(&out_dir.join(format!("{name}.np.ppm")), w, h, &nmap(&np))?;
        ppm(&out_dir.join(format!("{name}.lb.ppm")), w, h, &lit(&lb))?;
        ppm(&out_dir.join(format!("{name}.lp.ppm")), w, h, &lit(&lp))?;
        ppm(&out_dir.join(format!("{name}.diff.ppm")), w, h, &diff)?;
        // The angles inside the skin on the network's grid, to the mesh's normals (as `relight_faces_real`).
        let Some(r) = raster.as_ref() else {
            println!("{name}: {} face(s), no prior", list.len());
            continue;
        };
        let gb = SurfacePlanes::from_model(&out, None, 1)?;
        let gp = SurfacePlanes::from_model(&out, Some(r), 1)?;
        let (vb, vp) = (gb.view(), gp.view());
        let (mut n, mut sb, mut sp, mut ss) = (0usize, 0.0, 0.0, 0.0);
        for i in 0..out.width * out.height {
            let m = r.normal[i].map(f64::from);
            if r.skin[i] > 0.5 && m != [0.0; 3] {
                n += 1;
                sb += angle(vb.normal(i), m);
                sp += angle(vp.normal(i), m);
                ss += angle(vb.normal(i), vp.normal(i));
            }
        }
        let mean = |s: f64| if n == 0 { f64::NAN } else { s / n as f64 };
        println!(
            "{name}: {} face(s); skin {n} grid px; B to mesh {:.1} deg, B plus prior to mesh {:.1} deg, B to B plus prior {:.1} deg",
            list.len(),
            mean(sb),
            mean(sp),
            mean(ss)
        );
    }
    Ok(())
}
