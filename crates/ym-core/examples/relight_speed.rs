//! Timings of the Relight node's CPU pieces (`docs/36-relight.md` section 10, task RL-19). Local and evaluation-only. For one JPEG:
//! the surface network at the default tokens, the planes on the grid, the refined planes at 1 MP and 6 MP, the light map on those
//! (all cores, and one core), and the visibility plane `v` at Radius 20 on the grid. Each is run `reps` times and the least time is
//! printed, with the load average at the start and the end, because other jobs on the machine move every number.
//!
//! `cargo run --release -p ym-core --example relight_speed -- <data root> <reps> <photo.jpg>`

use std::fs;
use std::path::Path;
use std::time::Instant;

use ym_color::logc::logc4_encode;
use ym_color::mask::PhotoFrame;
use ym_color::mask_raster::{Area, PlaneJob};
use ym_color::relight::{Directional, Light, Point, light_map};
use ym_color::relight_occlusion::visibility;
use ym_color::relight_surface::{PlaneView, SurfaceModel, SurfacePicture, SurfacePlanes};
use ym_ml::normal::NormalNet;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

fn load() -> String {
    fs::read_to_string("/proc/loadavg")
        .map(|s| s.split_whitespace().take(3).collect::<Vec<_>>().join(" "))
        .unwrap_or_default()
}

fn best<T>(reps: usize, mut f: impl FnMut() -> T) -> (f64, T) {
    let mut least = f64::INFINITY;
    let mut last = None;
    for _ in 0..reps {
        let t = Instant::now();
        let v = f();
        least = least.min(t.elapsed().as_secs_f64() * 1000.0);
        last = Some(v);
    }
    (least, last.expect("reps is at least 1"))
}

fn main() -> Fallible<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: <data root> <reps> <photo.jpg>".into());
    }
    let reps: usize = args[1].parse::<usize>()?.max(1);
    use zune_jpeg::JpegDecoder;
    use zune_jpeg::zune_core::bytestream::ZCursor;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let bytes = fs::read(&args[2])?;
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut dec = JpegDecoder::new_with_options(ZCursor::new(&bytes), options);
    let rgb = dec.decode().map_err(|e| format!("{e}"))?;
    let info = dec.info().ok_or("no JPEG info")?;
    let (w, h) = (usize::from(info.width), usize::from(info.height));
    println!("photo {w} x {h}; load average at the start: {}", load());
    let net = NormalNet::load(&Path::new(&args[0]).join("models/normal"))?;
    let pic = SurfacePicture {
        width: w,
        height: h,
        rgb: &rgb,
    };
    let (ms, out) = best(reps, || net.run(&pic, &|| false));
    let out = out?;
    println!(
        "surface network, {w} x {h} picture, grid {} x {}: {ms:.0} ms (best of {reps})",
        out.width, out.height
    );
    let (ms, planes) = best(reps, || SurfacePlanes::from_model(&out, None, 1));
    let planes = planes?;
    let mp_grid = (planes.width * planes.height) as f64 / 1e6;
    println!("planes on the grid ({:.2} MP): {ms:.0} ms", mp_grid);
    let (ms, vis) = best(reps, || visibility(&planes.view(), 20.0, 4));
    println!(
        "visibility plane v, Radius 20, 4 threads, on the grid: {ms:.0} ms ({:.0} ms per MP)",
        ms / mp_grid
    );
    let (ms1, _) = best(reps, || visibility(&planes.view(), 20.0, 1));
    println!(
        "visibility plane v, 1 thread: {ms1:.0} ms ({:.0} ms per MP per core)",
        ms1 / mp_grid
    );
    let _ = vis;
    let set = planes.raster_set(None);
    let luma: Vec<f64> = (0..w * h)
        .map(|i| {
            logc4_encode(
                ((f64::from(rgb[i * 3]) + f64::from(rgb[i * 3 + 1]) + f64::from(rgb[i * 3 + 2]))
                    / 765.0)
                    .powf(2.2),
            )
        })
        .collect();
    for long in [1155usize, 2828] {
        let (rw, rh) = (long, (long * h).div_ceil(w).max(1));
        // The guide at the render size by nearest sampling: a cost-only stand-in for the Input's luma.
        let guide: Vec<f64> = (0..rw * rh)
            .map(|i| luma[((i / rw) * h / rh) * w + (i % rw) * w / rw])
            .collect();
        let whole = Area::whole(rw, rh);
        let pos = move |x: usize, y: usize| {
            Some([(x as f64 + 0.5) / rw as f64, (y as f64 + 0.5) / rh as f64])
        };
        let (ms, refined) = best(reps, || {
            set.planes(&PlaneJob {
                photo: PhotoFrame::new(rw as f64, rh as f64, 1.0),
                grown: whole,
                frame: whole,
                window: whole,
                position: &pos,
                guide: Some(&guide),
            })
        });
        let mp = (rw * rh) as f64 / 1e6;
        println!(
            "refined planes at {rw} x {rh} ({mp:.2} MP), all cores: {ms:.0} ms ({:.0} ms per MP)",
            ms / mp
        );
        let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        let (ms1, _) = pool1.install(|| {
            best(reps, || {
                set.planes(&PlaneJob {
                    photo: PhotoFrame::new(rw as f64, rh as f64, 1.0),
                    grown: whole,
                    frame: whole,
                    window: whole,
                    position: &pos,
                    guide: Some(&guide),
                })
            })
        });
        println!(
            "refined planes at {rw} x {rh}, one core: {ms1:.0} ms ({:.0} ms per MP per core)",
            ms1 / mp
        );
        let view = PlaneView::of_refined(&refined, planes.f_tilde, planes.view().frame);
        let lights = [
            (
                "Directional",
                Light::Directional(Directional {
                    azimuth_deg: 315.0,
                    elevation_deg: 45.0,
                    softness: 20.0,
                }),
            ),
            (
                "Point",
                Light::Point(Point {
                    position: [0.3, 0.3],
                    height: 5.0,
                    reach: 15.0,
                    softness: 20.0,
                }),
            ),
        ];
        for (name, light) in lights {
            let (msa, _) = best(reps, || light_map(&light, &view));
            let (ms1, _) = pool1.install(|| best(reps, || light_map(&light, &view)));
            println!(
                "light map, {name}, {mp:.2} MP: all cores {msa:.0} ms ({:.0} ms per MP), one core {ms1:.0} ms ({:.0} ms per MP per core)",
                msa / mp,
                ms1 / mp
            );
        }
    }
    println!("load average at the end: {}", load());
    Ok(())
}
