//! The photo's noise for the bound on a filled area's grain (`docs/37` section 4.3, OR-F12; the measure and the bound are
//! [`ym_color::removal::photo_noise`]): windows of the analysis picture on a fixed grid over the whole photo, and the pixels
//! round a removal, both with the lens's vignetting gain taken out.

use rayon::prelude::*;
use ym_color::logc::{logc4_decode, logc4_encode};
use ym_color::mask_raster::Area;
use ym_color::removal::Picture;
use ym_color::removal::noise::{Measure, REACH};
use ym_color::removal::photo_noise::{Leveled, PhotoNoise};
use ym_gpu::cpu::vignette::VignetteProfile;
use ym_removal::analysis::{FieldError, PictureSource};
use ym_removal::holes::Frame;

/// The windows across and down the photo.
const GRID: usize = 6;
/// A window's side in pixels.
const SIDE: usize = 96;
/// The most windows read at once.
const READS: usize = 4;

/// The vignetting gain the analysis picture was made with, over the photo frame.
#[derive(Debug, Clone)]
pub(super) struct Degain {
    profile: Option<VignetteProfile>,
    centre: [f64; 2],
    half_diagonal: f64,
}

impl Degain {
    pub(super) fn new(profile: Option<VignetteProfile>, frame: Frame) -> Self {
        let (w, h) = (frame.width as f64, frame.height as f64);
        Self {
            profile,
            centre: [0.5 * w, 0.5 * h],
            half_diagonal: 0.5 * w.hypot(h),
        }
    }

    /// The distance of the pixel `(x, y)` from the centre of the photo frame, as a share of the half-diagonal.
    fn radius(&self, x: i64, y: i64) -> f64 {
        (x as f64 + 0.5 - self.centre[0]).hypot(y as f64 + 0.5 - self.centre[1])
            / self.half_diagonal.max(1.0)
    }

    /// The code the pixel `(x, y)` of value `v` would have without the gain. The radius is taken in the photo frame: the
    /// distortion correction moves a pixel too little to matter to the gain.
    fn apply(&self, v: [f64; 3], x: i64, y: i64) -> [f64; 3] {
        let Some(profile) = &self.profile else {
            return v;
        };
        let gain = profile.gain_at(self.radius(x, y));
        if gain == 1.0 {
            v
        } else {
            v.map(|e| logc4_encode(logc4_decode(e) / gain))
        }
    }
}

impl Degain {
    /// The standard deviation of the photo's noise per channel at the code `level` of the pixel `(x, y)`; 0 for a level the
    /// photo's windows did not meet.
    pub(super) fn noise_sigma(
        &self,
        noise: &PhotoNoise,
        level: [f64; 3],
        x: i64,
        y: i64,
    ) -> [f64; 3] {
        let level = self.apply(level, x, y);
        let radius = self.radius(x, y);
        std::array::from_fn(|c| noise.at(c, level[c], radius).0.max(0.0).sqrt())
    }
}

/// The pixels `places` of `picture`, high-passed with their levels, in the order given.
fn leveled(
    picture: &Picture,
    degain: &Degain,
    places: impl Iterator<Item = (i64, i64)>,
) -> Vec<Leveled> {
    let read = |x, y| picture.get(x, y).map(|v| degain.apply(v, x, y));
    let mut measure = Measure::new(picture.window, read);
    places
        .filter_map(|(x, y)| {
            let pixel = measure.pixel(x, y)?;
            let centre = read(x, y)?;
            let level = std::array::from_fn(|c| centre[c] - pixel.1[c]);
            let radius = degain.radius(x, y);
            Some(Leveled {
                pixel,
                level,
                radius,
            })
        })
        .collect()
}

/// The box `(x0, y0, x1, y1)` grown by the reach of the measure, cut to the photo.
fn read_area(frame: Frame, [x0, y0, x1, y1]: [i64; 4]) -> Area {
    let whole = Area::whole(frame.width, frame.height);
    Area {
        x: x0,
        y: y0,
        w: (x1 - x0).max(0) as usize,
        h: (y1 - y0).max(0) as usize,
    }
    .grown(REACH / 2, &whole)
}

/// The windows' pictures in the grid's order, a few read at a time (each is far smaller than a search window). The first is
/// read alone: it makes what the others share (the prepared chain, or the whole frame where that is made once). The others
/// are read on threads of their own and not as tasks of the pool, whose workers must not wait on one another inside a read.
fn read_windows<S: PictureSource + Sync>(
    source: &S,
    frame: Frame,
    inners: &[[i64; 4]],
) -> Result<Vec<([i64; 4], Picture)>, FieldError> {
    let read = |&inner: &[i64; 4]| Ok((inner, source.window(read_area(frame, inner))?));
    let Some((first, rest)) = inners.split_first() else {
        return Ok(Vec::new());
    };
    let mut pictures: Vec<([i64; 4], Picture)> = vec![read(first)?];
    let threads = rayon::current_num_threads().clamp(1, READS);
    let each = rest.len().div_ceil(threads).max(1);
    let parts: Vec<Result<Vec<_>, FieldError>> = std::thread::scope(|scope| {
        let running: Vec<_> = rest
            .chunks(each)
            .map(|part| scope.spawn(|| part.iter().map(read).collect()))
            .collect();
        running
            .into_iter()
            // A panic in a read is the caller's, as it would be without the threads.
            .map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
            .collect()
    });
    for part in parts {
        pictures.extend(part?);
    }
    Ok(pictures)
}

/// The photo's noise table. The windows are read a few at a time and kept and measured in the grid's order, so the table is
/// the same bits whoever asks for it and on any number of threads.
pub(super) fn measure_photo<S: PictureSource + Sync>(
    source: &S,
    degain: &Degain,
    frame: Frame,
) -> Result<PhotoNoise, FieldError> {
    let start = |i: usize, full: usize| {
        let centre = (2 * i + 1) * full / (2 * GRID);
        centre
            .saturating_sub(SIDE / 2)
            .min(full.saturating_sub(SIDE)) as i64
    };
    let mut inners = Vec::with_capacity(GRID * GRID);
    for j in 0..GRID {
        for i in 0..GRID {
            let (x, y) = (start(i, frame.width), start(j, frame.height));
            inners.push([
                x,
                y,
                x + SIDE.min(frame.width) as i64,
                y + SIDE.min(frame.height) as i64,
            ]);
        }
    }
    let pictures = read_windows(source, frame, &inners)?;
    let pixels: Vec<Vec<Leveled>> = pictures
        .par_iter()
        .map(|([x0, y0, x1, y1], picture)| {
            let places = (*y0..*y1).flat_map(|y| (*x0..*x1).map(move |x| (x, y)));
            leveled(picture, degain, places)
        })
        .collect();
    Ok(PhotoNoise::build(&pixels.concat()))
}

/// The box of the pixels [`ring_share`] reads for `ring`, or none for an empty ring.
pub(super) fn ring_area(frame: Frame, ring: &[[i32; 2]]) -> Option<Area> {
    let mut bounds = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];
    for p in ring {
        let (x, y) = (i64::from(p[0]), i64::from(p[1]));
        bounds = [
            bounds[0].min(x),
            bounds[1].min(y),
            bounds[2].max(x + 1),
            bounds[3].max(y + 1),
        ];
    }
    (bounds[0] < bounds[2]).then(|| read_area(frame, bounds))
}

/// The share of the ring's noise that the photo's noise explains ([`PhotoNoise::share`]), from `picture`, which covers
/// [`ring_area`] of `ring`.
pub(super) fn ring_share(
    picture: &Picture,
    degain: &Degain,
    noise: &PhotoNoise,
    ring: &[[i32; 2]],
) -> f64 {
    if ring.is_empty() {
        return 1.0;
    }
    let places = ring.iter().map(|p| (i64::from(p[0]), i64::from(p[1])));
    noise.share(&leveled(picture, degain, places))
}
