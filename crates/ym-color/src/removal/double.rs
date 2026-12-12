//! Analytic doubles of an analysis (`docs/37` section 9: "tests that need a field use an analytic double"): a disc hole, a constant
//! offset, an offset ramp, a given content grid and a textured scene, for the tests of OR-06 and OR-07 and for `RemovalAnalyser::fake`.
//! Nothing here searches or reads a model.

use super::grain;
use super::{
    Base, CELL_BAND, CELL_HOLE, ContentGrid, OffsetField, Picture, PieceAnalysis, RemovalError,
    RemovalMask, Window,
};

/// A disc of radius `radius` (hole `H`) with a band of width `band` (so `H_d` has radius `radius + band`), centred at `centre`, over
/// `window`, by distance between pixel centres.
///
/// # Errors
/// As [`RemovalMask::from_fn`].
pub fn disc_mask(
    window: Window,
    centre: [f64; 2],
    radius: f64,
    band: f64,
) -> Result<RemovalMask, RemovalError> {
    RemovalMask::from_fn(window, |x, y| {
        let d = (x as f64 - centre[0]).hypot(y as f64 - centre[1]);
        if d <= radius {
            CELL_HOLE
        } else if d <= radius + band {
            CELL_BAND
        } else {
            0
        }
    })
}

/// A scene of texture: code `base + amplitude * z` per channel with `z` the grain's unit noise of the pixel (no random generator).
#[must_use]
pub fn textured_scene(window: Window, base: [f64; 3], amplitude: f64, seed: u32) -> Picture {
    Picture::from_fn(window, |x, y| {
        let mut p = base;
        for (c, v) in p.iter_mut().enumerate() {
            *v += amplitude * grain::unit_noise(seed, x, y, c);
        }
        p
    })
}

/// A content grid over `window` at one cell a pixel whose cell centred on pixel `(x, y)` holds `f(x, y)` (stored as `f32`).
///
/// # Errors
/// [`RemovalError::BadContent`] for an empty window.
pub fn content_from_fn(
    window: Window,
    f: impl Fn(f64, f64) -> [f64; 3],
) -> Result<ContentGrid, RemovalError> {
    // Pixel (x, y) has its centre at (x, y) in the photo frame, so the cell's corner is half a pixel up and left.
    let mut data = Vec::with_capacity(window.len() * 3);
    for y in window.y..window.y1() {
        for x in window.x..window.x1() {
            let v = f(x as f64, y as f64);
            data.extend(v.iter().map(|&e| e as f32));
        }
    }
    ContentGrid::new(
        [window.x as f64 - 0.5, window.y as f64 - 0.5],
        [window.w as f64, window.h as f64],
        window.w,
        window.h,
        data,
    )
}

/// A constant content grid over `window`.
///
/// # Errors
/// As [`content_from_fn`].
pub fn content_constant(window: Window, value: [f64; 3]) -> Result<ContentGrid, RemovalError> {
    content_from_fn(window, |_, _| value)
}

/// A content grid that is a ramp: `base[c] + gradient[c][0] x + gradient[c][1] y` in the photo frame's pixels.
///
/// # Errors
/// As [`content_from_fn`].
pub fn content_ramp(
    window: Window,
    base: [f64; 3],
    gradient: [[f64; 2]; 3],
) -> Result<ContentGrid, RemovalError> {
    content_from_fn(window, |x, y| {
        let mut v = base;
        for c in 0..3 {
            v[c] += gradient[c][0] * x + gradient[c][1] * y;
        }
        v
    })
}

/// An offset field that is a ramp: `base + round(slope * (p - window corner))` per axis.
#[must_use]
pub fn offset_ramp(window: Window, base: [i16; 2], slope: [f64; 2]) -> OffsetField {
    OffsetField::from_fn(window, |x, y| {
        let dx = f64::from(base[0]) + (slope[0] * (x - window.x) as f64).round();
        let dy = f64::from(base[1]) + (slope[1] * (y - window.y) as f64).round();
        [dx as i16, dy as i16]
    })
}

/// A Heal piece: a disc hole with a constant offset.
///
/// # Errors
/// As [`PieceAnalysis::build`] and [`disc_mask`].
pub fn heal_constant_piece(
    frame: Window,
    centre: [f64; 2],
    radius: f64,
    band: f64,
    offset: [i16; 2],
    band_radius_px: f64,
) -> Result<PieceAnalysis, RemovalError> {
    let extent = (radius + band).ceil() as i64 + 1;
    let window = clip(
        Window::new(
            centre[0].round() as i64 - extent,
            centre[1].round() as i64 - extent,
            2 * extent as usize + 1,
            2 * extent as usize + 1,
        ),
        frame,
    );
    let mask = disc_mask(window, centre, radius, band)?;
    let base = Base::Heal {
        offsets: OffsetField::constant(window, offset),
    };
    PieceAnalysis::build(mask, base, frame, band_radius_px, &|_, _| false)
}

/// A Fill piece: a disc hole with a given content grid and no texture offsets.
///
/// # Errors
/// As [`PieceAnalysis::build`] and [`disc_mask`].
pub fn fill_piece(
    frame: Window,
    centre: [f64; 2],
    radius: f64,
    band: f64,
    content: ContentGrid,
    band_radius_px: f64,
) -> Result<PieceAnalysis, RemovalError> {
    let extent = (radius + band).ceil() as i64 + 1;
    let window = clip(
        Window::new(
            centre[0].round() as i64 - extent,
            centre[1].round() as i64 - extent,
            2 * extent as usize + 1,
            2 * extent as usize + 1,
        ),
        frame,
    );
    let mask = disc_mask(window, centre, radius, band)?;
    PieceAnalysis::build(
        mask,
        Base::Fill {
            content,
            offsets: None,
        },
        frame,
        band_radius_px,
        &|_, _| false,
    )
}

fn clip(a: Window, b: Window) -> Window {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = a.x1().min(b.x1()).max(x0);
    let y1 = a.y1().min(b.y1()).max(y0);
    Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize)
}
