//! The apply maths of the Object Removal node on the CPU (`docs/37-object-removal.md` section 4), task OR-07 first half.
//!
//! Everything here is `f64`, has no random part and no thread dependence (every sum has a fixed order), and takes plain inputs: no
//! settings, no plan, no pipeline. The second half of OR-07 (the plan, `StepKind::Removal`, `ColorChain::run_nodes`, the tile-seam
//! tests) and OR-06 (the analysis worker, which fills the types below) build on it.
//!
//! * **The analysis types the apply consumes** ([`PieceAnalysis`], [`RemovalMask`], [`OffsetField`], [`ContentGrid`], [`Base`],
//!   [`tone::ToneGrid`] with its mean-value weights, [`tone::RimSample`]): one [`PieceAnalysis`] per connected piece of the hole.
//!   Coordinates are **analysis pixels of the photo frame**, a pixel's centre at its integer coordinates.
//! * **The per-render reduction** ([`reduce`], section 4.2 and 4.3, spec section 7): the rim mismatch `delta_k`, the membrane on the
//!   coarse grid and the photo's noise ([`noise`]), made once per render over whole bands so a tile equals the whole frame.
//! * **A Fill at another exposure** ([`reexpose`]): the content is moved to the render's exposure before the rim is compared.
//! * **The grain** ([`grain`]): an integer hash and four summed uniforms; integer steps only, so WGSL reproduces it bit for bit.
//! * **The law** ([`fill_value`], [`finish_pixel`], [`render_piece`], [`render_pieces`]): `f = b + delta + n`, `m = w k`,
//!   `out = v + m (f - v)`; outside `H_d` the input's bits (`m == 0`), inside `H` the fill (`w == 1`).
//! * **Analytic doubles** ([`double`]): a constant offset, a ramp field, a given content grid, a disc hole, a textured scene.
//!
//! Decisions the spec left open are in `docs/37` section 15 ("OR-07, first half").

use std::fmt;

pub mod double;
pub mod geo;
pub mod grain;
pub mod noise;
pub mod photo_noise;
pub mod reexpose;
pub mod structure;
pub mod tone;

#[cfg(test)]
mod tests;

use tone::{RimSample, ToneGrid};

/// The cap of the rim mismatch, per channel, in LogC4 codes: two stops (`docs/37` section 4.2; one stop is 0.0648 codes).
pub const C_MAX_CODES: f64 = 2.0 * 0.0648;

/// How far [`PieceAnalysis::read_box`] grows its box: the gather's bilinear tap and the high-pass's 5 by 5 box (2) with a pixel to spare.
pub const READ_GROW_PX: i64 = 3;

/// The cell code of a pixel of the band of `H_d` that is not in `H`.
pub const CELL_BAND: u8 = 1;
/// The cell code of a pixel of the hole `H`.
pub const CELL_HOLE: u8 = 2;

/// Why an analysis or a picture could not be made.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RemovalError {
    /// The mask's cells do not match its box.
    #[error("A removal's mask does not match its box.")]
    BadMask,
    /// The picture's data does not match its size.
    #[error("A picture does not match its size.")]
    BadPicture,
    /// A piece has no pixel to fill.
    #[error("A removal's piece has no pixel to fill.")]
    EmptyPiece,
    /// The content grid has no pixel or does not match its size.
    #[error("A removal's content does not match its size.")]
    BadContent,
}

// ---------------------------------------------------------------------------------------------
// Window and picture
// ---------------------------------------------------------------------------------------------

/// A box of pixels in the photo frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// Left edge.
    pub x: i64,
    /// Top edge.
    pub y: i64,
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
}

impl Window {
    /// A box from its corner and size.
    #[must_use]
    pub fn new(x: i64, y: i64, w: usize, h: usize) -> Self {
        Self { x, y, w, h }
    }

    /// One past the right edge.
    #[must_use]
    pub fn x1(&self) -> i64 {
        self.x + self.w as i64
    }

    /// One past the bottom edge.
    #[must_use]
    pub fn y1(&self) -> i64 {
        self.y + self.h as i64
    }

    /// Whether the pixel is inside the box.
    #[must_use]
    pub fn contains(&self, x: i64, y: i64) -> bool {
        x >= self.x && y >= self.y && x < self.x1() && y < self.y1()
    }

    /// The pixel's place in a row-major array over the box.
    #[must_use]
    pub fn index(&self, x: i64, y: i64) -> Option<usize> {
        self.contains(x, y)
            .then(|| (y - self.y) as usize * self.w + (x - self.x) as usize)
    }

    /// The number of pixels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.w * self.h
    }

    /// Whether the box has no pixel.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.w == 0 || self.h == 0
    }
}

/// A picture of RGB codes (the node's input, LogC4 / AWG4 code values) over a box of the photo frame.
#[derive(Clone, PartialEq)]
pub struct Picture {
    /// The box of the photo frame the data covers.
    pub window: Window,
    data: Vec<[f64; 3]>,
}

impl fmt::Debug for Picture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Picture")
            .field("window", &self.window)
            .finish_non_exhaustive()
    }
}

impl Picture {
    /// A picture from its pixels in reading order.
    ///
    /// # Errors
    /// [`RemovalError::BadPicture`] if the data does not have `w * h` pixels or the box is empty.
    pub fn new(window: Window, data: Vec<[f64; 3]>) -> Result<Self, RemovalError> {
        if window.is_empty() || data.len() != window.len() {
            return Err(RemovalError::BadPicture);
        }
        Ok(Self { window, data })
    }

    /// A picture whose pixel `(x, y)` is `f(x, y)`.
    #[must_use]
    pub fn from_fn(window: Window, f: impl Fn(i64, i64) -> [f64; 3]) -> Self {
        let mut data = Vec::with_capacity(window.len());
        for y in window.y..window.y1() {
            for x in window.x..window.x1() {
                data.push(f(x, y));
            }
        }
        Self { window, data }
    }

    /// The pixels in reading order.
    #[must_use]
    pub fn data(&self) -> &[[f64; 3]] {
        &self.data
    }

    /// The pixel, or `None` outside the box.
    #[must_use]
    pub fn get(&self, x: i64, y: i64) -> Option<[f64; 3]> {
        self.window.index(x, y).map(|i| self.data[i])
    }

    /// Sets a pixel; a pixel outside the box is ignored.
    pub fn set(&mut self, x: i64, y: i64, value: [f64; 3]) {
        if let Some(i) = self.window.index(x, y) {
            self.data[i] = value;
        }
    }

    /// The pixel with its place clamped to the box (the picture's edge repeats).
    #[must_use]
    pub fn at_clamped(&self, x: i64, y: i64) -> [f64; 3] {
        let cx = x.clamp(self.window.x, self.window.x1() - 1);
        let cy = y.clamp(self.window.y, self.window.y1() - 1);
        self.data[(cy - self.window.y) as usize * self.window.w + (cx - self.window.x) as usize]
    }

    /// The gather `g` of section 4.1: the bilinear value of the picture at `(x, y)`, the edge repeating. **At integer places the pixel
    /// itself is returned, bit for bit** (no weights are applied), so a shift by whole pixels is an exact copy and a neighbour's
    /// infinity or NaN does not leak into it.
    #[must_use]
    pub fn sample(&self, x: f64, y: f64) -> [f64; 3] {
        let fx = x.floor();
        let fy = y.floor();
        let tx = x - fx;
        let ty = y - fy;
        let ix = fx as i64;
        let iy = fy as i64;
        let p00 = self.at_clamped(ix, iy);
        if tx == 0.0 && ty == 0.0 {
            return p00;
        }
        let lerp = |a: f64, b: f64, t: f64| if t == 0.0 { a } else { a * (1.0 - t) + b * t };
        let p10 = if tx == 0.0 {
            p00
        } else {
            self.at_clamped(ix + 1, iy)
        };
        let (p01, p11) = if ty == 0.0 {
            (p00, p10)
        } else {
            (
                self.at_clamped(ix, iy + 1),
                if tx == 0.0 {
                    self.at_clamped(ix, iy + 1)
                } else {
                    self.at_clamped(ix + 1, iy + 1)
                },
            )
        };
        let mut out = [0.0; 3];
        for c in 0..3 {
            let top = lerp(p00[c], p10[c], tx);
            let bottom = lerp(p01[c], p11[c], tx);
            out[c] = lerp(top, bottom, ty);
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// The mask: H, H_d and the weight w
// ---------------------------------------------------------------------------------------------

/// `H`, `H_d` and the distance that makes the weight `w`, over the box of `H_d` (`docs/37` section 3.1): one cell per pixel
/// (0 outside, [`CELL_BAND`], [`CELL_HOLE`]) and, for each pixel, its distance in pixels to the nearest pixel of `H`.
///
/// The ramp is **not** stored: Edge changes without a new analysis (section 3.3), so `w` is made from the distance and the edge width
/// of the render ([`RemovalMask::weight`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RemovalMask {
    /// The box of `H_d`.
    pub window: Window,
    cells: Vec<u8>,
    dist: Vec<f32>,
}

impl RemovalMask {
    /// A mask from its cells (0, [`CELL_BAND`] or [`CELL_HOLE`]) in reading order over `window`.
    ///
    /// # Errors
    /// [`RemovalError::BadMask`] if the cells do not match the box.
    pub fn from_cells(window: Window, cells: Vec<u8>) -> Result<Self, RemovalError> {
        if window.is_empty() || cells.len() != window.len() || cells.iter().any(|&c| c > CELL_HOLE)
        {
            return Err(RemovalError::BadMask);
        }
        let dist = distance_to_hole(window, &cells);
        Ok(Self {
            window,
            cells,
            dist,
        })
    }

    /// A mask whose cell at `(x, y)` is `f(x, y)`.
    ///
    /// # Errors
    /// As [`RemovalMask::from_cells`].
    pub fn from_fn(window: Window, f: impl Fn(i64, i64) -> u8) -> Result<Self, RemovalError> {
        let mut cells = Vec::with_capacity(window.len());
        for y in window.y..window.y1() {
            for x in window.x..window.x1() {
                cells.push(f(x, y));
            }
        }
        Self::from_cells(window, cells)
    }

    /// The parts of the mask's `H_d` by `label`: every 8-connected set of pixels with the same label is a mask of its own, over its
    /// own box, in the order of the labels and then of each part's first pixel in reading order. A part's cells **keep the distance to
    /// the whole `H`**, so its weights are the unsplit mask's, bit for bit, and no ramp is notched at a cut. `label` is asked for the
    /// pixels of `H_d` only.
    #[must_use]
    pub fn split_by(&self, label: impl Fn(i64, i64) -> usize) -> Vec<(usize, Self)> {
        let (w, h) = (self.window.w, self.window.h);
        let labels: Vec<Option<usize>> = (0..self.cells.len())
            .map(|i| {
                (self.cells[i] != 0).then(|| {
                    label(
                        self.window.x + (i % w) as i64,
                        self.window.y + (i / w) as i64,
                    )
                })
            })
            .collect();
        let mut seen = vec![false; self.cells.len()];
        let mut parts = Vec::new();
        let mut stack = Vec::new();
        for start in 0..self.cells.len() {
            let Some(own) = labels[start] else { continue };
            if seen[start] {
                continue;
            }
            seen[start] = true;
            stack.push(start);
            let mut members = Vec::new();
            let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
            while let Some(i) = stack.pop() {
                members.push(i);
                let (x, y) = (i % w, i / w);
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
                for yy in y.saturating_sub(1)..(y + 2).min(h) {
                    for xx in x.saturating_sub(1)..(x + 2).min(w) {
                        let j = yy * w + xx;
                        if !seen[j] && labels[j] == Some(own) {
                            seen[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
            let window = Window::new(
                self.window.x + x0 as i64,
                self.window.y + y0 as i64,
                x1 - x0,
                y1 - y0,
            );
            let mut cells = vec![0; window.len()];
            let mut dist = Vec::with_capacity(window.len());
            for y in y0..y1 {
                dist.extend_from_slice(&self.dist[y * w + x0..y * w + x1]);
            }
            for i in members {
                cells[(i / w - y0) * window.w + i % w - x0] = self.cells[i];
            }
            parts.push((
                own,
                Self {
                    window,
                    cells,
                    dist,
                },
            ));
        }
        parts.sort_by_key(|p| p.0);
        parts
    }

    /// The mask of the parts together (of [`RemovalMask::split_by`], which gives back the mask that was split). `None` for no part.
    #[must_use]
    pub fn union(parts: &[&Self]) -> Option<Self> {
        let first = parts.first()?.window;
        let (mut x0, mut y0, mut x1, mut y1) = (first.x, first.y, first.x1(), first.y1());
        for p in parts {
            let w = p.window;
            (x0, y0, x1, y1) = (x0.min(w.x), y0.min(w.y), x1.max(w.x1()), y1.max(w.y1()));
        }
        let window = Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize);
        Self::from_fn(window, |x, y| {
            parts.iter().map(|p| p.cell(x, y)).max().unwrap_or(0)
        })
        .ok()
    }

    /// The cells in reading order over the box (0, [`CELL_BAND`] or [`CELL_HOLE`]); the device uploads them.
    #[must_use]
    pub fn cells(&self) -> &[u8] {
        &self.cells
    }

    /// The distance in pixels of each cell to the nearest pixel of `H`, in reading order over the box (what [`RemovalMask::weight`]
    /// reads); the device uploads it.
    #[must_use]
    pub fn distances(&self) -> &[f32] {
        &self.dist
    }

    /// The cell code at a pixel (0 outside the box).
    #[must_use]
    pub fn cell(&self, x: i64, y: i64) -> u8 {
        self.window.index(x, y).map_or(0, |i| self.cells[i])
    }

    /// Whether the pixel is in `H`.
    #[must_use]
    pub fn in_hole(&self, x: i64, y: i64) -> bool {
        self.cell(x, y) == CELL_HOLE
    }

    /// Whether the pixel is in `H_d`.
    #[must_use]
    pub fn in_filled(&self, x: i64, y: i64) -> bool {
        self.cell(x, y) != 0
    }

    /// The pixels of `H_d`.
    #[must_use]
    pub fn filled_px(&self) -> usize {
        self.cells.iter().filter(|&&c| c != 0).count()
    }

    /// The weight `w` of section 4.1 at a pixel, for a ramp `edge_px` wide (analysis pixels, `Piece::edge_px` of OR-05 or more):
    /// **exactly 1 in `H`**; in the band `1 - d / edge_px` with `d` the distance to `H`, clamped to 0 to 1, so it is 0 at distance
    /// `edge_px` and beyond; **exactly 0 outside `H_d`**. A ramp of 0 is a hard edge. The ramp is linear and continuous with the 1 in `H`.
    #[must_use]
    pub fn weight(&self, x: i64, y: i64, edge_px: f64) -> f64 {
        match self.cell(x, y) {
            CELL_HOLE => 1.0,
            CELL_BAND if edge_px > 0.0 => {
                let d = self
                    .window
                    .index(x, y)
                    .map_or(f64::INFINITY, |i| f64::from(self.dist[i]));
                (1.0 - d / edge_px).clamp(0.0, 1.0)
            }
            _ => 0.0,
        }
    }
}

/// The distance in pixels from each cell to the nearest hole cell (Felzenszwalb and Huttenlocher's exact transform).
fn distance_to_hole(window: Window, cells: &[u8]) -> Vec<f32> {
    const INF: f64 = 1e20;
    let (w, h) = (window.w, window.h);
    let mut grid: Vec<f64> = cells
        .iter()
        .map(|&c| if c == CELL_HOLE { 0.0 } else { INF })
        .collect();
    let n = w.max(h);
    let mut f = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut v = vec![0usize; n];
    let mut z = vec![0.0; n + 1];
    for x in 0..w {
        for y in 0..h {
            f[y] = grid[y * w + x];
        }
        transform_1d(&f[..h], &mut d[..h], &mut v, &mut z);
        for y in 0..h {
            grid[y * w + x] = d[y];
        }
    }
    for y in 0..h {
        f[..w].copy_from_slice(&grid[y * w..(y + 1) * w]);
        transform_1d(&f[..w], &mut d[..w], &mut v, &mut z);
        grid[y * w..(y + 1) * w].copy_from_slice(&d[..w]);
    }
    grid.iter().map(|&s| s.sqrt() as f32).collect()
}

fn transform_1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        loop {
            let vk = v[k];
            let s = ((f[q] + (q * q) as f64) - (f[vk] + (vk * vk) as f64))
                / (2.0 * q as f64 - 2.0 * vk as f64);
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }
    k = 0;
    for (q, out) in d.iter_mut().enumerate() {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let dq = q as f64 - v[k] as f64;
        *out = dq * dq + f[v[k]];
    }
}

// ---------------------------------------------------------------------------------------------
// Offsets and content
// ---------------------------------------------------------------------------------------------

/// The offset field `o`: for each pixel of `H_d` two `i16` in analysis pixels, to the pixel it is copied from (`docs/37` section 3.1).
/// One value per pixel is the general form; a Heal's one offset per piece or segment and a Fill's one per block are filled in by
/// their constructors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffsetField {
    /// The box the field covers.
    pub window: Window,
    offsets: Vec<[i16; 2]>,
}

impl OffsetField {
    /// The same offset at every pixel of the box.
    #[must_use]
    pub fn constant(window: Window, offset: [i16; 2]) -> Self {
        Self {
            window,
            offsets: vec![offset; window.len()],
        }
    }

    /// The offset `f(x, y)` at each pixel.
    #[must_use]
    pub fn from_fn(window: Window, f: impl Fn(i64, i64) -> [i16; 2]) -> Self {
        let mut offsets = Vec::with_capacity(window.len());
        for y in window.y..window.y1() {
            for x in window.x..window.x1() {
                offsets.push(f(x, y));
            }
        }
        Self { window, offsets }
    }

    /// The offsets in reading order over the box; the device uploads them.
    #[must_use]
    pub fn values(&self) -> &[[i16; 2]] {
        &self.offsets
    }

    /// The offset at a pixel; `[0, 0]` outside the box.
    #[must_use]
    pub fn get(&self, x: i64, y: i64) -> [i16; 2] {
        self.window.index(x, y).map_or([0, 0], |i| self.offsets[i])
    }
}

/// The content `F` of a Fill: the model's picture of the hole in the Input's LogC4 codes, on the crop's grid, with the crop's place in
/// the photo frame (`docs/37` sections 3.1 and 3.6). Three channels, `f32`.
#[derive(Debug, Clone, PartialEq)]
pub struct ContentGrid {
    /// The crop's top-left corner in photo-frame pixels (the corner of its first pixel, not the centre).
    pub origin: [f64; 2],
    /// The crop's size in photo-frame pixels.
    pub extent: [f64; 2],
    /// Grid width in cells.
    pub width: usize,
    /// Grid height in cells.
    pub height: usize,
    data: Vec<f32>,
}

impl ContentGrid {
    /// A grid from its values (three `f32` a cell, reading order).
    ///
    /// # Errors
    /// [`RemovalError::BadContent`] if the grid is empty, the extent is not positive and finite, or the data does not match.
    pub fn new(
        origin: [f64; 2],
        extent: [f64; 2],
        width: usize,
        height: usize,
        data: Vec<f32>,
    ) -> Result<Self, RemovalError> {
        let ok = width > 0
            && height > 0
            && data.len() == width * height * 3
            && extent.iter().all(|e| e.is_finite() && *e > 0.0)
            && origin.iter().all(|o| o.is_finite());
        if !ok {
            return Err(RemovalError::BadContent);
        }
        Ok(Self {
            origin,
            extent,
            width,
            height,
            data,
        })
    }

    /// The photo-frame place of the centre of cell `(i, j)`.
    #[must_use]
    pub fn cell_centre(&self, i: usize, j: usize) -> [f64; 2] {
        [
            self.origin[0] + (i as f64 + 0.5) * self.extent[0] / self.width as f64,
            self.origin[1] + (j as f64 + 0.5) * self.extent[1] / self.height as f64,
        ]
    }

    /// The cells' values, three `f32` a cell in reading order; the device uploads them.
    #[must_use]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    fn cell(&self, i: usize, j: usize) -> [f64; 3] {
        let k = (j * self.width + i) * 3;
        [
            f64::from(self.data[k]),
            f64::from(self.data[k + 1]),
            f64::from(self.data[k + 2]),
        ]
    }

    /// `F(p)`: the bilinear value of the grid at a photo-frame place (the edge repeating).
    #[must_use]
    pub fn sample(&self, x: f64, y: f64) -> [f64; 3] {
        let u = ((x - self.origin[0]) / self.extent[0] * self.width as f64 - 0.5)
            .clamp(0.0, (self.width - 1) as f64);
        let v = ((y - self.origin[1]) / self.extent[1] * self.height as f64 - 0.5)
            .clamp(0.0, (self.height - 1) as f64);
        let i0 = (u.floor() as usize).min(self.width.saturating_sub(2));
        let j0 = (v.floor() as usize).min(self.height.saturating_sub(2));
        let i1 = (i0 + 1).min(self.width - 1);
        let j1 = (j0 + 1).min(self.height - 1);
        let tx = u - i0 as f64;
        let ty = v - j0 as f64;
        let (a, b, c, d) = (
            self.cell(i0, j0),
            self.cell(i1, j0),
            self.cell(i0, j1),
            self.cell(i1, j1),
        );
        let mut out = [0.0; 3];
        for k in 0..3 {
            let top = a[k] * (1.0 - tx) + b[k] * tx;
            let bottom = c[k] * (1.0 - tx) + d[k] * tx;
            out[k] = top * (1.0 - ty) + bottom * ty;
        }
        out
    }
}

/// What a piece's base `b(p)` is made of.
#[derive(Debug, Clone, PartialEq)]
pub enum Base {
    /// Heal: the gather `g(p)` of the node's input at `p + o` (section 4.1).
    Heal {
        /// The offsets over `H_d`.
        offsets: OffsetField,
    },
    /// A thin piece's diffusion path (`docs/37` section 5, OR-07b): the Heal's offsets are kept (they say where the piece's rim
    /// was looked for), but the base is **made at apply time from the node's own input** by `ym_removal::heal::thin_fill_over`
    /// and handed to the maths as a [`Base::Fill`]. Here, in the scale-1 oracle, it reads like a Heal.
    Diffuse {
        /// The offsets over `H_d` (the best rim's, for the rim mismatch).
        offsets: OffsetField,
    },
    /// Fill: `F(p) + h(p)`. `h` is given at render time ([`Render::texture`]); `offsets` are the texture's sources, if any.
    Fill {
        /// The content `F`.
        content: ContentGrid,
        /// The texture's offsets (block offsets), or none when grain alone is enough.
        offsets: Option<OffsetField>,
    },
}

// ---------------------------------------------------------------------------------------------
// The analysis of one piece
// ---------------------------------------------------------------------------------------------

/// What the analysis stores for one connected piece of the hole, and the apply consumes (`docs/37` section 3.1): the mask with its
/// ramp distance, the base, the rim samples with their bands and the tone grid with its precomputed mean-value weights.
#[derive(Debug, Clone, PartialEq)]
pub struct PieceAnalysis {
    /// `H`, `H_d` and the ramp's distance, over the box of the piece's `H_d`.
    pub mask: RemovalMask,
    /// The base.
    pub base: Base,
    /// The rim samples of the tone match, in order along the outline of the area the blend covers at the default Edge ([`tone`]).
    pub rim: Vec<RimSample>,
    /// The band round `H_d`, in reading order: the pixels the grain's rim statistics read.
    pub rim_band: Vec<[i32; 2]>,
    /// The tone grid and its weights.
    pub tone: ToneGrid,
    /// The share, 0 to 1, of the noise measured round the hole that the grain may add: what the photo's own noise at those
    /// levels explains ([`photo_noise`]). 1 until the analysis sets it.
    pub grain_share: f64,
    /// The pixels round the hole whose difference from their source is structure and not tone, in reading order: no tone rim
    /// sample reads them ([`structure`]). Empty until the analysis sets it; clipped and widened forms keep it.
    pub structure: Vec<[i32; 2]>,
}

/// Whether `(x, y)` is not in `structure` (pixels in reading order).
fn fits(structure: &[[i32; 2]], x: i64, y: i64) -> bool {
    structure
        .binary_search_by_key(&(y, x), |q| (i64::from(q[1]), i64::from(q[0])))
        .is_err()
}

/// Whether the rim sample at `pos` can compare the pixel `(x, y)` with its source. A Heal's rim compares `v(x)` with
/// `v(x + o_k)`: a source outside the photo or in a hole (the mark itself) says nothing about the surroundings. A Fill reads
/// its content, and a thin piece's diffusion makes its base at apply time.
fn copies<'a>(
    mask: &'a RemovalMask,
    base: &'a Base,
    frame: Window,
    excluded: &'a dyn Fn(i64, i64) -> bool,
) -> impl Fn([i64; 2], i64, i64) -> bool + 'a {
    move |pos, x, y| match base {
        Base::Heal { offsets } => {
            let o = offsets.get(pos[0], pos[1]);
            let (sx, sy) = (x + i64::from(o[0]), y + i64::from(o[1]));
            frame.contains(sx, sy) && !mask.in_filled(sx, sy) && !excluded(sx, sy)
        }
        Base::Diffuse { .. } | Base::Fill { .. } => true,
    }
}

impl PieceAnalysis {
    /// Makes the rim samples, their bands and the tone grid of a piece (`docs/37` sections 3.1 and 4.2).
    ///
    /// `frame` is the photo frame (rim-band pixels outside it are not used), `band_radius_px` the rim band's reach `b_r`
    /// (`max(3 px, 0.003 L)`), and `excluded` says which pixels are in another hole (the filled areas themselves, without the margin
    /// that keeps a source away from them): they are no rim pixel, and for a Heal none is a rim pixel's source.
    ///
    /// # Errors
    /// [`RemovalError::EmptyPiece`] if the mask has no pixel.
    pub fn build(
        mask: RemovalMask,
        base: Base,
        frame: Window,
        band_radius_px: f64,
        excluded: &dyn Fn(i64, i64) -> bool,
    ) -> Result<Self, RemovalError> {
        let (rim, rim_band, tone) = tone::build_rim_and_grid(
            &mask,
            frame,
            band_radius_px,
            excluded,
            &copies(&mask, &base, frame, excluded),
            &|_, _| true,
        )?;
        Ok(Self {
            mask,
            base,
            rim,
            rim_band,
            tone,
            grain_share: 1.0,
            structure: Vec::new(),
        })
    }

    /// The piece with `structure` (pixels in reading order) left out of its tone rim bands. The samples, the grain's band and
    /// the tone grid are as they were; `frame`, `band_radius_px` and `excluded` are those of [`PieceAnalysis::build`].
    ///
    /// # Errors
    /// [`RemovalError::EmptyPiece`] if the mask has no pixel.
    pub fn without_structure(
        mut self,
        structure: Vec<[i32; 2]>,
        frame: Window,
        band_radius_px: f64,
        excluded: &dyn Fn(i64, i64) -> bool,
    ) -> Result<Self, RemovalError> {
        if structure.is_empty() && self.structure.is_empty() {
            return Ok(self);
        }
        self.rim = tone::tone_rim(
            &self.mask,
            frame,
            band_radius_px,
            excluded,
            &copies(&self.mask, &self.base, frame, excluded),
            &|x, y| fits(&structure, x, y),
        )?;
        self.structure = structure;
        Ok(self)
    }

    /// The box of analysis pixels the apply reads of the node's input for this piece: the mask's box, the rim bands, and both shifted
    /// by the offsets (the source pixels, and the rim samples' own sources), grown by [`READ_GROW_PX`] for the gather's bilinear
    /// taps and the high-pass's 5 by 5 box. [`reduce`] and [`render_piece`] read nothing outside it.
    #[must_use]
    pub fn read_box(&self) -> Window {
        let w = self.mask.window;
        let (mut x0, mut y0, mut x1, mut y1) = (w.x, w.y, w.x1(), w.y1());
        let mut take = |x: i64, y: i64| {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x + 1);
            y1 = y1.max(y + 1);
        };
        for p in self
            .rim_band
            .iter()
            .chain(self.rim.iter().flat_map(|s| &s.band))
        {
            take(i64::from(p[0]), i64::from(p[1]));
        }
        if let Some(offsets) = self.offsets() {
            for y in w.y..w.y1() {
                for x in w.x..w.x1() {
                    if self.mask.in_filled(x, y) {
                        let o = offsets.get(x, y);
                        take(x + i64::from(o[0]), y + i64::from(o[1]));
                    }
                }
            }
            for sample in &self.rim {
                let o = offsets.get(sample.pos[0], sample.pos[1]);
                for p in &sample.band {
                    take(
                        i64::from(p[0]) + i64::from(o[0]),
                        i64::from(p[1]) + i64::from(o[1]),
                    );
                }
            }
        }
        let g = READ_GROW_PX;
        Window::new(
            x0 - g,
            y0 - g,
            (x1 - x0 + 2 * g) as usize,
            (y1 - y0 + 2 * g) as usize,
        )
    }

    /// The offset field of the base, if it has one.
    #[must_use]
    pub fn offsets(&self) -> Option<&OffsetField> {
        match &self.base {
            Base::Heal { offsets } | Base::Diffuse { offsets } => Some(offsets),
            Base::Fill { offsets, .. } => offsets.as_ref(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The render's inputs and the base
// ---------------------------------------------------------------------------------------------

/// What one render gives the maths: the node's input `v`, the Fill's texture `h`, the node's key input `k` and the ramp's width.
#[derive(Clone, Copy)]
pub struct Render<'a> {
    /// The node's input picture (it must cover the pieces' boxes and their rim bands, widened by the sources).
    pub v: &'a Picture,
    /// The Fill's texture `h(x, y)` (the fine band of the photo), or none for 0 (grain alone). OR-02b and OR-12 decide how it is made.
    pub texture: Option<&'a dyn Fn(i64, i64) -> [f64; 3]>,
    /// The key input `k(x, y)` of the node, or none for 1.
    pub key: Option<&'a dyn Fn(i64, i64) -> f64>,
    /// The width of the edge ramp in analysis pixels (see [`RemovalMask::weight`]).
    pub edge_px: f64,
    /// The removal's noise seed (see [`grain::seed_of`]).
    pub seed: u32,
    /// Grain was added before the node (a Film node's), which the photo's noise knows nothing of: the grain is not bounded by
    /// [`PieceAnalysis::grain_share`] (`docs/37` section 4.3).
    pub unbounded_grain: bool,
}

impl fmt::Debug for Render<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Render")
            .field("v", &self.v)
            .field("edge_px", &self.edge_px)
            .field("seed", &self.seed)
            .finish_non_exhaustive()
    }
}

/// The base `b(p)` at a pixel: Heal's gather of `v` at `p + o` (exact copy: the offsets are whole pixels), or Fill's `F(p) + h(p)`.
#[must_use]
pub fn base_at(piece: &PieceAnalysis, ctx: &Render<'_>, x: i64, y: i64) -> [f64; 3] {
    match &piece.base {
        Base::Heal { offsets } | Base::Diffuse { offsets } => {
            let o = offsets.get(x, y);
            ctx.v
                .sample((x + i64::from(o[0])) as f64, (y + i64::from(o[1])) as f64)
        }
        Base::Fill { content, .. } => {
            let f = content.sample(x as f64, y as f64);
            match ctx.texture {
                Some(h) => {
                    let t = h(x, y);
                    [f[0] + t[0], f[1] + t[1], f[2] + t[2]]
                }
                None => f,
            }
        }
    }
}

/// The base at a rim-band pixel as the rim mismatch reads it (`s_k(x)` of section 4.2): Heal `v(x + o_k)` with the rim sample's own
/// offset, Fill `F(x)`.
fn rim_base(
    piece: &PieceAnalysis,
    ctx: &Render<'_>,
    offset_k: [i16; 2],
    x: i64,
    y: i64,
) -> Option<[f64; 3]> {
    match &piece.base {
        Base::Heal { .. } | Base::Diffuse { .. } => ctx
            .v
            .get(x + i64::from(offset_k[0]), y + i64::from(offset_k[1])),
        Base::Fill { content, .. } => Some(content.sample(x as f64, y as f64)),
    }
}

// ---------------------------------------------------------------------------------------------
// The per-render reduction
// ---------------------------------------------------------------------------------------------

/// What the reduction pass makes for one piece (spec sections 4.2, 4.3 and 7), once per render over whole bands.
#[derive(Debug, Clone, PartialEq)]
pub struct Reduction {
    /// The rim mismatch `delta_k` per rim sample and channel, capped: at most [`C_MAX_CODES`] from no correction, and for a
    /// content (`Base::Fill`) also up to [`C_MAX_CODES`] around the offset the samples have in common.
    pub delta_k: Vec<[f64; 3]>,
    /// The membrane `N(u)` at the tone grid's nodes (reading order).
    pub grid: Vec<[f64; 3]>,
    /// The covariance of the noise round the hole, from the rim band ([`noise::covariance`]).
    pub rim_noise: noise::Matrix,
    /// The covariance of the noise the base already has: the source footprint of a Heal, the content of a Fill.
    pub base_noise: noise::Matrix,
    /// The grain's matrix, `n = grain * z` (section 4.3): the square root of what the base is missing.
    pub grain: noise::Matrix,
}

impl Reduction {
    /// A reduction that changes nothing: `delta = 0` and no grain (a Heal then copies exactly).
    #[must_use]
    pub fn zero(piece: &PieceAnalysis) -> Self {
        Self {
            delta_k: vec![[0.0; 3]; piece.rim.len()],
            grid: vec![[0.0; 3]; piece.tone.node_count()],
            rim_noise: [[0.0; 3]; 3],
            base_noise: [[0.0; 3]; 3],
            grain: [[0.0; 3]; 3],
        }
    }

    /// The grain's standard deviation per channel.
    #[must_use]
    pub fn sigma(&self) -> [f64; 3] {
        std::array::from_fn(|c| self.grain[c].iter().map(|e| e * e).sum::<f64>().sqrt())
    }
}

/// The reduction pass for one piece: `delta_k`, the membrane on the grid and the grain. Fixed order throughout; the same
/// bits on any number of threads (it is single threaded and reads whole bands).
#[must_use]
pub fn reduce(piece: &PieceAnalysis, ctx: &Render<'_>) -> Reduction {
    let measured: Vec<Option<[f64; 3]>> = piece
        .rim
        .iter()
        .map(|sample| rim_mismatch(piece, ctx, sample))
        .collect();
    let delta_k = fill_along_rim(&cap_mismatch(&measured, &piece.base));
    let grid = piece.tone.membrane(&delta_k);

    let v = ctx.v;
    let w = piece.mask.window;
    let grown = |w: Window| {
        let g = noise::REACH / 2;
        Window::new(w.x - g as i64, w.y - g as i64, w.w + 2 * g, w.h + 2 * g)
    };
    // The rim bands lie in the piece's read box, round its mask.
    let mut picture = noise::Measure::new(grown(piece.read_box()), |a, b| v.get(a, b));
    let rim: Vec<noise::Pixel> = piece
        .rim_band
        .iter()
        .filter_map(|p| picture.pixel(i64::from(p[0]), i64::from(p[1])))
        .collect();
    // The base at each pixel of `H_d`: a Heal's where it copies from (kept at the pixel's own place), a Fill's of `F + h`.
    let mut content = noise::Measure::new(grown(w), |a, b| Some(base_at(piece, ctx, a, b)));
    let mut base = Vec::new();
    for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            if !piece.mask.in_filled(x, y) {
                continue;
            }
            let found = match &piece.base {
                Base::Heal { offsets } | Base::Diffuse { offsets } => {
                    let o = offsets.get(x, y);
                    picture.pixel(x + i64::from(o[0]), y + i64::from(o[1]))
                }
                Base::Fill { .. } => content.pixel(x, y),
            };
            if let Some((_, hp, held)) = found {
                base.push(([x, y], hp, held));
            }
        }
    }
    let rim_noise = noise::covariance(&rim);
    let base_noise = noise::covariance(&base);
    let share = if ctx.unbounded_grain {
        1.0
    } else {
        piece.grain_share
    };
    let grain = noise::positive_root(std::array::from_fn(|i| {
        std::array::from_fn(|j| share * rim_noise[i][j] - base_noise[i][j])
    }));
    Reduction {
        delta_k,
        grid,
        rim_noise,
        base_noise,
        grain,
    }
}

/// `delta_k` of section 4.2: the mean over the rim band of `v(x) - s_k(x)`, per channel, before the cap. Pixels that are outside the picture
/// or not finite are left out; `None` for a sample with no pixel left, which says nothing about its mismatch (it is not zero).
fn rim_mismatch(piece: &PieceAnalysis, ctx: &Render<'_>, sample: &RimSample) -> Option<[f64; 3]> {
    let offset_k = piece
        .offsets()
        .map_or([0, 0], |f| f.get(sample.pos[0], sample.pos[1]));
    let mut sum = [0.0f64; 3];
    let mut count = 0u64;
    for p in &sample.band {
        let (x, y) = (i64::from(p[0]), i64::from(p[1]));
        let (Some(v), Some(s)) = (ctx.v.get(x, y), rim_base(piece, ctx, offset_k, x, y)) else {
            continue;
        };
        let d = [v[0] - s[0], v[1] - s[1], v[2] - s[2]];
        if d.iter().all(|e| e.is_finite()) {
            for c in 0..3 {
                sum[c] += d[c];
            }
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let mut out = [0.0; 3];
    for c in 0..3 {
        let mean = sum[c] / count as f64;
        out[c] = if mean.is_finite() { mean } else { 0.0 };
    }
    Some(out)
}

/// The cap of section 4.2, which limits outliers. A Heal copies from the picture the node receives, so its samples have no
/// offset in common: each stays within [`C_MAX_CODES`] of 0. A content was made from another picture (at Input exposure 0 EV),
/// so all its samples may be off by the same large amount: with `M` the mean of the usable samples (per channel, in their
/// order), each stays between `min(-c, M - c)` and `max(c, M + c)`. A sample within `c` of 0 is left as it is.
fn cap_mismatch(measured: &[Option<[f64; 3]>], base: &Base) -> Vec<Option<[f64; 3]>> {
    let mut common = [0.0f64; 3];
    if matches!(base, Base::Fill { .. }) {
        let mut count = 0u64;
        for d in measured.iter().flatten() {
            for c in 0..3 {
                common[c] += d[c];
            }
            count += 1;
        }
        if count > 0 {
            common = common.map(|sum| sum / count as f64);
        }
    }
    let lo = common.map(|m| (m - C_MAX_CODES).min(-C_MAX_CODES));
    let hi = common.map(|m| (m + C_MAX_CODES).max(C_MAX_CODES));
    measured
        .iter()
        .map(|d| d.map(|d| std::array::from_fn(|c| d[c].max(lo[c]).min(hi[c]))))
        .collect()
}

/// The mismatch at every rim sample: a sample that has none takes it from the nearest samples on either side that have one, linear
/// in the arc length between them (the samples are equally spaced along the closed outline, so the steps count the length). With
/// one usable sample all take its value; 0 only when no sample is usable.
fn fill_along_rim(measured: &[Option<[f64; 3]>]) -> Vec<[f64; 3]> {
    let k = measured.len();
    // The first usable sample from `i` going by `step` (1 or `k - 1`, backwards), with the number of steps.
    let nearest =
        |i: usize, step: usize| (1..k).find_map(|d| measured[(i + d * step) % k].map(|v| (d, v)));
    measured
        .iter()
        .enumerate()
        .map(|(i, own)| {
            own.unwrap_or_else(|| match (nearest(i, k - 1), nearest(i, 1)) {
                (Some((da, a)), Some((db, b))) => {
                    let t = da as f64 / (da + db) as f64;
                    std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
                }
                _ => [0.0; 3],
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// The law
// ---------------------------------------------------------------------------------------------

/// The blend `out = v + m (f - v)` with its two exact cases: `m <= 0` (or not a number) gives `v`'s bits, `m >= 1` gives `f`'s. A
/// result that is not finite (`f` not finite, or an overflow) falls back to `v`.
#[must_use]
pub fn blend(v: [f64; 3], f: [f64; 3], m: f64) -> [f64; 3] {
    if m.is_nan() || m <= 0.0 {
        return v;
    }
    if m >= 1.0 {
        return if f.iter().all(|e| e.is_finite()) {
            f
        } else {
            v
        };
    }
    let mut out = [0.0; 3];
    for c in 0..3 {
        let o = v[c] + m * (f[c] - v[c]);
        out[c] = if o.is_finite() { o } else { v[c] };
    }
    out
}

/// The last step of the law for one pixel: `f = b + delta + n`, then the blend with `m`. `base`, `delta` and `n` are given, so the
/// second half of OR-07 can feed it a gather made through the render's geometry.
#[must_use]
pub fn finish_pixel(
    v: [f64; 3],
    base: [f64; 3],
    delta: [f64; 3],
    noise: [f64; 3],
    m: f64,
) -> [f64; 3] {
    let f = [
        base[0] + delta[0] + noise[0],
        base[1] + delta[1] + noise[1],
        base[2] + delta[2] + noise[2],
    ];
    blend(v, f, m)
}

/// The fill value `f(p) = b + delta + n` at a pixel of the render's photo frame.
#[must_use]
pub fn fill_value(
    piece: &PieceAnalysis,
    red: &Reduction,
    ctx: &Render<'_>,
    x: i64,
    y: i64,
) -> [f64; 3] {
    let b = base_at(piece, ctx, x, y);
    let delta = piece.tone.interp(&red.grid, x as f64, y as f64);
    let n = grain::noise_rgb(ctx.seed, x, y, &red.grain);
    [
        b[0] + delta[0] + n[0],
        b[1] + delta[1] + n[1],
        b[2] + delta[2] + n[2],
    ]
}

/// The node's key `m = w k` at a pixel, clamped to 0 to 1.
#[must_use]
pub fn key_at(piece: &PieceAnalysis, ctx: &Render<'_>, x: i64, y: i64) -> f64 {
    let w = piece.mask.weight(x, y, ctx.edge_px);
    if w == 0.0 {
        return 0.0;
    }
    let k = ctx.key.map_or(1.0, |f| f(x, y));
    (w * k).clamp(0.0, 1.0)
}

/// Applies one piece to `out` (which starts as a copy of the input, or holds the pieces applied before): every pixel with `m == 0`
/// is left untouched, so **outside `H_d` the bits are the input's**; inside `H` `m == 1` (`k` aside) and the pixel is the fill value.
pub fn render_piece(piece: &PieceAnalysis, red: &Reduction, ctx: &Render<'_>, out: &mut Picture) {
    let w = piece.mask.window;
    for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            let m = key_at(piece, ctx, x, y);
            if m == 0.0 {
                continue;
            }
            let Some(current) = out.get(x, y) else {
                continue;
            };
            if ctx.v.get(x, y).is_none() {
                continue;
            }
            let f = fill_value(piece, red, ctx, x, y);
            out.set(x, y, blend(current, f, m));
        }
    }
}

/// The whole removal: a copy of the input with every piece reduced and applied, in the list's order.
#[must_use]
pub fn render_pieces(pieces: &[PieceAnalysis], ctx: &Render<'_>) -> Picture {
    let mut out = ctx.v.clone();
    for piece in pieces {
        let red = reduce(piece, ctx);
        render_piece(piece, &red, ctx, &mut out);
    }
    out
}
