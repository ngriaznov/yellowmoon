//! The value opcodes of a DNG's `OpcodeList2` and `OpcodeList3` (`docs/38-dng-input.md` section 8).
//!
//! * `OpcodeList2` runs on the mosaic at R1/R3: after the levels, in list order, in place of the
//!   Sony vignetting table (the one-source rule, section 8.3). [`OpcodeStage::apply_mosaic`] is
//!   pointwise given the placement, so it is exact under tiling like R1 and R3.
//! * The value opcodes of `OpcodeList3` run at R6b, on the demosaiced image: each plane is divided
//!   by its gain `g0` of R4, the opcodes run, and the plane is multiplied by `g0` again
//!   ([`OpcodeStage::apply_rgb`]), so the operations see the values the file's own conversion
//!   would have.
//!
//! Positions follow the SDK (checked against `dng_validate`, `crates/ym-raw/tests/dng_opcodes_sdk.rs`):
//! the rows and columns of an area are those of the image the list acts on (the active area, for
//! lists 2 and 3); a `GainMap` sits at positions normalised over the whole of that image with the
//! pixel centre at `(index + 0.5) / size`; `FixVignetteRadial` measures the radius from
//! `centre * size` to the pixel centre, over the distance to the farthest corner of the image. The
//! values the opcodes see are the levels' output (`0` black, `1` white); a `DeltaPerRow` or
//! `DeltaPerColumn` of an integer image is in units of 1/65535 ([`OpcodeStage::integer_deltas`]).

use super::{CpuError, Mosaic, RgbImage};

/// The rows, columns and planes an opcode acts on (`AreaSpec`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpArea {
    /// First row.
    pub top: u32,
    /// First column.
    pub left: u32,
    /// One past the last row.
    pub bottom: u32,
    /// One past the last column.
    pub right: u32,
    /// First plane.
    pub plane: u32,
    /// Number of planes.
    pub planes: u32,
    /// Rows from one touched row to the next.
    pub row_pitch: u32,
    /// Columns from one touched column to the next.
    pub col_pitch: u32,
}

impl OpArea {
    fn hits(&self, row: u32, col: u32, plane: u32) -> bool {
        row >= self.top
            && row < self.bottom
            && col >= self.left
            && col < self.right
            && plane >= self.plane
            && plane < self.plane + self.planes
            && self.row_pitch > 0
            && self.col_pitch > 0
            && (row - self.top).is_multiple_of(self.row_pitch)
            && (col - self.left).is_multiple_of(self.col_pitch)
    }
}

/// A `GainMap`.
#[derive(Clone, Debug, PartialEq)]
pub struct GainMapOp {
    /// Where the gain applies.
    pub area: OpArea,
    /// Points down the map.
    pub points_v: usize,
    /// Points across the map.
    pub points_h: usize,
    /// Distance between points, as a fraction of the image height.
    pub spacing_v: f64,
    /// Distance between points, as a fraction of the image width.
    pub spacing_h: f64,
    /// Position of the first point, as a fraction of the image height.
    pub origin_v: f64,
    /// Position of the first point, as a fraction of the image width.
    pub origin_h: f64,
    /// Planes the map holds gains for.
    pub map_planes: usize,
    /// `points_v * points_h * map_planes` gains, plane fastest.
    pub gains: Vec<f32>,
}

impl GainMapOp {
    /// The gain at the normalised position `(x, y)` for opcode plane `plane`, bilinear and held at
    /// the end points.
    #[must_use]
    pub fn gain_at(&self, x: f64, y: f64, plane: u32) -> f64 {
        let mp = (plane.saturating_sub(self.area.plane) as usize).min(self.map_planes.max(1) - 1);
        let axis = |pos: f64, origin: f64, spacing: f64, n: usize| -> (usize, usize, f64) {
            if n <= 1 || spacing <= 0.0 {
                return (0, 0, 0.0);
            }
            let t = ((pos - origin) / spacing).clamp(0.0, (n - 1) as f64);
            let i = (t.floor() as usize).min(n - 2);
            (i, i + 1, t - i as f64)
        };
        let (v0, v1, fv) = axis(y, self.origin_v, self.spacing_v, self.points_v);
        let (h0, h1, fh) = axis(x, self.origin_h, self.spacing_h, self.points_h);
        let g = |v: usize, h: usize| {
            self.gains
                .get((v * self.points_h + h) * self.map_planes + mp)
                .copied()
                .map_or(1.0, f64::from)
        };
        let top = g(v0, h0) + (g(v0, h1) - g(v0, h0)) * fh;
        let bottom = g(v1, h0) + (g(v1, h1) - g(v1, h0)) * fh;
        top + (bottom - top) * fv
    }
}

/// One value opcode.
#[derive(Clone, Debug, PartialEq)]
pub enum ValueOp {
    /// `DeltaPerRow`: adds `deltas[i]` to touched row `i`.
    DeltaPerRow(OpArea, Vec<f32>),
    /// `DeltaPerColumn`.
    DeltaPerColumn(OpArea, Vec<f32>),
    /// `ScalePerRow`: multiplies touched row `i` by `scales[i]`.
    ScalePerRow(OpArea, Vec<f32>),
    /// `ScalePerColumn`.
    ScalePerColumn(OpArea, Vec<f32>),
    /// `MapTable`: the value (as a 16-bit code) indexes the table.
    MapTable(OpArea, Vec<u16>),
    /// `MapPolynomial`: `sum c_i x^i` of the value.
    MapPolynomial(OpArea, Vec<f64>),
    /// `GainMap`.
    GainMap(GainMapOp),
    /// `FixVignetteRadial`: the value times `1 + k0 r^2 + k1 r^4 + ... + k4 r^10`.
    FixVignetteRadial {
        /// The five coefficients.
        k: [f64; 5],
        /// The optical centre as a fraction of the image.
        centre: [f64; 2],
    },
}

impl ValueOp {
    /// Whether the opcode corrects vignetting (`GainMap` or `FixVignetteRadial`): the kind that
    /// `decode.lens_corrections` switches off.
    #[must_use]
    pub fn is_vignetting(&self) -> bool {
        matches!(
            self,
            ValueOp::GainMap(_) | ValueOp::FixVignetteRadial { .. }
        )
    }
}

/// A list of value opcodes and the image it acts on.
#[derive(Clone, Debug, PartialEq)]
pub struct OpcodeStage {
    ops: Vec<ValueOp>,
    /// Size of the image the list acts on (the active area).
    space: [usize; 2],
    /// Where the frame's `(0, 0)` pixel sits in that image.
    offset: [usize; 2],
    integer_deltas: bool,
}

impl OpcodeStage {
    /// A stage of `ops` on an image of `space_w x space_h` pixels, of which the frame starts at
    /// `offset`. `integer_deltas` is true for a file of integer samples (a delta is in units of
    /// 1/65535) and false for floating point ones (a delta is in normalised units).
    #[must_use]
    pub fn new(
        ops: Vec<ValueOp>,
        space_w: usize,
        space_h: usize,
        offset: (usize, usize),
        integer_deltas: bool,
    ) -> OpcodeStage {
        OpcodeStage {
            ops,
            space: [space_w.max(1), space_h.max(1)],
            offset: [offset.0, offset.1],
            integer_deltas,
        }
    }

    /// The opcodes, in order.
    #[must_use]
    pub fn ops(&self) -> &[ValueOp] {
        &self.ops
    }

    /// Whether there is nothing to apply.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Whether the stage has an opcode of the vignetting kind.
    #[must_use]
    pub fn has_vignetting(&self) -> bool {
        self.ops.iter().any(ValueOp::is_vignetting)
    }

    /// The stage without its vignetting opcodes (`decode.lens_corrections` off), or `None` when
    /// nothing else is left.
    #[must_use]
    pub fn without_vignetting(&self) -> Option<OpcodeStage> {
        let ops: Vec<ValueOp> = self
            .ops
            .iter()
            .filter(|o| !o.is_vignetting())
            .cloned()
            .collect();
        (!ops.is_empty()).then(|| OpcodeStage {
            ops,
            ..self.clone()
        })
    }

    /// The vignetting opcodes of the stage alone (`GainMap`, `FixVignetteRadial`).
    #[must_use]
    pub fn without_non_vignetting(&self) -> Option<OpcodeStage> {
        let ops: Vec<ValueOp> = self
            .ops
            .iter()
            .filter(|o| o.is_vignetting())
            .cloned()
            .collect();
        (!ops.is_empty()).then(|| OpcodeStage {
            ops,
            ..self.clone()
        })
    }

    /// This stage followed by the vignetting opcodes (`GainMap`, `FixVignetteRadial`) of `later`,
    /// which acts on the same image. The fit view uses it to bring a list 3's smooth vignetting onto
    /// the mosaic, where it is applied before the binning (`docs/38` section 28).
    #[must_use]
    pub fn then_vignetting_of(&self, later: &OpcodeStage) -> OpcodeStage {
        let mut ops = self.ops.clone();
        ops.extend(later.ops.iter().filter(|o| o.is_vignetting()).cloned());
        OpcodeStage {
            ops,
            ..self.clone()
        }
    }

    /// Whether the deltas are in units of 1/65535.
    #[must_use]
    pub fn integer_deltas(&self) -> bool {
        self.integer_deltas
    }

    /// The size of the image the list acts on.
    #[must_use]
    pub fn space(&self) -> [usize; 2] {
        self.space
    }

    /// The position of the frame in that image.
    #[must_use]
    pub fn offset(&self) -> [usize; 2] {
        self.offset
    }

    /// The value after all opcodes for the sample `v` at image position `(row, col)` of plane
    /// `plane`.
    #[must_use]
    pub fn apply_one(&self, v: f32, row: u32, col: u32, plane: u32) -> f32 {
        let mut v = v;
        for op in &self.ops {
            v = self.apply_op(op, v, row, col, plane);
        }
        v
    }

    fn apply_op(&self, op: &ValueOp, v: f32, row: u32, col: u32, plane: u32) -> f32 {
        let at = |a: &OpArea| a.hits(row, col, plane);
        let delta_unit = if self.integer_deltas {
            1.0 / 65_535.0
        } else {
            1.0
        };
        match op {
            ValueOp::DeltaPerRow(a, d) if at(a) => {
                let i = ((row - a.top) / a.row_pitch) as usize;
                v + d.get(i).copied().unwrap_or(0.0) * delta_unit
            }
            ValueOp::DeltaPerColumn(a, d) if at(a) => {
                let i = ((col - a.left) / a.col_pitch) as usize;
                v + d.get(i).copied().unwrap_or(0.0) * delta_unit
            }
            ValueOp::ScalePerRow(a, s) if at(a) => {
                let i = ((row - a.top) / a.row_pitch) as usize;
                v * s.get(i).copied().unwrap_or(1.0)
            }
            ValueOp::ScalePerColumn(a, s) if at(a) => {
                let i = ((col - a.left) / a.col_pitch) as usize;
                v * s.get(i).copied().unwrap_or(1.0)
            }
            ValueOp::MapTable(a, t) if at(a) && !t.is_empty() => {
                let code = (v.clamp(0.0, 1.0) * 65_535.0 + 0.5) as usize;
                f32::from(t[code.min(t.len() - 1)]) / 65_535.0
            }
            ValueOp::MapPolynomial(a, c) if at(a) => {
                let x = f64::from(v.clamp(0.0, 1.0));
                let y = c.iter().rev().fold(0.0, |acc, k| acc * x + k);
                y.clamp(0.0, 1.0) as f32
            }
            ValueOp::GainMap(m) if at(&m.area) => {
                let x = (f64::from(col) + 0.5) / self.space[0] as f64;
                let y = (f64::from(row) + 0.5) / self.space[1] as f64;
                v * m.gain_at(x, y, plane) as f32
            }
            ValueOp::FixVignetteRadial { k, centre } => {
                let (w, h) = (self.space[0] as f64, self.space[1] as f64);
                let (cx, cy) = (centre[0] * w, centre[1] * h);
                let far = |c: f64, n: f64| c.max(n - c);
                let max_dist = far(cx, w).hypot(far(cy, h));
                let (dx, dy) = (f64::from(col) + 0.5 - cx, f64::from(row) + 0.5 - cy);
                let r2 = (dx * dx + dy * dy) / (max_dist * max_dist);
                let g = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * (k[3] + r2 * k[4]))));
                v * g as f32
            }
            _ => v,
        }
    }

    /// The unit a delta is in: 1/65535 for integer samples, 1 for floating point ones.
    #[must_use]
    pub fn delta_unit(&self) -> f32 {
        if self.integer_deltas {
            1.0 / 65_535.0
        } else {
            1.0
        }
    }

    /// Applies the opcodes to a balanced mosaic (after R4), in place: each sample is multiplied by
    /// the reciprocal of its colour's R4 gain `g0`, run through the opcodes (which see plane 0 at
    /// every photosite) and multiplied by the gain again, so that they act on the file's own values
    /// (`docs/38` section 28). The reciprocal is formed once in `f32` and multiplied, as the device
    /// does. Pointwise given the placement (exact under tiling).
    pub fn apply_mosaic(&self, m: &mut Mosaic, g0: [f32; 3]) {
        if self.is_empty() {
            return;
        }
        let w = m.width.max(1);
        let (x0, y0) = (m.place.x0 + self.offset[0], m.place.y0 + self.offset[1]);
        let cfa = m.cfa;
        let g = g0.map(|g| if g > 0.0 { g } else { 1.0 });
        let inv = g.map(|g| 1.0 / g);
        for (y, row) in m.data.chunks_mut(w).enumerate() {
            for (x, v) in row.iter_mut().enumerate() {
                let c = cfa.color_at(x & 1, y & 1).plane();
                *v = self.apply_one(*v * inv[c], (y0 + y) as u32, (x0 + x) as u32, 0) * g[c];
            }
        }
    }

    /// The opcodes on the samples of one buffer of a mosaic that has no 2 by 2 pattern (X-Trans, four
    /// colours, a block mosaic, a monochrome raw), with no gains around them: the values are the
    /// levels' output. `data` is `width` samples a row, at `place` in the frame.
    pub fn apply_samples(&self, data: &mut [f32], width: usize, place: crate::cpu::Placement) {
        if self.is_empty() {
            return;
        }
        let w = width.max(1);
        let (x0, y0) = (place.x0 + self.offset[0], place.y0 + self.offset[1]);
        for (y, row) in data.chunks_mut(w).enumerate() {
            for (x, v) in row.iter_mut().enumerate() {
                *v = self.apply_one(*v, (y0 + y) as u32, (x0 + x) as u32, 0);
            }
        }
    }

    /// The opcodes on an image binned by `k` (each pixel the mean of `k` by `k` photosites, `place` in
    /// binned pixels). At `k = 1` it is [`apply_rgb`](Self::apply_rgb). At `k > 1` only the
    /// vignetting kinds (`GainMap`, `FixVignetteRadial`) run, each evaluated at the full-resolution
    /// position of the bin's centre, `(place + index) * k + k / 2`; the other kinds have no row, column
    /// or single value to act on in a bin and are left out (`docs/38` section 28).
    ///
    /// # Errors
    ///
    /// [`CpuError::Mismatch`] for an image whose buffer is not `3 * width * height`.
    pub fn apply_rgb_binned(
        &self,
        img: &mut RgbImage,
        g0: [f32; 3],
        k: usize,
    ) -> Result<(), CpuError> {
        if k <= 1 {
            return self.apply_rgb(img, g0);
        }
        let Some(stage) = self.without_non_vignetting() else {
            return Ok(());
        };
        let n = img.width * img.height;
        if img.data.len() != 3 * n {
            return Err(CpuError::Mismatch("an RGB image of the wrong size".into()));
        }
        let (x0, y0) = (img.place.x0, img.place.y0);
        let w = img.width.max(1);
        let (ox, oy) = (stage.offset[0], stage.offset[1]);
        for (c, plane) in img.data.chunks_mut(n.max(1)).enumerate().take(3) {
            let g = if g0[c] > 0.0 { g0[c] } else { 1.0 };
            let inv = 1.0 / g;
            for (i, v) in plane.iter_mut().enumerate() {
                let (x, y) = (i % w, i / w);
                let col = ((x0 + x) * k + k / 2 + ox) as u32;
                let row = ((y0 + y) * k + k / 2 + oy) as u32;
                *v = stage.apply_one(*v * inv, row, col, c as u32) * g;
            }
        }
        Ok(())
    }

    /// R6b: applies the opcodes to the demosaiced image, each plane multiplied by the reciprocal of
    /// its `g0` of R4 beforehand and by `g0` afterwards.
    ///
    /// # Errors
    ///
    /// [`CpuError::Mismatch`] for an image whose buffer is not `3 * width * height`.
    pub fn apply_rgb(&self, img: &mut RgbImage, g0: [f32; 3]) -> Result<(), CpuError> {
        if self.is_empty() {
            return Ok(());
        }
        let n = img.width * img.height;
        if img.data.len() != 3 * n {
            return Err(CpuError::Mismatch("an RGB image of the wrong size".into()));
        }
        let (x0, y0) = (img.place.x0 + self.offset[0], img.place.y0 + self.offset[1]);
        let w = img.width.max(1);
        for (c, plane) in img.data.chunks_mut(n.max(1)).enumerate().take(3) {
            let g = if g0[c] > 0.0 { g0[c] } else { 1.0 };
            let inv = 1.0 / g;
            for (i, v) in plane.iter_mut().enumerate() {
                let (x, y) = (i % w, i / w);
                *v = self.apply_one(*v * inv, (y0 + y) as u32, (x0 + x) as u32, c as u32) * g;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{Cfa, Placement};

    fn whole(w: usize, h: usize, planes: u32) -> OpArea {
        OpArea {
            top: 0,
            left: 0,
            bottom: h as u32,
            right: w as u32,
            plane: 0,
            planes,
            row_pitch: 1,
            col_pitch: 1,
        }
    }

    fn flat(w: usize, h: usize, v: f32) -> Mosaic {
        let mut m = Mosaic::new(w, h, Cfa::RGGB);
        m.data.fill(v);
        m
    }

    #[test]
    fn per_row_and_column_ops() {
        let a = whole(4, 3, 1);
        let stage = OpcodeStage::new(
            vec![
                ValueOp::ScalePerRow(a, vec![1.0, 2.0, 3.0]),
                ValueOp::DeltaPerColumn(a, vec![0.0, 65_535.0 * 0.1, 0.0, 0.0]),
            ],
            4,
            3,
            (0, 0),
            true,
        );
        let mut m = flat(4, 3, 0.2);
        stage.apply_mosaic(&mut m, [1.0; 3]);
        assert!((m.data[0] - 0.2).abs() < 1e-6);
        assert!((m.data[1] - 0.3).abs() < 1e-6); // delta of 0.1 in 1/65535 units
        assert!((m.data[4 + 2] - 0.4).abs() < 1e-6);
        assert!((m.data[8 + 3] - 0.6).abs() < 1e-6);
    }

    #[test]
    fn float_deltas_are_normalised() {
        let a = whole(2, 1, 1);
        let stage = OpcodeStage::new(
            vec![ValueOp::DeltaPerColumn(a, vec![0.0, 0.25])],
            2,
            1,
            (0, 0),
            false,
        );
        let mut m = flat(2, 1, 0.5);
        stage.apply_mosaic(&mut m, [1.0; 3]);
        assert_eq!(m.data, vec![0.5, 0.75]);
    }

    #[test]
    fn pitch_touches_every_other_column() {
        let mut a = whole(4, 1, 1);
        a.col_pitch = 2;
        let stage = OpcodeStage::new(
            vec![ValueOp::ScalePerColumn(a, vec![2.0, 3.0])],
            4,
            1,
            (0, 0),
            true,
        );
        let mut m = flat(4, 1, 1.0);
        stage.apply_mosaic(&mut m, [1.0; 3]);
        assert_eq!(m.data, vec![2.0, 1.0, 3.0, 1.0]);
    }

    #[test]
    fn table_and_polynomial_map_normalised_values() {
        let a = whole(3, 1, 1);
        let table: Vec<u16> = (0..=65_535u32).map(|i| (65_535 - i) as u16).collect();
        let stage = OpcodeStage::new(vec![ValueOp::MapTable(a, table)], 3, 1, (0, 0), true);
        let mut m = Mosaic::new(3, 1, Cfa::RGGB);
        m.data = vec![0.0, 0.25, 1.0];
        stage.apply_mosaic(&mut m, [1.0; 3]);
        assert!((m.data[0] - 1.0).abs() < 1e-6);
        assert!((m.data[1] - 0.75).abs() < 1e-4);
        assert!(m.data[2].abs() < 1e-6);
        let poly = OpcodeStage::new(
            vec![ValueOp::MapPolynomial(a, vec![0.1, 0.5, 0.4])],
            3,
            1,
            (0, 0),
            true,
        );
        let mut m = Mosaic::new(3, 1, Cfa::RGGB);
        m.data = vec![0.0, 0.5, 1.0];
        poly.apply_mosaic(&mut m, [1.0; 3]);
        assert!((m.data[0] - 0.1).abs() < 1e-6);
        assert!((m.data[1] - (0.1 + 0.25 + 0.1)).abs() < 1e-6);
        assert!((m.data[2] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_binned_image_gets_the_vignetting_kinds_at_the_bin_centres_only() {
        let (w, h, k) = (64usize, 48usize, 4usize);
        let stage = OpcodeStage::new(
            vec![
                ValueOp::ScalePerRow(whole(w, h, 3), vec![0.5; h]),
                ValueOp::FixVignetteRadial {
                    k: [0.4, -0.1, 0.0, 0.0, 0.0],
                    centre: [0.5, 0.5],
                },
            ],
            w,
            h,
            (0, 0),
            true,
        );
        let (bw, bh) = (w / k, h / k);
        let mut img = RgbImage::new(bw, bh);
        img.data.iter_mut().for_each(|v| *v = 0.6);
        let want = img.clone();
        stage
            .apply_rgb_binned(&mut img, [1.0; 3], k)
            .expect("binned");
        for y in 0..bh {
            for x in 0..bw {
                // The value the full-resolution image has at the bin's centre photosite, with the
                // scale of the row left out.
                let full = stage
                    .without_non_vignetting()
                    .expect("a vignetting opcode")
                    .apply_one(0.6, (y * k + k / 2) as u32, (x * k + k / 2) as u32, 1);
                assert!((img.data[bw * bh + y * bw + x] - full).abs() < 1e-6);
            }
        }
        // The centre of the frame is nearly untouched, the corner is lifted: not a corner gradient.
        let c = img.data[bw * bh + (bh / 2) * bw + bw / 2];
        let corner = img.data[bw * bh + bw - 1];
        assert!((c - 0.6).abs() < 0.02 && corner > 0.65, "{c} {corner}");
        // k = 1 is `apply_rgb`.
        let (mut a, mut b) = (want.clone(), want);
        stage.apply_rgb_binned(&mut a, [1.0; 3], 1).expect("k 1");
        stage.apply_rgb(&mut b, [1.0; 3]).expect("rgb");
        assert_eq!(a.data, b.data);
    }

    #[test]
    fn gain_map_is_bilinear_at_pixel_centres_of_the_whole_image() {
        let (w, h) = (8usize, 4usize);
        let map = GainMapOp {
            area: whole(w, h, 1),
            points_v: 2,
            points_h: 2,
            spacing_v: 1.0,
            spacing_h: 1.0,
            origin_v: 0.0,
            origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.0, 2.0, 1.0, 2.0],
        };
        let stage = OpcodeStage::new(vec![ValueOp::GainMap(map)], w, h, (0, 0), true);
        let mut m = flat(w, h, 1.0);
        stage.apply_mosaic(&mut m, [1.0; 3]);
        // Column 0 centre is at 1/16 of the width, column 7 at 15/16.
        assert!((m.data[0] - (1.0 + 1.0 / 16.0)).abs() < 1e-6);
        assert!((m.data[7] - (1.0 + 15.0 / 16.0)).abs() < 1e-6);
    }

    #[test]
    fn vignette_radial_matches_the_formula() {
        let (w, h) = (10usize, 6usize);
        let k = [0.2, -0.05, 0.0, 0.0, 0.0];
        let stage = OpcodeStage::new(
            vec![ValueOp::FixVignetteRadial {
                k,
                centre: [0.5, 0.5],
            }],
            w,
            h,
            (0, 0),
            true,
        );
        let mut m = flat(w, h, 1.0);
        stage.apply_mosaic(&mut m, [1.0; 3]);
        // Pixel (9, 5): offset (4.5, 2.5) of a maximum distance hypot(5, 3).
        let r2 = (4.5f64 * 4.5 + 2.5 * 2.5) / (25.0 + 9.0);
        let g = 1.0 + 0.2 * r2 - 0.05 * r2 * r2;
        assert!((f64::from(m.data[5 * w + 9]) - g).abs() < 1e-6);
    }

    #[test]
    fn tiles_equal_the_frame() {
        let (w, h) = (24usize, 16usize);
        let map = GainMapOp {
            area: whole(w, h, 1),
            points_v: 3,
            points_h: 3,
            spacing_v: 0.5,
            spacing_h: 0.5,
            origin_v: 0.0,
            origin_h: 0.0,
            map_planes: 1,
            gains: vec![1.0, 1.1, 1.3, 1.0, 1.2, 1.4, 0.9, 1.0, 1.5],
        };
        let a = whole(w, h, 1);
        let stage = OpcodeStage::new(
            vec![
                ValueOp::ScalePerColumn(a, (0..w).map(|i| 1.0 + i as f32 * 0.01).collect()),
                ValueOp::GainMap(map),
                ValueOp::FixVignetteRadial {
                    k: [0.1, 0.0, 0.0, 0.0, 0.0],
                    centre: [0.4, 0.6],
                },
            ],
            w,
            h,
            (0, 0),
            true,
        );
        let mut full = Mosaic::new(w, h, Cfa::RGGB);
        for (i, v) in full.data.iter_mut().enumerate() {
            *v = 0.1 + (i % 7) as f32 * 0.1;
        }
        let mut tile = Mosaic::new(10, 8, Cfa::RGGB);
        tile.place = Placement::whole(w, h).offset(6, 4);
        for y in 0..8 {
            for x in 0..10 {
                tile.data[y * 10 + x] = full.data[(y + 4) * w + x + 6];
            }
        }
        stage.apply_mosaic(&mut full, [1.0; 3]);
        stage.apply_mosaic(&mut tile, [1.0; 3]);
        for y in 0..8 {
            for x in 0..10 {
                assert_eq!(tile.data[y * 10 + x], full.data[(y + 4) * w + x + 6]);
            }
        }
    }

    #[test]
    fn rgb_ops_run_on_the_values_before_the_gains() {
        let a = whole(2, 1, 3);
        let stage = OpcodeStage::new(
            vec![ValueOp::MapPolynomial(a, vec![0.0, 0.0, 1.0])],
            2,
            1,
            (0, 0),
            true,
        );
        let mut img = RgbImage::new(2, 1);
        // Red 0.5 * g0 (2.0), green 0.5, blue 0.25 * g0 (4.0).
        img.data = vec![1.0, 1.0, 0.5, 0.5, 1.0, 1.0];
        stage.apply_rgb(&mut img, [2.0, 1.0, 4.0]).expect("rgb");
        // x^2 on the unbalanced values, times g0 again.
        assert!((img.data[0] - 0.25 * 2.0).abs() < 1e-6);
        assert!((img.data[2] - 0.25).abs() < 1e-6);
        assert!((img.data[4] - 0.0625 * 4.0).abs() < 1e-6);
    }

    #[test]
    fn vignetting_ops_can_be_dropped() {
        let a = whole(2, 2, 1);
        let stage = OpcodeStage::new(
            vec![
                ValueOp::ScalePerRow(a, vec![2.0, 2.0]),
                ValueOp::FixVignetteRadial {
                    k: [0.5, 0.0, 0.0, 0.0, 0.0],
                    centre: [0.5, 0.5],
                },
            ],
            2,
            2,
            (0, 0),
            true,
        );
        assert!(stage.has_vignetting());
        let rest = stage.without_vignetting().expect("scale is left");
        assert_eq!(rest.ops().len(), 1);
        assert!(!rest.has_vignetting());
        let only = OpcodeStage::new(
            vec![ValueOp::FixVignetteRadial {
                k: [0.5, 0.0, 0.0, 0.0, 0.0],
                centre: [0.5, 0.5],
            }],
            2,
            2,
            (0, 0),
            true,
        );
        assert!(only.without_vignetting().is_none());
    }
}
