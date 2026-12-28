//! The analysis of a removal's pieces (task OR-06; `docs/37` sections 3.1, 3.2, 3.8 and 6.2).
//!
//! [`crate::holes`] makes the hole of a removal. This module turns a hole into what the apply consumes
//! ([`ym_color::removal::PieceAnalysis`], one for each connected piece), and holds what the worker of `ym-core` needs that does not
//! depend on the settings types:
//!
//! * [`piece_masks`]: the mask of each piece (`H`, its own band, the distance for the ramp), from the hole's combined mask;
//! * [`ForbiddenSet`]: the holes of the node's other removals and of earlier Removal nodes, dilated by the rim band, where no
//!   source may lie (section 3.8);
//! * [`FieldSource`]: the trait a method implements: [`HealSource`] (OR-08's search, wired in OR-07b) and Fill (OR-12);
//!   [`CompositeSource`] dispatches a piece to the method it resolved to, [`NotBuilt`] says a method is not there, and
//!   [`TestField`] is the analytic double (a constant offset or a ramp, a constant content) that
//!   `RemovalAnalyser::fake` and the `YELLOWMOON_TEST_REMOVAL` hook of `ym-core` use;
//! * [`analyse_piece`]: one piece's field (a manual offset needs no search), checked against the photo's edge, the forbidden set and
//!   the piece's own hole, then the rim samples and the tone grid;
//! * [`refine_selection`]: Refine edges of a Brush or an Object selection on the analysis picture's luma (the guided filter of
//!   the masks, `ym_color::mask_raster`), done before [`crate::holes::build_hole`];
//! * [`search_window`]: the window the search reads (the box of `H_d` grown by the search radius, cut to the photo).
//!
//! Everything is `f64`, has no random part and is single threaded, so the bytes do not depend on the number of threads.

use ym_color::mask_raster::{
    Area, PLANE_ONE, RasterSteps, SourcePlane, draw_strokes, guided, quantise,
};
use ym_color::removal::{
    Base, CELL_BAND, CELL_HOLE, ContentGrid, OffsetField, Picture, PieceAnalysis, RemovalError,
    RemovalMask, Window, double,
};

use crate::heal::{HealContext, HealError, HealOptions, Mask as HealMask, Picture as HealPicture};
use crate::holes::{
    Frame, HealPath, Hole, HoleError, ObjectSelection, Piece, Resolved, Selection, dilate,
};
use crate::skin::SkinRestriction;

// ---------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------

/// The smallest search radius of a Heal as a fraction of the long edge (`docs/37` section 3.4: `clamp(8 t, 0.02, 0.12) L`).
pub const HEAL_RADIUS_MIN: f64 = 0.02;
/// The largest search radius of a Heal as a fraction of the long edge.
pub const HEAL_RADIUS_MAX: f64 = 0.12;
/// A Heal's search radius in thicknesses of the piece.
pub const HEAL_RADIUS_OF_THICKNESS: f64 = 8.0;
/// A Fill's search radius as a fraction of the long edge (`docs/37` section 3.1: at most 0.30 `L`).
pub const FILL_RADIUS: f64 = 0.30;
/// The rim band's reach `b_r` in pixels at least (`docs/37` section 3.4: `max(3 px, 0.003 L)`).
pub const RIM_BAND_MIN_PX: f64 = 3.0;
/// The rim band's reach as a fraction of the long edge.
pub const RIM_BAND_FRACTION: f64 = 0.003;
/// A manual source's offset is held to this many analysis pixels (the field holds two `i16`).
pub const OFFSET_LIMIT_PX: f64 = 32_767.0;

/// The reach `b_r` of the rim band at this frame, in pixels.
#[must_use]
pub fn rim_band_px(frame: Frame) -> f64 {
    RIM_BAND_MIN_PX.max(RIM_BAND_FRACTION * frame.long_edge() as f64)
}

/// The search radius of a piece in pixels (`docs/37` sections 3.1 and 3.4): a Heal's `clamp(8 t, 0.02, 0.12) L`, a Fill's `0.30 L`.
#[must_use]
pub fn search_radius_px(piece: &Piece, resolved: Resolved, frame: Frame) -> f64 {
    let long = frame.long_edge() as f64;
    match resolved {
        Resolved::Heal => {
            (HEAL_RADIUS_OF_THICKNESS * piece.thickness).clamp(HEAL_RADIUS_MIN, HEAL_RADIUS_MAX)
                * long
        }
        Resolved::Fill => FILL_RADIUS * long,
    }
}

/// The window the search of a piece reads: the box of its filled area grown by the search radius, cut to the photo
/// (`docs/37` section 3.2: "for each removal, the box of `H_d` grown by the search radius").
#[must_use]
pub fn search_window(
    mask: &RemovalMask,
    piece: &Piece,
    resolved: Resolved,
    frame: Frame,
) -> Window {
    let r = search_radius_px(piece, resolved, frame).ceil() as i64;
    let w = mask.window;
    let x0 = (w.x - r).max(0);
    let y0 = (w.y - r).max(0);
    let x1 = (w.x1() + r).min(frame.width as i64).max(x0);
    let y1 = (w.y1() + r).min(frame.height as i64).max(y0);
    Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize)
}

// ---------------------------------------------------------------------------------------------
// The mask of each piece
// ---------------------------------------------------------------------------------------------

/// The mask of every piece of the hole, in the order of [`Hole::pieces`]: the piece's own pixels are `H` (cell 2), the pixels within
/// the piece's own band of it are the band (cell 1), and a pixel of another piece's `H` is outside (cell 0). The box is the piece's
/// box grown by its band, cut to the photo, as [`crate::holes::build_hole`] makes it. The cells carry the distance of the ramp
/// ([`RemovalMask`]).
///
/// # Errors
/// [`RemovalError::BadMask`] if the hole's mask does not match its pieces (a hole made by hand).
pub fn piece_masks(hole: &Hole) -> Result<Vec<RemovalMask>, RemovalError> {
    if hole.is_empty() {
        return Ok(Vec::new());
    }
    let win = hole.mask.window;
    let (ww, wh) = (win.w, win.h);
    let whole = Area::whole(hole.frame.width, hole.frame.height);
    // The pieces' labels, in reading order of their first pixel (the order build_hole gave them).
    let mut label = vec![u32::MAX; ww * wh];
    let mut count = 0u32;
    let mut stack: Vec<usize> = Vec::new();
    let in_h = |i: usize| {
        hole.mask
            .in_hole(win.x + (i % ww) as i64, win.y + (i / ww) as i64)
    };
    for start in 0..ww * wh {
        if label[start] != u32::MAX || !in_h(start) {
            continue;
        }
        label[start] = count;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = ((i % ww) as i64, (i / ww) as i64);
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= ww as i64 || ny >= wh as i64 {
                        continue;
                    }
                    let j = ny as usize * ww + nx as usize;
                    if label[j] == u32::MAX && in_h(j) {
                        label[j] = count;
                        stack.push(j);
                    }
                }
            }
        }
        count += 1;
    }
    if count as usize != hole.pieces.len() {
        return Err(RemovalError::BadMask);
    }
    let mut out = Vec::with_capacity(hole.pieces.len());
    for piece in &hole.pieces {
        let id = piece.index as u32;
        let g = piece.bbox.grown(piece.band_px.ceil() as usize + 1, &whole);
        let mut own = vec![false; g.w * g.h];
        for y in piece.bbox.y..piece.bbox.y1() {
            for x in piece.bbox.x..piece.bbox.x1() {
                let i = (y - win.y) as usize * ww + (x - win.x) as usize;
                if label[i] == id {
                    own[(y - g.y) as usize * g.w + (x - g.x) as usize] = true;
                }
            }
        }
        let band = dilate(&own, g.w, g.h, piece.band_px);
        let window = Window::new(g.x, g.y, g.w, g.h);
        let mask = RemovalMask::from_fn(window, |x, y| {
            let k = (y - g.y) as usize * g.w + (x - g.x) as usize;
            if own[k] {
                return CELL_HOLE;
            }
            let other = win
                .contains_xy(x, y)
                .is_some_and(|i| label[i] != u32::MAX && label[i] != id);
            if band[k] && !other { CELL_BAND } else { 0 }
        })?;
        out.push(mask);
    }
    Ok(out)
}

trait AreaIndex {
    fn contains_xy(&self, x: i64, y: i64) -> Option<usize>;
}

impl AreaIndex for Area {
    fn contains_xy(&self, x: i64, y: i64) -> Option<usize> {
        (x >= self.x && y >= self.y && x < self.x1() && y < self.y1())
            .then(|| (y - self.y) as usize * self.w + (x - self.x) as usize)
    }
}

// ---------------------------------------------------------------------------------------------
// The forbidden set
// ---------------------------------------------------------------------------------------------

/// The pixels no source may lie on: the filled areas of other removals' holes (this node's, and earlier Removal nodes'), grown by a
/// margin (`docs/37` section 3.8: "dilated by the rim band and the patch radius").
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ForbiddenSet {
    parts: Vec<(Area, Vec<bool>)>,
}

impl ForbiddenSet {
    /// An empty set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds the filled area `H_d` of `hole` grown by `margin` pixels (a square, so that it holds the rim band's disc and the patch).
    pub fn add_hole(&mut self, hole: &Hole, margin: usize) {
        if hole.is_empty() {
            return;
        }
        let whole = Area::whole(hole.frame.width, hole.frame.height);
        let src = hole.mask.window;
        let g = src.grown(margin, &whole);
        let mut grid = vec![false; g.w * g.h];
        for y in src.y..src.y1() {
            for x in src.x..src.x1() {
                if hole.mask.in_filled(x, y) {
                    grid[(y - g.y) as usize * g.w + (x - g.x) as usize] = true;
                }
            }
        }
        let grid = grow_square(&grid, g.w, g.h, margin);
        self.parts.push((g, grid));
    }

    /// Whether the pixel is forbidden.
    #[must_use]
    pub fn contains(&self, x: i64, y: i64) -> bool {
        self.parts
            .iter()
            .any(|(g, grid)| g.contains_xy(x, y).is_some_and(|i| grid[i]))
    }

    /// Whether the set holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
}

/// `grid` grown by `m` pixels in the Chebyshev sense (a square window), by two prefix-sum passes.
pub(crate) fn grow_square(grid: &[bool], w: usize, h: usize, m: usize) -> Vec<bool> {
    if m == 0 {
        return grid.to_vec();
    }
    let reach = |len: usize, i: usize| (i.saturating_sub(m), (i + m).min(len - 1));
    let mut rows = vec![false; w * h];
    for y in 0..h {
        let mut prefix = vec![0u32; w + 1];
        for x in 0..w {
            prefix[x + 1] = prefix[x] + u32::from(grid[y * w + x]);
        }
        for x in 0..w {
            let (a, b) = reach(w, x);
            rows[y * w + x] = prefix[b + 1] > prefix[a];
        }
    }
    let mut out = vec![false; w * h];
    for x in 0..w {
        let mut prefix = vec![0u32; h + 1];
        for y in 0..h {
            prefix[y + 1] = prefix[y] + u32::from(rows[y * w + x]);
        }
        for y in 0..h {
            let (a, b) = reach(h, y);
            out[y * w + x] = prefix[b + 1] > prefix[a];
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// The fields
// ---------------------------------------------------------------------------------------------

/// Why a piece's field could not be made.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FieldError {
    /// The caller asked to stop.
    #[error("The analysis was stopped.")]
    Cancelled,
    /// The method of this piece is not built in this version (`docs/37` section 14).
    #[error("The method is not built.")]
    NotBuilt(Resolved),
    /// Every candidate source is forbidden, outside the photo or inside a hole (`docs/37` section 6.2).
    #[error("Nothing to copy from here.")]
    NothingToCopy,
    /// The piece is on a face's skin and the skin the source may come from is empty (`docs/37` sections 3.5 and 6.2).
    #[error("Nothing to copy from on this face.")]
    NothingOnFace,
    /// The picture could not be read, or the search failed, with the reason.
    #[error("{0}")]
    Failed(String),
}

impl From<RemovalError> for FieldError {
    fn from(e: RemovalError) -> Self {
        Self::Failed(e.to_string())
    }
}

/// The analysis picture, read as windows (`docs/37` section 3.2: the Input's picture in the photo frame at full resolution, never
/// whole). The reads are lazy: a removal that needs no picture reads none.
pub trait PictureSource {
    /// The Input's picture over `area` (LogC4 codes), cut to the photo.
    ///
    /// # Errors
    /// [`FieldError::Cancelled`] or the reason the picture could not be made.
    fn window(&self, area: Area) -> Result<Picture, FieldError>;

    /// The Input's luma over `area` (the guide of Refine edges, `ym_color::display::ColorChain::guide_pixel`), row-major.
    ///
    /// # Errors
    /// As [`PictureSource::window`].
    fn guide(&self, area: Area) -> Result<Vec<f64>, FieldError>;
}

/// What a method gets for one piece.
pub struct PieceRequest<'a> {
    /// The removal's id (a seed's part).
    pub removal: u32,
    /// The removal's `variant` (0 to 99): which of the best 8 candidates, or part of a Fill's seed.
    pub variant: u32,
    /// What the piece is done with.
    pub resolved: Resolved,
    /// How a Heal of it is made.
    pub heal_path: HealPath,
    /// The removal's whole hole (the pieces' pixels are labelled from it).
    pub hole: &'a Hole,
    /// The piece.
    pub piece: &'a Piece,
    /// The piece's mask over its box.
    pub mask: &'a RemovalMask,
    /// The masks of every piece of the removal, in the order of the pieces (`piece.index` indexes it; `masks[piece.index]` is
    /// [`PieceRequest::mask`]). A Fill reads it to treat the removal's other pieces as holes in its crop and to share a crop
    /// between pieces (`docs/37` section 3.6 step 1).
    pub masks: &'a [RemovalMask],
    /// A number the worker gives to one analysis of one removal: the same for all its pieces, different for any other analysis
    /// (another removal, another photo, the same removal again). A method that keeps a result from one piece for the next of the
    /// same removal keys it by this.
    pub pass: u64,
    /// The photo frame.
    pub frame: Window,
    /// Where no source may lie: the other holes, grown by their margin.
    pub forbidden: &'a ForbiddenSet,
    /// The other holes themselves, without the margin.
    pub holes: &'a ForbiddenSet,
    /// The piece is on a face's skin: the source is that face's skin (eroded by 3 px), and a Heal's search radius is at most the face's
    /// width (`docs/37` section 3.5). `None` for a piece that is not on skin.
    pub skin: Option<&'a SkinRestriction>,
    /// The picture, read lazily.
    pub picture: &'a dyn PictureSource,
    /// Asked between the steps of a search.
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
}

/// What a method makes for a piece.
#[derive(Debug, Clone, PartialEq)]
pub enum PieceField {
    /// A Heal's offsets over the piece's box.
    Heal(OffsetField),
    /// A Heal searched in more than one segment (`docs/37` section 3.4): [`analyse_piece`] makes each segment a piece of its own.
    HealSegments(Box<crate::heal::PieceHeal>),
    /// A thin piece of a Heal whose best source does not match its rim (`rim` over 1.0): the offsets whose high band the diffusion adds.
    /// The diffusion itself is made at apply time from the node's actual input (`docs/37` section 3.4, *Thin marks*).
    Diffuse(OffsetField),
    /// A Fill's content and the texture's block offsets, if any.
    Fill {
        /// The content `F` on the crop's grid.
        content: ContentGrid,
        /// The texture's offsets.
        offsets: Option<OffsetField>,
    },
}

/// A method that makes fields: Heal (OR-08) and Fill (OR-12) implement it.
pub trait FieldSource: Send + Sync {
    /// Names the method's weights and rules in the analysis key.
    fn id(&self) -> String;
    /// Whether the method is built: a piece resolved to a method that is not built is "Can't be made" (`docs/37` section 14).
    fn builds(&self, resolved: Resolved) -> bool;

    /// Whether the Auto rule may choose `resolved` for a piece that could also be done the other way: the method is built and what
    /// it needs (a Fill's model) is there.
    fn offers(&self, resolved: Resolved) -> bool {
        self.builds(resolved)
    }
    /// The field of one piece. Called only for a method that [`FieldSource::builds`].
    ///
    /// # Errors
    /// [`FieldError`].
    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError>;
}

/// The source of this version: no method is built.
#[derive(Debug, Clone, Copy, Default)]
pub struct NotBuilt;

impl FieldSource for NotBuilt {
    fn id(&self) -> String {
        "none".to_owned()
    }
    fn builds(&self, _: Resolved) -> bool {
        false
    }
    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        Err(FieldError::NotBuilt(req.resolved))
    }
}

/// An analytic double of the search: a field given by hand (`docs/37` section 9).
#[derive(Debug, Clone, PartialEq)]
pub struct TestField {
    /// The Heal offset at the box's first pixel, in analysis pixels.
    pub base: [i16; 2],
    /// The change of the offset along each axis, per pixel of the box (0 for a constant offset).
    pub slope: [f64; 2],
    /// The Fill's content (a constant LogC4 code).
    pub fill: [f64; 3],
}

impl TestField {
    /// A constant offset.
    #[must_use]
    pub fn constant(offset: [i16; 2]) -> Self {
        Self {
            base: offset,
            slope: [0.0, 0.0],
            fill: [0.4, 0.4, 0.4],
        }
    }

    /// A ramp.
    #[must_use]
    pub fn ramp(base: [i16; 2], slope: [f64; 2]) -> Self {
        Self {
            base,
            slope,
            fill: [0.4, 0.4, 0.4],
        }
    }

    /// Reads the text of `YELLOWMOON_TEST_REMOVAL`: `const:dx,dy` or `ramp:dx,dy,sx,sy`, then optionally `;fill:r,g,b`.
    ///
    /// # Errors
    /// The reason the text is not one of these.
    pub fn parse(text: &str) -> Result<Self, String> {
        let nums = |s: &str, n: usize| -> Result<Vec<f64>, String> {
            let v: Result<Vec<f64>, _> = s.split(',').map(|p| p.trim().parse::<f64>()).collect();
            let v = v.map_err(|_| format!("`{s}` is not a list of numbers"))?;
            if v.len() == n && v.iter().all(|x| x.is_finite()) {
                Ok(v)
            } else {
                Err(format!("`{s}` needs {n} numbers"))
            }
        };
        let off = |x: f64| x.round().clamp(-OFFSET_LIMIT_PX, OFFSET_LIMIT_PX) as i16;
        let mut parts = text.split(';');
        let head = parts.next().unwrap_or_default().trim();
        let mut out = if let Some(rest) = head.strip_prefix("const:") {
            let v = nums(rest, 2)?;
            Self::constant([off(v[0]), off(v[1])])
        } else if let Some(rest) = head.strip_prefix("ramp:") {
            let v = nums(rest, 4)?;
            Self::ramp([off(v[0]), off(v[1])], [v[2], v[3]])
        } else {
            return Err(format!("`{head}` is neither const: nor ramp:"));
        };
        for extra in parts {
            let extra = extra.trim();
            if let Some(rest) = extra.strip_prefix("fill:") {
                let v = nums(rest, 3)?;
                out.fill = [v[0], v[1], v[2]];
            } else if !extra.is_empty() {
                return Err(format!("`{extra}` is not fill:"));
            }
        }
        Ok(out)
    }
}

impl FieldSource for TestField {
    fn id(&self) -> String {
        format!(
            "test:{:?}:{:?}:{:?}",
            self.base,
            self.slope.map(f64::to_bits),
            self.fill.map(f64::to_bits)
        )
    }
    fn builds(&self, _: Resolved) -> bool {
        true
    }
    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        let w = req.mask.window;
        match req.resolved {
            Resolved::Heal => Ok(PieceField::Heal(double::offset_ramp(
                w, self.base, self.slope,
            ))),
            Resolved::Fill => {
                // The content covers the piece's filled area and its rim band.
                let reach = rim_band_px(Frame {
                    width: req.frame.w,
                    height: req.frame.h,
                })
                .ceil() as i64
                    + 2;
                let x0 = (w.x - reach).max(req.frame.x);
                let y0 = (w.y - reach).max(req.frame.y);
                let x1 = (w.x1() + reach).min(req.frame.x1());
                let y1 = (w.y1() + reach).min(req.frame.y1());
                let g = Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize);
                Ok(PieceField::Fill {
                    content: double::content_constant(g, self.fill)?,
                    offsets: None,
                })
            }
        }
    }
}

/// Heal, made by [`crate::heal`]: the deterministic coarse-to-fine search of OR-08 over a window of the analysis picture, read
/// through the request's [`PictureSource`].
///
/// A piece's best offsets are searched with the holes of the other removals as the forbidden set; the removal's `variant` picks the
/// candidate; segments are the heal's own. A thin piece (under `0.0015 L`) whose best source does not match its rim (`rim` over
/// [`crate::heal::THIN_COPY_MAX_RIM`]) comes out as [`PieceField::Diffuse`].
#[derive(Debug, Clone, Copy, Default)]
pub struct HealSource;

impl HealSource {
    /// The Heal method.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

fn heal_failure(e: HealError, on_skin: bool) -> FieldError {
    match e {
        HealError::NoRim | HealError::NoSource if on_skin => FieldError::NothingOnFace,
        HealError::NoRim | HealError::NoSource => FieldError::NothingToCopy,
        other => FieldError::Failed(other.to_string()),
    }
}

impl FieldSource for HealSource {
    fn id(&self) -> String {
        format!("heal:{}", crate::REMOVAL_RULES_VERSION)
    }

    fn builds(&self, resolved: Resolved) -> bool {
        resolved == Resolved::Heal
    }

    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        if req.resolved != Resolved::Heal {
            return Err(FieldError::NotBuilt(req.resolved));
        }
        let k = req.piece.index;
        let on_skin = req.skin.is_some();
        let mut opts = HealOptions {
            variant: req.variant,
            manual: None,
            max_radius_px: req.skin.map(|s| s.max_radius_px),
            widen: 0,
        };
        let fail = |e| heal_failure(e, on_skin);
        let allowed = req.skin.map(SkinRestriction::allowed);
        // One search of the piece over the window its radius needs.
        let search =
            |opts: &HealOptions| -> Result<(Result<crate::heal::PieceHeal, HealError>, bool), FieldError> {
                // The forbidden set over the window the search reads: the heal wants it as a plain set.
                let probe = HealContext::new(req.hole, None, None).map_err(fail)?;
                let area = probe.required_window(k, opts).map_err(fail)?;
                let forbidden = (!req.forbidden.is_empty())
                    .then(|| HealMask::from_fn(area, |x, y| req.forbidden.contains(x, y)));
                let holes = (!req.holes.is_empty())
                    .then(|| HealMask::from_fn(area, |x, y| req.holes.contains(x, y)));
                let ctx = HealContext::new(req.hole, forbidden.as_ref(), allowed.as_ref())
                    .map_err(fail)?
                    .with_holes(holes.as_ref())
                    .with_cancel(req.cancelled);
                if (req.cancelled)() {
                    return Err(FieldError::Cancelled);
                }
                let picture = req.picture.window(area)?;
                let w = picture.window;
                let planes: [Vec<f32>; 3] = std::array::from_fn(|c| {
                    picture
                        .data()
                        .iter()
                        .map(|p| p[c] as f32)
                        .collect::<Vec<f32>>()
                });
                let heal_picture = HealPicture {
                    window: Area {
                        x: w.x,
                        y: w.y,
                        w: w.w,
                        h: w.h,
                    },
                    planes: [&planes[0], &planes[1], &planes[2]],
                };
                let found = ctx.heal_piece(k, &heal_picture, opts);
                if found == Err(HealError::Cancelled) {
                    return Err(FieldError::Cancelled);
                }
                Ok((found, ctx.can_widen(k, opts).map_err(fail)?))
            };
        // Section 3.4: the piece's own radius; only where no rung finds anything, further steps up to the largest radius.
        let healed = loop {
            match search(&opts)? {
                (Ok(healed), _) => break healed,
                (Err(HealError::NoRim | HealError::NoSource), true) => opts.widen += 1,
                (Err(e), _) => return Err(fail(e)),
            }
        };
        if (req.cancelled)() {
            return Err(FieldError::Cancelled);
        }
        let offsets = healed.offset_field();
        let diffuse = healed
            .thin
            .is_some_and(|t| t.path == crate::heal::ThinPath::Diffusion);
        Ok(if diffuse {
            PieceField::Diffuse(offsets)
        } else if healed.segments.len() > 1 {
            PieceField::HealSegments(Box::new(healed))
        } else {
            PieceField::Heal(offsets)
        })
    }
}

/// Dispatches a piece to the source of the method it resolved to: one line per method in
/// `RemovalAnalyser::built_in` (Heal here, Fill when its task lands).
#[derive(Clone)]
pub struct CompositeSource {
    heal: std::sync::Arc<dyn FieldSource>,
    fill: std::sync::Arc<dyn FieldSource>,
}

impl CompositeSource {
    /// A source that sends Heal pieces to `heal` and Fill pieces to `fill`.
    #[must_use]
    pub fn new(
        heal: std::sync::Arc<dyn FieldSource>,
        fill: std::sync::Arc<dyn FieldSource>,
    ) -> Self {
        Self { heal, fill }
    }

    fn of(&self, resolved: Resolved) -> &dyn FieldSource {
        match resolved {
            Resolved::Heal => self.heal.as_ref(),
            Resolved::Fill => self.fill.as_ref(),
        }
    }
}

impl std::fmt::Debug for CompositeSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompositeSource")
            .field("id", &self.id())
            .finish_non_exhaustive()
    }
}

impl FieldSource for CompositeSource {
    fn id(&self) -> String {
        format!("heal=[{}];fill=[{}]", self.heal.id(), self.fill.id())
    }

    fn builds(&self, resolved: Resolved) -> bool {
        self.of(resolved).builds(resolved)
    }

    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        self.of(req.resolved).make(req)
    }
}

// ---------------------------------------------------------------------------------------------
// One piece
// ---------------------------------------------------------------------------------------------

/// The manual offset of a removal (`docs/37` section 6.1: fractions of the long edge) in analysis pixels, held to the field's range.
#[must_use]
pub fn manual_offset_px(offset: [f64; 2], frame: Frame) -> [i16; 2] {
    let long = frame.long_edge() as f64;
    offset.map(|f| {
        let v = if f.is_finite() { f } else { 0.0 };
        (v * long).round().clamp(-OFFSET_LIMIT_PX, OFFSET_LIMIT_PX) as i16
    })
}

/// Checks that every source of `offsets` is inside the photo, outside the forbidden set and outside the piece's own filled area
/// (`docs/37` sections 3.4 item 4 and 3.8).
///
/// # Errors
/// [`FieldError::NothingToCopy`] at the first pixel whose source is not allowed.
pub fn check_sources(
    offsets: &OffsetField,
    mask: &RemovalMask,
    frame: Window,
    forbidden: &ForbiddenSet,
) -> Result<(), FieldError> {
    let w = mask.window;
    for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            if !mask.in_filled(x, y) {
                continue;
            }
            let o = offsets.get(x, y);
            let (sx, sy) = (x + i64::from(o[0]), y + i64::from(o[1]));
            if !frame.contains(sx, sy) || forbidden.contains(sx, sy) || mask.in_filled(sx, sy) {
                return Err(FieldError::NothingToCopy);
            }
        }
    }
    Ok(())
}

/// The analysis of one piece, as the piece or pieces the apply runs: one, except for a Heal searched in segments, where every
/// 8-connected share of a segment is a piece of its own ([`RemovalMask::split_by`]) with its own rim and tone correction and the
/// others left out of them, so that each copy is matched to the photo on both its sides and not to its neighbor (`docs/37`
/// sections 3.4 and 4.2). The parts are in the order of the segments.
///
/// The field is from `source` (or the removal's manual offset for a Heal, which runs no search), checked
/// against the photo, the forbidden set and the piece's own hole, then the rim samples and the tone grid. `excluded` says which pixels
/// are in another hole: the removal's other pieces and the filled areas of the other removals (of this node and earlier ones) as they
/// are. The margin of [`PieceRequest::forbidden`] is where a source may not lie and does not bound the rim bands.
///
/// # Errors
/// [`FieldError::NotBuilt`] for a method the source does not build, [`FieldError::NothingToCopy`] for a field with a source that
/// is not allowed, and the errors of the source.
pub fn analyse_piece(
    source: &dyn FieldSource,
    req: &PieceRequest<'_>,
    manual: Option<[i16; 2]>,
    excluded: &dyn Fn(i64, i64) -> bool,
) -> Result<Vec<PieceAnalysis>, FieldError> {
    if (req.cancelled)() {
        return Err(FieldError::Cancelled);
    }
    let field = match (req.resolved, manual) {
        // A manual source replaces the choice with the stored offset and runs no search (section 3.4 item 5).
        (Resolved::Heal, Some(o)) => PieceField::Heal(OffsetField::constant(req.mask.window, o)),
        _ => {
            if !source.builds(req.resolved) {
                return Err(FieldError::NotBuilt(req.resolved));
            }
            source.make(req)?
        }
    };
    let band = rim_band_px(Frame {
        width: req.frame.w,
        height: req.frame.h,
    });
    let base = match field {
        PieceField::Heal(offsets) => {
            check_sources(&offsets, req.mask, req.frame, req.forbidden)?;
            Base::Heal { offsets }
        }
        PieceField::HealSegments(healed) => {
            let offsets = healed.offset_field();
            check_sources(&offsets, req.mask, req.frame, req.forbidden)?;
            let split = req
                .mask
                .split_by(|x, y| healed.segment_at(x, y).unwrap_or(0));
            let mut parts = Vec::with_capacity(split.len());
            for (_, mask) in split {
                if (req.cancelled)() {
                    return Err(FieldError::Cancelled);
                }
                let own = OffsetField::from_fn(mask.window, |x, y| offsets.get(x, y));
                let others = |x: i64, y: i64| {
                    excluded(x, y) || (req.mask.in_filled(x, y) && !mask.in_filled(x, y))
                };
                parts.push(PieceAnalysis::build(
                    mask.clone(),
                    Base::Heal { offsets: own },
                    req.frame,
                    band,
                    &others,
                )?);
            }
            return Ok(parts);
        }
        PieceField::Diffuse(offsets) => {
            check_sources(&offsets, req.mask, req.frame, req.forbidden)?;
            Base::Diffuse { offsets }
        }
        PieceField::Fill { content, offsets } => {
            if let Some(o) = &offsets {
                check_sources(o, req.mask, req.frame, req.forbidden)?;
            }
            Base::Fill { content, offsets }
        }
    };
    Ok(vec![PieceAnalysis::build(
        req.mask.clone(),
        base,
        req.frame,
        band,
        excluded,
    )?])
}

// ---------------------------------------------------------------------------------------------
// Refine edges
// ---------------------------------------------------------------------------------------------

/// The pixel box (in photo-frame pixels) the soft selection covers, with its values 0 to 1, row-major.
struct Soft {
    area: Area,
    values: Vec<f64>,
}

fn unit(x: f64) -> f64 {
    if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) }
}

/// The soft raster of a Brush or an Object selection over the window that holds it grown by `margin`, at the analysis resolution.
fn soft_raster(
    selection: &Selection,
    frame: Frame,
    margin: usize,
) -> Result<Option<Soft>, HoleError> {
    let whole = Area::whole(frame.width, frame.height);
    let (w, h) = (frame.width as f64, frame.height as f64);
    let long = frame.long_edge();
    match selection {
        Selection::Spot(_) => Ok(None),
        Selection::Brush(strokes) => {
            let mut b: Option<[f64; 4]> = None;
            for s in strokes.iter().filter(|s| !s.erase) {
                let r = (0.5 * unit(s.size) * long as f64).max(0.5) + 1.0;
                for p in &s.points {
                    let (px, py) = (unit(p[0]) * w, unit(p[1]) * h);
                    let bb = b.get_or_insert([px - r, py - r, px + r, py + r]);
                    bb[0] = bb[0].min(px - r);
                    bb[1] = bb[1].min(py - r);
                    bb[2] = bb[2].max(px + r);
                    bb[3] = bb[3].max(py + r);
                }
            }
            let Some(b) = b else { return Ok(None) };
            let area = Area {
                x: b[0].floor() as i64,
                y: b[1].floor() as i64,
                w: (b[2].ceil() - b[0].floor()).max(0.0) as usize,
                h: (b[3].ceil() - b[1].floor()).max(0.0) as usize,
            }
            .grown(margin, &whole);
            if area.is_empty() {
                return Ok(None);
            }
            let codes = draw_strokes(strokes, frame.width, frame.height, long, &area);
            Ok(Some(Soft {
                area,
                values: codes.iter().map(|&c| f64::from(c) / PLANE_ONE).collect(),
            }))
        }
        Selection::Object(o) => {
            let m = &o.mask;
            if m.width == 0 || m.height == 0 || m.data.len() != m.width * m.height {
                return Err(HoleError::BadObjectMask);
            }
            let (bx0, bx1) = (
                unit(o.box_frac[0].min(o.box_frac[2])),
                unit(o.box_frac[0].max(o.box_frac[2])),
            );
            let (by0, by1) = (
                unit(o.box_frac[1].min(o.box_frac[3])),
                unit(o.box_frac[1].max(o.box_frac[3])),
            );
            if bx1 <= bx0 || by1 <= by0 {
                return Ok(None);
            }
            let area = Area {
                x: (bx0 * w).floor() as i64,
                y: (by0 * h).floor() as i64,
                w: ((bx1 * w).ceil() - (bx0 * w).floor()).max(0.0) as usize,
                h: ((by1 * h).ceil() - (by0 * h).floor()).max(0.0) as usize,
            }
            .grown(margin, &whole);
            if area.is_empty() {
                return Ok(None);
            }
            let (bw, bh) = ((bx1 - bx0) * w, (by1 - by0) * h);
            let shrink = (m.width as f64 / bw).max(m.height as f64 / bh);
            let taps = if shrink.is_nan() || shrink <= ym_color::mask_raster::SHRINK_BOX_FROM {
                1
            } else {
                (shrink.ceil() as usize).clamp(2, ym_color::mask_raster::SHRINK_BOX_MAX)
            };
            let mut values = vec![0.0; area.w * area.h];
            for y in 0..area.h {
                let fy = ((area.y + y as i64) as f64 + 0.5) / h;
                if fy < by0 || fy > by1 {
                    continue;
                }
                for x in 0..area.w {
                    let fx = ((area.x + x as i64) as f64 + 0.5) / w;
                    if fx < bx0 || fx > bx1 {
                        continue;
                    }
                    let pos = [(fx - bx0) / (bx1 - bx0), (fy - by0) / (by1 - by0)];
                    values[y * area.w + x] =
                        ym_color::mask_raster::resample_at(m, pos, taps, shrink);
                }
            }
            Ok(Some(Soft { area, values }))
        }
    }
}

/// Refine edges of a selection (`docs/37` section 2.2; the mask's step 5, `docs/algorithms/06` section 5.1): the guided filter of
/// the soft selection with the analysis picture's luma as the guide, at the analysis resolution, with the window of
/// `refine * 0.008 L` pixels. A Spot, a `refine` of 0 and a window under one pixel leave the selection as it is. The result is an
/// Object-form selection (a mask over a box aligned to pixel edges, so that [`crate::holes::build_hole`] samples it exactly), to which
/// Grow then applies, so a removal's order is **refine, grow, threshold**.
///
/// `guide` gives the luma over an area (row-major, the area's size); it is asked once, for the soft selection's window grown by the
/// filter's reach.
///
/// # Errors
/// [`FieldError`] from `guide`, and [`HoleError`] (as [`FieldError::Failed`]) for a mask that is not a picture.
pub fn refine_selection(
    selection: &Selection,
    refine: f64,
    frame: Frame,
    grow_margin_px: usize,
    guide: &dyn Fn(Area) -> Result<Vec<f64>, FieldError>,
) -> Result<Selection, FieldError> {
    if !refine.is_finite() || refine <= 0.0 || matches!(selection, Selection::Spot(_)) {
        return Ok(selection.clone());
    }
    let steps = RasterSteps::of(0.0, 0.0, refine, frame.long_edge() as f64);
    let Some(filter) = steps.guided else {
        return Ok(selection.clone());
    };
    let reach = steps.halo();
    let whole = Area::whole(frame.width, frame.height);
    let soft = soft_raster(selection, frame, grow_margin_px + 2)
        .map_err(|e| FieldError::Failed(e.to_string()))?;
    let Some(soft) = soft else {
        return Ok(selection.clone());
    };
    // The filter reads a halo round the window; the soft raster is 0 beyond its own box.
    let g = soft.area.grown(reach, &whole);
    let mut plane = vec![0.0; g.w * g.h];
    for y in 0..soft.area.h {
        let row = (soft.area.y - g.y) as usize + y;
        let col = (soft.area.x - g.x) as usize;
        plane[row * g.w + col..row * g.w + col + soft.area.w]
            .copy_from_slice(&soft.values[y * soft.area.w..(y + 1) * soft.area.w]);
    }
    let luma = guide(g)?;
    if luma.len() != g.w * g.h {
        return Err(FieldError::Failed(
            "The guide does not match its window.".to_owned(),
        ));
    }
    let refined = guided(&plane, &luma, &g, &whole, &filter);
    let w = soft.area;
    let mut data = Vec::with_capacity(w.w * w.h);
    for y in 0..w.h {
        let row = (w.y - g.y) as usize + y;
        for x in 0..w.w {
            let col = (w.x - g.x) as usize + x;
            data.push(quantise(refined[row * g.w + col]));
        }
    }
    let (fw, fh) = (frame.width as f64, frame.height as f64);
    Ok(Selection::Object(ObjectSelection {
        mask: SourcePlane {
            key: 0,
            width: w.w,
            height: w.h,
            data,
        },
        box_frac: [
            w.x as f64 / fw,
            w.y as f64 / fh,
            w.x1() as f64 / fw,
            w.y1() as f64 / fh,
        ],
    }))
}
