//! Skin: the "on skin" test and the restriction of a source to a face's skin (task OR-09; `docs/37` sections 2.3, 3.4 and 3.5).
//!
//! The faces and their skin masks are found by `ym-core` (the face worker Face Refinement uses, kept in the same cache); this module
//! takes them as a [`SkinField`], a plain description of **where each face's skin is at the analysis resolution**, and answers the
//! two questions the analysis has:
//!
//! * [`piece_skin`]: is a piece of the hole **on skin**? It is when at least [`ON_SKIN_SHARE`] (80 %, *starting*) of the pixels of `H`
//!   lie where the mask of **one face** is at least [`SKIN_AT_LEAST`] (0.5). The face is the one with the largest share. The answer
//!   feeds the Auto rule (`crate::holes::choose`: a piece on skin heals up to 0.020 `L`).
//! * [`SkinRestriction`]: the places a source may come from for a piece that is on skin: the same face's skin, as flags over the
//!   piece's search window at the analysis resolution (the Heal erodes them by [`SKIN_ERODE_PX`] pixels, `heal::HealContext`, and
//!   [`SkinRestriction::eroded`] is the same set for a method that needs it), and a search radius capped at the face's width.
//!
//! Nothing here is random and nothing depends on the number of threads: a piece larger than [`SAMPLE_BUDGET`] pixels is tested at a
//! fixed stride in reading order.

use ym_color::mask_raster::Area;
use ym_color::removal::RemovalMask;

use crate::heal::{Mask as HealMask, SKIN_ERODE_PX};
use crate::holes::erode;

/// A piece is on skin when at least this share of its pixels lies in one face's skin (`docs/37` section 3.5, *starting*).
pub const ON_SKIN_SHARE: f64 = 0.8;
/// A pixel is skin where the face's mask is at least this (`docs/37` section 3.5).
pub const SKIN_AT_LEAST: f64 = 0.5;
/// A piece with more pixels than this is tested on a regular sample of about this many (the same pixels at any thread count).
pub const SAMPLE_BUDGET: usize = 65_536;

/// One face as the analysis sees it, in pixels of the analysis frame.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinFace {
    /// The face's place in the list.
    pub index: usize,
    /// The face's width in analysis pixels: the cap of a Heal's search radius on this face (`docs/37` section 3.5 item 4).
    pub width_px: f64,
    /// A box that holds the face's skin (nothing outside it is skin).
    pub bounds: Area,
}

/// Where the faces' skin is, at the analysis resolution.
pub trait SkinField: Sync {
    /// The faces, left to right.
    fn faces(&self) -> &[SkinFace];

    /// The skin mask of face `face` at the centre of analysis pixel `(x, y)`, 0 to 1 (the part mask `SkinWithoutEars` of
    /// `docs/27` section 5.2 resampled to the analysis resolution, with the inside of the mouth cut out).
    fn value(&self, face: usize, x: i64, y: i64) -> f64;

    /// The faces the finder found that are under the size floor (`MIN_FACE_FULL_PX`) and so have no mask, as boxes of the analysis
    /// frame: a hole that lies in one gets the plain rule and the line "Face too small to find".
    fn small_faces(&self) -> &[Area];
}

/// The faces of nobody: no piece is on skin.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoFaces;

impl SkinField for NoFaces {
    fn faces(&self) -> &[SkinFace] {
        &[]
    }
    fn value(&self, _: usize, _: i64, _: i64) -> f64 {
        0.0
    }
    fn small_faces(&self) -> &[Area] {
        &[]
    }
}

/// What a piece sits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnSkin {
    /// Not on a face's skin, and not on a face that was too small to find.
    No,
    /// On the skin of face `index` (a number of [`SkinField::faces`]).
    Face(usize),
    /// Not on a found face's skin, but the piece's centre lies in a face the finder found under the size floor.
    SmallFace,
}

/// The pixels of `H` of a piece, at a fixed stride when there are more than [`SAMPLE_BUDGET`].
fn sample_hole(mask: &RemovalMask, mut each: impl FnMut(i64, i64)) -> usize {
    let w = mask.window;
    let area = w.len().max(1);
    // The window's pixels are at least H's: stride on the window so the sample is about the budget in the worst case.
    let stride = ((area as f64 / SAMPLE_BUDGET as f64).sqrt().ceil() as i64).max(1);
    let mut n = 0;
    let mut y = w.y;
    while y < w.y1() {
        let mut x = w.x;
        while x < w.x1() {
            if mask.in_hole(x, y) {
                each(x, y);
                n += 1;
            }
            x += stride;
        }
        y += stride;
    }
    n
}

/// The centre of the box of the piece's `H`, in analysis pixels.
fn hole_centre(mask: &RemovalMask) -> Option<(i64, i64)> {
    let w = mask.window;
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            if mask.in_hole(x, y) {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    (x1 >= x0).then(|| ((x0 + x1) / 2, (y0 + y1) / 2))
}

/// Whether a piece is **on skin** (`docs/37` section 3.5): at least [`ON_SKIN_SHARE`] of its `H` lies where one face's mask is at
/// least [`SKIN_AT_LEAST`]. The face is the one with the largest share (the lower index on a tie). A piece with no skin share that
/// lies in a face the finder dropped as too small is [`OnSkin::SmallFace`]; the rule of the removal is then the plain one.
#[must_use]
pub fn piece_skin(mask: &RemovalMask, field: &dyn SkinField) -> OnSkin {
    let faces = field.faces();
    let mut best: Option<(usize, f64)> = None;
    if !faces.is_empty() {
        for f in faces {
            let mut inside = 0usize;
            let total = sample_hole(mask, |x, y| {
                if field.value(f.index, x, y) >= SKIN_AT_LEAST {
                    inside += 1;
                }
            });
            if total == 0 {
                continue;
            }
            let share = inside as f64 / total as f64;
            if share >= ON_SKIN_SHARE && best.is_none_or(|(_, s)| share > s) {
                best = Some((f.index, share));
            }
        }
    }
    if let Some((index, _)) = best {
        return OnSkin::Face(index);
    }
    let small = field.small_faces();
    if !small.is_empty()
        && let Some((cx, cy)) = hole_centre(mask)
        && small
            .iter()
            .any(|b| cx >= b.x && cy >= b.y && cx < b.x1() && cy < b.y1())
    {
        return OnSkin::SmallFace;
    }
    OnSkin::No
}

/// Where a source may come from for a piece on skin: the face's skin over the piece's search window, and the radius cap.
#[derive(Debug, Clone, PartialEq)]
pub struct SkinRestriction {
    /// The face (a number of [`SkinField::faces`]).
    pub face: usize,
    /// Where `bits` is defined, in analysis pixels. Outside it nothing is allowed.
    pub window: Area,
    /// Row-major flags over `window`: the face's mask at least [`SKIN_AT_LEAST`].
    pub bits: Vec<bool>,
    /// The face's width in analysis pixels: the most a Heal's search radius may be on this face.
    pub max_radius_px: f64,
}

impl SkinRestriction {
    /// The restriction of face `face` over `window` (cut to the face's bounds: nothing outside them is skin).
    #[must_use]
    pub fn new(field: &dyn SkinField, face: usize, window: Area) -> Self {
        let info = field.faces().iter().find(|f| f.index == face);
        let bounds = info.map_or(Area::whole(0, 0), |f| f.bounds);
        let inside = window.intersect(&bounds);
        let mut bits = vec![false; window.w * window.h];
        if !inside.is_empty() {
            for y in inside.y..inside.y1() {
                for x in inside.x..inside.x1() {
                    if field.value(face, x, y) >= SKIN_AT_LEAST {
                        bits[(y - window.y) as usize * window.w + (x - window.x) as usize] = true;
                    }
                }
            }
        }
        Self {
            face,
            window,
            bits,
            max_radius_px: info.map_or(0.0, |f| f.width_px),
        }
    }

    /// Whether the pixel is skin of the face (not eroded).
    #[must_use]
    pub fn contains(&self, x: i64, y: i64) -> bool {
        let w = &self.window;
        x >= w.x
            && y >= w.y
            && x < w.x1()
            && y < w.y1()
            && self.bits[(y - w.y) as usize * w.w + (x - w.x) as usize]
    }

    /// The skin as the Heal's `allowed` set (the Heal erodes it by [`SKIN_ERODE_PX`] pixels itself).
    #[must_use]
    pub fn allowed(&self) -> HealMask {
        HealMask::from_fn(self.window, |x, y| self.contains(x, y))
    }

    /// The skin eroded by [`SKIN_ERODE_PX`] pixels (the mask's edges are soft by about four export pixels, `docs/27` section 9
    /// item 13 (d)): where a source of this piece may lie. The window's own edge is not skin (a margin of one unset pixel is kept).
    #[must_use]
    pub fn eroded(&self) -> Vec<bool> {
        let (w, h) = (self.window.w + 2, self.window.h + 2);
        let mut padded = vec![false; w * h];
        for y in 0..self.window.h {
            for x in 0..self.window.w {
                padded[(y + 1) * w + x + 1] = self.bits[y * self.window.w + x];
            }
        }
        let e = erode(&padded, w, h, SKIN_ERODE_PX);
        let mut out = vec![false; self.window.w * self.window.h];
        for y in 0..self.window.h {
            for x in 0..self.window.w {
                out[y * self.window.w + x] = e[(y + 1) * w + x + 1];
            }
        }
        out
    }

    /// Whether the pixel is in the eroded skin.
    #[must_use]
    pub fn contains_eroded(&self, eroded: &[bool], x: i64, y: i64) -> bool {
        let w = &self.window;
        x >= w.x
            && y >= w.y
            && x < w.x1()
            && y < w.y1()
            && eroded[(y - w.y) as usize * w.w + (x - w.x) as usize]
    }
}

#[cfg(test)]
mod tests {
    use ym_color::removal::{CELL_HOLE, Window};

    use super::*;

    /// One face: an ellipse inscribed in `bounds`, with a hole (an eye) cut out.
    struct Ellipse {
        faces: Vec<SkinFace>,
        small: Vec<Area>,
        eye: (f64, f64, f64),
    }

    impl Ellipse {
        fn new(bounds: Area) -> Self {
            Self {
                faces: vec![SkinFace {
                    index: 0,
                    width_px: bounds.w as f64,
                    bounds,
                }],
                small: Vec::new(),
                eye: (
                    bounds.x as f64 + 0.32 * bounds.w as f64,
                    bounds.y as f64 + 0.4 * bounds.h as f64,
                    0.06 * bounds.w as f64,
                ),
            }
        }
    }

    impl SkinField for Ellipse {
        fn faces(&self) -> &[SkinFace] {
            &self.faces
        }
        fn value(&self, _: usize, x: i64, y: i64) -> f64 {
            let b = self.faces[0].bounds;
            let (cx, cy) = (b.x as f64 + b.w as f64 / 2.0, b.y as f64 + b.h as f64 / 2.0);
            let (nx, ny) = (
                (x as f64 + 0.5 - cx) / (b.w as f64 / 2.0),
                (y as f64 + 0.5 - cy) / (b.h as f64 / 2.0),
            );
            let (ex, ey, er) = self.eye;
            let in_eye =
                ((x as f64 + 0.5 - ex).powi(2) + (y as f64 + 0.5 - ey).powi(2)).sqrt() < er;
            if nx * nx + ny * ny <= 1.0 && !in_eye {
                1.0
            } else {
                0.0
            }
        }
        fn small_faces(&self) -> &[Area] {
            &self.small
        }
    }

    fn disc(cx: i64, cy: i64, r: i64) -> RemovalMask {
        let w = Window::new(
            cx - r - 3,
            cy - r - 3,
            (2 * r + 7) as usize,
            (2 * r + 7) as usize,
        );
        RemovalMask::from_fn(w, |x, y| {
            if (x - cx).pow(2) + (y - cy).pow(2) <= r * r {
                CELL_HOLE
            } else {
                0
            }
        })
        .expect("a mask")
    }

    const FACE: Area = Area {
        x: 100,
        y: 80,
        w: 200,
        h: 260,
    };

    #[test]
    fn a_mole_on_the_cheek_is_on_skin_and_one_on_the_eye_or_the_background_is_not() {
        let f = Ellipse::new(FACE);
        assert_eq!(piece_skin(&disc(200, 250, 6), &f), OnSkin::Face(0));
        // On the eye (the mask is cut there): the share is 0.
        assert_eq!(piece_skin(&disc(164, 184, 4), &f), OnSkin::No);
        // Outside the face.
        assert_eq!(piece_skin(&disc(50, 50, 6), &f), OnSkin::No);
        // Half on the face's edge: under 80 %.
        assert_eq!(piece_skin(&disc(100 + 100, 80 + 2, 8), &f), OnSkin::No);
    }

    #[test]
    fn eighty_percent_is_the_line() {
        let f = Ellipse::new(FACE);
        // A disc centred on the left edge of the ellipse at its middle row: about half in.
        assert_eq!(piece_skin(&disc(100, 210, 10), &f), OnSkin::No);
        // Moved in by its radius, nearly all in.
        assert_eq!(piece_skin(&disc(112, 210, 10), &f), OnSkin::Face(0));
    }

    #[test]
    fn a_hole_in_a_face_under_the_floor_is_small_face_and_a_found_face_wins() {
        let mut f = Ellipse::new(FACE);
        f.small.push(Area {
            x: 400,
            y: 100,
            w: 60,
            h: 70,
        });
        assert_eq!(piece_skin(&disc(430, 130, 3), &f), OnSkin::SmallFace);
        assert_eq!(piece_skin(&disc(200, 250, 6), &f), OnSkin::Face(0));
        assert_eq!(piece_skin(&disc(430, 300, 3), &f), OnSkin::No);
    }

    #[test]
    fn no_faces_is_never_skin() {
        assert_eq!(piece_skin(&disc(200, 250, 6), &NoFaces), OnSkin::No);
    }

    #[test]
    fn the_restriction_is_the_masks_skin_and_its_erosion_takes_three_pixels_off_every_edge() {
        let f = Ellipse::new(FACE);
        let window = Area {
            x: 60,
            y: 40,
            w: 300,
            h: 340,
        };
        let r = SkinRestriction::new(&f, 0, window);
        assert_eq!(r.max_radius_px, 200.0);
        let er = r.eroded();
        let mut n = 0;
        for y in window.y..window.y1() {
            for x in window.x..window.x1() {
                let e = r.contains_eroded(&er, x, y);
                if e {
                    n += 1;
                    assert!(r.contains(x, y), "eroded skin is skin");
                    // No unset pixel centre within 3 px.
                    for dy in -3i64..=3 {
                        for dx in -3i64..=3 {
                            if dx * dx + dy * dy <= 9 {
                                assert!(
                                    f.value(0, x + dx, y + dy) >= SKIN_AT_LEAST,
                                    "({x}, {y}) is within 3 px of ({}, {}) which is not skin",
                                    x + dx,
                                    y + dy
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(n > 20_000, "most of the face is left: {n}");
        // The eye's pixels are not allowed and neither are the 3 px round it.
        assert!(!r.contains(164, 184));
        assert!(!r.contains_eroded(&er, 164, 184 + 8));
        // The allowed set the Heal takes is the same skin, un-eroded.
        let a = r.allowed();
        assert!(a.get(200, 210) && !a.get(30, 30));
    }

    #[test]
    fn a_big_piece_is_tested_on_a_fixed_sample_and_gives_the_same_answer_twice() {
        let f = Ellipse::new(Area {
            x: 0,
            y: 0,
            w: 1200,
            h: 1200,
        });
        let m = disc(600, 600, 300);
        let first = piece_skin(&m, &f);
        assert_eq!(first, piece_skin(&m, &f));
        // The eye's hole is a small part of it: about 99 % of the disc is skin.
        assert_eq!(first, OnSkin::Face(0));
    }
}
