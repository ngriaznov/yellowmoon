//! What the Removal node knows of the photo's faces (task OR-09; `docs/37-object-removal.md` section 3.5).
//!
//! The faces are found **once** by the face worker Face Refinement uses and kept in the same cache (`graph/faces.rs`,
//! [`FaceEntry`]: the numbered faces, the masks of `RetouchCache`, and the grid that maps the analysis picture to the photo frame).
//! The Removal node does not need a Face Refinement node: its own worker asks for the faces ([`Renderer::removal_faces`]) before it
//! analyses a removal that could sit on a face, and a photo that has both nodes finds its faces once.
//!
//! Two things come from the faces:
//!
//! * **The key's skin part** ([`FaceView::part`]). A removal's analysis depends on the faces only when its selection meets a face
//!   (or a face the finder found under the size floor): then the key holds the faces' key, so another crop, turn or lens of the photo
//!   (the faces are found in the final frame) and another Kelvin make the analysis again; every other removal has a part that does
//!   not move, so a drag of the crop makes no analysis for a dust spot in a sky. Before the faces are known the part says so
//!   (`skin:?`), and the worker finds them first and asks for the keys again ([`Renderer::removal_resolve`]).
//! * **The skin field** ([`SkinData`]): the faces' skin masks at the analysis resolution, as [`ym_removal::skin::SkinField`]. Each
//!   analysis-pixel centre is carried to the faces' picture by the inverse of the picture's grid (`RenderGeo::to_render`) and the
//!   mask is read there bilinearly, so a face found at 1400 px at most is used at 61 MP without a blocky edge.

use std::sync::Arc;

use ym_color::mask_raster::Area;
use ym_gpu::cpu::sampler::SamplerGrid;
use ym_removal::holes::Frame;
use ym_removal::skin::{SkinFace, SkinField};

use super::object::fnv;
use super::{FaceEntry, FacesKey, PhotoGraph, Renderer};
use crate::pipeline::RenderError;
use crate::pipeline::color::PhotoSource;
use crate::pipeline::frame::removal_pass::RenderGeo;

/// How far outside a face's box a selection still "meets" it, as a fraction of the long edge: the mask's soft edge and the box's
/// rounding.
const MEET_MARGIN: f64 = 0.004;

/// Whether the faces are known, for the keys of a set of removals.
#[derive(Debug, Clone)]
pub(crate) struct FaceView {
    /// The photo's faces' key now, when this copy can find faces at all.
    pub(crate) key: Option<FacesKey>,
    /// The analysis the photo has: for the key above when the worker ran for it, otherwise the latest the photo has (a viewer keeps
    /// the old one while the new one is made, as the Face Refinement node does).
    pub(crate) entry: Option<Arc<FaceEntry>>,
    /// The analysis of the key above failed, and nothing asks again until the key changes.
    pub(crate) failed: bool,
}

/// What the key's skin part says about one removal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SkinState {
    /// This copy cannot find faces: every removal is the plain rule.
    NoModel,
    /// The faces are not known yet: the worker finds them before it analyses.
    Unknown,
    /// The faces are known and the selection meets none of them.
    Clear,
    /// The faces' analysis failed: the plain rule.
    Failed,
    /// The selection meets a face (or a small one): the analysis depends on the faces.
    Meets,
}

impl FaceView {
    /// A copy with no face model.
    pub(crate) fn none() -> Self {
        Self {
            key: None,
            entry: None,
            failed: false,
        }
    }

    /// What the photo has now, without waiting for or asking for anything (a viewer's).
    pub(crate) fn latest(r: &Renderer, graph: &PhotoGraph, src: &PhotoSource) -> Self {
        if r.face_model().is_none() {
            return Self::none();
        }
        let Ok(key) = r.faces_key(src) else {
            return Self::none();
        };
        Self {
            failed: graph.faces.failure(&key.text).is_some(),
            entry: graph.faces.latest(),
            key: Some(key),
        }
    }

    /// The view of an analysis the worker made, or an export made for itself, for `key`.
    pub(crate) fn of(key: FacesKey, entry: Arc<FaceEntry>) -> Self {
        Self {
            key: Some(key),
            entry: Some(entry),
            failed: false,
        }
    }

    /// The view when the faces could not be found for `key`.
    pub(crate) fn failure(key: FacesKey) -> Self {
        Self {
            key: Some(key),
            entry: None,
            failed: true,
        }
    }

    /// The skin part of the key of a removal whose selection can touch `extent` (`[x0, y0, x1, y1]` pixels of a photo frame
    /// `frame`), and what it means.
    pub(crate) fn part(&self, extent: [f64; 4], frame: Frame) -> (String, SkinState) {
        let Some(key) = &self.key else {
            return (String::new(), SkinState::NoModel);
        };
        if self.failed {
            return ("|skin:!".to_owned(), SkinState::Failed);
        }
        let Some(entry) = &self.entry else {
            return ("|skin:?".to_owned(), SkinState::Unknown);
        };
        let margin = MEET_MARGIN * frame.long_edge() as f64;
        let grown = [
            extent[0] - margin,
            extent[1] - margin,
            extent[2] + margin,
            extent[3] + margin,
        ];
        if entry
            .photo_boxes(frame)
            .iter()
            .any(|b| b[0] < grown[2] && grown[0] < b[2] && b[1] < grown[3] && grown[1] < b[3])
        {
            (format!("|skin:{:016x}", fnv(&key.text)), SkinState::Meets)
        } else {
            ("|skin:-".to_owned(), SkinState::Clear)
        }
    }
}

/// The photo-frame box (pixels of `frame`) of a rectangle of the faces' picture, from the picture's grid. `None` when none of its
/// outline lies in the photo.
fn photo_box(grid: &SamplerGrid, r: &ym_retouch::Rect, frame: Frame) -> Option<[f64; 4]> {
    let (x0, y0) = (f64::from(r.x_px), f64::from(r.y_px));
    let (x1, y1) = (x0 + f64::from(r.width_px), y0 + f64::from(r.height_px));
    let n = 4;
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    let mut any = false;
    for i in 0..=n {
        let t = f64::from(i) / f64::from(n);
        let (x, y) = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
        for (px, py) in [(x, y0), (x, y1), (x0, y), (x1, y)] {
            if let Some(f) = grid.photo_at(px, py) {
                lo = [lo[0].min(f[0]), lo[1].min(f[1])];
                hi = [hi[0].max(f[0]), hi[1].max(f[1])];
                any = true;
            }
        }
    }
    any.then(|| {
        [
            lo[0] * frame.width as f64,
            lo[1] * frame.height as f64,
            hi[0] * frame.width as f64,
            hi[1] * frame.height as f64,
        ]
    })
}

impl FaceEntry {
    /// The boxes of the faces, found and too small, in pixels of the photo frame `frame` (`[x0, y0, x1, y1]`).
    pub(crate) fn photo_boxes(&self, frame: Frame) -> Vec<[f64; 4]> {
        self.faces
            .iter()
            .map(|f| &f.face.rect)
            .chain(self.small.iter())
            .filter_map(|r| photo_box(&self.grid, r, frame))
            .collect()
    }
}

/// The faces' skin at the analysis resolution (`ym_removal::skin::SkinField`).
pub(crate) struct SkinData {
    entry: Arc<FaceEntry>,
    geo: RenderGeo,
    faces: Vec<SkinFace>,
    small: Vec<Area>,
}

fn area_of(b: [f64; 4], frame: Frame, grow: f64) -> Area {
    let x0 = (b[0] - grow).floor().max(0.0) as i64;
    let y0 = (b[1] - grow).floor().max(0.0) as i64;
    let x1 = ((b[2] + grow).ceil() as i64)
        .min(frame.width as i64)
        .max(x0);
    let y1 = ((b[3] + grow).ceil() as i64)
        .min(frame.height as i64)
        .max(y0);
    Area {
        x: x0,
        y: y0,
        w: (x1 - x0) as usize,
        h: (y1 - y0) as usize,
    }
}

impl SkinData {
    /// The faces of `entry` at the analysis resolution of `frame`. `None` when the entry's grid cannot be inverted.
    pub(crate) fn new(entry: &Arc<FaceEntry>, frame: Frame) -> Option<Self> {
        let (w, h) = (entry.analysis_px.0 as usize, entry.analysis_px.1 as usize);
        let geo = RenderGeo::new(
            entry.grid,
            (frame.width, frame.height),
            Area::whole(w.max(1), h.max(1)),
        )?;
        let faces = entry
            .faces
            .iter()
            .enumerate()
            .map(|(index, f)| {
                let b = photo_box(&entry.grid, &f.face.rect, frame).unwrap_or([0.0; 4]);
                let bounds = area_of(b, frame, 4.0);
                SkinFace {
                    index,
                    // The face's larger side: a turned photo has its face's width along the other axis.
                    width_px: (b[2] - b[0]).max(b[3] - b[1]),
                    bounds,
                }
            })
            .collect();
        let small = entry
            .small
            .iter()
            .filter_map(|r| photo_box(&entry.grid, r, frame))
            .map(|b| area_of(b, frame, 0.0))
            .collect();
        Some(Self {
            entry: Arc::clone(entry),
            geo,
            faces,
            small,
        })
    }

    /// The skin of face `face` at the faces' picture's pixel `(x, y)`, 0 to 255 (the skin with the inside of the mouth cut out).
    fn byte(&self, face: usize, x: i64, y: i64) -> f64 {
        self.entry
            .retouch
            .masks(face)
            .map_or(0.0, |m| f64::from(m.areas_at(x, y).skin))
    }
}

impl SkinField for SkinData {
    fn faces(&self) -> &[SkinFace] {
        &self.faces
    }

    fn value(&self, face: usize, x: i64, y: i64) -> f64 {
        use ym_color::removal::geo::Geometry;
        let (fx, fy) = self.geo.to_render(x as f64, y as f64);
        if !fx.is_finite() || !fy.is_finite() {
            return 0.0;
        }
        let (ix, iy) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - ix, fy - iy);
        let (ix, iy) = (ix as i64, iy as i64);
        let top = self.byte(face, ix, iy) * (1.0 - tx) + self.byte(face, ix + 1, iy) * tx;
        let bottom =
            self.byte(face, ix, iy + 1) * (1.0 - tx) + self.byte(face, ix + 1, iy + 1) * tx;
        (top * (1.0 - ty) + bottom * ty) / 255.0
    }

    fn small_faces(&self) -> &[Area] {
        &self.small
    }
}

impl Renderer {
    /// The photo's faces for the removals' pass: the analysis the photo has for the faces' key, made now when it has none. **Shared
    /// with Face Refinement**: the same slot and the same run (a second asker waits for the first, `ensure_faces_entry`), so a photo
    /// with both nodes finds its faces once ([`Renderer::faces_analyses`]). With `keep` it is the worker's (the run is the face
    /// worker's own kind, stopped when the person leaves the photo); without, it is an export's: the analysis is made for this call
    /// and kept by nobody, so the bytes of an export never depend on what a viewer ran.
    ///
    /// # Errors
    /// [`RenderError::Cancelled`]. A failure of the faces is not an error: it is [`FaceView::failure`], the plain rule.
    pub(crate) fn removal_faces(
        &self,
        graph: &Arc<PhotoGraph>,
        src: &PhotoSource,
        keep: bool,
        cancel: &ym_gpu::queue::CancelToken,
    ) -> Result<FaceView, RenderError> {
        let Some(model) = self.face_model() else {
            return Ok(FaceView::none());
        };
        let Ok(key) = self.faces_key(src) else {
            return Ok(FaceView::none());
        };
        if let Some(why) = graph.faces.failure(&key.text) {
            tracing::debug!(%why, "the faces failed for this picture: the removals use the plain rule");
            return Ok(FaceView::failure(key));
        }
        let made = if keep {
            // The run is the background kind: the person leaving the photo stops it (`faces_leave`). A newer wish of the removals does
            // not, so the faces are not thrown away for a new spot.
            self.ensure_faces_entry(
                graph,
                &model,
                src,
                &key,
                true,
                &ym_gpu::queue::CancelToken::new(),
            )
        } else if let Some(e) = graph.faces.latest().filter(|e| e.key.text == key.text) {
            Ok(e)
        } else {
            self.make_faces_entry(&model, src, &key, cancel, &|| false)
                .map(Arc::new)
        };
        match made {
            Ok(e) => Ok(FaceView::of(key, e)),
            Err(RenderError::Cancelled) => Err(RenderError::Cancelled),
            Err(e) => {
                tracing::warn!(error = %e, "the faces could not be found: the removals use the plain rule");
                Ok(FaceView::failure(key))
            }
        }
    }
}
