//! The references the core holds for the session (`docs/35-agent-reference-grade.md` section 9, kept from `docs/34` section 3.7).
//!
//! A reference is a picture the person chooses to match: an image file (JPEG, PNG or TIFF) or another photo of the strip, rendered
//! through its own settings. [`Core::reference_choose_file`] and [`Core::reference_choose_photo`] read one; the core **holds it per
//! node of a photo for the session** (never saved, never written) and lets it go with the node, the photo or the app. The code is
//! generic over a node id: it asks only that the node exists in the photo's graph. The node that grades against a reference
//! (`docs/35`, AG-04) takes it from here.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ym_gpu::queue::CancelToken;

use crate::app::Core;
use crate::pipeline::{PhotoSource, RenderError, SnapshotError};
use crate::reference::{ReferenceError, ReferenceNote, ReferencePicture, ReferenceSource};
use crate::session::{PhotoId, SessionError};
use crate::settings::DevelopSettings;

/// A reference the core holds for one node: its picture and the label the card shows under its thumbnail.
#[derive(Debug)]
pub struct HeldReference {
    picture: ReferencePicture,
    label: String,
}

impl HeldReference {
    /// The reference's picture.
    #[must_use]
    pub fn picture(&self) -> &ReferencePicture {
        &self.picture
    }
}

/// What the card shows of a held reference: a label and the notes. The page never gets the picture itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceInfo {
    /// The name shown under the thumbnail: the file's name, or what the caller named the strip photo.
    pub label: String,
    /// Whether the reference is a file or a photo of the strip.
    pub source: ReferenceSource,
    /// The sentences of the notes ("Black bars were removed from the reference.", and so on), in a fixed order.
    pub notes: Vec<String>,
    /// Whether the picture has no colour (it is matched in black and white).
    pub grey: bool,
    /// The scene picture's size in pixels.
    pub size: (usize, usize),
}

fn info_of(r: &HeldReference) -> ReferenceInfo {
    ReferenceInfo {
        label: r.label.clone(),
        source: r.picture.source(),
        notes: r
            .picture
            .notes()
            .iter()
            .map(|n: &ReferenceNote| n.text().to_owned())
            .collect(),
        grey: r.picture.is_grey(),
        size: (r.picture.scene().width, r.picture.scene().height),
    }
}

/// The references the core holds: one per node of a photo, for the session.
#[derive(Debug, Default)]
pub struct ReferenceHold {
    held: Mutex<BTreeMap<(PhotoId, u32), Arc<HeldReference>>>,
}

impl ReferenceHold {
    fn map(&self) -> MutexGuard<'_, BTreeMap<(PhotoId, u32), Arc<HeldReference>>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The reference held for a node, when there is one.
    #[must_use]
    pub fn get(&self, photo: PhotoId, node: u32) -> Option<Arc<HeldReference>> {
        self.map().get(&(photo, node)).cloned()
    }

    fn put(&self, photo: PhotoId, node: u32, r: HeldReference) -> ReferenceInfo {
        let info = info_of(&r);
        self.map().insert((photo, node), Arc::new(r));
        info
    }

    /// Lets go of a node's reference. Returns whether there was one.
    pub fn clear(&self, photo: PhotoId, node: u32) -> bool {
        self.map().remove(&(photo, node)).is_some()
    }

    /// Lets go of every reference of a photo (it left the session).
    pub fn clear_photo(&self, photo: PhotoId) {
        self.map().retain(|&(p, _), _| p != photo);
    }

    /// Lets go of every reference.
    pub fn clear_all(&self) {
        self.map().clear();
    }

    /// Lets go of the references of the photo's nodes that are no longer in `settings`.
    pub fn prune(&self, photo: PhotoId, settings: &DevelopSettings) {
        let mut held = self.map();
        if held.is_empty() {
            return;
        }
        let nodes = settings.nodes.numbered();
        held.retain(|&(p, node), _| p != photo || nodes.iter().any(|(id, _)| *id == node));
    }

    /// How many references are held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map().len()
    }

    /// Whether none is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map().is_empty()
    }
}

/// Why a reference could not be chosen. The `Display` text is the sentence shown to the person.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ReferenceFailure {
    /// The node is not in the photo.
    #[error("Node {0} is not in this photo.")]
    NotANode(u32),
    /// The reference cannot be used.
    #[error("The reference can't be used: {0}")]
    Reference(ReferenceError),
    /// The person cancelled: nothing was changed.
    #[error("Cancelled. Nothing was changed.")]
    Cancelled,
    /// The photo's picture could not be made (the detail is for the log).
    #[error("This photo can't be used as a reference. Choose another.")]
    Failed(String),
    /// The photo is not open.
    #[error("{0}")]
    Photo(String),
}

impl From<RenderError> for ReferenceFailure {
    fn from(e: RenderError) -> Self {
        match e {
            RenderError::Cancelled => ReferenceFailure::Cancelled,
            other => ReferenceFailure::Failed(other.to_string()),
        }
    }
}

impl From<SnapshotError> for ReferenceFailure {
    fn from(e: SnapshotError) -> Self {
        match e {
            SnapshotError::Reference(r) => ReferenceFailure::Reference(r),
            SnapshotError::Render(r) => r.into(),
        }
    }
}

impl From<SessionError> for ReferenceFailure {
    fn from(e: SessionError) -> Self {
        ReferenceFailure::Photo(e.to_string())
    }
}

impl Core {
    /// Chooses an image file (JPEG, PNG or TIFF) as the reference of a node. The file is only read; the core holds the reference for
    /// the session and writes nothing of it anywhere. `label` is what the card shows under the thumbnail (the file's name when
    /// `None`).
    ///
    /// # Errors
    ///
    /// [`ReferenceFailure::Reference`] with the sentence of `docs/34` section 9.3 for a file that cannot be used,
    /// [`ReferenceFailure::NotANode`] for a node the photo does not have.
    pub fn reference_choose_file(
        &self,
        photo: PhotoId,
        node: u32,
        path: &Path,
        label: Option<&str>,
    ) -> Result<ReferenceInfo, ReferenceFailure> {
        self.check_reference_node(photo, node)?;
        let picture = ReferencePicture::from_file(path).map_err(ReferenceFailure::Reference)?;
        let label = label.map(str::to_owned).unwrap_or_else(|| {
            path.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        });
        Ok(self
            .references
            .put(photo, node, HeldReference { picture, label }))
    }

    /// Chooses another photo of the session as the reference: it is rendered through its own settings and look (a snapshot, so
    /// later edits to it change nothing). The photo being graded refuses itself.
    ///
    /// # Errors
    ///
    /// [`ReferenceFailure::Reference`] ("That's the photo you're grading. Choose another."), [`ReferenceFailure::Photo`] for a photo
    /// that is not open or not ready, [`ReferenceFailure::Cancelled`], [`ReferenceFailure::NotANode`].
    pub fn reference_choose_photo(
        &self,
        photo: PhotoId,
        node: u32,
        other: PhotoId,
        label: &str,
        cancel: &CancelToken,
    ) -> Result<ReferenceInfo, ReferenceFailure> {
        self.check_reference_node(photo, node)?;
        let src = PhotoSource::from_session(&self.session, other)?;
        let picture = self.renderer.reference_snapshot(photo, &src, cancel)?;
        Ok(self.references.put(
            photo,
            node,
            HeldReference {
                picture,
                label: label.to_owned(),
            },
        ))
    }

    /// The node's held reference itself, for the grade service (`docs/35` section 5.1): its pictures are read, never kept anywhere
    /// else. `None` when the node holds none.
    #[must_use]
    pub fn reference_held(&self, photo: PhotoId, node: u32) -> Option<Arc<HeldReference>> {
        self.references.get(photo, node)
    }

    /// What the card shows of the node's held reference, when it has one.
    #[must_use]
    pub fn reference_info(&self, photo: PhotoId, node: u32) -> Option<ReferenceInfo> {
        self.references.get(photo, node).map(|h| info_of(&h))
    }

    /// The node's held reference as a small picture for its card: the scene picture (black bars already removed) reduced by a box
    /// average so that its long edge is at most `long_edge_px`, as sRGB display codes, row by row: `(width, height, rgb8)`. `None`
    /// when the node holds no reference. The picture is a view of what is held, made on demand; nothing is kept or written.
    #[must_use]
    pub fn reference_thumbnail(
        &self,
        photo: PhotoId,
        node: u32,
        long_edge_px: usize,
    ) -> Option<(usize, usize, Vec<u8>)> {
        let held = self.references.get(photo, node)?;
        let scene = held.picture.scene();
        let (w, h) = (scene.width, scene.height);
        if w == 0 || h == 0 || long_edge_px == 0 {
            return None;
        }
        let codes = scene.srgb8();
        let scale = (long_edge_px as f64 / w.max(h) as f64).min(1.0);
        let (tw, th) = (
            ((w as f64 * scale).round() as usize).max(1),
            ((h as f64 * scale).round() as usize).max(1),
        );
        let mut out = Vec::with_capacity(tw * th * 3);
        for ty in 0..th {
            let (y0, y1) = (
                ty * h / th,
                ((ty + 1) * h).div_ceil(th).min(h).max(ty * h / th + 1),
            );
            for tx in 0..tw {
                let (x0, x1) = (
                    tx * w / tw,
                    ((tx + 1) * w).div_ceil(tw).min(w).max(tx * w / tw + 1),
                );
                let mut sum = [0u32; 3];
                for y in y0..y1 {
                    for x in x0..x1 {
                        let i = (y * w + x) * 3;
                        for c in 0..3 {
                            sum[c] += u32::from(codes[i + c]);
                        }
                    }
                }
                let n = ((y1 - y0) * (x1 - x0)) as u32;
                for c in sum {
                    out.push(((c + n / 2) / n) as u8);
                }
            }
        }
        Some((tw, th, out))
    }

    /// Lets go of the node's reference (`clear_reference`). Returns whether there was one.
    pub fn reference_clear(&self, photo: PhotoId, node: u32) -> bool {
        self.references.clear(photo, node)
    }

    fn check_reference_node(&self, photo: PhotoId, node: u32) -> Result<(), ReferenceFailure> {
        let view = self.session.view(photo)?;
        if !view
            .settings
            .nodes
            .numbered()
            .iter()
            .any(|(id, _)| *id == node)
        {
            return Err(ReferenceFailure::NotANode(node));
        }
        Ok(())
    }
}
