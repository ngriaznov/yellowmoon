//! The pictures of the Reference Grade by a coding agent (`docs/35` sections 5.2 and 6.1): what the agent is shown of the photo and
//! of its own work, made headless, to sRGB bytes.
//!
//! * **The picture** of a photo ([`Renderer::grade_picture`]): the whole photo, through the person's Output, at a long edge, on the
//!   renderer's graphics device when it has one and the person's policy allows (`docs/17`), else on the CPU
//!   reference path. A device render may differ from the CPU's by the device tolerances (`docs/17` section 9); the measures made on
//!   it say the same thing to well within the tolerances of the tables (`docs/35` section 6.3).
//! * **The before picture** ([`before_source`], [`Renderer::grade_picture`] of it): the whole graph with one container bypassed.
//! * **A mask picture** ([`Renderer::mask_picture`]): the mask view of an inner node in Mask only style at
//!   [`MASK_PICTURE_PX`], one render, exact, and the node's input picture to put beside it ([`MaskPicture::beside`]).
//! * **Crops** ([`Renderer::person_crops`]): each person's box grown by a quarter, from a [`CROP_RENDER_PX`] render, beside the same
//!   crop of the before picture.
//!
//! The pictures are 8-bit sRGB, `width * height * 3` bytes, rows top to bottom. The JPEG that goes to the agent is made later, in
//! `ym-agents`. Nothing is kept: every call renders what it is asked for.

use ym_gpu::queue::CancelToken;

use super::RenderError;
use super::color::PhotoSource;
use super::graph::{ComputeDevice, Renderer};
use super::thumbs::ending_at_output;
use super::viewport::{MaskStyle, MaskView};
use crate::settings::{DevelopSettings, MaskKind, MaskShape, NodeId, NodeRef};
use crate::vision::VisionKind;

/// The long edge of the reference, the before picture and the render the agent is shown, in pixels (`docs/35` section 5.2).
pub const GRADE_PICTURE_PX: usize = 768;
/// The long edge of a mask picture and of the input picture beside it.
pub const MASK_PICTURE_PX: usize = 512;
/// The long edge of the render a person's crop is cut from.
pub const CROP_RENDER_PX: usize = 1536;
/// A person's box is grown by this much of its own size (a quarter: 1.25 times as wide and as tall, round its centre).
pub const CROP_GROWTH: f64 = 0.25;
/// The most crops a round has (`docs/35` section 5.2).
pub const MAX_CROPS: usize = 4;
/// The most mask pictures a round has.
pub const MAX_MASK_PICTURES: usize = 8;
/// The gap between two pictures put side by side, in pixels, and its grey code.
const GAP_PX: usize = 6;
const GAP_CODE: u8 = 20;

/// An 8-bit sRGB picture and where its colour pass ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GradePicture {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `width * height * 3` bytes, interleaved, rows top to bottom.
    pub rgb: Vec<u8>,
    /// Where the colour pass ran: the device, or the CPU (also when the device was tried and failed).
    pub device: ComputeDevice,
}

impl GradePicture {
    /// The part of the picture inside `[x0, y0, x1, y1]`, fractions of the width and the height, cut to the picture (at least one
    /// pixel each way).
    #[must_use]
    pub fn crop(&self, region: [f64; 4]) -> Self {
        let edge = |f: f64, n: usize| -> usize {
            let v = (f.clamp(0.0, 1.0) * n as f64).round();
            if v.is_nan() { 0 } else { (v as usize).min(n) }
        };
        let (x0, x1) = (edge(region[0], self.width), edge(region[2], self.width));
        let (y0, y1) = (edge(region[1], self.height), edge(region[3], self.height));
        let (x1, y1) = (
            x1.max(x0 + 1).min(self.width),
            y1.max(y0 + 1).min(self.height),
        );
        let x0 = x0.min(x1 - 1);
        let y0 = y0.min(y1 - 1);
        let (w, h) = (x1 - x0, y1 - y0);
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in y0..y1 {
            rgb.extend_from_slice(&self.rgb[(y * self.width + x0) * 3..(y * self.width + x1) * 3]);
        }
        Self {
            width: w,
            height: h,
            rgb,
            device: self.device,
        }
    }

    /// The picture at `height` pixels tall with its proportions, by bilinear sampling (the same arithmetic on every machine).
    #[must_use]
    pub fn resized_to_height(&self, height: usize) -> Self {
        let height = height.max(1);
        if height == self.height {
            return self.clone();
        }
        let width =
            ((self.width as f64 * height as f64 / self.height as f64).round() as usize).max(1);
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..height {
            let fy = ((y as f64 + 0.5) * self.height as f64 / height as f64 - 0.5)
                .clamp(0.0, (self.height - 1) as f64);
            let (y0, ty) = (fy.floor() as usize, fy - fy.floor());
            let y1 = (y0 + 1).min(self.height - 1);
            for x in 0..width {
                let fx = ((x as f64 + 0.5) * self.width as f64 / width as f64 - 0.5)
                    .clamp(0.0, (self.width - 1) as f64);
                let (x0, tx) = (fx.floor() as usize, fx - fx.floor());
                let x1 = (x0 + 1).min(self.width - 1);
                for c in 0..3 {
                    let at =
                        |xx: usize, yy: usize| f64::from(self.rgb[(yy * self.width + xx) * 3 + c]);
                    let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
                    let bottom = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
                    rgb[(y * width + x) * 3 + c] =
                        (top * (1.0 - ty) + bottom * ty).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Self {
            width,
            height,
            rgb,
            device: self.device,
        }
    }

    /// This picture and `other` side by side, left and right, with a six-pixel dark gap; `other` is scaled to this picture's height
    /// when it differs.
    #[must_use]
    pub fn beside(&self, other: &Self) -> Self {
        let right = other.resized_to_height(self.height);
        let width = self.width + GAP_PX + right.width;
        let mut rgb = vec![GAP_CODE; width * self.height * 3];
        for y in 0..self.height {
            let row = &mut rgb[y * width * 3..(y + 1) * width * 3];
            row[..self.width * 3]
                .copy_from_slice(&self.rgb[y * self.width * 3..(y + 1) * self.width * 3]);
            row[(self.width + GAP_PX) * 3..]
                .copy_from_slice(&right.rgb[y * right.width * 3..(y + 1) * right.width * 3]);
        }
        let device = if self.device == ComputeDevice::Cpu || other.device == ComputeDevice::Cpu {
            ComputeDevice::Cpu
        } else {
            ComputeDevice::Gpu
        };
        Self {
            width,
            height: self.height,
            rgb,
            device,
        }
    }
}

/// An inner node of a Reference Grade container, by path: the container's number and the node's number inside it.
/// A node of the photo's own graph has no `inner`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodePath {
    /// The node, or the container when `inner` is set.
    pub node: u32,
    /// The node's number inside the container `node`.
    pub inner: Option<u32>,
}

/// A mask picture: what a node's masks select, and the picture the node reads, to draw side by side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskPicture {
    /// The node.
    pub path: NodePath,
    /// The picture the node reads, through the Output, at [`MASK_PICTURE_PX`].
    pub input: GradePicture,
    /// The node's mask in Mask only style: grey, the code value is the mask (white selected, black not), the same size.
    pub mask: GradePicture,
}

impl MaskPicture {
    /// The input picture on the left and the mask on the right: the one picture the agent is sent.
    #[must_use]
    pub fn beside(&self) -> GradePicture {
        self.input.beside(&self.mask)
    }
}

/// A person's crop: the render and the before picture over the same part of the photo.
#[derive(Debug, Clone, PartialEq)]
pub struct PersonCrop {
    /// The part of the photo, `[x0, y0, x1, y1]` in fractions of the photo frame: the person's box grown by [`CROP_GROWTH`], cut to the frame.
    pub region: [f64; 4],
    /// The render, cut from a [`CROP_RENDER_PX`] picture.
    pub render: GradePicture,
    /// The before picture, the same cut.
    pub before: GradePicture,
}

impl PersonCrop {
    /// The render on the left and the before picture on the right.
    #[must_use]
    pub fn beside(&self) -> GradePicture {
        self.render.beside(&self.before)
    }
}

/// The photo with the container `container` bypassed, in place of its Reference Grade: the **before** picture's source
/// (`docs/35` section 5.1). `settings` are the photo's own settings, the container included (a [`PhotoSource`] holds them with the
/// containers already replaced by their inner nodes); the whole graph stays, and the person's Output still ends it.
#[must_use]
pub fn before_source(src: &PhotoSource, settings: &DevelopSettings, container: u32) -> PhotoSource {
    let mut s = settings.clone();
    if let Some(node) = s.nodes.agent_grades.get_mut(&container) {
        node.bypass = true;
    }
    src.with_settings(s)
}

/// A box grown by [`CROP_GROWTH`] of its own size round its centre, cut to the photo frame. Fractions of the photo frame.
#[must_use]
pub fn grown_box(b: [f64; 4]) -> [f64; 4] {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    let (dx, dy) = (w * CROP_GROWTH / 2.0, h * CROP_GROWTH / 2.0);
    [
        (b[0] - dx).max(0.0),
        (b[1] - dy).max(0.0),
        (b[2] + dx).min(1.0),
        (b[3] + dy).min(1.0),
    ]
}

/// The inner nodes of container `container` that have at least one mask row, by their inner number: the nodes that have a mask
/// picture. `src` is the photo as the render plans it.
#[must_use]
pub fn inner_nodes_with_masks(src: &PhotoSource, container: u32) -> Vec<NodePath> {
    let flat = &src.settings.nodes;
    let mut out: Vec<NodePath> = flat
        .inlined_paths()
        .into_iter()
        .filter(|&(c, _, plan)| {
            c == container && flat.masks_of(plan).is_some_and(|m| !m.items.is_empty())
        })
        .map(|(c, inner, _)| NodePath {
            node: c,
            inner: Some(inner),
        })
        .collect();
    out.sort();
    out
}

/// A People, Subject or Object row that selects nothing, as the photo's graph holds it after the pictures of a round were rendered
/// (`docs/35` decision 94).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskFinding {
    /// The inner node.
    pub path: NodePath,
    /// The node's name.
    pub name: String,
    /// The row's place among the node's rows, from 1.
    pub row: usize,
    /// The row's kind: Object, Subject or People.
    pub kind: MaskKind,
    /// The request failed (the log says why) instead of finding nothing.
    pub failed: bool,
}

impl MaskFinding {
    /// One plain sentence for the agent, for example "Node 2 'People', row 1 (People): Vision found no person in this photo."
    #[must_use]
    pub fn sentence(&self) -> String {
        let place = format!(
            "Node {} '{}', row {} ({})",
            self.path.inner.unwrap_or(self.path.node),
            self.name,
            self.row,
            self.kind.label()
        );
        let what = match (self.kind, self.failed) {
            (MaskKind::People, false) => "Vision found no person in this photo.".to_owned(),
            (MaskKind::Subject, false) => "Vision found no main subject in this photo.".to_owned(),
            (MaskKind::Object, false) => {
                "the model found no object at this row's points and box, so the row selects nothing.".to_owned()
            }
            (kind, true) => format!(
                "the {} request failed on this computer, so the row selects nothing.",
                kind.label()
            ),
            _ => "the row selects nothing.".to_owned(),
        };
        format!("{place}: {what}")
    }
}

impl Renderer {
    /// The People, Subject and Object rows of the nodes at `paths` (the inner nodes of a container,
    /// [`inner_nodes_with_masks`]) that select nothing: Vision found nothing or failed, or the
    /// Object decoder found nothing at the row's prompt. Read from the photo's graph, so call it after the pictures of the round were
    /// rendered ([`Renderer::grade_picture`] makes the masks and keeps them); a row whose mask was never asked for is not listed.
    #[must_use]
    pub fn mask_findings(&self, src: &PhotoSource, paths: &[NodePath]) -> Vec<MaskFinding> {
        let flat = &src.settings.nodes;
        let mut out = Vec::new();
        for &path in paths {
            let Some(plan) = flat.plan_id(path.node, path.inner) else {
                continue;
            };
            let Some(node) = flat.corrector(plan) else {
                continue;
            };
            for (k, item) in node.masks.items.iter().enumerate() {
                if !item.enabled {
                    continue;
                }
                let (kind, failed) = match &item.shape {
                    MaskShape::People(_) => (
                        MaskKind::People,
                        self.vision_row_outcome(src, VisionKind::People),
                    ),
                    MaskShape::Subject(_) => (
                        MaskKind::Subject,
                        self.vision_row_outcome(src, VisionKind::Subject),
                    ),
                    MaskShape::Object(o) => (
                        MaskKind::Object,
                        self.object_row_found_nothing(src, o).then_some(false),
                    ),
                    _ => continue,
                };
                if let Some(failed) = failed {
                    out.push(MaskFinding {
                        path,
                        name: node.name.clone(),
                        row: k + 1,
                        kind,
                        failed,
                    });
                }
            }
        }
        out
    }

    /// The whole photo as the person sees it, through its Output, at `long_edge` px on the long edge (a smaller photo is not enlarged),
    /// in sRGB, 8 bits. The renderer's graphics device makes it when there is one (the person's policy of `docs/17`), as it makes a frame of
    /// the viewport (a device that fails hands the frame to the CPU, which `device` says), else the CPU reference path does. There is no
    /// way to force the CPU: a device renderer keeps the raw groups it made in the photo's graph, so a "forced" picture would not be the
    /// CPU's bytes. A device picture is within the device tolerances of the CPU's (`docs/17` D8).
    ///
    /// # Errors
    ///
    /// [`RenderError`] for unusable data, a mask this computer cannot make, or a cancelled job.
    pub fn grade_picture(
        &self,
        src: &PhotoSource,
        long_edge: usize,
        cancel: &CancelToken,
    ) -> Result<GradePicture, RenderError> {
        let (p, device) = self.whole_view(src, long_edge, None, false, true, cancel)?;
        Ok(GradePicture {
            width: p.width,
            height: p.height,
            rgb: p.rgb,
            device,
        })
    }

    /// The picture of the mask of the node at `path`: the mask view in Mask only style at [`MASK_PICTURE_PX`] and the picture the node
    /// reads, both through the Output. `None` when the photo has no such node or the node has no mask row.
    ///
    /// # Errors
    ///
    /// [`RenderError`] as [`Renderer::grade_picture`].
    pub fn mask_picture(
        &self,
        src: &PhotoSource,
        path: NodePath,
        cancel: &CancelToken,
    ) -> Result<Option<MaskPicture>, RenderError> {
        let flat = &src.settings;
        let Some(plan) = flat.nodes.plan_id(path.node, path.inner) else {
            return Ok(None);
        };
        if !flat
            .nodes
            .masks_of(plan)
            .is_some_and(|m| !m.items.is_empty())
        {
            return Ok(None);
        }
        // What the node reads: the source of the link into its picture port; a node with no link reads the Input.
        let into = NodeRef::picture(NodeId::Corrector(plan));
        let from = flat
            .nodes
            .links
            .iter()
            .find(|l| l.to == into)
            .map_or_else(|| NodeRef::picture(NodeId::Input), |l| l.from.clone());
        let input_src = src.with_settings(ending_at_output(flat, from));
        let (input, input_device) =
            self.whole_view(&input_src, MASK_PICTURE_PX, None, false, true, cancel)?;
        let view = MaskView {
            node: path.node,
            style: MaskStyle::MaskOnly,
            row: None,
            depth: false,
            face: None,
            inner: path.inner,
            spots: None,
        };
        let (mask, mask_device) =
            self.whole_view(src, MASK_PICTURE_PX, Some(view), false, true, cancel)?;
        Ok(Some(MaskPicture {
            path,
            input: GradePicture {
                width: input.width,
                height: input.height,
                rgb: input.rgb,
                device: input_device,
            },
            mask: GradePicture {
                width: mask.width,
                height: mask.height,
                rgb: mask.rgb,
                device: mask_device,
            },
        }))
    }

    /// The crops of the people: for each box (fractions of the photo frame, the first [`MAX_CROPS`] of them) the render and the
    /// before picture over the box grown by a quarter ([`grown_box`]), cut from a [`CROP_RENDER_PX`] render of each. Nothing is rendered
    /// for no boxes.
    ///
    /// # Errors
    ///
    /// [`RenderError`] as [`Renderer::grade_picture`].
    pub fn person_crops(
        &self,
        render: &PhotoSource,
        before: &PhotoSource,
        boxes: &[[f64; 4]],
        cancel: &CancelToken,
    ) -> Result<Vec<PersonCrop>, RenderError> {
        let boxes = &boxes[..boxes.len().min(MAX_CROPS)];
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        let rendered = self.grade_picture(render, CROP_RENDER_PX, cancel)?;
        let earlier = self.grade_picture(before, CROP_RENDER_PX, cancel)?;
        Ok(boxes
            .iter()
            .map(|&b| {
                let region = grown_box(b);
                PersonCrop {
                    region,
                    render: rendered.crop(region),
                    before: earlier.crop(region),
                }
            })
            .collect())
    }
}
