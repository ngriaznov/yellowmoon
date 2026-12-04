//! What a grade shows the agent and measures (`docs/35` sections 5.1, 5.2 and 6): the before picture and the reference with their
//! elements, a round's pictures (render, mask pictures, crops) and its tables.

use ym_color::grade_check::{
    CheckInput, GradeCheck, LabPicture, RegionSpec, pair_elements, region_element,
};
use ym_core::app::Core;
use ym_core::apple_auto::AdvisorPicture;
use ym_core::pipeline::{
    ComputeDevice, ElementsFound, GRADE_PICTURE_PX, GradePicture as CorePicture, MAX_CROPS,
    MAX_MASK_PICTURES, PhotoSource, RenderError, before_source, inner_nodes_with_masks,
};
use ym_core::settings::DevelopSettings;
use ym_gpu::queue::CancelToken;

use crate::grade::GradePicture;
use crate::schema::GradeRegion;

/// Why preparing or rendering stopped.
#[derive(Debug)]
pub(super) enum Halt {
    /// The person cancelled.
    Cancelled,
    /// Something this grade cannot go on without; the sentence for the panel.
    Failed(String),
}

impl From<RenderError> for Halt {
    fn from(e: RenderError) -> Self {
        match e {
            RenderError::Cancelled => Halt::Cancelled,
            other => Halt::Failed(format!("The photo could not be rendered: {other}")),
        }
    }
}

/// The pictures and elements of the grade's two fixed sides, made once (`docs/35` section 5.1).
pub(super) struct Prepared {
    /// The photo with this container bypassed, at 768 px.
    pub before: CorePicture,
    pub before_lab: LabPicture,
    pub before_elements: ElementsFound,
    pub before_src: PhotoSource,
    /// The reference, at 768 px.
    pub reference: CorePicture,
    pub reference_lab: LabPicture,
    pub reference_elements: ElementsFound,
    /// The reference has no colour.
    pub grey: bool,
}

/// `p` as the picture a request carries.
pub(super) fn advisor(p: &CorePicture) -> AdvisorPicture {
    AdvisorPicture {
        width: p.width,
        height: p.height,
        rgb: p.rgb.clone(),
    }
}

/// `p` reduced so that its long edge is `long_edge` px (never enlarged).
pub(super) fn fit_long_edge(p: &CorePicture, long_edge: usize) -> CorePicture {
    if p.width.max(p.height) <= long_edge {
        return p.clone();
    }
    let height = if p.width >= p.height {
        (p.height as f64 * long_edge as f64 / p.width as f64).round() as usize
    } else {
        long_edge
    };
    let mut out = p.resized_to_height(height.max(1));
    // `resized_to_height` rounds the width, which can land one pixel over.
    while out.width.max(out.height) > long_edge && out.height > 1 {
        out = p.resized_to_height(out.height - 1);
    }
    out
}

fn lab(p: &CorePicture) -> Result<LabPicture, Halt> {
    LabPicture::from_srgb8(p.width, p.height, &p.rgb)
        .map_err(|e| Halt::Failed(format!("A picture could not be measured: {e}")))
}

/// Renders the before picture, reads the reference and finds the elements of both.
pub(super) fn prepare(
    core: &Core,
    src: &PhotoSource,
    settings: &DevelopSettings,
    node: u32,
    reference: &ym_core::reference::ReferencePicture,
    cancel: &CancelToken,
) -> Result<Prepared, Halt> {
    let before_src = before_source(src, settings, node);
    let before = core
        .renderer
        .grade_picture(&before_src, GRADE_PICTURE_PX, cancel)?;
    let scene = reference.scene();
    let reference_pic = fit_long_edge(
        &CorePicture {
            width: scene.width,
            height: scene.height,
            rgb: scene.srgb8(),
            device: ComputeDevice::Cpu,
        },
        GRADE_PICTURE_PX,
    );
    let before_elements = core.renderer.find_elements(&before, cancel)?;
    let reference_elements = core.renderer.find_elements(&reference_pic, cancel)?;
    Ok(Prepared {
        before_lab: lab(&before)?,
        reference_lab: lab(&reference_pic)?,
        before,
        before_elements,
        before_src,
        reference: reference_pic,
        reference_elements,
        grey: reference.is_grey(),
    })
}

/// The tables of one render and what the Rounds tab says of them.
pub(super) struct Tables {
    /// `None` when the picture could not be measured.
    pub check: Option<GradeCheck>,
}

impl Tables {
    /// "14 of 16 rows in tolerance; no flags".
    pub fn line(&self) -> String {
        self.check
            .as_ref()
            .map_or_else(|| "Not measured".to_owned(), |c| c.summary().line())
    }

    /// Whether a shading flag was raised (the Rounds tab shows the line in amber).
    pub fn flagged(&self) -> bool {
        self.check
            .as_ref()
            .is_some_and(|c| c.summary().shading_flags > 0)
    }
}

/// Measures `render` (the before picture itself for the structure pass) against the reference, with the elements of the before
/// picture and the regions the agent named so far.
pub(super) fn measure(
    prep: &Prepared,
    render: &CorePicture,
    regions: &[GradeRegion],
    structure_pass: bool,
) -> Tables {
    let Ok(render_lab) = lab(render) else {
        return Tables { check: None };
    };
    let mut elements = prep.before_elements.elements.clone();
    for r in regions {
        let palette = r.pair.as_deref() == Some("palette");
        if let Ok(e) = region_element(&r.name, r.bounds, palette, render.width, render.height) {
            elements.push(e);
        }
    }
    let specs: Vec<RegionSpec> = pair_elements(
        &render_lab,
        &prep.reference_lab,
        &elements,
        &prep.reference_elements.elements,
    )
    .unwrap_or_default();
    let check = ym_color::grade_check::check(&CheckInput {
        render: &render_lab,
        reference: &prep.reference_lab,
        before: if structure_pass {
            None
        } else {
            Some(&prep.before_lab)
        },
        regions: &specs,
    })
    .ok();
    Tables { check }
}

/// The mask pictures and the person crops of a round, for the candidate `src` (`docs/35` section 5.2): at most
/// [`MAX_MASK_PICTURES`] of the first and [`MAX_CROPS`] of the second.
pub(super) fn round_pictures(
    core: &Core,
    prep: &Prepared,
    candidate: &PhotoSource,
    node: u32,
    cancel: &CancelToken,
) -> Result<Vec<GradePicture>, Halt> {
    let mut out = Vec::new();
    for path in inner_nodes_with_masks(candidate, node)
        .into_iter()
        .take(MAX_MASK_PICTURES)
    {
        let Some(mask) = core.renderer.mask_picture(candidate, path, cancel)? else {
            continue;
        };
        let inner = path.inner.unwrap_or(0);
        out.push(GradePicture::new(
            format!("mask-{inner}"),
            format!("Mask of node {inner}: the picture the node reads on the left, what its masks select on the right (white is selected)"),
            advisor(&mask.beside()),
        ));
    }
    let boxes: Vec<[f64; 4]> = prep
        .before_elements
        .people
        .iter()
        .map(|p| p.region)
        .take(MAX_CROPS)
        .collect();
    let crops = core
        .renderer
        .person_crops(candidate, &prep.before_src, &boxes, cancel)?;
    for (k, crop) in crops.iter().enumerate() {
        out.push(GradePicture::new(
            format!("person-{}", k + 1),
            format!(
                "Person {}, enlarged: your render on the left, the before picture on the right",
                k + 1
            ),
            advisor(&crop.beside()),
        ));
    }
    Ok(out)
}
