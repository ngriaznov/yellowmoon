//! The elements of a picture for the Reference Grade by a coding agent (`docs/35` section 6.2).
//!
//! Found on the before picture and on the reference, at the picture's size:
//!
//! * **sky, vegetation, water, ground and built surfaces** from the segmenter (EoMT, `ym_ml::eomt`);
//! * **skin and hair** from MediaPipe's Selfie Multiclass, looked for in each person (`ym_ml::scene::person_parts`);
//! * **people**, each as an instance: the 4-connected pieces of the person mask, largest first, with their boxes for the crops. The
//!   person mask is Apple Vision's People mask on a Mac that has it (`crate::vision`), else the segmenter's `person`. EoMT's label
//!   map holds classes, not segment numbers, and Vision gives the union of its instances, so an instance here is a connected piece.
//!
//! An element source that is not there (the weights are missing or damaged, the computer has no Vision) gives no element and never an
//! error: [`ElementsFound::sources`] says what was used. Only a cancelled job is an error. Regions the agent names by box are made by
//! [`ym_color::grade_check::region_element`].

use ym_color::grade_check::{Element, ElementClass, ElementMask, Pair};
use ym_gpu::queue::CancelToken;
use ym_ml::scene::{BUILT, GROUND, SKIN, SKY, VEGETATION, WATER, label_components};

use super::RenderError;
use super::grade_pictures::GradePicture;
use super::graph::Renderer;
use crate::apple_auto::AdvisorPicture;
use crate::vision::{VisionKind, VisionMask};

/// An element must cover this share of the picture to be listed (the tables do not judge fewer than 150 pixels in any case).
pub const ELEMENT_MIN_SHARE: f64 = 0.005;

/// Where the people came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeopleSource {
    /// No source made a person mask: no people, no skin, no hair.
    None,
    /// The segmenter's `person` class.
    Segmenter,
    /// Apple Vision's People mask (a Mac that has it).
    Vision,
}

/// What each source gave, for the notes of a grade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElementSources {
    /// The segmenter ran: sky, vegetation, water, ground and built are looked for.
    pub segmenter: bool,
    /// The Selfie network ran: skin and hair are looked for.
    pub skin_hair: bool,
    /// Where the people's mask came from.
    pub people: PeopleSource,
}

/// A person's box, for the crops.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonBox {
    /// `[x0, y0, x1, y1]` in fractions of the picture, round the person's pixels.
    pub region: [f64; 4],
    /// The person's share of the picture.
    pub share: f64,
}

/// The elements found on a picture.
#[derive(Debug, Clone, PartialEq)]
pub struct ElementsFound {
    /// The picture's width.
    pub width: usize,
    /// The picture's height.
    pub height: usize,
    /// The elements: the classes in the order sky, vegetation, water, ground, built, skin, hair, then the people (largest first).
    pub elements: Vec<Element>,
    /// The people's boxes, in the order of the person elements.
    pub people: Vec<PersonBox>,
    /// What was used.
    pub sources: ElementSources,
}

impl ElementsFound {
    fn nothing(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            elements: Vec::new(),
            people: Vec::new(),
            sources: ElementSources {
                segmenter: false,
                skin_hair: false,
                people: PeopleSource::None,
            },
        }
    }
}

fn mask_of(
    bits: impl Iterator<Item = bool>,
    width: usize,
    height: usize,
) -> Option<(ElementMask, usize)> {
    let weights: Vec<u8> = bits.map(|b| if b { 255 } else { 0 }).collect();
    let count = weights.iter().filter(|&&w| w != 0).count();
    ElementMask::new(width, height, weights)
        .ok()
        .map(|m| (m, count))
}

impl Renderer {
    /// The elements of `picture` (the before picture, or the reference, at [`GRADE_PICTURE_PX`](super::grade_pictures::GRADE_PICTURE_PX)).
    /// It uses the scene model and the Vision provider this renderer's options hold; a source that is missing is left out.
    ///
    /// # Errors
    ///
    /// [`RenderError::Cancelled`] only.
    pub fn find_elements(
        &self,
        picture: &GradePicture,
        cancel: &CancelToken,
    ) -> Result<ElementsFound, RenderError> {
        let (w, h) = (picture.width, picture.height);
        let mut found = ElementsFound::nothing(w, h);
        if w == 0 || h == 0 || picture.rgb.len() != w * h * 3 {
            return Ok(found);
        }
        let n = (w * h) as f64;
        let options = self.options();
        if cancel.is_cancelled() {
            return Err(RenderError::Cancelled);
        }
        // The person mask of a Mac that has People; the segmenter's is the answer where it has not, or finds no one.
        let vision_person: Option<Vec<bool>> = options.vision.as_ref().and_then(|v| {
            if !v.support().people.is_supported() {
                return None;
            }
            let handed = AdvisorPicture { width: w, height: h, rgb: picture.rgb.clone() };
            match v.mask(VisionKind::People, &handed) {
                Ok(VisionMask::Plane(p)) => Some(p.data.iter().map(|&x| x >= 0.5).collect()),
                Ok(VisionMask::NothingFound) => None,
                Err(e) => {
                    tracing::warn!(error = %e, "Vision's People mask failed; the segmenter's person is used");
                    None
                }
            }
        });
        if cancel.is_cancelled() {
            return Err(RenderError::Cancelled);
        }
        let stopped = || cancel.is_cancelled();
        let parts = match options.scene_model.as_ref().filter(|m| m.available()) {
            None => None,
            Some(model) => {
                match model.parts_of(&picture.rgb, w, h, vision_person.as_deref(), &stopped) {
                    Ok(parts) => Some((parts, model.skin_available())),
                    Err(RenderError::Cancelled) => return Err(RenderError::Cancelled),
                    Err(e) => {
                        tracing::warn!(error = %e, "the scene model failed; the elements of this picture are left out");
                        None
                    }
                }
            }
        };
        let mut person_mask: Option<Vec<bool>> = vision_person.clone();
        if let Some((parts, skin_available)) = &parts {
            found.sources.segmenter = true;
            found.sources.skin_hair = *skin_available;
            let bits = &parts.scene.bits;
            for (bit, class, name) in [
                (SKY, ElementClass::Sky, "sky"),
                (VEGETATION, ElementClass::Vegetation, "vegetation"),
                (WATER, ElementClass::Water, "water"),
                (GROUND, ElementClass::Ground, "ground"),
                (BUILT, ElementClass::Built, "built surfaces"),
            ] {
                if let Some((mask, count)) = mask_of(bits.iter().map(|b| b & bit != 0), w, h)
                    && count as f64 / n >= ELEMENT_MIN_SHARE
                {
                    found.elements.push(Element {
                        class,
                        name: name.to_owned(),
                        mask,
                        pair: Pair::Same,
                    });
                }
            }
            if *skin_available {
                if let Some((mask, count)) = mask_of(bits.iter().map(|b| b & SKIN != 0), w, h)
                    && count as f64 / n >= ELEMENT_MIN_SHARE
                {
                    found.elements.push(Element {
                        class: ElementClass::Skin,
                        name: "skin".to_owned(),
                        mask,
                        pair: Pair::Same,
                    });
                }
                if let Some((mask, count)) = mask_of(parts.hair.iter().copied(), w, h)
                    && count as f64 / n >= ELEMENT_MIN_SHARE
                {
                    found.elements.push(Element {
                        class: ElementClass::Hair,
                        name: "hair".to_owned(),
                        mask,
                        pair: Pair::Same,
                    });
                }
            }
            if person_mask.is_none() {
                person_mask = Some(parts.person.clone());
                found.sources.people = PeopleSource::Segmenter;
            }
        }
        if vision_person.is_some() {
            found.sources.people = PeopleSource::Vision;
        }
        // The people, one element each, largest first.
        if let Some(person) = person_mask {
            let pieces = label_components(&person, w, h);
            let mut order: Vec<usize> = (0..pieces.list.len())
                .filter(|&i| pieces.list[i].0 as f64 / n >= ELEMENT_MIN_SHARE)
                .collect();
            order.sort_by(|&a, &b| pieces.list[b].0.cmp(&pieces.list[a].0).then(a.cmp(&b)));
            for (k, &i) in order.iter().enumerate() {
                let (count, bb) = pieces.list[i];
                let label = i as u32 + 1;
                if let Some((mask, _)) = mask_of(pieces.label.iter().map(|&l| l == label), w, h) {
                    found.elements.push(Element {
                        class: ElementClass::Person,
                        name: format!("person {}", k + 1),
                        mask,
                        pair: Pair::Same,
                    });
                    found.people.push(PersonBox {
                        region: [
                            bb[0] as f64 / w as f64,
                            bb[1] as f64 / h as f64,
                            (bb[2] + 1) as f64 / w as f64,
                            (bb[3] + 1) as f64 / h as f64,
                        ],
                        share: count as f64 / n,
                    });
                }
            }
            if found.people.is_empty() && found.sources.people != PeopleSource::Vision {
                found.sources.people = if parts.is_some() {
                    PeopleSource::Segmenter
                } else {
                    PeopleSource::None
                };
            }
        }
        Ok(found)
    }
}
