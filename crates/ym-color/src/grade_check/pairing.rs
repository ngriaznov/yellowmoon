//! Pairing the elements of a picture with the reference's (`docs/35` section 6.2): by class, in order within a class; an element
//! the reference lacks is compared with the reference's colour in the same tone band and hue family (`palette.py --near`).

use super::{
    ElementMask, GradeCheckError, HueFamily, LabPicture, Nearest, Pair, RegionSpec, Side, ToneBand,
    nearest_palette, palette, select_stats,
};

/// What kind of thing an element is. Pairing is by class: sky with sky, skin only with skin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElementClass {
    /// Sky.
    Sky,
    /// Vegetation.
    Vegetation,
    /// Water.
    Water,
    /// Ground.
    Ground,
    /// Built surfaces (architecture and interior).
    Built,
    /// Skin.
    Skin,
    /// Hair.
    Hair,
    /// A person (one element for each person, largest first).
    Person,
    /// A region the agent named by a box: no counterpart by class, so it takes the reference's colour by the near rule.
    Region,
}

impl ElementClass {
    /// The plain name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Sky => "sky",
            Self::Vegetation => "vegetation",
            Self::Water => "water",
            Self::Ground => "ground",
            Self::Built => "built",
            Self::Skin => "skin",
            Self::Hair => "hair",
            Self::Person => "person",
            Self::Region => "region",
        }
    }
}

/// An element found on a picture: a class, a name and a mask at the picture's size.
#[derive(Debug, Clone, PartialEq)]
pub struct Element {
    /// Its class.
    pub class: ElementClass,
    /// Its name in the tables.
    pub name: String,
    /// Where it is.
    pub mask: ElementMask,
    /// [`Pair::Palette`] for an object that takes the reference's palette.
    pub pair: Pair,
}

/// The regions to compare: each element of the render's picture against its counterpart in the reference. The i-th element of a class
/// pairs with the i-th of that class in the reference; an element with none (and every [`ElementClass::Region`] and
/// [`Pair::Palette`] element) takes the reference's nearest palette entry to its own colour ([`nearest_palette`]), and its row says so.
///
/// # Errors
///
/// [`GradeCheckError::SizeMismatch`] when an element's mask is not its picture's size.
pub fn pair_elements(
    render: &LabPicture,
    reference: &LabPicture,
    render_elements: &[Element],
    reference_elements: &[Element],
) -> Result<Vec<RegionSpec>, GradeCheckError> {
    let ref_palette = palette(reference);
    let mut used: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    for e in render_elements {
        let side = Side::mask(e.mask.clone());
        let by_class = (e.pair == Pair::Same && e.class != ElementClass::Region)
            .then(|| {
                reference_elements
                    .iter()
                    .enumerate()
                    .find(|(i, r)| r.class == e.class && !used.contains(i))
            })
            .flatten();
        if let Some((i, r)) = by_class {
            used.push(i);
            out.push(RegionSpec {
                name: e.name.clone(),
                pair: e.pair,
                render: side,
                reference: Side::mask(r.mask.clone()),
            });
            continue;
        }
        let (reference_side, how) = near_side(render, &side, &ref_palette)?;
        out.push(RegionSpec {
            name: format!("{} ({how})", e.name),
            pair: e.pair,
            render: side,
            reference: reference_side,
        });
    }
    Ok(out)
}

/// The reference side for an element the reference lacks, and a few words for its row.
fn near_side(
    render: &LabPicture,
    element: &Side,
    ref_palette: &[super::PaletteRow],
) -> Result<(Side, String), GradeCheckError> {
    let sel = element.select(render, "render mask", (render.width(), render.height()))?;
    let Some(stats) = select_stats(render, &sel) else {
        return Ok((
            Side::frame(),
            "no counterpart in the reference: its whole frame".to_owned(),
        ));
    };
    Ok(match nearest_palette(ref_palette, stats.hue, stats.l50) {
        Some(n @ (Nearest::Colour(r) | Nearest::Grey(r))) => {
            let what = if r.family == HueFamily::Grey {
                "grey".to_owned()
            } else {
                r.family.name().to_owned()
            };
            (
                n.side(),
                format!(
                    "no counterpart: the reference's {what} in the {}",
                    r.band.name()
                ),
            )
        }
        None => (
            Side::frame().narrowed(Some(ToneBand::of(stats.l50)), None),
            format!(
                "no counterpart: the reference's {} in general",
                ToneBand::of(stats.l50).name()
            ),
        ),
    })
}

/// A box region the agent named (`regions` of the answer, `docs/35` section 5.3): the element for [`pair_elements`].
///
/// # Errors
///
/// [`GradeCheckError::BadMask`] never in practice; the box is turned into a mask of the picture's size.
pub fn region_element(
    name: &str,
    boxed: [f64; 4],
    palette: bool,
    width: usize,
    height: usize,
) -> Result<Element, GradeCheckError> {
    let (xa, xb) = (frac(boxed[0], width), frac(boxed[2], width));
    let (ya, yb) = (frac(boxed[1], height), frac(boxed[3], height));
    let mut w = vec![0u8; width * height];
    for y in ya..yb {
        if xa < xb {
            w[y * width + xa..y * width + xb].fill(255);
        }
    }
    Ok(Element {
        class: ElementClass::Region,
        name: name.to_owned(),
        mask: ElementMask::new(width, height, w)?,
        pair: if palette { Pair::Palette } else { Pair::Same },
    })
}

fn frac(f: f64, n: usize) -> usize {
    let v = (f * n as f64).trunc();
    if v.is_nan() || v <= 0.0 {
        0
    } else {
        (v as usize).min(n)
    }
}
