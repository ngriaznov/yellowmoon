//! The content of a Fill at the render's exposure and grade (`docs/37-object-removal.md` section 4.2, OR-F19 and OR-F20).
//!
//! A Fill's content is made from the analysis picture at Input exposure 0 EV. The node receives the picture at the render's
//! exposure. The membrane of section 4.2 cannot make up the difference: it adds LogC4 codes, and one exposure moves a dark
//! value by far fewer codes than a mid one, so an offset measured on a dark or strongly coloured rim leaves the patch too
//! light (or, at a raised exposure, too dark) and off in colour. So the content is given the exposure itself first, in linear
//! light, through the two stages the exposure goes through before the node: the gain of C6 and the highlight range of C7
//! (whose knee and reach depend on the exposure). The low-light toe follows the exposure by itself (its width does). The
//! membrane then carries only what is left, as at 0 EV.
//!
//! Then it goes through the point steps of the nodes between the Input and the removal node
//! ([`ColorChain::apply_without_place`]), which the content has not been through either.
//!
//! A thin piece's diffusion content is made from the node's input and is never moved.

use std::sync::Arc;

use super::{Base, ContentGrid, PieceAnalysis};
use crate::consts::Vec3;
use crate::display::ColorChain;
use crate::logc::{logc4_decode_rgb, logc4_encode_rgb};
use rayon::prelude::*;

use crate::tone::{AchromaticGate, HighlightRange, ToneParams, luma, stops_over_grey};

/// What moves a content made at Input exposure 0 EV to the exposure of a render.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reexposure {
    /// The render's Input exposure in stops, never 0.
    pub stops: f64,
    /// C7's highlight range at 0 EV, which the content has been through.
    pub from: HighlightRange,
    /// C7's highlight range of the render.
    pub to: HighlightRange,
    /// The achromatic gate of both.
    pub gate: AchromaticGate,
}

impl Reexposure {
    /// The move for a render whose C7 parameters are `tone` and whose Input exposure is `stops`, or `None` at 0 EV (and for a
    /// number that is not finite), where the content is used as it is, bit for bit.
    #[must_use]
    pub fn new(tone: &ToneParams, stops: f64) -> Option<Self> {
        if !stops.is_finite() || stops == 0.0 {
            return None;
        }
        Some(Self {
            stops,
            // The clip level carries the exposure.
            from: HighlightRange::new(tone.highlights, tone.clip_level * (-stops).exp2()),
            to: tone.range(),
            gate: tone.gate,
        })
    }

    /// The gain in stops of a linear AWG4 pixel of the 0 EV picture: the exposure, and what the highlight range does with it.
    fn gain_stops(&self, rgb: Vec3) -> f64 {
        let y = luma(rgb);
        if !y.is_finite() || y <= 0.0 {
            return self.stops;
        }
        let (now, purity_weight) = (stops_over_grey(y), self.gate.weight(rgb));
        let before = self.from.stops_before(now, purity_weight);
        self.to.stops_gated(before + self.stops, purity_weight) - now
    }

    /// The linear AWG4 value at the render's exposure of a finite LogC4 code of the 0 EV picture.
    fn linear(&self, code: Vec3) -> Vec3 {
        let rgb = logc4_decode_rgb(code);
        let gain = self.gain_stops(rgb).exp2();
        rgb.map(|c| c * gain)
    }

    /// The LogC4 code of the 0 EV picture at the render's exposure. A pixel with a channel that is not finite stays as it is.
    #[must_use]
    pub fn code(&self, code: Vec3) -> Vec3 {
        if code.iter().any(|c| !c.is_finite()) {
            return code;
        }
        logc4_encode_rgb(self.linear(code))
    }
}

/// What moves a content of the analysis to what the removal node receives: the render's exposure, then the grade of the nodes
/// before it.
#[derive(Debug, Clone)]
pub struct ContentMove {
    reexposure: Option<Reexposure>,
    before: Option<Arc<ColorChain>>,
}

impl ContentMove {
    /// The move for a render whose exposure move is `reexposure` and whose chain up to the removal node's input is `before`,
    /// or `None` where there is nothing to do (0 EV and no node that changes a value without a place): the content is then
    /// used as it is, bit for bit.
    #[must_use]
    pub fn new(reexposure: Option<Reexposure>, before: &Arc<ColorChain>) -> Option<Self> {
        let before = before.changes_without_place().then(|| Arc::clone(before));
        (reexposure.is_some() || before.is_some()).then_some(Self { reexposure, before })
    }

    /// The exposure move alone, when it is the whole move (the device then makes it in its shader); `None` when nodes grade
    /// the content too, or at 0 EV.
    #[must_use]
    pub fn exposure_alone(&self) -> Option<Reexposure> {
        self.reexposure.filter(|_| self.before.is_none())
    }

    /// Whether nodes grade the content.
    #[must_use]
    pub fn grades(&self) -> bool {
        self.before.is_some()
    }

    /// The LogC4 code the removal node would have received for a content of code `code`. A pixel with a channel that is not
    /// finite stays as it is.
    #[must_use]
    pub fn code(&self, code: Vec3) -> Vec3 {
        if code.iter().any(|c| !c.is_finite()) {
            return code;
        }
        match (&self.reexposure, &self.before) {
            (Some(to), None) => logc4_encode_rgb(to.linear(code)),
            (to, Some(chain)) => {
                let linear = match to {
                    Some(to) => to.linear(code),
                    None => logc4_decode_rgb(code),
                };
                chain.apply_without_place(linear).0
            }
            (None, None) => code,
        }
    }
}

impl ContentGrid {
    /// The grid with every cell moved. The cells are independent, so the bits are the same on any number of threads.
    #[must_use]
    pub fn moved(&self, by: &ContentMove) -> Self {
        let mut data = self.data.clone();
        data.par_chunks_mut(3 * self.width.max(1)).for_each(|row| {
            for cell in row.chunks_exact_mut(3) {
                let moved = by.code([cell[0], cell[1], cell[2]].map(f64::from));
                for (v, m) in cell.iter_mut().zip(moved) {
                    *v = m as f32;
                }
            }
        });
        Self {
            origin: self.origin,
            extent: self.extent,
            width: self.width,
            height: self.height,
            data,
        }
    }
}

impl PieceAnalysis {
    /// The piece with its Fill content moved; `None` for a piece that has no content of the analysis (a Heal, and a thin
    /// piece's diffusion, whose content is made from the node's input).
    #[must_use]
    pub fn moved(&self, by: &ContentMove) -> Option<Self> {
        let Base::Fill { content, offsets } = &self.base else {
            return None;
        };
        let mut moved = self.clone();
        moved.base = Base::Fill {
            content: content.moved(by),
            offsets: offsets.clone(),
        };
        Some(moved)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logc::logc4_encode_rgb;

    /// A camera clip 3.6 stops over grey and a toe well inside the dark values.
    const CLIP: f64 = 0.18 * 12.1;
    const FLOOR: f64 = 0.002;

    fn tone(highlights: f64, ev: f64) -> ToneParams {
        let g = ev.exp2();
        ToneParams::new(highlights, 0.5, CLIP * g, FLOOR * g).expect("tone")
    }

    /// The reference is C7 itself: the chain's picture at `ev` of a scene is what the move must make of its picture at 0 EV.
    /// Greys from deep shadow to the clip and saturated colours, with and without the highlight range.
    #[test]
    fn a_content_moved_to_an_exposure_is_the_chains_picture_at_that_exposure() {
        let colours = [
            [1.0, 1.0, 1.0],
            [1.0, 0.08, 0.06],
            [0.1, 0.3, 1.0],
            [0.6, 1.0, 0.2],
            [1.0, 0.7, 0.5],
        ];
        let levels = [0.0005, 0.003, 0.012, 0.05, 0.18, 0.5, 1.0, 1.6, 2.1];
        let mut worst = 0.0f64;
        for highlights in [0.0, 0.6, 1.0] {
            let base = tone(highlights, 0.0);
            for ev in [-4.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0] {
                let at = tone(highlights, ev);
                let to = Reexposure::new(&at, ev).expect("not 0 EV");
                for colour in colours {
                    for level in levels {
                        let scene = colour.map(|c: f64| c * level);
                        let made = logc4_encode_rgb(base.apply_rgb(scene));
                        let want = logc4_encode_rgb(at.apply_rgb(scene.map(|c| c * ev.exp2())));
                        let got = to.code(made);
                        for c in 0..3 {
                            worst = worst.max((got[c] - want[c]).abs());
                        }
                    }
                }
            }
        }
        // A tenth of a 16-bit code.
        assert!(worst < 1.5e-6, "{worst}");
    }

    #[test]
    fn at_0_ev_there_is_no_move() {
        assert_eq!(Reexposure::new(&tone(0.6, 0.0), 0.0), None);
        assert_eq!(Reexposure::new(&tone(0.6, 0.0), -0.0), None);
        assert_eq!(Reexposure::new(&tone(0.6, 0.0), f64::NAN), None);
    }
}
