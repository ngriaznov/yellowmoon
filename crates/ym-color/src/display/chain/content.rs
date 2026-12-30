//! The point steps of a plan on a value that has no place in the photo (`docs/37-object-removal.md` section 4.2, OR-F20).
//!
//! A Fill's content is moved into the hole from somewhere else, so it has to go through what the nodes before the removal node
//! did to the hole's surroundings. A content cell is a value alone: it has no pixel in the photo and no neighbourhood. A node
//! is therefore run on it only when what it does depends on the value alone:
//!
//! * a corrector and a Colour Uniform node run as they are (their own `PreparedNode::apply`: the pull, the trim, C9, C9b and
//!   C11), unless a mask or a key decides where they apply;
//! * a mixer, a Splitter and a Combiner run as they are (`ColorChain::run_join`);
//! * every other node (one with mask rows, an Invert or a linked key; Film; Face Refinement; Blur; Relight; an earlier Object
//!   Removal) is left out: it passes its picture through, and as a Layer's alpha it counts as 0.

use super::{ColorChain, JoinOut, PictureRef, PlanState};
use crate::consts::Vec3;
use crate::gamut::LinearAwg4;
use crate::logc::LogC4;
use crate::plan::JoinKind;

impl ColorChain {
    /// Whether any node of the plan changes a value that has no place in the photo. Where none does,
    /// [`ColorChain::apply_without_place`] is not worth running: it could only round.
    #[must_use]
    pub fn changes_without_place(&self) -> bool {
        self.steps.iter().any(|(step, node)| match &step.join {
            // A Parallel of a value with itself, a Splitter and a Combiner give the value back; a Layer can change it.
            Some(join) => {
                join.kind == JoinKind::Layer
                    && !self.joins.get(&step.node).is_some_and(|p| p.bypass)
            }
            None => {
                !self.films.contains_key(&step.node)
                    && !self.relights.contains_key(&step.node)
                    && !node.masks().blends(step.key.is_some())
                    && !node.skips()
            }
        })
    }

    /// The plan's result for a value that has no place in the photo, from its linear AWG4 value `c7` at the plan's Input (after
    /// C7). Which nodes run is the module's rule. The look and the display are not part of it.
    #[must_use]
    pub fn apply_without_place(&self, c7: Vec3) -> LogC4 {
        let c8 = LinearAwg4(c7).to_logc4();
        let mut state = PlanState::new(c8, c7, self.buffers);
        for (step, node) in &self.steps {
            if let Some(join) = &step.join {
                let outs = self.run_join(
                    step.node,
                    join,
                    (c8, c7),
                    (&state.registers, &state.slots, state.buffers.as_slice()),
                );
                match outs {
                    JoinOut::Picture(v) => state.put(step.picture_out, v),
                    JoinOut::Channels(channels) => {
                        for (o, v) in join.channels.iter().zip(channels) {
                            state.put(*o, v);
                        }
                    }
                }
                continue;
            }
            let (v_in, linear) = match step.picture {
                PictureRef::Input => (c8, Some(c7)),
                PictureRef::Register(r) => (LogC4(state.registers[usize::from(r)]), None),
                PictureRef::Buffer(b) => (LogC4(state.buffers[usize::from(b)]), None),
            };
            let needs_a_place = self.films.contains_key(&step.node)
                || self.relights.contains_key(&step.node)
                || node.masks().blends(step.key.is_some());
            let (out, m) = if needs_a_place {
                (v_in, 0.0)
            } else {
                (node.apply(v_in, linear, None), 1.0)
            };
            state.put(step.picture_out, out.0);
            state.put(step.graded_out, out.0);
            if let Some(o) = step.key_out {
                if let Some(s) = o.slot {
                    state.slots[usize::from(s)] = m;
                }
                if let Some(b) = o.buffer {
                    state.buffers[usize::from(b)] = [m; 3];
                }
            }
        }
        self.plan_result(&state)
    }
}
