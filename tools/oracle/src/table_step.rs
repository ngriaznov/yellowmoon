//! The bound of G1 for a file with a `LinearizationTable` (`docs/38` sections 15 and 33).
//!
//! rawler adds noise to the output of the table (a dither), where LibRaw, the DNG specification and our reader do a
//! plain lookup. So against rawler a sample is not asked to be equal. The gate as the owner worded it (2026-12-17) asks
//! rawler's value to lie between the table's entry for our stored value and the next entry, both included
//! ([`Standing::Above`]). Measured, rawler's window is centred on the entry and reaches below it as well
//! ([`Standing::Below`]: between the entry before and ours), so about half of the samples of a table file fail the gate
//! as worded; [`judge`] says which side each sample is on and the example reports both counts.

use std::collections::HashMap;

/// The entries on either side of a value of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    /// The smallest entry that precedes the value anywhere in the table (the value itself when it is the first).
    pub below: u16,
    /// The largest entry that follows the value anywhere in the table (the value itself when it is the last).
    pub above: u16,
}

/// For each value the table holds, the step around it. The last entry has no next one; rawler dithers it upward by
/// about the step below it, so its `above` is the last entry plus that step (saturating at 65535). A value can occur at
/// several indices when the table is flat somewhere; the widest neighbours on either side are kept.
#[must_use]
pub fn steps(table: &[u16]) -> HashMap<u16, Step> {
    let mut out: HashMap<u16, Step> = HashMap::new();
    for (i, &v) in table.iter().enumerate() {
        let below = if i > 0 { table[i - 1] } else { v };
        let above = table.get(i + 1).copied().unwrap_or_else(|| {
            // the last entry: one step above it, the step being the one below
            v.saturating_add(v.saturating_sub(below))
        });
        let step = out.entry(v).or_insert(Step { below: v, above: v });
        step.below = step.below.min(below);
        step.above = step.above.max(above);
    }
    out
}

/// How a rawler sample stands against ours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standing {
    /// Equal to ours or between ours and the next entry: the gate as worded.
    Above,
    /// Between the entry before ours and ours (rawler's dither reaches below the entry): outside the gate as worded,
    /// inside the table's two neighbouring entries.
    Below,
    /// A dithered 65535 that wrapped round to a small value in rawler's 16-bit arithmetic: rawler's overflow, not a
    /// difference in reading.
    Wrapped,
    /// Outside the step on both sides: a real difference.
    Outside,
}

/// The widest step between two neighbouring entries of `table`.
#[must_use]
pub fn widest_step(table: &[u16]) -> u32 {
    table
        .windows(2)
        .map(|w| u32::from(w[0].abs_diff(w[1])))
        .max()
        .unwrap_or(0)
}

/// Judges rawler's `theirs` against our stored `ours`, a value of the table (`steps` from [`steps`], `widest` from
/// [`widest_step`]).
#[must_use]
pub fn judge(ours: u16, theirs: u16, steps: &HashMap<u16, Step>, widest: u32) -> Standing {
    let step = steps.get(&ours).copied().unwrap_or(Step {
        below: ours,
        above: ours,
    });
    if (ours..=step.above).contains(&theirs) {
        Standing::Above
    } else if (step.below..ours).contains(&theirs) {
        Standing::Below
    } else if ours == u16::MAX && u32::from(theirs) <= widest {
        Standing::Wrapped
    } else {
        Standing::Outside
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_may_move_up_to_the_next_entry_and_down_to_the_one_before() {
        let table = [0u16, 10, 30, 30, 100];
        let s = steps(&table);
        let widest = widest_step(&table);
        assert_eq!(widest, 70);
        assert_eq!(judge(10, 10, &s, widest), Standing::Above);
        assert_eq!(judge(10, 30, &s, widest), Standing::Above);
        assert_eq!(judge(10, 31, &s, widest), Standing::Outside);
        assert_eq!(judge(10, 5, &s, widest), Standing::Below);
        assert_eq!(judge(10, 0, &s, widest), Standing::Below);
        // 30 occurs twice; the second is followed by 100 and the first is preceded by 10: the widest neighbours.
        assert_eq!(judge(30, 100, &s, widest), Standing::Above);
        assert_eq!(judge(30, 101, &s, widest), Standing::Outside);
        assert_eq!(judge(30, 10, &s, widest), Standing::Below);
        assert_eq!(judge(30, 9, &s, widest), Standing::Outside);
    }

    #[test]
    fn the_ends_are_their_own_neighbour_and_a_wrapped_one_is_told_apart() {
        let table = [0u16, 1000, 65535];
        let s = steps(&table);
        let widest = widest_step(&table);
        assert_eq!(judge(65535, 65535, &s, widest), Standing::Above);
        // the last entry of a table that stops short of 65535 is dithered upward by about the step below it
        let short = [0u16, 100, 200, 300];
        let s2 = steps(&short);
        assert_eq!(judge(300, 400, &s2, widest_step(&short)), Standing::Above);
        assert_eq!(judge(300, 401, &s2, widest_step(&short)), Standing::Outside);
        assert_eq!(judge(65535, 64000, &s, widest), Standing::Below);
        assert_eq!(judge(65535, 3, &s, widest), Standing::Wrapped);
        assert_eq!(judge(65535, 1, &s, widest), Standing::Wrapped);
        assert_eq!(judge(0, 5, &s, widest), Standing::Above);
        assert_eq!(judge(0, 1001, &s, widest), Standing::Outside);
    }
}
