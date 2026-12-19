//! The bound of G1 for a file with a `LinearizationTable` (`docs/38` sections 15 and 33).
//!
//! rawler adds noise to the output of the table (a dither), where LibRaw, the DNG specification and our reader do a
//! plain lookup. So against rawler a sample is not asked to be equal. **The gate** (the owner, 2026-12-19:
//! "Recommended option"): rawler's value lies between the table's entry before our stored value's entry and the entry
//! after it, both included ([`Standing::Above`] and [`Standing::Below`]). The one-sided wording of 2026-12-17 (our
//! entry to the next one) failed about half of the samples of a table file, because rawler's window is centred on the
//! entry; [`judge`] tells the two sides apart so the example still prints that count for information. A dithered 65535
//! that wrapped round to a small value ([`Standing::Wrapped`]) is rawler's 16-bit overflow, counted and reported apart.
//! The tighter windows ([`midpoint_windows`], [`half_step_windows`]) are measurements, not gates.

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

/// The midpoint window of each value of the table: the real interval `[(t[s-1] + t[s]) / 2, (t[s] + t[s+1]) / 2]`
/// for the stored code `s` whose entry is the value, as integers: the lower end rounded **up** and the upper end
/// rounded **down** (the integers inside the real interval, `tolerance` 0). A missing neighbour at either end of the
/// table is the entry itself (or, with `extend_last`, for the last entry only, one step above it: the entry plus the
/// step below it, so the window reaches half a step above). A value that occurs at several codes (a flat table) takes the widest window of them.
#[must_use]
pub fn midpoint_windows(table: &[u16], extend_last: bool) -> HashMap<u16, (i32, i32)> {
    let mut out: HashMap<u16, (i32, i32)> = HashMap::new();
    for (i, &v) in table.iter().enumerate() {
        let before = i32::from(if i > 0 { table[i - 1] } else { v });
        let v_i = i32::from(v);
        let after = match table.get(i + 1) {
            Some(next) => i32::from(*next),
            // the last entry: itself, or (extended) one step above, the step being the one below
            None if extend_last => (2 * v_i - before).min(65_535),
            None => v_i,
        };
        let v32 = i32::from(v);
        let low = (before + v32 + 1).div_euclid(2); // ceil((before + v) / 2)
        let high = (v32 + after).div_euclid(2); // floor((v + after) / 2)
        let window = out.entry(v).or_insert((low, high));
        window.0 = window.0.min(low);
        window.1 = window.1.max(high);
    }
    out
}

/// Whether rawler's `theirs` lies inside the midpoint window of our value `ours`, widened by `tolerance` codes on each
/// side. A dithered 65535 that wrapped to a small value is [`Midpoint::Wrapped`], as in [`judge`].
#[must_use]
pub fn midpoint(
    ours: u16,
    theirs: u16,
    windows: &HashMap<u16, (i32, i32)>,
    widest: u32,
    tolerance: i32,
) -> Midpoint {
    let (low, high) = windows
        .get(&ours)
        .copied()
        .unwrap_or((i32::from(ours), i32::from(ours)));
    let t = i32::from(theirs);
    if (low - tolerance..=high + tolerance).contains(&t) {
        Midpoint::Inside
    } else if ours == u16::MAX && u32::from(theirs) <= widest {
        Midpoint::Wrapped
    } else {
        Midpoint::Outside
    }
}

/// The symmetric half-step window of each value: `[v - h, v + h]`, `h` the step to the next entry halved and rounded up
/// (the last entry takes the step below it). A value at several codes takes the widest. This is the window the
/// Sigma tables showed (rawler's spread follows the step above the entry, not each side's midpoint).
#[must_use]
pub fn half_step_windows(table: &[u16]) -> HashMap<u16, (i32, i32)> {
    let mut out: HashMap<u16, (i32, i32)> = HashMap::new();
    for (i, &v) in table.iter().enumerate() {
        let v32 = i32::from(v);
        let step = match table.get(i + 1) {
            Some(next) => i32::from(*next) - v32,
            None if i > 0 => v32 - i32::from(table[i - 1]),
            None => 0,
        };
        let h = (step.max(0) + 1) / 2;
        let window = out.entry(v).or_insert((v32 - h, v32 + h));
        window.0 = window.0.min(v32 - h);
        window.1 = window.1.max(v32 + h);
    }
    out
}

/// How many codes `theirs` lies outside the midpoint window of `ours` (0 inside): the smallest tolerance that takes it
/// in. A wrapped sample is 0.
#[must_use]
pub fn excess(ours: u16, theirs: u16, windows: &HashMap<u16, (i32, i32)>, widest: u32) -> i32 {
    let (low, high) = windows
        .get(&ours)
        .copied()
        .unwrap_or((i32::from(ours), i32::from(ours)));
    let t = i32::from(theirs);
    if ours == u16::MAX && u32::from(theirs) <= widest {
        0
    } else {
        (low - t).max(t - high).max(0)
    }
}

/// How a rawler sample stands against the midpoint window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Midpoint {
    /// Inside the window (with the tolerance).
    Inside,
    /// rawler's 16-bit overflow of a dithered 65535, counted apart.
    Wrapped,
    /// Outside the window.
    Outside,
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

    #[test]
    fn the_midpoint_window_rounds_inwards_and_uses_the_entry_at_the_ends() {
        let table = [0u16, 10, 31, 100];
        let w = midpoint_windows(&table, false);
        let widest = widest_step(&table);
        // 10: from (0 + 10) / 2 = 5 to (10 + 31) / 2 = 20.5, which floors to 20.
        assert_eq!(w[&10], (5, 20));
        // 31: (10 + 31) / 2 = 20.5 rounds up to 21; (31 + 100) / 2 = 65.5 rounds down to 65.
        assert_eq!(w[&31], (21, 65));
        // the ends: the missing neighbour is the entry itself
        assert_eq!(w[&0], (0, 5));
        assert_eq!(w[&100], (66, 100));
        // extended: the last entry's neighbour is 100 + (100 - 31) = 169, so its window reaches 134
        assert_eq!(midpoint_windows(&table, true)[&100], (66, 134));
        assert_eq!(midpoint(31, 21, &w, widest, 0), Midpoint::Inside);
        assert_eq!(midpoint(31, 20, &w, widest, 0), Midpoint::Outside);
        assert_eq!(midpoint(31, 20, &w, widest, 1), Midpoint::Inside);
        assert_eq!(midpoint(31, 66, &w, widest, 0), Midpoint::Outside);
        assert_eq!(midpoint(100, 101, &w, widest, 0), Midpoint::Outside);
        assert_eq!(midpoint(100, 101, &w, widest, 1), Midpoint::Inside);
        let top = [0u16, 1000, 65535];
        let wt = midpoint_windows(&top, false);
        assert_eq!(
            midpoint(65535, 7, &wt, widest_step(&top), 0),
            Midpoint::Wrapped
        );
    }
}
