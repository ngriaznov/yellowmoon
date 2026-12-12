//! The rules of a Fill's crop that need no model (task OR-12; `docs/37` section 3.6 steps 1 to 3 and section 15).
//!
//! A Fill gives Big-LaMa a square crop of the photo round the hole. This module holds the constants of that choice and the one
//! decision that looks at several pieces at once, so that `REMOVAL_RULES_VERSION` covers them and a test can pin them without
//! the weights:
//!
//! * [`CROP_MARGIN`]: the crop is the box of `H_d` grown by its own size on each side (the window itself is
//!   `ym_ml::inpaint::crop::crop_window`, which `ym-core` calls; this crate stays free of `ym-ml`);
//! * [`grid_px`]: the network's grid for a crop of a given side, 1024 when `sigma_512 = side / 512` is
//!   [`LARGE_GRID_SIGMA`] or more, else 512;
//! * [`share_groups`]: which pieces of one removal share a crop (their crops overlap by more than [`SHARE_OVERLAP`] of the larger).
//!
//! Everything is a function of its inputs in a fixed order, with no random part.

/// The crop is the box grown by this many times its own size on each side (`docs/37` section 3.6 step 1).
pub const CROP_MARGIN: f64 = 1.0;

/// The network's grid for a small crop.
pub const GRID_SMALL_PX: usize = 512;

/// The network's grid for a large crop.
pub const GRID_LARGE_PX: usize = 1024;

/// The crop factor `sigma_512` (the side over 512) from which the network takes the large grid (`docs/37` section 3.6 step 1,
/// OR-02b's extension).
pub const LARGE_GRID_SIGMA: f64 = 5.0;

/// Two crops are shared when they overlap by more than this fraction of the larger one's area.
pub const SHARE_OVERLAP: f64 = 0.5;

/// A square crop of the photo, in photo pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Crop {
    /// Left edge.
    pub x0: usize,
    /// Top edge.
    pub y0: usize,
    /// Width and height.
    pub side: usize,
}

impl Crop {
    /// The overlap of two crops in pixels.
    #[must_use]
    pub fn overlap_px(&self, other: &Self) -> u64 {
        let w = (self.x0 + self.side)
            .min(other.x0 + other.side)
            .saturating_sub(self.x0.max(other.x0));
        let h = (self.y0 + self.side)
            .min(other.y0 + other.side)
            .saturating_sub(self.y0.max(other.y0));
        w as u64 * h as u64
    }
}

/// The side of the network's grid for a crop of `side` photo pixels: [`GRID_LARGE_PX`] when `side / 512` is at least
/// [`LARGE_GRID_SIGMA`], else [`GRID_SMALL_PX`].
#[must_use]
pub fn grid_px(side: usize) -> usize {
    // Integers: side / 512 >= 5 is side >= 2560.
    if side as f64 >= LARGE_GRID_SIGMA * GRID_SMALL_PX as f64 {
        GRID_LARGE_PX
    } else {
        GRID_SMALL_PX
    }
}

/// Which pieces share a crop: for each crop, the index of the first crop of its group. Two crops are linked when they overlap by
/// more than [`SHARE_OVERLAP`] of the larger one's area; a group is a chain of linked crops (the transitive closure), and its first
/// member is the lowest index. The result depends on the set of crops and their order of index, which is the order of the pieces
/// (reading order of their first pixel), so it does not depend on the order of the removals.
#[must_use]
pub fn share_groups(crops: &[Crop]) -> Vec<usize> {
    let mut leader: Vec<usize> = (0..crops.len()).collect();
    fn find(leader: &mut [usize], mut i: usize) -> usize {
        while leader[i] != i {
            leader[i] = leader[leader[i]];
            i = leader[i];
        }
        i
    }
    for i in 0..crops.len() {
        for j in (i + 1)..crops.len() {
            let larger = crops[i].side.max(crops[j].side) as u64;
            // overlap > SHARE_OVERLAP * larger^2, as integers for the 1/2 of the constant.
            let linked =
                crops[i].overlap_px(&crops[j]) as f64 > SHARE_OVERLAP * (larger * larger) as f64;
            if linked {
                let (a, b) = (find(&mut leader, i), find(&mut leader, j));
                // The lower index leads: the group's first member is its lowest index.
                leader[a.max(b)] = a.min(b);
            }
        }
    }
    (0..crops.len()).map(|i| find(&mut leader, i)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crop(x0: usize, y0: usize, side: usize) -> Crop {
        Crop { x0, y0, side }
    }

    #[test]
    fn the_grid_follows_the_crop_factor() {
        assert_eq!(grid_px(100), 512);
        assert_eq!(grid_px(2559), 512);
        assert_eq!(grid_px(2560), 1024);
        assert_eq!(grid_px(6000), 1024);
    }

    #[test]
    fn crops_that_overlap_by_more_than_half_share() {
        // Side 1000 each: a shift of 400 overlaps 600 x 1000 = 0.6 of the area.
        let g = share_groups(&[crop(0, 0, 1000), crop(400, 0, 1000)]);
        assert_eq!(g, vec![0, 0]);
        // A shift of 600 overlaps 0.4.
        let g = share_groups(&[crop(0, 0, 1000), crop(600, 0, 1000)]);
        assert_eq!(g, vec![0, 1]);
        // Exactly half does not share ("more than half").
        let g = share_groups(&[crop(0, 0, 1000), crop(500, 0, 1000)]);
        assert_eq!(g, vec![0, 1]);
    }

    #[test]
    fn a_small_crop_inside_a_large_one_does_not_share() {
        // The small crop is 1/16 of the large: its overlap is far under half of the larger.
        let g = share_groups(&[crop(0, 0, 4000), crop(1000, 1000, 1000)]);
        assert_eq!(g, vec![0, 1]);
    }

    #[test]
    fn a_chain_is_one_group_and_its_leader_is_the_lowest_index() {
        let crops = [
            crop(0, 0, 1000),
            crop(400, 0, 1000),
            crop(800, 0, 1000),
            crop(5000, 0, 1000),
        ];
        assert_eq!(share_groups(&crops), vec![0, 0, 0, 3]);
        // The same crops in another order: the group is the same set.
        let swapped = [crops[2], crops[0], crops[3], crops[1]];
        assert_eq!(share_groups(&swapped), vec![0, 0, 2, 0]);
    }
}
