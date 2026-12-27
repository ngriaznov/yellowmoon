//! Fill: Big-LaMa's content for a hole (task OR-12; `docs/37-object-removal.md` section 3.6).
//!
//! [`FillSource`] is the [`FieldSource`] of a Fill. For a piece of the hole it
//!
//! 1. finds the **crop**: the box of the piece's `H_d` grown by its own size on each side, clipped to the photo and squared
//!    (`ym_ml::inpaint::crop::crop_window`); pieces of the same removal whose crops overlap by more than half share one crop, made
//!    from the union of their boxes ([`ym_removal::fill::share_groups`]);
//! 2. reads the crop's area of the Input's picture **once**, applies the display encoding `E` at full resolution and area-resamples it
//!    to the network's grid, 1024 x 1024 when `sigma_512 = side / 512` is 5 or more and 512 x 512 otherwise
//!    ([`ym_removal::fill::grid_px`]). The hole on the grid is the removal's pieces in the crop and the forbidden set (the holes of
//!    other removals, which will be taken out too), any coverage counting as hole;
//! 3. runs Big-LaMa (`ym_ml::inpaint`) and turns its output back into the Input's LogC4 codes with `E^-1`. That is the content `F`,
//!    a [`ContentGrid`] over the whole crop: it holds the network's picture of the known pixels too, so the tone correction of
//!    section 4.2 can compare it with the node's input at the rim.
//!
//! There is no texture band from the photo in this version (`docs/37` section 3.6 step 4): a Fill's field is
//! `PieceField::Fill { content, offsets: None }`, and the grain of section 4.3 is the apply's.
//!
//! The network runs on a rayon pool of its own (all the cores but one, as the other models do); the bits do not depend on the number
//! of threads (`ym_ml::inpaint`). A copy of Yellowmoon without the weights makes the removal "Can't be made" with
//! [`NO_FILL_MODEL_SENTENCE`], as one without SAM 2.1's or MoGe-2's weights does.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use rayon::prelude::*;
use ym_color::mask_raster::Area;
use ym_color::removal::{ContentGrid, RemovalMask, Window};
use ym_ml::inpaint::crop::{crop_window, resample_mask, resample_square};
use ym_ml::inpaint::encode::{decode_image, encode_pixel};
use ym_ml::inpaint::{InpaintNet, WEIGHTS_FILE};
use ym_ml::model::MlError;
use ym_removal::analysis::{FieldError, FieldSource, PieceField, PieceRequest};
use ym_removal::fill::{
    CROP_MARGIN, Crop, GRID_LARGE_PX, GRID_SMALL_PX, LARGE_GRID_SIGMA, SHARE_OVERLAP, grid_px,
    share_groups,
};
use ym_removal::holes::Resolved;

use crate::pipeline::resident::{ModelSlot, SlotError, Unload, Unloadable};
use crate::settings::NO_FILL_MODEL_SENTENCE;

/// How many group results the source keeps for the pieces that come after their group's first (a crop of 1024 is 12.6 MB of `f32`).
const MEMO_LEN: usize = 4;

/// What the Fill's second and later pieces of a group take from the first: the content of the group's crop.
type Memo = Mutex<VecDeque<(u64, usize, Arc<ContentGrid>)>>;

/// The Fill method: Big-LaMa's weights, where they are and how they are kept.
pub struct FillSource {
    /// The model folder (`<data_root>/models/inpaint/`), or none for a copy that has no weights.
    dir: Option<PathBuf>,
    slot: ModelSlot<InpaintNet>,
    /// Names the weights in the analysis key: their SHA-256 and the constants of the crop rules.
    id: String,
    /// The threads of the network's pool: none is all the cores but one.
    threads: Option<usize>,
    pool: OnceLock<Option<rayon::ThreadPool>>,
    memo: Memo,
    runs: AtomicU64,
}

impl std::fmt::Debug for FillSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FillSource")
            .field("id", &self.id)
            .field("available", &self.available())
            .finish_non_exhaustive()
    }
}

impl Unloadable for FillSource {
    fn name(&self) -> &'static str {
        "Fill"
    }
    fn sweep(&self) -> Unload {
        self.slot.sweep()
    }
    fn trim(&self) -> Unload {
        self.slot.trim()
    }
    fn loaded(&self) -> bool {
        self.slot.loaded()
    }
}

/// The text of the crop rules in the analysis key: a change of any constant makes the fields again, with no number to remember.
fn rules_text() -> String {
    format!("m{CROP_MARGIN}-g{GRID_SMALL_PX}/{GRID_LARGE_PX}@{LARGE_GRID_SIGMA}-s{SHARE_OVERLAP}")
}

/// The SHA-256 `dir/SHA256SUMS` lists for the weights file.
fn listed_sha256(dir: &Path) -> Option<String> {
    std::fs::read_to_string(dir.join("SHA256SUMS"))
        .ok()?
        .lines()
        .filter_map(|l| l.split_once("  "))
        .find(|(_, name)| name.trim() == WEIGHTS_FILE)
        .map(|(hash, _)| hash.trim().to_owned())
}

impl FillSource {
    fn make_source(
        dir: Option<PathBuf>,
        slot: ModelSlot<InpaintNet>,
        weights: &str,
        threads: Option<usize>,
    ) -> Arc<Self> {
        Arc::new(Self {
            dir,
            slot,
            id: format!("fill:{weights}:{}", rules_text()),
            threads,
            pool: OnceLock::new(),
            memo: Mutex::new(VecDeque::new()),
            runs: AtomicU64::new(0),
        })
    }

    /// The model of a data folder (`<data_root>/models/inpaint/`), when its weights file and a `SHA256SUMS` that lists it are there.
    /// Nothing is read beyond the sums: the weights load, and are checked against their checksum and their header, on first use, and
    /// a file that fails takes the model away ([`FillSource::available`]).
    #[must_use]
    pub fn probe(data_root: &Path) -> Option<Arc<Self>> {
        Self::probe_threads(data_root, None)
    }

    /// [`FillSource::probe`] with the number of the network's threads given (tests: the same bits on 1, 2 and 8).
    #[must_use]
    pub fn probe_threads(data_root: &Path, threads: Option<usize>) -> Option<Arc<Self>> {
        let dir = data_root.join("models").join("inpaint");
        if !dir.join(WEIGHTS_FILE).is_file() {
            return None;
        }
        let sha = listed_sha256(&dir)?;
        Some(Self::make_source(
            Some(dir),
            ModelSlot::lazy(),
            &sha,
            threads,
        ))
    }

    /// The source of a copy of Yellowmoon with no weights: every Fill is "Can't be made" with [`NO_FILL_MODEL_SENTENCE`].
    #[must_use]
    pub fn missing() -> Arc<Self> {
        Self::make_source(None, ModelSlot::lazy(), "none", None)
    }

    /// The model of a data folder, or the source that has none ([`FillSource::missing`]).
    #[must_use]
    pub fn open(data_root: &Path) -> Arc<Self> {
        Self::probe(data_root).unwrap_or_else(Self::missing)
    }

    /// A source on a network that is loaded already (tests): it never unloads. `threads` is the network's pool, or all the cores but
    /// one.
    #[must_use]
    pub fn from_net(net: Arc<InpaintNet>, threads: Option<usize>) -> Arc<Self> {
        let sha = net.sha256().to_owned();
        Self::make_source(None, ModelSlot::pinned(net), &sha, threads)
    }

    /// Whether Fill can be offered: the weights are there and have not been found damaged.
    #[must_use]
    pub fn available(&self) -> bool {
        (self.dir.is_some() || self.slot.loaded()) && !self.slot.damaged()
    }

    /// How many times the network has run since the source was made (a test's count: pieces that share a crop run it once).
    #[must_use]
    pub fn runs(&self) -> u64 {
        self.runs.load(Ordering::SeqCst)
    }

    /// How many times the weights have been read since the source was made.
    #[must_use]
    pub fn loads(&self) -> u64 {
        self.slot.loads()
    }

    /// The network, loading the weights when they are not in memory. The caller keeps the `Arc` while it runs the network, which is
    /// what keeps the weights from being unloaded under it.
    fn network(&self) -> Result<Arc<InpaintNet>, FieldError> {
        let missing = || FieldError::Failed(NO_FILL_MODEL_SENTENCE.to_owned());
        let loaded = self.slot.get(|| {
            let started = std::time::Instant::now();
            let net = match &self.dir {
                Some(dir) => InpaintNet::load(dir),
                None => Err(MlError::Weights("no folder".to_owned())),
            }?;
            tracing::debug!(
                ms = started.elapsed().as_secs_f64() * 1000.0,
                "the Fill model loaded"
            );
            Ok::<_, MlError>(net)
        });
        match loaded {
            Ok(net) => Ok(net),
            Err(SlotError::Damaged) => Err(missing()),
            Err(SlotError::Load(e)) => {
                tracing::error!(error = %e, "the Fill model could not be loaded");
                Err(missing())
            }
        }
    }

    /// Runs `f` on the threads this source keeps for the network (the bits do not depend on their number).
    fn on_threads<T: Send>(&self, f: impl FnOnce() -> T + Send) -> T {
        let pool = self.pool.get_or_init(|| {
            let n = self.threads.unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map_or(1, usize::from)
                    .saturating_sub(1)
            });
            rayon::ThreadPoolBuilder::new()
                .num_threads(n.max(1))
                .thread_name(|i| format!("yellowmoon-fill-{i}"))
                .build()
                .ok()
        });
        match pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }

    fn lock_memo(&self) -> std::sync::MutexGuard<'_, VecDeque<(u64, usize, Arc<ContentGrid>)>> {
        self.memo.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn recall(&self, pass: u64, leader: usize) -> Option<Arc<ContentGrid>> {
        self.lock_memo()
            .iter()
            .find(|(p, l, _)| *p == pass && *l == leader)
            .map(|(_, _, c)| Arc::clone(c))
    }

    fn remember(&self, pass: u64, leader: usize, content: Arc<ContentGrid>) {
        let mut memo = self.lock_memo();
        memo.push_back((pass, leader, content));
        while memo.len() > MEMO_LEN {
            memo.pop_front();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The plan of one piece: its crop, its grid, who shares it
// ---------------------------------------------------------------------------------------------

/// What a piece's crop is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The crop in photo pixels (the group's, when the piece shares one).
    pub crop: Crop,
    /// The network's grid.
    pub grid: usize,
    /// The first piece of the group: the one that runs the network.
    pub leader: usize,
    /// How many pieces share the crop (1 for a piece on its own).
    pub members: usize,
}

/// The box `[x0, y0, x1, y1]` (exclusive end) of a piece's filled area `H_d`, or none for a mask with no filled pixel.
fn filled_box(mask: &RemovalMask) -> Option<[usize; 4]> {
    let w = mask.window;
    let mut b: Option<[i64; 4]> = None;
    for y in w.y..w.y1() {
        for x in w.x..w.x1() {
            if mask.in_filled(x, y) {
                let b = b.get_or_insert([x, y, x + 1, y + 1]);
                b[0] = b[0].min(x);
                b[1] = b[1].min(y);
                b[2] = b[2].max(x + 1);
                b[3] = b[3].max(y + 1);
            }
        }
    }
    b.map(|b| b.map(|v| v.max(0) as usize))
}

/// The crop, the grid and the group of piece `me` among the removal's pieces `masks`, in a photo of `width` x `height`.
///
/// # Errors
/// [`FieldError::Failed`] for a piece with no filled pixel or a box the crop rule refuses.
pub(crate) fn plan(
    masks: &[RemovalMask],
    me: usize,
    width: usize,
    height: usize,
) -> Result<Plan, FieldError> {
    let boxes: Vec<Option<[usize; 4]>> = masks.iter().map(filled_box).collect();
    let crop_of = |b: [usize; 4]| -> Result<Crop, FieldError> {
        let w = crop_window(width, height, b).map_err(|e| FieldError::Failed(e.to_string()))?;
        Ok(Crop {
            x0: w.x0,
            y0: w.y0,
            side: w.side,
        })
    };
    // The pieces with a box, in the order of the pieces; `at` maps a piece to its place among them.
    let live: Vec<usize> = (0..masks.len()).filter(|&i| boxes[i].is_some()).collect();
    let at = live
        .iter()
        .position(|&i| i == me)
        .ok_or_else(|| FieldError::Failed("The piece has nothing to fill.".to_owned()))?;
    let mut crops = Vec::with_capacity(live.len());
    for &i in &live {
        if let Some(b) = boxes[i] {
            crops.push(crop_of(b)?);
        }
    }
    let groups = share_groups(&crops);
    let leader_at = groups[at];
    // The group's crop: the window of the union of its members' boxes (one member: its own).
    let mut union: Option<[usize; 4]> = None;
    for (k, &g) in groups.iter().enumerate() {
        if g == leader_at
            && let Some(b) = boxes[live[k]]
        {
            let u = union.get_or_insert(b);
            u[0] = u[0].min(b[0]);
            u[1] = u[1].min(b[1]);
            u[2] = u[2].max(b[2]);
            u[3] = u[3].max(b[3]);
        }
    }
    let crop =
        crop_of(union.ok_or_else(|| FieldError::Failed("The piece has no box.".to_owned()))?)?;
    Ok(Plan {
        crop,
        grid: grid_px(crop.side),
        leader: live[leader_at],
        members: groups.iter().filter(|&&g| g == leader_at).count(),
    })
}

/// The hole over the crop at the photo's resolution, `side` x `side` flags: the filled area of every piece of the removal, and the
/// forbidden set (the filled areas of the holes of other removals, which will be taken out too and must not be context).
fn crop_hole(
    masks: &[RemovalMask],
    forbidden: &ym_removal::analysis::ForbiddenSet,
    crop: Crop,
) -> Vec<bool> {
    let side = crop.side;
    let (x0, y0) = (crop.x0 as i64, crop.y0 as i64);
    let mut hole = vec![false; side * side];
    for m in masks {
        let w = m.window;
        for y in w.y.max(y0)..w.y1().min(y0 + side as i64) {
            for x in w.x.max(x0)..w.x1().min(x0 + side as i64) {
                if m.in_filled(x, y) {
                    hole[(y - y0) as usize * side + (x - x0) as usize] = true;
                }
            }
        }
    }
    if !forbidden.is_empty() {
        hole.par_chunks_mut(side)
            .enumerate()
            .for_each(|(row, line)| {
                for (col, h) in line.iter_mut().enumerate() {
                    if !*h && forbidden.contains(x0 + col as i64, y0 + row as i64) {
                        *h = true;
                    }
                }
            });
    }
    hole
}

fn failed(e: &MlError) -> FieldError {
    match e {
        MlError::Cancelled => FieldError::Cancelled,
        other => {
            tracing::error!(error = %other, "the fill model failed");
            FieldError::Failed(
                "The fill could not be made. Try again, or mark a smaller area.".to_owned(),
            )
        }
    }
}

impl FillSource {
    /// The content of a crop: the picture read once, encoded, resampled, run through the network and decoded (`docs/37` section 3.6
    /// steps 1 to 3).
    fn content(
        &self,
        req: &PieceRequest<'_>,
        masks: &[RemovalMask],
        plan: &Plan,
    ) -> Result<ContentGrid, FieldError> {
        let stop = || -> Result<(), FieldError> {
            if (req.cancelled)() {
                Err(FieldError::Cancelled)
            } else {
                Ok(())
            }
        };
        let net = self.network()?;
        stop()?;
        let (crop, n) = (plan.crop, plan.grid);
        let area = Area {
            x: crop.x0 as i64,
            y: crop.y0 as i64,
            w: crop.side,
            h: crop.side,
        };
        // The hole first (it needs no picture), then the one read of the crop's area.
        let hole = crop_hole(masks, req.forbidden, crop);
        stop()?;
        let started = std::time::Instant::now();
        let picture = req.picture.window(area)?;
        stop()?;
        if picture.window != Window::new(area.x, area.y, area.w, area.h) {
            return Err(FieldError::Failed(
                "The picture could not be read where the fill needs it.".to_owned(),
            ));
        }
        let read_s = started.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let content = self.on_threads(|| -> Result<ContentGrid, FieldError> {
            // `E` at the photo's resolution, in `f32` with no rounding to 8 bits, then the area average (as the bench did).
            let mut encoded = vec![0.0f32; crop.side * crop.side * 3];
            encoded
                .par_chunks_mut(3 * 4096)
                .zip(picture.data().par_chunks(4096))
                .for_each(|(dst, src)| {
                    for (d, s) in dst.chunks_exact_mut(3).zip(src) {
                        let code = s.map(|v| if v.is_finite() { v } else { 0.0 });
                        for (d, e) in d.iter_mut().zip(encode_pixel(code)) {
                            *d = e as f32;
                        }
                    }
                });
            drop(picture);
            let grid_picture =
                resample_square(&encoded, crop.side, 3, n).map_err(|e| failed(&e))?;
            drop(encoded);
            let grid_hole = resample_mask(&hole, crop.side, n).map_err(|e| failed(&e))?;
            drop(hole);
            stop()?;
            self.runs.fetch_add(1, Ordering::SeqCst);
            let c = net
                .infer(&grid_picture, &grid_hole, n, &|| (req.cancelled)())
                .map_err(|e| failed(&e))?;
            stop()?;
            let mut codes = decode_image(&c);
            // TRIAL F8 (never merged): the content carried through the Input's exposure exactly, as a gain on linear light,
            // before the rim mismatch is measured. The exposure is given by hand, the same as the render's.
            if let Some(ev) = std::env::var("YM_TRIAL_F8_EV")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
            {
                for v in &mut codes {
                    *v = ym_color::logc::logc4_encode(
                        ym_color::logc::logc4_decode(f64::from(*v)) * ev.exp2(),
                    ) as f32;
                }
            }
            // The apply puts the centre of pixel `(x, y)` at `(x, y)` (`ym_color::removal::double`), so the corner of the crop's first
            // pixel is half a pixel up and left of `(x0, y0)`.
            ContentGrid::new(
                [crop.x0 as f64 - 0.5, crop.y0 as f64 - 0.5],
                [crop.side as f64, crop.side as f64],
                n,
                n,
                codes,
            )
            .map_err(FieldError::from)
        })?;
        tracing::debug!(
            side = crop.side,
            grid = n,
            read_s,
            net_s = t.elapsed().as_secs_f64(),
            "a fill's content was made"
        );
        Ok(content)
    }
}

impl FieldSource for FillSource {
    fn id(&self) -> String {
        self.id.clone()
    }

    fn builds(&self, resolved: Resolved) -> bool {
        resolved == Resolved::Fill
    }

    fn make(&self, req: &PieceRequest<'_>) -> Result<PieceField, FieldError> {
        if req.resolved != Resolved::Fill {
            return Err(FieldError::NotBuilt(req.resolved));
        }
        if (req.cancelled)() {
            return Err(FieldError::Cancelled);
        }
        // The removal's pieces, by their index; a request made with no list (a test double of the caller) has its own mask only.
        let (masks, me) = if req.masks.get(req.piece.index).is_some() {
            (req.masks, req.piece.index)
        } else {
            (std::slice::from_ref(req.mask), 0)
        };
        let plan = plan(masks, me, req.frame.w, req.frame.h)?;
        let shared = plan.leader != me;
        if shared && let Some(content) = self.recall(req.pass, plan.leader) {
            return Ok(PieceField::Fill {
                content: content.as_ref().clone(),
                offsets: None,
            });
        }
        // The first piece of its group, or one whose group's result is gone: run the network on the group's crop.
        let content = self.content(req, masks, &plan)?;
        // Only a piece that leads a group of more than one keeps its result for the others.
        if plan.leader == me && plan.members > 1 {
            self.remember(req.pass, me, Arc::new(content.clone()));
        }
        Ok(PieceField::Fill {
            content,
            offsets: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use ym_color::removal::double::disc_mask;
    use ym_ml::inpaint::crop::crop_window;
    use ym_removal::analysis::ForbiddenSet;

    use super::*;

    fn disc(photo: (usize, usize), centre: [f64; 2], radius: f64) -> RemovalMask {
        let reach = radius.ceil() as i64 + 6;
        let x0 = (centre[0] as i64 - reach).max(0);
        let y0 = (centre[1] as i64 - reach).max(0);
        let x1 = (centre[0] as i64 + reach).min(photo.0 as i64);
        let y1 = (centre[1] as i64 + reach).min(photo.1 as i64);
        let w = Window::new(x0, y0, (x1 - x0) as usize, (y1 - y0) as usize);
        disc_mask(w, centre, radius, 4.0).expect("a mask")
    }

    #[test]
    fn a_piece_alone_has_the_crop_of_its_box() {
        let photo = (1600, 1200);
        let masks = [disc(photo, [800.0, 600.0], 100.0)];
        let p = plan(&masks, 0, photo.0, photo.1).expect("a plan");
        let b = filled_box(&masks[0]).expect("a box");
        let want = crop_window(photo.0, photo.1, b).expect("a window");
        assert_eq!(
            (p.crop.x0, p.crop.y0, p.crop.side),
            (want.x0, want.y0, want.side)
        );
        assert_eq!((p.leader, p.members, p.grid), (0, 1, 512));
        // The box is H_d's: radius 104 about (800, 600), 209 px across.
        assert_eq!(b, [696, 496, 905, 705]);
        assert_eq!(p.crop.side, 3 * 209);
    }

    #[test]
    fn the_grid_is_1024_from_a_crop_of_2560_px() {
        let photo = (4000, 3000);
        let big = [disc(photo, [2000.0, 1500.0], 430.0)];
        let p = plan(&big, 0, photo.0, photo.1).expect("a plan");
        assert_eq!((p.crop.side, p.grid), (3 * 869, 1024));
        let smaller = [disc(photo, [2000.0, 1500.0], 420.0)];
        let p = plan(&smaller, 0, photo.0, photo.1).expect("a plan");
        assert_eq!((p.crop.side, p.grid), (3 * 849, 512));
    }

    #[test]
    fn near_pieces_share_one_crop_made_from_the_union_of_their_boxes() {
        let photo = (1600, 1200);
        let masks = [
            disc(photo, [700.0, 600.0], 60.0),
            disc(photo, [840.0, 600.0], 60.0),
        ];
        let a = plan(&masks, 0, photo.0, photo.1).expect("a plan");
        let b = plan(&masks, 1, photo.0, photo.1).expect("a plan");
        assert_eq!(a, b);
        assert_eq!((a.leader, a.members), (0, 2));
        // The union box runs from 636 to 904 across (268 px) and 536 to 664 down: the crop is three times the longer side.
        assert_eq!(a.crop.side, 3 * 269);
    }

    #[test]
    fn far_pieces_do_not_share() {
        let photo = (3000, 2000);
        let masks = [
            disc(photo, [400.0, 500.0], 60.0),
            disc(photo, [2400.0, 1500.0], 60.0),
        ];
        let a = plan(&masks, 0, photo.0, photo.1).expect("a plan");
        let b = plan(&masks, 1, photo.0, photo.1).expect("a plan");
        assert_eq!((a.leader, a.members), (0, 1));
        assert_eq!((b.leader, b.members), (1, 1));
        assert_ne!(a.crop, b.crop);
    }

    #[test]
    fn the_crops_hole_holds_every_piece_in_it_and_nothing_else() {
        let photo = (1600, 1200);
        let masks = [
            disc(photo, [700.0, 600.0], 60.0),
            disc(photo, [840.0, 600.0], 60.0),
            disc(photo, [100.0, 100.0], 30.0),
        ];
        let p = plan(&masks, 0, photo.0, photo.1).expect("a plan");
        let hole = crop_hole(&masks, &ForbiddenSet::new(), p.crop);
        let at = |x: usize, y: usize| hole[(y - p.crop.y0) * p.crop.side + (x - p.crop.x0)];
        assert!(at(700, 600) && at(840, 600), "both pieces are hole");
        assert!(at(700 + 63, 600), "the band is hole (H_d)");
        assert!(!at(770, 600), "between the pieces is context");
        assert_eq!(
            hole.iter().filter(|&&h| h).count(),
            masks[0].filled_px() + masks[1].filled_px(),
            "the piece outside the crop is not in it"
        );
    }

    #[test]
    fn a_piece_that_is_not_in_the_list_has_no_plan() {
        let photo = (800, 600);
        let masks = [disc(photo, [400.0, 300.0], 30.0)];
        assert!(plan(&masks, 3, photo.0, photo.1).is_err());
    }
}
