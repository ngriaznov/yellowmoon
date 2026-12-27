//! The raw group's pixels the removals' windows have been made from, kept so that no pixel is made twice (`docs/37` section 15, OR-F3).
//!
//! Neighbouring removals read windows that overlap for the most part, a new removal makes the worker analyse its neighbours again, and a
//! Brush with Refine edges reads its window twice. The raw chain (demosaic, denoise and so on) is by far the slowest part of a read.
//! A [`RawStore`] holds the rectangles of the chain's output (the photo frame, balanced camera RGB in `f32`, 12 bytes a pixel) and a
//! read makes only what none of them holds. **The pixels are those of a read without a store, bit for bit**: a rectangle of the chain's
//! output does not depend on the rectangle it was asked with (each stage reads its halo; the export's tiles rely on the same).
//! The colour of the window is applied on every read, so nothing here depends on the Input's colour.
//!
//! The photo's store is in memory only, counted in the ledger, and goes with the photo's other full-resolution intermediates: when the
//! person leaves the photo, on a memory warning, and when the raw group's numbers change.

use std::sync::{Arc, Mutex};

use ym_gpu::cpu::{Rect, RgbImage};

use super::lock;
use crate::scheduler::{MemoryLedger, Reservation};

/// The most a store holds: 16 million pixels.
const CAPACITY_BYTES: usize = 192 << 20;

/// The context a read of its own pays on each side, in pixels, to weigh many small reads against one (the chain's halos add up to a
/// little over 100 px). It decides only what is read, never what a pixel is.
const HALO_GUESS_PX: usize = 128;

struct Piece {
    rect: Rect,
    image: Arc<RgbImage>,
    /// Counts the piece in the ledger while it is kept.
    _held: Reservation,
}

#[derive(Default)]
struct Inner {
    /// What the pixels were made from ([`Renderer::object_key`](super::Renderer)).
    key: String,
    /// The least recently used first.
    pieces: Vec<Piece>,
}

/// The rectangles of the raw group a photo, or one export, has made.
#[derive(Default)]
pub(super) struct RawStore(Mutex<Inner>);

/// What a read can take from the store, and what it has to make.
pub(super) struct Plan {
    /// The kept rectangles that meet the asked one.
    have: Vec<(Rect, Arc<RgbImage>)>,
    /// The rectangles to make: with `have`, they cover the asked one.
    pub(super) missing: Vec<Rect>,
}

impl RawStore {
    /// The bytes held.
    pub(super) fn bytes(&self) -> usize {
        lock(&self.0).pieces.iter().map(|p| bytes_of(p.rect)).sum()
    }

    /// Lets go of every pixel.
    pub(super) fn clear(&self) {
        *lock(&self.0) = Inner::default();
    }

    /// What a read of `rect` of the picture `key` takes and makes. Pixels of another picture are dropped.
    pub(super) fn plan(&self, key: &str, rect: Rect) -> Plan {
        let mut inner = lock(&self.0);
        if inner.key != key {
            *inner = Inner {
                key: key.to_owned(),
                pieces: Vec::new(),
            };
        }
        let (used, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut inner.pieces)
            .into_iter()
            .partition(|p| !p.rect.intersect(&rect).is_empty());
        inner.pieces = rest;
        let have: Vec<_> = used
            .iter()
            .map(|p| (p.rect, Arc::clone(&p.image)))
            .collect();
        inner.pieces.extend(used);
        drop(inner);
        let mut missing = vec![rect];
        for (kept, _) in &have {
            missing = missing.iter().flat_map(|m| subtract(*m, *kept)).collect();
        }
        // Several thin strips, each with its own context, can cost more than the whole rectangle.
        if missing.iter().map(|&m| cost(m)).sum::<usize>() >= cost(rect) {
            return Plan {
                have: Vec::new(),
                missing: vec![rect],
            };
        }
        Plan { have, missing }
    }

    /// Keeps `image`, the pixels of `rect` of the picture `key`, while the ledger and the capacity allow it.
    pub(super) fn keep(
        &self,
        key: &str,
        rect: Rect,
        image: Arc<RgbImage>,
        ledger: &Arc<MemoryLedger>,
    ) {
        let bytes = bytes_of(rect);
        let mut inner = lock(&self.0);
        if inner.key != key || bytes > CAPACITY_BYTES {
            return;
        }
        // What the new rectangle holds whole is of no more use.
        inner.pieces.retain(|p| p.rect.intersect(&rect) != p.rect);
        let mut total: usize = inner.pieces.iter().map(|p| bytes_of(p.rect)).sum();
        while total + bytes > CAPACITY_BYTES && !inner.pieces.is_empty() {
            total -= bytes_of(inner.pieces.remove(0).rect);
        }
        if let Ok(held) = ledger.try_reserve(bytes as u64) {
            inner.pieces.push(Piece {
                rect,
                image,
                _held: held,
            });
        }
    }
}

impl Plan {
    /// The pixels of `rect` from the kept rectangles and the ones made for [`Plan::missing`].
    pub(super) fn assemble(&self, rect: Rect, made: &[(Rect, Arc<RgbImage>)]) -> RgbImage {
        if let [(r, image)] = made
            && *r == rect
        {
            return RgbImage::clone(image);
        }
        let mut out = RgbImage::new(rect.w, rect.h);
        for (r, image) in self.have.iter().chain(made) {
            let ov = r.intersect(&rect);
            if !ov.is_empty() {
                out.paste(
                    image,
                    Rect::new(ov.x - r.x, ov.y - r.y, ov.w, ov.h),
                    ov.x - rect.x,
                    ov.y - rect.y,
                );
            }
        }
        out
    }
}

fn bytes_of(r: Rect) -> usize {
    r.w * r.h * 3 * size_of::<f32>()
}

fn cost(r: Rect) -> usize {
    (r.w + 2 * HALO_GUESS_PX) * (r.h + 2 * HALO_GUESS_PX)
}

/// `a` without `b`, as at most four rectangles that do not overlap: the rows above and below `b`, then the sides.
fn subtract(a: Rect, b: Rect) -> Vec<Rect> {
    let i = a.intersect(&b);
    if i.is_empty() {
        return vec![a];
    }
    [
        Rect::new(a.x, a.y, a.w, i.y - a.y),
        Rect::new(a.x, i.y1(), a.w, a.y1() - i.y1()),
        Rect::new(a.x, i.y, i.x - a.x, i.h),
        Rect::new(i.x1(), i.y, a.x1() - i.x1(), i.h),
    ]
    .into_iter()
    .filter(|r| !r.is_empty())
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture whose value is the pixel's place, so that an assembled window shows where each pixel came from.
    fn picture(r: Rect) -> Arc<RgbImage> {
        let mut img = RgbImage::new(r.w, r.h);
        for c in 0..3 {
            for y in 0..r.h {
                for x in 0..r.w {
                    img.data[c * r.w * r.h + y * r.w + x] =
                        (c * 1_000_000 + (r.y + y) * 1000 + r.x + x) as f32;
                }
            }
        }
        Arc::new(img)
    }

    fn read(store: &RawStore, ledger: &Arc<MemoryLedger>, key: &str, rect: Rect) -> usize {
        let plan = store.plan(key, rect);
        let made: Vec<_> = plan.missing.iter().map(|&m| (m, picture(m))).collect();
        assert_eq!(
            plan.assemble(rect, &made).data,
            picture(rect).data,
            "{rect:?}"
        );
        for (r, image) in &made {
            store.keep(key, *r, Arc::clone(image), ledger);
        }
        made.iter().map(|(r, _)| r.w * r.h).sum()
    }

    #[test]
    fn a_read_makes_only_what_no_earlier_read_made() {
        let ledger = MemoryLedger::new(1 << 30);
        let store = RawStore::default();
        assert_eq!(
            read(&store, &ledger, "a", Rect::new(100, 100, 600, 600)),
            360_000
        );
        // The same window, and one inside it: nothing.
        assert_eq!(read(&store, &ledger, "a", Rect::new(100, 100, 600, 600)), 0);
        assert_eq!(read(&store, &ledger, "a", Rect::new(200, 300, 100, 50)), 0);
        // Moved by 40 and 30: the strip on the right and the strip below, or the whole window when the two cost more than it.
        let moved = read(&store, &ledger, "a", Rect::new(140, 130, 600, 600));
        assert!(moved <= 360_000 && moved > 0, "{moved}");
        // A window that only the two together hold.
        assert_eq!(read(&store, &ledger, "a", Rect::new(100, 130, 640, 570)), 0);
        // Another picture: nothing of the old one is used.
        assert_eq!(
            read(&store, &ledger, "b", Rect::new(100, 100, 600, 600)),
            360_000
        );
        assert_eq!(ledger.used(), 360_000 * 12);
        store.clear();
        assert_eq!((store.bytes(), ledger.used()), (0, 0));
    }

    #[test]
    fn a_store_with_no_room_keeps_nothing_and_still_reads() {
        let ledger = MemoryLedger::new(100);
        let store = RawStore::default();
        for _ in 0..2 {
            assert_eq!(read(&store, &ledger, "a", Rect::new(0, 0, 64, 64)), 4096);
        }
        assert_eq!(store.bytes(), 0);
    }

    #[test]
    fn the_rectangles_of_a_difference_cover_it_once() {
        let a = Rect::new(10, 10, 20, 20);
        for b in [
            Rect::new(0, 0, 5, 5),
            Rect::new(15, 15, 5, 5),
            Rect::new(0, 0, 100, 100),
            Rect::new(25, 0, 30, 15),
            Rect::new(0, 20, 40, 2),
        ] {
            let parts = subtract(a, b);
            for y in 0..40 {
                for x in 0..40 {
                    let inside = |r: &Rect| x >= r.x && x < r.x1() && y >= r.y && y < r.y1();
                    let want = usize::from(inside(&a) && !inside(&b));
                    assert_eq!(
                        parts.iter().filter(|r| inside(r)).count(),
                        want,
                        "{b:?} {x} {y}"
                    );
                }
            }
        }
    }
}
