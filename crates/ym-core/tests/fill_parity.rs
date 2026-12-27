//! Fill against OR-02b's Python reference (task OR-12; `docs/37-object-removal.md` section 3.6, `tools/eval/removal/rm2b_parity.py`).
//!
//! For holes of OR-02b's seeded set the script cuts the crop of the Input picture, runs the authors' Big-LaMa on it and writes the crop's
//! codes, `H_d` and the content `F` (`E⁻¹` of the network's picture, on the network's grid). This test runs [`FillSource`] on the same
//! crop and `H_d` and compares its `F` with the reference's, cell for cell, in LogC4 codes. The files are evaluation data, never
//! committed (`testdata/removal-fullres/parity/`, or `YM_FILL_PARITY_DIR`); with none the test says "SKIPPED" and passes, unless
//! `YM_REQUIRE_FILL_PARITY=1`. It needs the weights and an optimised build.
//!
//! The reference differs from the Rust path in three known ways, so the two are close and not equal: the authors' network has `f32`
//! weights and ours the shipped `f16` file (OR-10 measured up to 3e-3 on the network's output in 0 to 1); the reference averages the
//! crop to the grid in two stages (a box of the whole factor, then an adaptive average pool) where ours is the exact area average; and
//! a crop smaller than the grid is enlarged bicubically there and bilinearly here (no hole of the files below needs that).

use std::path::{Path, PathBuf};

use ym_color::mask_raster::Area;
use ym_color::removal::{CELL_HOLE, Picture, RemovalMask, Window};
use ym_core::pipeline::removal::fill::FillSource;
use ym_ml::inpaint::{InpaintNet, WEIGHTS_FILE};
use ym_removal::analysis::{
    FieldError, FieldSource, ForbiddenSet, PictureSource, PieceField, PieceRequest,
};
use ym_removal::holes::{
    Frame, HealPath, HoleSettings, Piece, Resolved, Selection, SpotSelection, build_hole,
};

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn truthy(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0" && !v.is_empty())
}

fn skip(msg: &str) {
    assert!(!truthy("YM_REQUIRE_FILL_PARITY"), "{msg}");
    println!("SKIPPED: {msg}");
}

fn f32s(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// The crop of the dump, read as windows.
struct Dump {
    window: Window,
    codes: Vec<f32>,
}

impl PictureSource for Dump {
    fn window(&self, area: Area) -> Result<Picture, FieldError> {
        let w = self.window;
        let want = Window::new(area.x, area.y, area.w, area.h);
        if want.x < w.x || want.y < w.y || want.x1() > w.x1() || want.y1() > w.y1() {
            return Err(FieldError::Failed("outside the dump".to_owned()));
        }
        Ok(Picture::from_fn(want, |x, y| {
            let k = ((y - w.y) as usize * w.w + (x - w.x) as usize) * 3;
            [
                f64::from(self.codes[k]),
                f64::from(self.codes[k + 1]),
                f64::from(self.codes[k + 2]),
            ]
        }))
    }
    fn guide(&self, _: Area) -> Result<Vec<f64>, FieldError> {
        Err(FieldError::Failed("no guide".to_owned()))
    }
}

#[test]
fn the_content_is_close_to_the_python_references_on_the_same_crops() {
    if cfg!(debug_assertions) && !truthy("YM_INPAINT_FULL") && !truthy("YM_REQUIRE_FILL_PARITY") {
        println!(
            "SKIPPED: needs an optimised build (cargo test -p ym-core --release --test fill_parity)"
        );
        return;
    }
    let dir = std::env::var_os("YM_FILL_PARITY_DIR").map_or_else(
        || repo().join("testdata/removal-fullres/parity"),
        PathBuf::from,
    );
    let mut ids: Vec<String> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter_map(|e| {
            e.file_name()
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .map(str::to_owned)
        })
        .collect();
    ids.sort();
    if ids.is_empty() {
        skip(&format!(
            "no parity files in {} (tools/eval/removal/rm2b_parity.py makes them)",
            dir.display()
        ));
        return;
    }
    let weights = repo().join("data/models/inpaint");
    if !weights.join(WEIGHTS_FILE).exists() {
        skip("no Big-LaMa weights (tools/fetch/inpaint.sh)");
        return;
    }
    let net = std::sync::Arc::new(InpaintNet::load(&weights).expect("the weights load"));
    let src = FillSource::from_net(std::sync::Arc::clone(&net), Some(2));
    for id in ids {
        let meta: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join(format!("{id}.json"))).expect("json"),
        )
        .expect("a json file");
        let num = |k: &str| meta[k].as_u64().unwrap_or_else(|| panic!("{id}: no {k}")) as usize;
        let (x0, y0, side, n) = (num("x0"), num("y0"), num("side"), num("n"));
        let (photo_w, photo_h) = (num("photo_w"), num("photo_h"));
        let codes = f32s(&dir.join(format!("{id}.codes.f32")));
        let hd = std::fs::read(dir.join(format!("{id}.hd.u8"))).expect("hd");
        let reference = f32s(&dir.join(format!("{id}.content.f32")));
        assert_eq!(codes.len(), side * side * 3);
        assert_eq!(reference.len(), n * n * 3);

        // H_d over its own box (a mask over the whole crop would cost a distance transform of the whole crop).
        let (mut bx0, mut by0, mut bx1, mut by1) = (side, side, 0, 0);
        for y in 0..side {
            for x in 0..side {
                if hd[y * side + x] != 0 {
                    bx0 = bx0.min(x);
                    by0 = by0.min(y);
                    bx1 = bx1.max(x + 1);
                    by1 = by1.max(y + 1);
                }
            }
        }
        let win = Window::new((x0 + bx0) as i64, (y0 + by0) as i64, bx1 - bx0, by1 - by0);
        let mask = RemovalMask::from_fn(win, |x, y| {
            if hd[(y as usize - y0) * side + (x as usize - x0)] != 0 {
                CELL_HOLE
            } else {
                0
            }
        })
        .expect("a mask");
        let piece = Piece {
            index: 0,
            bbox: Area {
                x: win.x,
                y: win.y,
                w: win.w,
                h: win.h,
            },
            area_px: mask.filled_px() as u64,
            thickness_px: win.w.min(win.h) as f64,
            thickness: win.w.min(win.h) as f64 / photo_w.max(photo_h) as f64,
            length_px: win.w.max(win.h) as f64,
            length: win.w.max(win.h) as f64 / photo_w.max(photo_h) as f64,
            band_px: 0.0,
        };
        let dump = Dump {
            window: Window::new(x0 as i64, y0 as i64, side, side),
            codes,
        };
        let masks = [mask.clone()];
        let forbidden = ForbiddenSet::new();
        // The request carries the piece's hole for a Heal's search; a Fill does not read it.
        let hole = build_hole(
            &Selection::Spot(SpotSelection {
                center: [0.5, 0.5],
                radius: 0.01,
            }),
            &HoleSettings::default(),
            Frame {
                width: photo_w,
                height: photo_h,
            },
        )
        .expect("a hole");
        let req = PieceRequest {
            removal: 1,
            variant: 0,
            resolved: Resolved::Fill,
            heal_path: HealPath::Segments,
            piece: &piece,
            mask: &mask,
            hole: &hole,
            masks: &masks,
            pass: 1,
            frame: Window::new(0, 0, photo_w, photo_h),
            forbidden: &forbidden,
            holes: &forbidden,
            skin: None,
            picture: &dump,
            cancelled: &|| false,
        };
        let started = std::time::Instant::now();
        let PieceField::Fill { content, .. } = src.make(&req).expect("the fill") else {
            panic!("a Fill's field")
        };
        let seconds = started.elapsed().as_secs_f64();
        // The network alone: our runtime on the reference's own input picture and hole, against the reference's content. What is
        // left is the shipped file's `f16` weights against the authors' `f32` ones (and the `f32` order of the sums).
        let input_path = dir.join(format!("{id}.input.f32"));
        if input_path.exists() {
            let input = f32s(&input_path);
            let mask: Vec<bool> = std::fs::read(dir.join(format!("{id}.mask.u8")))
                .expect("mask")
                .iter()
                .map(|&v| v != 0)
                .collect();
            let started = std::time::Instant::now();
            let c = net
                .infer(&input, &mask, n, &|| false)
                .expect("the network runs");
            let codes = ym_ml::inpaint::encode::decode_image(&c);
            let net_s = started.elapsed().as_secs_f64();
            let (mut mx, mut sm, mut hmx, mut hsm, mut hn) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0u64);
            for j in 0..n {
                for i in 0..n {
                    let hole = mask[j * n + i];
                    for c in 0..3 {
                        let k = (j * n + i) * 3 + c;
                        let d = f64::from((codes[k] - reference[k]).abs());
                        mx = mx.max(d);
                        sm += d;
                        if hole {
                            hmx = hmx.max(d);
                            hsm += d;
                            hn += 1;
                        }
                    }
                }
            }
            println!(
                "NETWORK-ONLY {id}: same input and hole; all cells max {mx:.5} mean {:.6}; hole cells max {hmx:.5} mean {:.6}; {net_s:.1} s",
                sm / (n * n * 3) as f64,
                hsm / hn.max(1) as f64
            );
        }
        // Our content on the grid, for the reference to be run on our input (`rm2b_parity.py --exact-area`).
        let mut written = Vec::with_capacity(n * n * 12);
        for j in 0..n {
            for i in 0..n {
                let at = content.cell_centre(i, j);
                for v in content.sample(at[0], at[1]) {
                    written.extend_from_slice(&(v as f32).to_le_bytes());
                }
            }
        }
        std::fs::write(dir.join(format!("{id}.rust.f32")), written).expect("write ours");
        let ours_origin = [content.origin[0] + 0.5, content.origin[1] + 0.5];
        if (
            ours_origin[0] as usize,
            ours_origin[1] as usize,
            content.extent[0] as usize,
            content.width,
        ) != (x0, y0, side, n)
        {
            println!(
                "{id}: the crop differs (ours {ours_origin:?} side {} grid {}, reference {x0},{y0} side {side} grid {n}); not compared",
                content.extent[0], content.width
            );
            continue;
        }
        // The hole on the grid: a cell is hole when any photo pixel under it is H_d (the network's own rule).
        let hole_cell = |i: usize, j: usize| -> bool {
            let (a0, a1) = ((i * side) / n, ((i + 1) * side).div_ceil(n).min(side));
            let (b0, b1) = ((j * side) / n, ((j + 1) * side).div_ceil(n).min(side));
            (b0..b1).any(|y| hd[y * side + a0..y * side + a1].iter().any(|&v| v != 0))
        };
        let (mut max_all, mut sum_all, mut max_hole, mut sum_hole, mut holes) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0u64);
        let (mut ref_sum, mut ref_sq) = (0.0f64, 0.0f64);
        for j in 0..n {
            for i in 0..n {
                let at = content.cell_centre(i, j);
                let ours = content.sample(at[0], at[1]);
                let is_hole = hole_cell(i, j);
                for c in 0..3 {
                    let r = f64::from(reference[(j * n + i) * 3 + c]);
                    let d = (ours[c] - r).abs();
                    max_all = max_all.max(d);
                    sum_all += d;
                    if is_hole {
                        max_hole = max_hole.max(d);
                        sum_hole += d;
                        ref_sum += r;
                        ref_sq += r * r;
                    }
                }
                holes += u64::from(is_hole) * 3;
            }
        }
        let mean_all = sum_all / (n * n * 3) as f64;
        let mean_hole = sum_hole / holes.max(1) as f64;
        let mean_ref = ref_sum / holes.max(1) as f64;
        let std_ref = (ref_sq / holes.max(1) as f64 - mean_ref * mean_ref)
            .max(0.0)
            .sqrt();
        println!(
            "PARITY {id}: grid {n} crop {side} px (sigma_512 {:.2}); all cells max {max_all:.5} mean {mean_all:.6}; hole cells max {max_hole:.5} mean {mean_hole:.6} (reference std {std_ref:.4}); ours {seconds:.1} s, reference {:.1} s on 2 threads",
            side as f64 / 512.0,
            meta["lama_s"].as_f64().unwrap_or(f64::NAN)
        );
        // A sanity bound only (starting): the numbers are what docs/STATUS.md reports.
        assert!(mean_hole < 0.02, "{id}: mean {mean_hole}");
    }
}
