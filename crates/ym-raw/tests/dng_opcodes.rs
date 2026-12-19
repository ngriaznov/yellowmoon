//! The opcode reader and the List 1 operations (`docs/38-dng-input.md` sections 8.1 and 8.2, task
//! DN-10), on files from the synthetic DNG builder.
//!
//! The builder writes the opcodes from the specification and shares no code with the reader.

use ym_raw::dng::opcodes::{NotAppliedReason, Opcode as Read};
use ym_raw::dng::{self, DngInfo};
use ym_raw::testgen::dng::{
    AreaSpec, DngBuilder, DngCfa, Opcode, OpcodeEntry, Warp2Plane, opcode_list_bytes,
};

const W: u32 = 16;
const H: u32 = 12;

fn ramp() -> Vec<f64> {
    (0..W * H).map(|i| f64::from(1000 + i * 40)).collect()
}

fn cfa(opcodes: &[(usize, Vec<OpcodeEntry>)]) -> DngBuilder {
    let mut b = DngBuilder::cfa(W, H, DngCfa::bayer("RGGB")).samples(ramp());
    for (list, entries) in opcodes {
        b.opcodes[*list - 1] = entries.clone();
    }
    b
}

fn entry(opcode: Opcode, flags: u32) -> OpcodeEntry {
    OpcodeEntry { opcode, flags }
}

fn probe(b: &DngBuilder) -> DngInfo {
    dng::probe_bytes(&b.build()).expect("the file probes")
}

fn decode(b: &DngBuilder) -> Vec<u16> {
    dng::decode_bytes(&b.build())
        .expect("the file decodes")
        .data
        .as_u16()
        .expect("16-bit samples")
        .to_vec()
}

#[test]
fn a_file_without_opcodes_has_empty_lists() {
    let info = probe(&cfa(&[]));
    assert!(info.opcodes.is_empty());
    assert!(!info.opcodes.has_not_applied());
    assert_eq!(info.opcodes.lens_kinds(), Default::default());
}

#[test]
fn the_three_lists_come_from_tags_51008_51009_and_51022() {
    let area = AreaSpec::whole(W, H, 1);
    let b = cfa(&[
        (
            1,
            vec![entry(
                Opcode::MapTable {
                    area,
                    table: vec![0, 1],
                },
                0,
            )],
        ),
        (
            2,
            vec![entry(
                Opcode::ScalePerRow {
                    area,
                    scales: vec![1.0; H as usize],
                },
                0,
            )],
        ),
        (
            3,
            vec![entry(
                Opcode::FixVignetteRadial {
                    k: [0.1, 0.0, 0.0, 0.0, 0.0],
                    center: [0.5, 0.5],
                },
                0,
            )],
        ),
    ]);
    let info = probe(&b);
    assert_eq!(info.opcodes.list(1).len(), 1);
    assert_eq!(info.opcodes.list(2).len(), 1);
    assert_eq!(info.opcodes.list(3).len(), 1);
    assert!(matches!(
        info.opcodes.list(1)[0].opcode,
        Read::MapTable { .. }
    ));
    assert!(info.opcodes.lens_kinds().vignetting);
}

#[test]
fn every_opcode_reads_back_in_the_lists_it_belongs_in() {
    // List 3 takes the warps and FixVignetteRadial and the value opcodes; the bad pixel opcodes of
    // the same set are misplaced there.
    let all = Opcode::every_kind(W, H, 3);
    let b = DngBuilder::linear(W, H, 3).opcodes(3, all.clone());
    let info = probe(&b);
    let ids: Vec<u32> = info.opcodes.list(3).iter().map(|e| e.id).collect();
    let want: Vec<u32> = all
        .iter()
        .map(Opcode::id)
        .filter(|id| ![4, 5].contains(id))
        .collect();
    assert_eq!(ids, want);
    let misplaced = info
        .opcodes
        .not_applied
        .iter()
        .filter(|n| n.reason == NotAppliedReason::Misplaced)
        .count();
    assert_eq!(misplaced, 2);
    let kinds = info.opcodes.lens_kinds();
    assert!(kinds.vignetting && kinds.distortion && kinds.chromatic_aberration);
}

#[test]
fn bad_pixel_opcodes_and_trim_belong_in_list_1() {
    let all = Opcode::every_kind(W, H, 1);
    let b = cfa(&[(
        1,
        all.iter()
            .filter(|o| [4, 5, 6, 7, 8].contains(&o.id()))
            .cloned()
            .map(|o| entry(o, 0))
            .collect(),
    )]);
    let info = probe(&b);
    assert_eq!(info.opcodes.list(1).len(), 5, "{:?}", info.opcodes);
    assert!(!info.opcodes.has_not_applied());
}

#[test]
fn an_unknown_mandatory_opcode_is_surfaced_and_an_optional_one_is_skipped() {
    let unknown = |flags| {
        entry(
            Opcode::Raw {
                id: 5000,
                version: [1, 6, 0, 0],
                data: vec![1, 2, 3],
            },
            flags,
        )
    };
    let area = AreaSpec::whole(W, H, 1);
    let scale = entry(
        Opcode::ScalePerColumn {
            area,
            scales: vec![1.0; W as usize],
        },
        0,
    );
    let info = probe(&cfa(&[(2, vec![unknown(0), scale.clone()])]));
    assert!(info.opcodes.has_not_applied());
    assert_eq!(
        info.opcodes.not_applied[0].reason,
        NotAppliedReason::UnknownId
    );
    assert_eq!(info.opcodes.list(2).len(), 1, "the known opcode still runs");

    let info = probe(&cfa(&[(2, vec![unknown(1), scale])]));
    assert!(!info.opcodes.has_not_applied(), "bit 0 set: optional");
    assert_eq!(info.opcodes.list(2).len(), 1);
}

#[test]
fn the_flags_are_kept_and_the_preview_bit_is_never_acted_on() {
    let area = AreaSpec::whole(W, H, 1);
    let b = cfa(&[(
        2,
        vec![entry(
            Opcode::ScalePerRow {
                area,
                scales: vec![1.0; H as usize],
            },
            3,
        )],
    )]);
    let info = probe(&b);
    let e = &info.opcodes.list(2)[0];
    assert!(e.optional() && e.preview_skip());
}

#[test]
fn an_area_outside_the_image_or_a_zero_pitch_is_not_applied() {
    let mut outside = AreaSpec::whole(W, H, 1);
    outside.right = W + 4;
    let mut pitch = AreaSpec::whole(W, H, 1);
    pitch.row_pitch = 0;
    let mut planes = AreaSpec::whole(W, H, 1);
    planes.planes = 2;
    for (area, name) in [
        (outside, "right edge"),
        (pitch, "zero pitch"),
        (planes, "planes"),
    ] {
        let b = cfa(&[(
            2,
            vec![entry(
                Opcode::ScalePerColumn {
                    area,
                    scales: vec![1.0; (W + 4) as usize],
                },
                0,
            )],
        )]);
        let info = probe(&b);
        assert!(info.opcodes.list(2).is_empty(), "{name}");
        assert_eq!(info.opcodes.not_applied.len(), 1, "{name}");
        assert_eq!(
            info.opcodes.not_applied[0].reason,
            NotAppliedReason::Malformed,
            "{name}"
        );
    }
}

#[test]
fn a_truncated_or_damaged_list_never_panics() {
    let all = Opcode::every_kind(W, H, 3);
    let entries: Vec<OpcodeEntry> = all.into_iter().map(|o| entry(o, 0)).collect();
    let bytes = opcode_list_bytes(&entries);
    for cut in 0..bytes.len() {
        let mut b = DngBuilder::linear(W, H, 3);
        b = b.with_raw_opcode_bytes(3, bytes[..cut].to_vec());
        let _ = dng::probe_bytes(&b.build());
    }
    // And with every byte of a copy flipped in turn.
    for at in 0..bytes.len() {
        let mut damaged = bytes.clone();
        damaged[at] ^= 0xa5;
        let b = DngBuilder::linear(W, H, 3).with_raw_opcode_bytes(3, damaged);
        let _ = dng::probe_bytes(&b.build());
    }
}

#[test]
fn warp_rectilinear_2_reads_with_its_valid_range_and_reciprocal_flag() {
    let mut plane = Warp2Plane::simple(1.0, 0.02);
    plane.valid_range = [0.1, 0.9];
    let b = DngBuilder::linear(W, H, 3).opcodes(
        3,
        vec![Opcode::WarpRectilinear2 {
            planes: vec![
                plane,
                Warp2Plane::simple(1.0, 0.02),
                Warp2Plane::simple(1.0, 0.02),
            ],
            center: [0.4, 0.6],
            reciprocal: true,
        }],
    );
    let info = probe(&b);
    let Read::WarpRectilinear(w) = &info.opcodes.list(3)[0].opcode else {
        panic!("a rectilinear warp");
    };
    assert!(w.reciprocal);
    assert_eq!(w.center, [0.4, 0.6]);
    assert_eq!(w.planes.len(), 3);
    assert_eq!(w.planes[0].valid_range, [0.1, 0.9]);
    assert_eq!(w.planes[0].radial[1], 0.02);
    assert!(
        info.opcodes.lens_kinds().chromatic_aberration,
        "plane 0 differs by its valid range"
    );
}

#[test]
fn a_warp_of_the_wrong_plane_count_is_malformed() {
    let b = DngBuilder::linear(W, H, 3).opcodes(
        3,
        vec![Opcode::WarpRectilinear {
            planes: vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 2],
            center: [0.5, 0.5],
        }],
    );
    let info = probe(&b);
    assert!(info.opcodes.list(3).is_empty());
    assert!(info.opcodes.has_not_applied());
}

// ---------------------------------------------------------------------------------------------
// List 1 on the integer samples
// ---------------------------------------------------------------------------------------------

#[test]
fn list_1_map_table_runs_before_everything_on_the_codes() {
    let table: Vec<u16> = (0..=65_535u32).map(|i| (i / 2) as u16).collect();
    let area = AreaSpec::whole(W, H, 1);
    let plain = decode(&cfa(&[]));
    let mapped = decode(&cfa(&[(
        1,
        vec![entry(Opcode::MapTable { area, table }, 0)],
    )]));
    for (a, b) in plain.iter().zip(&mapped) {
        assert_eq!(*b, a / 2);
    }
}

#[test]
fn list_1_scale_and_delta_follow_the_sdk_arithmetic() {
    let area = AreaSpec::whole(W, H, 1);
    let plain = decode(&cfa(&[]));
    let scaled = decode(&cfa(&[(
        1,
        vec![entry(
            Opcode::ScalePerColumn {
                area,
                scales: (0..W).map(|i| 0.5 + 0.01 * i as f32).collect(),
            },
            0,
        )],
    )]));
    for (i, (a, b)) in plain.iter().zip(&scaled).enumerate() {
        let s = 0.5 + 0.01 * (i as u32 % W) as f32;
        let want = ((f32::from(*a) * (1.0 / 65_535.0) * s) * 65_535.0 + 0.5) as u16;
        assert_eq!(*b, want, "sample {i}");
    }
    // A delta is in codes.
    let moved = decode(&cfa(&[(
        1,
        vec![entry(
            Opcode::DeltaPerRow {
                area,
                deltas: (0..H).map(|i| 10.0 * i as f32).collect(),
            },
            0,
        )],
    )]));
    for (i, (a, b)) in plain.iter().zip(&moved).enumerate() {
        let row = i as u32 / W;
        let diff = i32::from(*b) - i32::from(*a);
        assert!((diff - 10 * row as i32).abs() <= 1, "sample {i}: {diff}");
    }
}

#[test]
fn list_1_fix_bad_pixels_constant_replaces_the_marked_pixel_by_its_neighbours() {
    let mut samples = ramp();
    // A flat field with one marked photosite.
    samples.iter_mut().for_each(|v| *v = 20_000.0);
    samples[5 * W as usize + 6] = 65_535.0;
    let b = DngBuilder::cfa(W, H, DngCfa::bayer("RGGB"))
        .samples(samples)
        .opcodes(
            1,
            vec![Opcode::FixBadPixelsConstant {
                constant: 65_535,
                bayer_phase: 0,
            }],
        );
    let out = decode(&b);
    assert!(
        out.iter().all(|v| *v == 20_000),
        "{:?}",
        &out[..W as usize * 8]
    );
}

#[test]
fn list_1_fix_bad_pixels_list_replaces_listed_points() {
    let mut samples = vec![20_000.0; (W * H) as usize];
    samples[4 * W as usize + 4] = 3_000.0;
    samples[8 * W as usize + 9] = 3_000.0;
    let b = DngBuilder::cfa(W, H, DngCfa::bayer("RGGB"))
        .samples(samples)
        .opcodes(
            1,
            vec![Opcode::FixBadPixelsList {
                bayer_phase: 0,
                points: vec![(4, 4), (8, 9)],
                rects: vec![],
            }],
        );
    let out = decode(&b);
    assert!(out.iter().all(|v| *v == 20_000));
}

#[test]
fn list_1_trim_bounds_crops_the_default_crop_in_stored_coordinates() {
    let b = cfa(&[(
        1,
        vec![entry(
            Opcode::TrimBounds {
                bounds: [2, 4, 10, 12],
            },
            0,
        )],
    )]);
    let info = probe(&b);
    let c = info.default_crop;
    assert_eq!((c.x, c.y, c.width, c.height), (4, 2, 8, 8));
}

#[test]
fn trim_bounds_of_list_2_is_relative_to_the_active_area() {
    let b = cfa(&[(
        2,
        vec![entry(
            Opcode::TrimBounds {
                bounds: [2, 4, 10, 12],
            },
            0,
        )],
    )])
    .active_area([2, 2, 12, 16]);
    let info = probe(&b);
    let c = info.default_crop;
    assert_eq!((c.x, c.y, c.width, c.height), (6, 4, 8, 8));
}
