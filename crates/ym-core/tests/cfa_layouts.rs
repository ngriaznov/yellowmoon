//! DN-08: mosaics of any repeat reach the demosaic stage with the right phases and stop there
//! (`docs/38-dng-input.md` section 6). The photos are synthetic DNGs written here: X-Trans, a
//! four-colour 2 by 2 mosaic (RGBE) and Quad Bayer, with levels that differ per phase.

use std::sync::Arc;

use ym_core::pipeline::RenderError;
use ym_core::pipeline::raw::{
    Beyond, FrameData, RawParams, RawPlan, beyond_group, generic_r1, require_known_layout,
};
use ym_gpu::cpu::detail::NoiseReduction;
use ym_gpu::cpu::sharpen::SharpenParams;
use ym_noise::model::NoiseModel;
use ym_raw::decode::{DecodeOptions, RawImage, decode_bytes};
use ym_raw::layout::{BlockCfa, Layout};

/// One IFD entry: `(tag, type, count, value bytes)`; a value of more than four bytes goes after the
/// image data.
struct Entry(u16, u16, u32, Vec<u8>);

fn short(tag: u16, v: &[u16]) -> Entry {
    Entry(
        tag,
        3,
        v.len() as u32,
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}
fn long(tag: u16, v: &[u32]) -> Entry {
    Entry(
        tag,
        4,
        v.len() as u32,
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}
fn bytes(tag: u16, v: &[u8]) -> Entry {
    Entry(tag, 1, v.len() as u32, v.to_vec())
}
fn ascii(tag: u16, text: &str) -> Entry {
    let mut v = text.as_bytes().to_vec();
    v.push(0);
    Entry(tag, 2, v.len() as u32, v)
}
fn srational(tag: u16, v: &[i32]) -> Entry {
    let data = v
        .iter()
        .flat_map(|x| x.to_le_bytes().into_iter().chain(1000i32.to_le_bytes()))
        .collect();
    Entry(tag, 10, v.len() as u32, data)
}

/// What a synthetic mosaic is made of.
struct Mosaic {
    width: u32,
    height: u32,
    rows: u16,
    cols: u16,
    pattern: Vec<u8>,
    plane_colors: Vec<u8>,
    black_repeat: u16,
    black: Vec<u16>,
    white: Vec<u32>,
}

impl Mosaic {
    /// The sample of pixel `(x, y)`: below the white level except at a few clipped pixels.
    fn sample(&self, x: u32, y: u32) -> u16 {
        let plane = usize::from(
            self.pattern[(y as usize % self.rows as usize) * self.cols as usize
                + x as usize % self.cols as usize],
        );
        if (x * 7 + y * 13).is_multiple_of(29) {
            return self.white[plane.min(self.white.len() - 1)] as u16;
        }
        (300 + (x * 37 + y * 101) % 2500) as u16
    }

    fn samples(&self) -> Vec<u16> {
        (0..self.height)
            .flat_map(|y| (0..self.width).map(move |x| (x, y)))
            .map(|(x, y)| self.sample(x, y))
            .collect()
    }

    /// A classic little-endian TIFF with one uncompressed 16-bit strip.
    fn dng(&self) -> Vec<u8> {
        let samples = self.samples();
        let strip: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let n = self.plane_colors.len();
        let mut entries = vec![
            long(256, &[self.width]),
            long(257, &[self.height]),
            short(258, &[16]),
            short(259, &[1]),
            short(262, &[32803]),
            ascii(271, "Test"),
            ascii(272, "Synthetic"),
            long(273, &[8]),
            short(277, &[1]),
            long(278, &[self.height]),
            long(279, &[strip.len() as u32]),
            short(33421, &[self.rows, self.cols]),
            bytes(33422, &self.pattern),
            bytes(50706, &[1, 4, 0, 0]),
            bytes(50707, &[1, 1, 0, 0]),
            bytes(50710, &self.plane_colors),
            short(50713, &[self.black_repeat, self.black_repeat]),
            short(50714, &self.black),
            long(50717, &self.white),
            srational(
                50721,
                &(0..3 * n)
                    .map(|i| if i % 4 == 0 { 1000 } else { 100 })
                    .collect::<Vec<_>>(),
            ),
        ];
        entries.sort_by_key(|e| e.0);
        let mut file = b"II*\0\0\0\0\0".to_vec();
        file.extend_from_slice(&strip);
        if file.len() % 2 == 1 {
            file.push(0);
        }
        // The values that do not fit in the entry.
        let mut slots: Vec<[u8; 4]> = Vec::new();
        for e in &entries {
            let mut slot = [0u8; 4];
            if e.3.len() <= 4 {
                slot[..e.3.len()].copy_from_slice(&e.3);
            } else {
                slot = (file.len() as u32).to_le_bytes();
                file.extend_from_slice(&e.3);
                if file.len() % 2 == 1 {
                    file.push(0);
                }
            }
            slots.push(slot);
        }
        let ifd = file.len() as u32;
        file.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (e, slot) in entries.iter().zip(&slots) {
            file.extend_from_slice(&e.0.to_le_bytes());
            file.extend_from_slice(&e.1.to_le_bytes());
            file.extend_from_slice(&e.2.to_le_bytes());
            file.extend_from_slice(slot);
        }
        file.extend_from_slice(&[0; 4]);
        file[4..8].copy_from_slice(&ifd.to_le_bytes());
        file
    }
}

#[rustfmt::skip]
const XTRANS: [u8; 36] = [
    1, 2, 1, 1, 0, 1,
    0, 1, 0, 2, 1, 2,
    1, 2, 1, 1, 0, 1,
    1, 0, 1, 1, 2, 1,
    2, 1, 2, 0, 1, 0,
    1, 0, 1, 1, 2, 1,
];

#[rustfmt::skip]
const QUAD: [u8; 16] = [
    0, 0, 1, 1,
    0, 0, 1, 1,
    1, 1, 2, 2,
    1, 1, 2, 2,
];

fn x_trans() -> Mosaic {
    Mosaic {
        width: 40,
        height: 30,
        rows: 6,
        cols: 6,
        pattern: XTRANS.to_vec(),
        plane_colors: vec![0, 1, 2],
        black_repeat: 6,
        black: (0..36).map(|i| 200 + i as u16).collect(),
        white: vec![3000, 3100, 3200],
    }
}

fn rgbe() -> Mosaic {
    Mosaic {
        width: 32,
        height: 24,
        rows: 2,
        cols: 2,
        pattern: vec![0, 1, 2, 3],
        plane_colors: vec![0, 1, 2, 3],
        black_repeat: 2,
        black: vec![210, 220, 230, 240],
        white: vec![3000, 3010, 3020, 3030],
    }
}

fn quad() -> Mosaic {
    Mosaic {
        width: 32,
        height: 24,
        rows: 4,
        cols: 4,
        pattern: QUAD.to_vec(),
        plane_colors: vec![0, 1, 2],
        black_repeat: 1,
        black: vec![256],
        white: vec![3000, 3100, 3200],
    }
}

fn decode(m: &Mosaic, block: BlockCfa) -> Arc<RawImage> {
    Arc::new(
        decode_bytes(
            &m.dng(),
            &DecodeOptions {
                block_cfa: block,
                ..DecodeOptions::default()
            },
        )
        .expect("decode the synthetic DNG"),
    )
}

fn params() -> RawParams {
    RawParams {
        g0: [2.0, 1.0, 1.6],
        neural_demosaic: false,
        highlight_recovery: true,
        lens_corrections: true,
        chromatic_aberration: true,
        vignetting: true,
        noise_reduction: NoiseReduction {
            luminance: 0.0,
            color: 0.0,
            detail: 0.0,
        },
        sharpen: SharpenParams {
            amount: 0.0,
            radius_px: 0.8,
        },
        iso: 100.0,
        noise: NoiseModel::new(1e-4, 1e-6),
        diffraction: None,
    }
}

/// R1 by hand for a pixel: the plane, black and white of its phase.
fn expected(m: &Mosaic, x: u32, y: u32) -> (f32, bool) {
    let phase = (y as usize % m.rows as usize) * m.cols as usize + x as usize % m.cols as usize;
    let plane = usize::from(m.pattern[phase]);
    let black = f32::from(
        m.black[(y as usize % m.black_repeat as usize) * m.black_repeat as usize
            + x as usize % m.black_repeat as usize],
    );
    let white = m.white[plane] as f32;
    let n = (f32::from(m.sample(x, y)) - black) * (1.0 / (white - black));
    (n.max(-0.05), n >= 0.995)
}

fn reaches_the_demosaic_with_the_right_phases(m: &Mosaic, planes: usize) {
    let raw = decode(m, BlockCfa::Bin);
    assert!(matches!(raw.layout, Layout::Cfa { .. }), "{:?}", raw.layout);
    assert!(!raw.is_reduced());
    let frame = FrameData::new(&raw).expect("frame");
    let Some(Beyond::Mosaic { map, levels }) = &frame.beyond else {
        panic!("a mosaic of another repeat is not the 2 by 2 frame");
    };
    assert_eq!(
        (map.rows(), map.cols(), map.planes()),
        (m.rows.into(), m.cols.into(), planes)
    );
    assert_eq!(
        (frame.width, frame.height),
        (m.width as usize, m.height as usize)
    );
    // The plan has its levels checked and does not run R5 or R5b.
    let plan = RawPlan::new(&raw, &frame, &params()).expect("plan");
    assert!(!plan.has_clipped, "R5 does not run for this mosaic");
    levels.validate(map).expect("levels");

    // R1 gives every pixel the level of its own phase, and the clip mask follows the rule of R1.
    let (mosaic, mask) = generic_r1(&frame).expect("R1");
    let mut clipped = 0;
    for y in 0..m.height {
        for x in 0..m.width {
            let (want, want_clip) = expected(m, x, y);
            let got = mosaic.data[y as usize * m.width as usize + x as usize];
            assert_eq!(got, want, "({x}, {y})");
            assert_eq!(
                mask.is_clipped(x as usize, y as usize),
                want_clip,
                "clip ({x}, {y})"
            );
            let phase = (y % u32::from(m.rows)) * u32::from(m.cols) + x % u32::from(m.cols);
            assert_eq!(
                mosaic.plane_at(x as usize, y as usize),
                usize::from(m.pattern[phase as usize])
            );
            clipped += usize::from(want_clip);
        }
    }
    assert!(clipped > 0, "the scene has clipped photosites");

    // The demosaic stage is where the pipeline stops, with a sentence.
    assert!(matches!(
        require_known_layout(&frame),
        Err(RenderError::NotYet(_))
    ));
    match beyond_group(&frame) {
        Err(RenderError::NotYet(sentence)) => {
            assert_eq!(
                sentence,
                "Yellowmoon can't develop this kind of photo yet. Skip it and open the others."
            );
        }
        other => panic!("expected the stop at the demosaic, got {other:?}"),
    }
}

#[test]
fn an_x_trans_file_reaches_the_demosaic_stage_with_the_right_phases() {
    reaches_the_demosaic_with_the_right_phases(&x_trans(), 3);
}

#[test]
fn an_rgbe_file_reaches_the_demosaic_stage_with_the_right_phases() {
    reaches_the_demosaic_with_the_right_phases(&rgbe(), 4);
}

#[test]
fn a_quad_bayer_file_at_full_resolution_reaches_the_demosaic_stage_with_the_right_phases() {
    let m = quad();
    let raw = decode(&m, BlockCfa::Full);
    let frame = FrameData::new(&raw).expect("frame");
    let Some(Beyond::Mosaic { map, .. }) = &frame.beyond else {
        panic!()
    };
    assert_eq!((map.rows(), map.cols()), (4, 4));
    reaches_the_demosaic_with_the_right_phases_full(&m);
}

fn reaches_the_demosaic_with_the_right_phases_full(m: &Mosaic) {
    let raw = decode(m, BlockCfa::Full);
    let frame = FrameData::new(&raw).expect("frame");
    RawPlan::new(&raw, &frame, &params()).expect("plan");
    let (mosaic, mask) = generic_r1(&frame).expect("R1");
    for y in 0..m.height {
        for x in 0..m.width {
            let (want, want_clip) = expected(m, x, y);
            assert_eq!(
                mosaic.data[y as usize * m.width as usize + x as usize],
                want
            );
            assert_eq!(mask.is_clipped(x as usize, y as usize), want_clip);
        }
    }
    assert!(matches!(beyond_group(&frame), Err(RenderError::NotYet(_))));
}

#[test]
fn a_quad_bayer_file_is_binned_to_a_bayer_frame_on_the_existing_path() {
    let m = quad();
    let raw = decode(&m, BlockCfa::Bin);
    assert!(matches!(raw.layout, Layout::Bayer { .. }));
    assert_eq!((raw.data.width, raw.data.height), (16, 12));
    let frame = FrameData::new(&raw).expect("frame");
    // The ordinary 2 by 2 frame: nothing is held back and R1 is the Bayer one.
    assert!(frame.beyond.is_none() && !frame.reduced);
    assert_eq!((frame.width, frame.height), (16, 12));
    assert_eq!(frame.cfa, ym_gpu::cpu::Cfa::RGGB);
    let plan = RawPlan::new(&raw, &frame, &params()).expect("plan");
    // Each photosite is the mean of its block: the first one is block (0, 0).
    let block: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
        .iter()
        .map(|(x, y)| u32::from(m.sample(*x, *y)))
        .sum();
    assert_eq!(u32::from(frame.data()[0]), (block + 2) / 4);
    assert_eq!(plan.levels.black, [256.0; 4]);
    assert_eq!(plan.levels.white, [3000.0, 3100.0, 3100.0, 3200.0]);
    // The stop does not apply to it.
    assert!(require_known_layout(&frame).is_ok());
}

#[test]
fn the_tiles_of_a_mosaic_follow_the_repeat() {
    // A tile that starts on a multiple of the repeat has the frame's phases from its own corner.
    let m = x_trans();
    let raw = decode(&m, BlockCfa::Bin);
    let frame = FrameData::new(&raw).expect("frame");
    let Some(Beyond::Mosaic { map, .. }) = &frame.beyond else {
        panic!()
    };
    let core = ym_gpu::cpu::tiling::Rect::new(13, 7, 11, 9);
    let tile = map.aligned_tile(core, frame.width, frame.height);
    assert_eq!((tile.x % 6, tile.y % 6), (0, 0));
    assert!(tile.x <= core.x && tile.x1() >= core.x1() && tile.y <= core.y);
    let shifted = map.shifted(tile.x, tile.y);
    for y in 0..tile.h {
        for x in 0..tile.w {
            assert_eq!(shifted.plane_at(x, y), map.plane_at(tile.x + x, tile.y + y));
            assert_eq!(map.plane_at(x, y), map.plane_at(tile.x + x, tile.y + y));
        }
    }
}

#[test]
fn the_estimates_of_a_mosaic_of_another_repeat_are_made_for_its_red_green_and_blue() {
    let m = x_trans();
    let raw = decode(&m, BlockCfa::Bin);
    let preview = ym_core::auto::build_preview(&raw).expect("preview");
    assert!(preview.rgb.iter().all(|v| v.is_finite()));
    // Every plane is red, green or blue here, so every channel has samples.
    for c in 0..3 {
        assert!(preview.rgb.chunks(3).any(|px| px[c] > 0.0));
    }
}
