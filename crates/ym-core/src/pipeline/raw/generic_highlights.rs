//! R5 for the mosaics that are not Bayer (DN-17): where [`ym_gpu::cpu::highlights_phases`] meets a
//! frame. It runs after R1 and the `OpcodeList2` values and before method G, on the host, for the CPU
//! route and the device route alike (R1 is on the host for these mosaics on both).

use rayon::prelude::*;
use ym_gpu::cpu::highlights_phases::{self, PhaseOffsetAccumulator};
use ym_gpu::cpu::phases::{MAX_PLANES, PhaseMosaic};

use super::*;

/// Rows of a band of the offset pass, before it is rounded up to the cell.
const BAND_ROWS: usize = 128;

/// The part of the range from black to white above which R5 takes a photosite for saturated, in a
/// frame that has clipped photosites by the rule of R1. R1's 0.995 assumes that every photosite
/// saturates at the white level. Cameras of these mosaics do not: in public X-Trans files
/// saturated photosites stop at several levels, the lowest seen at 0.9878 of the range (X70,
/// code 16196 of 16383 over black 1020; X100F 0.9941). Left unflagged, each of them stays behind as a dot when its neighbours are
/// rebuilt above the clip level. R5's `max(original, estimate)` never lowers a photosite, so a
/// photosite that was in truth measured just below white can only move towards its neighbours.
const SATURATED_FRACTION: f32 = 0.985;

/// [`masked_buffer`] with the mask of R5: R1's, and every photosite from [`SATURATED_FRACTION`] up
/// by the file's own value (before the opcodes, whose gains would move it).
fn saturation_buffer(
    frame: &FrameData,
    region: Rect,
    map: &PhaseMap,
    levels: &PhaseLevels,
    list2: Option<&OpcodeStage>,
) -> Result<(PhaseMosaic, ClipMask), RenderError> {
    let (buffer, mut mask) = masked_buffer(frame, region, map, levels, list2)?;
    on_samples!(frame.data(), data => {
        mask.data
            .par_chunks_mut(region.w.max(1))
            .enumerate()
            .for_each(|(row, flags)| {
                let y = region.y + row;
                for (x, flag) in (region.x..).zip(flags.iter_mut()) {
                    let black = levels.black_at(x, y);
                    let range = levels.white_of(map.plane_at(x, y)) - black;
                    let value = normalize::RawSample::to_f32(data[y * frame.width + x]);
                    *flag |= u8::from(value - black >= SATURATED_FRACTION * range);
                }
            });
    });
    Ok((buffer, mask))
}

/// What R5 needs for one photo: the balance of its planes and the chroma offsets of the whole frame.
#[derive(Debug, Clone, PartialEq)]
pub struct GenericRecovery {
    gains: [f32; MAX_PLANES],
    offsets: [f64; MAX_PLANES],
}

/// The gain of every plane of the file that balances it as `g0` balances the three planes the chain
/// carries: `1 / u`, `u` the file's planes' response to the light that the chain sees as `1 / g0`
/// (`M = P X`, `XYZ = M^-1 (1 / g0)`, `u = X XYZ`). For three planes this is `g0`. A plane
/// for which the matrices give no positive response keeps the gain 1.
fn plane_gains(frame: &FrameData, g0: [f32; 3]) -> Result<[f32; MAX_PLANES], RenderError> {
    let Some(Beyond::Mosaic { map, .. }) = &frame.beyond else {
        return Ok([1.0; MAX_PLANES]);
    };
    if map.planes() == 3 {
        return Ok([g0[0], g0[1], g0[2], 1.0]);
    }
    let route = file_route(&frame.raw)?;
    let x = &route.xyz_to_camera;
    let m: [[f64; 3]; 3] = std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            route.projection[r]
                .iter()
                .zip(x)
                .map(|(p, row)| p * row[c])
                .sum()
        })
    });
    let white: [f64; 3] = std::array::from_fn(|c| 1.0 / f64::from(g0[c]));
    let det = |m: &[[f64; 3]; 3]| {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let d = det(&m);
    // Cramer's rule; a singular matrix leaves every gain at 1.
    let xyz: [f64; 3] = std::array::from_fn(|i| {
        let mut a = m;
        for (row, w) in a.iter_mut().zip(white) {
            row[i] = w;
        }
        det(&a) / d
    });
    Ok(std::array::from_fn(|k| {
        let u: f64 = x
            .get(k)
            .map_or(0.0, |row| (0..3).map(|c| row[c] * xyz[c]).sum());
        let gain = (1.0 / u) as f32;
        if gain.is_finite() && gain > 0.0 {
            gain
        } else {
            1.0
        }
    }))
}

/// True when `frame` is a mosaic of another repeat with a photosite that R1 flags as clipped.
pub(super) fn mosaic_has_clipped(frame: &FrameData) -> bool {
    let Some(Beyond::Mosaic { map, levels, .. }) = &frame.beyond else {
        return false;
    };
    on_samples!(frame.data(), d => phases::has_clipped(
        d,
        frame.width,
        frame.height,
        map,
        levels,
        frame.qstep.as_deref(),
    ))
}

/// Prepares R5 for a mosaic of another repeat, or `None` when there is nothing to do: the switch
/// `decode.highlight_recovery` is off, the frame is not such a mosaic, or nothing is clipped. With
/// `None` the demosaic reads the bits of R1.
///
/// # Errors
///
/// [`RenderError::Cancelled`]; [`RenderError::Image`] for levels without a range.
pub fn generic_recovery(
    frame: &FrameData,
    highlight_recovery: bool,
    g0: [f32; 3],
    list2: Option<&OpcodeStage>,
    cancel: &CancelToken,
) -> Result<Option<GenericRecovery>, RenderError> {
    if !highlight_recovery {
        return Ok(None);
    }
    let Some(Beyond::Mosaic { map, levels, .. }) = &frame.beyond else {
        return Ok(None);
    };
    if !mosaic_has_clipped(frame) {
        return Ok(None);
    }
    let gains = plane_gains(frame, g0)?;
    let m = highlights_phases::cell_size(map);
    let (w, h) = (frame.width, frame.height);
    let step = BAND_ROWS.next_multiple_of(m);
    let parts: Vec<Result<PhaseOffsetAccumulator, RenderError>> = (0..h)
        .into_par_iter()
        .step_by(step)
        .map(|y0| {
            cancelled(cancel)?;
            let top = y0.saturating_sub(2 * m);
            let bottom = (y0 + step + 2 * m).min(h);
            let region = Rect::new(0, top, w, bottom - top);
            let (buffer, mask) = saturation_buffer(frame, region, map, levels, list2)?;
            if !mask.data.contains(&1) {
                return Ok(PhaseOffsetAccumulator::default());
            }
            let core = y0 - top..(y0 + step).min(h) - top;
            highlights_phases::accumulate(&buffer, &mask, &gains, core)
                .map_err(RenderError::from_cpu)
        })
        .collect();
    let mut total = PhaseOffsetAccumulator::default();
    for p in parts {
        total.merge(&p?);
    }
    Ok(Some(GenericRecovery {
        gains,
        offsets: total.offsets(),
    }))
}

/// [`generic_buffer`] with R5: the buffer of `region`, made from one that is two cells larger on
/// every side and starts on the cell grid, so that a tile has the values of the whole frame.
pub(super) fn recovered_buffer(
    frame: &FrameData,
    region: Rect,
    map: &PhaseMap,
    levels: &PhaseLevels,
    list2: Option<&OpcodeStage>,
    recovery: &GenericRecovery,
) -> Result<PhaseMosaic, RenderError> {
    let m = highlights_phases::cell_size(map);
    let x0 = region.x.saturating_sub(2 * m) / m * m;
    let y0 = region.y.saturating_sub(2 * m) / m * m;
    let x1 = (region.x + region.w + 2 * m)
        .next_multiple_of(m)
        .min(frame.width);
    let y1 = (region.y + region.h + 2 * m)
        .next_multiple_of(m)
        .min(frame.height);
    let grown = Rect::new(x0, y0, x1 - x0, y1 - y0);
    let (mut buffer, mask) = saturation_buffer(frame, grown, map, levels, list2)?;
    if mask.data.contains(&1) {
        highlights_phases::apply(&mut buffer, &mask, &recovery.gains, &recovery.offsets)
            .map_err(RenderError::from_cpu)?;
    }
    let mut data = Vec::with_capacity(region.w * region.h);
    for y in region.y - y0..region.y - y0 + region.h {
        let s = y * grown.w + region.x - x0;
        data.extend_from_slice(&buffer.data[s..s + region.w]);
    }
    buffer.place = Placement {
        x0: region.x,
        y0: region.y,
        ..buffer.place
    };
    buffer.width = region.w;
    buffer.height = region.h;
    buffer.data = data;
    Ok(buffer)
}
