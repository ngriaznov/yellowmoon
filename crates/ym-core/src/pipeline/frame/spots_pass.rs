//! Show spots (`docs/37-object-removal.md` section 2.6, OR-18): a view of an Object Removal node's output, the local contrast of its
//! LogC4 luma stretched so that dust and marks stand out.
//!
//! The frame is the **node's own picture**, removals applied (the chain is compiled to end at the node, with no look:
//! [`crate::pipeline::color::without_look`]; a removal that is off is absent, one whose analysis is not there yet is the identity),
//! read as LogC4 and not as a display picture. On it `ym_color::spots` makes the grey: `shown = clamp(0.5 + (Y - G(Y)) / (2 T))`.
//!
//! * **The frame is the view grown by the filter's reach** `R = ceil(3 sigma)` on every side (as a sharpened view is grown by its
//!   stage's reach), cut to the grey of the view's own pixels, so a tile read with its margin equals the whole frame, bit for bit
//!   (the filter reads a fixed set of pixels in a fixed order). `sigma` is `0.006 L` in the pixels of the view, `L` the photo's long
//!   edge as shown, **held to the long edge at 100 %**: a view magnified above 100 % is drawn from the sampler as a plain frame is,
//!   and its `sigma` stays that of 100 % in view pixels (a decision: a `sigma` that grew with the zoom would cost the square of it).
//! * **The colour pass is the plain one** (`plain_pass`): on the device when it is there and the frame fits one binding, else on the
//!   CPU, and a device error is answered on the CPU. The filter and the grey are the kernel `spots` on the device and
//!   `ym_color::spots::shown_plane` on the CPU; the two agree to within a code of 255 (`ym-gpu/tests/gpu_spots.rs`).
//! * A frame with a **live removal** takes the CPU road until the removal's device kernels exist (OR-13): the colour kernel refuses
//!   the chain and the pass is made again on the CPU, as every frame of such a photo is.
//!
//! Nothing here is kept per photo: the view is a request of the viewport, never part of an export, the Before view, a thumbnail or
//! the pixel readout (`Job::with_mask_view` is the viewport's alone).

use ym_color::spots::{self, Core, SpotsFrame};

use super::*;

/// The grey frame of a Show spots view: `slider` is the Threshold (0 to 100) and `grade` the plan that ends at the node's picture.
pub(super) fn render(
    mut job: Job<'_>,
    spec: &ViewSpec,
    slider: u8,
    grade: &GradePlan,
) -> Result<RenderedFrame, RenderError> {
    let cache_key = spec
        .cache
        .then(|| frame_key(&mut job, spec, grade, None))
        .transpose()?;
    if let Some(key) = &cache_key
        && let Some(hit) = job.g.cached_frame(key)
        && !(spec.coarse_only && !hit.sharp)
        && hit
            .on_device
            .as_ref()
            .is_none_or(|d| d.usable_with(job.options().gpu.as_ref()))
    {
        job.runs.frame_hits += 1;
        let (scale, device) = (hit.report.scale, hit.report.device);
        let mut frame = (*hit).clone();
        frame.report = job.finish(scale, device, spec.target);
        return Ok(frame);
    }
    let plan = SpotsPlan::of(&mut job, spec, slider)?;
    let mut route = job
        .view_gpu()?
        .map(|gpu| ViewRoute::new(&job, gpu, spec.gpu_priority));
    let done = loop {
        match pass(&mut job, spec, grade, &plan, route.as_ref())? {
            Flow::Done(done) => break done,
            // A device error ended the pass: the frame again, on the CPU only.
            Flow::Cpu if route.is_some() => route = None,
            Flow::Cpu => {
                return Err(RenderError::Image(
                    "This frame can't be rendered: the CPU path gave up.".to_owned(),
                ));
            }
        }
    };
    let (rgba, on_device) = match (done.rgba, route.as_ref()) {
        (Rgba8::Host(rgba), _) => (rgba, None),
        (Rgba8::Device(buffer), Some(r)) => (
            Vec::new(),
            Some(DeviceFrame {
                buffer,
                width: spec.out_w,
                height: spec.out_h,
                gpu: r.gpu_ref(),
            }),
        ),
        (Rgba8::Device(_), None) => {
            return Err(RenderError::Image(
                "This frame can't be shown: it was made on a graphics card the request did not use.".to_owned(),
            ));
        }
    };
    let graph = Arc::clone(&job.g);
    let report = job.finish(done.scale, done.device, spec.target);
    let frame = RenderedFrame {
        width: spec.out_w,
        height: spec.out_h,
        rgba,
        on_device,
        sharp: done.sharp,
        report,
    };
    if let Some(key) = cache_key {
        graph.store_frame(key, Arc::new(frame.clone()));
    }
    Ok(frame)
}

/// What the view needs of the filter: `sigma`, the reach, the Threshold and the frame the colour pass makes.
struct SpotsPlan {
    sigma_px: f64,
    halo: usize,
    t_codes: f64,
    /// The view grown by `halo` on every side.
    read: ViewSpec,
}

impl SpotsPlan {
    fn of(job: &mut Job<'_>, spec: &ViewSpec, slider: u8) -> Result<Self, RenderError> {
        let (fw, fh) = job.final_size()?;
        let long = fw.max(fh) as f64;
        let step = if fw >= fh {
            spec.view_to_final.m[0][0]
        } else {
            spec.view_to_final.m[1][1]
        };
        // The photo's long edge as shown, held to its own at 100 %.
        let shown = if step.is_finite() && step >= 1.0 {
            long / step
        } else {
            long
        };
        let sigma_px = spots::sigma_px(shown.min(long));
        let halo = spots::radius_px(sigma_px);
        let read = ViewSpec {
            out_w: spec.out_w + 2 * halo,
            out_h: spec.out_h + 2 * halo,
            view_to_final: Affine::scale_translate(1.0, 1.0, -(halo as f64), -(halo as f64))
                .then(&spec.view_to_final),
            ..spec.clone()
        };
        Ok(Self {
            sigma_px,
            halo,
            t_codes: spots::threshold_codes(f64::from(slider)),
            read,
        })
    }
}

/// One pass over the view: the colour pass to the node's LogC4 picture and the filter, on the device when it is there.
fn pass(
    job: &mut Job<'_>,
    spec: &ViewSpec,
    grade: &GradePlan,
    plan: &SpotsPlan,
    route: Option<&ViewRoute>,
) -> Result<Flow, RenderError> {
    job.check()?;
    let read = &plan.read;
    let prepared = prepare_view(job, read)?;
    job.check()?;
    let (scale, sharp) = (prepared.scale, prepared.sharp);
    let started = std::time::Instant::now();
    let rr = raster_read(job, read, &[&grade.chain], prepared.photo_grid().as_ref())?;
    if let Some(r) = route.filter(|r| r.stages.color) {
        let (input, _) = prepared.device_input(job, r, grade.chain.uses_photo_position())?;
        let rasters = grown_input(job, r, rr.as_ref(), &[&grade.chain])?;
        // A frame that does not fit one binding is made on the CPU, quietly.
        if input.fits(r) && grown_fits(rasters.as_ref(), r) {
            let film = device_film(job, &grade.chain, rr.as_ref())?;
            let data = device::SpotsJob {
                input,
                chain: Arc::clone(&grade.chain),
                view: (spec.out_w, spec.out_h),
                halo: plan.halo,
                sigma_px: plan.sigma_px,
                t_codes: plan.t_codes,
                background: spec.background,
                output: spec.output,
                rasters,
                film,
            };
            let Some(rgba) = attempt(job, r.run(data, device::spots_job))? else {
                return Ok(Flow::Cpu);
            };
            job.runs.color_passes += 1;
            job.timings.pass_ms += millis(started);
            return Ok(Flow::Done(Done {
                rgba,
                device: ComputeDevice::Gpu,
                scale,
                sharp,
                paper: false,
            }));
        }
        refuse_size(job, &input, rasters.as_ref(), r)?;
    }
    let sampled = sample_routed(job, &prepared, route)?;
    let started = std::time::Instant::now();
    let (rgb, outside) = logc4_cpu(
        job,
        &sampled,
        grade,
        prepared.photo_grid().as_ref(),
        RasterCtx {
            read: rr.as_ref(),
            route,
        },
    )?;
    let (w, h) = (read.out_w, read.out_h);
    let frame = SpotsFrame {
        width: w,
        height: h,
        rgb: &rgb,
        outside: outside.as_deref(),
    };
    let core = Core {
        x: plan.halo,
        y: plan.halo,
        w: spec.out_w,
        h: spec.out_h,
    };
    let shown = spots::shown_plane(&frame, core, plan.sigma_px, plan.t_codes);
    let rgba = paint(&shown, &frame, core, spec.background);
    job.runs.color_passes += 1;
    job.timings.pass_ms += millis(started);
    Ok(Flow::Done(Done {
        rgba: Rgba8::Host(rgba),
        device: ComputeDevice::Cpu,
        scale,
        sharp,
        paper: false,
    }))
}

/// The RGBA8 of the core: the grey of `shown`, the paper where the pixel is outside the photo.
fn paint(shown: &[f32], frame: &SpotsFrame<'_>, core: Core, background: [u8; 3]) -> Vec<u8> {
    let mut rgba = vec![255u8; 4 * core.w * core.h];
    rgba.par_chunks_mut(4)
        .enumerate()
        .for_each(|(k, px)| {
            let (x, y) = (core.x + k % core.w, core.y + k / core.w);
            let out = frame.outside.is_some_and(|o| o[y * frame.width + x] != 0);
            if out {
                px[..3].copy_from_slice(&background);
            } else {
                let q = spots::quantise(shown[k]);
                px[..3].fill(q);
            }
        });
    rgba
}

/// The colour chain over `sampled` on the CPU reference path, to the LogC4 value the plan ends at (no look): f32, interleaved, and
/// the mask of the pixels outside the photo.
fn logc4_cpu(
    job: &mut Job<'_>,
    sampled: &Sampled,
    grade: &GradePlan,
    photo: Option<&SamplerGrid>,
    ctx: RasterCtx<'_>,
) -> Result<(Vec<f32>, Option<Vec<u8>>), RenderError> {
    job.check()?;
    let (w, h) = (sampled.img.width, sampled.img.height);
    let positions = photo_positions_of(&grade.chain, photo, (0, 0));
    let rasters = cpu_view_planes(job, &grade.chain, ctx)?;
    let frame = with_rasters(
        with_photo(
            Frame::planar(w, h, &sampled.img.data)
                .map_err(|e| RenderError::Color(e.to_string()))?,
            &positions,
        ),
        &rasters,
    );
    let mut rgb = vec![0.0f32; 3 * w * h];
    grade
        .chain
        .render_logc4_f32(&frame, Layout::Interleaved, &mut rgb, job.options().threads)
        .map_err(|e| RenderError::Color(e.to_string()))?;
    Ok((rgb, sampled.outside.clone()))
}
