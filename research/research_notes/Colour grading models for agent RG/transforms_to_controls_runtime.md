# Turning predicted colour transforms into grading controls, and running such models in Rust on Apple silicon

Research date: 2026-12-02. About 15 tool calls. Most findings come from search snippets or one-page fetches by a small summarising model, not from reading full papers. Items marked (snippet) were not opened. Items marked (unverified) are my own knowledge or inference with no source in this session.

## Methods for fitting parametric controls to a 3D LUT or to before/after image pairs

### Takeaway
No published, open, ready-made "LUT to CDL / sliders" fitter turned up. What exists is (a) the CDL forward model, which is simple and fittable by nonlinear least squares, (b) learned slider regressors tied to Adobe tools, with mostly non-commercial or unstated licences, and (c) one very recent agent paper that goes the other way (parameters to CDL to LUT). The practical route for Yellowmoon is to write its own fitter against its own nodes (a differentiable or derivative-free fit of Corrector parameters to LUT samples).

### Cited Findings
- The ASC CDL model is output = (i*s + o)^p per channel, followed by a saturation step applied equally to all channels. Because of the power term, fitting is nonlinear, so plain linear least squares will not do. — [search summary of CDL references](https://en.wikipedia.org/wiki/ASC_CDL) (snippet; the "nonlinear" remark is the search tool's inference, not a quote from the spec)
- A US patent describes compressing a 3D LUT into a diagonal-coefficient approximation expressed as CDL-style slope/offset/power values. It is the closest published LUT-to-CDL item found; its fitting procedure was not visible. — [US 8847976 (snippet)](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8847976). Patent status and licensing not checked.
- A Hugging Face space (stabilityai/ReSWD) contains `asc_cdl.py` with an `asc_cdl_forward` function (per-channel slope, offset, power, saturation). It could serve as a differentiable forward model for a gradient-descent fit. Licence not checked. — [asc_cdl.py](https://huggingface.co/spaces/stabilityai/ReSWD/blob/main/src/utils/asc_cdl.py) (snippet)
- LumiVideo (arXiv 2604.02409, 2026) is an agentic video colour-grading system: Perception, Reasoning, Execution, Reflection. It uses an LLM with retrieval-augmented generation and Tree of Thoughts search over the colour parameter space. It compiles the deduced parameters into ASC-CDL configurations and also produces a globally consistent 3D LUT. Direction is parameters to LUT, not LUT to parameters. Paper is CC BY 4.0; no code repository was linked on the arXiv page. — [arXiv 2604.02409](https://arxiv.org/abs/2604.02409)
- Neural Photo-Finishing (Princeton/Adobe, SIGGRAPH Asia 2022) models Adobe Camera Raw with a differentiable neural pipeline and supports slider regression, which infers slider settings used to finish a photo. Its style-transfer encoder is trained to predict ACR slider settings from an input image. — [Princeton page](https://light.princeton.edu/publication/neural-photo-finishing/) (snippet). Code and licence not checked.
- Deep Preset (arXiv 2007.10701) scripted Lightroom to make 600,000 training samples from 1,200 images; its network predicts the low-level adjustments behind a retouched reference. — [arXiv 2007.10701](https://arxiv.org/pdf/2007.10701v2) (snippet). Code and licence not checked.
- "Where Does Personalization Reside in Photo Editing?" (arXiv 2611.29307) predicts interpretable Lightroom adjustments (mainly exposure in EV) for one photographer; 3,193 photos from 41 catalogs, data private. Held-out-batch exposure MAE was 0.592 EV for residual prediction against 0.582 EV for the baseline, a non-significant difference. With 4, 8 and 16 same-batch anchor edits, MAE fell to 0.466, 0.457 and 0.453 EV. Six controls extended to thirteen in the appendix. Authors state slider accuracy does not measure aesthetic preference. — [arXiv 2611.29307](https://arxiv.org/abs/2611.29307)
- Measured Sliders (arXiv 2609.05234) defines continuous diffusion-model controls via closed-form differentiable image measurements; on SDXL and FLUX.1-dev it reports lighting-direction rho = 0.995 over 553 prompts. It concerns diffusion generation, not photo grading; no code link was given. Relevant only as an idea: calibrate a control in measured image units. — [arXiv 2609.05234](https://arxiv.org/abs/2609.05234)
- Bychkovsky et al. (MIT/Adobe, FiveK) provide input/output retouching pairs used to learn global tonal adjustments. — [db_imageadjust](https://people.csail.mit.edu/vladb/photoadjust/db_imageadjust.pdf) (snippet)
- LUTBench (arXiv 2611.23113): 91 3D LUTs applied to 5,000 FiveK photos gives 455,000 input-target pairs for text-driven look transfer; 16 methods compared. Paper is CC BY-SA 4.0; code and dataset licence not stated on the page. Useful as a possible local evaluation set of LUT-defined looks. — [arXiv 2611.23113](https://arxiv.org/abs/2611.23113)

### Inferences
- A LUT-to-controls fitter for Yellowmoon is a small optimisation problem: sample the LUT on a grid (or on the user's own photo's pixels), run the node chain forward, minimise error in a perceptual space. Parameters would be fitted in a staged order (white balance and exposure first, then contrast and highlights/shadows, then wheels, then hue-specific Colour Uniform entries) so the result stays readable. Nothing found contradicts this; it is my design inference, not a published method.
- Because the agent already works from measurements (gap tables), the fitted parameters are best presented as a "suggested starting point plus residual map", not a final answer.
- The slider-regression papers are tied to Adobe's pipeline; their output scales (Lightroom units) would not map onto Yellowmoon's controls without relearning, and the one honest accuracy number found (about 0.45 to 0.59 EV exposure MAE for one photographer) suggests slider prediction from a single image is coarse.

### Gaps
- No open implementation of LUT to CDL fitting found. Searches for white-balance/exposure estimation from a LUT and hue-vs-hue / hue-vs-sat curve fitting returned nothing usable.
- Licences and code status of Neural Photo-Finishing and Deep Preset were not checked.
- Full text of LumiVideo, LUTBench, Measured Sliders not read; Measured Sliders and LUTBench may have code links in their PDFs.

## Decomposing spatially varying transforms; explainable and agent-based retouching

### Takeaway
Learned LUT methods (3D LUT bases, SepLUT, ICELUT) are global and fast; spatially varying output is typically a bilateral grid or local affine model, but I found no published method that decomposes such a grid into a few named regions with own corrections. Agent and RL retouching that outputs editable operations is an active area (Exposure 2018, JarvisArt, PhotoArtAgent, MonetGPT, RetouchIQ), but the strongest are tied to Lightroom and several carry non-commercial licences.

### Cited Findings
- Image-adaptive 3D LUTs (Zeng et al. 2020): a small CNN on a downsampled image predicts weights that fuse several learned basis 3D LUTs into one image-adaptive LUT applied at full resolution; trainable with paired or unpaired data. Code: github.com/HuiZeng/Image-Adaptive-3DLUT (licence not checked). — [arXiv 2009.14468](https://ar5iv.labs.arxiv.org/html/2009.14468)
- SepLUT (2022) predicts a 1D LUT and a 3D LUT; the 1D LUT adjusts per-channel brightness and contrast, then the 3D LUT mixes colour. — [arXiv 2207.08351](https://ar5iv.labs.arxiv.org/html/2207.08351). Note the 1D-then-3D split already resembles curves-then-colour controls.
- ICELUT / "Taming Lookup Tables": the CNN that predicts weights takes about 2.15 ms and 230M FLOPs against 0.06 ms and 15M FLOPs for the 3D LUT application; ICELUT is purely LUT-based, about 0.4 ms on GPU. Code: github.com/Stephen0808/ICELUT (licence not checked). — [arXiv 2403.19238](https://arxiv.org/pdf/2403.19238)
- Exposure (Hu et al. 2018): RL agent chooses a sequence of editing operations through differentiable filters, trained from unpaired data. Code under MIT, Python and TensorFlow. Pretrained models for the two artists are not public (request by email). — [GitHub yuanming-hu/exposure](https://github.com/yuanming-hu/exposure)
- JarvisArt (NeurIPS 2025): MLLM agent coordinating over 200 tools in Adobe Lightroom, with an Agent-to-Lightroom protocol and MMArt-PPR10K dataset that includes Lightroom Lua/XMP files. Weights on Hugging Face (JarvisArt/JarvisArt-1208). Licence is "JarvisArt Non-Commercial License v1.0": free for research and personal use, commercial use needs separate permission. Parameter count not stated. — [GitHub LYL1015/JarvisArt](https://github.com/LYL1015/JarvisArt); [NeurIPS page](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4ac4365b98bc242acd5ab974a05c68a8-Abstract-Conference.html)
- PhotoArtAgent (arXiv 2505.23130): vision-language agent analyses the image, reads the histogram, outputs parameters to Lightroom through an API, then reflects and refines over repeated attempts. — [arXiv 2505.23130](https://arxiv.org/abs/2505.23130v1) (snippet). Licence and weights not checked.
- MonetGPT (arXiv 2505.06176): MLLM trained on visual puzzles to learn what each operation does, then plans edit sequences. — [arXiv 2505.06176](https://arxiv.org/html/2505.06176v1) and [Adobe news](https://research.adobe.com/news/adobe-researchers-use-puzzles-to-teach-an-ai-model-to-retouch-photos) (snippet). Licence and weights not checked.
- RetouchIQ (Adobe Research, CVPR 2026): MLLM agent that turns a described look into executable adjustments in editing software; its prompt asks for Lightroom parameter values as Lua. — [Adobe Research](https://research.adobe.com/news/teaching-an-ai-agent-to-retouch-photos-retouchiq-at-cvpr-2026/) (snippet). Weights and licence not checked.
- A CVPR 2026 Findings paper "Intelligent Photo Retouching" (Chen et al.) exists in the CVF supplemental listing; not read. — [CVF supplemental](https://openaccess.thecvf.com/content/CVPR2026F/supplemental/Chen_Intelligent_Photo_Retouching_CVPRF_2026_supplemental.pdf) (snippet)

### Inferences
- These agent papers confirm the Yellowmoon approach (a general agent emitting slider values, then reflecting on the result) has precedent. Their weights are not usable in the shipped app (non-commercial or unclear, and large VLMs). They are usable only as ideas or as local evaluation baselines, consistent with the "research-only weights for local evaluation" rule.
- Since no published region-decomposition method was found, the likely workable approach is the one the POC already used: take semantic masks (object, people, depth, colour range) from existing nodes, and fit one Corrector or Colour Uniform per mask against the predicted transform's local effect. Region choice by clustering the grid's local affine coefficients (unverified, my suggestion) could seed colour-range masks.

### Gaps
- No source on decomposing bilateral grids / local affine models into regions found. HDRNet and bilateral guided upsampling were not searched.
- No 2026 work on "explainable" retouching beyond the agent papers above was verified; licences/weights for PhotoArtAgent, MonetGPT, RetouchIQ unchecked.

## Applying a display-referred LUT or grid in a scene-referred log pipeline

### Takeaway
Little primary documentation was found. The consistent practical message is that display-referred LUTs belong at the end of the chain, not in the scene-referred part, and that using them mid-pipeline causes banding, clipped highlights and lost gamut. Inverse output transforms were not covered by any source I found.

### Cited Findings
- On a Darktable forum thread about LUTs in scene-referred workflow, a reply says LUTs meant for the scene-referred part should be used there, while others are designed for a display-referred workflow and should go after filmic; a user reported posterisation on skin tones. — [discuss.pixls.us](https://discuss.pixls.us/t/lut-3d-module-and-scene-referred-workflow/20224/2) (snippet)
- A log-to-Rec.709 LUT does not improve dynamic range and cannot restore gamut clipped by the smaller gamut; one Premiere user reported a Rec.709 LUT in a wide-gamut sequence made the clip behave like Rec.709. — [Adobe community](https://community.adobe.com/t5/premiere-pro-discussions/does-using-a-lut-on-log-footage-reduce-dynamic-range/m-p/14545792) (snippet; forum, low authority)
- Soft highlight roll-off in display LUTs is the "shoulder" of the S-curve; log encodings themselves have little highlight roll-off. — [xdcam-user](https://xdcam-user.com/2015/12/deeper-understanding-of-log-gamma-experiments-with-a-waveform-display) and [Adobe community](https://community.adobe.com/questions-729/does-using-a-lut-on-log-footage-reduce-dynamic-range-1406597) (snippets; forum-grade)
- A suggested practice is to bypass the output-referred LUT and export a graded log master. — [Adobe community thread](https://community.adobe.com/t5/premiere-pro-discussions/help-with-correcting-s-log-footage-with-luts/m-p/12829937/highlight/true) (snippet)

### Inferences
- Pitfalls that follow from how Yellowmoon's pipeline is built (my reasoning, unverified against sources): a display-referred sRGB grid has only [0,1] input, so values above display white and out-of-gamut colours have no defined output; inverting the ACES 2 output transform to get scene values is only well defined within the display gamut and below the tone-curve ceiling; anything fitted to a display LUT must therefore be fitted after the output transform (on rendered pixels) or through a forward-rendered comparison, not by pulling the LUT back into scene space.
- Safest agent-facing use: render the current graph to display, compare with the LUT-predicted image in display space, and fit controls so that the forward render matches. This avoids any inverse transform.

### Gaps
- No ACES, OpenColorIO or ARRI documentation was fetched on inverse output transform behaviour (OCIO and ACES docs were suggested sources but not reached in the call budget). No primary source for highlight roll-off handling when inverting a display transform.

## Running such models in Rust on Apple silicon

### Takeaway
All four candidate runtimes are permissively licensed (Apache-2.0/MIT) and can load or run models in pure Rust, but none is fully verified here for ViT, diffusion UNets and VQ-VAE on Apple GPUs/Neural Engine. ort (ONNX Runtime) is still a 2.0 release candidate; candle has Metal kernels and ready ViT/SAM/DINOv2/Stable Diffusion examples; tract has a Metal backend; Burn imports ONNX only for a limited operator set.

### Cited Findings
- candle (Hugging Face): dual Apache-2.0/MIT; optimised CPU backend with Accelerate for Macs, CUDA, WASM; repository has `candle-metal-kernels` and `candle-onnx` ("ONNX model evaluation", completeness not stated). Supported models include Stable Diffusion 1.5, 2.1 and XL, SAM, DINOv2 and ViT. — [GitHub huggingface/candle](https://github.com/huggingface/candle)
- candle-coreml: standalone crate bridging Candle tensors to CoreML for macOS/iOS; main use is Apple Neural Engine via ANEMLL models; docs say not all models run on the ANE and it depends on per-component shape and dtype limits. Versions up to 0.3.1 seen. It compares itself with coreml-rs (swift-bridge). — [docs.rs candle-coreml](https://docs.rs/crate/candle-coreml/0.3.1/source/README.md)
- tract (Sonos): Apache-2.0 or MIT (ONNX/TensorFlow proto files excluded); loads ONNX and NNEF; Metal backend (`tract-metal`) and CUDA; nightly benchmarks include Llama 3.2 3B on an Apple M1 Max with Metal; Stable Diffusion 1, 3 and XL examples; used in production by Sonos for wake-word and speech recognition; needs rustc 1.91+. Operator coverage list not shown on page. — [GitHub sonos/tract](https://github.com/sonos/tract)
- ort (pykeio): Apache-2.0 and MIT; wraps ONNX Runtime v1.31.0; API reference points to version 2.0.0-rc.15, not labelled stable. The CoreML execution provider page returned 403, so CoreML support details are unverified here. — [GitHub pykeio/ort](https://github.com/pykeio/ort)
- Burn (Tracel): MIT or Apache-2.0; GPU via wgpu and CubeCL Metal backend; CPU options CubeCL-based Cpu and pure-Rust Flex; ONNX import through `burn-onnx`, which generates Rust code and supports "a limited set of operators"; migration notes refer to Burn 0.22. — [GitHub tracel-ai/burn](https://github.com/tracel-ai/burn)
- mlx-rs (OxideAI, unofficial wrapper of Apple MLX): dual MIT/Apache-2.0 for the versions seen (0.21 to 0.25.x); README says active development; version 0.34.0 exists and its docs.rs build failed; licence of 0.34.0 not confirmed. Other wrappers exist (apple-mlx wrapping mlx-c, MIT; quill-mlx; mlx-rs-burn). — [docs.rs mlx-rs](https://docs.rs/mlx-rs) and [search results](https://lib.rs/crates/mlx-rs). The github.com/mlx-rs/mlx-rs URL returned 404.

### Inferences
- For a small LUT/grid predictor (a few MB, a small CNN plus a LUT application), any of the four would do, and a hand-written Rust forward pass with the project's own GPU kernels is also plausible given ICELUT-style LUT-only designs are about 0.4 ms. For a ViT or diffusion-sized model, candle (examples exist, Metal kernels) and tract (Metal) are the likeliest pure-Rust options; ort with CoreML is the likeliest route to the Neural Engine but its RC status and native ONNX Runtime binary add a distribution burden (unverified).
- Python at run time is excluded by project rules; all of the above satisfy that, but candle-onnx, burn-onnx and tract each cover only part of the ONNX operator set, so a model needs a conversion test before adoption.

### Gaps
- No latency numbers on M-series chips for ViT, diffusion UNet or VQ-VAE in Rust were found. No benchmark post was reached.
- Operator coverage lists for candle-onnx, tract and burn-onnx not found; CoreML EP operator limits not verified; ort stable-release status as of December 2026 not confirmed beyond rc.15 in the README.
- Latest release numbers for candle and Burn not shown on their pages.
