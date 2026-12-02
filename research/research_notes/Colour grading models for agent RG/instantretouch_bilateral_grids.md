# InstantRetouch and the learned bilateral-grid family (checked 2026-12-02)

Method note: primary sources read were the CVPR 2026 paper PDF and supplementary (text extracted locally), the GitHub README and LICENSE, the project page, and arXiv/CVF pages. About 15 tool calls were used, so lineage coverage (2019-2025) is thin. Items marked "Gaps" were not verified.

## Does InstantRetouch exist, and which claims hold?

### Takeaway
It exists and the summary is mostly right. It is a CVPR 2026 paper (Wu et al., arXiv 2606.05071) that distils a Stable Diffusion (InstructPix2Pix-style) editor into a one-step predictor of a 32x32x8 grid of 3x4 affine matrices. It is instruction (text) guided only, not reference guided. Code is Apache-2.0, but no pretrained weights were found.

### Cited Findings
- Title "InstantRetouch: Efficient and High-Fidelity Instruction-Guided Image Retouching with Bilateral Space". Authors Jiarui Wu, Yujin Wang, Ruikang Li, Fan Zhang, Mingde Yao, Tianfan Xue. CVPR 2026, pp. 8216-8226. arXiv 2606.05071, submitted 3 Jun 2026 — [arXiv](https://arxiv.org/abs/2606.05071); [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_InstantRetouch_Efficient_and_High-Fidelity_Instruction-Guided_Image_Retouching_with_Bilateral_Space_CVPR_2026_paper.html)
- Project page openimaginglab.github.io/InstantRetouch (OpenImagingLab, Shanghai AI Lab); code at github.com/OpenImagingLab/InstantRetouch — [project page](https://openimaginglab.github.io/InstantRetouch/); [repo](https://github.com/OpenImagingLab/InstantRetouch)
- CONFIRMED, distillation: a multi-step diffusion teacher (UNet, InstructPix2Pix-style, in the latent space of a pre-trained Stable Diffusion) is distilled into a one-step generator with Variational Score Distillation (DMD-style), plus a CLIP-based prompt-alignment loss and a bilateral loss — [paper PDF](https://arxiv.org/pdf/2606.05071)
- CONFIRMED, grid: the generator outputs a grid Gamma in R^{Hg x Wg x D x 12} of local 3x4 affine colour transforms; a small Guide Net (3 conv layers) makes a full-res single-channel guide map; each pixel slices the grid trilinearly at (x, y, guide) and applies O = A·(r,g,b,1)^T — [paper PDF](https://arxiv.org/pdf/2606.05071); [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- CONFIRMED, geometry preserved by design: only grid parameters are predicted, so content cannot drift; a Laplacian smoothness loss on the grid and an out-of-gamut RGB penalty are used — [paper PDF](https://arxiv.org/pdf/2606.05071)
- CONFIRMED, speed: "4K image processing in just 68ms"; measured 0.065-0.068 s from 720p to 4K. The hardware for the 68 ms figure was not stated in the text I read (open-source baselines ran on 8x RTX 4090) — [paper PDF](https://arxiv.org/pdf/2606.05071)
- PARTLY WRONG on the speedup: the intro says "70-800 times faster", the results section says 70-900x. The paper is inconsistent with itself — [paper PDF](https://arxiv.org/pdf/2606.05071)
- CONFIRMED, natural-language instructions: input is a source image plus text. Training data is about 200K (input, retouched target, instruction) triplets. Inputs were synthesised by a randomised "inverse editing" pipeline (exposure, gamma, white balance, contrast, curves, saturation, shadows/highlights, HSL), targets were curated from public datasets and the web, and instructions were written with Qwen2.5-VL-72B — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- Benchmark iRetouch: 500 before/after pairs from the Adobe Lightroom community; also evaluated on MIT-Adobe FiveK — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- NAME COLLISION: the search tool reported a second "InstantRetouch" (arXiv 2602.17044, Nov 2025, personalised retouching). The arXiv page now titles it "RefRetouch: Personalized Image Retouching without Test-time Fine-tuning" (Weldengus et al., vivo/Zhejiang University). It is a different paper, probably renamed — [arXiv 2602.17044](https://arxiv.org/abs/2602.17044)

### Inferences
- Treat "InstantRetouch" as 2606.05071. The personalised paper is now RefRetouch and should not be confused with it.
- The 0.07 s figure is real but is a claim about the grid-apply and one-step pass on the authors' GPU. It says nothing about Apple silicon.

### Gaps
- Hardware behind the 68 ms figure was not found in the extracted text.
- I did not read the full main-paper appendix tables; the abstract text in the PDF was only partly recovered.

## Reference-image conditioning and what the grid output looks like

### Takeaway
Not conditioned on a reference image. Input is the photo plus a text instruction. The grid is an explicit tensor (32x32x8x12, 98,304 numbers) plus a learned 1-channel guide map, and it is a plain intermediate that can be read out as data.

### Cited Findings
- Adapter output shape is B x Hg x Wg x D x 12, with "Hg = Wg = 32, D = 8"; 12 = a 3x4 affine matrix — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- The adapter is conv-only, with a local path and a global path (FC layers giving a scene summary vector) — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- The guide is a learned function of (r,g,b) (the paper says a learned lookup table; the supplement says a 3-layer conv Guide Net) and is regularised toward input luminance — [paper PDF](https://arxiv.org/pdf/2606.05071); [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- No reference-image input is mentioned in the README (training JSON has "input", "output", "request"). The project page's "Reference" heading is empty — [repo](https://github.com/OpenImagingLab/InstantRetouch); [project page](https://openimaginglab.github.io/InstantRetouch/)
- Grid is linear in the effect: scaling the edit by s (0 = identity, >1 stronger) is possible because the transform is affine — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- The supplement shows regional control by predicting separate foreground/background grids and blending them in coefficient space with a "3D mask splatting" step — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)

### Inferences
- A reference-based use would need a different model (see Hist2Style below) or a pipeline that turns the reference into a text instruction first.
- Grid cells are indexed by (x, y, guide value), so a cell is a local, luminance-banded colour transform. That is the exact object an agent would summarise into masks plus tone curves.

### Gaps
- The guide map's exact form (LUT vs conv net) differs between paper and supplement; I did not resolve it.

## Code, weights, data licences, backbone

### Takeaway
Code is Apache-2.0. I found no released InstantRetouch weights. The teacher is an InstructPix2Pix / Stable Diffusion 1.5 family model whose weight licence was not verified. The paper PDF metadata says CC BY-NC-SA 4.0, which applies to the paper text only. Treat as not shippable without weights anyway.

### Cited Findings
- LICENSE file is Apache License 2.0; the copyright holder is not named in the part read — [LICENSE](https://raw.githubusercontent.com/OpenImagingLab/InstantRetouch/main/LICENSE)
- README: "Initial public release with training and inference pipeline" (2026-03); it links no pretrained weights. Training needs a user-supplied InstructPix2Pix base (`<PATH_TO_IP2P_BASE_MODEL>`), CLIP, and optionally an InstructCLIP checkpoint. Python 3.10, PyTorch, Diffusers — [repo](https://github.com/OpenImagingLab/InstantRetouch)
- The project page links a Hugging Face Space (iimmortall/InstantRetouch); it was paused when fetched and no licence shown. A search found no OpenImagingLab model repo on Hugging Face — [Space](https://huggingface.co/spaces/iimmortall/InstantRetouch); [project page](https://openimaginglab.github.io/InstantRetouch/)
- Paper says it is "built upon a pre-trained Stable Diffusion editor" and follows InstructPix2Pix; student UNet initialised from the fine-tuned teacher; frozen VAE; trained at 512 px — [paper PDF](https://arxiv.org/pdf/2606.05071)
- InstructPix2Pix itself was fine-tuned from the Stable Diffusion v1.5 checkpoint — [InstructPix2Pix repo](https://github.com/timothybrooks/instruct-pix2pix)
- Paper PDF metadata lists CC BY-NC-SA 4.0 (reported by a fetch of the PDF; the paper text, not the code) — [paper PDF](https://arxiv.org/pdf/2606.05071)
- The training set of about 200K triplets is not described as released; it uses web images, Lightroom-community pairs for the benchmark, and a Qwen2.5-VL-72B annotator — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)

### Inferences
- Model size: the student is a Stable Diffusion UNet (order of 10^9 parameters from the SD 1.5 family, from general knowledge; the paper text I read gave no parameter count). This is far from "a few MB" and is not a Rust/Apple-silicon-friendly size.
- Even if weights appear, they derive from SD 1.5 weights (CreativeML OpenRAIL-M, from general knowledge, not verified here) and from web/Lightroom-community data of unclear licence. That is a real obstacle to shipping under Apache-2.0, and the use-based restrictions of OpenRAIL would need review.
- The code is useful as a reference for the slice-and-apply operator and grid regularisers, which are standard and re-implementable.

### Gaps
- Parameter count, weight availability on any host, and the licence of the SD/IP2P base weights used were not verified. The IP2P LICENSE text was not shown by the fetch.

## Working colour space

### Takeaway
The paper does not state a colour space. Everything points to 8-bit display-referred sRGB-like images, so outputs are not directly valid in a scene-referred LogC4 pipeline.

### Cited Findings
- The words "sRGB" and "linear" do not appear in the extracted paper or supplement text (searched). The only colour-space hint is an out-of-gamut RGB penalty on the output — [paper PDF](https://arxiv.org/pdf/2606.05071); [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- Training inputs are synthesised with a photo-finishing pipeline applying gamma, curves and HSL, and targets are retouched web/Lightroom images; evaluation GPT-4o and CLIP read ordinary images — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- Related evidence on HDRNet: its HDR+ model expects "16-bits linear, custom YUV" and gives uncanny colours on sRGB input, so grid models are tied to their training encoding — [hdrnet_legacy](https://github.com/mgharbi/hdrnet_legacy)

### Inferences
- Applying a display-referred affine grid to LogC4 or linear values is invalid. To use it, render Yellowmoon's display-referred preview (ACES 2 SDR, 8-bit), run the model there, and read the grid in that space. The agent would then work with colour deltas in display space and translate them to node settings, not copy the matrices into scene space.
- The 3x4 matrices are only affine in the guide-sliced local sense, so "gain/offset" readings are meaningful only in the training encoding.

### Gaps
- No explicit statement from the authors; only the code (not read in depth) could settle this.

## Open bilateral-grid lineage (output form, size, licence, weights)

### Takeaway
HDRNet (Apache-2.0, pretrained models in the repo) is the only one with clearly open code and weights that I could confirm. The 2026 Hist2Style is the only reference-conditioned grid model found, tiny (1.5M parameters), but its code and weight licences were not stated.

### Cited Findings
- HDRNet, Gharbi et al., SIGGRAPH 2017 (ACM TOG 36(4), 118): predicts a low-res bilateral grid of affine coefficients, sliced by a learned guide — [paper](https://people.csail.mit.edu/hasinoff/pubs/GharbiEtAl17-hdrnet.pdf)
- google/hdrnet: Apache-2.0 LICENSE (template text, no named holder), archived 12 Jun 2024. Pretrained models partly in the repo (local_laplacian_sample), the rest via download.py. Models "might slightly differ" from the paper — [LICENSE](https://raw.githubusercontent.com/google/hdrnet/master/LICENSE); [hdrnet_legacy README](https://github.com/mgharbi/hdrnet_legacy); [search result for archive date](https://www.github.com/google/hdrnet)
- Weights' licence is not stated separately; grid size and network size are not stated in the README — [hdrnet_legacy](https://github.com/mgharbi/hdrnet_legacy)
- A PyTorch reimplementation is MIT but covers only its own code — [search result](https://github.com/ServaboFidem/hdrnet) (licence info came from the search summary, not read directly)
- Joint Bilateral Learning for Real-time Universal Photorealistic Style Transfer (arXiv 2004.10955): predicts affine bilateral grids from a content and a style image (reference-based) — [arXiv](https://arxiv.org/pdf/2004.10955). Licence/weights not checked.
- Hist2Style (Galor et al., Adobe Nextcam + UC Berkeley, CVPR 2026, arXiv 2606.01819): grid (8, 16, 16), each cell a 3x4 affine plus a premultiplied alpha, with per-channel LUTs before and after; style conditioning is the reference's per-channel colour histogram encoded by a 1D CNN; about 1.5M parameters; 0.003 s at 512^2, 0.04 s at 2048^2, 0.1 s at 4096^2 (GPU not named in what I read); trained on synthetic pairs from Unsplash Lite (25K images) edited by Flux Kontext — [arXiv HTML](https://arxiv.org/html/2606.01819)
- Hist2Style code is linked at github.com/dgalor/hist2style; no code licence stated; no weights mentioned; the page itself is CC BY-SA 4.0 (page template) — [project page](https://dgalor.github.io/hist2style/)
- DiffRetouch (AAAI 2025): adds an affine bilateral grid to a diffusion retouching model, with four adjustable attributes (reported via search summary, not read) — [search result](https://adam-duan.github.io/projects/retouch/)
- RefRetouch (2602.17044): style encoded from reference pairs by an asymmetric auto-encoder plus retrieval; outputs images, no code link on the arXiv page — [arXiv](https://arxiv.org/abs/2602.17044)

### Inferences
- A model like Hist2Style (1.5M parameters, a few MB) is the only size class that fits the "few MB, Rust, Apple silicon" constraint. Its grid is small and affine, so a Rust port is simple, but its licence status must be settled with the authors and its training data (Flux Kontext outputs; FLUX.1 Kontext dev has a non-commercial licence, from general knowledge, not verified) raises a weight-licence risk.
- HDRNet-style models can be trained from scratch on our own pairs (for example synthetic pairs from the app's own nodes), which would avoid every upstream licence issue.

### Gaps
- Not covered: 3D-LUT family (AdaInt, SepLUT, NILUT), DeepLPF, other 2019-2025 grid models, and weights/licences for the 2004.10955 style-transfer model. Hist2Style numeric tables and its supplement were not read.

## Using a grid as a recommendation for a node-building agent; fitting parametric controls

### Takeaway
No published work found that decomposes a learned bilateral grid into slider/curve/mask settings. Adjacent white-box work (Exposure, RSFNet, RetouchLLM) predicts interpretable controls directly instead. A grid-to-nodes decomposition would be our own engineering.

### Cited Findings
- Exposure (Hu et al., 2018): reinforcement learning with a GAN chooses a sequence of differentiable filters and parameters; eight linear segments are enough for typical colour curves — [paper](https://arxiv.org/pdf/1709.09602)
- RSFNet (ICCV 2023): predicts filter arguments (saturation, midtones, highlights) together with attention maps for the regions each filter affects — [paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Ouyang_RSFNet_A_White-Box_Image_Retouching_Approach_using_Region-Specific_Color_Filters_ICCV_2023_paper.pdf)
- RetouchLLM (2025): training-free, code-based white-box retouching with vision-language models — [arXiv](https://arxiv.org/html/2510.08054)
- InstantRetouch's own regional-control method blends separate foreground/background grids with a mask lifted into grid space using the guide map — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- The InstantRetouch data pipeline makes its training pairs from the same kind of controls the Corrector exposes (exposure, WB temperature/tint, contrast, tone curves, saturation, shadows/highlights, HSL) — [supplementary](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Wu_InstantRetouch_Efficient_and_CVPR_2026_supplemental.pdf)
- Adobe's RetouchIQ (CVPR 2026) is an agent that retouches by driving tools; named in search results only, not read — [Adobe Research](https://research.adobe.com/news/teaching-an-ai-agent-to-retouch-photos-retouchiq-at-cvpr-2026/)

### Inferences (design ideas, not published results)
- Per-region targets: slice the grid on its (x, y) cells and guide bands; cluster cells by predicted delta (for example k-means on the 12-vector minus the identity) to find a few regions; for each cluster report mean colour change in a perceptual space (Lab/OKLab of display-referred render) as "region should move this way" targets. This is data the agent can read as text.
- Global part: average the grid over all cells at each guide band to get a 1D tone response, then fit it with the Corrector's exposure/contrast/highlights/shadows/black/white or an RGB curve with a few knots. Residual left after the global fit gives the masked corrections.
- Linearity helps: scaling the grid toward identity gives a "strength" dial, so the agent can ask for 50% of the suggested edit.
- The same decomposition could be tested without any model: compute a grid by least squares between the photo and a reference or the agent's own render, then check how well the node graph reproduces it. That gives a metric for the agent loop and does not depend on upstream weights.
- Fit quality can be judged by the display-referred round trip (render with the fitted nodes, compare with the grid output).

### Gaps
- No paper found on fitting sliders/curves to a learned bilateral grid; absence is not proof of non-existence given the limited search.
- Whether InstantRetouch grids are smooth enough to cluster cleanly was not tested; the model is unavailable.
- Runtime on Apple silicon was not measured; a SD-1.5-class UNet in Rust (for example candle or burn) is plausible but heavy, and untested here.

## Claim ledger (from the AI-written summary)
- Exists, CVPR 2026: CONFIRMED.
- Distils diffusion's semantic understanding into one-step prediction of a 3D bilateral grid of local affine transforms: CONFIRMED (VSD distillation).
- Preserves geometry: CONFIRMED (by construction).
- About 0.07 s up to 4K: CONFIRMED as the paper's claim (0.065-0.068 s, 68 ms at 4K); hardware not verified.
- Accepts natural-language instructions: CONFIRMED. Reference-image input: NOT SUPPORTED.
- Weights released: NOT FOUND. Code released under Apache-2.0: CONFIRMED.
- Speedup range: paper says both 70-800x and 70-900x.
- Colour space: not stated.
