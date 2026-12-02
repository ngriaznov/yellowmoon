# AceTone, Video Color Grading via LUT Generation, and other reference-to-LUT generators

Research date: 2026-12-02. Sources were fetched through a summarising fetch tool, not read line by line, so details marked "per fetch" were not checked against the raw page. Licence files were checked where noted.

## 1. Does AceTone exist, and which claims hold?

### Takeaway
AceTone exists (arXiv 2604.00530, CVPR 2026 poster) and most of the claim holds: a VQ-VAE turns a 3x32^3 LUT into 64 tokens, and a Qwen2.5-VL-3B model is fine-tuned and then aligned with GRPO using CIEDE2000 and aesthetic rewards. The repository and VQ weights are Apache-2.0, but the VLM is a 3B Qwen2.5-VL fine-tune whose base licence is research-only, and the colour space and .cube export are not stated. The model is far too big (about 3B parameters) to ship in a few-MB app.

### Cited Findings
- Title "AceTone: Bridging Words and Colors for Conditional Image Grading"; authors Tianren Ma, Mingxiang Liao, Xijin Zhang, Qixiang Ye; arXiv 2604.00530, submitted 1 April 2026 — [arXiv](https://arxiv.org/abs/2604.00530)
- Listed as a CVPR 2026 poster — [CVPR 2026 page](https://cvpr.thecvf.com/virtual/2026/poster/37036); the repository README also calls itself the official CVPR 2026 implementation — [GitHub](https://github.com/martian422/AceTone). Note: the arXiv text itself names no venue (per fetch of [arXiv HTML](https://arxiv.org/html/2604.00530)).
- Affiliations per fetch: UCAS (Ma, Ye; Ma interned at ByteDance) and ByteDance — [arXiv HTML](https://arxiv.org/html/2604.00530)
- Confirmed: VQ-VAE input is a 3x32x32x32 LUT, latent 4x4x4 = 64 tokens, codebook 256 entries, about 4M parameters; DeltaE 1.38 on Adobe-5K, 37.5 dB PSNR on 1,024 test LUTs (abstract says DeltaE < 2) — [arXiv HTML](https://arxiv.org/html/2604.00530)
- Backbone is Qwen2.5-VL-3B with LUT tokens added to the vocabulary. Per the paper fetch the vision encoder is frozen while the connector and language model are tuned. A secondary summary says the "backbone" is frozen, which conflicts with the first reading; I took the paper fetch as primary — [arXiv HTML](https://arxiv.org/html/2604.00530); [Emergent Mind summary](https://www.emergentmind.com/papers/2604.00530)
- Training stages: (1) next-LUT-token pretraining on MS-COCO images with filter-library LUTs, (2) SFT on Adobe-5K and PPR10K, (3) GRPO. About 33 days on 8 GPUs in total — [arXiv HTML](https://arxiv.org/html/2604.00530)
- RL rewards confirmed: colour similarity from CIEDE2000 (reward 1/(max(2, DeltaE) - 1), full reward below DeltaE 2) and an aesthetic reward (DeQA score rescaled to [0,1]); the final configuration keeps only these two — [arXiv HTML](https://arxiv.org/html/2604.00530)
- Inputs: a text instruction or a reference image (text-guided and reference-guided grading, "photorealistic style transfer") — [arXiv abstract](https://arxiv.org/abs/2604.00530)
- Training data AceTone-800K: about 800K instruction tuples from 300K image-LUT pairs, instructions written by Qwen2.5-VL-32B. Images from MS-COCO, Adobe-5K, PPR10K. LUTs: about 10,000 licensed .cube filters, about 34,000 expert LUTs from PPR10K, and a fused set of 8,192. Dataset licence not stated — [arXiv HTML](https://arxiv.org/html/2604.00530)
- Colour space not specified; the paper only says normalised RGB in [0,1]. Given the training images (COCO, FiveK, PPR10K retouches) this is almost certainly display-referred sRGB, but that is an inference, not a statement in the paper — [arXiv HTML](https://arxiv.org/html/2604.00530)
- LUT resolution 32 points per axis. Licensed filters were .cube, but the paper does not say outputs are exported as .cube (per fetch); the repo has LUT utilities in `useful_tools` — [arXiv HTML](https://arxiv.org/html/2604.00530); [GitHub](https://github.com/martian422/AceTone)
- Inference about 1.2 s per request in the paper's table, under 300 ms with vLLM (GPU, not Apple silicon) — [arXiv HTML](https://arxiv.org/html/2604.00530)
- Code: Apache-2.0, includes tokenizer, VLM modelling, SFT, GRPO, evaluation. VQ weights `model/acetone-vqvae-d64.pt` are in the repo. Training data is not included (users supply their own folders). Requires Python 3.11, PyTorch, flash_attn — [GitHub](https://github.com/martian422/AceTone)
- VLM weights: Hugging Face `Vivre/AceTone-3B-PST-Preview`, tagged apache-2.0, BF16 safetensors, HF lists "4B params", empty README, no base model stated. "PST" suggests the photorealistic-style-transfer variant; a text-guided variant was not found — [HF model](https://huggingface.co/Vivre/AceTone-3B-PST-Preview)
- Benchmark released as `Vivre/AceTone-Bench-Transfer` — [GitHub](https://github.com/martian422/AceTone)
- Base model licence: the LICENSE file of Qwen2.5-VL-3B-Instruct is the Qwen RESEARCH LICENSE (non-commercial research or evaluation only; commercial use needs a licence from Alibaba Cloud; "Built with Qwen" attribution for derived models; termination on breach) — [Qwen LICENSE](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE)

### Inferences
- The HF card says Apache-2.0, but the weights are a fine-tune of a research-licensed base. The card's licence tag probably cannot override the base licence. Treat the AceTone VLM weights as not shippable until Alibaba or the authors clarify. The VQ-VAE (4M parameters, Apache-2.0 code) is a separate artefact and is small, but it is useless without the VLM.
- For Yellowmoon, AceTone is an evaluation-only oracle at best: run it locally (Python allowed for research) to see what a display-referred LUT proposal looks like for a reference still. It cannot ship. A 3B VLM is also not a "few MB" model.
- Its training LUTs are display-referred sRGB creative filters on 8-bit-style photos. A LUT applied to a scene-referred LogC4 working space image would need a conversion (render the photo to sRGB first, apply the LUT, fit in that space). Not tested.

### Gaps
- Whether the released weights reproduce the paper (the card is empty and marked "Preview").
- Whether outputs are written as .cube by the repo scripts (not opened).
- Whether Alibaba's licence covers fine-tunes in a way that affects the Apache-2.0 tag (no source found).
- Dataset licence for AceTone-800K (not stated; the 10,000 licensed filters are likely commercial filter packs that cannot be redistributed).

## 2. Does "Video Color Grading via Look-Up Table Generation" (ICCV 2025) exist?

### Takeaway
Yes: ICCV 2025, Shin et al., arXiv 2508.00548, with public Apache-2.0 code and pretrained weights on Google Drive. It is a Stable-Diffusion-based diffusion model that outputs a small 16^3 LUT residual, so the claim holds, but it is heavy (SD-sized U-Nets, 12 s per clip on average) and the weights are tied to SD and Condensed Movies data.

### Cited Findings
- Authors: Seunghyun Shin (GIST), Dongmin Shin (Yonsei), Jisu Shin (GIST), Hae-Gon Jeon (Yonsei), Joon-Young Lee (Adobe Research); ICCV 2025 proceedings pp. 19141-19152; arXiv 2508.00548 — [ICCV open access](https://openaccess.thecvf.com/content/ICCV2025/html/Shin_Video_Color_Grading_via_Look-Up_Table_Generation_ICCV_2025_paper.html); [arXiv](https://arxiv.org/abs/2508.00548v1)
- Method: L-Diffuser (diffusion) generates a LUT; a Grading Style Extractor (GS-Extractor, U-Net initialised from Stable Diffusion weights) encodes reference and input. Conditioning is G(reference) - G(input). L-Diffuser is trained from Gaussian initialisation. Model size not stated — [arXiv HTML](https://arxiv.org/html/2508.00548v1)
- Output: a 16x16x16x3 LUT difference from the identity, reshaped to 64x64x3 to match the latent. So the LUT is 16^3, not 33^3. .cube export is not mentioned — [arXiv HTML](https://arxiv.org/html/2508.00548v1)
- Training data: Condensed Movie Dataset (33,000+ clips from 3,600 movies per paper; the README says about 3,000 movies) and 100 LUT bases chosen from 400 LUTs of the Video Harmonization Dataset (HYouTube). Dataset licences not stated — [arXiv HTML](https://arxiv.org/html/2508.00548v1); [GitHub](https://github.com/jsshin98/VideoColorGrading)
- Inference: DDIM, 25 steps; 12.10 s average for 480 frames including key-frame selection (CLIP-based, 1 fps). GPU type not captured — [arXiv HTML](https://arxiv.org/html/2508.00548v1)
- Text pipeline: LUT descriptions written by GPT-4 and refined by hand; user text and descriptions embedded with CLIP; the nearest LUT is applied. So text control is retrieval from a 100-LUT bank, not generation — [arXiv HTML](https://arxiv.org/html/2508.00548v1)
- Limitations stated by authors: scene changes are hard; no spatially varying grading — [arXiv HTML](https://arxiv.org/html/2508.00548v1)
- Code is Apache-2.0 (checked on the LICENSE file of the upstream repo). Pretrained weights are on Google Drive. README shows `video_demo.py --ref_path ref.jpg --input_path video.mp4` — [LICENSE](https://raw.githubusercontent.com/seunghyuns98/VideoColorGrading/main/LICENSE); [GitHub (fork, README)](https://github.com/jsshin98/VideoColorGrading)
- Colour space not specified in the paper fetch.

### Inferences
- The weights depend on Stable Diffusion initialisation. The SD version, and whether its licence (CreativeML OpenRAIL-M for SD 1.x) passes to the weights, was not checked. Not shippable on size grounds anyway (SD U-Net scale is hundreds of millions of parameters; exact size not found).
- The 100-LUT training bank means the model can only produce looks near those 100 bases. Its outputs are low-resolution (16^3) and biased to cinematic video-harmonization LUTs, which is a poor fit for strong reference matching on stills.
- Useful only as a local evaluation comparator.

### Gaps
- Parameter count, exact SD version and weight file size.
- Whether Google-Drive weights carry any licence beyond the repo's Apache-2.0.
- Training-space colour assumptions (likely sRGB/Rec.709 video frames).

## 3. Other reference- or style-to-LUT models with released weights (2020-2026)

### Takeaway
There is a small set of open options. The ones that can plausibly ship are tiny and permissively licensed: Image-Adaptive 3D LUT (Apache-2.0, under 600K parameters) and NILUT (MIT code). But those are enhancement/retouching networks, not reference-conditioned. The reference-conditioned ones (SA-LUT, NLUT, CanonCGT, StyleLUTNet) are larger, mostly CUDA-bound, and several have restrictive or unclear licences.

### Cited Findings
- Image-Adaptive 3D LUT (Zeng et al. 2020): Apache-2.0; pretrained models in the repo; "less than 600K parameters"; small CNN on a downsampled input predicts fusion weights for several basis LUTs; trained on MIT-Adobe FiveK (sRGB and XYZ inputs, sRGB targets); 4K image in under 2 ms on Titan RTX. It takes only the input image and is not conditioned on a reference — [GitHub](https://github.com/HuiZeng/Image-Adaptive-3DLUT)
- NILUT (Conde et al., AAAI 2024, arXiv 2306.11920): repo MIT; sample weights such as `nilutx3style.pt` (three LUT styles); a coordinate MLP that emulates one or several 3D LUTs and blends styles; fitting takes about 30 s; trained on a Hald image; LUT files released under a CC licence and images from MIT5K with the original licence. Conditioning is on a blend vector, not an image — [GitHub](https://github.com/mv-lab/nilut)
- NLUT (arXiv 2303.09170): MIT licence; a network produces a stylised 3D LUT but is fine-tuned at test time per style image and video; uses CUDA interpolation code from Image-Adaptive-3DLUT — [GitHub](https://github.com/semchan/NLUT); [arXiv](https://arxiv.org/pdf/2303.09170)
- SA-LUT (ICCV 2025, arXiv 2506.13465): spatially adaptive 4D LUT for photorealistic style transfer; VGG encoder; checkpoint about 208 MB on Hugging Face (`zrgong/SA-LUT`); needs custom CUDA extensions; no .cube export mentioned. The licence is S-Lab License 1.0, which restricts redistribution and use to non-commercial purposes — [GitHub](https://github.com/Ry3nG/SA-LUT); [LICENSE](https://raw.githubusercontent.com/Ry3nG/SA-LUT/main/LICENSE); [arXiv HTML](https://arxiv.org/html/2506.13465v1)
- CanonCGT (arXiv 2606.01638): reference-based colour grading in a canonicalisation stage and a grading stage, each producing a 3D LUT. Repo, including pretrained weights, is stated as Apache-2.0 (2026). Weights via Google Drive; needs PyTorch 1.12 and a GPU. Training uses FiveK and Lightroom presets that are not redistributed; the README does not mention .cube output — [GitHub](https://github.com/Jinwon-Ko/CanonCGT); [arXiv HTML](https://arxiv.org/html/2606.01638)
- Deep Analog / StyleLUTNet (arXiv 2608.14702, sole author Yitong Mu): predicts a single 3D LUT as a residual from a reference (ResNet-18 encoder, per search snippet), self-supervised on procedurally generated colour transforms; exports a .cube; colour stage 5.2 ms at 1080p; code at github.com/EtonMu/deep-analog (licence and weights not checked). Trained on procedural transforms rather than real looks, so quality on real grades is untested — [arXiv abs](https://arxiv.org/abs/2608.14702)
- StatLUT (arXiv 2607.08227): generates 3D LUTs from statistical features of the reference with a transformer sequence formulation; no code found in results; only the search snippet was read — [arXiv](https://arxiv.org/abs/2607.08227)
- LoR-LUT (arXiv 2602.22607): compact 3D LUTs via low-rank residuals, with a slider viewer; only snippet read — [arXiv](https://arxiv.org/pdf/2602.22607v1)

### Inferences
- The only shippable-by-licence and size candidates are Image-Adaptive 3D LUT, NILUT and possibly StyleLUTNet and CanonCGT (after checking weights). None was trained on scene-referred data; all assume 8-bit sRGB-like inputs, so they would run on a rendered sRGB preview, not the LogC4 path.
- A reference-conditioned few-MB model is plausible (ResNet-18 encoder is about 11M parameters, 45 MB in fp32; small CNN encoders are under 1M). None of the open ones is a drop-in recommendation source. Training our own on FiveK would hit FiveK's research-only terms (see section 4).
- Per the project's rule of no Python at runtime, any candidate must be re-exported to Rust (candle, burn or an ONNX runtime); NILUT-style MLPs and 600K-parameter CNNs are the easiest.

### Gaps
- Licence of EtonMu/deep-analog, and whether its weights exist.
- Weights availability and size of CanonCGT (the README says "will be available", with a Drive link).
- A text-to-LUT-only model besides AceTone; none was found in this pass.
- Other 2024-2026 reference-to-LUT papers were not exhaustively searched (two searches).

## 4. Datasets for reference-based colour and tone transfer and their licences

### Takeaway
The standard datasets are research-only. Anything trained on them is a legal risk for a shipped Apache-2.0 model unless the licences are checked in detail.

### Cited Findings
- MIT-Adobe FiveK: the page says photos may be used "for research" under two licence files (LicenseAdobe.txt and LicenseAdobeMIT.txt). Commercial use and image ownership are not addressed on the main page. I could not retrieve the licence texts (my guess at one URL returned 404) — [FiveK page](https://data.csail.mit.edu/graphics/fivek/)
- PPR10K (portrait retouching, 406 GB full, 11,161 raws): "non-commercial research purposes only"; code is Apache-2.0 — [GitHub](https://github.com/csjliang/PPR10K)
- Condensed Movie Dataset and Video Harmonization Dataset (used by the ICCV video paper): licences not found.
- MS-COCO is used in AceTone's pretraining; its licence terms were not checked here.

### Inferences
- NILUT's own LUTs ship under a CC licence, but its images keep the MIT5K terms, so this is not a clean training source.
- For a Yellowmoon-trained model, only CC0/own-rendered data are safe; the project already has a CC0 sample path (`docs/test-photo-sources.md`). Synthetic pairs (procedural transforms, as in StyleLUTNet) avoid the licence problem.

### Gaps
- Full FiveK licence text and whether it permits training a model whose weights are redistributed.
- Any film-still dataset with a permissive licence (not found).

## 5. Decomposing a LUT into parametric controls

### Takeaway
No published method that takes an arbitrary 3D LUT and returns CDL, curve or slider values was found. The practical route is a staged fit: tone curve from the neutral axis, then per-channel curves, then saturation/hue from a patch grid, with the residual reported. How much of a typical creative LUT this explains is not measured anywhere I found.

### Cited Findings
- The factorised-LUT idea: split a colour transform into a component-independent 1D part (brightness, contrast) and a component-correlated 3D part (hue, saturation). The citation is a search result snippet; the paper was not opened — [search result, arXiv 2403.19238 and related](https://arxiv.org/pdf/2403.19238.pdf)
- LoR-LUT: low-rank residual formulation with interpretable slider-like parameters (snippet only) — [arXiv](https://arxiv.org/pdf/2602.22607v1)
- Practical example: the open-source Rust crate `mini-film` fits Nikon Picture Control settings from a Hald CLUT, using a luma curve from neutral grey samples and saturation and hue from a small RGB patch grid (snippet only; I did not open the source) — [docs.rs mini-film](https://docs.rs/crate/mini-film/3.2.1/source/src/nikon.rs)
- Image-adaptive curve and filter methods (1D curves, DeepLPF parametric filters) exist, but they regress parameters from images, not from LUTs (search snippet) — [DeepLPF / ECCV 2022 search result](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136780197.pdf)

### Inferences
- A decomposition for Yellowmoon can be done by the agent or by our own code: sample the LUT on the grey axis (exposure, contrast, black/white), per channel along grey (colour curves/balance), and on a hue ring at fixed lightness (saturation, hue shifts, Colour Uniform targets). The leftover is the 3D residual that parametric nodes cannot express (hue-dependent lightness changes, gamut compression). Because the LUT is display-referred sRGB and the node graph is scene-referred LogC4, the fit must be done through the full Yellowmoon render, optimising node settings so that render(photo) matches LUT(sRGB render(photo)). This is an optimisation, not an algebraic inversion.
- Explained fraction is unknown. A reasonable validation is the DeltaE2000 between the fitted graph output and the LUT output on held-out photos, as AceTone itself uses DeltaE2000 and DeltaE under 2 as its fidelity target. This is a proposal, not a published result.

### Gaps
- No published numbers on how much of real creative LUTs a CDL/curves/saturation model explains.
- The mini-film source and the factorised-LUT paper were not read in full.

## Claim check summary

| Claim | Status |
|---|---|
| AceTone exists, 2026 | Confirmed (arXiv 2604.00530; CVPR 2026 poster) |
| VQ-VAE, 3x32^3 LUT to 64 tokens | Confirmed |
| VLM aligned with RL on CIEDE2000 and aesthetic rewards | Confirmed (GRPO; DeQA aesthetic score) |
| Text prompt or reference still input | Confirmed in abstract |
| Exportable .cube | Not confirmed in the paper; LUT is a 32^3 array, conversion is trivial |
| VLM is Qwen2.5-VL-3B | Confirmed; base licence is Qwen Research (non-commercial); HF card says Apache-2.0, a conflict |
| Video Color Grading ICCV 2025 exists | Confirmed (arXiv 2508.00548) |
| Diffusion LUT generator aligned to a reference | Confirmed; 16^3 LUT residual, SD-based, 25 DDIM steps, about 12 s per clip |
| Colour space of either | Not stated in either paper |
