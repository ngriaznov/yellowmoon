# Deep Analog and learned estimators of film-look parameters

Scope note: about 14 tool calls. Most evidence comes from the arXiv HTML page, the GitHub README and the RIT thesis record. I did not read the PDF, which was too large to fetch. The last part of the arXiv HTML page (from character 100000) was read only for the evaluation and limitations sections.

## 1. Does "Deep Analog" exist, and which parts of the claim hold?

### Takeaway
It exists: "Deep Analog: Open-Set Film Emulation with Reference-Conditioned 3D LUTs", Yitong Mu, RIT master's thesis, arXiv 2608.14702 (August 2026). The claim is mostly accurate on architecture but overstated on capability. It is a single-author thesis with no released weights and no usable licence, and FilmAnalyzerNet recovers parameters of the author's own synthetic renderer, not measured film physics. It cannot ship in Yellowmoon, and it should not be treated as a source of validated film estimates.

### Cited Findings
- Paper exists: arXiv 2608.14702, submitted 10 Aug 2026, cs.CV (cross-listed cs.GR, cs.LG, cs.MM). Comments: RIT master's thesis, 24 pages, 13 figures, 6 tables. Sole author is Yitong Mu. — [arXiv abs](https://arxiv.org/abs/2608.14702)
- Thesis record: RIT Computer Science MS, August 2026, advisor Qiuxiao Chen, committee Michael Murdoch and Joe Geigel. No rights statement or code link on the record. — [RIT repository](https://repository.rit.edu/theses/12746)
- Venue: none. This is a thesis posted to arXiv, not peer-reviewed conference work. I found no other venue. — [arXiv abs](https://arxiv.org/abs/2608.14702)
- StyleLUTNet (confirmed): predicts one 3D LUT as a residual from a single reference frame, replacing a fixed bank of blended LUTs. The thesis reports that the blended-bank gate collapses onto one LUT, and an entropy regulariser gains about 1 dB PSNR. It is trained self-supervised on procedurally generated random colour transforms, with no paired film data. — [RIT repository](https://repository.rit.edu/theses/12746), [demo page](https://etonmu-deep-analog.hf.space/static/visualization.html)
- LUT export: 33x33x33, exported as .cube. The demo page also lists .xmp and .costyle. Speed is 5.2 ms at 1080p on an RTX 4060. — [demo page](https://etonmu-deep-analog.hf.space/static/visualization.html)
- Model sizes: StyleLUTNet 82.6M parameters, SwinLUT baseline 28.3M, more than 120M across three networks. The thesis's future work mentions distilling a "71.4M-parameter decoder" for on-device use. These are far above "a few MB". — [demo page](https://etonmu-deep-analog.hf.space/static/visualization.html), [arXiv HTML](https://arxiv.org/html/2608.14702)
- Training data for the colour stage is MIT-Adobe FiveK (3,150 train, 350 test), with random colour-transform pairs. Reported on the 350 test images: naive baseline 21.19 dB / 0.9148 SSIM / 0.5167 LPIPS, colour stage 22.05 / 0.9246 / 0.3080, full pipeline 21.72 / 0.9229 / 0.4161. — [GitHub README](https://github.com/EtonMu/deep-analog), [demo page](https://etonmu-deep-analog.hf.space/static/visualization.html)
- The pixel metrics measure inversion of synthetic transforms, not fidelity to real film. The authors say so: "pixel metrics penalize deliberate grain and halation", and the protocol "tests inversion of synthetic transforms, not fidelity to real emulsion response". — [arXiv HTML](https://arxiv.org/html/2608.14702)
- FilmAnalyzerNet (confirmed in structure): ResNet-18 backbone, 224x224 input, 512-d feature, seven independent MLP heads (512-256-128-out, ReLU, dropout 0.3), 11 scalar outputs. Total parameter count not stated; ResNet-18 alone is about 11M. — [arXiv HTML](https://arxiv.org/html/2608.14702)
- The 11 outputs, with the bounds the paper gives (units not stated, all are renderer-internal and unitless): grain intensity (softplus*0.05+0.005), grain size (softplus*1.5+0.5), luminance-dependence curve a, b, c (unconstrained), halation threshold (0.5 to 0.95), halation radius (softplus*4+2, at least 2), halation intensity (0 to 0.5), halation colour bias (3 channels, sigmoid at render time). That is 2 + 3 + 1 + 1 + 1 + 3 = 11. — [arXiv HTML](https://arxiv.org/html/2608.14702)
- FilmAnalyzerNet training is synthetic: the author's grain and halation renderers are applied with known random parameters to clean images, and the network regresses them (AdamW, lr 1e-4, 50 epochs, about 5% identity pairs). No parameter-recovery error is reported; the paper says its end-to-end results are not a direct parameter-recovery evaluation. — [arXiv HTML](https://arxiv.org/html/2608.14702)
- Renderer: grain = sigma_g * M(L) * G with M(L) = sigmoid(aL^2 + bL + c). Halation = soft-threshold highlights, per-channel blur (radii 1.4r R, 1.0r G, 0.7r B), added back scaled by intensity and a sigmoid colour bias. The author describes this as a differentiable approximation, not a fitted optical point-spread function. The text contradicts itself on where grain is strongest (shadows in section 3.4.3, mid-tones in section 4.9). — [arXiv HTML](https://arxiv.org/html/2608.14702)
- Tone: not learned. A deterministic analyser matches histogram CDFs and black/white points. Highlight roll-off is a hand-set quadratic I' = I(1 - I^2(1 - c)), and the paper says it is not a sensitometric fit. Tone matching is about 85% of latency at 1080p. — [arXiv HTML](https://arxiv.org/html/2608.14702)
- So the claimed three-way split (photometric colour vs optical film physics) is true in structure, but "FilmAnalyzerNet estimates highlight roll-off" is wrong. Roll-off comes from the analytic tone stage, and FilmAnalyzerNet covers only grain and halation. — [arXiv HTML](https://arxiv.org/html/2608.14702), [demo page](https://etonmu-deep-analog.hf.space/static/visualization.html)
- Colour space: not stated. The LUT works on RGB in [0,1] and processing is display-referred. The authors list a scene-referred or log-density reformulation as future work. — [arXiv HTML](https://arxiv.org/html/2608.14702)
- Human evaluation (pilot): 4 imaging professionals, one on the thesis committee. Reference match averaged 3.26/5 (SD 0.94, 120 ratings). Real-or-rendered forced choice was 38/64 correct (59.4%), near the 50% chance rate. Evaluators named white balance/colour accuracy and highlight rendering/halation as weakest. No inferential tests. The demo page and README exclude the user-study material. — [arXiv HTML](https://arxiv.org/html/2608.14702), [GitHub README](https://github.com/EtonMu/deep-analog)
- Further limitations: no film MTF, grain is added over existing sensor noise, images are processed independently (no temporal consistency), the extracted look carries the reference scan's illumination, no quantitative open-set benchmark exists, and the pipeline assumes clean digital input. — [arXiv HTML](https://arxiv.org/html/2608.14702)
- Licence and weights (wrong if "open" was claimed): the GitHub repository is a "source-available research preview" and "not open source". Copyright is reserved with no permission to use, modify or distribute without written authorisation. Pending US patent applications are mentioned and no patent licence is granted. Trained checkpoints are not distributed; the only way to run the model is the hosted Hugging Face Space. — [GitHub README](https://github.com/EtonMu/deep-analog)
- Repo contents: FastAPI app, `training/models/` (PyTorch architecture, LUT operator, physics modules), results and figures. Datasets, checkpoints and user-study material are excluded. The README names no film stocks and does not say where the reference film scans come from. — [GitHub README](https://github.com/EtonMu/deep-analog)
- The Hugging Face Space page showed no licence metadata in the fetched content. — [HF Space](https://huggingface.co/spaces/EtonMu/deep-analog)

### Inferences
- Deep Analog is unusable for Yellowmoon, as code or weights: all rights reserved, patent filings pending, no weights, 80M+ parameters, Python/PyTorch, display-referred. Reading the paper is allowed. Reimplementing a patented method is a legal risk even from the paper alone, so clear it with the owner before copying the design.
- The only transferable idea is the split into separate colour and optics stages. The 11-parameter set (grain intensity and size, luminance curve, halation threshold, radius, intensity, per-channel colour) is a reasonable description of what a Film node might expose, but the numeric values are renderer-specific and have no physical units.
- The thesis cannot give accuracy figures for grain or halation estimation, because none were measured.

### Gaps
- I did not read the PDF, so figures, tables and appendices were not checked, and the description above comes from the HTML text only.
- The LICENSE and PATENTS.md files and MODEL_WEIGHTS.md were not read directly, only summarised by the README fetch.
- The independence of the "two-round user study" statement (demo page) from the pilot evaluation (4 experts) was not resolved.
- I did not check whether the HF Space exposes weights.

## 2. Other models that estimate grain, halation, bloom, tone curve or film look from an image

### Takeaway
Nothing found estimates the full set from a single image with open weights. Grain analysis has one learned model (FGA-NN) that outputs video-codec parameters and has no released code. I found no single-image halation or roll-off estimator. Film-stock datasets and classifiers are thin, and what exists is either non-commercial, unlicensed or unnamed.

### Cited Findings
- FGA-NN (InterDigital; Ameur, Lefebvre, De Lagrange, Radosavljevic; arXiv 2506.14350, June 2025) is described as the first learning-based film grain analysis method producing parameters compatible with a conventional synthesiser. The paper is CC BY-NC-SA 4.0. — [arXiv abs](https://arxiv.org/abs/2506.14350)
- FGA-NN outputs, per colour component, for the FGC-SEI frequency-filtering model: intensity-interval bounds (0-255), a scaling factor per interval (26 classes), a cut-off frequency per interval, and a global Log2Scale (2-5). This is a luminance-dependent grain-strength description (piece-wise by intensity interval). Architecture is a small conv backbone (one conv layer, three residual blocks) with four heads; parameter count not given. — [arXiv HTML](https://arxiv.org/html/2506.14350v1)
- FGA-NN training: 300 random FGC-SEI parameter sets rendered by VFGS onto BVI-DVC and DIV2K clean content. Accuracy is reported only as LPIPS, JSD-NSS and KLD of the synthesised grain, e.g. LPIPS 0.073 on its own test set; there are no parameter-level errors, no inference time and no code release. It scores worse than Style-FG and 3R-INN on FilmGrainStyle740k. — [arXiv HTML](https://arxiv.org/html/2506.14350v1)
- The conventional AV1 grain analysis (Norkin and Birkbeck, DCC 2018) models grain amplitude as a function of brightness, with an autoregressive model estimated in smooth regions only. This is a non-learned route to a luminance-dependent grain strength estimate. — [Norkin DCC 2018](https://norkin.org/pdf/DCC_2018_AV1_film_grain.pdf), as summarised in search results
- Learned grain analysis and synthesis predecessors: Style-FG and 3R-INN (latent or invertible-network grain, with high computational cost per FGA-NN's authors); Ameur et al. 2022 grain synthesis with controllable intensity. Not fetched individually. — [arXiv HTML](https://arxiv.org/html/2506.14350v1)
- Halation and bloom: search found no single-image estimator. The nearest items are single-image lens-flare removal, spatially varying flare PSF models (2025) and the Spencer et al. 1995 glare PSF. A patent describes estimating a halation intensity profile against radial distance from a light source. None are film halation estimators and none was fetched in full. — search results; [Spencer et al. 1995](https://www.cs.cornell.edu/pubs/1995/SSZG95.pdf) (listed in results, not read)
- FilmSet / FilmNet (IJCAI 2023; Li, Chen, Wang, Pun; arXiv 2301.08880): more than 5,000 high-resolution in-the-wild images of three film types; code at github.com/CXH-Research/FilmNet. It learns an image-to-image film style, not parameters. No dataset licence was stated on the arXiv page. — [arXiv abs](https://arxiv.org/abs/2301.08880)
- "CNNs for Style Transfer of Digital to Film Photography" (arXiv 2411.15967): small CNNs for Cinestill 800T with a self-collected paired dataset. The authors report some grain but poor quality, and no halation. Licence not checked. — [arXiv](https://arxiv.org/abs/2411.15967) (via search snippet)
- Video Color Grading via LUT Generation (Shin et al., incl. Adobe Research; arXiv 2508.00548): L-Diffuser generates a 16x16x16 residual 3D LUT conditioned on a reference frame. Trained on Condensed Movie Dataset and Video Harmonization Dataset LUTs. Code is on GitHub, but no licence for code or weights was stated on the page; paper is CC BY 4.0. Model size not stated. — [arXiv HTML](https://arxiv.org/html/2508.00548v1)
- A search for film-stock classification from scanned photographs returned no directly matching paper; the nearest was photographic-paper classification by deep learning (conservators' clusters). — search result only, not verified
- Related non-learned film simulation: spektrafilm (formerly agx-emulsion), Andrea Volpato, simulates negative, print and scan from published manufacturer datasheet data. Halation controls are per-channel Gaussian size and strength fractions; grain is stochastic dye-cloud on the negative. Licence is GPLv3 for code, with profiles and LUTs CC BY-SA 4.0 plus a custom licence. It must not be copied (AGENTS.md rule 1), and its data is not Apache-compatible without separate review. darktable ships a spektrafilm module. — [spektrafilm GitHub](https://github.com/andreavolpato/spektrafilm), [darktable docs](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/spektrafilm/)

### Inferences
- Luminance-dependent grain strength is the one quantity with a real estimator lineage: FGA-NN (learned) and AV1 analysis (classical). Both measure it in the display or video domain on decoded 8-bit content, which differs from a scene-referred LogC4 working space.
- Because a photo reference is a processed still, not a clean film scan, grain, halation and roll-off in it are confounded with the source camera's noise, sharpening, JPEG compression and the photographer's grade. No work I found separates these.
- A classical estimator, for example noise level against luminance in flat patches, could give grain amount without any model, and the same is true for highlight roll-off (tone curve shape from a histogram or CDF match, as Deep Analog's analytic stage does). These need no weights and no licence review.

### Gaps
- No exhaustive 2018-2026 survey. Search coverage on halation, tone-curve and stock-classification estimators was shallow (three searches), so "none found" means not found, not nonexistent.
- FGA-NN, Style-FG, 3R-INN, FilmGrainStyle740k and the 2024 Cinestill CNN paper were not checked for code, weights or dataset licences.
- Reference-based LUT work (NLUT, SA-LUT, NILUT and others turned up in search) was not reviewed here; weights licences are unchecked.
- No camera or "film look" identification model with a stock label set was found.

## 3. Mapping estimates onto Film node controls, and reported accuracy

### Takeaway
No source reports accuracy for mapping image estimates onto a Film node's stock, strength, grain or halation controls. Deep Analog's parameters map conceptually onto grain amount, size and luminance profile and onto halation threshold, radius, strength and tint, but without validated units. Any accuracy would have to be established independently.

### Cited Findings
- Deep Analog's FilmAnalyzerNet parameter-recovery accuracy is not reported. The only end-to-end numbers are pixel metrics on synthetic inversion, which the authors say do not test emulsion fidelity. — [arXiv HTML](https://arxiv.org/html/2608.14702)
- Human judgement of Deep Analog full-pipeline output: mean reference match 3.26/5; real-versus-rendered detection near chance (59.4%). Four evaluators, pilot only. — [arXiv HTML](https://arxiv.org/html/2608.14702)
- FGA-NN reports distribution distances for synthesised grain (LPIPS, JSD-NSS, KLD) and no parameter errors. — [arXiv HTML](https://arxiv.org/html/2506.14350v1)
- spektrafilm exposes halation as per-RGB-channel size (Gaussian sigma) and strength (fraction of light), plus separate scattering size and strength. These match the style of control a physically based Film node is likely to expose. — [spektrafilm GitHub](https://github.com/andreavolpato/spektrafilm)
- Deep Analog's authors list scene-referred reformulation, real film scans with stock metadata, and explicit scanning-stage modelling as future work, i.e. what a mapping to a scene-referred node would need and what is missing today. — [arXiv HTML](https://arxiv.org/html/2608.14702)

### Inferences
- A workable mapping, without any shipped model, is to give the agent measurements it can interpret: noise standard deviation against luminance in flat regions (grain amount and profile), highlight spread around clipped or near-clipped regions (halation radius and tint), and a CDF or tone-curve match between the reference and the photo (roll-off, black lift). Stock choice would come from the agent, from palette and tonal statistics, not from a classifier.
- The Deep Analog parameter list is useful as a checklist of what the agent should be asked to decide, not as a data source. Its numeric ranges (halation threshold 0.5 to 0.95, intensity 0 to 0.5) are renderer-specific and should not be transferred to the Film node.
- Any such estimates should be reported to the agent as recommendations with confidence, because reference stills mix film physics with camera, JPEG and grading effects.

### Gaps
- No published accuracy for single-image estimation of halation, bloom, roll-off or stock choice.
- No evidence on how a recommendation system should weight classical measurements against learned ones; this would need an experiment on public data (per the V1 data rule, no new captures).
- Whether Yellowmoon's Film node has controls matching these parameters was not checked, because I did not read the repository docs.
