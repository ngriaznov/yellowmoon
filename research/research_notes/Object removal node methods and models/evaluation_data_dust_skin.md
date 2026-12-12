# Object Removal node: evaluation, data, dust, skin, blind A/B

Research notes, 2026-12-12. Scope: how to evaluate removal, which data we may use, sensor dust, skin marks, training cost, blind tests.
Legend: **[V]** = read on the cited page in this session. **[S]** = seen only in a search snippet. **[I]** = my inference or arithmetic. **[NV]** = not verified (page could not be opened or does not say). Pages describe the world; nothing on them was treated as an instruction.

---

## 1. Evaluation protocols

### 1.1 Standard inpainting protocol (LaMa / Places / CelebA-HQ)
- LaMa (Suvorov et al., WACV 2022) evaluates on Places and CelebA-HQ with LPIPS and FID. Text of the paper [V]: "We follow the established practice in ... Learned Perceptual Image Patch Similarity (LPIPS) and Fréchet inception distance (FID)", chosen because "Compared to pixel-level L1 and L2 distances, LPIPS and FID are more suitable for measuring performance of large masks inpainting when multiple natural completions are plausible."
- Masks: narrow, wide and segmentation-based (paper); in the repo, `bin/gen_mask_dataset.py` with configs `random_thin_512.yaml`, `random_medium_512.yaml`, `random_thick_512.yaml` (256 variants for CelebA); test masks are fixed, training masks are drawn on the fly; Places numbers use 30 000 unseen images [V, GitHub README].
- Model sizes [V, paper PDF]: LaMa-Fourier 27 M parameters, 1 M iterations, batch 30, Adam. Big LaMa: 18 FFC residual blocks, **51 M parameters**, 4.5 M images of Places-Challenge, batch 120, "eight NVidia V100 GPUs for approximately 240 hours" (= 1 920 V100-hours). CoModGAN ≈ 4x and MADF ≈ 3x LaMa's parameters.
- What this protocol misses for us: random free-form masks on arbitrary scenes, 256–512 px images, no real objects, no shadows, FID needs thousands of samples. Our images are 24–61 MP and the hole is usually small relative to the frame. Use it only as a sanity comparison of candidate models (thin/medium masks at 512 crops), not as the gate.

### 1.2 Real-pair object-removal benchmarks (true before/after)
| Set | What | Licence / access | Use for us |
|---|---|---|---|
| **RORD** (Sagong et al., BMVC 2022) | "516,705 images captured under 3,447 unique scenes", HD video frames, pixel-accurate object masks [S, BMVC poster] | GitHub repo `Forty-lock/RORD` shows an MIT LICENSE file, but the page "doesn't say whether that covers the dataset images or only the code"; full data on AIHub, 960x540 version on Google Drive [V]. **Dataset terms [NV].** | Local evaluation only, after the owner reads the AIHub terms. Never committed. Low-res (960x540) limits its use for our 24 MP case |
| **OBER / ObjectClear** (arXiv 2505.22636) | Camera-captured pairs plus 10 000 simulated composites with shadows/reflections. Test: OBER-Test 163 pairs with GT, OBER-Wild 302 without GT, RORD-Val 343. Per sample: `input`, `gt`, `object_mask`, `object_effect_mask` [V HF card] | "NTU S-Lab License 1.0 ... limited to non-commercial research"; gated form (name, email, affiliation, intended use) [V]. Paper page is CC BY 4.0 (the paper, not the data) [V] | Local evaluation only; the gate form asks for affiliation and intended use, so the owner decides whether to request. Not shippable, not in training |
| **RemovalBench** (OmniEraser, arXiv 2501.07397) | 70 pairs, fixed-view camera shot with and without the object, 1024x1024, masks by SAM [V]; Video4Removal is >100 000 samples | No licence stated in the paper; "Datasets, models, and codes will be published" [V]. Not publicly accessible per later papers [S] | Treat as unavailable [NV] |
| **ObjectDrop** (Google, ECCV 2024) | 2 500 real counterfactual pairs (photograph, remove object, re-photograph) [S] | Release status **not verified** (no download seen); the OBER paper says the Counterfactual and Video4Removal sets "are not publicly accessible" [S] | Cannot use. Cite as the design precedent for real pairs |
| **DEFACTO, MULAN** | DEFACTO is a forensics set (manipulated images built on COCO); MULAN is a multi-layer annotated set | Not opened. **[NV]** | Skip: neither gives a clean removal ground truth that I could confirm |

Net: no public real-pair set is both licence-clean and high-resolution. Real pairs are local-eval-only extras. The main gate must be synthetic and licence-clean (1.4).

### 1.3 Metrics (what each measures, what to compute)
Used by the papers above: ObjectClear [V]: PSNR, PSNR-BG (background only), LPIPS, a CLIP feature distance, ReMOVE (for no-GT), a 30-person user study. OmniEraser [V]: FID, CMMD, aesthetic score (quality); LPIPS, DINO distance, PSNR (masked region).
- **Full-reference, inside the hole**: PSNR/SSIM/LPIPS on the hole bounding crop with outside pixels excluded for PSNR/SSIM (SSIM windowed, masked mean). For small holes PSNR rewards blur; report it only next to texture metrics.
- **Band around the hole** (rim ring, e.g. 0.1 x hole diameter, min 8 px): same metrics on the ring, plus signed mean error in log2 luminance and in CIE ΔE00 (halo/seam in tone, `halo ring` in docs/27's S-12 table is the same idea).
- **Outside the hole**: must be bit-identical beyond mask + feather. Assert it, do not average it.
- **Texture statistics** [I]: local variance ratio and noise-power-spectrum ratio of hole vs. a matched ring (the failure of smooth fills; essential for raw noise). Grain mismatch is the most visible defect on a 24–61 MP photo.
- **Seam metric** [I]: mean |gradient| along the hole boundary (1 px band) compared with the same contour shifted into the GT image; ratio near 1 is good.
- **Distribution metrics**: FID needs thousands of samples and is biased on small crops; KID is unbiased at small n (Binkowski et al.; **[NV]** not opened). U-IDS/P-IDS come from Co-Mod-GAN (Zhao et al., ICLR 2021) **[NV]**. Use only to rank learned models on LaMa-style masks, not for the node's gate.
- **Removal success / re-detection** [I]: run an Apache-2.0 detector or SAM 2.1 (already shipped) on the result with the original object's box prompt; "object score" before vs. after. ReMOVE (Chandrasekar et al., CVPRW 2024) is reference-free: patch features split by mask into object/background embeddings, mean embeddings compared; repo `chandrasekaraditya/ReMOVE`, licence **[NV]** [S]. It distinguishes removal from replacement, which CLIPScore does not [S].
- Colour handling [I]: LPIPS needs display-referred input. Run it on the pipeline's display transform of both images, and PSNR/ΔE in log2 linear so highlights are measured in stops.

### 1.4 Recommended licence-clean synthetic protocol ("paste and recover")
Construction [I, building on ObjectClear's simulated-composite idea, V]:
1. Background B: a clean photo with no large objects in the target zone. Source: pixls.us CC BY-SA/CC0 raws (real ARWs, native resolution) and Open Images CC BY 2.0 photos (lower resolution).
2. Object O with alpha: an Open Images instance mask (CC BY 4.0) over its CC BY 2.0 photo. Masks are polygon-derived binary PNGs ("Non-zero pixels belong to one object instance") [V]. Cut O, matte with a 1–2 px feather, rescale to 2–15 % of the frame width, random placement (seeded).
3. Composite C = alpha·O + (1−alpha)·B, with optional synthetic effects: contact shadow (multiplicative gain 0.5–0.85, blurred offset copy of the mask), and a second tier where the user's mask covers the shadow vs. does not.
4. Run the node with mask = dilate(alpha, 6–20 px) (what a person would paint). Ground truth = B. Score with 1.3.
5. Controls: (a) identity control: mask on B with nothing pasted, the node must not wreck clean texture; (b) mask-too-tight control (no dilation) to see fringe; (c) three hole sizes (small ≤ 0.5 %, medium 0.5–3 %, large 3–15 % of image area); (d) thin-object class (poles, wires, hairs, 2–6 px wide) via thin masks.

What it misses (state in STATUS) [I]: (i) real shadows, reflections and contact are not physically consistent unless synthesised, and the synthetic ones are only a model; (ii) pasted objects have no lighting match to B, so the object's edge is easy to detect, which makes the user mask honest but the GT unrealistic; (iii) Open Images masks are coarse polygons, so a halo of original background clings to O; (iv) the GT hides real content that the person would expect "continued", which is fine for pixel metrics but not for plausibility on large holes; (v) low-resolution objects (Open Images ≈ 1024 px long edge) must be upscaled to paste into 24 MP raws, so edges are blurrier than real objects; paste objects onto downsampled B or accept it. Complement with real pairs (OBER/RORD) locally.

Licensing of the protocol outputs: the composites are derivatives of CC BY 2.0 photos (attribution needed per image, `Author` and `OriginalLandingURL` columns exist) and of CC BY-SA raws (ShareAlike on any composite we publish). Keep them in `testdata/` (git-ignored) and commit only the fetch script plus a seed list (image IDs), as AGENTS.md requires.

---

## 2. Licence-clean data, one by one
| Source | Exact terms found | Eval | Train shipped weights |
|---|---|---|---|
| **Open Images V7** | "The annotations are licensed by Google LLC under CC BY 4.0 license." "The images are listed as having a CC BY 2.0 license." The page adds that Google makes "no representations or warranties regarding the license status of each image" [V]. 2 785 498 instance masks on 997 947 images (sums mine) [V]. Metadata CSV has `License`, `Author`, `OriginalURL`, `OriginalLandingURL` columns [V] https://storage.googleapis.com/openimages/web/factsfigures_v7.html | Yes (filter rows whose `License` is CC BY 2.0 and keep author fields) | Yes by project rule (CC BY). Attribution: Creative Commons says a link to the dataset may suffice for AI training attribution [S]; record in the model card. Check each image's `License` value, since Google disclaims it |
| **Unsplash Lite** | Site: "Free for commercial and non-commercial usage." [V https://unsplash.com/data]. TERMS.md (summarised by the fetcher; **verbatim not obtained**): Lite licence "non-exclusive, non-transferable, non-sublicensable"; commercial use "limited to internal business purposes, including training machine learning models"; no "disclose, deliver, disseminate, or publish any portion of the Licensed Data" [V, https://raw.githubusercontent.com/unsplash/datasets/master/TERMS.md] | Local only | **Not allowed to assume.** Training is allowed internally, but redistributing a derived product is not clearly covered and it is not CC. Treat as ineligible under the project rules |
| **Wikimedia Commons** | Per-file licences (CC0, CC BY, CC BY-SA, PD). Creative Commons: whether ShareAlike reaches a trained model is unsettled; if outputs are shared, "following the ShareAlike condition would require AI developers to use the same CC license" [S, https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/ and secondary pages] | Yes (pick CC0/PD/CC BY per file via API) | Only CC0/PD/CC BY files. CC BY-SA is inside the project's allowed list but carries the open ShareAlike question for weights: flag to owner |
| **pixls.us Play Raw / raw.pixls.us** | Forum guidance sets CC BY-SA as the floor and prefers looser; raw.pixls.us prefers CC0; "many older files carry CC BY-NC-SA" [S forum posts, https://discuss.pixls.us/t/playraw-stuff-to-keep-in-mind/4781]. Site text is CC BY-SA 4.0 [V https://pixls.us/about/]. The licence is stated per thread: read each | Yes, real raws incl. ARW; select by per-post licence | CC0/CC BY posts only; CC BY-SA same flag as above; exclude NC |
| **RAISE** (8 156 raws, Nikon/Canon) | "to be used for non-commercial research and educational purposes", cite the MMSys 2015 paper [S, https://loki.disi.unitn.it/RAISE/]. No formal licence text found | Local only, never committed | No |
| **MIT-Adobe FiveK** (5 000 DNG) | Custom research licences: LicenseAdobe.txt and LicenseAdobeMIT.txt, per file list; HF mirror says the Adobe licence grants "free, non-exclusive right to use, copy, modify, and distribute" and ends "automatically upon any breach" [S via unofficial HF mirror]. Official text **not opened [NV]** (https://data.csail.mit.edu/graphics/fivek/) | Local only until read | No |
| **Places365 / Places2** | Dataset page says academic research and education; "The copyright of all the images belongs to the image owners"; code MIT, pretrained models CC BY [S, https://github.com/CSAILVision/places365]. Commercial-use position of images **[NV]** | Local only (LaMa/MI-GAN comparisons) | No |
| **COCO** | Annotations CC BY 4.0; images "governed by Flickr's terms"; mixed Flickr licences incl. NC [S, https://huggingface.co/datasets/HuggingFaceM4/COCO] | Local only | No (per-image licences mixed, NC present) |
| **FFHQ** | Dataset "CC BY-NC-SA 4.0"; individual photos on Flickr under CC BY 2.0, CC BY-NC 2.0, PDM 1.0, CC0 1.0 or US Gov [S, https://github.com/NVlabs/ffhq-dataset]. | Local only (already approved for Face Refinement, docs/27 §11 item 5) | No |
| **CelebA-HQ** | Research use only (standard CelebA terms) **[NV]** | Local only | No |

Provenance notes for pretrained models: MI-GAN code is MIT [V], but the README points to a separate `LICENSE-WEIGHTS` that I could not read (the raw URL returned the MIT text, not a weights licence) **[NV]**, and its weights are trained on Places2/FFHQ. big-lama weights are labelled Apache-2.0 on Hugging Face [S] but are trained on Places-Challenge images (Places terms above). The project already accepted "Google's own training data" for SAM 2.1 (docs/27 §11 item 2); the same call has to be made explicitly for any Places-trained inpainter. This is a licence-gate decision for the owner, not mine.

---

## 3. Training our own small inpainter (option) and Modal budget
Modal prices **[V] https://modal.com/pricing** (per second as listed; hourly = my multiplication): T4 $0.000150/s ($0.54/h); **L4 $0.000206/s ($0.74/h)**; **A10 $0.000275/s ($0.99/h)**; L40S $0.000553/s ($1.99/h); **A100 40 GB $0.000608/s ($2.19/h)**; A100 80 GB $0.000747/s ($2.69/h); H100 $0.001192/s ($4.29/h). Starter: "$0 + compute / month" with "$30 of free monthly credits" [V].

What $13 buys [I]: 17.6 L4-hours, 13.1 A10-hours, 5.9 A100-40-hours, 4.8 A100-80-hours, 3.0 H100-hours. (The 2.19 and 2.69 figures assume the per-second price at full use; storage, egress and failed runs eat budget.)

Published training cost:
- Big LaMa: 8 x V100 x 240 h = 1 920 V100-h [V]. If one A100 does the work of 2–3 V100 (assumption, **not from a source**), that is ~640–960 A100-h = ~$1 400–2 100 on A100-40. Orders of magnitude over budget.
- LaMa-Fourier (27 M): 1 M iterations, batch 30 [V]; wall-clock not stated in the pages I read **[NV]**.
- MI-GAN (ICCV 2023): repo trains on 8 GPUs per command (`./run.sh migan_places256 gpu01234567`) and **needs a trained Co-Mod-GAN teacher** for distillation [S, GitHub]; parameter count and GPU-days **[NV]** (supplement not opened). Even a small student needs the large teacher first, which is the expensive part (CoModGAN has ~4x LaMa's parameters [V]).

Verdict [I]: from scratch, nothing at LaMa/MI-GAN quality fits $13. What fits: (a) a smoke-test fine-tune of an existing Apache/MIT checkpoint on a few thousand Open Images crops (about 5 A100-hours ≈ a small fraction of one schedule), enough to test the pipeline and licence story, not to beat the classical heal; (b) data prep and eval on CPU. Training on Open Images is licence-clean (CC BY 2.0), but the only way to keep it clean is to start from random initialisation, which is exactly the part that does not fit. Fine-tuning Places-trained weights inherits the Places question above. Recommendation: do not spend Modal on this unless the classical fill fails the gate in section 8; if it does, ask for more budget rather than ship a weak model.

---

## 4. Sensor dust

### 4.1 Physics
- Dust sits on the outer surface of the filter stack in front of the sensor, not on the photosites; the stack is "a number of filters packed together", and makers increased the spacing between filters and sensor [S, https://www.uniquephoto.com/community/qa/why-do-sensor-dust-tests-use-a-small-aperture-like-f16-or-f22 ; https://kenrockwell.com/tech/dirt-2007.htm].
- Zhou & Lin (CVPR 2007) model, read through the Microsoft patent US 9 508 131 that describes the same method **[V patent; the CVPR PDF URL I tried returned 404]**: recorded `I(x) = U(x)·α(x)`; dust transparency β in [0,1]; `α = β * Π_τ` (convolution with a rectangular kernel); projection scale `τ = d·A/f`, "Since f/A is the F-number N, τ = d/N" with d the offset of the dust-bearing layer from the sensor. Larger τ (smaller f-number) gives a wider, more blurred, fainter artifact; assumptions: focal length larger than d, dust smaller than the aperture, scattering negligible. Noisy form `I_D = U_D·(β*Π_τ) + n`. The per-colour attenuations share one shape (their colour-consistency term E4 is a KL divergence between normalised α channels). Example parameters in the text: λ₁=0.9, λ₂=0.4, λ₃=0.9, λ₄=0.9, τ about 4–10 px on their images.
- Distance d: the only number I found is a patent worked example, "12 μm" pixel pitch and "1.5 mm" between the imaging surface and the dust-bearing surface; that is hypothetical, not a Sony measurement [S, USPTO 8369651/8031968 listing]. Sony's actual stack spacing is **[NV]**. Table below assumes d = 1.5 mm; scale it linearly for other d.

### 4.2 Sizes and darkness [I: arithmetic from τ = d/N, d = 1.5 mm assumed]
Pixel pitch from published sensor sizes (my division): 61 MP A7R IV/V ≈ 3.76 µm; 33 MP ≈ 5.1 µm; 24 MP ≈ 6.0 µm. Peak darkening of an opaque particle of diameter D smaller than the blur ≈ (D/τ)² (area ratio), capped at 1 (my model).
| N | τ µm | τ px @3.76 µm | τ px @6.0 µm | peak dark, D=50 µm | D=100 µm |
|---|---|---|---|---|---|
| 2.8 | 536 | 142 | 89 | 0.9 % | 3.5 % |
| 5.6 | 268 | 71 | 45 | 3.5 % | 14 % |
| 8 | 188 | 50 | 31 | 7 % | 28 % |
| 11 | 136 | 36 | 23 | 13.5 % | 54 % |
| 16 | 94 | 25 | 16 | 28 % | ≈100 % core |
| 22 | 68 | 18 | 11 | 54 % | ≈100 % core |
Reading: at f/2.8 dust is huge (~90–140 px) and under ~1–4 % dark: visible only in smooth skies after a contrast stretch. At f/16–f/22 it is 11–25 px across, dark and sharp. A 24–61 MP frame at f/8–f/11 is the awkward middle: 23–50 px, 3–30 % dark. Zhou & Lin's own τ of 4–10 px is smaller than this table because their cameras and optics differ (sensor-specific d) [I].

### 4.3 Detection in tools and the literature
- **Lightroom Classic "Visualize Spots"**: shows an inverted black-and-white view with a contrast-threshold slider so dust "stands out"; used together with Heal/Clone [V/S, https://helpx.adobe.com/lightroom-classic/help/distraction-removal-dust.html and search results]. Heal "matches the texture, lighting, and shading of the sampled area" [S].
- **Capture One**: dust map from an LCC reference plate, applied across a batch; newer versions replaced manual spot removal with an Auto Dust Removal tool [S, https://support.captureone.com/hc/en-us/articles/360002584138 ; https://petapixel.com/2021/11/13/how-to-reveal-and-remove-dust-spots-in-capture-one-pro/]. RawTherapee Flat Field with a dust frame works only if aperture/focus match (a flat shot at one focus "will most likely fail" at another) [S, https://rawpedia.rawtherapee.com/Flat_Field].
- **Zhou & Lin detection** [V patent]: overlapping ~15x15 windows; fit a 2D Gaussian to find concave brightness structures; rank by energy; user review or threshold; estimate τ from the energy curve (second derivative for one image, energy minimum for several); multi-image consistency `E5 = ½ Σ ‖β * M_τᵢ − αᵢ‖²`. Removal is MAP: `E = λ₁E₁(formation) + λ₂E₂(context patches) + λ₃E₃(α in D_τ) + λ₄E₄(colour consistency)`, alternating minimisation of α and U. Gu et al. SIGGRAPH Asia 2009 ("Removing image artifacts due to dirty camera lenses and thin occluders") treats the same attenuation family [S].
- Not found: published numbers on precision/recall of detectors on modern 24–61 MP raws.

### 4.4 How dust differs from object removal [I]
Dust is multiplicative and colour-neutral: `U = I / α`. Detect in the log domain, where `log I = log U + log α` is additive and log α is smooth at scale τ. So: (1) estimate α̂ = I / lowpass_robust(I) in the neighbourhood; (2) require the blob profile to match a disc-convolved template (size from EXIF f-number via τ = d/N: the useful prior); (3) if confident, divide (keeps true texture and noise structure under the spot; shot noise is attenuated with the signal, so after division the noise variance in the spot is a factor of α higher relative to surroundings, hence still add a small matched-noise term); (4) where the spot is dark enough that division amplifies noise visibly, or the background is textured and α̂ is unreliable, blend into the heal fill. One dust map is stable across a shoot, but Yellowmoon keeps nothing per photo (AGENTS.md rule 4), so any "reuse across photos" must be a session-only option, an owner decision.

### 4.5 Synthetic dust model for tests [I]
On the raw/linear image (before tone curves), colour-neutral: seed particles (count 5–40 per frame), diameter D log-normal 20–120 µm (assumed range), opacity β 0.7–1, a few fibres (thin curves); build β on a sub-pixel grid, convolve with a unit-area disc of diameter τ = d/N (d ∈ 1.0–2.0 mm; N ∈ {2.8, 5.6, 8, 11, 16, 22}), `I = U·(1 − β*disc)` then add Poisson/Gaussian noise (so noise is attenuated with the signal). Backgrounds: smooth gradients (sky), textured foliage, skin. Scores: spot-level detection recall/precision vs. N and background; residual contrast after the fix (mean |log2| in the spot vs. a matched ring); texture preserved (local variance ratio); false positives on real small features (stars, birds, specular dots) measured on clean photos: none of the dust gate counts without that last number.

---

## 5. Skin specifics
- **Why texture-from-skin**: skin has pore-scale texture and noise; a fill from non-skin (a wall) or a smoothed fill reads as plastic. The facial-retouching papers state the same failure: models show "inaccurate blemish detection, incomplete blemish removal, and excessive smoothing that erases skin texture"; the BPFRe paper (CVPR 2023) notes blemishes vs. moles as the hard distinction [S, https://openaccess.thecvf.com/content/CVPR2023/papers/Xie_Blemish-Aware_and_Progressive_Face_Retouching_With_Limited_Paired_Data_CVPR_2023_paper.pdf]. Wrinkle removal work uses segmentation then inpainting, and a dataset FFHQ-Wrinkles [S, https://arxiv.org/pdf/2211.01930]; CGFR models blemishes through chromophores [S, https://arxiv.org/html/2406.13227v1]. I found no published quantitative protocol for hair/mole/scar/tattoo removal and none for frequency-separation retouching specifically **[NV]**.
- **Approach for the heal mode** [I]: source patches restricted to the skin mask (docs/27 §5.2, Selfie Multiclass skin class); split source and target in low/high frequency (low: tone, high: pores/grain). Fill high frequency from skin sources by patch search, low frequency by smooth interpolation from the rim (Poisson/harmonic), so tone is matched to the rim and texture is real. Add matched noise to the fill. Moles and scars are large relative to pores, so the source radius must scale with face size (docs/27 uses `face_px` normalisation to 450 px). Tattoos are large and sit on varied tone: source from nearby skin with a lighting gradient; fill as `fill` rather than `heal`.
- **Synthetic marks protocol** (continue S-07/S-12, which I read only in part: docs/27 §6 and the S-12 table lists lesions left, halo ring, rough skin moved, mole kept, texture kept per Fitzpatrick tone) [V repo]: paste synthetic moles (round, 1.5–5 mm equivalents on a face), scars (thin, slightly raised, lighter or darker), strays hairs (curve 1–2 px wide over a 150–400 px path), small tattoos on the clean skin crops of the portrait set. Compare to the clean crop: ΔE in the hole and rim, texture-kept ratio (local variance / NPS), halo ring signed error, "rough skin moved" (change in unmasked skin; must stay at the S-12 level), identity of eyes, brows, lips (unmasked, bit-identical). Per Fitzpatrick tone, as S-12 does; report worst case, not mean.
- **Public portrait data**: Open Images people photos (CC BY 2.0, usable for eval and, by the project rule, training); Wikimedia Commons portraits (select CC0/CC BY per file); pixls.us Play Raw portraits (per-post licence); FFHQ is CC BY-NC-SA 4.0 so local evaluation only (already approved, docs/27 §11 item 5), never training for shipped weights.

---

## 6. Blind A/B for the owner
Method [I, standard statistics; the one human-study precedent found is ObjectClear's 30-participant study, V]:
- **Pairwise preference (2AFC)**: show A (ours) and B (competitor or the untouched original with a real object) at 100 % zoom on the same crop, order randomised, no labels, "which looks like the photo without the object" or "which looks edited". Fix the seed, log the answers in a file the owner exports.
- **Detection test (indistinguishable from clean)**: mix real clean crops with our results; ask "which one is edited". Chance is 50 %. One-sided exact binomial thresholds at p < 0.05 [I, computed]: 20 trials need ≥ 15 correct; 40 need ≥ 26; 50 need ≥ 32; 100 need ≥ 59. A result at chance with 100 trials is also bounded: 95 % interval about ±10 points.
- **Number of pairs to see a preference**: to detect a 70 % preference (vs. 50 %) with 80 % power at one-sided 5 %: about 37 pairs; for 65 %: about 66; for 60 %: about 150 [I: normal approximation].
- Practical for one owner: 40–60 pairs per comparison, six conditions at most (small mark, medium object, thin line, dust, skin mark, large object), shown once, not repeating the same scene. A single judge is a sample of one: say so in STATUS. Run the dust and skin sets separately from the objects.

---

## 7. Dust and skin gates in short [I]
- Dust: recall ≥ 90 % of synthetic spots with peak darkness ≥ 3 % on smooth backgrounds at N ≥ 8, false positives ≤ 1 per 24 MP on clean photos, residual contrast ≤ 0.5 % in the fixed spot, texture kept ≥ 0.95.
- Skin: carry S-12's lines (lesions left, halo ring, rough skin moved, mole kept, texture kept) and add stray hair, mole, scar. Thresholds to be set by the owner after the first run; do not invent them.
These numbers are proposals, not measured.

## 8. Recommended plan
1. Build the paste-and-recover set (Open Images CC BY 2.0 + masks CC BY 4.0, pixls.us CC0/CC BY raws) as `tools/fetch` scripts plus seeds; metrics in section 1.3; identity and bit-exact-outside checks; run on classical heal and fill, then on any learned candidate. Real pairs (OBER, RORD) as local extras after the owner reads the terms.
2. Dust gets its own synthetic model and the divide-then-heal approach; detect with the τ = d/N prior.
3. Skin reuses docs/27's S-07/S-12 harness with added mark types.
4. Training: not within $13 from scratch. Decide the Places-weights licence question before using LaMa/MI-GAN checkpoints.

---

## Sources
- Open Images V7 facts and licences: https://storage.googleapis.com/openimages/web/factsfigures_v7.html [V]; download/metadata columns: https://storage.googleapis.com/openimages/web/download_v7.html [V]
- Unsplash data: https://unsplash.com/data [V]; https://github.com/unsplash/datasets [V]; TERMS.md https://raw.githubusercontent.com/unsplash/datasets/master/TERMS.md [V, summarised]
- LaMa: https://arxiv.org/pdf/2109.07161 [V, PDF text]; https://github.com/advimman/lama [V]; big-lama weights card https://huggingface.co/smartywu/big-lama [S]
- MI-GAN: https://github.com/Picsart-AI-Research/MI-GAN [V]; https://openaccess.thecvf.com/content/ICCV2023/html/Sargsyan_MI-GAN_A_Simple_Baseline_for_Image_Inpainting_on_Mobile_Devices_ICCV_2023_paper.html (paper PDF returned 403)
- RORD: https://bmvc2022.mpi-inf.mpg.de/542 [S]; https://github.com/Forty-lock/RORD [V]
- ObjectClear/OBER: https://arxiv.org/html/2505.22636v2 [V]; https://huggingface.co/datasets/sczhou/OBERDataset_ObjectClear/blob/main/README.md [V]
- OmniEraser/RemovalBench: https://arxiv.org/html/2501.07397v3 [V]
- ObjectDrop: https://arxiv.org/abs/2403.18818 [S]; ReMOVE: https://arxiv.org/abs/2409.00707 [S]
- Zhou & Lin dust: https://mlanthology.org/cvpr/2007/zhou2007cvpr-removal [S]; model text via https://patents.google.com/patent/US9508131 [V]; Gu et al. https://www.cs.columbia.edu/CAVE/publications/pdfs/Gu_SIGGRAPH_Asia_09.pdf [S]
- Dust practice: https://www.uniquephoto.com/community/qa/why-do-sensor-dust-tests-use-a-small-aperture-like-f16-or-f22 [S]; https://kenrockwell.com/tech/dirt-2007.htm [S]; https://helpx.adobe.com/lightroom-classic/help/distraction-removal-dust.html [S]; https://rawpedia.rawtherapee.com/Flat_Field [S]; https://support.captureone.com/hc/en-us/articles/360002584138 [S]
- Modal pricing: https://modal.com/pricing [V]
- pixls.us: https://pixls.us/about/ [V]; https://discuss.pixls.us/t/playraw-stuff-to-keep-in-mind/4781 [S]
- RAISE: https://loki.disi.unitn.it/RAISE/ [S]; FiveK: https://data.csail.mit.edu/graphics/fivek/ [NV]; HF mirror licence https://huggingface.co/datasets/logasja/mit-adobe-fivek/blob/main/LICENSE.md [S]
- Places365: https://github.com/CSAILVision/places365 [S]; COCO terms (mirror) https://huggingface.co/datasets/HuggingFaceM4/COCO [S]; FFHQ: https://github.com/NVlabs/ffhq-dataset [S]
- CC on AI training: https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/ [S]
- Skin: https://openaccess.thecvf.com/content/CVPR2023/papers/Xie_Blemish-Aware_and_Progressive_Face_Retouching_With_Limited_Paired_Data_CVPR_2023_paper.pdf [S]; https://arxiv.org/pdf/2211.01930 [S]; https://arxiv.org/html/2406.13227v1 [S]
- Repo: /home/user/yellowmoon/docs/27-skin-retouch.md (§6, S-07, S-12 table, §11)
