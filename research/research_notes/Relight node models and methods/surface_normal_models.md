# Single-image surface normal estimation options for a "Relight" node (Rust, CPU/Metal, Apache-2.0 shipping weights)

Research state: December 2026. About 19 tool calls were used. Many pages came back through a summarising fetcher, so quotes marked "fetcher quote" are as relayed and should be re-read at the source before they go in a spec. Items I could not source are in Gaps, not in findings.

## 1. Which existing models can ship (licence of code, weights, training data)

### Takeaway
Only the MoGe-2 "-normal" family (MIT-tagged on Hugging Face, with a ViT-S variant of 35M params) looks both licence-plausible and small enough. Its weight terms and training-data terms are not stated on the pages I read, so they remain unclear. DSINE, Omnidata, Sapiens and the diffusion models (Marigold, probably Lotus/StableNormal) are blocked or doubtful. Metric3D v2 has BSD-2 code but no stated weight licence.

### Cited Findings
- **DSINE (CVPR 2024)**: the repo LICENSE is Imperial College's "SOFTWARE LICENCE AGREEMENT (EXCLUDING BSD COMPONENTS)". Clause 2(b): "You may use the Software solely for non-commercial, internal or academic research purposes". Commercial use needs separate written permission from Imperial College London. Not shippable. — [DSINE LICENSE](https://raw.githubusercontent.com/baegwangbin/DSINE/main/LICENSE) (fetcher quote)
- DSINE weights are hosted on Google Drive; the README states no separate weights licence. — [DSINE README](https://github.com/baegwangbin/DSINE)
- DSINE architecture: EfficientNet-B5 encoder, light decoder, ConvGRU refinement; 72M params (Omnidata v2: 123M). Trained on a 10-dataset meta-set, 160,676 images, 1,655 scenes. Fully convolutional, arbitrary resolution. It takes camera intrinsics as input and assumes a 60 degree FoV if none is given. — [DSINE paper](https://arxiv.org/html/2403.00712v1), [README](https://github.com/baegwangbin/DSINE)
- **Omnidata v2 normals / Taskonomy**: the Omnidata LICENSE says the agreement covers the pre-trained weights; terms restrict the data to non-commercial use and incorporate the Taskonomy terms ("research or educational purpose that is non-commercial or not-for-profit"). The Omnidata Annotator code is MIT, but the weights are not usable. One sentence about commercial research staff is ambiguous (unclear). — [Omnidata LICENSE](https://raw.githubusercontent.com/EPFL-VILAB/omnidata-tools/main/LICENSE), [Taskonomy LICENSE](https://raw.githubusercontent.com/StanfordVL/taskonomy/master/data/LICENSE) (search-result summary, not read in full)
- **Sapiens (humans, Meta)**: licence is CC BY-NC 4.0, restricted to "NonCommercial purposes only". Not shippable. The family is natively 1024x1024 with 16 px patches, pretrained on 300M human images. Sizes 0.3B/0.6B/1B/2B. — [Sapiens LICENSE](https://raw.githubusercontent.com/facebookresearch/sapiens/main/LICENSE), [README](https://github.com/facebookresearch/sapiens)
- **Metric3D v2**: "The Metric 3D code is under a 2-clause BSD License". No weights licence is stated, only a contact for commercial inquiries. Normals only from the ViT variants: v2-S (DINOv2-reg ViT-S + RAFT-4iter), v2-L, v2-g. Normal benchmarks are listed for L and g only, none for S. Training data not named on the README (depth data 142M+16M images, sources unnamed). — [Metric3D](https://github.com/YvanYin/Metric3D)
- **MoGe / MoGe-2 (Microsoft)**: "MoGe code is released under the MIT license, except for DINOv2 code ... Apache 2.0". The README has no weights licence line. The HF card for moge-2-vits-normal lists "License: mit", an empty README, and base model facebook/dinov2-small. Variants with normals: moge-2-vitl-normal 331M, moge-2-vitb-normal 104M, moge-2-vits-normal 35M; MoGe-3 vitl 370M and vitg 1.25B (MoGe-3 not supported on macOS because of a Triton dependency). Output is a metric point map plus optional normals in OpenCV camera coordinates. 60 ms per image on A100/3090 FP16 with ViT-L. Resolution is controlled by token count (suggested 1200-2500 tokens). — [MoGe README](https://github.com/microsoft/MoGe), [HF moge-2-vits-normal](https://huggingface.co/Ruicheng/moge-2-vits-normal)
- MoGe-2 paper: trained on "a large corpus of mixed datasets", real data refined with sharp synthetic labels. Dataset names and licences are not stated in the abstract. The MoGe docs/train.md names only TartanAir as an example config entry, with no licence. — [MoGe-2 arXiv](https://arxiv.org/abs/2507.02546), [train.md](https://github.com/microsoft/MoGe/blob/main/docs/train.md)
- **StableNormal**: code Apache-2.0 (repo badge). No weights licence on the README. It builds on Stable Diffusion (so the SD weight licence likely propagates; unclear). — [StableNormal](https://github.com/Stable-X/StableNormal)
- **Lotus**: code Apache-2.0. No weights licence on the README. Trained on Hypersim (CC BY-SA 3.0, see section 4) and Virtual KITTI 2. Has a discriminative (regression, one-step) variant lotus-normal-d-v1-1. Diffusion-model size not stated on the page. — [Lotus](https://github.com/EnVision-Research/Lotus)
- **Marigold-Normals v1.1**: HF licence field `openrail++` ("CreativeML Open RAIL++-M"). That carries use restrictions, so it is out under your rules. 0.9B params, SD2-based, effective resolution ~768 px. — [HF marigold-normals-v1-1](https://huggingface.co/prs-eth/marigold-normals-v1-1)

### Inferences
- MoGe-2 vits-normal is the only candidate found that is small (35M), DINOv2-ViT-S based (same family as your Depth Anything V2-S runtime), and tagged MIT. Before adopting it, someone must read the HF LICENSE file and find out what data the weights were trained on. If any training set is research-only, the "MIT" tag may not be the whole truth.
- A ViT-S encoder plus a conv/DPT-style head matches the runtime you already have; the new work is the head and MoGe's output post-processing.
- Diffusion options (Marigold, StableNormal, Lotus-g) are 0.9B-class SD derivatives, impractical on a Rust CPU runtime and licence-doubtful. Lotus-d (regression) is the only light-ish one but still SD-sized (unconfirmed).

### Gaps
- Exact weights licence for MoGe-2 and the datasets used for training. Not on the pages I read.
- Licences of DepthPro, UniDepth, GeoWizard, and any 2025-2026 normal model (e.g. DSINE successors, MoGe-3 data). I did not research these, so I report nothing on them. (From memory only, unverified: UniDepth is CC BY-NC, DepthPro uses the Apple sample-code licence; check before relying on this.)
- Metric3D v2 weights licence and training data.
- ViT-S normal numbers for Metric3D.

## 2. Accuracy on standard benchmarks

### Takeaway
Large models reach about 12-19 degree mean error on NYUv2/ScanNet; DSINE (non-shippable) is 16-17 degrees. I found no published numbers for the small shippable candidates (MoGe-2 vits-normal, Metric3D v2-S).

### Cited Findings
- DSINE (mean angular error / % within 11.25): NYUv2 16.4 / 59.6; ScanNet 16.2 / 61.0; iBims-1 17.1 / 67.4; Sintel 34.9 / 21.5; Virtual KITTI 28.9 / 51.3. DIODE not reported in the paper. — [DSINE paper](https://arxiv.org/html/2403.00712v1)
- Metric3D v2 ViT-L: NYU mean 12.0, 11.25-deg 0.688; ScanNet mean 9.9, 0.760; iBims mean 19.4, 0.694. ViT-g: NYU 13.2 / 0.662; ScanNet 9.2 / 0.778; iBims 19.6 / 0.697. — [Metric3D README](https://github.com/YvanYin/Metric3D)
- StableNormal (README tables; units not stated, mean error and % under 11.25): DIODE-indoor 13.70 / 63.4; iBims-1 17.25 / 66.7; ScanNet 18.10 / 56.0 (turbo 17.43 / 58.6); NYUv2 19.71 / 53.0 (turbo 18.79 / 53.7). Marigold-Normals on DIODE-indoor 16.67 / 45.8. — [StableNormal](https://github.com/Stable-X/StableNormal)
- Caveat: GeoBench argues NYUv2, ScanNet and iBims-1 ground-truth normals are noisy because they are derived from sensor depth, so small differences on these sets are weakly informative. — [GeoBench](https://arxiv.org/html/2406.12671v2)
- Numbers are not comparable across papers: different evaluation sets and protocols (DSINE's eval set vs each paper's own).

### Inferences
- For relighting photos, absolute benchmark degrees matter less than smoothness, edge sharpness and absence of halos; the benchmarks are indoor, so they say little about portraits, sky and landscapes.

### Gaps
- Numbers for MoGe-2 normal variants (docs/normal.md not read), DIODE outdoor, and Sintel for models other than DSINE.
- Speed on CPU/Metal for any candidate. Only the A100 figure for MoGe-2 ViT-L (60 ms) exists.

## 3. Normals from the existing Depth Anything V2-S depth

### Takeaway
No direct measurement of finite-difference normals from Depth Anything V2 against learned normal models was found. The indirect evidence says depth-derived normals are noisier than dedicated models.

### Cited Findings
- Metric3D v2 reports that normals recovered from Marigold depth "show various artifacts" even though Marigold depth is strong (Depth Anything not tested). — [Metric3D v2](https://arxiv.org/html/2404.15506v3) (via search summary)
- GeoBench's normal ground truth is itself built by differentiating depth, which shows depth-to-normal is the standard way to make labels, but from accurate GT depth, not predicted depth. — [GeoBench](https://arxiv.org/html/2406.12671v2)
- DSINE's design and an "arbitrary camera" 60 degree default show that intrinsics change the normal ray prior. — [DSINE README](https://github.com/baegwangbin/DSINE)

### Inferences
- Depth Anything V2 outputs relative inverse depth (affine-invariant in disparity). A true normal needs depth up to a scale/shift in metric space and a focal length. With unknown shift, the tilt of surfaces is wrong. The result is a plausible shape cue, not correct geometry. This follows from the definition; no source measures it.
- Finite differences amplify the DPT head's quantisation and patch-grid artefacts (14 px patch at 518 px). Expect bumpy shading on flat walls and faces unless smoothed, and smoothing blurs real detail. A guided/bilateral filter using the photo as guide would help edges. No source measures the trade-off.
- It is a cheap fallback and a useful baseline: it costs no new weights.

### Gaps
- No paper or blog measuring Depth Anything V2 finite-difference normals vs. DSINE/Metric3D. A local test on a few benchmark images would settle it.

## 4. Faces: normals from the 478-point Face Mesh

### Takeaway
I found no source evaluating Face Mesh normals for relighting. Nothing citable here.

### Cited Findings
- None.

### Inferences
- The mesh is a coarse, low-poly canonical-face fit (478 vertices) with a learned depth (z) per landmark. Interpolated triangle normals would give a smooth face shape but no pores, wrinkles, hair, glasses or beards, and would end at the face boundary. Treat as a prior blended with a dense model, not a replacement. This is my reasoning, not measured.

### Gaps
- Accuracy of Face Mesh z against 3D face ground truth; any portrait-relighting paper using it. Not researched.

## 5. Training our own small normal head on frozen features (licence-clean data, cost)

### Takeaway
Hypersim (CC BY-SA 3.0) is the main high-quality normals source I verified; what share-alike does to trained weights is unresolved and needs a lawyer's reading. A head on frozen DINOv2-S/Depth Anything V2-S features is cheap in compute, but I have no source for the dollar figure or expected accuracy.

### Cited Findings
- Hypersim: "The Hypersim Dataset is licensed under the Creative Commons Attribution-ShareAlike 3.0 Unported License." 74,619 public images (of 77,400, with images containing people or prominent logos removed), 461 scenes, about 1.9 TB. Camera-space normals provided (`normal_cam`, ignores bump mapping; also bump-mapped variants and world-space). Some dependencies have GPL portions. — [ml-hypersim](https://github.com/apple/ml-hypersim)
- Lotus trains on Hypersim and Virtual KITTI 2, with normals generated from depth for VKITTI2. — [Lotus](https://github.com/EnVision-Research/Lotus)
- Taskonomy/Omnidata data are non-commercial (see section 1), so excluded. Omnidata weights are covered by the same terms.
- DSINE's meta-dataset (10 RGB-D sets, 160k images) mixes sources; DSINE's own licence is non-commercial anyway. Its training took about 12 hours on one RTX 4090. — [DSINE paper](https://arxiv.org/html/2403.00712v1)

### Inferences
- Share-alike: CC BY-SA applies to adaptations of the dataset. Whether model weights trained on it are an "adaptation" is legally unsettled; I have no source resolving it. The conservative reading would make weights BY-SA, which conflicts with Apache-2.0 distribution; the lenient reading treats weights as a non-derivative statistical product. Needs owner/legal decision, and the "unclear terms are NOT OK" rule points to excluding Hypersim from shipped weights unless cleared.
- Self-rendered synthetic data from CC0 assets (Poly Haven, ambientCG) avoids the issue. Rendering normals is trivial in a renderer. I did not verify those sites' terms in this session (from memory they are CC0; confirm). Domain gap: asset-only scenes lack people, which is the main relighting target.
- A head on frozen 384-d ViT-S features is small, so training cost is dominated by feature extraction and rendering, probably a few GPU-hours. A dollar estimate needs Modal's current prices, which I did not fetch. No figure is given.
- Expected accuracy: a frozen-feature head would probably land clearly below DSINE (16 degrees), but this is a guess with no source.

### Gaps
- Whether CC BY-SA 3.0 reaches trained weights; Replica, ScanNet, Poly Haven/ambientCG terms; Modal GPU prices; any accuracy result for DINOv2-ViT-S normal heads. My search found none (a 2026 paper, Splat and Distill, fine-tunes ViT-S but evaluates normals only on NYUv2 with a different protocol: [arXiv 2602.06032](https://arxiv.org/pdf/2602.06032)).

## 6. Practical artefacts for relighting photos

### Takeaway
Little citable evidence. What I have is about resolution and benchmark noise.

### Cited Findings
- Marigold-Normals is effectively ~768 px; larger inputs are resized to a 768 px long side. — [HF Marigold](https://huggingface.co/prs-eth/marigold-normals-v1-1)
- MoGe works across aspect ratios 2:1 to 1:2 and its resolution is set by token count (1200-2500 suggested). — [MoGe README](https://github.com/microsoft/MoGe)
- DSINE is fully convolutional and handles arbitrary resolution. — [DSINE paper](https://arxiv.org/html/2403.00712v1)
- StableNormal's stated aim is sharper, more stable normals than earlier diffusion models. — [StableNormal](https://github.com/Stable-X/StableNormal)
- Indoor benchmark GT is noisy, so benchmarks do not measure fine detail. — [GeoBench](https://arxiv.org/html/2406.12671v2)

### Inferences
- At 24-60 MP, run the model at 512-1024 px and upsample the normals with an edge-aware (guided) filter driven by the full-res photo. This is standard practice but I have no source here. It limits halos at edges.
- All the indoor-trained models are untested on sky, distant landscape, hair and skin. Sky and far scenes should get a fixed or masked normal (e.g. via the existing segmentation) rather than model output. Skin/hair detail beyond the mesh cannot come from a ViT-S at 518 px. These are expectations, not measurements.

### Gaps
- No papers on halo/edge behaviour, skin and hair, sky, or landscape normals in the sources read.
- No CPU/Metal timing for any candidate.

## Suggested next steps (for the writer)
1. Read the MoGe-2 HF LICENSE file and docs/train.md/normal.md and find the training sets; this decides whether it can ship.
2. Run a local test (evaluation-only data allowed) of Depth Anything V2-S finite-difference normals against MoGe-2 vits-normal on a few photos, including portraits.
3. Ask the owner/legal about CC BY-SA 3.0 and trained weights, or choose self-rendered CC0 data.
