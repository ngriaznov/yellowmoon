# Surface-normal model licences, training data and training cost (as of 2026-12-07)

Method note: pages were read through a fetch tool that summarises pages with a small model, so quotes below are what that tool returned as quoted text. Items marked "not verified" were not read at the primary source in this pass. Read counts were capped (about 20 fetches).

## MoGe / MoGe-2: licence, training data, architecture

### Takeaway
The MoGe repo is MIT (DINOv2 code Apache-2.0), and the ViT-S normal card says MIT in its YAML field, but no source states a weights licence in prose or says the weights are free of the training sets' terms. The MoGe-2 paper lists 24 training datasets, several of which are academic-use sets (Taskonomy, ScanNet++, ARKitScenes, Hypersim, among others), and the paper says they are "publicly available for academic use". The licence of the weights is therefore MIT by label only; whether dataset terms carry to the weights is not stated by the authors.

### Cited Findings
- README licence line: "MoGe code is released under the MIT license, except for DINOv2 code in `moge/model/modules/dinov2`" which "is released by Meta AI under the Apache 2.0 license." — [MoGe README](https://github.com/microsoft/MoGe)
- The root LICENSE file contains two licences: MIT ("MIT License", "Copyright (c) Microsoft Corporation") first, then Apache License 2.0 text. The file does not say it applies to dinov2 and does not mention weights. Appendix placeholder "[name of copyright owner]" is left unfilled. No third-party components are named in it. — [LICENSE](https://github.com/microsoft/MoGe/blob/main/LICENSE), [raw](https://raw.githubusercontent.com/microsoft/MoGe/main/LICENSE)
- HF card `Ruicheng/moge-2-vits-normal`: licence label "mit", base model `facebook/dinov2-small`, pipeline tag depth estimation. README body is empty (front matter only): no weights licence text, no training data, no parameter count on the card. — [HF card](https://huggingface.co/Ruicheng/moge-2-vits-normal), [raw README](https://huggingface.co/Ruicheng/moge-2-vits-normal/raw/main/README.md)
- Model table (README): MoGe-2 `moge-2-vitl` 326M (no normal), `moge-2-vitl-normal` 331M, `moge-2-vitb-normal` 104M, `moge-2-vits-normal` 35M; all MoGe-2 rows give metric scale. — [MoGe README](https://github.com/microsoft/MoGe)
- The README also lists MoGe-3: `Ruicheng/moge-3-vitg` 1.25B and `Ruicheng/moge-3-vitl` 370M, both with metric scale and normals. The `moge-3-vitl` HF card says "License: mit", has an empty README, and states no params, base model or training data. MoGe-3 depends on FlexGEMM/Triton, and the README says "Triton publishes no macOS wheels." — [MoGe README](https://github.com/microsoft/MoGe), [HF moge-3-vitl](https://huggingface.co/Ruicheng/moge-3-vitl)
- Docs listed in the README: docs/normal.md, docs/onnx.md, docs/train.md, docs/eval.md. The README itself names no training datasets. — [MoGe README](https://github.com/microsoft/MoGe)
- docs/train.md names only TartanAir (as an example config path, "Name it as you like"), and states nothing on data licences or restrictions. — [docs/train.md](https://raw.githubusercontent.com/microsoft/MoGe/main/docs/train.md)
- docs/normal.md: the authors added "a lightweight convolutional head and trained the normal output using a squared angular loss"; "For convenience, we did not collect ground-truth normal maps for training"; "Instead, we derived surface normals from the depth map and camera intrinsics." So the normal labels are derived from depth, not ground truth normals. The fetch summary could not confirm how normals are computed at inference. — [docs/normal.md](https://raw.githubusercontent.com/microsoft/MoGe/main/docs/normal.md)
- MoGe-2 paper (arXiv 2507.02546, submitted 3 Jul 2025, "MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details"): trained on a "large corpus of mixed datasets"; a refinement step cleans real data using synthetic labels. — [arXiv abs](https://arxiv.org/abs/2507.02546)
- Paper dataset list (24, per Table A.1 as relayed by the fetch tool). Synthetic (16): Objaverse V1, ApolloSynthetic, EDEN, GTA-SfM, Hypersim, IRS, KenBurns, MatrixCity, MidAir, MVS-Synth, Structured3D, Synthia, Synscapes, UnrealStereo4K, TartanAir, UrbanSyn. LiDAR (3): A2D2, Argoverse2, Waymo. SfM-reconstructed (5): ARKitScenes, BlendedMVS, MegaDepth, ScanNet++, Taskonomy. — [arXiv HTML](https://arxiv.org/html/2507.02546)
- The appendix says the training datasets are "publicly available for academic use." The "CC BY 4.0" in the page footer is the paper's licence, not the model's. — [arXiv HTML](https://arxiv.org/html/2507.02546)
- Token counts in training "from 1200 to 3600"; a 7200-token setting is in the latency table. The paper page the tool read reported no normal head details and no normal accuracy numbers (metrics are point error, depth error, boundary F1 on NYUv2, KITTI, ETH3D, Sintel). Normal accuracy for the normal variants was not found in this pass. — [arXiv HTML](https://arxiv.org/html/2507.02546)
- Per-dataset terms of datasets in the MoGe-2 mix, read in this pass: Hypersim is "licensed under the Creative Commons Attribution-ShareAlike 3.0 Unported License"; ground-truth meshes need separate purchase — [ml-hypersim](https://github.com/apple/ml-hypersim). ARKitScenes: "Please refer to the LICENSE file for detailed information on using the dataset." (text not seen) — [ARKitScenes](https://github.com/apple/ARKitScenes). Taskonomy repo: licence text not visible via the fetch (a `data/LICENSE` file exists) — [taskonomy data](https://github.com/StanfordVL/taskonomy/tree/master/data). ScanNet++: page redirected to https://scannetpp.mlsg.cit.tum.de/scannetpp// and was not read.

### Inferences
- A Rust port of the ViT-S normal variant would be a DINOv2-small encoder plus a conv neck and task heads (points, mask, normal, a CLS-token MLP for scale), all published code under MIT/Apache. The code side is clean.
- The weights' risk is data-side, not code-side: MIT is a label on the card, and the authors say only that the datasets are "publicly available for academic use". Dataset terms for ScanNet++, Taskonomy and ARKitScenes were not read at the source, so whether any forbids commercial model weights is unconfirmed here. Under the project's rule ("unclear terms NOT OK") a spec cannot treat the weights as clean without a written answer from the authors, or without checking those three dataset licences.
- Since normal labels were derived from depth and intrinsics, re-creating this is feasible: any depth-labelled licence-clean data can produce normals in the same way.

### Gaps
- Exact normal-head layer structure and the reported normal accuracy (mean angular error) of ViT-S/B/L normal: not found; the paper HTML as fetched had no normal section. Check docs/eval.md and the repo code (`moge/model/v2.py`) directly.
- Texts of Taskonomy, ARKitScenes and ScanNet++ licences: not read. Also not checked: licences of the remaining datasets (Objaverse, TartanAir, Structured3D, MatrixCity, Waymo, Argoverse2, etc.).
- Input resolution of the ViT-S normal variant in inference terms (patch size 14 implied by DINOv2; tokens 1200-3600 in training) not confirmed from code.

## Other models that output normals

### Takeaway
Of the candidates read, only Metric3D v2 (BSD-2 code, weights licence not stated) and GeoWizard (CC BY 4.0 for the project) have anything near usable code terms, but neither is small or clearly clean on weights; Depth Anything 3 has Apache-2.0 Small/Base weights but no normal output; Depth Pro and UniDepth are unsuitable.

### Cited Findings
- Metric3D: "The _Metric 3D_ code is under a 2-clause BSD License." "For further commercial inquiries, please contact Dr. Wei Yin ... and Mr. Mu Hu ..." No weights licence is stated on the README. ViT-S depth checkpoint listed: "v2-S | DINO2reg-ViT-Small | RAFT-4iter" (plus ONNX). The surface-normal benchmark lists only "Ours (ViT-L)" and "Ours (ViT-g)"; no ViT-S normal results, no param counts. — [Metric3D README](https://github.com/YvanYin/Metric3D). The HF cards were not read.
- Depth Anything 3 (ByteDance-Seed): repo labelled Apache-2.0. Per-model table: DA3-SMALL 0.08B Apache 2.0; DA3-BASE 0.12B Apache 2.0; DA3METRIC-LARGE 0.35B Apache 2.0; DA3MONO-LARGE 0.35B Apache 2.0; DA3-LARGE, -GIANT and NESTED variants CC BY-NC 4.0. No model is listed as outputting normals (outputs: depth, confidence, extrinsics, intrinsics). — [DA3 repo](https://github.com/ByteDance-Seed/Depth-Anything-3)
- Depth Pro (Apple): "This sample code is released under the LICENSE terms." "The model weights are released under the LICENSE terms." Single LICENSE file; grants "a personal, non-exclusive license, under Apple's copyrights in this original Apple software" to use, reproduce, modify and redistribute, with an Apple-name restriction and "no other rights or licenses, express or implied, are granted by Apple herein". The fetch summary says it contains no research/commercial wording. Outputs depth and focal length only; no normals. — [ml-depth-pro](https://github.com/apple/ml-depth-pro), [LICENSE](https://raw.githubusercontent.com/apple/ml-depth-pro/main/LICENSE)
- UniDepth: "This software is released under Creatives Common BY-NC 4.0 license." V2 backbones ViT-S/B/L. Outputs depth, point cloud, intrinsics, confidence; normals not mentioned. — [UniDepth](https://github.com/lpiccinelli-eth/UniDepth)
- GeoWizard: "The GeoWizard project is released under the CC BY 4.0 License." No separate weights licence stated; outputs depth and normals. Diffusion-based; size not found in this pass. — [GeoWizard](https://github.com/fuxiao0719/GeoWizard)

### Inferences
- Depth Pro's licence reads as the Apple sample-code licence, which is not an OSI licence; whether it is Apache-2.0 compatible for bundling was not analysed, and the model gives no normals anyway.
- DA3-SMALL/BASE are clean Apache-2.0 depth backbones (a possible frozen-feature base for training our own normal head) but they are not normal predictors.

### Gaps
- Metric3D v2 weights licence on the HF cards: not read.
- Other 2025-2026 normal models (for example Lotus-2, StableNormal successors, DSINE follow-ups): not searched in this pass.
- Whether CC BY 4.0 for GeoWizard covers the weights, and its dependence on Stable Diffusion's licence: not checked.

## Modal prices and cost of training a small normal head

### Takeaway
Modal lists L4 at $0.000206/s (about $0.74/h) and A100-40GB at $0.000608/s (about $2.19/h). A frozen-ViT-S, DPT-style head on 50-100k images at 518 px is a few GPU-hours on an L4 by my rough compute estimate, so a USD 30 cap is plausible; data preparation (rendering or label generation) is the likelier cost driver.

### Cited Findings
- Per-second prices (the page's hourly column repeats per-second values; hourly = my multiplication x3600): T4 $0.000150 (about $0.54/h); L4 $0.000206 (about $0.74/h); A10 $0.000275 (about $0.99/h; "A10G" not listed by that name); A100 40GB $0.000608 (about $2.19/h); A100 80GB $0.000747 (about $2.69/h); L40S $0.000553 (about $1.99/h); H100 SXM5 $0.001192 (about $4.29/h); H200 SXM $0.001386 (about $4.99/h). — [modal.com/pricing](https://modal.com/pricing)
- Starter plan: $30 per month in free compute credits, no monthly fee. CPU/memory are billed separately on Modal and were not captured. — [modal.com/pricing](https://modal.com/pricing)

### Inferences (my estimate, not sourced)
- At 518 px with patch 14 there are 37 x 37 = 1369 tokens. A ViT-S forward at that size is roughly 25-35 GFLOPs; a DPT head forward plus backward may be around 50-100 GFLOPs per image. 100k images per epoch is therefore on the order of 5-10 PFLOP, about 10-30 minutes per epoch on an L4 at realistic utilisation.
- Caching frozen features (about 1369 x 384 values per image, around 1 GB per 1k images in fp16 = too large at 100k; so run the backbone online) is not needed; online frozen forward adds little. 10-20 epochs would be roughly 3-10 L4-hours, about USD 2-8, plus failed runs. A100-40GB would be roughly 3x faster at 3x the price: similar cost.
- Total including two or three restarts and evaluation fits well inside USD 30 if labels are pre-made. Rendering the data is separate and was not costed.

### Gaps
- No measured throughput; the numbers above are order-of-magnitude. Modal CPU and memory prices (for rendering or data loading) not captured.
- Prior published examples of normal heads trained on frozen DINOv2 features and their cost: not searched.

## Licence-clean data with normals

### Takeaway
Poly Haven and ambientCG assets are CC0, so rendering our own synthetic set with exact normals is licence-clean, and neither site's licence page mentions AI training. No permissively licensed real dataset with normals was confirmed in this pass; Hypersim is CC BY-SA 3.0 (share-alike, an obstacle for shipped weights unless counsel says otherwise).

### Cited Findings
- Poly Haven: "Our assets are all licensed as CC0." Assets can be used for any purpose including commercial, with no credit required, and redistributed. The page does not mention AI training. Logos, avatars, asset example renders, user renders and text are excluded from CC0. The Terms of Service prohibit "Web scraping or data mining without express permission" as a site-use rule; whether this covers bulk downloading assets is not stated. — [polyhaven.com/license](https://polyhaven.com/license)
- ambientCG: "All ambientCG assets are provided under the Creative Commons CC0 1.0 Universal License." This applies to the downloadable files and the preview renders. "You can copy, modify, distribute and perform the assets, even for commercial purposes, all without asking permission." The page does not mention AI/ML training. — [docs.ambientcg.com/license](https://docs.ambientcg.com/license/)
- Hypersim: "The Hypersim Dataset is licensed under the Creative Commons Attribution-ShareAlike 3.0 Unported License." — [ml-hypersim](https://github.com/apple/ml-hypersim)
- MoGe-2 derived training normals from depth plus intrinsics, which shows normals can be computed from any metric depth source. — [docs/normal.md](https://raw.githubusercontent.com/microsoft/MoGe/main/docs/normal.md)

### Inferences
- A rendered set from CC0 meshes and materials (Poly Haven models, ambientCG materials, Poly Haven HDRIs for lighting) gives exact normals with no third-party data terms; the web-scraping clause suggests downloading through the site's published download links or API at normal rates, and asking Poly Haven in writing if bulk use is planned.
- Synthetic-only training will have a domain gap on real photos; this was not measured.
- Distilling labels from a teacher whose weights are not clearly licensed (for example MoGe-2 or DSINE outputs on photos) would carry the same uncertainty into our weights; that legal point was not researched.

### Gaps
- Not checked: Objaverse licence mix (per-object CC licences), Structured3D, OpenRooms, other synthetic sets with normals; no permissive real-image normal dataset found.
- Poly Haven API terms for bulk download: not read.
