# Relighting a single photograph with estimated geometry: maths, methods and evaluation (as of 2026-12-07)

Reading guide. "Cited Findings" hold only facts I retrieved from a source in this session. Formulas marked "(standard, from memory)" are textbook results I did not re-fetch; they sit under Inferences so the report writer can tell them apart. About 17 tool calls were used; several areas (Oren-Nayar exact constants, GGX, SSS profiles, HBAO/SSAO originals, Total Relighting details, SwitchLight details, Laval outdoor licence, Resolve's composite law) were only partly covered and are listed under Gaps.

---

## 1. Shading models usable without albedo, and how a "light map" is applied to the image

### Takeaway
Without albedo, the image itself must stand in for albedo x existing shading, so every product-style relight is "image x gain(N, L, ...)" (ratio-image style), not a true re-render. A wrapped-Lambert diffuse term, applied multiplicatively in scene-linear light, is the simplest and most defensible choice; Oren-Nayar and specular terms add look but cannot be physically justified without material estimates. Foundry's Nuke documents exactly this multiply-by-light-pass workflow.

### Cited Findings
- Wrap lighting is `max(0, (dot(L,N) + wrap) / (1 + wrap))`, is described as a cheap fake of subsurface scattering for skin (optionally with a slight red shift where light fades to zero) and as a crude approximation to Oren-Nayar for rough matte surfaces. — [GPU Gems ch.16, NVIDIA](https://developer.nvidia.com/gpugems/gpugems/part-iii-materials/chapter-16-real-time-approximations-subsurface-scattering)
- The wrap shading paper uses f(theta, w) = (cos(theta) + w)/(1 + w), citing Green's GPU Gems chapter. — [Wrap shading, JGT (McGill)](https://cim.mcgill.ca/~derek/files/publication-files/jgt_wrap_final.pdf)
- The "qualitative Oren-Nayar" (QON) model drops double-scattering interreflections; it is reciprocal but not energy preserving. A newer energy-preserving rough-diffuse model, EON, exists (arXiv 2410.18026). — [EON paper](https://arxiv.org/pdf/2410.18026); original model page: [Oren-Nayar, Columbia CAVE](https://cs.columbia.edu/CAVE/projects/oren/oren.php)
- Nuke's Relight node takes a 2D image that carries normal and point-position passes and relights it with 3D lights (point lights only). Foundry's guide combines the result with the beauty image through a Merge set to multiply (Relight output on A, 2D image on B). — [Foundry: Relighting a 2D image using 3D lights](https://learn.foundry.com/nuke/content/comp_environment/3d_compositing/relighting_2d_images.html), [Nuke Relight reference](https://learn.foundry.com/NUKE/content/reference_guide/3d_nodes/relight.html)
- Beeble's Nuke plugin docs say to add multiple lights with a Merge set to plus (third-party, applies to its own nodes). — [Beeble Nuke plugin docs](https://docs.beeble.ai/integration/nuke-plugin.md)
- DaVinci Resolve's Relight FX offers Directional, Point Source and Spotlight; Spotlight has Azimuth/Elevation direction controls; Resolve can use supplied surface-normal maps (no universal normal format, so it has External Map settings). Sources disagree on whether it generates normals itself with machine learning. The Resolve 18.6 manual describes a Brightness control that scales the grading applied rather than adding light by itself. — [Resolve 18.6 manual (Steak Underwater mirror)](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part3278.htm), [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)

### Inferences
(All formulas standard, from memory, not re-fetched; mark as "verify against the PBR book / Real-Time Rendering before spec freeze".)
- Notation: scene-linear image I (RGB), unit normal N, light direction L (to the light), view V = (0,0,1) for a front-parallel photo, H = normalize(L+V), n_l = N·L.
- Diffuse terms (scalar gain):
  - Lambert: D = max(0, n_l).
  - Wrapped: D_w = max(0, (n_l + w)/(1 + w)), w in [0,1]. Half-Lambert is w = 1 before squaring: ((n_l+1)/2)^p, p = 1 or 2.
  - Wrapped with energy compensation (so the average over the sphere stays equal): divide by (1+w)^2 style factors; exact normalisation differs by source (uncertain).
  - Qualitative Oren-Nayar (standard form): D = n_l * (A + B * max(0, cos(phi_i - phi_r)) * sin(alpha) * tan(beta)), A = 1 - 0.5 s^2/(s^2 + 0.33), B = 0.45 s^2/(s^2 + 0.09), alpha = max(theta_i, theta_r), beta = min(theta_i, theta_r), s = roughness (sigma, radians). With V fixed to the optical axis it reduces to a function of N and L only, cheap, but it brightens grazing/back-lit regions relative to Lambert and needs a guess for s; the benefit is flatter "moon-like" falloff on rough surfaces.
  - Subsurface approximations for skin: wrap with a per-channel wrap (red > green > blue, e.g. w = (0.5?, 0.25?, 0.1?); values are my guess, mark uncertain); or blur the lit result in screen space with a small red-weighted kernel (texture-space SSS à la GPU Gems 3 ch.14, not fetched). For a single photo, per-channel wrap is the practical option; the photo's own skin already contains scattering, so keep w modest.
- Specular (optional, value is an assumption): Blinn-Phong S = ((N·H)^m) * (m+8)/(8*pi); GGX D(h) = a^2 / (pi * ((N·H)^2 (a^2-1) + 1)^2), a = roughness^2, with a Smith visibility and Schlick Fresnel F = F0 + (1-F0)(1-V·H)^5, F0 about 0.04 for dielectrics. With no per-pixel roughness/material this adds highlights to everything including matte cloth; gating by a high-lightness/low-chroma proxy or an existing "specular residual" estimate is a design choice, not literature-backed. Recommendation: leave specular out of v1 or make it a clearly artistic "sheen" control that is masked.
- Composite laws (L_map = scalar or RGB light contribution computed from N, depth, light params; c_l = light colour; k = strength; all in scene-linear):
  1. Gain / ratio image: O = I * (1 + k * (L_new - L_ref)). Physically closest when albedo is unknown, because I = rho * E, and relit I' = rho * E' = I * (E'/E); the gain is the ratio of new to old irradiance. Needs E (the existing shading), which is unknown; "(1 + k L)" implicitly assumes the existing shading is ~1 (a flat ambient) and adds relative extra irradiance. Preserves hue of I, multiplies black to black (no noise lift in shadows), and exposure-scales correctly (O is linear in I).
  2. Add light x image colour: O = I + k * c_l * L_map * I. Identical to (1) with L_ref = 0 and a coloured light: O = I * (1 + k c_l L_map). This is the "multiply by (1 + kL)" form. Coloured lights tint through albedo (as real coloured light does on a neutral surface; on already-coloured surfaces it is albedo-weighted, which is physically right).
  3. Add light x light colour: O = I + k * c_l * L_map. Adds light as if onto a white surface; lifts blacks and ignores albedo, so it fogs shadows and washes dark/saturated areas. Looks like a glow/"flat overlay". Use only for deliberate "glow/haze" effects.
  4. Screen: O = 1 - (1 - I)(1 - k c_l L_map). Display-referred idea; in scene-linear it is not energy-preserving and has no meaning above 1.0. Avoid for a scene-linear pipeline (cite Nuke/Resolve: no evidence found that either relight tool uses screen).
  5. Hybrid with existing-light removal (section 3): O = I * (E' + a) / (E_est + a), with a an ambient constant. Needs an estimate of E_est.
- Subtlety: gain forms 1/2 multiply sensor noise and clipped highlights equally; clipping in the source (raw clip at white) means "light added" on clipped pixels turns grey-white, which looks fine; "removed" light on clipped pixels shows colour banding. Handle by preserving the highlight roll-off (mask by pre-gain luminance).
- Recommended default for a spec: form 2 (O = I * (1 + k * c_l * L_map), L_map >= 0, plus an optional "negative" mode that clamps 1 + kL >= 0 or uses exp(kL) so it can never go negative). Using the exponent form O = I * exp(k * L_map_signed) gives symmetric stops-like behaviour, composes additively in EV, and is a natural fit for a log-space node; marked as my suggestion, not literature.

### Gaps
- Resolve's exact composite law and units for Relight FX were not found (manual snippet only). A hands-on test in Resolve would answer it.
- No source was found that compares ratio-image style relighting numerically against alternatives; the physical argument above is mine. Classic reference to check: Shashua and Riklin-Raviv "quotient image" (2001, not fetched).
- Constants for Oren-Nayar and GGX were not verified against a source this session.

---

## 2. Light types and parameters

### Takeaway
Resolve exposes Directional, Point and Spotlight; Nuke's Relight uses point lights. All three can be built from per-pixel positions reconstructed from depth plus normals; the only unusual part is that depth is relative inverse depth with unknown scale and shift, so a 3D light position has to be defined in a normalised, user-controlled depth space.

### Cited Findings
- Resolve Relight FX light types: Directional, Point Source, Spotlight; handles are shown in the OpenFX overlay; Spotlight direction is set by azimuth/elevation. — [Resolve 18.6 manual mirror](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part3278.htm), [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Nuke Relight works with point lights only and needs both a normal and a point-position pass. — [Foundry Relight reference](https://learn.foundry.com/NUKE/content/reference_guide/3d_nodes/relight.html)
- Depth Anything V2 Small is Apache-2.0 (Base/Large/Giant are CC-BY-NC-4.0). Its output is relative inverse depth, higher is nearer, not metric, scale per image. — [Depth-Anything-V2 repo](https://github.com/DepthAnything/Depth-Anything-V2), [ONNX mirror card](https://huggingface.co/inference4j/depth-anything-v2-small)

### Inferences
(Standard formulas, from memory.)
- Pixel position. With inverse depth d_inv (higher = nearer), define z = 1 / (s * d_inv + t) with user-hidden s,t defaults chosen so that the scene spans a fixed range (e.g. z in [1, 1 + Z_range] in "frame-heights"), and P = (x_ndc * aspect * z * tan(fov/2), y_ndc * z * tan(fov/2), z). Because scale and shift are unknown, there is no true metric P; the photographer's handle is a 2D point plus a "height above the scene" slider. The wrong-s,t failure mode is a mis-scaled L vector (light looks closer/farther than expected); a practical remedy is to expose "depth range" as a control or fix it from the percentiles of the depth map (e.g. normalise by the 2nd and 98th percentile, Gaps: robustness untested).
- Directional: L = normalize(-dir), constant over the image. Params: azimuth, elevation, colour, strength, softness.
- Point: L = normalize(P_l - P), r = |P_l - P|; falloff options: inverse-square 1/(r^2 + r0^2) (r0 avoids a singularity; artistic radius), or "smooth window" (1 - (r/R)^2)_+^2 as in game engines (Unreal-style), or an artistic gaussian/linear falloff in image space (ignores depth, most robust against wrong z). Params: position (2D handle + height), radius, falloff, colour, strength.
- Spot: point light with cone factor smoothstep(cos(theta_outer), cos(theta_inner), L_axis·(-L)) (standard). Params: axis direction/target point, inner/outer angle, softness.
- Area/soft lights: cheap fakes are (a) a wider wrap w and wider cone softness, (b) "light wrap" = normal-bending: use N' = normalize(N + b * L) to soften the terminator; (c) blur the diffuse term in screen space with a depth-aware kernel (a few percent of the image width); (d) a spherical-light correction: cos clamp via the "representative point" or the analytic horizon-clipped sphere irradiance (Real-Time Rendering ch.10; not fetched). Prefer (a)+(b): no extra passes and fully deterministic.
- Ambient/fill: a hemispherical term A(N) = 0.5*(1 + N·U) (sky/ground) tinted per colour, applied with the same composite law; or just a constant multiplied gain; in a ratio-image workflow a global ambient is equivalent to exposure and should be left to other nodes.
- Because the light colour is applied in a wide-gamut linear space, scale c_l by white-point-normalised values (equal-energy neutral = (1,1,1)); log encoding is irrelevant inside the node but strength should be in EV or stops to match the log-grading mental model.

### Gaps
- No documentation retrieved for Resolve's falloff law or Nuke's exact attenuation; formulas above are generic.
- Robust ways to fix s,t for relative inverse depth were not researched; the Depth Anything V2 paper (arXiv 2406.09414) and MiDaS/DPT scale-shift alignment literature would be the starting point.

---

## 3. Removing or reducing existing light ("negative light", flatten) and intrinsic decomposition models

### Takeaway
Negative light by dividing or subtracting a synthetic light works as an art control on top of the same gain law, but it cannot know where the real light is. Real "flatten/relight" needs intrinsic decomposition. The best public decomposition work (Careaga and Aksoy) is academic-only, patent pending; Marigold IID weights carry the OpenRAIL++ licence on a Stable Diffusion base and are diffusion models, so neither can ship. A licence-clean option was not found in this session.

### Cited Findings
- Careaga and Aksoy, "Intrinsic Image Decomposition via Ordinal Shading" (ACM TOG 2023): code and models at github.com/compphoto/Intrinsic are "provided for academic use only", citation required, README states "patent pending"; commercial inquiries go to the SFU Technology Licensing Office. Outputs include hr_alb (albedo), dif_shd (diffuse shading) and a residual (input minus diffuse). — [GitHub compphoto/Intrinsic](https://github.com/compphoto/Intrinsic), [project page](https://yaksoy.github.io/intrinsic), [arXiv 2311.12792](https://arxiv.org/abs/2311.12792v1)
- The follow-up "Colorful Diffuse Intrinsic Image Decomposition in the Wild" (SIGGRAPH Asia 2024, TOG) splits a photo into diffuse albedo, colourful diffuse shading and a specular residual, starting from a grayscale decomposition and adding a chroma network; project page marked patent pending; applications named include specularity removal and per-pixel white balancing. — [project page](https://yaksoy.github.io/ColorfulShading), [arXiv 2409.13690](https://arxiv.org/abs/2409.13690) (search snippets only; I did not read the licence page for this one)
- Marigold IID: code is Apache-2.0; the weights I checked (appearance v1-1) are under CreativeML Open RAIL++-M, fine-tuned from stable-diffusion-2; outputs albedo (sRGB), roughness and metallicity; about 768 px recommended, DDIM 1-50 steps. The lighting model card also lists OpenRAIL++-M. — [Marigold appearance v1-1 card](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1), [Marigold lighting v1-1](https://huggingface.co/prs-eth/marigold-iid-lighting-v1-1), [Marigold repo](https://github.com/prs-eth/marigold)
- MID Intrinsics (pseudo ground-truth albedo/shading for the Multi-Illumination Dataset, 1,000 scenes x 25 lights) is CC BY-NC-SA 4.0 research only, labels are model-generated, methodology IP-protected. — [MID Intrinsics](https://yaksoy.github.io/MIDIntrinsics)

### Inferences
- Negative light without decomposition: O = I * max(0, 1 - k*L_map) (or exp(-k L)) darkens regions near a virtual light; this reads as "add shadow/vignette-with-direction", not as removing a real light, and it will darken the wrong side if the real key is on the other side. Presenting it as "Shade" rather than "Remove light" avoids a false promise.
- "Flatten" without albedo: divide by a low-frequency luminance estimate (illumination = edge-aware blur of luminance, i.e. retinex/homomorphic filtering): O = I * (blur(Y)^(-g) * mean). Cheap, deterministic, and standard in photo editing (shadows/highlights, local contrast); it is "reduce shading", not true flattening, and haloes if the blur is not edge-aware (use guided filter, section 6). Standard idea, from memory; no source fetched.
- A learned shading estimator would let relighting use I' = I * S'/S with S' re-rendered from N and L. Whether that improves results over the plain gain law is not demonstrated by any source I retrieved; the Careaga papers show decomposition for editing but I did not read their relighting experiments.
- Licence verdict for the spec: none of Careaga & Aksoy (academic, patent pending), Marigold IID (OpenRAIL++, SD2 base, diffusion), or MID Intrinsics (NC) may ship. They can be used locally to evaluate how much a shading estimate would help, given research-only data rules, but a shipped path would need a model trained by the project on permissively licensed data (training data is the open problem: see section 7).

### Gaps
- Did not find a permissively licensed (Apache/MIT/BSD) intrinsic decomposition model with weights; absence of evidence only, the search was shallow (1-2 queries). Candidates not checked: IntrinsicAnything, RGB-X (Adobe), PIE-Net, other 2024-2026 releases.
- The licence text of the Careaga LICENSE file and the ColorfulShading repository were not read.
- No numbers on model sizes or speed for any IID model were retrieved.

---

## 4. Shadows and occlusion from a single depth map

### Takeaway
Screen-space contact shadows (depth-buffer ray marching) and GTAO/HBAO-style ambient occlusion are well established and cheap in games, but they assume a height field and metric-ish depth. With relative inverse depth and unknown scale they need a user "depth scale" and thickness control, and they produce halos at silhouettes. They are deterministic if written as fixed-step, fixed-order loops without temporal or random jitter.

### Cited Findings
- GTAO (Jimenez, Wu, Pesce, Jarabo, Activision technical memo ATVI-TR-16-01, revised later) claims to beat HBAO in accuracy while being nearly as fast as HemiAO, matches a ground-truth reference, about 0.5 ms at 1080p on PS4 (one source's figure), adds a near-field multi-bounce term and specular occlusion (GTSO). — [Activision research page](https://research.activision.com/publications/archives/practical-real-time-strategies-for-accurate-indirect-occlusion), [paper PDF](https://www.iryoku.com/downloads/Practical-Realtime-Strategies-for-Accurate-Indirect-Occlusion.pdf)
- XeGTAO is an MIT-licensed open implementation (DirectX/HLSL) that uses a 5x5 depth-aware denoise and relies on TAA for temporal accumulation. Falloff-based AO shows too much occlusion from thin features at depth discontinuities (the height-field assumption). — [XeGTAO](https://github.com/GameTechDev/XeGTAO)
- Screen-space shadow ray marching: a typical test flags occlusion when the depth difference of the marched sample falls between 0 and a thickness constant; thickness and bias are scene-scale dependent; too small a thickness misses thin occluders, too large makes false shadows at silhouettes and grazing angles; a depth buffer behaves like "stacked duplo bricks" so point-sampling near the ray origin causes false shadowing; one mitigation is to require occlusion under both point-sampled and bilinear depth; comparing in non-linear depth reportedly helped one developer. Unreal's constant sample count means noise grows with shadow length. — [Stachowiak gist (h3r2tic)](https://gist.github.com/h3r2tic/9c8356bdaefbe80b1a22ae0aaee192db), [Unreal contact shadows](https://dev.epicgames.com/documentation/en-us/unreal-engine/contact-shadows-in-unreal-engine), [Unity HDRP contact shadows](https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@12.1/manual/Override-Contact-Shadows.html), [GameDev.net thread](https://hehe.gamedev.net/forums/topic/713014-screen-space-shadows-erroneous-shadowing-artifact)

### Inferences
(Standard formulas, from memory.)
- Screen-space shadow: for pixel p with depth z_p and light direction in view space L, march samples q_i = p + (i/n) * len * L_xy (in image space) with ray depth z_ray(i) = z_p - (i/n) * len * L_z (with sign convention for inverse depth to be fixed). Occluded if 0 < z_ray(i) - z_scene(q_i) < thickness for some i. Soft shadow: accumulate a penumbra factor, e.g. s = min over i of clamp(k * (z_ray - z_scene)/ (i/n), 0, 1) (the distance-ratio soft shadow trick), not verified against a source. Cost: O(N_pixels * n_steps) texture reads; typical n = 16-64; about 16-64 reads per pixel, so a 24 MP image needs roughly 0.4-1.5 G reads per light, feasible on GPU (tens of ms) and slow-ish on the CPU reference (seconds), tilable.
- GTAO (as in paper, from memory): for each of n_dir slice directions phi, find horizon angles h1, h2 on both sides; visibility a(phi) = 0.25 * ( -cos(2h1 - n) + cos(n) + 2 h1 sin(n) + -cos(2h2 - n) + cos(n) + 2 h2 sin(n) ), n = projected normal angle; AO = mean over slices weighted by projected normal length; with a radius falloff. Bent normal = visibility-weighted mean direction of the unoccluded cone. Typical n_dir = 2-4, n_steps = 6-12 per side. Cost per MP is low (about 50-200 reads), but a ground-truth quality needs larger n.
- Artefacts specific to this project: (1) relative inverse depth is affine in 1/z, so the occlusion thickness and radius change meaning across the image unless depth is first mapped to a pseudo-metric z (section 2); (2) monocular depth networks smooth thin structures (hair, railings): AO there is wrong; (3) depth discontinuity halos in AO: use the range check from XeGTAO's falloff and a depth-aware denoise; (4) back-faces and off-screen: samples falling outside the frame must be defined (clamp, treat as unoccluded) and the choice affects tile seams, so the tile planner needs a halo equal to ray length.
- Determinism: use fixed, hardcoded slice/step offsets (e.g. an interleaved gradient pattern indexed by pixel coordinates, or a precomputed blue-noise table in the repository) rather than runtime RNG; no temporal accumulation; fixed loop order; f32 GPU vs f64 CPU parity bounded by explicit tolerances; march on a fixed grid (no data-dependent branching on float equality). Noise from a fixed dither pattern is then repeatable and can be removed by a depth-aware blur (guided filter) with fixed radius.
- Good enough option: skip shadow marching for v1; use an AO-only "occlusion" modulation on the ambient/fill term, and a light-direction-aware "bent normal" diffuse.

### Gaps
- GTAO, HBAO and SSAO original papers and the GPU Gems chapters were not fetched; formulas above are from memory.
- No cost-per-megapixel measurements for lavapipe/Metal were found; the reads-per-pixel figures are arithmetic estimates.
- Real evidence on how monocular relative depth degrades screen-space shadows is not covered by any source I found.

---

## 5. Face/portrait relighting (background only)

### Takeaway
Portrait relighting papers rely on light-stage data and learned intrinsic or lighting networks with explicit diffuse and specular modelling; none is shippable here. They justify masking people separately and handling skin and eyes with specific rules, but they are not a path for the product.

### Cited Findings
- Total Relighting (Pandey et al., Google, SIGGRAPH 2021): from a single RGB portrait and a target HDR environment, separate networks estimate foreground/alpha, then relight and composite; per-pixel lighting representation modelling diffuse and specular appearance separately, handles non-Lambertian effects such as highlights. — [Google Research page](https://research.google/pubs/pub50278/), [paper](https://augmentedperception.github.io/total_relighting/total_relighting_paper.pdf), [project](https://augmentedperception.github.io/total_relighting)
- SwitchLight (Kim et al., Beeble AI/NYU, CVPR 2024) decomposes a portrait into normal, albedo, roughness and reflectivity (specular) and neural-renders under the target light; adapted masked-autoencoder backbone, U-Net based. A third-party description adds a fine-grained matting stage. Lux Post Facto (arXiv 2503.14485) uses a conditional video diffusion model. — [SwitchLight arXiv 2402.18848](https://arxiv.org/abs/2402.18848?context=cs), [CVPR 2024 supplement](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Kim_SwitchLight_Co-design_of_CVPR_2024_supplemental.pdf), [Lux Post Facto](https://arxiv.org/html/2503.14485v1)
- Related: "Learning to Relight Portrait Images via a Virtual Light Stage and Synthetic-to-Real Adaptation" (arXiv 2209.10510) cites light-stage-trained methods as the prior. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2209.10510)

### Inferences
- Practical takeaways for a non-learned node: face mesh normals (e.g. from landmarks) are better than a generic depth-gradient normal on faces; skin wants wrapped diffuse with a slight red shift (section 1) and a restrained specular lobe; catchlights (eye reflections) are a separate neural/hand-authored effect and are out of scope; do not brighten the eye whites or teeth via the light map (mask them using the existing Face Refinement masks).
- Patent and licence caution: Google lists a patent family on learned illumination (Google Patents US12307733B2 appeared in search results; relevance to Total Relighting itself not verified).

### Gaps
- No details on face-mesh-normal methods, skin BRDF numbers or eye-catchlight techniques were retrieved. The Total Relighting paper body and SwitchLight paper body were not read; only abstracts/snippets.

---

## 6. Edges: halos, low-resolution normals/depth, guided/joint-bilateral upsampling

### Takeaway
The photo is full-resolution, the depth network output is low-resolution; upsampling with the photo as guide (joint bilateral or guided filter) and re-normalising normals afterwards is the standard answer. The guided filter has no gradient-reversal artefacts and has a closed form with box filters (O(N), deterministic).

### Cited Findings
- Guided filter (He, Sun, Tang): local linear model q_i = a_k I_i + b_k inside window w_k, a_k = (mean(I p)_k - mu_k * pbar_k)/(sigma_k^2 + eps), b_k = pbar_k - a_k mu_k; outputs average coefficients over windows covering the pixel (q_i = abar_i I_i + bbar_i); edge-preserving like the bilateral filter without gradient reversal; joint upsampling is a listed application; Fast Guided Filter exists (arXiv 1505.00996). — [He et al. PAMI 2012 PDF](https://people.csail.mit.edu/kaiming/publications/pami12guidedfilter.pdf), [Fast Guided Filter](https://arxiv.org/pdf/1505.00996)
- Joint bilateral upsampling (Kopf, Cohen, Lischinski, Uyttendaele, SIGGRAPH 2007): spatial filter (truncated Gaussian) on the low-res solution, with a range filter on the high-res guidance image. — [Kopf JBU page](https://johanneskopf.de/publications/jbu), [paper PDF](https://johanneskopf.de/publications/jbu/paper/FinalPaper_0185.pdf)
- Contact-shadow and AO artefacts also concentrate at depth discontinuities (see section 4). — [XeGTAO](https://github.com/GameTechDev/XeGTAO)

### Inferences
(From memory / standard.)
- JBU: D_hi(p) = (1/k_p) * sum over low-res neighbours q of D_lo(q) * f_s(|p-q|) * f_r(|I_hi(p) - I_hi(q)|), with f_s, f_r gaussians; f_r uses the guide at the high-res position (Kopf's trick is to evaluate it on the full-res image only). Guide choice here: log luminance or scene-linear RGB tone-mapped, not display-referred sRGB, so the weights are stable under exposure changes (important: an exposure edit upstream must not change the depth edges; use a fixed, exposure-normalised guide, e.g. the input to the pipeline before grading).
- Guided filter: with a 1-channel guide, a_k = cov(I,p)/(var(I)+eps); eps around 1e-3..1e-2 of the guide's range squared; radius 4-16 px at full res; cost is about 6-10 box filters per channel (O(N)); box filters via integral images need f64 on the CPU and care at 24 MP in f32 (catastrophic cancellation in var = E[I^2] - E[I]^2; use mean-shifted values or a two-pass formula, parity test required).
- Normals: filter components (nx, ny, nz) of the normal (or filter depth and derive normals from it), then re-normalise: N = v/|v| with a fallback to (0,0,1) if |v| < tiny; filtering unit vectors shrinks |v| in curved areas, so always normalise after the filter and before shading; for the guided filter apply it per channel. Alternative: filter the depth/inverse-depth and compute N = normalize((-dz/dx * sx, -dz/dy * sy, 1)) from central differences scaled by the pixel size in z units (needs the pseudo-metric z of section 2; noisy for network output, so smooth first).
- Halo causes and fixes: (a) normals blend across a silhouette, creating a shading ramp at the edge: use edge-aware filtering with the photo as guide, and a small trimap-like mask from the subject mask (the app already has masks) so shading is held constant across the silhouette; (b) lights near the silhouette on the background side: fade the light by a depth-edge confidence (|grad depth| high gives lower weight); (c) fine structures (hair) get wrong normals: fall back to flat N_0 = (0,0,1) where guide-variance is high and depth confidence is low.
- Determinism: fixed neighbourhoods, fixed summation order (row-major), f64 on the CPU reference; the GPU parity tolerance for box filters via prefix sums should be stated per kernel.

### Gaps
- The Fast Guided Filter and the weighted/gradient-domain variants were not read.
- No data on the resolution at which the planned normal model will run, so the upsampling factor is not known.

---

## 7. Evaluation without our own measurements

### Takeaway
The MIT Multi-Illumination Dataset (CC-BY, 1,000+ scenes x 25 lights) is the best public relighting ground truth and is licence-compatible for evaluation; it is indoor-only, flash-direction-based, and small-gamut JPG/EXR. Laval's HDR sets are non-commercial/academic with access terms and are not suitable for anything but local evaluation under their own agreement. Metrics are standard (PSNR/SSIM/LPIPS), but ground truth for "removing existing light" has none outside pseudo-labelled sets.

### Cited Findings
- MIT Multi-Illumination (Murmann, Gharbi, Aittala, Durand, ICCV 2019): more than 1,000 real interior scenes each lit under 25 lighting conditions; "All data licensed under CC-BY"; downloads: JPG (test 190 MB, train 6.6 GB), EXR HDR (test 1.5 GB, train 50 GB), RAW full-resolution over 2 TB; Python SDK on GitHub. — [Dataset page](http://projects.csail.mit.edu/illumination/), [arXiv 1910.08131](https://arxiv.org/abs/1910.08131v1)
- Licence conflict: the MIT DSpace record for the paper lists CC BY-NC-SA, but that applies to the paper record; the dataset page says CC-BY. — [MIT DSpace](https://dspace.mit.edu/handle/1721.1/129681) versus [dataset page](http://projects.csail.mit.edu/illumination/)
- MID Intrinsics derived albedo/shading labels: CC BY-NC-SA 4.0, research only; labels are model-generated pseudo ground truth. — [MID Intrinsics](https://yaksoy.github.io/MIDIntrinsics)
- Laval Indoor HDR dataset (2100+ panoramas, Canon 5D III): free preview of 100 samples for academic/non-profit only; non-profit/government-sponsored licence excludes commercial use and redistribution of the data or derivations; for-profit licence available. The Laval photometric indoor HDR dataset needs a signed licence agreement; the Laval Indoor Spatially Varying HDR dataset is academic/non-profit only, no commercial use of the data or derivations. — [Laval hdrdb page via mirror](https://2.ravana69.workers.dev/http/indoor.hdrdb.com), [Beyond the Pixel, ICCV 2023](https://arxiv.org/abs/2304.12372v3), [PanDORA dataset page](https://lvsn.github.io/pandora/dataset/index.html)
- Careaga and Aksoy evaluate decomposition on MID-derived data (MID Intrinsics) — [MID Intrinsics page](https://yaksoy.github.io/MIDIntrinsics) (specific metrics not read).

### Inferences
- Use of MID for evaluation of a rule-based node: pick a base photo (a diffuse-lit flash direction or the all-lights average) and a target flash direction; the image-formation fit is I_target = I_base * gain(N, L_target). With MID's 25 directions on a roughly known hemisphere (the flash points toward the ceiling/walls, direction information is in the SDK; the exact geometry was not verified), compute metrics between relit prediction and the real target frame after a global exposure match. Because the node cannot know the true flash geometry, an oracle test ("best single light direction/strength from a small grid") measures the ceiling of the method, which is an honest upper bound.
- Metrics (standard): PSNR on scene-linear data, ideally after a log or Reinhard-style tone map (raw linear PSNR is dominated by highlights); SSIM on the tone-mapped luminance; LPIPS on sRGB-rendered crops (pretrained AlexNet/VGG weights: check licence; the original LPIPS code is BSD-2, weights derived from ImageNet nets, treat as test tooling only); shading-only error: compare log(I_target/I_base) with log(gain_predicted), i.e. a log-ratio RMSE, which removes albedo and tests the shading law directly; scale-invariant MSE (Grosse et al.) and WHDR-style ordinal tests are the established intrinsic-image metrics (not fetched).
- Because neither evaluation set contains faces in a usable licence-clean form, and the project forbids its own measurements, a qualitative plan is needed for portraits: contact sheets (fixed set of 20-30 public CC0/permissive images from the repository's test-photo list; each rendered at 5 light azimuths x 2 strengths with identical settings), blind A/B tests among composite laws, plus failure-mode galleries (hair edges, glasses, glossy objects, thin structures, back-lit subjects, clipped highlights, noise at ISO 12800).
- Determinism and parity tests: golden images per kernel per light type; CPU f64 vs GPU f32 max abs error tolerance stated per kernel; gradient/box filter kernels at 24 MP, tile-edge continuity tests (a tile boundary must give identical output to a whole-frame render, relevant to the screen-space ray lengths).

### Gaps
- Laval outdoor HDR licence and other relighting datasets with permissive licences (e.g. OpenRooms, InteriorVerse, Hypersim, Falcor/synthetic sets, face datasets like FFHQ, Multi-PIE, FFHQ-relight, Lumos) were not checked; their licences are unknown to me and several are likely non-commercial.
- The structure of MID's 25 flash directions and probe data was not read in detail.
- No published benchmark numbers (PSNR/SSIM/LPIPS) for rule-based or ratio-image relighting on MID were retrieved, so no target thresholds can be quoted.

---

## Cross-cutting recommendations for the spec writer (all inferences, mine)
1. Light model: directional + point + spot with wrapped Lambert (w default about 0.2, per-channel for skin masks), no specular in v1, optional sheen later; soft area look via wrap and normal-bending.
2. Composite: O = I * (1 + k * c_l * L_map) in scene-linear (or O = I * exp(k * signed L_map) for symmetrical +/- EV control); avoid screen and "add light colour" except as an explicit Glow option.
3. Geometry: pseudo-metric z from the relative inverse depth with user "depth range"; normals from the planned normal model, guided-upsampled with the exposure-normalised photo as guide, normalise after filtering; fade lights across depth/mask edges.
4. Shadows/occlusion: optional second milestone, GTAO-style horizon AO (fixed pattern, no temporal) before screen-space ray-marched shadows; tile halo = ray length.
5. No intrinsic decomposition in v1; keep an "existing light" estimate to a guided-filter retinex variant labelled as "Flatten shading".
6. Evaluation: MID (CC-BY) oracle-fit test for the shading law; contact sheets and blind A/B for portraits; strictly local use of NC data.

Licence watchlist: Depth Anything V2 Small Apache-2.0 (ok); DSINE (normals) licence unresolved (a copy shows an Imperial College licence agreement, not MIT; official LICENSE not read; weights licence unknown) — [DSINE GitHub](https://github.com/baegwangbin/DSINE), [mirror LICENSE](https://huggingface.co/ysmao/pyscenekit/blob/main/dsine/LICENSE); Marigold normals (OpenRAIL++ per a Replicate wrapper) and StableNormal are diffusion-based; none of the normal estimators was cleared in this session.
