# DaVinci Resolve Studio "Relight" ResolveFX: exact controls and workflow

Source-quality warning for the writer. I could NOT read Blackmagic's own manual text. Every attempt failed: the 18.5 New Features Guide URL guess returned 404 and a different URL returned only an unreadable PDF dump; the 21.1 Reference Manual PDF exceeded the fetch size limit; the steakunderwater.com mirror of the 18.6 manual (parts 3251, 3276, 3277, 3278) returned 503 on every try. The best source I did read is a third-party article (DaVinci Resolve Club) that says it is based on the 21.1 Reference Manual, and it is itself a summary. Search snippets of the mirror (18.6 manual) give three first-hand-looking manual phrases. Control labels below are therefore "as reported by a manual-based summary", not verified against the UI. Verify against the 21.x manual PDF (documents.blackmagicdesign.com) before the spec fixes labels.

## 1. Manual's Relight section: headings, control names, ranges, defaults

### Takeaway
Control names, grouped by job, are reported consistently by two summaries. No source I could read gives numeric ranges or defaults. Exact UI labels (e.g. "Brightness" vs "Strength") are uncertain because the summary gives alternatives.

### Cited Findings
- The effect lives in the Resolve FX Refine group (Open FX panel), is applied to a corrector node, and is Studio-only. The free edition can apply it, but output is watermarked. Added in 18.5, runs on the DaVinci Neural Engine. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/) (cites the 21.1 Reference Manual)
- Manual groupings, as reported: "Light Properties" and "Diffuse Reflection Properties". The article states it gives no numeric ranges or defaults for any control. — [DaVinci Resolve Club (.md)](https://davinciresolveclub.com/davinci-resolve-relight.md) and fetch summary of [the page](https://davinciresolveclub.com/davinci-resolve-relight/)
- Light type selector (a Settings list): Directional, Point Source, Spotlight. Manual-derived definitions: Directional "creates a light source that emits from a specific direction at an infinite distance"; Point Source emits from a central point; Spotlight is a point source directed into a cone. — [search result quoting the 18.6 manual mirror](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part3278.htm) (page itself unreadable; text came via search summary), consistent with [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Control names reported by job (the article gives two candidate words per row, so exact labels are unconfirmed):
  - Strength: Brightness. Scales the grade made in that node; adds no light by itself.
  - Edge of light: Softness or Contrast. How harsh the light-to-dark transition is; Softness works by changing the emitter size.
  - Falloff: Distance Falloff or Reach. How fast reflections dim with distance from the light.
  - Shine: Glossiness, Specularity. Metallic sheen / how shiny.
  - Shadow fill: Shadow Softness. How far light reaches into shadows via ambient reflections.
  - Spotlight cone: Beam Angle, Edge Softness.
  — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Position controls: Light Source XYZ (Point Source and Spotlight); Azimuth/Elevation XY (Directional); Spot Target XY (Spotlight, base of the cone); checkboxes "Source Follows FX Tracker" (Point, Spot) and "Spot Follows FX Tracker" (Spot target). Directional has no position so it cannot be tracked. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/); the Source/Spot Follows FX Tracker and Spot Target XY names also appear in the search summary of the [18.6 manual mirror](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part3278.htm)
- Viewer widgets (shown only when the Viewer is in "Open FX Overlay" mode): Directional = emitter with red rays sets the angle; Point Source = emitter moves X/Y, a ring sets Z; Spotlight = emitter and Z ring plus a target handle and a cone circle. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Surface-map controls: "Output Surface Map" checkbox (node then only analyses; its light controls disappear); "Surface Map" dropdown with "Use Internal" or "Use Input 2" (Videvo's tutorial calls it "Import from Input 2", per search summary, so the label differs by source/version); "Relighting Map Preview" checkbox (grayscale view of the light); Advanced Options > Blanking Regions: "Auto + Extra Crop" (stops light blending into letterbox bars); "Reinterpret Left/Right", "Reinterpret Up/Down", "Rescale Oversaturated" (for external normal maps, i.e. the axis-flip and rescale options). — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Node Cache: set Playback > Render Cache > User, then turn Node Cache On for the surface-map node. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Mixing Light confirms an external-normals path exists with "input surface map rescale" and "axis reinterpretation" controls, and says supplying normals bypasses the GPU-heavy ML analysis. The page is members-only so it lists no option values. — [Mixing Light, Part 2](https://mixinglight.com/color-grading-tutorials/relight-resolvefx-normal-maps-part-2)

### Inferences
- No controls for "detail", "smoothing" or "quality" of the surface map were reported by any source. Inferred: they do not exist as sliders (not proven; the summary might omit them).
- Because Brightness only scales a grade, there is probably no light colour picker on the node itself: colour comes from grading the Alpha-driven node (see section 2). Not confirmed.

### Gaps
- Exact UI labels, slider ranges, defaults, units (degrees for azimuth/elevation, pixels or normalised for XYZ): not found. Needs the PDF or the app.
- Whether the node has any colour control: not found.

## 2. How the result reaches the image (lit image vs. matte)

### Takeaway
Relight does not output a lit picture. It writes a light map (the lighting matte) into the node's Alpha channel; the user then grades that node (Gain, tint, saturation), and the grade is applied through the light map. With no grade the image looks unchanged.

### Cited Findings
- "The light lives in the node's Alpha, so the image won't change until you grade it. The Brightness slider only scales your grade." Quick start: apply to a corrector node, choose light type, place light, check with Relighting Map Preview, turn the preview off, raise Gain or add colour in that node. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/) (paraphrase of the 21.1 manual; quote is the article's wording, I could only see it through a summarising fetch)
- Mixing Light describes it as ML generating a normals map from the image and building a "lighting matte" from that, which can be adjusted with conventional grading tools; Power Windows and Depth Map isolation can limit the effect. — [Mixing Light fixed node tree](https://mixinglight.com/color-grading-tutorials/relight-resolvefx-fixed-node-tree)
- No Fusion/Color output selector (e.g. "light map only" vs "composite") was reported. The only output switches are Output Surface Map (analysis-only mode) and Relighting Map Preview (grayscale view). — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Fusion page version: node "Relight [RLT]" with three inputs: image, Effect Mask, and Normals (external normal map). Documented pattern: ColorCorrector into a Merge foreground, Relight into the Merge's effect mask, so the corrector supplies the light and Relight says where it appears. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Depth: the article says it "gives an illusion of depth", does not compute 3D relationships, cannot cast shadows, and produces no depth information. It works best as fill, kicker or warm wash on an already well-lit subject. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/). NoFilmSchool's description of "a depth map preview" appears to be loose wording for the Relighting Map Preview / surface map. — [No Film School](https://nofilmschool.com/blackmagic-davinci-resolve-relight-fx-tool)

### Inferences
- A design that outputs a lit image directly would be a departure from Resolve; Resolve's matte-plus-grade split is its way of reusing the Color page's grading tools. A photo-app node could keep that idea as "light map + a grade applied through it".
- Whether the light map is a single-channel luminance-like matte (the "grayscale" preview suggests so) is inferred.

### Gaps
- Whether the Alpha is straight, premultiplied, or can exceed 1: not stated in anything I read.

## 3. Documented workflow

### Takeaway
Blackmagic recommends two nodes (cached surface-map analysis, then a cheap lighting node), optionally with a Magic Mask for subject isolation and the FX tracker for moving subjects.

### Cited Findings
- Two-node setup: node A with Relight, Output Surface Map on, Node Cache on; node B with Relight, its second RGB input fed from A, Surface Map set to "Use Input 2". One map can feed several lighting nodes. Reason: building the map is the slow step; lighting an existing map is fast; a single node redoes the analysis on every light drag. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/); Blackmagic's recommendation of the two-node split is echoed in [No Film School](https://nofilmschool.com/blackmagic-davinci-resolve-relight-fx-tool) and in the manual wording seen in search results ("Use Input 2")
- Magic Mask: build the mask in its own node; feed its RGB into both Relight nodes and its Alpha into the lighting node so light stays on the subject. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Day-for-night: article describes an inverted-Alpha approach but prefers a separate darkening node feeding the lighting node's RGB input, then restoring light with Gain. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Tracking: select the lighting node, add an FX Tracker point on a high-contrast detail, track, then enable the Follows FX Tracker checkboxes. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Blackmagic-listed uses (as reported): recreate a missing light, match a stronger light to another shot, day-for-night. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Mixing Light's fixed node tree: one cached surface map, four preset light nodes, four corrector nodes in a compound node, as a reusable template. — [Mixing Light](https://mixinglight.com/color-grading-tutorials/relight-resolvefx-fixed-node-tree)

### Inferences
- For a still-photo app, the cache of the surface map is easy (one frame), so the two-node split can be one internal analysis step cached per photo.

### Gaps
- Magic Mask wiring relies on a single summary; not checked against the manual.

## 4. Changes in Resolve 19, 20, 21

### Takeaway
I found only speed claims and a Fusion node; no new light types or controls reported for 19-21. Evidence is thin.

### Cited Findings
- Resolve 21 beta 4 coverage lists "Up to 2x faster Relight tool" under Fusion Page changes (the only mention of Relight in that article). — [No Film School beta 4](https://nofilmschool.com/davinci-resolve-beta-4-update)
- A search snippet attributes "up to 6x" faster Relight and Depth Map to a CG Channel piece on Fusion Studio 21.0; I could not open that page (403), so this is unverified and conflicts with the 2x figure (could be different baselines or tools). — [CG Channel (search result only)](https://www.cgchannel.com/2026/09/blackmagic-design-releases-fusion-studio-21-0/)
- The Fusion Relight [RLT] node with a Normals input exists in the 21.1 manual per the third-party summary. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- GPU throughput on PugetBench (user uploads, mixed versions): about 19 fps on RTX 5090, 14 on RTX 5070 Ti, 5 on M4 Max, 2.3 on M4 Pro. Caveat from the source: aggregated, unlabeled versions. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)

### Inferences
- The Fusion node probably arrived after 18.5 (Mixing Light's Fusion/normals tutorials suggest it was available by 18.6-19), but I have no dated source; treat introduction version as unknown.

### Gaps
- Resolve 19 and 20 New Features Guide text on Relight: the PDFs were not readable here (search listed them: documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_19_New_Features_Guide.pdf and ..._20_...). Not read.
- Any new light types or controls in 19-21: none found, not proven absent.

## 5. User-reported limitations and artefacts

### Takeaway
Little first-hand complaint material found. Documented limitations are no shadows, no real depth, heavy compute; practical complaints found were operational (black map, slowness).

### Cited Findings
- Manual-derived limits: no shadows, no depth output, illusion of depth only; works best on subjects already reasonably lit; cannot replace a missing key light. Light can spill past the subject (use window, qualifier or Magic Mask). — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Blackmagic forum thread "Relight Surface Map Just Black": causes reported were Relighting Map Preview ticked, or Surface Map set to Input 2 with nothing connected (per search summary; thread page returned 403). — [Forum thread](https://forum.blackmagicdesign.com/viewtopic.php?p=1136448)
- No Film School (18.5 era) called it resource-intensive and in beta, and said it is not a substitute for real lighting. — [No Film School](https://nofilmschool.com/blackmagic-davinci-resolve-relight-fx-tool)
- Mixing Light raises "set-and-forget black box" as an open question and notes results depend on ML-estimated normals, not real geometry. — [Mixing Light](https://mixinglight.com/color-grading-tutorials/relight-resolvefx-fixed-node-tree)
- Troubleshooting from the summary: no visible change means preview is on or Gain not raised; light bleeding into black bars needs Blanking Regions "Auto + Extra Crop"; wrong-side external normals need Reinterpret options. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)

### Inferences
- Estimated-normal quality is the likely cause of flat or odd lighting on faces and hair, which is why Blackmagic added external normals; no source confirms halos or skin problems specifically.

### Gaps
- No reports of halos, flat normals or skin issues from Blackmagic forum, Casey Faris, Darren Mostyn or Alexis Van Hurkman: not found. Forum search returned only the black-map thread. YouTube transcripts were not accessible.
- Videvo's tutorial page redirected away (301 to freepik.com/blog), and the 3D World / Skillshare / Everand pieces were not fetched.

## Priority follow-ups for the spec writer
1. Download the Resolve 21.x Reference Manual PDF locally (too large for the fetch tool) and read the Relight section for exact labels, ranges and defaults.
2. Confirm the 19/20 New Features Guide Relight entries the same way.
3. Check whether a colour control exists on the node.
