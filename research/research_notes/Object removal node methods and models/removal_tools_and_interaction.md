# Object and spot removal: how existing tools work and how people drive them

Research notes for the Yellowmoon Object Removal node (one node: heal for small marks, fill for larger objects). Written 2026-12-12.

## Reading guide and source quality

- **Adobe Help Center (helpx.adobe.com) and Capture One support (support.captureone.com) returned HTTP 403 to my fetches.** Every Adobe and Capture One claim below therefore comes from search-engine summaries of those pages, from third-party tutorials I could open, or from Adobe Community threads. Where I rely on a summary of an Adobe page I say "per search summary of ...". Treat exact Adobe labels as **not verified** until someone opens the page in a browser.
- **Blackmagic's reference manual PDF was not opened.** Resolve control names come from a third-party page that cites the DaVinci Resolve 21.1 Reference Manual (davinciresolveclub.com), from Frame.io, Larry Jordan and PremiumBeat. Labels are second-hand and marked as such.
- Statements marked **[inference]** are mine, not a source's.
- Community-forum claims (e.g. the 2048 px patch limit) are user reports, not vendor statements.

---

## 1. Adobe Lightroom Classic / Lightroom / Camera Raw

### Modes and naming
- The Healing tool was renamed **Remove** in Lightroom Classic 13.3 (May 2024). Per search summary of Adobe's "Use the Healing tool" page, Remove uses Generative AI by Adobe Firefly to fill the selection. Modes are **Remove, Heal, Clone**, switched with mode icons. https://helpx.adobe.com/lightroom-classic/help/healing-tool.html (403; search summary only).
- Older docs call the non-generative AI fill "Content-Aware Remove"; current docs list "Remove". Julieanne Kost's 2022 post says that in Content-Aware Remove mode "this mode doesn't display the source area" (the source is chosen automatically). https://jkost.com/blog/2022/11/tips-and-tricks-for-removing-dust-imperfections-and-distracting-elements-in-lightroom-classic.html
- Aperture and Light (Jan 2026) describes the three modes in plain terms: Remove = paint over an object, Lightroom "analyzes the surrounding area and replaces it intelligently", no source selection, "best for random distractions like sticks, pebbles, and stray branches". Heal = click a spot, Lightroom chooses a source you can adjust, "blends tones and texture", suits sensor dust and small blemishes. Clone = click the target, then drag the source, copies pixels directly, suits repeating patterns and hard edges where blending can look "mushy". https://www.apertureandlight.com/2026/01/how-to-use-lightrooms-remove-tools-remove-heal-clone/

### Generative Remove, Detect objects, variations
- Per search summary of Adobe's "Remove distractions in a photo with Generative Remove": suited to "vehicles, signboards, poles, and more, even on complex backgrounds"; if **Detect objects** is on, "Lightroom Classic will also identify the shadow and reflections (if any) around the object and include it in the selection"; it produces **three variations** to choose from; **an internet connection is required**; generative credits are not deducted in Lightroom Classic (summary wording). https://helpx.adobe.com/lightroom-classic/desktop/process-and-develop-photos/remove-tool.html (403; search summary only).
- Lightroom Classic 14.0 (Oct 2024): "improved selection with object detection"; Detect Objects lets you brush roughly and have the object found (search summary of Adobe's Oct 2024 feature summary). https://helpx.adobe.com/lightroom-classic/help/whats-new/2025.html
- Lightroom Classic 14.5 (June 2025): Reflections and People under **Distraction Removal**; filters "Has Reflections removal" and "Has Distracting People removal" in Metadata and Smart Collections (search summary). https://helpx.adobe.com/lightroom-classic/desktop/help/whats-new/2025-4.html
- In LR 14 Adobe "simplified" the Remove UI by hiding the **Opacity** slider until after Remove has been clicked (community report). https://community.adobe.com/t5/lightroom-classic-discussions/p-generative-remove-feedback-lr-classic-amp-lr-eco/m-p/14962044
- Community advice: turn **Detect Objects off** for long thin things (wires, poles); it does badly on skinny objects. https://community.adobe.com/questions-675/why-is-it-so-difficult-to-remove-electrical-cables-with-lightroom-1617777

### Wires and power lines
- No one-click wire removal in Lightroom Classic as of the sources found; the Adobe idea thread "AI remove power lines" is still open, and the community workaround is Generative Remove by hand or a round trip to Photoshop's **Find Distractions > Wires and Cables**. https://community.adobe.com/t5/lightroom-classic-ideas/p-ai-remove-power-lines/idi-p/15413258
- Luminar Neo's automatic power-line removal had "almost random removal" on non-power-line cables, residue, and removed a light bulb and poles (Fstoppers). https://fstoppers.com/software/how-effective-are-luminar-neos-automatic-sensor-dust-and-power-line-removal-613070

### Dust: Visualize Spots, Distraction Removal > Dust
- **Visualize Spots** inverts/high-contrasts the image so dust shows; shortcut **A**; a slider (called **Threshold** in the Lightroom CC help, per search summary) sets the contrast threshold. Newer versions moved the slider from the Toolstrip to the Remove panel. https://expertphotography.com/spot-removal-lightroom ; Kost post above.
- **Distraction Removal > Dust** (Develop > Remove): per search summary of Adobe's "Remove sensor dust in a photo" (updated Oct 2025), choose Dust under Distraction Removal and Lightroom detects and removes spots; click the photo to add more; **Size** slider changes the size of the removed areas; a removed spot can be selected, refreshed or deleted. https://helpx.adobe.com/lightroom-classic/help/distraction-removal-dust.html (403; search summary only).
- **Syncing dust:** "Choose Copy Settings, set **Dust** under Remove"; **detection runs again in each photo when pasted**, to account for changes in spot size and location (search summary of the same page). This is a notable design: the dust setting is a *request to detect*, not a list of coordinates.
- Classic spot sync is by coordinates: "Copy the healing from one image, enable Healing on the next, and paste" or Sync; Kost says "Check each image afterward, since content often varies". Adobe Community: after sync the best source for each image may differ; sampling from the same spot only happens if you moved the source manually on the first image. https://community.adobe.com/t5/lightroom-classic-discussions/p-sync-copying-a-local-adjust-spot-crop-results-in-wrong-size-and-position/td-p/12248578

### Controls and shortcuts (Kost 2022, still-valid for Heal/Clone)
- **Source point:** Heal and Clone show the source as a second circle joined by an arrow/line (inference from the UI; Kost does not describe the line). Command/Ctrl-drag creates a spot and drags to define the source manually. **Refresh** button or **/** picks a new auto source for an existing spot. Arrow keys nudge the source (Shift = bigger steps).
- **H** toggles the overlay; **Q** selects the last-used healing tool; **[ ]** brush size, **Shift+[ ]** feather (Clone/Heal only); Option/Alt-click deletes a spot, Option/Alt-drag over several spots batch-deletes. https://jkost.com/blog/2022/11/tips-and-tricks-for-removing-dust-imperfections-and-distracting-elements-in-lightroom-classic.html
- Brush size via scroll wheel, feather via the brush panel (Aperture and Light). Opacity exists for Heal/Clone (search summary), not mentioned by that article.

### AI blemish removal (portraits)
- Lightroom's **Blemishes Removal** (Detail view, Remove panel, Distraction Removal section): AI detects temporary blemishes and permanent natural marks on faces. Sliders: **Blemishes** (temporary, at 100 removes all detected) and **Natural Marks** (moles and freckles, default 50). Face selector: one detected face or **All People**. **Refine brush** with **Restore** (bring back a mole you want) and **Remove** (clear a mark not detected), plus Size, Overlay Color, Clear. https://community.adobe.com/announcements-678/remove-blemishes-moles-and-freckles-with-the-ai-powered-blemishes-removal-tool-1656834
- Adobe's skin guidance (search summary of "Use the Healing tool" / blemish pages): Heal/Clone are the tools for smaller areas such as sensor spots and pimples; Heal "samples texture from another part of your image"; Generative Remove is positioned for large objects or distractions.

### Storage
- Spots are stored as develop parameters in the catalogue and XMP, non-destructively. Sample XMP from Lightroom 6.4 shows `RetouchAreas[n]/crs:SpotType` with value `heal` and `crs:SourceX` etc. (a university collection; old, structure may have changed). https://aahvrc.colorado.edu/luna/servlet/detail/ArtArtHi~1~1~1731~123369
- Raw: XMP in a sidecar file; Lightroom Classic 15.0 also writes an extra ACR sidecar (search summary). https://helpx.adobe.com/lightroom-classic/help/metadata-basics-actions.html
- Generative results: I did not find how the generated pixels are stored. **Not verified.** [inference] Adobe must keep either cached generated patches or re-request them, since the edit is non-destructive and works offline afterwards in practice.

### Crop, rotate, geometry
- Spot removal works only inside the original image boundary; it cannot fill empty corners from straightening (Adobe Community answer). https://community.adobe.com/t5/lightroom-classic-ideas/p-restrict-healing-areas-to-the-cropped-areas-of-the-image/idi-p/14473147
- After cropping, the whole uncropped picture is still the source pool (one user reports sources near edges using pixels outside the crop; same thread). Many bug reports of sync/copy of spots and crops going wrong on rotated portrait photos (spots rotated 90 degrees; wrong size and position). https://community.adobe.com/t5/lightroom-classic-bugs/p-copy-sync-crop-and-spot-removal-wrong-results-at-portrait-photos/m-p/12420712
- Order-of-operations: do spot removal before AI masks such as Sky; reported issues otherwise. https://community.adobe.com/t5/lightroom-classic-discussions/p-perform-spot-heal-removal-before-sky-selection-not-after-for-best-results/m-p/12487647

### Complaints and limits
- **Resolution:** a community expert (johnrellis, not Adobe staff) says Generative Remove replacement patches seem limited to **2048 x 2048 px**; larger selections are upscaled giving blur and mismatched noise. Thin-wire removals on a 40 MP file came out "blurry / lacking resolution"; fix was selecting shorter sections. https://community.adobe.com/t5/lightroom-classic-discussions/generative-remove-resolution-issue-lr-classic/m-p/15483988 (unconfirmed by Adobe).
- **Edits outside the mask:** a long bug thread on LR Classic 14.5 reports Remove changing things outside the painted area (eyes, eyebrows, teeth turned black when a hair crosses them). Adobe staff acknowledged and asked users to retest on 15.2.1 and Camera Raw 18.2.3; a Feb 2026 post still reported it. https://community.adobe.com/t5/lightroom-classic-bugs/p-gen-remove-now-changes-elements-outside-the-painted-mask/idi-p/15457946
- Cloud dependency and speed; opinions that 14.4 was better than 14.5 (community, anecdotal). https://community.adobe.com/t5/lightroom-classic-discussions/p-generative-remove-feedback-lr-classic-amp-lr-eco/m-p/14962044
- Repetition, smearing at edges: **not verified** from a primary source; general reputation only.

---

## 2. Photoshop

(Adobe pages blocked; below is from PetaPixel/Picturecorrect/Phlearn search results and fetched pages where noted.)
- **Spot Healing Brush**: fast, content-aware sampling of nearby pixels, "sometimes creates sharp or unnatural edges"; struggles with clothing folds or overlapping elements. https://www.picturecorrect.com/remove-tool-vs-spot-healing-brush-in-photoshop/
- **Healing Brush / Clone Stamp**: manual source (Alt-click); use for control over sampling. https://petapixel.com/photoshop-healing-tools/ (403; search summary)
- **Remove tool**: draw a loose selection; "Auto mode intelligently switching between Content-Aware and AI-based processing" (search summary of picturecorrect/PetaPixel). Newer Photoshop (Jan 2026 Adobe blog): Remove tool "now delivers higher quality results with 2K resolution output". https://blog.adobe.com/en/publish/2026/01/27/new-photoshop-innovations-provide-creative-pros-more-control-realism-precision (search summary only)
- **Content-Aware Fill workspace** (Edit > Fill > Content-Aware): preview plus a **sampling area overlay** where you paint to add/remove areas Photoshop may sample, and the fill goes to a new layer; "works best when there is plenty of simple detail surrounding the object". Relevant lesson: letting the user mask *where not to sample from* is the core control for a fill. (search summary of Adobe/PetaPixel pages)
- **Patch tool / Content-Aware Patch**: select a region, drag to a source; modes include Content-Aware with adaptation settings (https://helpx.adobe.com/photoshop/desktop/repair-retouch/remove-objects-fill-space/use-the-content-aware-patch-tool.html; not opened).
- **Generative Fill**: cloud, Firefly, prompt-based; the Remove tool shares the generative approach per the search summary. Not deterministic.

## 3. Capture One

- **Repair layers**: two layer types, **Clone** and **Heal**, with a **Clone Brush (S)** and **Heal Brush (Q)**. Capture One says Heal is the first choice for skin blemishes and gradients; Clone for edges. The first stroke can auto-create a Heal layer and Capture One "will find the best suitable source point to cover up the area you have masked"; many repairs per layer, each can have its own source. You can switch a layer between Clone and Heal after painting (Pro 8-era blog). https://support.captureone.com/hc/en-us/articles/360002625677 (403; search summary), https://www.captureone.com/blog/take-full-control-content-images (search listing only)
- **Spot Removal** (older, Pro 7 blog): **Type** menu with **Spot** (blemish on subject) vs **Dust** (sensor dust), because the algorithms differ; **Radius** slider; per-point list in a pull-down; minus icon deletes; tip to switch to the Pan tool to hide the orange cursor marks; a 100-spot cap mentioned in comments. https://www.captureone.com/blog/how-to-remove-spots-on-your-images-2
- **Dust Removal, Capture One 23 (16.2)**: in the **Refine** tool tab; per search summary of support, Spot Removal "is not present in 16.2 and newer and has been replaced by Auto Dust Removal". A reviewer: about a second scan, then marquees of different sizes over found spots; a pop-up beside the big Remove Dust button chooses dust or spot. Support: best results with a **RAW file rather than a processed TIFF/JPEG**. Users: ignores white dust on negative scans; asked for an intensity slider. https://www.lifeafterphotoshop.com/the-new-capture-one-ai-remove-dust-tool-in-action (503 on fetch; search summary), https://support.captureone.com/hc/en-us/articles/10913734650653 (403)
- **2025-2026 AI**: 16.7 (Oct 2025) added Combine Masks, updated Retouch tab, Retouch Teeth and Retouch Eyes; 16.9 (Oct 2026) adds stray hair removal (PetaPixel headline; page 403, details **not verified**). Fstoppers: Capture One's AI facial retouching targets blemishes, dark circles, skin tones, contouring, trained on licensed images; reviewer notes it needs refinement for skin texture and avoiding artificial smoothing. https://petapixel.com/2026/10/29/capture-one-adds-stray-hair-removal-and-new-color-editing-tools/ ; https://fstoppers.com/artificial-intelligence/capture-ones-ai-update-faster-retouching-less-hassle-701285
- **No generative object removal found** in Capture One releases through Aug 2026 (search result summary). Copy between variants and how layers are stored: **not verified**.
- Forum: users asked for restored "full prior function of the heal clone layers" (mask copy/refine lost in an update) https://support.captureone.com/hc/fr/community/posts/360011390778 ; complaint about heal being a layer (extra step) vs a point tool is a recurring theme [inference from thread titles].

## 4. DaVinci Resolve

(Source: davinciresolveclub.com summarising the DaVinci Resolve 21.1 Reference Manual, plus Frame.io, Larry Jordan, PremiumBeat. **Manual PDF not opened; labels second-hand.**)

### Object Removal (Studio, Color page, ResolveFX Revival)
Controls per https://davinciresolveclub.com/remove-objects-davinci-resolve/ :
- **Scene Analysis** (searches the clip for replacement detail; rerun after changing analysis settings), **Assume No Motion** (locked-off camera), **Scene Mode** = Background / Boundary / Object, **Analysis Boundary**, **Show Mask Overlay** (mask in red), **Search Range** (frames each side; 20 = 40 frames total), **Blend Mode** = **Linear** (default, simple clone) or **Adaptive Blend** (smoother, can fail when patch edges differ in colour or brightness), **Build Clean Plate**, **Clean Plate Source** = Gray Image / Internal / External, **Show Clean Plate**.
- The mask comes from a Power Window or matte (Frame.io https://blog.frame.io/2024/08/28/insider-tips-resolve-object-removal-tool/); Larry Jordan: window must fully enclose the object, as small as possible, minimal feathering, tracked. https://larryjordan.com/articles/two-amazing-ways-to-remove-something-from-a-shot-in-davinci-resolve-20/
- Limits (page, citing manual): works best on small moving objects over a stable background; fails if the hidden background is never seen. **Temporal**: it fills from other frames, so for stills it is not directly applicable. [inference] A single photo has no other frames, so only the spatial idea (clean plate, mask, analysis boundary) carries over.

### Patch Replacer (Studio)
- **Source / Target**: two paired ovals in the viewer (Open FX Overlay); resizing one resizes the pair (Larry Jordan). Source resizes to match Target. **Region Shape**, **Blur Shape Edges** (PremiumBeat: "Blur Sharp Edges"), **Fill-in Method** = **Clone**, **Blend Clone** (with **Keep Original Detail**, **Variability**), **Fast Mask** (source-free fill from neighbours), **Blend Mask** (source-free blend for tiny defects). Default in Resolve 15 was **Adaptive Blend** per PremiumBeat (the 21.1 summary lists different names; the labels changed across versions). https://www.premiumbeat.com/blog/remove-features-resolve-patch-replacer/
- Limit: element and source must stay still; "can't follow changing perspective, bending surfaces or foreground occlusion". Resolve's photo page version: "works best for sensor dust, small objects in uniform areas, and minor blemishes"; for complex objects against detailed backgrounds use clone stamp or Photoshop (Cutsio). https://cutsio.com/blog/davinci-resolve-photo-patch-replacer-remove-objects ; multiple source/target pairs in one pass.

### Dust Buster
- Draw a box around each defect, step frame by frame; **auto patch type** samples best match from adjacent frames. Temporal, so not applicable to stills. Source: davinciresolveclub page above.

### Face Refinement blemish tools
- Blemish removal is a separate AI tool aimed at acne, spots, discolouration "while retaining natural skin texture"; strength slider; one source advises applying it before Face Refinement. Exact control list **not verified**. https://www.premiumbeat.com/blog/facial-refinement-in-davinci-resolve/

## 5. Others

| Product | Mechanism and controls | On-device or cloud |
|---|---|---|
| **Luminar Neo** | **Erase**: Select / Deselect brush with red overlay, **Size** ([ ]), **Erase**, **Clear Selection**, **Restore**; no source point, "examines the surrounding pixels and generates a new texture". **Remove Dust Spots** and **Remove Powerlines** buttons run detection. Auto dust: removes most but "not perfect", false positives, poor on night skies. https://support.skylum.com/editing-tools/essential-tools/erase ; Fstoppers link above | Page does not say. Not verified |
| **Pixelmator Pro** | **Repair** tool: **Brush Size** slider, **Sample all layers**; paint on an empty layer for non-destructive use; "intelligent image analysis". **Clone**: Brush size, **Softness**, **Opacity**, Blend mode, **Fix source position**, **Show source marker**. https://support.apple.com/guide/pixelmator-pro/pixc5f9d789e/mac | Local app; ML claim for Repair **not verified** |
| **Affinity Photo** | Healing and **Inpainting** brush; a DxO forum user says Inpainting "samples from pixels right around the area you mark with the brush" (secondhand). https://forum.dxo.com/t/change-how-repair-in-the-healing-brush-works/31056 | Local (not verified) |
| **Apple Photos Clean Up** (macOS 15+) | **Tools > Clean Up**; items "may be highlighted automatically" for one-click removal; **Erase** brush icon with **Size** slider; "Click, brush, or circle"; zoom to circle small items; **Done**. Circling or brushing a face gives a blur/mosaic. Not for Live Photos or video. Edited images carry a SynthID watermark on newer macOS (per the page). https://support.apple.com/guide/photos/pht5c38b77c5/mac ; press: model downloads on first use, "does everything on-device" (MacRumors/AppleInsider) | **On-device**; needs Apple Intelligence hardware and a model download |
| **ON1 Photo RAW** | **Perfect Eraser** (fast, lower memory, for small areas) and **Generative Eraser**: paint, press **Generate**, **Retry** for new options, **Cancel**, undo through earlier results; powered by Stability; moderation prompt. https://on1.com/blog/free-update-for-on1-photo-raw-2025-available-now-with-improved-generative-eraser | Generative = cloud (Stability) per the page's link; Perfect Eraser not stated |
| **DxO PhotoLab** | **Repair** and **Clone** with automatic or manual source; rotate, scale, mirror the source; repair blends source into target, clone replaces 100% (forum claim). Complaints: repairs at image edges "tend to be terrible"; slow or poor with very many spots. https://forum.dxo.com/t/change-how-repair-in-the-healing-brush-works/31056 | Local |
| **darktable retouch** (GPL, read-only) | Tools **clone, heal, fill, blur**; shapes circle, ellipse, path, brush; source and target share a shape; Shift+click sets source relative, Ctrl+Shift+click absolute; works optionally on **wavelet scales** (fine to coarse plus residual) with "merge from"; fill has **fill mode**, **fill color**, **brightness**; blur has **blur type** (gaussian, bilateral), radius; **mask opacity**. Heal is "based on GIMP's heal tool". https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/retouch/ | Local. Storage: page does not say |

---

## Patterns worth reusing in Yellowmoon

1. **One entry, three outcomes.** Lightroom's Remove / Heal / Clone and Capture One's Spot-vs-Dust Type menu show that the *same gesture* maps to different algorithms. For one node, choose automatically by region size and shape (small round = heal with a chosen source; large or irregular = fill), and let a "Fill / Heal / Clone" override sit in a small menu. **[inference]**
2. **Brush or click, same result.** Apple, Luminar, Lightroom and ON1 all accept brush strokes; Apple adds circle and glowing one-click suggestions; Lightroom Detect objects snaps a rough stroke to an object. Yellowmoon already has SAM 2.1 click selection and brushes in the corrector graph, so Object Removal should consume a mask from any of them. Click an object = one-click removal; brush = rough mask that SAM refines (an option equivalent to Detect objects, default off for thin things).
3. **Show source as a second outline joined by a line (Heal/Clone)** with the pair resizing together (Resolve Patch Replacer: "resizing one is enough"). For fill mode, show no source (Lightroom Content-Aware, Luminar, Apple); show the mask only.
4. **Auto source with Refresh.** Lightroom's **Refresh** button and "/" shortcut (new automatic source on demand), arrow-key nudge, drag to override. Keep the chosen source in the parameters so the render is deterministic.
5. **Sampling exclusion for fills.** Photoshop's Content-Aware Fill sampling overlay and Resolve's Analysis Boundary/Show Mask Overlay: let the person say where *not* to take texture from. For skin: exclude lips, brows, hair, eyes. A cheap default is to auto-exclude these via the existing face parsing. **[inference]**
6. **Spot list plus overlay toggle.** Capture One (per-point pull-down, minus icon), Lightroom (H toggles overlay, Option-click deletes, Option-drag batch-deletes). Provide: overlay toggle, list of spots with delete, per-spot enable, per-spot undo.
7. **Dust as a request, not coordinates.** Lightroom's copy-settings "Dust" re-runs detection on each photo. For the sensor-dust case Yellowmoon should store "auto dust: on, size, threshold" and recompute per photo, but freeze the resulting spot list once the user edits it (so output stays deterministic and reviewable). The flat-field case (same dust across a shoot) could re-use positions across photos only by explicit copy, since AGENTS.md rule 4 forbids implicit per-photo persistence. **[inference]**
8. **Visualize Spots overlay.** Contrast-stretched, inverted view with a threshold slider (Lightroom shortcut A). Cheap to implement as a display-only pass in the viewport and the single best tool for finding dust manually. Note Capture One says detection works best on raw rather than processed output; Yellowmoon runs on scene-referred raw data, which fits.
9. **Heal for skin, fill for objects.** Adobe and Capture One both direct blemishes to Heal and large objects to generative or content-aware fill. Face Refinement already covers automatic blemishes; Object Removal on skin should default to Heal with texture from the same face region. Lightroom's **Natural Marks** default of 50 shows people want a slider to keep moles and freckles; for manual removal the user picks what goes.
10. **Honest failure.** Apple blurs or mosaics faces rather than invent them; ON1 offers Retry and Cancel; Lightroom shows three variations. Pattern: offer **Retry** (next candidate, seeded, deterministic), and show a visible warning when the fill region is large relative to its sources or the sample pool is poor (see Pitfalls).
11. **Cap the work.** Resolve's guidance: "smaller objects produce better results", "keep the oval as small as possible". Encourage tight masks, show mask feather, and warn above a size threshold.
12. **Non-destructive parameter list.** Spots stored as parameters in the render settings, not baked pixels. Lightroom (XMP RetouchAreas with SourceX/SpotType etc.) and Capture One (layers) both do this. In Yellowmoon, parameters live in the in-memory graph and the user-saved album/preset, never in a catalogue. Matches AGENTS.md rule 4.

## Pitfalls

- **Cloud and credits.** Adobe Generative Remove needs an internet connection and Firefly; ON1 Generative Eraser uses Stability; Photoshop generative is cloud. Yellowmoon rule 7 forbids network use, and rule 8 requires determinism. A learned fill must run in Rust with fixed seed and must be on-device (Apple Clean Up is the on-device precedent, with a first-use model download, which Yellowmoon only allows if docs/12 adopts one).
- **Generated patch resolution and noise.** User-reported 2048 x 2048 patch limit in Adobe (unconfirmed); upscaling gives blur and noise mismatch; thin lines look worst. For raw files add noise and grain back matched to the local noise model, or fill in a tiled way at native resolution. **[inference]**
- **Changes outside the mask.** Adobe's 14.5 bug where eyes, brows, teeth change outside the painted area. Always composite the result back only inside the (feathered) mask and verify with a test that pixels outside the dilated mask are bit-identical.
- **Heal on skin kills texture; generative fill invents faces.** Fstoppers reports AI skin tools smoothing skin; Apple and Adobe both distort faces. Use texture-preserving fill (frequency separation like darktable's wavelet scales) for skin, and never allow fills to source from lips, brows, hair or eyes.
- **Thin structures.** Detect objects and automatic detectors fail on wires, poles, hair (Adobe community, Fstoppers on Luminar power lines). Offer a line/stroke mode with a long thin mask and no object snapping; process in short segments.
- **False positives on auto dust.** Luminar removed a bulb and branches; night skies are bad; Capture One ignores white dust (negatives). Always show detected spots as an editable overlay, never apply invisibly, and expose Size and Threshold.
- **Edges of the frame.** DxO repairs near image edges are poor; Lightroom cannot fill empty corners from straightening (spots use only original pixels). Decide whether sources may come from outside a later crop (usually yes, since removal runs before crop).
- **Order of operations.** Adobe users report spots misplaced after crop/rotate and on sync of rotated portraits, and masks (Sky) interacting with spots. Put Object Removal early in the pipeline (scene-referred, before grading, lens correction in the sensor-geometry domain or with a clearly defined coordinate space) and store coordinates in a normalised, orientation-independent space with an explicit transform. **[inference]** The tradeoff: if removal comes before lens correction, spots are in sensor coordinates and must follow the lens warp in the viewport.
- **Source drifting on sync.** Same-position sources are wrong for different frames (Adobe Community). Recompute the auto source per photo when pasting, keep manual sources as offsets.
- **Spot count.** Capture One's old Spot Removal had a 100-spot cap (comment on the blog, unconfirmed). DxO users report over 100 spots done quickly, but heavy damage is slow. Plan for hundreds of spots: a spot list, batched render, tiling and caching per spot. No source gives a "typical" number; I found none. **Not verified.**
- **Temporal tools do not map.** Resolve Object Removal and Dust Buster rely on neighbouring frames; only Patch Replacer and the interaction pattern transfer to stills.

## Raw-processor specifics (mostly inference)

- **Where to remove.** Capture One advises raw input for dust detection; Photoshop and Adobe users do spot removal before masks. Removing on scene-referred linear data (after demosaic and white balance, before tone mapping and look) means a heal sample from highlights or shadows is physically consistent with its target and later grade edits apply uniformly. **[inference]** Fill operations should happen in a log or perceptual-ish domain for texture synthesis then convert back; to be tested.
- **Raw-level dust**: sensor dust is a multiplicative attenuation with a soft shadow; a divide-by-estimated-transmittance correction (flat-field style) would beat a pixel heal for faint dust. No product source describes this; **[inference]** worth a spike.
- **Crops and lens correction.** No vendor documents crop interaction in detail; see the Adobe bug threads. Store spots in sensor or lens-corrected normalised coordinates, apply before crop, and allow sources outside the crop.
- **Non-destructive storage as parameters**: Lightroom RetouchAreas (SpotType, SourceX/Y, offsets, radius, opacity, feather), Capture One layer masks, darktable shape lists. A minimal Yellowmoon schema: `{ id, mode: heal|clone|fill, mask: brush|ellipse|click(SAM mask), source: auto|manual offset, size_px, feather_px, opacity, seed }`.

## What products converge on, and where they differ

See the reply summary. In short: paint or click an area, one-click auto-detected suggestions, a source shown only for manual modes, auto source with Refresh, an overlay toggle, retry for alternatives, and results kept as parameters.

## Sources

Adobe (all 403 on fetch; used via search summaries only)
- https://helpx.adobe.com/lightroom-classic/help/healing-tool.html
- https://helpx.adobe.com/lightroom-classic/desktop/process-and-develop-photos/remove-tool.html
- https://helpx.adobe.com/lightroom-classic/help/whats-new/2025.html
- https://helpx.adobe.com/lightroom-classic/desktop/help/whats-new/2025-4.html
- https://helpx.adobe.com/lightroom-classic/help/distraction-removal-dust.html
- https://helpx.adobe.com/lightroom-classic/desktop/process-and-develop-photos/remove-skin-blemishes-from-photos.html
- https://helpx.adobe.com/lightroom-cc/using/generative-remove-faq.html
- https://helpx.adobe.com/be_en/camera-raw/using/remove-dust.html
- https://helpx.adobe.com/lightroom-classic/help/metadata-basics-actions.html
- https://helpx.adobe.com/photoshop/desktop/repair-retouch/remove-objects-fill-space/use-the-content-aware-patch-tool.html
- https://blog.adobe.com/en/publish/2026/01/27/new-photoshop-innovations-provide-creative-pros-more-control-realism-precision

Adobe Community (read via search or fetch)
- https://community.adobe.com/t5/lightroom-classic-discussions/generative-remove-resolution-issue-lr-classic/m-p/15483988 (fetched)
- https://community.adobe.com/t5/lightroom-classic-bugs/p-gen-remove-now-changes-elements-outside-the-painted-mask/idi-p/15457946
- https://community.adobe.com/t5/lightroom-classic-discussions/p-generative-remove-feedback-lr-classic-amp-lr-eco/m-p/14962044
- https://community.adobe.com/t5/lightroom-classic-ideas/p-ai-remove-power-lines/idi-p/15413258
- https://community.adobe.com/questions-675/why-is-it-so-difficult-to-remove-electrical-cables-with-lightroom-1617777
- https://community.adobe.com/announcements-678/remove-blemishes-moles-and-freckles-with-the-ai-powered-blemishes-removal-tool-1656834 (fetched)
- https://community.adobe.com/t5/lightroom-classic-ideas/p-restrict-healing-areas-to-the-cropped-areas-of-the-image/idi-p/14473147
- https://community.adobe.com/t5/lightroom-classic-discussions/p-sync-copying-a-local-adjust-spot-crop-results-in-wrong-size-and-position/td-p/12248578
- https://community.adobe.com/t5/lightroom-classic-bugs/p-copy-sync-crop-and-spot-removal-wrong-results-at-portrait-photos/m-p/12420712
- https://community.adobe.com/t5/lightroom-classic-discussions/p-perform-spot-heal-removal-before-sky-selection-not-after-for-best-results/m-p/12487647

Third-party Lightroom and Photoshop
- https://jkost.com/blog/2022/11/tips-and-tricks-for-removing-dust-imperfections-and-distracting-elements-in-lightroom-classic.html (fetched)
- https://www.apertureandlight.com/2026/01/how-to-use-lightrooms-remove-tools-remove-heal-clone/ (fetched)
- https://expertphotography.com/spot-removal-lightroom (search summary)
- https://www.picturecorrect.com/remove-tool-vs-spot-healing-brush-in-photoshop/ (search summary)
- https://petapixel.com/photoshop-healing-tools/ (403)
- https://aahvrc.colorado.edu/luna/servlet/detail/ArtArtHi~1~1~1731~123369 (XMP sample, search summary)

Capture One
- https://support.captureone.com/hc/en-us/articles/360002625677 , https://support.captureone.com/hc/en-us/articles/10913734650653 (403)
- https://www.captureone.com/blog/how-to-remove-spots-on-your-images-2 (fetched)
- https://www.lifeafterphotoshop.com/the-new-capture-one-ai-remove-dust-tool-in-action (503; summary)
- https://petapixel.com/2026/10/29/capture-one-adds-stray-hair-removal-and-new-color-editing-tools/ (403; headline only)
- https://fstoppers.com/artificial-intelligence/capture-ones-ai-update-faster-retouching-less-hassle-701285 (fetched)
- https://support.captureone.com/hc/fr/community/posts/360011390778-Restore-the-full-prior-function-of-the-heal-clone-layers-please

DaVinci Resolve
- https://davinciresolveclub.com/remove-objects-davinci-resolve/ (fetched; cites Resolve 21.1 manual)
- https://blog.frame.io/2024/08/28/insider-tips-resolve-object-removal-tool/ (fetched)
- https://larryjordan.com/articles/two-amazing-ways-to-remove-something-from-a-shot-in-davinci-resolve-20/ (fetched)
- https://www.premiumbeat.com/blog/remove-features-resolve-patch-replacer/ (fetched)
- https://cutsio.com/blog/davinci-resolve-photo-patch-replacer-remove-objects (fetched)
- https://www.premiumbeat.com/blog/facial-refinement-in-davinci-resolve/ (search summary)
- https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_20.1_New_Features_Guide.pdf (not opened)
- https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part3280.htm (manual mirror, only index seen)

Others
- https://support.apple.com/guide/photos/pht5c38b77c5/mac (fetched)
- https://www.macrumors.com/2024/08/28/apple-intelligence-clean-up-hands-on/ (search summary)
- https://support.apple.com/guide/pixelmator-pro/pixc5f9d789e/mac (fetched)
- https://support.skylum.com/editing-tools/essential-tools/erase (fetched)
- https://fstoppers.com/software/how-effective-are-luminar-neos-automatic-sensor-dust-and-power-line-removal-613070 (fetched)
- https://on1.com/blog/free-update-for-on1-photo-raw-2025-available-now-with-improved-generative-eraser (fetched)
- https://forum.dxo.com/t/change-how-repair-in-the-healing-brush-works/31056 (fetched)
- https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/retouch/ (fetched)

Not checked: Affinity Photo official help; ON1 Perfect Eraser docs; Photoshop official Remove tool and Content-Aware Fill pages; any vendor statement on how Adobe stores generative patches.
