# Commercial AI colour-grading tools: Colourlab AI, fylm.ai, Leumos, Imagen AI

Research date: 2026-12-02. Method note: many primary pages (fylm.ai, Imagen support centre, Colourlab help) returned HTTP 403 to direct fetch, so several findings below come from search-result excerpts of those pages rather than a full page read. Those are marked "(search excerpt)". Nothing here was tested hands-on.

## Verification of the AI-written summary's claims

| Claim in the brief | Status |
|---|---|
| Colourlab AI does look transfer and shot matching, outputs CDL / LUT / Resolve nodes | Confirmed (CDL-based match in Resolve nodes; per-shot CDL and LUT export) |
| Colourlab states scene-referred, colour-managed working spaces | Confirmed in part: own pipeline, scene-referred DaVinci Wide Gamut option |
| Colourlab runs locally | Confirmed by vendor (no cloud uploads) |
| Colourlab has an API / SDK | Not found. Only an MCP / Claude integration is mentioned, with no public technical docs |
| Colourlab published papers / patents | None found. A 2025 SMPTE shot-matching paper turned up but is by other authors |
| fylm.ai derives a LUT from graded stills / reference | Confirmed, with nuance: it extracts a parametric grade and exports LUT or XMP |
| fylm.ai is browser-only | Confirmed (cloud, no download) |
| "Leumos" is a related product | Leumos exists (Leumos AI, Leumos Private Limited) but no source says it is related to fylm.ai. It is only listed as an alternative. Treat the relation as unconfirmed/likely wrong |
| Imagen outputs Lightroom slider values | Confirmed (XMP/DNG with Lightroom edits), but exact slider values not documented publicly |
| Imagen needs a set number of edited photos | Confirmed but sources disagree: 2,000 vs 3,000 |

## Colourlab AI

### Takeaway
Colourlab AI (Color Intelligence Inc.) is a local macOS app plus Resolve plug-ins that matches shots to a key shot or client reference still and returns an editable CDL (lift/gamma/gain, printer points) grade inside Resolve nodes. It is the one of the three whose output is closest to Yellowmoon's agent output (parametric, editable, within a colour-managed node chain), but its engine is closed, undocumented and has no public API.

### Cited Findings
- Maker is Color Intelligence Inc., operating as Colourlab. The Suite bundles the Colourlab AI 4 desktop app with six Resolve plug-ins (Balance OFX, Look Designer 4, Texture Designer, GrainLab 4, Cine IS, EL Zones) — [colourlab.ai](https://colourlab.ai/)
- Vendor says processing runs on the user's computer, "no cloud uploads", no image-processing tokens — [colourlab.ai](https://colourlab.ai/)
- Pricing: Suite normally $390/year, $300/year in a Black Friday sale (page contradicts itself on whether the sale has ended). One third-party listing says from $15/month; low reliability — [colourlab.ai](https://colourlab.ai/); [aggregator search result](https://www.g2.com/products/colourlab/reviews)
- Vendor claims: proprietary neural networks since 2018, private beta with 1,000 colourists, AI Color Engine licensed for on-device grading in HONOR phones, "Cinematic Neural Engine". All marketing, unverified — [colourlab.ai](https://colourlab.ai/); [CG Channel](https://www.cgchannel.com/2024/10/color-intelligence-releases-colourlab-ai-3/) (search excerpt)
- The app analyses footage with computer vision and machine learning, "loosely modelled on human vision" rather than pixel by pixel, and matches a shot, scene or sequence — [Mixing Light review](https://mixinglight.com/color-grading-tutorials/computer-assisted-shot-matching-with-colourlab-ai-part-1)
- Match methods: dailies, final, theatrical (luminance consistency), balance (neutralise only), RGB, perceptual 1 and 2. "Advanced match" takes a client reference still and lets color, brightness, contrast and saturation be matched separately (toggles) — [Mixing Light](https://mixinglight.com/color-grading-tutorials/computer-assisted-shot-matching-with-colourlab-ai-part-1)
- Resolve round trip returns four nodes: input transform, CDL-based match grade (Lift/Gamma/Gain), optional show LUT, output transform. Matches are CDL-compliant, printer lights and LGG remain editable, contrast is converted back into LGG, Lum Mix set to 0 — [Mixing Light](https://mixinglight.com/color-grading-tutorials/computer-assisted-shot-matching-with-colourlab-ai-part-1)
- Per-shot export of CDL (named "shot filename @ in point.cdl") and LUT; with gamut limit enabled the LUT bakes gamut limit, IDT, show look and ODT into one file — Colourlab help (search excerpt): [help.colourlab.ai](https://help.colourlab.ai/help/colourlab-ai)
- Colour management: its own pipeline; can output Rec.709 or scene-referred DaVinci Wide Gamut; the reviewer warns against "double" colour management when returning to a managed Resolve project — [Mixing Light](https://mixinglight.com/color-grading-tutorials/computer-assisted-shot-matching-with-colourlab-ai-part-1)
- Smart LUTs hold parametric values (editable in Look Designer) plus a "content fingerprint" built from reference frames — search excerpt of Colourlab help: [help.colourlab.ai](https://help.colourlab.ai/help/colourlab-ai)
- Founder statement that the AI "understands" how humans see and uses human perceptual transforms — [Shoot Online](https://www.shootonline.com/spw/colourlab-ai-set-revolutionize-color-grading-power-artificial-intelligence/) (search excerpt)
- Site mentions MCP / "Claude & MCP": Claude coordinates supported workflows while on-device tools analyse and process the image; listed for a "supported Resolve Studio workflow". No tool list or setup docs found — [colourlab.ai](https://colourlab.ai/) (search excerpt)
- Skin: Mixing Light article does not discuss skin. A "Region Match" feature that can target skin tones is described in promotional material only; one low-quality aggregator reports users still adjust skin by hand across lighting changes — [aggregator review](https://staymodern-ui.vercel.app/solutions/colourlab-ai/detailed) (low reliability)
- Failure modes noted by the Mixing Light reviewer: suggested best reference frame not always the colourist's choice; scene boundaries depend on Resolve timeline markers; analysis reads original media and is GPU-heavy; output treated as a base grade to finish, not a final — [Mixing Light](https://mixinglight.com/color-grading-tutorials/computer-assisted-shot-matching-with-colourlab-ai-part-1)
- No Film School: shots that look matched to an engineer still need "a ton of work" from a colourist for seamless flow — [No Film School](https://nofilmschool.com/Color-intelligence-Embraces-Creators) (search excerpt)
- Patents: search found none assigned to Color Intelligence — [Google Patents search result (unrelated paint patent only)](https://patents.google.com/patent/US6714924)

### Inferences
- Design choices worth adopting in the agent brief: express a match as a CDL-like primary (lift/gamma/gain/offset-power-slope) in a scene-referred space between fixed input and output transforms, so it stays editable; offer separable match axes (colour, brightness, contrast, saturation) rather than one blended match; treat the machine result as a base, with a human or agent finishing pass; keep per-shot scene boundaries explicit.
- Their warning on double colour management maps to Yellowmoon: the agent must know which space each node reads and writes.
- Their "balance only" vs "match" split suggests separating neutralisation (white balance) from look transfer as two passes.
- Not usable as a measurement source: it is a closed macOS GUI app with no documented CLI or API; exporting a CDL or LUT from a Yellowmoon render would need Resolve plus the paid Suite and a manual workflow. Yellowmoon's licence rules block shipping anything from it, but a person could generate a CDL themselves and hand it to the agent as a hint (not tested, and terms of use of the Suite were not checked).

### Gaps
- Colourlab terms of service / EULA and any rule on outputs: not found.
- Any public paper, talk or patent describing the actual matching algorithm: none found.
- Whether Colourlab can take a still (not video) and return a CDL without Resolve: not verified.
- Current version: sources disagree (help page says 1.4, site says 3.5 and 4).
- MCP integration details: only a site mention, no docs.
- Independent colourist reviews after 2021 with skin or mixed-lighting findings: none found.

## fylm.ai (and Leumos)

### Takeaway
fylm.ai is a browser-based cloud grading tool whose "AI Colour Extract" reads a reference image and returns the grade as editable parameters in its own node/panel stack, exportable as .cube LUT, Lightroom/Camera Raw XMP or Capture One style, with ACEScct internally. Leumos is a separate, real browser-based AI grading product (Leumos Private Limited); no source ties it to fylm.ai.

### Cited Findings
- AI Colour Extract: save a reference as a "Match", load your image, run the tool; it extracts colour from the reference while respecting the original image's exposure. "Favor Absoluteness" also moves exposure toward the reference — [fylm.ai AI Colour Extract](https://fylm.ai/ai-colour-extract/) (search excerpt)
- A tutorial says the output matches overall appearance, white balance point, contrast and exposure of the reference — [fylm.ai how-to](https://fylm.ai/how-to-use-the-ai-colour-extract-tool/) (search excerpt)
- A review says the tool gives "the exact color grading parameters used in it (or at least the AI's approximation)", and describes it as a legacy feature — [MSPoweruser](https://mspoweruser.com/fylm-ai-review)
- The how-to says to set ACES input and output transforms on both reference and target before extracting — [fylm.ai how-to](https://fylm.ai/how-to-use-the-ai-colour-extract-tool/) (search excerpt)
- Another page describes generating a LUT from the difference between two images (before/after pair) — [fylm.ai AI Colour Match](https://fylm.ai/ai-colour-match/) (search excerpt)
- Exports: .cube LUTs (various sizes), XMP profiles for Lightroom/Camera Raw, ICC/style for Capture One; VLT and IPP2 LUTs mentioned in a how-to — [fylm.ai features](https://fylm.ai/features/); [how to match digital to film](https://fylm.ai/how-to-match-digital-to-film/) (search excerpts)
- Colour management: ACEScct internally; ACES reference gamut compression baked into exported LUTs by default (can be turned off); ACES 2.0 support added in a later update — [fylm.ai 1.4 update](https://fylm.ai/fylm-ai-1-4-update-aces-reference-gamut-compression-new-ai-model-multi-format-image-save-and-more/) (search excerpt)
- Browser-based, cloud raw editing, "no downloads"; LUT creation only on paid plans — [fylm.ai cloud raw editor page](https://fylm.ai/ai-powered-raw-photo-editor-in-the-cloud/) (search excerpt)
- Launch coverage: browser-based colour grading for stills and video — [PetaPixel 2021](https://petapixel.com/2021/10/12/fylm-ai-is-a-browser-based-color-grading-platform-for-stills-and-video); review by PetaPixel [2022](https://petapixel.com/2022/01/24/fylm-ai-photo-editor-review-a-specialized-tool-for-the-color-obsessed/) and [ShotKit review](https://shotkit.com/fylm-ai-review/) (not read; fetch blocked)
- Leumos AI exists: browser-based, maker Leumos Private Limited. Reference matching to a still, Smart Grade (eight suggested grades without a reference), AI Color Correction (exposure, white balance, black/white levels); Balance, Tone, Colors and Skin tone manual controls; converts log from 16 camera makers via ACES; per-shot .cube LUT download on Lite/Studio ($19 / $39 per month; free tier 10 matches per month) — [AlternativeTo listing](https://alternativeto.net/software/leumos-ai/about/)
- Leumos: previews run in the browser, reference matching and final export run on its servers; footage "never used to train AI models" (vendor claim via directory) — [AlternativeTo / search excerpt](https://alternativeto.net/software/leumos-ai/about/)
- Leumos relation to fylm.ai: the listing names fylm.ai only as an alternative; no ownership or shared-team link found — [AlternativeTo](https://alternativeto.net/software/leumos-ai/about/)

### Inferences
- fylm.ai's design shows two ideas for the agent brief: match while preserving the target's exposure by default (exposure matching as a separate opt-in), and set input/output transforms identically on reference and target before comparing. Both reduce the "match relighting" failure.
- Baking a gamut-compression step into the exported look is a reminder that a transferred grade can push colours out of gamut; the agent should check gamut after matching.
- fylm.ai's own docs call the extract tool "legacy" per one review, which suggests the vendor found parameter extraction from a single still unreliable or superseded (inference; the review does not say why).
- Neither fylm.ai nor Leumos can be called from an agent without network access and an account; LUT outputs they make are just .cube files, which Yellowmoon may already read as looks, but a LUT is baked pixels and loses the parametric structure the agent builds.

### Gaps
- fylm.ai terms of service, output ownership and any API: pages blocked, not read. No public API found in search.
- Exact parameters AI Colour Extract returns (sliders vs curves vs LUT) and how it estimates them: not documented in anything I could read.
- Whether fylm.ai handles skin or masks in matching: not found.
- Leumos official site, terms and algorithm: only a third-party directory page was read.
- Published papers: none found for either product. (An arXiv paper, 2508.00548 "Video Color Grading via Look-Up Table Generation", appeared in search results; it was not read and is not linked to fylm.ai.)

## Imagen AI

### Takeaway
Imagen AI is a cloud service that learns a photographer's editing style from their previously edited Lightroom photos and returns the edits as XMP/DNG metadata for Lightroom or Photoshop, so its output is parametric (slider values) rather than baked pixels. It learns global adjustments only (not masks, crops or retouching), needs thousands of edited photos, and sends photos to its servers.

### Cited Findings
- Personal AI Profile minimum: at least 2,000 edited photos in the same style and with the same camera profile — [Imagen support](https://support.imagen-ai.com/hc/en-us/articles/18209970972061) (search excerpt). A black-and-white post says 3,000 B&W photos — [Imagen blog](https://imagen-ai.com/post/lightroom-black-and-white-presets/) (search excerpt). The "profile explained" page gives no number — [Imagen](https://imagen-ai.com/valuable-tips/personal-ai-profile-explained/)
- Training takes about 24 hours; "Lite" profiles or Talent AI Profiles for fewer photos — [Imagen blog](https://imagen-ai.com/post/ai-presets-for-lightroom/) (search excerpt)
- It learns from the original edited files plus their XMP, not exported JPEGs; the XMP must sit with the raw file — [Imagen support](https://support.imagen-ai.com/hc/en-us/articles/18209970972061) (search excerpt)
- It learns from global adjustments (exposure, tone, colour, skin tone treatment, contrast); cropping, masks and retouch are not learned — [Imagen FAQ excerpt](https://imagen-ai.com/post/ai-presets-for-lightroom/); [profile explained](https://imagen-ai.com/valuable-tips/personal-ai-profile-explained/)
- Output: XMP or DNG files carrying Personal AI Profile edits and AI-tool edits; manual changes made inside Imagen stay in Imagen. Also an API that returns XMP or final JPEGs — [Imagen API page](https://imagen-ai.com/solution/try-the-imagen-ai-photography-api-for-developers/) (search excerpt); [API tool reference](https://support.imagen-ai.com/hc/en-us/articles/29535008421149-AI-tool-reference-for-Imagen-API)
- Cloud processing: photos are uploaded for AI processing, edits come back as metadata applied to local originals — Imagen help content (search excerpt) via [Imagen EULA search](https://imagen-ai.com/wp-content/uploads/2025/07/imagenai-end-user-agreement-updated-july-2025.pdf)
- Terms: user keeps ownership of Content and editing preferences; grants ImagenAI a free, worldwide, non-exclusive licence to host, copy and use Content to provide the service "and for developing our Service including but not limited to our algorithm". The document title says July 2025 but the body says last updated 23 January 2025 — [Imagen End User Agreement](https://imagen-ai.com/wp-content/uploads/2025/07/imagenai-end-user-agreement-updated-july-2025.pdf) (search excerpt, not read in full)
- Vendor says the profile is proprietary to the account and not shared or used to train others' profiles — [Imagen](https://imagen-ai.com/valuable-tips/personal-ai-profile-explained/); [ShotKit](https://shotkit.com/imagen-personal-ai-profile/) (search excerpt)
- Vendor claims 0.5 s per photo and up to 96% editing-time cut — [Imagen plugin page](https://imagen-ai.com/post/lightroom-plugins.md) (vendor claim, search excerpt)

### Inferences
- Imagen is a "learn a person's style from many examples, emit parametric sliders" system, the opposite regime from Yellowmoon's single reference still. The relevant lesson is that the output vocabulary is a fixed set of global sliders in a raw editor, which is very close to Yellowmoon's Corrector. Skipping masks and local edits in learning shows even a large-data vendor does not try to learn local adjustments; Yellowmoon's agent adding masks is therefore ahead of what Imagen documents.
- It cannot serve as a measurement source: it needs thousands of the user's own edited raws, is cloud-only, and emits Adobe slider semantics (not Yellowmoon's). The licence to use Content "for developing our Service" would be a concern for sending any user photos.

### Gaps
- Actual XMP slider names and value ranges Imagen writes: not documented in anything found.
- Whether it handles mixed lighting, skin protection or white balance per scene: only generic marketing statements ("skin tone treatment"); no method documents.
- Imagen EULA full text and API terms: only excerpts read.
- Independent reviews of failure modes: ShotKit and Qimago reviews appeared in search but were not read; none read in detail.
- Published papers or patents: none found.

## Cross-product comparison: parametric vs baked, skin, local, lighting, reference space

### Takeaway
Of the three, Colourlab (CDL in Resolve nodes) and Imagen (Lightroom XMP) emit parametric settings; fylm.ai emits both parameters (in-app) and baked LUTs; Leumos exports per-shot .cube LUTs. None documents specific methods for skin, mixed lighting or local masks in a way that can be copied, and only vendor marketing speaks to scene-referred handling.

### Cited Findings
- Parametric: Colourlab CDL nodes — [Mixing Light](https://mixinglight.com/color-grading-tutorials/computer-assisted-shot-matching-with-colourlab-ai-part-1); Imagen XMP/DNG — [Imagen API page](https://imagen-ai.com/solution/try-the-imagen-ai-photography-api-for-developers/); fylm.ai XMP profile plus LUT — [fylm.ai features](https://fylm.ai/features/)
- Baked: fylm.ai and Leumos .cube LUTs — sources above
- Scene-referred: Colourlab (DaVinci Wide Gamut option), fylm.ai (ACEScct), Leumos (ACES log conversion) — sources above. Imagen works on raw via Lightroom slider semantics (display-referred editor), the only one of the four not stated to use a scene-referred space (inference from sources; not stated by Imagen)
- Skin: Leumos has a Skin tone control group; Colourlab Region Match can target skin (promotional); Imagen says it learns "skin tone treatment" — [AlternativeTo](https://alternativeto.net/software/leumos-ai/about/); [Imagen](https://imagen-ai.com/valuable-tips/personal-ai-profile-explained/). No method documentation for any.
- Local: Imagen explicitly does not learn masks — [Imagen FAQ excerpt](https://imagen-ai.com/post/ai-presets-for-lightroom/). Others: no documented mask-based matching found.
- Mixed lighting: no product documents a method; the only comment is an aggregator claim of skin inconsistency across lighting in Colourlab (low reliability).

### Inferences
- Colourlab's CDL-in-nodes and fylm.ai's "preserve exposure, match colour" are the transferable design points; nothing here beats the agent's use of masks for skin and local regions.

### Gaps
- No independent colourist test of reference matching (skin, mixed lighting) for any product was found. Lift Gamma Gain forum, postPerspective, Mixing Light follow-up parts (2+) and PetaPixel/ShotKit reviews should be read directly if the report needs this; most pages were blocked or not read.
- No published paper, patent or conference talk describing the algorithm of any of the four products.
