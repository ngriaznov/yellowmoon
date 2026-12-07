# Resolve Relight and how other tools relight (product and interaction references)

Research limits: about 15 tool calls. Primary sources reached: the Resolve 18.6 manual (via the steakunderwater.com mirror, only through a search summary, the page fetches returned 404/503), Foundry's Nuke docs, the IC-Light repo, Skylum's page. Fetches of the Photoshop PetaPixel article and the Blackmagic forum thread were blocked (403). Control text below for Resolve comes mostly from a third-party summary (davinciresolveclub) and search summaries of the manual, so wording is as reported, not verbatim from the manual. No numeric ranges or defaults for any Resolve control were found anywhere.

## How does Resolve Relight work, and what are its controls, light types and outputs?

### Takeaway
Resolve's Relight (Studio-only, introduced in 18.5, built on the DaVinci Neural Engine) analyses the frame into a "Surface Map" (a colour-coded map of which way each surface faces), then reflects a virtual light off that map, with the result used as a grade/overlay. It offers Directional, Point Source and Spotlight lights, with handles in the viewer, and its documented design is a two-node split because the analysis is slow and the lighting is fast. Ranges and defaults were not found in any source I could reach.

### Cited Findings
- Relight arrived in Resolve 18.5, is built on the DaVinci Neural Engine, and is Studio-only on Windows, macOS and Linux; the free edition can apply it but renders carry a watermark. On iPad it needs the Studio in-app upgrade and an M-series iPad Pro with 16 GB. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- It analyses objects in the frame, builds a Surface Map of which way each surface faces, and reflects light off it. — [Resolve 18.6 manual mirror, via search summary](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part3278.htm)
- Light types: Directional (light from one direction at infinite distance; red-ray emitter in the viewer sets the angle; controls Azimuth/Elevation XY). Point Source (central point; viewer emitter moves X/Y, a circle sets Z; controls Light Source XYZ and Source Follows FX Tracker). Spotlight (point source aimed into a cone; emitter and Z circle, X handle for the target, large circle for cone angle; controls Light Source XYZ, Spot Target XY, Source/Spot Follows FX Tracker, Beam Angle). — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/); control names for direction/position/target also in the manual summary at [steakunderwater mirror](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part3278.htm)
- Light/material controls as listed by the summary: Brightness (scales the grade made in the node; adds no brightness alone), Softness or Contrast (harshness of the light-to-dark transition; Softness changes emitter size), Distance Falloff or Reach (how fast reflections dim with distance), Glossiness and Specularity (sheen and its shininess), Shadow Softness (how far light reaches into shadows via ambient reflections), Beam Angle and Edge Softness (spotlight cone width and edge). The summary's "or" wording means exact label per light type is unconfirmed. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Surface map and output controls: "Output Surface Map" checkbox (the node outputs the multicoloured map instead of a lit image); Surface Map mode selector "Use Internal" (build and apply in the same node) or "Use Input 2" (take a map from a second node); "Relighting Map Preview" shows the light as a grayscale map; "Source Follows FX Tracker". — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/); [manual summary](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part3278.htm)
- Advanced Options for fixing maps: Blanking Regions (Auto plus Extra Crop) for black bars, Reinterpret Left/Right, Reinterpret Up/Down, and Rescale Oversaturated (for external normal maps whose colours look like Relight's internal ones but oversaturated and dark/black in places). The manual says there is no universal normals format. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/); [manual summary](https://www.steakunderwater.com/VFXPedia/__man/Resolve18-6/DaVinciResolve18_Manual_files/part3278.htm)
- Output behaviour: the light is not a separate composite mode. Brightness "scales the grade made in the node"; the light is made visible by raising Gain on the Primaries wheels with the map preview off, and the primary wheels then tint/strengthen the lit result. Applied via a grade in the node, not an add/multiply/screen selector (none was found). In Fusion the setup is Relight, ColorCorrector and Merge, with Relight driving the Merge effect mask. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/); [No Film School](https://nofilmschool.com/blackmagic-davinci-resolve-relight-fx-tool)
- Viewer placement: handles appear only when the viewer is in Open FX Overlay mode; the directional emitter is a red ray; point/spot use an emitter plus a circle for Z. No Blackmagic 3D light-ball widget was found. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- A depth-map style preview lets you drag the source across the frame (as described by one outlet, which says "depth map preview"; Blackmagic's term is Surface Map). — [No Film School](https://nofilmschool.com/blackmagic-davinci-resolve-relight-fx-tool)
- Two-node workflow: building the surface map is very computationally intensive, lighting an existing map is comparatively very fast. Node 1 generates the map (Output Surface Map on, Node Cache on via right-click, or Playback > Render Cache > User); node 2 is set to Use Input 2 and holds the light. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/); [No Film School](https://nofilmschool.com/blackmagic-davinci-resolve-relight-fx-tool)
- One light per instance: all sources describe a single light with a type selector; multiple lights are done by chaining nodes. (Inferred from the control lists; no source states "one light" outright.)
- Masking and combination: limit the light to a subject with a Magic Mask on the lighting node's Alpha input; Directional suits sun/distant sources, Point/Spot suit lamps or moving subjects; Point and Spot can be tracked with the FX tracker, Directional has no position to track. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- External normals can replace the ML analysis: normals from CGI, Fusion 3D or animation renders are routed to the Color page (Normals plus alpha via MediaOut, X/Y/Z remapped with Channel Booleans). Mixing Light calls these "perfect accuracy" compared with the estimate. — [Mixing Light](https://mixinglight.com/color-grading-tutorials/relight-resolvefx-normal-maps-part-2)
- Performance (PugetBench "AI - Relight", fps): RTX 5090 19.12, RTX 5070 Ti 14.12, RTX 5070 13.79, RTX 5060 Ti 10.03, Apple M4 Max 5.03, Apple M4 Pro 2.27; aggregated mixed-system data. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- No Blackmagic page showing a "normals view" other than Output Surface Map was found.

### Inferences
- The Surface Map is a normal-style map (the manual's reinterpret/rescale options for external normals imply it is a normals-in-RGB encoding); whether depth is also computed is unconfirmed. Practical reading: the map is the cacheable intermediate, the light is a cheap pass.
- For our node: the "analysis once, light live" split is the key interaction lesson; a photo app can fold it into one node with a cached map and avoid the manual two-node dance.

### Gaps
- Exact ranges, defaults and units for every control: not in any reachable source.
- Changes in Resolve 19, 20 and 21: nothing found (searched once; no 19/20 notes surfaced). Sources mix the 18.6 manual and later summaries; version of each control name is unconfirmed.
- Whether Relight uses depth in addition to normals, and whether there are more than three light types: unconfirmed.
- Interaction with Depth Map and Magic Mask beyond the Alpha-input tip: only the Magic Mask tip found.
- Blackmagic forum complaints: the thread "Relight Surface Map Just Black" (forum.blackmagicdesign.com/viewtopic.php?p=1136499) is only known through a search summary (cause: Relighting Map Preview ticked, or Input 2 chosen with nothing connected); the page itself was blocked (403).

## What are the known limitations and practitioner tips for Resolve Relight?

### Takeaway
It fakes depth from a 2D map, so it cannot cast shadows and works best as fill/kicker/wash on already decent footage; it is slow without the split-node workflow.

### Cited Findings
- It creates an illusion of depth and does not compute 3D object relationships; it cannot cast shadows or produce depth information; works best as a fill, kicker or warm wash on an already reasonably lit subject; lighting a subject that spills onto a wall needs a mask. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- It is "by no means a lighting replacement", treat as touch-up; it was labelled beta in 18.5 and needs significant processing power. — [No Film School](https://nofilmschool.com/blackmagic-davinci-resolve-relight-fx-tool)
- Apply one plugin per node; raise Gain to see the effect. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)

### Inferences
- Artefact complaints (flat normals, edges, skin) were not found in citable sources; do not state them as facts.

### Gaps
- Practitioner complaints about edges, skin, and "combine with Depth Map" tips: no source found; the tutorial sites (Mixing Light, Casey Faris, etc.) are mostly paywalled or were not reached.

## How do other tools relight?

### Takeaway
Methods split into: depth-map redistribution (Luminar), generative AI with a placed light (Photoshop Relight, IC-Light), and render-style relighting from normal+position passes (Nuke). Only the Nuke and Resolve-style normals approaches are deterministic and fully editable; the generative ones cost credits or are stochastic.

### Cited Findings
- Photoshop 28.0 Relight (announced Adobe MAX 2026; beta): "New Relight layer" from the Layer panel menu; up to three light sources; each has colour temperature 100K to 10,000K or custom; position by X, Y, Z sliders or by dragging on canvas; colour, intensity and diffusion adjusted on canvas; a light can sit behind an object; low-resolution, mostly real-time preview; clicking Done runs generative AI (needs internet, 30 generative credits); "Edit Lighting" in Properties re-opens it and each regeneration costs 30 credits; affects only the active layer. — [Videomaker](https://www.videomaker.com/?p=73152946); announcement context [PetaPixel search snippet](https://petapixel.com/2026/11/10/photoshop-now-relights-and-restyles-your-photos-using-ai/) (page itself blocked)
- Luminar Neo "Relight AI" (now called "Light Depth" per Skylum's page): AI builds a depth map, then redistributes light between foreground and background; two sliders, Amount (shown default 50) and Softness (shown 0); foreground/background adjustable separately. The original Neo version only adjusted lighting front to back. — [Skylum](https://skylum.com/relight-photo); [Fstoppers via search](https://fstoppers.com/node/722372)
- IC-Light (Zhang, Rao, Agrawala, ICLR 2025): diffusion model built on Stable Diffusion 1.5, trained on the principle that a subject's appearance under mixed lights equals the blend of its appearance under each light. Variants: fc (text + foreground, default), fcon (offset noise, slightly worse in user study), fbc (text + foreground + background). Text model takes a prompt plus a "Lighting Preference" direction preset (Left, Right, Bottom shown; "Left" = left white, right black) that seeds the initial latent. Background model lights the subject from a reference background. Repo Apache-2.0, but default BRIA RMBG 1.4 background remover is non-commercial (BiRefNet suggested). Normal maps can be derived by relighting four times (about 4x slower), not trained on normals. No seed/determinism statement. — [IC-Light repo](https://github.com/lllyasviel/IC-Light); [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/1cce374fec7829c24a97ae0e91cd0999-Paper-Conference.pdf)
- Nuke Relight node (Foundry): inputs a colour image with a normal pass and a point-position pass in its channels, a point-type Light node (or Scene for several lights), a camera matching the render, optional material; controls: use alpha (default off), normal vectors (channel), point positions (channel), ambient (default 0); light placed in the 3D viewer; result combined by a Merge set to multiply. Only point lights work. Deterministic and fully editable (pure shading maths). — [Nuke 13.0 reference](https://learn.foundry.com/nuke/13.0/content/reference_guide/3d_nodes/relight.html); [Nuke guide](https://learn.foundry.com/nuke/content/comp_environment/3d_compositing/relighting_2d_images.html) (via search summary)
- Apple Portrait Lighting presets: Natural, Studio (brightens facial features), Contour (dramatic directional lighting), Stage Light (spotlight on face against deep black), Stage Light Mono; Apple describes it as algorithms calculating how facial features interact with light; presets only, no free placement. — [MacRumors](https://www.macrumors.com/2018/02/22/apple-portrait-lighting-behind-the-scenes/); [Apple Photos help](https://support.apple.com/bn-in/guide/photos/phta3a9f5c61/3.0/mac/10.13)
- Lightroom/ACR and Capture One: no native relight tool was found (Capture One has AI subject/background masks only). — [SLR Lounge guide](https://www.slrlounge.com/ai-photo-editing-options/) (weak, absence of evidence)

### Inferences
- Determinism: Nuke Relight and Resolve (given a cached map) are deterministic; Photoshop Relight and IC-Light are generative, and any in-app reuse of them would break Yellowmoon's determinism rule unless run fully offline with fixed seed (IC-Light's seed behaviour is unconfirmed).
- A single-light preset menu (Apple) versus draggable lights (Photoshop, Resolve) are the two product poles; "Amount + Softness" (Luminar) is the minimum-controls pole.

### Gaps
- Not researched or found: Photoshop Neural Filters (Harmonization, any relight filter), ClipDrop/Stability Relight, Fusion's 3D/Shader relight beyond Resolve's own Fusion note, Blender compositing relight, Topaz. No sources retrieved for these.
- Luminar Neo slider ranges and how Relight AI works inside Neo: not on the retrieved page.

## What interaction patterns exist for placing a light on a 2D photo?

### Takeaway
Three patterns are documented: drag a light on the canvas with a depth/position slider (Photoshop, Resolve), drag handles in an overlay (Resolve), and choose a direction preset (IC-Light, Apple). No light-ball/hemisphere widget or "click on subject to set direction" was found in a documented product.

### Cited Findings
- Resolve: handles drawn in Open FX Overlay mode; directional red-ray emitter angle; point source emitter X/Y plus a circle for Z; spotlight adds an X target handle and a large cone-angle circle; also numeric Azimuth/Elevation XY, Light Source XYZ, Spot Target XY. — [DaVinci Resolve Club](https://davinciresolveclub.com/davinci-resolve-relight/)
- Photoshop: drag on canvas plus X/Y/Z sliders, up to three lights each with a colour temperature, on-canvas colour/intensity/diffusion. — [Videomaker](https://www.videomaker.com/?p=73152946)
- IC-Light: direction preset (Left/Right/Bottom) as initial lighting. — [IC-Light repo](https://github.com/lllyasviel/IC-Light)
- Nuke: lights placed in a 3D viewer using camera and position pass. — [Nuke guide](https://learn.foundry.com/nuke/content/comp_environment/3d_compositing/relighting_2d_images.html)

### Inferences
- A hemisphere/light-ball widget would be an original design choice for us, not copied from a documented reference; it maps naturally to Directional (azimuth/elevation) while Point/Spot use a canvas drag plus a depth control.

### Gaps
- Light-ball/hemisphere widgets in other apps and "click a point to set direction" patterns: nothing found in the sources reached.
