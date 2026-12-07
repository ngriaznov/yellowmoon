# DaVinci Resolve's own manual on Relight: labels, groups and what it does not say (read 2026-12-07)

This note closes the gap that `resolve_relight_controls_exact.md` left open: the research could not read Blackmagic's manual, so every label there is second-hand. On 2026-12-07 the manual was read at the source. Short quotes only; the rest is described. Yellowmoon's design is its own: this is a reference for what Resolve does, and none of Blackmagic's text, pictures or interface is copied.

## What was read

| Document | Where | Pages |
|---|---|---|
| DaVinci Resolve 19 Reference Manual (PDF, 186 MB) | `documents.blackmagicdesign.com/UserManuals/DaVinci_Resolve_19_Reference_Manual.pdf` | Chapter 159, "Resolve FX Refine", Relight (Studio Version Only), pages 3386 to 3390; Chapter 107, "Matte Nodes", the Fusion Relight [RLt] node, pages 2354 to 2357 |
| DaVinci Resolve 18.5 New Features Guide (PDF, 2.5 MB) | `documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_18.5_New_Features_Guide.pdf` | Chapter 7, "Resolve FX", pages 47 to 49 |
| DaVinci Resolve 18 and 19 New Features Guides | the same folder | 19's guide has no Relight text; 18's reference manual was fetched and not needed |

The PDFs were kept outside the repository and are not committed. The 21.x manual that the third-party article cites was not read; the 19 manual is the newest primary source here. Relight arrived in 18.5 and the text changed between 18.5 and 19 (below), so a later manual may differ again.

## The control labels, in the order and grouping of the 19 manual (Color page)

1. **Surface Map**: "Use Internal" (make the map in this node and use it at once) or "Use Input 2" (take the map from another Relight node). In 18.5 the same control read "Generate Internally" and "Import From Input 2".
2. **Output Surface Map** (a checkbox; 18.5: "Export Surface Map"). The node then outputs a multi-coloured map of the picture and its other options disappear. A second node, set to "Use Input 2", places the lights.
3. **Light type**, three choices: Directional ("emits from a specific direction at an infinite distance"), Point Source ("emits from a central point") and Spotlight ("a point source … directed into a cone").
4. **Relighting Map Preview** (a checkbox). On, the alpha channel of this light's effect is shown. Off, the picture is shown with the light mask in its alpha.
5. **Diffuse Reflection Properties**, with Brightness, Softness and Distance Falloff. In the 19 manual this group and a **Light Properties** group both appear in the text, with Brightness, **Reach** and **Contrast**: the second wording is the newer one and the first is left over from 18.5, so the shipped controls are most likely Light Properties (Brightness, Reach, Contrast). Softness is described as the size of the light emitter and Contrast as how harsh the light-to-dark transition is; Distance Falloff and Reach are both "how much reflections dim with distance from the light".
6. **Surface Properties** (19; 18.5 called it Glossy Reflection Properties with Brightness and Specularity): **Glossiness** (an illusion of metallic sheen), **Specularity** (how metallic or shiny the glossiness is, once any is added) and **Shadow Softness** (how far light reaches into shadows through ambient reflection).
7. **Spotlight** (shown only for a spotlight): **Beam Angle** (18.5: Cone Angle) and **Edge Softness** (18.5: Drop Off).
8. **Light Position**: for Directional, **Azimuth/Elevation XY**; for Point Source and Spotlight, **Light Source XYZ** and a checkbox **Source Follows FX Tracker**; for Spotlight also **Spot Target XY** ("the position of the base of the spotlight cone") and **Spot Follows FX Tracker**.
9. **External Map** (only with "Use Input 2"): **Rescale Oversaturated**, **Reinterpret Left/Right** (surfaces look concave instead of convex) and **Reinterpret Up/Down** (surfaces look lit from below).
10. **Advanced Options** (only when the node makes the map): a Blanking Regions setting for black bars that are part of the footage, so that the map does not treat them as objects.

On-screen controls appear when the viewer is in "Open FX Overlay" mode. Directional: an emitter drawn with red rays sets the angle. Point Source: the emitter sets X and Y and a circle sets Z. Spotlight: the same, plus an "X" handle for the target and a large circle that scales the cone angle.

## How the light reaches the picture

The manual says it plainly. Placing Relight on a node and turning the preview off "there is no visible change to the image", because the light is a **mask in the alpha channel**, "ready for all of DaVinci Resolve's color grading tools". The suggested first move is to raise Gain (or add colour) in that node, and gamma and saturation may follow. **Brightness "controls the strength of any grading that is applied … It does not add brightness changes on its own but amplifies the changes you make in the grading tools."** For a day-for-night look the alpha can be inverted so that everything but the lit areas darkens. So Resolve has no light colour or strength of its own: the grade supplies both, through the light map. The Fusion node, [RLt], has three inputs (the picture, an effect mask, and a normals input) and is wired with a ColorCorrector into a Merge, with Relight feeding the Merge's effect mask.

## What the manual says about limits and speed

- "The Relight effect creates the illusion of depth … but it does not calculate 3D relationships between objects in the scene. Shapes cannot be made to cast shadows, and depth information cannot be produced." (18.5 worded it as: a spotlight on an object will not cast a shadow on the wall behind.)
- "Analyzing the image to create a Surface Map is very computationally intensive. Calculating the effects of light sources to an existing analysis is comparatively very fast." The default, one node, "re-runs the analysis" whenever the light moves. The remedy is the two-node set-up with the first node cached; several lights can share one analysis, and "three separate lights … will run three times faster than repeating the analysis for each light".
- A Surface Map can come from other software: "There is no universal format for surface normals", hence the External Map options.
- Power Windows, Qualifiers, masks and the Magic Mask can be wired into the first alpha input to limit the light to a person.

## What the manual does not say

- **No numeric ranges, units or defaults** for any control (Brightness, Softness, Reach, Contrast, Glossiness, Specularity, Shadow Softness, Beam Angle, Edge Softness, azimuth, elevation or XYZ). Nothing says whether the angles are degrees or whether XYZ is in pixels or a share of the frame. Those would have to be read from the app itself.
- **No formula** for the light, the falloff or the composite. The alpha is a light mask and the grade is applied through it; whether the mask is in linear or log light, or can exceed 1, is not stated.
- **No light colour control** on the node. Colour comes from grading the node.
- No details of the model that makes the Surface Map beyond that it analyses "the perceived depth and direction of objects".

## What this changes in the other notes

- The labels of `resolve_relight_controls_exact.md` and the report are confirmed except that "Light Properties" (Brightness, Reach, Contrast) and "Surface Properties" (Glossiness, Specularity, Shadow Softness) are the 19 manual's groups; "Diffuse Reflection Properties" and "Glossy Reflection Properties" are the older 18.5 names.
- "Export Surface Map" and "Output Surface Map", "Generate Internally" and "Use Internal", "Cone Angle" and "Beam Angle", "Drop Off" and "Edge Softness" are the same controls renamed between 18.5 and 19.
- The open question of the report, "check whether the node has a colour control", is answered: it has none.
