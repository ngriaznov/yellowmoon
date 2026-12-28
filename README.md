# Yellowmoon

**Cinema colour for raw files.**

Yellowmoon is a free, open-source raw processor for macOS. Drop in ARW files from any Sony camera, or Fujifilm RAF files from X and GFX cameras, and every photo comes out developed, with the colour of a cinema camera: exposure, white balance, noise and colour are handled automatically. Pick a look, adjust a little if you want, export. Done. It's fast: everything after decoding runs on the Mac's graphics card, in the app and in the `ym` command-line tool, exports included. The GPU code is written for [wgpu](https://wgpu.rs), which runs it on Metal, not in Metal directly.

## Screenshots

![A photo developed automatically, Look tab](docs/images/readme/photo-look.png)

| | |
|---|---|
| ![Light tab: exposure, histogram, highlights and shadows](docs/images/readme/photo-light.png) | ![Colour tab: white balance and colour balance](docs/images/readme/photo-colour.png) |
| ![Colour warp: one pin on the grass, moved towards green](docs/images/readme/photo-colour-warp.png) | ![Detail tab: sharpening and noise reduction](docs/images/readme/photo-detail.png) |

![Export panel](docs/images/readme/photo-export.png)

The screenshots are of the development build on Linux (`tools/readme`), in the dark glass interface; on a Mac the photo is drawn by a native view, a Metal layer that wgpu draws into.

## Sony's colour and Yellowmoon's

One raw file from a Sony A1: on the left as the camera renders it, on the right as Yellowmoon develops it with its default look, Signature.

| Sony | Yellowmoon |
|---|---|
| ![The camera's own rendering of the photo](docs/images/readme/compare-sony.jpg) | ![The same raw file developed by Yellowmoon with the Signature look](docs/images/readme/compare-yellowmoon.jpg) |

## Before and after

Another A1 photo in the app on a Mac. Left: Auto set by Antigravity, with the Signature look. Right: Before (`\`), the camera's default rendering of the same raw file.

| Auto by Antigravity, Signature | Before: camera default |
|---|---|
| ![The photo with Auto set by Antigravity and the Signature look](docs/images/readme/before-after-auto.jpg) | ![The same photo in the Before view, the camera's default rendering](docs/images/readme/before-after-before.jpg) |

## Reference Grade

Reference Grade gives a photo the look of a picture you like. You choose the picture, and Claude Code or Antigravity, which you already use, builds the grade out of Yellowmoon's own nodes. You can open the result, read why each node is there and change it.

| Photo, Auto only | Reference | Reference Grade |
|---|---|---|
| ![An A7 III portrait of a bearded man, developed with Auto only](docs/images/readme/reference-grade-photo.jpg) | ![A reference picture with a cold, night-blue look](docs/images/readme/reference-grade-reference.jpg) | ![The same portrait after Reference Grade](docs/images/readme/reference-grade-result.jpg) |

Here Claude (Sonnet) built three nodes over several rounds: **Main** darkens the photo and adds contrast, **Cool sky** cools and mutes everything but the man, and **Person** cools and mutes the man himself, each through its own Object mask. The result is not an exact copy of the reference, and another run would build a different grade.

- **Add node › Reference Grade**, choose a picture (**Image file…** or a photo in the strip), then press **Grade**.
- Claude Code or Antigravity, the program you chose in **Preferences › Auto grading**, builds ordinary Yellowmoon nodes inside the node. It works in a structure pass and then up to six rounds, within 30 minutes.
- The first time you grade with a program, Yellowmoon says what is sent and asks you to agree. The program connects with your own sign-in; Yellowmoon itself makes no connection.
- Open the node to see and change every node in it, each with a note on why it is there.
- **Strength** scales the whole grade. **Grade again** keeps your edits, and **Start over** begins from nothing. **Rounds** goes back to an earlier round.
- **Ungroup nodes** turns it into ordinary nodes in your photo.
- `ym grade` does the same from the command line.
- Answers differ from run to run.

## Why

I like how ARRI looks, but I can't afford an ALEXA. I've used LUTs that smart people make, and they're hit-or-miss: a LUT is static, and it can't know what light a photo was taken in.

So I built a tool that does know. Yellowmoon models how your camera's sensor and an ALEXA sensor each respond to light, estimates the light in every photo with a small learned model, and maps one sensor to the other for that light. The model is trained from scratch, on openly licensed and synthetic data only.

It's free, and it's simple: open your files, export, and never look back. Nothing to catalogue, nothing to maintain. It's how I process photos of my family and our trips.

## What it's for

I don't intend to compete with existing raw processors or to replace any of them. Yellowmoon is simply a quick way to get ARRI-like results from Sony and Fujifilm cameras, open source and free.

## What it does

- Opens ARW files from every Sony camera (uncompressed, lossless and compressed; not yet the compressed files of the A7 V and A7R VI), Fujifilm RAF files from X and GFX cameras, and DNG files.
- Detects your camera and uses its colour profile, built from published sensor measurements of 11 Sony bodies, and the Fujifilm X-T3, X-T4 and GFX 100 (plus the cameras that share their sensors). Others use the closest one, and the photo says so.
- Estimates the light in each photo with a learned model and renders it the way an ALEXA (ALEV III sensor) would have seen it.
- Measures each photo's noise and sets noise reduction and sharpening to match it. Demosaicing and sharpening are variations of classic methods: an edge-directed colour-ratio demosaic, Richardson–Lucy deconvolution for capture sharpening and an unsharp mask with halo control for output sharpening.
- Built-in looks, and a guided import of ARRI's free Look Library.
- Exports JPEG, TIFF, PNG, and DNG with your look baked in.
- A command-line tool, `ym`, with the same results as the app, for scripts and batch jobs.
- Auto can ask a grader to fine-tune each photo: Apple's on-device model on macOS 27, or the Claude Code or Antigravity you have installed (below).
- Reference Grade, from 0.2.5. **Add node › Reference Grade** matches a photo to a picture you like: Claude Code or Antigravity builds the grade out of ordinary nodes, which you can open, change or ungroup (see Reference Grade above). `ym grade` does the same from the command line.
- Nodes and masks, behind a button. The **Nodes** button turns a photo into a small graph (the Input, corrector nodes you add, the Output) so you can grade part of it: a corrector takes masks that are shapes (Linear, Radial), ranges of colour or brightness, painted strokes (Brush), the out-of-focus background, an object you click (found by SAM 2.1 small, bundled, run on your Mac's processor), or the main subject and people (Apple's Vision, on Macs that support it). A node's masks can add up (the default) or intersect, keeping only where every mask overlaps. Show mask (M) shows what a mask selects. The simple view stays the default, and nothing about nodes or masks is saved with a photo.
- A Depth mask, from 0.2.2. **Add mask › Depth** selects by distance from the camera: the nearest part of the photo is fully selected, the farthest not at all, and everything in between is graded, from a depth map that Depth Anything V2-Small (bundled) makes from the photo on your Mac's processor. Click the photo with **Pick depth** to make the mask fade out just past that point, or use **Focus plane** to do the same at the camera's focus point. **Show depth** shows the map.
- A Film node, from 0.2.1. **Add node › Film** makes a photo look as if it had been shot on a colour film, printed on paper and scanned. Pick one of 20 stocks (colour negative, cine negative and slide) and, if you want, a paper; set the exposure, the enlarger's filtering, halation and grain. It takes masks and links like any corrector, and `ym film list` lists the stocks for a `--settings` file. The profiles are modelled on the makers' published data: see the credits.
- Mixers, from 0.2.3. **Add node** offers **Parallel** (adds the change each branch makes to the picture they started from), **Layer** (blends one branch over another through the mask of the node that feeds it: Normal, Add, Subtract, Multiply, Lighten, Darken or Difference, with an Opacity) and **Splitter and combiner** (grade the red, green and blue of a photo separately). Parallel and Layer add a corrector beside the selected node, as Resolve does. A settings file for `ym` can hold them.
- Colour Uniform, from 0.2.4. **Add node › Colour Uniform** makes colours more alike. Pick a colour on the photo (Pick colour is on when the node is added) and the node pulls the colours its masks let through toward it, with **Hue**, **Saturation** and **Lightness** each set from 0 to 100 %. The first pick sets Hue and Saturation to 50 % and adds a Colour range mask on the picked colour, so the change stays local; you can also drag or type the target's Hue, Saturation and Lightness. It takes masks and links like any corrector, and a settings file for `ym` can hold it (`"kind": "color_uniform"`).
- A Blur node, from 0.2.4. **Add node › Blur** blurs the photo, or the part its masks let through, in one of four ways: **Soft**, **Lens** (lights become discs, round or with 5 to 9 blades; **Highlights** strengthens bright ones), **Motion** (along a line) and **Zoom** (stronger the farther from a centre, picked on the photo). **Respect mask edges** (on for a new node) keeps the colours of what is outside the mask out of the blur, so a blurred background has no glow around the subject; with a Depth mask the node blurs the background. Sizes are a share of the photo's size, so the view and every export look alike. It takes masks and links like any corrector, and a settings file for `ym` can hold it (`"kind": "blur"`).
- A Relight node, from 0.2.9. **Add node › Relight** adds one light to the photo, or takes light away, and shows where it falls: **Directional** (from a direction), **Point** (from a place in the picture), **Spot** (a beam) and **Fill** (a soft light from a whole side, like daylight from a window or the sky, with an Occlusion control that keeps corners and creases darker). The node works out which way each part of the photo faces, once for each photo and never saved (a small model, MoGe-2 ViT-S normal, MIT licence), and the node's Light, Colour and Curve tabs grade through that light: Exposure is its strength, Temperature and Tint its colour. Drag the light on the photo, or press **Pick position** and click. **Show surface map** and **Show light** show what the node sees and where the light lands. There are no cast shadows and no highlights from shiny surfaces, the sky is not lit, and Auto and Reference Grade do not use the node yet. It takes masks and links like any corrector, and a settings file for `ym` can hold it (`"kind": "relight"`).

## How the colour works

In short: estimate the light, translate what your camera's sensor recorded into what an ALEXA sensor would have recorded under that light, then grade and display it the way a cinema colourist would.

1. **Raw.** The raw file is decoded to linear camera RGB: black level removed, clipped highlights rebuilt, demosaiced, denoised, lens-corrected.
2. **Light.** A small learned model (FFCC-style colour constancy, about 13,000 parameters per camera profile, trained on synthetic scenes) estimates the scene illuminant from the raw data and the camera's own white balance.
3. **Sensor map.** A 3×3 matrix built for that light (blended by light type and colour temperature) turns white-balanced camera RGB into the RGB an ALEV III sensor would have recorded. It is fitted from published spectral sensitivities of Sony and Fujifilm cameras and my own estimate of the ALEV III curves, which I publish.
4. **ALEXA colour.** From there it follows the ALEXA's own path: ARRI's published camera matrices for 17 colour temperatures (interpolated in mired) into ARRI Wide Gamut 3, then Wide Gamut 4 and exposure. White balance, the sensor map and this step fold into one 3×3 matrix per photo, so colour changes are instant.
5. **Grade and look.** The highlight range (where the camera's clipping point lands, up to an ALEXA's at EI 800), then LogC4 (ARRI's log encoding), where contrast, colour balance, curves and looks work as in a grading suite. A look is a CDL plus a 3D LUT; ARRI's free Look Library imports directly.
6. **Display.** Our own display rendering (a tone curve and a few colour terms, written as plain formulas) renders the result for your screen or the export colour space.

The details, with every constant and gate, are in `docs/02-colour-pipeline.md`.

## Auto grading

Auto sets the exposure and the white of each photo by a fixed rule. That is **Default Auto**: it is the same on every computer and sends nothing anywhere. Beside it, another grader can look at each photo and fine-tune Auto's values: exposure, highlights, shadows, black level, contrast, warmth, tint, saturation and the colours of the shadows and highlights. Choose who grades in **Preferences › Auto grading**:

- **Apple Intelligence** (a Mac with Apple silicon, macOS 27 and Apple Intelligence turned on): Apple's on-device model. It runs on your Mac and sends nothing anywhere. Yellowmoon uses only the on-device model, never Apple's cloud models.
- **Claude Code** and **Antigravity (agy)**: the programs you installed and signed in to yourself. Yellowmoon runs them on your computer and hands them a small copy of each photo (768 pixels on the long side) and your instructions. The program sends them to its own service, Anthropic's or Google's, or the one you set it up to use, with your own account and plan; Yellowmoon makes no connection of its own and never touches your sign-in. The original file, its name and its place on disk stay on your computer. Antigravity is marked experimental.

How it behaves:

- Apple Intelligence is the default where it is available. Claude Code and Antigravity are never chosen for you: the first time you choose one, Yellowmoon says what is sent and where, and asks you to agree. Cancel keeps the previous choice. A row for a program that is installed but not usable is listed greyed out and says why, for example "Not signed in".
- A photo appears at once with Default Auto. When the answer arrives, a second or a few later, its Auto values and the picture update, and the Automatic card on the Look tab says who graded it. Exports wait for the answers. A photo whose answer fails keeps Default Auto's values.
- Only values you leave on Auto change. Anything you set by hand stays as you set it. Your own instructions, in Preferences, go to whichever grader you chose.
- Answers can differ. Apple's model gives the same answer on one Mac and macOS version, but Claude Code and Antigravity have no seed, so the same photo can be graded differently from run to run. Every export records which Auto made it and the model that answered (`ym:Auto` and `ym:AutoAdvisor` in its metadata), and its settings pin the values, so rendering from them gives the same picture.
- A grader that is not there is not shown, or is greyed out, and Auto works as before.
- `ym` follows the same setting and the same consent. `ym render --auto-provider claude` (or `apple`, `agy`, `yellowmoon`) chooses for one run; naming a program is your agreement to send photos to it for that run, and nothing is saved. `ym doctor` says what is available and, if not, why. `--apple-auto on` and `off` still work.

This is a first version: how much each answer moves a photo is still being tuned. The details are in `docs/22-auto-providers.md` and, for Apple's model, `docs/19-apple-auto.md`.

## Install

Download the latest `.dmg` from [GitHub Releases](https://github.com/ngriaznov/yellowmoon/releases/latest), or use Homebrew:

```
brew tap ngriaznov/yellowmoon https://github.com/ngriaznov/yellowmoon
brew install --cask yellowmoon
```

Yellowmoon needs macOS 14 Sonoma or later, on Apple silicon or Intel. Auto with Apple Intelligence needs macOS 27 on Apple silicon, with Apple Intelligence turned on in System Settings.

Open the `.dmg` and drag Yellowmoon to Applications. The app updates itself: it checks for a new version every hour and installs it in the background; click **Update ready** at the top right to restart into it now, or it runs the next time you open Yellowmoon (Yellowmoon › Check for Updates… checks at once). Versions 0.1.x are test releases.

How to use it: the [user guide](docs/user/index.md).

### Allow Yellowmoon to open

Yellowmoon is free and is not signed with an Apple Developer ID, so the first time you open it macOS stops it with "Apple could not verify Yellowmoon is free of malware" (or "Yellowmoon is damaged and can't be opened"). The app is fine; macOS only knows that it was downloaded and not notarised by Apple. Allow it once, in one of these ways:

- **macOS 15 Sequoia and later.** Open Yellowmoon and choose **Done** in the warning. Open **System Settings › Privacy & Security**, scroll down to **Security**, click **Open Anyway** next to "Yellowmoon was blocked to protect your Mac", and confirm with your password or Touch ID. Open Yellowmoon again and choose **Open Anyway**.
- **macOS 14 Sonoma.** In Applications, Control-click (or right-click) Yellowmoon, choose **Open**, then **Open** again in the warning.
- **Terminal, any version** (also when macOS says the app is damaged). Remove the download mark, then open the app as usual:

  ```
  xattr -dr com.apple.quarantine /Applications/Yellowmoon.app
  ```

You only do this once. After that Yellowmoon opens like any other app, and the updates it installs itself don't ask again. A new `.dmg` downloaded by hand needs the same step.

## Command line

```
ym render ~/Pictures/2026-10-04 --look neutral --format jpeg --long-edge 3000
ym info DSC04204.ARW
ym render DSC04204.ARW --auto-provider yellowmoon   # Default Auto, the same on every computer
ym render DSC04204.ARW --auto-provider claude       # Claude Code grades it (sends a small copy of the photo to Anthropic)
ym grade DSC04204.ARW --reference still.jpg --auto-provider claude --out-settings grade.json   # builds a Reference Grade
ym looks import ~/Downloads/<ARRI look package>.zip
ym render DSC04204.ARW --settings graph.json        # settings that need more than the flags: other nodes, masks, links
                                                    # (an export's XMP holds a photo's settings as ym:Settings, in the same form)
ym doctor                                           # the Masks line lists the kinds of mask this computer can make
```

From 0.2.0 a photo's settings are a graph of nodes (the Input, node 1 Main, any other nodes, the Output): each flag sets a field of one of them, and `--settings` takes the whole graph, or only the part you change. A file that adds a second node, Sky, with a Linear mask and a cooler trim:

```json
{ "nodes": { "items": [
    { "id": 2, "kind": "corrector", "name": "Sky", "trim": { "temperature": -18 },
      "masks": { "items": [ { "kind": "linear", "center": [0.5, 0.2], "feather": 0.25 } ] } } ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } } ] } }
```

A mask of the kinds `object`, `subject`, `people`, `background` and `depth` is found from the photo when `ym` exports it, so the same file gives the same mask in the app; `subject` and `people` need a Mac that supports Apple's Vision, and a photo that needs a mask this computer cannot make fails with a sentence that says what to do, and is not written. `ym doctor` prints a **Masks** line with the kinds this computer can make and why it cannot make the others. A settings file in the form of Yellowmoon 0.1 is refused with a sentence that says so, and `ym render --json` and `ym info --json` print settings in the new form. `docs/10-cli.md` has the rest.

## Licence and credits

Apache-2.0. Model weights in `data/models/` carry the licence their model card states (a model trained on ShareAlike data is CC BY-SA 4.0, with its own `LICENSE` file). See `NOTICE` for third-party data and credits, including Meta's SAM 2.1 small weights for Object masks (Apache-2.0), the Depth Anything V2-Small weights for Depth masks (Apache-2.0), ARRI's published ALEXA colour matrices (via the Academy's aces-dev, AMPAS licence) and Weta's Sony and Fujifilm sensor measurements (rawtoaces-data, Apache-2.0).

This product includes DNG technology under license by Adobe.

Film profiles by [Andrea Volpato (spektrafilm)](https://github.com/andreavolpato/spektrafilm), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The Film node reads them as unmodified data files; Yellowmoon uses none of spektrafilm's code, and its engine is our own. The profiles were made from the makers' published data sheets. Modelled on published data. Not affiliated with Kodak or Fujifilm. Kodak, Portra, Ektar, Vision3, Ektachrome, Kodachrome, Fujifilm, Velvia and the other film and paper names shown are trademarks of their owners.

Yellowmoon is not affiliated with ARRI, Sony or Fujifilm. ARRI and ALEXA are trademarks of ARRI AG; Sony is a trademark of Sony Group Corporation; Fujifilm is a trademark of FUJIFILM Corporation. ARRI's looks are never included with Yellowmoon: you download them from ARRI and the app imports them.
