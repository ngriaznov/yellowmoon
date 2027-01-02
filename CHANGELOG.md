# Changelog

All notable changes to Yellowmoon are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) (0.x during M0 to M3, 1.0.0 at the end of M4).

A version bump on `main` publishes a release (`docs/12-distribution.md`), so every "Release x.y.z" pull request
moves the entries below from Unreleased into a dated section for that version.

## [Unreleased]

## [0.4.4] - 2027-01-02

This release fixes two faults of the picture on screen and gives the photo more room in a tall, narrow window. **Exports come out with the same pixels as in 0.4.3.** The pipeline version is still 0.23.0. Settings files, presets and albums have the same format as before.

### Fixed

- **No more black lines at the edge of a zoomed-out photo with a Film or Blur node.** The first or last row or column of the photo could be black, and a mask could miss it. Only the picture on screen was wrong; exports were right.
- **A cropped photo no longer shows what was cropped away beside its frame.** Where there was room around the frame, the rest of the photo showed there, or black bands with a Film or Blur node. Exports were right here too.

### Changed

- **In a tall, narrow window the photo gets the spare height, not the filmstrip.** The filmstrip stops at a set height, so its thumbnails no longer grow huge and blurry. Portrait photos show much larger there. Common window sizes look as before.

### Known limits

- The changes were checked on a Mac by the automated tests only, not by hand.

## [0.4.3] - 2026-12-31

This release gives Fujifilm photos their own **Auto white balance**, as Sony photos have had, and fixes two smaller things. The pipeline version is 0.23.0 (0.4.2 had 0.22.2). **Fujifilm photos from X and GFX cameras can look different.** Every other photo comes out with the same pixels as in 0.4.2. An album with Fujifilm photos whose white balance is on Auto will look different when you open it. Settings files, presets and albums have the same format as before.

### Changed

- **Fujifilm: Auto white balance now reads the light in the photo.** Until now it took the camera's own white balance. It keeps close to the camera's tint and corrects the colour temperature where the picture says otherwise, but not all the way, so a sunset stays warm. **Most daylight photos come out a little warmer**, and photos in lamp light are often less orange. This covers RAF files and DNG files made from them.
- **Fujifilm: a RAF and a DNG made from it now show the same temperature.** They could differ by up to about 250 K before.
- **A thin line above a dialog's buttons shows that there is more below.**

### Fixed

- **A damaged DNG that states an impossibly large image is now refused as too large.**

### Known limits

- Auto white balance for Fujifilm can still be wrong in a scene filled by one colour and on a warm evening. If a photo looks off, use **Pick white** (W) or set Kelvin and Tint yourself.
- It was measured on public photos from other cameras and compared by eye on 27 public Fujifilm photos. On about 6 in 100 of the measured photos it was clearly further from the right white than the camera's own setting.
- For a Fujifilm model that is not among the 58 this version knows, a RAF and its DNG can still show a different temperature for the same light.
- The changes were checked on a Mac by the automated tests only, not by hand.

## [0.4.2] - 2026-12-31

This release makes a filled area in **Object Removal** keep the right colour when you adjust the photo, and fixes long dialogs and a few smaller things. The pipeline version is 0.22.2 (0.4.1 had 0.22.1). **Only photos with an Object Removal node, and DNG files made from Fujifilm S3 Pro and S5 Pro raws, can look different; every other photo comes out with the same pixels as in 0.4.1.** Settings files, presets and albums have the same format as before.

### Added

- **Manual pages for the `ym` command.** `man ym` and `man ym-render` show what `--help` shows. Homebrew installs them.
- **Pictures in the user guide:** the node view, Object Removal, saving a preset and importing looks.

### Fixed

- **Object Removal: a filled area keeps its colour when you change the exposure.** Next to something dark or strongly coloured, a Fill in a darkened photo could stay too light and turn teal or grey.
- **Object Removal: a filled area follows your adjustments.** With Object Removal after Main, a Fill could stand out as too light, too dark or off in colour when you changed Exposure, Shadows, Black, Saturation, the curve and other controls. It now takes the same adjustments as the picture round it. Adjustments limited by a mask are not covered.
- **Object Removal: a removal says "Finding…" until it is made.** The first removal on a photo could be listed as done for minutes while the photo still showed the thing.
- **Object Removal: the list says "Finding…" while it looks for the object you clicked.** It kept asking for the click, sometimes for minutes on a slow computer.
- **Fujifilm S3 Pro and S5 Pro DNGs: a blown sky no longer turns violet when you darken it.**
- **A dialog too tall for the window keeps its buttons in view.** Its middle scrolls, with the wheel too; before, a button could be cut off and the wheel over the dialog did nothing.
- **Dialogs and menus no longer show two thin scroll bars when everything fits.** With scroll bars that are always shown (as with a mouse), every one of them had a light line at the right and at the foot.
- **`ym render --help` no longer shows an example with an option that does not exist.**

### Known limits

- A filled area does not take adjustments that are limited by a mask in a node before Object Removal, so it can stand out there.
- If the mark leaves out a shadow, or part of the object, the filled area keeps its own tone there and an edge can show. Mark a little more.
- The changes were checked on a Mac by the automated tests only, not by hand.

## [0.4.1] - 2026-12-30

This release makes **Object Removal** work on portrait photos and fixes the faults we found when we tested it on many real photos. The pipeline version is 0.22.1 (0.4.0 had 0.22.0). **Only photos with an Object Removal node can look different; every other photo comes out with the same pixels as in 0.4.0.** Settings files, presets and albums have the same format as before.

### Added

- **A user guide.** How to install Yellowmoon, open photos, adjust them and export, with a page on Object Removal and one on problems. It is in `docs/user` and linked from the README.
- **Object Removal: "Add a spot in the middle".** A button in the Tools card puts a spot in the middle of what is on screen, so a spot can be placed and moved with the keyboard. The Threshold slider now has a tooltip.

### Changed

- **Object Removal: Auto fills a small mark or a thin line that has something busy round it.** A wire that runs into a tree or a roof, or a spot on a patterned wall, is now filled rather than healed. That leaves fewer wrong patches but takes a few seconds longer, and fine texture can come out smoother. On a face, only lines are filled. Marks over sky or a smooth wall are healed as before.
- **Object Removal: the Method tooltip says what Auto does more exactly.**
- **Preferences now says that updates are checked every hour, as they already were.**
- **Object Removal: less waiting.** The first removal of a photo is quicker when the node has been there for a moment, and a new removal shows first, while the ones near it are still being worked out again.

### Fixed

- **Object Removal: works on portrait photos.** On a photo taken with the camera turned, a removal could be refused with "The region is outside the photo.", or be patched with the wrong part of the picture, often a grey, noisy disc. This affected photos since Object Removal arrived in 0.2.10.
- **Object Removal: fewer dots on very thin marks.** A Heal on a hair or a fine wire could leave small light and dark dots, most of all in noisy or dark places.
- **Object Removal: no more hard edge across a long healed line.** A long wire or marking healed in several stretches could show a step where two stretches met.
- **Auto: changing the instructions no longer marks a photo as failed.** Now and then, after you changed the instructions for Auto, a photo could be marked as failed until you pressed Re-run.
- **Auto: Claude Code and Antigravity no longer stay on "checking".** Changing the instructions, or closing the photos, during the first check could stop it, and photos then waited until something checked again.
- **Object Removal: the grain of a filled area matches the photo.** It could be much stronger than round the mark, with coloured speckles, near edges and texture. It now follows the noise of the photo. In fine texture the patch can be a little smoother than round it.
- **Object Removal: the tone of a filled area fits better.** A Heal on skin could leave a light patch with a visible edge. The tone is now matched right where the blend ends. If a soft mark reaches past the area you marked, mark a little more of it.
- **Object Removal: no more dark discs.** Two removals close to one another, two pieces of one brush removal, removals in two Object Removal nodes, and a removal at the photo's edge or in a corner could leave a dark (with a negative exposure, a light) disc where the photo was filled. They now come out like a removal on its own.
- **Object Removal: Heal finds a source more often.** A hair marked in several parts, or a mark close to other removals, could stop an export with "Nothing to copy from here." Heal now looks more closely, and then further away, before it gives up. Where it gives up it can take a few seconds longer to say so.
- **One press of Esc is enough while a tooltip is open.** The tooltip took the first press, so a view or a tool (Show spots, Show mask, Crop and others) needed a second one.
- **Object Removal: Fill keeps up with large exposure changes.** A Fill in a photo brightened or darkened by more than about two stops could stay at the old brightness. It now follows the picture.
- **Moving around the photo no longer waits for the small node previews.** With several removals, a pan or zoom could stall for a few seconds while the previews in the node editor were drawn. The previews now give way and appear once you stop.
- **Object Removal: holding Delete or Backspace removes one removal, not one after another.** Delete with Shift, Alt, Cmd or Ctrl now removes nothing, as in the Masks card.

### Known limits

- A filled area next to something dark or strongly coloured can turn grey or teal when the photo is darkened by about two stops or more, with Exposure or with Main's exposure trim. Strong Shadows or Black settings in Main can leave it slightly too light or too dark. 0.4.0 does the same. We are working on a fix.
- If the mark leaves out a shadow, or part of the object, the filled area keeps its own tone there and an edge can show. Mark a little more.
- The changes were checked on a Mac by the automated tests only, not by hand.

## [0.4.0] - 2026-12-26

The stable release that follows one pre-release (0.4.0-beta.1), so the app's updater and Homebrew offer it. If you are updating from 0.3.1, this is everything that is new since then. Yellowmoon opens **Fujifilm raw files**. The pipeline version is 0.22.0 (0.3.1 had 0.21.1). **ARW photos, and DNGs of every camera that is not a Fujifilm X or GFX, come out with the same pixels as in 0.3.1.** Settings files, presets and albums have the same format as before.

### Added

- **Fujifilm RAF files.** Every X and GFX camera since the first X100: X-Trans and Bayer sensors, 12, 14 and 16 bits, uncompressed, lossless compressed and compressed files. Open them, drop them, put them in albums and render them with `ym`, like ARW and DNG files. The samples were compared with two independent decoders on 31 public files, with no difference.
- **Fujifilm colour profiles.** The X-T3, X-T4 and GFX 100 have profiles from published spectral measurements. The X-T30, X-T30 II, X-Pro3, X-S10, X-E4, X100V and GFX100S use the profile of a camera with the same published colour data. Every other X and GFX camera borrows the X-T3 or GFX 100 profile, and the Camera card says that its colours are an estimate.
- **Lens corrections from the RAF file.** Distortion, colour fringing and dark corners are corrected with the numbers the camera wrote. They follow the same switches as for Sony lenses. On most cameras the picture is framed like the camera's own JPEG (the exceptions are under Known limits).
- **`ym info` shows a RAF file's** compression, mosaic, colour profile, lens corrections, dynamic range setting and exposure offset.

### Changed

- **DNGs made from Fujifilm X and GFX raw files use the new profiles.** 0.3.1 used the matrices in the file, so these photos get different colour, and often a different automatic exposure. A DNG that is already demosaiced is not affected.
- **These DNGs also take the lens corrections, black and white levels and framing of the RAF they were made from,** where the converter kept the camera's data. Yellowmoon now reads that data instead of the converter's own version of it. Of 28 cameras that were compared, 27 look the same from the DNG as from the RAF (median ΔE00 under 0.5); without this it was 11.
- **DNGs of the X10, X-S1 and XF1 export at the camera's 2816 x 2116 pixels,** as their RAF files do. The converter asks for 4000 x 3000, which adds no detail and squeezes the picture slightly.
- **HDR merges of Fujifilm files that state no white balance no longer have a green cast.**

### Known limits

- Fujifilm's film simulations are not applied. Yellowmoon uses its own looks.
- On a Mac, RAF files were opened and checked by hand on the beta. Most camera models and compressions were checked only by the automated tests on public files, not by hand.
- Fujifilm's FinePix cameras other than the first X100 (the EXR and Super CCD models included) and the GX680 back are not supported.
- A DNG of an XF1 can differ slightly from its RAF with lens corrections on (median ΔE00 0.51 against our limit of 0.5). The DNG holds only the converter's approximation of the camera's lens correction.
- On a camera that borrows a profile, a RAF and its DNG can show a different temperature for the same light. The pictures look alike.
- On a few lenses the camera's own numbers for blue fringing are too strong, so a slight blue or yellow edge can remain (seen with the XF18mmF2 and the XF35mmF2).
- The XF1 and the XQ1 crop their JPEG 4 to 5 % tighter than Yellowmoon crops the raw file, and the XQ2 about 1 % tighter.
- A stand-in profile is less certain on the small-sensor X cameras and on the X-A and X-T100 series. Adjust the white balance by eye if a photo looks off.

## [0.4.0-beta.1] - 2026-12-26

The first pre-release (a beta) of 0.4.0, for testing. Yellowmoon opens **Fujifilm raw files**. It has everything of 0.3.1. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.22.0 (0.3.1 had 0.21.1). **ARW photos, and DNGs of every camera that is not a Fujifilm X or GFX, come out with the same pixels as in 0.3.1.** Settings files, presets and albums have the same format as before.

### Added

- **Fujifilm RAF files.** Every X and GFX camera since the first X100: X-Trans and Bayer sensors, 12, 14 and 16 bits, uncompressed, lossless compressed and compressed files. Open them, drop them, put them in albums and render them with `ym`, like ARW and DNG files. The samples were compared with two independent decoders on 31 public files, with no difference.
- **Fujifilm colour profiles.** The X-T3, X-T4 and GFX 100 have profiles from published spectral measurements. The X-T30, X-T30 II, X-Pro3, X-S10, X-E4, X100V and GFX100S use the profile of a camera with the same published colour data. Every other X and GFX camera borrows the X-T3 or GFX 100 profile, and the Camera card says that its colours are an estimate.
- **Lens corrections from the RAF file.** Distortion, colour fringing and dark corners are corrected with the numbers the camera wrote. They follow the same switches as for Sony lenses. On most cameras the picture is framed like the camera's own JPEG (the exceptions are under Known limits).
- **`ym info` shows a RAF file's** compression, mosaic, colour profile, lens corrections, dynamic range setting and exposure offset.

### Changed

- **DNGs made from Fujifilm X and GFX raw files use the new profiles.** 0.3.1 used the matrices in the file, so these photos get different colour, and often a different automatic exposure. A DNG that is already demosaiced is not affected.
- **These DNGs also take the lens corrections, black and white levels and framing of the RAF they were made from,** where the converter kept the camera's data. Yellowmoon now reads that data instead of the converter's own version of it. Of 28 cameras that were compared, 27 look the same from the DNG as from the RAF (median ΔE00 under 0.5); without this it was 11.
- **DNGs of the X10, X-S1 and XF1 export at the camera's 2816 x 2116 pixels,** as their RAF files do. The converter asks for 4000 x 3000, which adds no detail and squeezes the picture slightly.
- **HDR merges of Fujifilm files that state no white balance no longer have a green cast.**

### Known limits

- Fujifilm's film simulations are not applied. Yellowmoon uses its own looks.
- The Mac checks are not done yet: opening and dropping `.raf` files, and the speed on a Mac's graphics card. They are the reason for this beta.
- Fujifilm's FinePix cameras other than the first X100 (the EXR and Super CCD models included) and the GX680 back are not supported.
- A DNG of an XF1 can differ slightly from its RAF with lens corrections on (median ΔE00 0.51 against our limit of 0.5). The DNG holds only the converter's approximation of the camera's lens correction.
- On a camera that borrows a profile, a RAF and its DNG can show a different temperature for the same light. The pictures look alike.
- On a few lenses the camera's own numbers for blue fringing are too strong, so a slight blue or yellow edge can remain (seen with the XF18mmF2 and the XF35mmF2).
- The XF1 and the XQ1 crop their JPEG 4 to 5 % tighter than Yellowmoon crops the raw file, and the XQ2 about 1 % tighter.
- A stand-in profile is less certain on the small-sensor X cameras and on the X-A and X-T100 series. Adjust the white balance by eye if a photo looks off.

## [0.3.1] - 2026-12-25

A fix release for DNG files. It corrects three faults in how 0.3.0 renders the DNGs of Fujifilm X-Trans cameras and of other cameras whose sensor is not a plain Bayer mosaic, and it opens some DNGs that 0.3.0 refused or rendered black. The pipeline version is 0.21.1 (0.3.0 had 0.21.0). **ARW photos and Bayer DNGs come out with the same pixels as in 0.3.0.** DNGs with an X-Trans, block or four-colour mosaic look different. Settings files, presets and albums have the same format as in 0.3.0.

### Fixed

- **Dotted edges on X-Trans photos are gone.** Lettering, branches, wires and other fine contrasty edges had a pattern of dots and dashes along them. The demosaic for mosaics that are not Bayer now works on white-balanced values on a square-root scale and follows the direction of an edge. On 42 test images mosaicked to X-Trans, the colour error falls from ΔE00 2.90 to 2.08.
- **Blown highlights no longer turn magenta when you darken an X-Trans photo.** Highlight recovery did not run on these mosaics. It now does, on X-Trans, four-colour and block mosaics alike, and a blown neutral area stays neutral at every exposure. The highlight recovery switch works for them too.
- **Noise is measured correctly on mosaics that are not Bayer.** The estimate mixed the colours of an X-Trans mosaic, so noise reduction started from a wrong value. These photos get a different amount of noise reduction in Auto.
- **DNGs with two samples per pixel open.** Fujifilm's Super CCD SR and EXR cameras (S3 Pro, S5 Pro, F550EXR) store two photodiodes per pixel, and 0.3.0 called their DNGs damaged. Yellowmoon reads the main photodiode.
- **HDR merges from darktable no longer render black.** Yellowmoon now recognises floating-point samples stored in the other byte order, and a white level stored as the bits of a floating-point number.

### Changed

- **`ym info` names the mosaic** of a DNG that is not Bayer.
- **X-Trans and other non-Bayer DNGs take longer to render.** On the processor, a 40 MP X-Trans photo needs about 70 % more processor time than in 0.3.0 (124 s against 73 s, shared by the cores of a four-core test machine). The time on a graphics card has not been measured. ARW and Bayer photos take the same time as before.

### Known limits

- Small, strongly coloured spots in an X-Trans photo (the stamens of a flower, a blue point of light) can show faint dots at 100 % and closer.
- Where a blown area meets a hard dark edge, a slight reddish fringe can remain. A very smooth ramp into a blown area can show a faint ripple.
- In DNGs of the Fujifilm S3 Pro and S5 Pro, a blown sky still turns violet when you darken the photo. Their sensors clip a little below the white level that the file states, and highlight recovery does not notice it.
- Only the main photodiode of a two-sample file is read, so the extra highlight range of the second one is not used.
- Fujifilm's own `.raf` files are still not opened.
- The known limits of 0.3.0 still apply (see its section below).

## [0.3.0] - 2026-12-21

The stable release that follows one pre-release (0.3.0-beta.1), so the app's updater and Homebrew offer it. If you are updating from 0.2.10, this is everything that is new since then. It adds **DNG input**: Yellowmoon opens `.dng` files as well as ARW files. The pipeline version is 0.21.0 (0.2.10 had 0.20.0). An ARW photo comes out with the same pixels as in 0.2.10: all 80 pictures of the default golden set, which are made from ARW files, are identical. Settings files, presets and albums have the same format as in 0.2.10; nothing was added to them. An older build can't open the `.dng` photos that an album lists.

### Added

- **Open DNG files.** The open dialog, the drop zone and folders take `.dng` next to `.arw`, and a folder opens with both kinds in it. `ym render` and `ym info` take them too. Other raw formats (CR3, NEF, RAF and the rest) are still not opened.
- **A DNG from a supported Sony body renders exactly as its ARW.** It takes the same profile, the same noise prior and the same lens tables. Where the file also carries lens opcodes, Sony's tables are used for the kinds they cover, so the picture matches the ARW's. A DNG made from a lossy compressed ARW has no quantisation-step plane, so it differs slightly from the ARW.
- **Every other camera takes the matrix route.** The colours come from the matrices in the file, and the camera card says "{Make} {Model}. Colours come from the matrices in the file." There is no claim that this is as accurate as the spectral profiles of the Sony bodies. White balance comes from the file's `AsShotNeutral` and the light presets; Yellowmoon does not estimate the light of a file that is not from Sony.
- **A DNG exported by Yellowmoon opens again** as a linear DNG, on the matrix route.
- **Layouts.** Bayer; X-Trans and other repeating patterns; Quad Bayer and other block mosaics; four-colour sensors; monochrome; linear (LinearRaw) files of one, three or four planes; and staggered layouts (`CFALayout` 2 to 9) with `DefaultScale`. Everything that is not Bayer is demosaiced with a new generic method. A Quad Bayer file is binned to 12 MP by default; `ym render --cfa-full` keeps the full resolution. The camera card says "Quad Bayer: binned to 12 MP" for the default.
- **Four-colour linear DNGs.** A DNG that stores four colour planes already demosaiced (RGBE, CMYG and the like), as Adobe's converter makes from a four-colour camera's file, opens and renders like any other photo. `ym info` shows its layout as "LinearRaw, 4 planes".
- **Compressions.** Uncompressed, lossless JPEG, Deflate (with the predictors), lossy JPEG and lossless JPEG XL. A lossy JPEG XL file is refused with "This DNG uses a compression Yellowmoon can't read."
- **Floating-point samples (16, 24 and 32 bits) and integers wider than 16 bits** are read at full precision, with no rounding to 14 bits.
- **The file's opcodes are applied:** the three opcode lists, including `GainMap`, `FixVignetteRadial` and the warps, on the CPU and on the graphics card. The camera card has a line that says what corrects the lens: from the file, from Sony's tables, or "Lens data: none".
- **Noise priors for DNG files.** A file's `NoiseProfile` seeds the noise estimate when it has one; otherwise the prior comes from the camera's sensor class (full frame, APS-C, 1-inch, compact).
- **`ym info` has a Route row** for a DNG: Sony (registry), Sony (stand-in), Matrix or Own export.

### Fixed

- **A lens that records no aperture no longer shows "f/0"** in the photo's camera line, the Light tab or `ym info`. A field the file does not state is left out.

### Known limits

- On a Mac, a DNG was opened and checked by hand on the beta. The other layouts and compressions are covered by the automated tests, on the CPU and on Metal, not checked by hand. The JPEG XL decoder of the Apple-silicon build has not been compared with that of the Intel build.
- The public set has no X-Trans, Quad Bayer or Sony DNG file, so those layouts are tested on files we generated, and the Sony route on files made by Adobe's converter. Four-colour files are tested on generated files and on files Adobe's converter made from four four-colour cameras.
- A DNG with two colour planes is refused: "This DNG has two colour channels. Yellowmoon can't place its colours." The DNG specification gives two planes no colour meaning. Lossy JPEG XL is refused.
- A file without `NoiseProfile` uses the prior of its class. One Magic Lantern frame (Canon 5D Mark III) has a class prior outside the estimator's spread.
- The neural demosaic has no trained weights; the generic method is classical.
- No real file with a staggered layout or a `DefaultScale` other than 1 has been rendered; those are tested on generated files.
- The known limits of 0.2.10 still apply (see its section below).

## [0.3.0-beta.1] - 2026-12-20

The first pre-release (a beta) of 0.3.0, for testing. It adds **DNG input**: Yellowmoon opens `.dng` files as well as ARW files. It has everything of 0.2.10. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.21.0 (0.2.10 had 0.20.0). An ARW photo comes out with the same pixels as in 0.2.10: all 80 pictures of the default golden set, which are made from ARW files, are identical. Settings files, presets and albums have the same format as in 0.2.10; nothing was added to them. An older build can't open the `.dng` photos that an album lists.

### Added

- **Open DNG files.** The open dialog, the drop zone and folders take `.dng` next to `.arw`, and a folder opens with both kinds in it. `ym render` and `ym info` take them too. Other raw formats (CR3, NEF, RAF and the rest) are still not opened.
- **A DNG from a supported Sony body renders exactly as its ARW.** It takes the same profile, the same noise prior and the same lens tables. Where the file also carries lens opcodes, Sony's tables are used for the kinds they cover, so the picture matches the ARW's. A DNG made from a lossy compressed ARW has no quantisation-step plane, so it differs slightly from the ARW.
- **Every other camera takes the matrix route.** The colours come from the matrices in the file, and the camera card says "{Make} {Model}. Colours come from the matrices in the file." There is no claim that this is as accurate as the spectral profiles of the Sony bodies. White balance comes from the file's `AsShotNeutral` and the light presets; Yellowmoon does not estimate the light of a file that is not from Sony.
- **A DNG exported by Yellowmoon opens again** as a linear DNG, on the matrix route.
- **Layouts.** Bayer; X-Trans and other repeating patterns; Quad Bayer and other block mosaics; four-colour sensors; monochrome; linear (LinearRaw) files of one or three planes; and staggered layouts (`CFALayout` 2 to 9) with `DefaultScale`. Everything that is not Bayer is demosaiced with a new generic method. A Quad Bayer file is binned to 12 MP by default; `ym render --cfa-full` keeps the full resolution. The camera card says "Quad Bayer: binned to 12 MP" for the default.
- **Compressions.** Uncompressed, lossless JPEG, Deflate (with the predictors), lossy JPEG and lossless JPEG XL. A lossy JPEG XL file is refused with "This DNG uses a compression Yellowmoon can't read."
- **Floating-point samples (16, 24 and 32 bits) and integers wider than 16 bits** are read at full precision, with no rounding to 14 bits.
- **The file's opcodes are applied:** the three opcode lists, including `GainMap`, `FixVignetteRadial` and the warps, on the CPU and on the graphics card. The camera card has a line that says what corrects the lens: from the file, from Sony's tables, or "Lens data: none".
- **Noise priors for DNG files.** A file's `NoiseProfile` seeds the noise estimate when it has one; otherwise the prior comes from the camera's sensor class (full frame, APS-C, 1-inch, compact).
- **`ym info` has a Route row** for a DNG: Sony (registry), Sony (stand-in), Matrix or Own export.

### Fixed

- **A lens that records no aperture no longer shows "f/0"** in the photo's camera line, the Light tab or `ym info`. A field the file does not state is left out.

### Known limits

- The Mac checks are not done yet: the new graphics kernels on Metal (and four 128 MiB bindings for float files), the open dialog and drop zone with a `.dng`, and JPEG XL on Apple silicon and on Intel. They are the reason for this beta.
- The public set has no X-Trans, Quad Bayer, four-colour or Sony DNG file, so those layouts are tested on files we generated, and the Sony route on files made by Adobe's converter.
- A file without `NoiseProfile` uses the prior of its class. One Magic Lantern frame (Canon 5D Mark III) has a class prior outside the estimator's spread.
- The neural demosaic has no trained weights; the generic method is classical.
- A linear (LinearRaw) DNG with four colour planes, which a converter makes from a four-colour camera's file, does not open yet: it says "Yellowmoon can't read this kind of DNG yet." Lossy JPEG XL is refused.
- No real file with a staggered layout or a `DefaultScale` other than 1 has been rendered; those are tested on generated files.
- The known limits of 0.2.10 still apply (see its section below).

## [0.2.10] - 2026-12-16

The stable release that follows three pre-releases (0.2.10-beta.1 to 0.2.10-beta.3), so the app's updater and Homebrew offer it. If you are updating from 0.2.9, this is everything that is new since then. It adds the **Object Removal** node. The pipeline version is 0.20.0 (0.2.9 had 0.19.0): a photo without an Object Removal node comes out with the same pixels as in 0.2.9. A settings file, preset or album that has an Object Removal node needs this version: an older build refuses it.

### Added

- **An Object Removal node.** **Add node › Object Removal** takes dust, marks and objects out of the photo and puts in new pixels made from the same photo. The node is added right after Main, so the nodes after it see the cleaned picture.
  - **Three ways to mark what to remove.** **Spot**: click a speck, and drag to set its size, or set it with the **Size** slider in the Tools card; a placed spot has its own **Size** in the Selected removal card. **Brush**: paint over a wire, a hair or a road marking; Alt-drag erases. **Click object**: click a bin or a sign and the Object tool (SAM 2.1, as in the Object mask) finds its outline; Alt-click takes a part away, or draw a box. Each mark is one removal in the **Removals** list, with an eye to turn it off and a delete. Esc ends a tool, and the Tools card says "The tool is off. Click a tool to use it again."
  - **Heal and Fill.** **Heal** copies a nearby patch of the photo and matches its tone to the edges. **Fill** makes new content for a larger area. **Auto**, the default, chooses for each piece of what you marked: thin and small marks heal, larger areas fill. The line under Method says what Auto chose.
  - **The source of a heal.** It shows on the photo as a second outline, joined to the mark by a line. Drag it to choose the place yourself, press **Refresh** to try another place, or **Reset source** to go back to the automatic one.
  - **Skin heals from skin.** A mark on a face heals from the same face's skin, never from the lips, brows, eyes or hair. The node uses the faces that Face Refinement finds; a Face Refinement node does not need to be in the graph.
  - **Grow and Edge.** **Grow** sets how far the fix reaches past what you marked. **Edge** sets how softly it blends into the photo around it.
  - **Show spots.** Shows the photo with its local contrast stretched, so dust and marks stand out; **Threshold** sets how strongly. It shows the node's result, so a speck you have removed disappears from it. It is never in an export.
  - **Worked out in the background.** Each removal is worked out when you make it. Until it is ready the photo shows that place as it was, and the node's head says "Finding… (2 of 5)". This work is never saved: not in a preset, an album or a settings file. An export makes its own.
  - **An export never skips a removal.** If a removal can't be made, its row says why (for example "Nothing to copy from here. Mark a smaller area, or check that there is similar texture nearby."), and an export stops with that sentence instead of writing a photo with the mark still in it.
  - **Copy settings carries the removals** to other photos, so sensor dust, which sits at the same place in every frame, can be removed from a whole shoot. Object clicks are not carried, and an automatic source is found again on each photo: check each photo after a paste. A **preset** leaves the removals out.
- The node also works with `ym` (`"kind": "removal"` in a settings file, see `docs/10`), and `ym` and the app write the same files in JPEG, TIFF 16, PNG 16 and DNG. `ym doctor` has a **Fill model** row.

### Fixed

- Exporting a photo with Face Refinement on a large face, together with Film or a little Anamorphic, no longer falls back to the CPU on a Mac. The face is now made once on its own, in pieces, and the rest of the photo is cut as usual, so the export stays inside the graphics memory budget and gives the same pixels as before.
- **Show mask on a node that follows Film nodes**, in a photo whose output has a Face Refinement node on another branch, is now planned with the Film nodes' real reach. Before, the graphics card could refuse that view and the CPU drew it.
- **Faces are found faster on photos under 5,600 px on their long edge** (24 MP and smaller). The picture the faces are found on is now made on several cores at once, leaving one core for the photo you are editing: on four cores of a Linux machine a 24 MP photo took about 32 seconds and now takes about 15. This is the work done for Face Refinement, and before the first removal on a face. The faces found are the same as before.

### Known limits

- Nothing is found by itself: you mark each speck, wire or object. Automatic dust detection is a later task.
- There is no Clone (copying a place exactly, with no tone match). Heal with a dragged source is the nearest thing.
- An object's shadow or reflection is not removed with it. Mark it too, as a second removal or with the same brush stroke.
- A Fill of a large area in busy texture, such as leaves or brick, is soft at 100 %: the content is made at a coarser scale than the photo, and the photo's grain is added on top. Taking fine texture from the photo is a later task.
- One removal can cover at most 8 % of the photo, and all the removals of a node together at most 25 %. Over that, the row says "This area is too big to remove. Mark a smaller part, or remove it in pieces."
- Removals are slower than planned. A heal takes about 3 seconds for a spot on a 61 MP photo, measured on four cores of a Linux machine, where the goal is 0.3 seconds. A Fill takes 4 to 8 seconds for each area, and 16 to 28 seconds for a large area, measured on two cores. The speed on a Mac has not been measured yet.
- The sizes at which Auto changes from Heal to Fill are still starting values: they have not been checked on a set of real photos. The end-to-end interface tests and screenshots for the node are not done either. Both were planned for this release and come in a later one.
- The preview waits while a node thumbnail is being drawn. That wait is short now (see the notes below).
- Agent Grade does not use the node.
- The known limits of 0.2.9 still apply (see its section below).

### Notes for people who tried the betas

- A photo, album, preset or settings file made with 0.2.10-beta.1, beta.2 or beta.3 opens unchanged in 0.2.10: the pipeline version (0.20.0) and the file format are the same as in the betas.
- 0.2.10 is 0.2.10-beta.3 with a new version number and nothing else.
- Since beta.1 (see the beta.2 and beta.3 sections below): a click on an object is found sooner; the place of a removal no longer shows as it was for a moment, or after a pan; a removal that fails no longer stops the others or the viewer; the tools' cursors no longer disappear; spots have a Size slider; a second heal on the same photo is faster; and several heals close together no longer stop the preview.

### Credits

- Fill's content is written by **Big-LaMa** (the "big-lama" generator of LaMa; Copyright 2021 Samsung Research), under the Apache License 2.0: [github.com/advimman/lama](https://github.com/advimman/lama). Yellowmoon bundles the weights converted to safetensors and runs them with its own code. The notice is item 17 of `NOTICE`, which ships in the app, and the model card is `data/models/inpaint/MODEL_CARD.md`.

## [0.2.10-beta.3] - 2026-12-16

A third pre-release (a beta) of 0.2.10 for testing. It fixes the preview that stopped with several heals in 0.2.10-beta.2. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is still 0.20.0: photos come out with the same pixels as in 0.2.10-beta.2.

### Fixed

- **The preview no longer stops with several heals close together.** With three heals near one another in an Object Removal node, drawing the node thumbnail could keep one core busy for minutes, and the photo's preview waited behind it. That work now takes a few hundredths of a second with the same result, and it stops as soon as the thumbnail is no longer needed.

### Known limits

- The preview still waits while a node thumbnail is being drawn. With this fix that wait is short.
- The known limits of 0.2.10-beta.2 still apply (see its section below).

## [0.2.10-beta.2] - 2026-12-16

A second pre-release (a beta) of 0.2.10 for testing. It fixes what was found with the **Object Removal** node in 0.2.10-beta.1. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is still 0.20.0: photos come out with the same pixels as in 0.2.10-beta.1.

### Added

- **A Size slider for spots.** The Tools card has a **Size** slider for the next spot, and the Selected removal card has one for the selected spot. Dragging a spot still sets its size, and the ring now shows that size while you drag.

### Fixed

- **Click object finds its object sooner.** The Object mask and the Object Removal node no longer throw away each other's analysis of the photo, and the analysis starts as soon as the photo has an Object Removal node, so a click no longer waits for it.
- **No more glimpse of the photo before a removal.** Once a removal was ready, the viewer could still show the place as it was for a moment, or after a pan. A picture drawn before a removal was ready is no longer reused once it is.
- **A removal that fails no longer stops the others.** A failure inside a removal, or inside the object analysis, could leave the photo's other removals waiting for good, and the viewer with them. Now only that piece of work ends, and the rest go on.
- **The removal tools' cursors no longer disappear.** A press that was never released (the window lost focus, a right-click, or the button was let go outside the window) could hide the ring until you changed photo. A press now ends in each of those cases, and a crosshair shows whenever the ring isn't drawn. After Esc, the Tools card says "The tool is off. Click a tool to use it again."
- **Heals after the first are faster.** The photo's prepared picture is kept between heals, so a second heal on the same photo does not prepare it again.
- **Faces are found faster on photos under 5,600 px on their long edge** (24 MP and smaller). The picture the faces are found on is now made on several cores at once, leaving one core for the photo you are editing: on four cores of a Linux machine a 24 MP photo took about 32 seconds and now takes about 15. This is the work done before the first removal on a face, and for Face Refinement. The faces found are the same as before.

### Known limits

- A heal on a large photo is still slower than planned: about 3 seconds for a spot on a 61 MP photo, measured on four cores of a Linux machine, where the goal is 0.3 seconds. The speed on a Mac has not been measured yet.
- The viewer stopping for good was reproduced only through a failure inside a removal, which is handled now. If it still happens, please say what you did just before.
- The known limits of 0.2.10-beta.1 still apply (see its section below).

## [0.2.10-beta.1] - 2026-12-13

A first pre-release (a beta) of 0.2.10 for testing. It adds the **Object Removal** node, and it has everything of 0.2.9. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.20.0 (0.2.9 had 0.19.0): a photo without an Object Removal node comes out with the same pixels as in 0.2.9. A settings file, preset or album that has an Object Removal node needs this version: an older build refuses it.

### Added

- **An Object Removal node.** **Add node › Object Removal** takes dust, marks and objects out of the photo and puts in new pixels made from the same photo. The node is added right after Main, so the nodes after it see the cleaned picture.
  - **Three ways to mark what to remove.** **Spot**: click a speck, and drag to set its size. **Brush**: paint over a wire, a hair or a road marking; Alt-drag erases. **Click object**: click a bin or a sign and the Object tool (SAM 2.1, as in the Object mask) finds its outline; Alt-click takes a part away, or draw a box. Each mark is one removal in the **Removals** list, with an eye to turn it off and a delete.
  - **Heal and Fill.** **Heal** copies a nearby patch of the photo and matches its tone to the edges. **Fill** makes new content for a larger area. **Auto**, the default, chooses for each piece of what you marked: thin and small marks heal, larger areas fill. The line under Method says what Auto chose.
  - **The source of a heal.** It shows on the photo as a second outline, joined to the mark by a line. Drag it to choose the place yourself, press **Refresh** to try another place, or **Reset source** to go back to the automatic one.
  - **Skin heals from skin.** A mark on a face heals from the same face's skin, never from the lips, brows, eyes or hair. The node uses the faces that Face Refinement finds; a Face Refinement node does not need to be in the graph.
  - **Grow and Edge.** **Grow** sets how far the fix reaches past what you marked. **Edge** sets how softly it blends into the photo around it.
  - **Show spots.** Shows the photo with its local contrast stretched, so dust and marks stand out; **Threshold** sets how strongly. It shows the node's result, so a speck you have removed disappears from it. It is never in an export.
  - **Worked out in the background.** Each removal is worked out when you make it. Until it is ready the photo shows that place as it was, and the node's head says "Finding… (2 of 5)". This work is never saved: not in a preset, an album or a settings file. An export makes its own.
  - **An export never skips a removal.** If a removal can't be made, its row says why (for example "Nothing to copy from here. Mark a smaller area, or check that there is similar texture nearby."), and an export stops with that sentence instead of writing a photo with the mark still in it.
  - **Copy settings carries the removals** to other photos, so sensor dust, which sits at the same place in every frame, can be removed from a whole shoot. Object clicks are not carried, and an automatic source is found again on each photo: check each photo after a paste. A **preset** leaves the removals out.
- The node also works with `ym` (`"kind": "removal"` in a settings file, see `docs/10`), and `ym` and the app write the same files in JPEG, TIFF 16, PNG 16 and DNG. `ym doctor` has a **Fill model** row.

### Fixed

- Exporting a photo with Face Refinement on a large face, together with Film or a little Anamorphic, no longer falls back to the CPU on a Mac. The face is now made once on its own, in pieces, and the rest of the photo is cut as usual, so the export stays inside the graphics memory budget and gives the same pixels as before.
- **Show mask on a node that follows Film nodes**, in a photo whose output has a Face Refinement node on another branch, is now planned with the Film nodes' real reach. Before, the graphics card could refuse that view and the CPU drew it.

### Known limits

- Nothing is found by itself: you mark each speck, wire or object. Automatic dust detection is a later task.
- There is no Clone (copying a place exactly, with no tone match). Heal with a dragged source is the nearest thing.
- An object's shadow or reflection is not removed with it. Mark it too, as a second removal or with the same brush stroke.
- A Fill of a large area in busy texture, such as leaves or brick, is soft at 100 %: the content is made at a coarser scale than the photo, and the photo's grain is added on top. Taking fine texture from the photo is a later task.
- One removal can cover at most 8 % of the photo, and all the removals of a node together at most 25 %. Over that, the row says "This area is too big to remove. Mark a smaller part, or remove it in pieces."
- A Fill takes several seconds for each area: 4 to 8 seconds, and 16 to 28 seconds for a large area, measured on two cores of a Linux machine. The speed on a Mac has not been measured yet.
- The sizes at which Auto changes from Heal to Fill are starting values. They have not yet been checked on a set of real photos, and the end-to-end interface tests and screenshots for the node are not done yet. Both come before 0.2.10.
- Agent Grade does not use the node.
- The known limits of 0.2.9 still apply (see its section below).

### Credits

- Fill's content is written by **Big-LaMa** (the "big-lama" generator of LaMa; Copyright 2021 Samsung Research), under the Apache License 2.0: [github.com/advimman/lama](https://github.com/advimman/lama). Yellowmoon bundles the weights converted to safetensors and runs them with its own code. The notice is item 17 of `NOTICE`, which ships in the app, and the model card is `data/models/inpaint/MODEL_CARD.md`.

## [0.2.9] - 2026-12-10

The stable release that follows two pre-releases (0.2.9-beta.1 and 0.2.9-beta.2), so the app's updater and Homebrew offer it. If you are updating from 0.2.8, this is everything that is new since then. It adds the **Relight** node. The pipeline version is 0.19.0 (0.2.8 had 0.18.1): a photo without a Relight node comes out with the same pixels as in 0.2.8. A settings file, preset or album that has a Relight node needs this version: an older build refuses it.

### Added

- **A Relight node.** **Add node › Relight** adds one light to your photo, or takes light away, and lights each part of the photo by the way it faces: a face turned toward the light is lit, the far side of a nose is not.
  - **Four kinds of light.** **Directional** comes from a direction (a ball shows it; drag the ball, or use the arrow keys). **Point** comes from a place in the picture. **Spot** is a beam, with its own place, target, angle and soft edge. **Fill** is a soft light from a whole side, like daylight from a window or the sky; **Occlusion** keeps corners and creases darker, and **Radius** says how far it looks.
  - **The light map, made from the photo's surfaces.** The first time you add a light, Yellowmoon works out which way each part of the photo faces and how far away it is, with a small model that comes with the app (MoGe-2 ViT-S normal, MIT licence). The panel says "Finding surfaces…" while it works, and "Can't be made" with **Try again** if it cannot. This is made once for each photo, in the background, and it is never saved: not in a preset, an album or a settings file.
  - **The Light, Colour and Curve tabs grade through the light.** **Exposure** is the strength of the light (a new node starts at +1.0 EV, and a negative value darkens), **Temperature** and **Tint** are its colour, and the Colour and Curve tabs change only the parts the light reaches. The Mask tab limits where it can fall, as on a corrector.
  - **Handles and Pick position.** Drag a Point or a Spot on the photo, or press **Pick position** (or **Pick target** for a Spot) and click where it should be. **Esc** ends a pick. The ring around a Point or a Spot, and the outline of a Spot's beam, are drawn at the distance of the surface under the handle, so they show the true reach and the true beam on a photo with near and far parts.
  - **Show surface map and Show light.** The first shows which way each part of the photo faces; the second shows where the light lands, with Fill's occlusion in. Neither is in an export.
- The node also works with `ym` (`"kind": "relight"` in a settings file, see `docs/10`), and `ym` and the app write the same files.

### Fixed

- **An export no longer falls back to the CPU when a node is used only for its mask.** When a node's picture went nowhere and only its key fed another node's mask, the graphics card refused the export and the CPU made it instead, more slowly. The graphics card now makes it; the picture is the same.
- **Updated the JSON library (`serde_json` 1.0.157) for two security advisories (RUSTSEC-2026-0649, RUSTSEC-2026-0650).** One is about reading a raw JSON value from a map, which Yellowmoon does not do; the other is about a stack overflow on deeply nested input. Nothing changes in how Yellowmoon works.

### Known limits

- No cast shadows and no highlights from shiny surfaces: a light makes a surface brighter or darker by the way it faces, and an object does not shade the ground behind it. Fill's Occlusion darkens corners and creases only.
- The sky is not lit.
- Auto and Reference Grade do not use the Relight node yet.
- The surface is an estimate from one photo. Hair, glasses, glass, mirrors and thin things can be wrong, and the light then follows the mistake.
- Finding the surfaces takes several seconds the first time you add a light to a photo. The speed of the node on a Mac has not been measured yet.
- The known limits of 0.2.8 still apply (see its section below).

### Notes for people who tried the betas

- A photo, album, preset or settings file made with 0.2.9-beta.1 or 0.2.9-beta.2 opens unchanged in 0.2.9: the pipeline version (0.19.0) and the file format are the same as in the betas.

### Credits

- The way each part of a photo faces, and how far away it is, is found by **MoGe-2** (its ViT-S normal checkpoint; Copyright (c) Microsoft Corporation), under the MIT licence: [github.com/microsoft/MoGe](https://github.com/microsoft/MoGe). Its encoder is DINOv2 ViT-S/14 (Meta Platforms, Inc. and affiliates; Apache License 2.0). Yellowmoon bundles the weights converted to safetensors and runs them with its own code. The notice is item 16 of `NOTICE`, which ships in the app, and the model card is `data/models/normal/MODEL_CARD.md`.

## [0.2.9-beta.2] - 2026-12-10

A second pre-release (a beta) of 0.2.9 for testing. It has everything of 0.2.9-beta.1. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.19.0, the same as 0.2.9-beta.1: the light itself is unchanged and no pixel moves.

### Changed

- **The Reach ring and a Spot's beam outline are drawn where the light really is.** On the photo, the ring around a Point or Spot and the outline of a Spot's beam now use the distance of the surface under the handle, not the photo's median distance, so they show the true reach and the true beam on a photo with near and far parts.

### Fixed

- **An export no longer falls back to the CPU when a node is used only for its mask.** When a node's picture went nowhere and only its key fed another node's mask, the graphics card refused the export and the CPU made it instead, more slowly. The graphics card now makes it; the picture is the same.

## [0.2.9-beta.1] - 2026-12-08

A first pre-release (a beta) of 0.2.9 for testing. It adds the **Relight** node, and it has everything of 0.2.8. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.19.0 (0.2.8 had 0.18.1): a photo without a Relight node comes out with the same pixels as in 0.2.8. A settings file, preset or album that has a Relight node needs this version: an older build refuses it.

### Added

- **A Relight node.** **Add node › Relight** adds one light to your photo, or takes light away, and lights each part of the photo by the way it faces: a face turned toward the light is lit, the far side of a nose is not.
  - **Four kinds of light.** **Directional** comes from a direction (a ball shows it; drag the ball, or use the arrow keys). **Point** comes from a place in the picture. **Spot** is a beam, with its own place, target, angle and soft edge. **Fill** is a soft light from a whole side, like daylight from a window or the sky; **Occlusion** keeps corners and creases darker, and **Radius** says how far it looks.
  - **The light map, made from the photo's surfaces.** The first time you add a light, Yellowmoon works out which way each part of the photo faces and how far away it is, with a small model that comes with the app (MoGe-2 ViT-S normal, MIT licence). The panel says "Finding surfaces…" while it works, and "Can't be made" with **Try again** if it cannot. This is made once for each photo, in the background, and it is never saved: not in a preset, an album or a settings file.
  - **The Light, Colour and Curve tabs grade through the light.** **Exposure** is the strength of the light (a new node starts at +1.0 EV, and a negative value darkens), **Temperature** and **Tint** are its colour, and the Colour and Curve tabs change only the parts the light reaches. The Mask tab limits where it can fall, as on a corrector.
  - **Handles and Pick position.** Drag a Point or a Spot on the photo, or press **Pick position** (or **Pick target** for a Spot) and click where it should be. **Esc** ends a pick.
  - **Show surface map and Show light.** The first shows which way each part of the photo faces; the second shows where the light lands, with Fill's occlusion in. Neither is in an export.
- The node also works with `ym` (`"kind": "relight"` in a settings file, see `docs/10`), and `ym` and the app write the same files.

### Known limits

- No cast shadows and no highlights from shiny surfaces: a light makes a surface brighter or darker by the way it faces, and an object does not shade the ground behind it. Fill's Occlusion darkens corners and creases only.
- The sky is not lit.
- Auto and Reference Grade do not use the Relight node yet.
- The surface is an estimate from one photo. Hair, glasses, glass, mirrors and thin things can be wrong, and the light then follows the mistake.
- Finding the surfaces takes several seconds the first time you add a light to a photo. The speed of the node on a Mac has not been measured yet.

### Fixed

- **Updated the JSON library (`serde_json` 1.0.157) for two security advisories (RUSTSEC-2026-0649, RUSTSEC-2026-0650).** One is about reading a raw JSON value from a map, which Yellowmoon does not do; the other is about a stack overflow on deeply nested input. Nothing changes in how Yellowmoon works.

## [0.2.8] - 2026-12-06

A small release after 0.2.7 that makes Object masks made with points alone follow the object more closely. The pipeline version is 0.18.1 (0.2.7 had 0.18.0): a photo with an Object row of two points or more and no box comes out a little differently; every other photo comes out with the same pixels as in 0.2.7, and settings files, presets and albums are read and written as in 0.2.7.

### Changed

- **Object masks made with points alone follow the object more closely.** An Object row with two points or more and no box now takes the steadiest of the four masks the model proposes, in place of the one it scores highest. On 278 hand-outlined objects prompted with 7 points, the mask matches the outline better on average (IoU 84.24 against 83.58). An Object row with a box, alone or with points, and one with a single point give the same mask as in 0.2.7.

### Known limits

- People and Subject masks need a Mac (Apple's Vision framework). On another computer Reference Grade's program is asked to use Object masks instead.
- The known limits of 0.2.7 still apply (see its section below).

## [0.2.7] - 2026-12-05

A small release after 0.2.6 that fixes how Reference Grade gets its masks. The pipeline version is unchanged (0.18.0), so a photo comes out with the same pixels as in 0.2.6, and settings files, presets and albums are the same as in 0.2.6.

### Fixed

- **Reference Grade's pictures now wait for the masks they need.** Before, the first picture of a People, Subject or Object row was shown with an empty mask, so the grade saw no person and fell back to coarse Object rows. The pictures now wait until those masks are made. A re-grade of a photo with a child now uses a People row, and the mask is cleaner.
- **The next round says which mask rows selected nothing.** If a row finds nothing in the photo, for example no person for a People row, the program is told so in the next round and can change that row.
- **One Object row holds an element's box and points.** The instructions now ask the program to put the box and the points of one element in the same Object row, not in two rows. If no person is found, it uses one Object row for each person.

### Known limits

- People and Subject masks need a Mac (Apple's Vision framework). On another computer the program is asked to use Object masks instead.
- The known limits of 0.2.6 still apply (see its section below).

## [0.2.6] - 2026-12-05

A small release after 0.2.5 that changes how Reference Grade chooses its masks. The pipeline version is unchanged (0.18.0), so a photo comes out with the same pixels as in 0.2.5, and settings files, presets and albums are the same as in 0.2.5.

### Changed

- **Reference Grade selects people with People and Subject masks first.** When a grade needs a mask for a person, the main subject or an object, Claude Code or Antigravity is now asked to use the masks Yellowmoon finds itself: one People mask for everyone in the photo, a Subject mask for a main subject that is not only people, and Object masks for other things. These follow hair, beards and small children far more closely than painted strokes. Linear and Radial masks are kept for gradients over large areas, such as the sky.
- **A Brush mask is the last choice.** The program may still paint a Brush mask, but only for a part the other masks cannot select after their own settings were tried, such as a patch of light or a reflection, and never for a whole person, subject or object that they can select. Brush masks you painted yourself are left as they are.

### Known limits

- People and Subject masks need a Mac (Apple's Vision framework). On another computer the program is asked to use Object masks instead.
- The change has not yet been checked with a real grade on a Mac.
- The known limits of 0.2.5 still apply (see its section below).

## [0.2.5] - 2026-12-04

The stable release that follows five pre-releases (0.2.5-beta.1 to 0.2.5-beta.5), so the app's updater and Homebrew offer it. If you are updating from 0.2.4, this is everything that is new since then. It adds **Reference Grade**, built by Claude Code or Antigravity, nodes that hold nodes and notes on nodes, **`ym grade`**, and a fix for 12-bit uncompressed ARW files. The pipeline version is 0.18.0 (0.2.4 had 0.16.0). A photo comes out with the same pixels as in 0.2.4, with one exception: a 12-bit uncompressed ARW file, which 0.2.4 rendered blown out and magenta, now renders correctly. A settings file, preset or album that has a Reference Grade node needs this version: an older build refuses it.

### Added

- **Reference Grade, built by Claude Code or Antigravity.** **Add node › Reference Grade** matches your photo to a picture you like. You choose the reference picture (**Image file…** or one of your photos in the filmstrip), press **Grade**, and the program you already use (Claude Code or Antigravity) builds the grade over a structure pass and up to six rounds. Each round looks at your photo and the reference, and adjusts the nodes. The panel shows the rounds as they happen.
  - **Grade** starts a grade and **Cancel** (or Esc) stops it; your photo keeps the best round so far. A grade may take up to 30 minutes, and a single request to the program has 5. **Grade again** carries on from the current nodes, and **Start over** begins from nothing. The **Rounds** tab lists every round with a small picture and a line on what changed, and **Use this round** goes back to one. The **Nodes** tab lists what was made.
  - The first time you grade with a program, Yellowmoon says what will be sent to it (the reference picture, small copies of your photo as it is graded, pictures of its masks and measurements, up to seven times per grade) and asks you to agree. You agree once for each program. The program makes its own connection with your own sign-in; Yellowmoon itself makes none.
  - **Strength** (0 to 100 %) scales the whole grade without grading again.
  - The reference picture is shown whole, whatever its shape, and keeps its size before, during and after a grade.
- **The node holds ordinary nodes.** Open it (double-click, or Enter on a selected node) to see and change what was made: every node inside works like one in your photo, and the tools (histogram, chroma and the rest) work inside it too. Every node can carry a short **note** (up to 240 characters) that shows nothing in the picture; the grade leaves a note on each node to say why it is there. **More › Ungroup nodes** turns the node into ordinary nodes in your photo, without changing the picture by a bit. The node is saved in presets and albums whole.
- **`ym grade`.** `ym grade <photo> --reference <picture>` runs a grade from the command line with the same core as the app, and writes the settings (`--out-settings`) or a report (`--json`). It prints a line for each round, and Ctrl-C stops it and keeps the best round so far. See `docs/10`.

### Changed

- **Plain error sentences.** A grade that stops says why in one plain sentence, for example "Stopped after 30 minutes", and keeps the last good round. An error from Antigravity is shown as a sentence, not as the raw data it printed.

### Fixed

- **12-bit uncompressed ARW files are no longer blown out and magenta.** Some bodies write 12-bit samples into an uncompressed file (the A9, A7S II and A99 II, in continuous Hi or with the electronic shutter). The samples are written on the 14-bit scale, but the decoder read the black and white levels on the 12-bit scale, so every sample came out about four times too bright and the highlights clipped to magenta. The levels are now read on the samples' own scale. 14-bit uncompressed, compressed (cRAW), lossless and packed 12-bit files are unchanged.
- **A library is updated** (`cookie` 0.18.3, which the app's window library pulls in) for a security advisory against 0.18.2. Nothing changes in how the app works.

### Known limits

- Grading needs Claude Code or Antigravity installed on this computer and signed in. Without one, Add node › Reference Grade is off and says where to choose one (Preferences › Auto grading).
- Yellowmoon itself makes no connection. The program you choose does, under your own account and its own terms, and it can be slow or refuse a request.
- Two grades of the same photo and reference come out different. The rounds depend on what the program answers, so the result differs between runs; a finished grade is saved exactly as it is, and it renders the same every time.
- A grade matches the look of the whole picture. A vignette, or a look that differs between the two halves of the frame, may not be copied.
- Reference Grade has not been checked on a Mac yet, and the graphics card path of the nodes inside it has not run on a Mac GPU.
- The known limits of 0.2.4 still apply (see its section below).

### Notes for people who tried the betas

- 0.2.5-beta.2 had an earlier, numeric Reference Grade, which is gone. A photo, album, preset or settings file made with it still opens: that node is taken out, the photo renders as if it were bypassed, and the app (or `ym`, as a warning) says "This photo had a Reference Grade from a test version. It was removed; add Reference Grade to grade it again."

### Credits

- The sky, plants, water and other parts of a picture that a grade measures are found by **EoMT**, the Encoder-only Mask Transformer (its small panoptic checkpoint; Copyright (c) 2025 Mobile Perception Systems Lab at TU/e), under the MIT licence: [github.com/tue-mps/eomt](https://github.com/tue-mps/eomt). Yellowmoon bundles its weights converted to safetensors and runs them with its own code. The notice is item 15 of `NOTICE`, which ships in the app, and the model card is `data/models/eomt/MODEL_CARD.md`.

## [0.2.5-beta.5] - 2026-12-04

A fifth pre-release (a beta) of 0.2.5 for testing. It has everything in 0.2.5-beta.4 and fixes how the Reference Grade panel shows the reference picture. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is unchanged (0.18.0), so no pixels change.

### Fixed

- The reference picture on the Grade tab is shown whole, whatever its shape. Before, its lower part was cut off, most of all while grading, when the picture also got smaller. It now keeps its size before, during and after a grade, so a screenshot can show the reference and the result together.

### Known limits

- The known limits of 0.2.5-beta.3 still apply (see its section below).

## [0.2.5-beta.4] - 2026-12-04

A fourth pre-release (a beta) of 0.2.5 for testing. It has everything in 0.2.5-beta.3 and changes how long a Reference Grade may take. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is unchanged (0.18.0), so no pixels change.

### Changed

- A Reference Grade may now take up to **30 minutes** (it was 20). A single request to Claude Code or Antigravity still has 5 minutes, and a grade is still the structure pass and up to six rounds.

### Fixed

- When the time runs out during a round, the grade now stops with "Stopped after 30 minutes" and keeps the last good round. Before, Antigravity's own time limit could fire first and the panel showed its error instead.
- An error from Antigravity is shown as one plain sentence, not as the raw data it printed.

### Known limits

- The known limits of 0.2.5-beta.3 still apply (see its section below).

## [0.2.5-beta.3] - 2026-12-04

A third pre-release (a beta) of 0.2.5 for testing. It replaces the Reference Grade of 0.2.5-beta.2 with a new one that your own coding program builds for you, and it has everything else of 0.2.5-beta.2. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.18.0 (0.2.5-beta.2 had 0.17.0): a photo without a Reference Grade node comes out with the same pixels as in 0.2.5-beta.2.

### Added

- **Reference Grade, built by Claude Code or Antigravity.** **Add node › Reference Grade** matches your photo to a picture you like. You choose the reference picture, press **Grade**, and the program you already use (Claude Code or Antigravity) builds the grade over a few rounds. Each round looks at your photo and the reference, and adjusts the nodes. The panel shows the rounds as they happen.
  - **Grade** starts a grade and **Cancel** (or Esc) stops it; your photo keeps the best round so far. **Grade again** carries on from the current nodes, and **Start over** begins from nothing. The **Rounds** tab lists every round with a small picture and a line on what changed, and **Use this round** goes back to one. The **Nodes** tab lists what was made.
  - The first time you grade with a program, Yellowmoon says what will be sent to it (the reference picture, small copies of your photo as it is graded, pictures of its masks and measurements, up to seven times per grade) and asks you to agree. You agree once for each program. The program makes its own connection with your own sign-in; Yellowmoon itself makes none.
  - **Strength** (0 to 100 %) scales the whole grade without grading again.
- **The node holds ordinary nodes.** Open it (double-click, or Enter on a selected node) to see and change what was made: every node inside works like one in your photo, and the tools (histogram, chroma and the rest) work inside it too. Every node can carry a short **note** (up to 240 characters) that shows nothing in the picture; the grade leaves a note on each node to say why it is there. **More › Ungroup nodes** turns the node into ordinary nodes in your photo, without changing the picture by a bit. The node is saved in presets and albums whole.
- **`ym grade`.** `ym grade <photo> --reference <picture>` runs a grade from the command line with the same core as the app, and writes the settings (`--out-settings`) or a report (`--json`). It prints a line for each round, and Ctrl-C stops it and keeps the best round so far. See `docs/10`.

### Removed

- The numeric **Reference Grade** of 0.2.5-beta.2: the node with a fit, two hue curves and a grade for each of seven parts of the photo, its **Reference**, **Hue** and **Elements** tabs, and `ym render --reference` (with `--reference-strength`, `--no-skin-protection` and `--reference-node`). The new Reference Grade above replaces it. The segmenter that finds the sky, the foliage and the rest stays.
- A photo, album, preset or settings file made with the old Reference Grade still opens: the node is taken out, the photo renders as if it were bypassed, and the app (or `ym`, as a warning) says "This photo had a Reference Grade from a test version. It was removed; add Reference Grade to grade it again."

### Known limits

- Grading needs Claude Code or Antigravity installed on this computer and signed in. Without one, Add node › Reference Grade is off and says where to choose one (Preferences › Auto grading).
- Yellowmoon itself makes no connection. The program you choose does, under your own account and its own terms, and it can be slow or refuse a request.
- Two grades of the same photo and reference come out different. The rounds depend on what the program answers, so the result differs between runs; a finished grade is saved exactly as it is, and it renders the same every time.
- A grade matches the look of the whole picture. A vignette, or a look that differs between the two halves of the frame, may not be copied.
- Reference Grade has not been checked on a Mac yet, and the graphics card path of the nodes inside it has not run on a Mac GPU.
- The known limits of 0.2.4 still apply (see its section below).

## [0.2.5-beta.2] - 2026-11-28

A second pre-release (a beta) of 0.2.5 for testing. It adds the **Reference Grade** node, and it has everything of 0.2.5-beta.1. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.17.0 (0.2.5-beta.1 had 0.16.1): a photo without a Reference Grade node comes out with the same pixels as in 0.2.5-beta.1. A settings file, preset or album that has a Reference Grade node needs this version: an older build refuses it.

### Added

- **Reference Grade.** **Add node › Reference Grade** gives your photo the look of a picture you like. On the node's **Reference** tab, choose a picture file (JPEG, PNG or TIFF, 8 or 16 bits) or one of your photos from the filmstrip, as it looks with its own settings, then press **Fit**. The fit shows its progress, stops with Cancel or Esc, and is one step to undo. **Strength** (0 to 100 %) scales the result without fitting again.
  - The fit sets the node's **Light**, **Colour** and **Curve** tabs, two hue curves on the **Hue** tab (hue against hue and saturation against hue) and a grade for each of seven parts of the photo on the **Elements** tab: sky, vegetation, water, ground, built surfaces, skin and the subject. A scene model finds those parts once per photo, in memory only; the eye on each Elements card shows that part's mask on the photo, and a part the photo does not have says "Not found in this photo."
  - **Skin protection** (on for a new node) keeps skin close to its own colour: skin under coloured light stays as it was shot. White surfaces also stay close to their own colour; a reference whose own whites are creamy may warm them a little.
  - Every tab can be changed by hand after a fit. The line under Fit says what the last fit did and when something has changed since.
  - The reference is held for the session and never saved. HEIC and raw files are refused with a plain sentence, and a picture with black bars has them taken off.
  - `ym render --reference <file>` fits the same way and writes the same bytes as the app (`--reference-strength`, `--no-skin-protection`, `--reference-node`; `docs/10`).

### Known limits

- Reference Grade has not been checked on a Mac yet: how long a fit takes there, the node on the graphics card, the file dialog and the panel in a window. On a Linux machine with 4 cores a fit takes about 10 seconds.
- The node copies the look of the whole picture and of the seven parts. A vignette, a graded sky gradient or a look that differs between the two halves of the frame is not copied.
- Film, Blur and Face Refinement nodes are not run during a fit; the card says so when one comes after the node.
- The known limits of 0.2.4 still apply (see its section below).

### Credits

- The parts of the photo are found by **EoMT**, the Encoder-only Mask Transformer (its small panoptic checkpoint; Copyright (c) 2025 Mobile Perception Systems Lab at TU/e), under the MIT licence: [github.com/tue-mps/eomt](https://github.com/tue-mps/eomt). Yellowmoon bundles its weights converted to safetensors and runs them with its own code; skin comes from MediaPipe's Selfie Multiclass network, credited in 0.2.4. The notice is item 15 of `NOTICE`, which ships in the app, and the model card is `data/models/eomt/MODEL_CARD.md`.

## [0.2.5-beta.1] - 2026-11-27

A first pre-release (a beta) of 0.2.5 for testing. It fixes 12-bit uncompressed ARW files, which 0.2.4 rendered blown out and magenta. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.16.1 (0.2.4 had 0.16.0), because the pixels of those files change; every other photo comes out with the same pixels as in 0.2.4, and settings files, presets and albums are read and written as in 0.2.4.

### Fixed

- **12-bit uncompressed ARW files are no longer blown out and magenta.** Some bodies write 12-bit samples into an uncompressed file (the A9, A7S II and A99 II, in continuous Hi or with the electronic shutter). The samples are written on the 14-bit scale, but the decoder read the black and white levels on the 12-bit scale, so every sample came out about four times too bright and the highlights clipped to magenta. The levels are now read on the samples' own scale. 14-bit uncompressed, compressed (cRAW), lossless and packed 12-bit files are unchanged.

- **A library is updated** (`cookie` 0.18.3, which the app's window library pulls in) for a security advisory against 0.18.2. Nothing changes in how the app works.

### Known limits

- The known limits of 0.2.4 still apply (see its section below).

## [0.2.4] - 2026-11-22

The stable release that follows six pre-releases (0.2.4-beta.1 to 0.2.4-beta.6), so the app's updater offers it. If you are updating from 0.2.3, this is everything that is new since then. It adds **Face Refinement**, **Colour Uniform** and **Blur** nodes, **presets and albums** and **Mask Intersect**. The pipeline version is 0.16.0 (0.2.3 had 0.11.0), and **most photos look slightly different**, because the constants of the raw processing were re-derived (under Changed); a photo from a Sony NEX-5N or NEX-7, or one with bright lights and Anamorphic above 0, can change more. A settings file, preset or album that uses a new node or option needs this version: an older build refuses it.

### Added

- **Face Refinement.** **Add node › Face Refinement** retouches each face the node finds (faces at least 200 px across and turned towards the camera) and leaves the rest of the photo as it is.
  - Its **Face** tab has **Blemish**, **Dark circles**, **Even skin** and **Texture**, then **Skin grading** (Contrast, Shadow desaturation, Shine removal) and **Teeth** (Whitening, Desaturation and Gamma, all at 0 for a new node). Each face can have its own settings, or all faces share one set.
  - **Show skin areas** tints where the tools work. **Protect** keeps moles, freckles and scars as they are: paint over them, or erase with ⌥ held.
  - Whitening holds back on gums, so a smile does not turn grey. With no face found the node changes nothing. Its Mask tab is a corrector's.
  - It gives the same bytes in the app and in `ym`.
- **Colour Uniform.** **Add node › Colour Uniform**, then click a colour on the photo: the node pulls the colours its mask lets through toward it, and hue, saturation and lightness each have their own amount. A dress that is one hue in the light and another in the shade, or skin with a green cast on one side, comes together. The first pick adds a Colour range mask on the colour you picked, so the change stays near it. Greys are left alone.
  - The node has the same **Light**, **Colour** and **Curve** tabs as a corrector, next to Compress and Mask, so a photo can be graded in the same node, under the same mask. **Reset this node** resets the grade too.
- **Blur.** **Add node › Blur** blurs the photo, or only the part its masks let through. Pick **Soft**, **Lens** (crisp discs, round or with 5 to 9 blades, and **Highlights** to make bright lights count for more), **Motion** (along a line, at an angle) or **Zoom** (stronger the farther from a centre you pick). Sizes are a share of the photo's size, so what you see is what you export. **Respect mask edges** is on for a new node, so a blurred background has no glow around the subject. With a Depth mask, or a Subject mask inverted, the node blurs the background.
- **Masks can intersect.** A switch on the Masks card, **Add** or **Intersect**, sits under the card's title. Add is how masks have always worked. Intersect keeps only where every mask overlaps: two shapes give just the part they share. It works on every node that has masks.
- **The Masks card header has an eye and an Invert icon.** The eye, "Show the mask of all rows", shows every mask of the node together on the photo; it is the same as Show mask (key M). Invert is a small icon, as on each mask's own row.
- **Presets.** A preset is a saved recipe: a name and some of a photo's settings. Choosing it on another photo sets those settings and nothing else, and Auto stays Auto. The **Presets** card is the last card of the Look tab, with tiles that show your photo with each preset on it, and Looks › **Save Preset…** (⌥⌘S) saves one. Presets stack, can be renamed, exported, imported by dropping a `.ympreset` file on the window, and applied to the picked photos or all of them.
- **Albums.** **File › Save** (⌘S) writes the filmstrip to a `.ymalbum` file: the photos in order, which are picked, each photo's settings and the answers of Claude Code, Antigravity or Apple Intelligence where a photo used them. **File › Open Files…** or a drop on the window opens it. The photos themselves are not in the file, and nothing else is kept: no list of albums, no autosave.
- **Presets and albums in `ym`.** `ym presets` lists, saves, imports, exports and removes presets; `ym render --preset` applies one; `ym render` and `ym info` take an album. A settings file can hold `face_refinement`, `color_uniform` and `blur` nodes and the Intersect switch. The app and `ym` give the same bytes.

### Changed

- **The raw constants were re-derived.** The constants of the demosaic's chroma step, its shadow steps and the output sharpening kernel had been taken over from research. They are now fitted or derived on public test images and synthetic scenes, each with its derivation in `docs/29`. On the 64 pictures of the test set, 58 change and 6 stay bit for bit; the typical pixel moves by a median of ΔE00 0.09, and the largest change is ΔE00 21.1, on the edge of a saturated colour patch.
- **The Look tab is Automatic, Look and Presets.** The Tone card is gone: Temperature is in Colour › White balance, Contrast in Light › Exposure and Saturation in Colour › Colour balance. They are the same settings as before. ⌥⌘S saves a preset; ⇧⌘S is File › Save As… and ⌘S File › Save.
- **A new Colour range mask starts narrower.** It starts at Width 23 instead of 39, so it selects one colour rather than most of the photo. Masks already in a photo keep their width.
- **TIFF exports are ZIP by default.** On a 24 MP photo the 16-bit file is 108 MB instead of 134 MB for about the same time. A stored choice of LZW stays LZW, and `--compression lzw` still works.
- **An export's XMP says which values were Auto**, so New Preset from Exported Photo keeps Auto as Auto. Exports from an older version have no such property.
- **The Sony NEX-5N and NEX-7 get their lens corrections.** Their vignetting, colour-fringe and distortion tables were in a part of the file that was not read. Photos from these bodies render differently.
- **Plainer messages for files and folders.** A damaged file says whether it is empty, incomplete or damaged and what to do. A folder that cannot be read is named instead of reading as "No ARW files". A file on a slow or hung drive says so.
- **Opening a folder shows its progress**, "Reading 120 of 2000 files…", with Cancel. The Start list, the filmstrip and the export queue draw only the rows in view, so a folder of 2000 photos scrolls as one of 500 does.
- **Exports stop when the destination cannot take them.** A full disk, a read-only folder or a folder that is gone stops the export at the first photo with a sentence that names the folder. A warning shows before an export when the free space is short.
- **Less memory on a small Mac.** The app counts its caches and lets them go before it refuses work, unloads the Object and Depth models after five minutes unused, and says once when macOS reports that memory is short.
- **Easier with the keyboard and a screen reader.** Preferences has **Single-key shortcuts** (on by default; turn it off if you use speech input or a screen reader). A **Photo** menu and Looks › **Apply Look 1 to 9** give every key a menu item. The Photos screen says what a shortcut did, a zoomed photo takes the arrow keys to pan, and an Object mask takes points from the keyboard. The app follows macOS's Reduce Transparency, Reduce Motion and Increase Contrast.
- **The import dialog says "Import LUTs and look files…"**, in the menu, the Look tab, the wizard and the dialog's title.

### Fixed

- **An Object mask works on a Film node.** Clicking the photo to select an object failed with "That mask is not an Object mask" on a Film node (it worked on Main and on correctors). It now works on every node that has masks.
- **Show mask on a Film node showed the photo instead of the mask.** It now shows the node's mask.
- **Anamorphic: a light the frame cuts was stretched into a pillar.** A defocused light at the edge or corner of the picture is now stretched into an oval, as the others are.
- **Anamorphic: a bright light that is not round was smeared into a rounded rectangle.** A tube light, two lights that overlap or a light a subject cuts is now kept as the photo has it.
- **A look file whose numbers break a colour is refused.** It used to be accepted and then produce a broken colour.
- **A large photo could be drawn on the processor when a smaller cut fitted the graphics card.** The check on the size of each piece was not exact for a view cut into many pieces. It is now exact. Pictures are unchanged.
- **Two libraries were updated for security advisories** (the one that reads look archives, and one that reads web addresses). Look imports were not affected, and nothing changes in how they work.

### Known limits

- On a Mac whose graphics card cannot run the Blur node, Lens, Motion and Zoom render on the processor instead, and slowly at large sizes: a large Lens, Motion or Zoom on a full-size photo can take minutes, where Soft takes seconds. On the graphics card the node is estimated at a few milliseconds a megapixel for a small blur and tens of milliseconds for the largest Lens, but its speed has not been measured on a Mac yet. (`docs/33` sections 9 and 11, items 65 and 75 to 80, have the numbers.)
- A Zoom blur makes a tiny bright light (a few pixels wide) streak wider and dimmer than an exact streak would; smooth edges and large areas are right. A sharper streak may come later.
- Opening an album does not show "This file has changed since the album was saved." for a photo whose file differs from the one the album saw; its settings still apply. (`ym render --json` and `ym info` do say it.)
- Face Refinement finds the teeth even when all three teeth controls are 0, so a photo with faces takes a little longer than the sliders suggest.
- Very yellow teeth can look greyish with Whitening at 100; lower Whitening a little.
- The gum guard goes by colour, not by place: a tooth much redder than the rest of that face's teeth (a strong reddish reflection from the lips, say) is held back like gum, and the teeth mask itself still includes the strip of gum. A photo with no teeth or gums in the mask is not affected.
- The Mac-only parts of this release are built but not yet checked on hardware: the Colour Uniform Light, Colour and Curve tabs on Metal, Mask Intersect on Metal, Colour Uniform and Blur on Metal (speed and the pick handles in the app), VoiceOver, the edited dot, the file dialog's filter for photos and albums together, the teeth sliders and the filmstrip on a real Mac, Intel Macs and 8 GB machines.

### Credits

- Faces are found and measured by three networks that Google publishes in **MediaPipe**: BlazeFace (full range), Face Mesh V2 and Selfie Multiclass (Copyright 2021 The MediaPipe Authors, Google LLC), under the Apache License 2.0: [github.com/google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe). Yellowmoon bundles Google's weights converted to safetensors and runs them with its own code; they are not trained or changed further. The notice is item 14 of `NOTICE`, which ships in the app, and the model card is `data/models/mediapipe/MODEL_CARD.md`. The teeth are found by **SAM 2.1** (Meta, Apache-2.0), credited with the Object masks in 0.2.0.

## [0.2.4-beta.6] - 2026-11-22

A sixth pre-release (a beta) for testing. It adds **Light, Colour and Curve to the Colour Uniform node** and an **eye on the Masks card**. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.16.0 (beta 5 had 0.15.0), and photos look the same unless a Colour Uniform node uses the new tabs. A settings file, preset or album that uses them needs this version: an older build refuses it, with the message quoted under Changed.

### Added

- **The Colour Uniform node has Light, Colour and Curve tabs.** They are the same tabs a corrector has, and they act on the node's result, so a photo can be graded in the same node, under the same mask. The tabs are Compress, Light, Colour, Curve and Mask; Reset this node also resets the grade. `ym --settings` takes the new fields (`docs/10`).

### Changed

- **Pipeline version 0.16.0.** No photo, preset or album that exists changes by a bit: the trim and grade of a Colour Uniform node are written into a settings file, a preset or an album only when they differ from their defaults. A version older than this one reading such a file says "A Colour Uniform node has no field called “grade”." (an album or a preset: "This album was made by a newer version of Yellowmoon. Update to open it."), and a file that does not use them reads in every version.
- **On a Colour Uniform node the Mask tab is now ⌘5.** The node has five tabs (Compress, Light, Colour, Curve, Mask) and ⌘1 to ⌘5 select them in that order; Mask was ⌘2. Other nodes keep their shortcuts.
- **The colour warp's Pick colour, the histogram and the curve on a Colour Uniform node read the picture after its pull** (and after its own trim and grade before that stage), as they do for a corrector; the target's Pick colour still reads the node's input.
- **The Masks card header has icons for Invert and Show mask.** Invert no longer has a word: it is the same small icon as each mask's own Invert, and its tooltip says "Invert all masks". Next to it is a new eye, "Show the mask of all rows", which shows every mask of the node together on the photo. It is the toolbar's Show mask (key M), so the two stay in step, and it turns off a single mask's eye.

### Fixed

- **Updated the `url` library for a security advisory (RUSTSEC-2026-0592).**

### Known limits

- On a Mac whose graphics card cannot run the Blur node, Lens, Motion and Zoom render on the processor instead, and slowly at large sizes: a large Lens, Motion or Zoom on a full-size photo can take minutes, where Soft takes seconds. On the graphics card the node is estimated at a few milliseconds a megapixel for a small blur and tens of milliseconds for the largest Lens, but its speed has not been measured on a Mac yet. (`docs/33` sections 9 and 11, items 65 and 75 to 80, have the numbers.)
- A Zoom blur makes a tiny bright light (a few pixels wide) streak wider and dimmer than an exact streak would; smooth edges and large areas are right. A sharper streak may come later.
- Opening an album does not show "This file has changed since the album was saved." for a photo whose file differs from the one the album saw; its settings still apply. (`ym render --json` and `ym info` do say it.)
- Face Refinement finds the teeth even when all three teeth controls are 0, so a photo with faces takes a little longer than the sliders suggest.
- Very yellow teeth can look greyish with Whitening at 100; lower Whitening a little.
- The gum guard goes by colour, not by place: a tooth much redder than the rest of that face's teeth (a strong reddish reflection from the lips, say) is held back like gum, and the teeth mask itself still includes the strip of gum. A photo with no teeth or gums in the mask is not affected.
- The Mac-only parts of this release are built but not yet checked on hardware: the Colour Uniform Light, Colour and Curve tabs on Metal, Mask Intersect on Metal, Colour Uniform and Blur on Metal (speed and the pick handles in the app), VoiceOver, the edited dot, the file dialog's filter for photos and albums together, the teeth sliders and the filmstrip on a real Mac, Intel Macs and 8 GB machines.

## [0.2.4-beta.5] - 2026-11-21

A fifth pre-release (a beta) for testing. It adds **Mask Intersect** and fixes the Object mask on every node and Colour Uniform's Pick colour. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.15.0 (beta 4 had 0.14.0), and photos look the same unless a node uses Intersect. A settings file, preset or album that uses Intersect needs this version: an older build refuses it.

### Added

- **Masks can intersect.** A new switch on the Masks card, **Add** or **Intersect**, sits under the card's title. Add is how masks have always worked and is the default. Intersect keeps only where every mask overlaps: two shapes give just the part they share, a Subtract row still cuts a mask out, a row at Opacity 0 leaves the others as they are, and an Object row with no point empties the mask. It is one switch for the whole node, on every node that has masks (the correctors, Film, Face Refinement, Colour Uniform and Blur), and Reset puts it back to Add. Show mask and the node thumbnails show the result.

### Changed

- **Pipeline version 0.15.0.** No photo, preset or album that exists changes by a bit: the switch is written into a settings file, a preset or an album only when a node uses Intersect. A version older than this one reading such a file says "The settings can't be read: unknown field `combine`, expected `invert` or `items`" (an album or a preset says it was made by a newer version of Yellowmoon); everything else still opens in older versions.
- **A new Colour range mask starts narrower, so it selects one colour rather than most of the photo.** Add mask › Colour range now starts at Width 23 (0.02) instead of 39 (0.05), the same as the first pick of a Colour Uniform node. Masks already in a photo, preset or album keep their width.

### Fixed

- **An Object mask works on every node that has masks.** Clicking the photo to select an object failed with "That mask is not an Object mask. Select an Object mask and try again." when the Object mask was on a Film, Face Refinement, Colour Uniform or Blur node (it worked on Main and on correctors). The core looked for the row only in Main and the correctors. It now looks in any node that has masks, and the page does the same for the point count, the Depth, Background and Brush rows, Subject and People finding, and the Link key menu. Saved settings and pictures are unchanged.
- **Pick colour on a Colour Uniform node turns off after each pick.** After a click on the photo sets the target, the Pick colour button now shows unpressed, every time and not only after the first pick. Press it again for another pick; Esc still ends a pick that is on. The Pick colour of the Colour warp and of a Colour range work as before.
- **The Colour range that the first pick adds is no longer so wide.** It was as wide as a new Colour range was (Width 39), so on public sample photos the first result acted on nearly the whole picture (more than 80 % of the frame on 11 of 19 picks). It is now Width 23, which selects 41 % of the frame (median) and never more than 80 %, and on a plain scene only the picked colour's own area. Skin lit unevenly can leave a part of the face out; widen the row with Width then. A very grey pick, such as a ploughed field or a white wall, still selects a lot, because grey is most of a photo: narrow the row, or add another mask. A photo that already has such a row keeps it. Saved pictures are unchanged.
- **A view cut into many pieces for a small graphics memory limit could fall back to the processor when a smaller cut fitted.** The check on the size of each piece was not exact for a view cut into more than 16 pieces, so one piece could be too big for the card and that frame was made on the processor. It is now exact. Pictures are unchanged.

### Known limits

- On a Mac whose graphics card cannot run the Blur node, Lens, Motion and Zoom render on the processor instead, and slowly at large sizes: a large Lens, Motion or Zoom on a full-size photo can take minutes, where Soft takes seconds. On the graphics card the node is estimated at a few milliseconds a megapixel for a small blur and tens of milliseconds for the largest Lens, but its speed has not been measured on a Mac yet. (`docs/33` sections 9 and 11, items 65 and 75 to 80, have the numbers.)
- A Zoom blur makes a tiny bright light (a few pixels wide) streak wider and dimmer than an exact streak would; smooth edges and large areas are right. A sharper streak may come later.
- Opening an album does not show "This file has changed since the album was saved." for a photo whose file differs from the one the album saw; its settings still apply. (`ym render --json` and `ym info` do say it.)
- Face Refinement finds the teeth even when all three teeth controls are 0, so a photo with faces takes a little longer than the sliders suggest.
- Very yellow teeth can look greyish with Whitening at 100; lower Whitening a little.
- The gum guard goes by colour, not by place: a tooth much redder than the rest of that face's teeth (a strong reddish reflection from the lips, say) is held back like gum, and the teeth mask itself still includes the strip of gum. A photo with no teeth or gums in the mask is not affected.
- The Mac-only parts of this release are built but not yet checked on hardware: Mask Intersect on Metal, Colour Uniform and Blur on Metal (speed and the pick handles in the app), VoiceOver, the edited dot, the file dialog's filter for photos and albums together, the teeth sliders and the filmstrip on a real Mac, Intel Macs and 8 GB machines.

## [0.2.4-beta.4] - 2026-11-20

A fourth pre-release (a beta) for testing. It fixes **Pick colour** on a new Colour Uniform node and **Show mask** on a Film-like node with a linked key, and adds two safeguards for removing a node. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is unchanged at 0.14.0, so pictures are the same as in beta 3.

### Fixed

- **Show mask on a node whose mask depends on another node no longer breaks the preview on a graphics card.** With a Film, Face Refinement or Blur node that takes its key from an earlier node, Show mask on it made every frame fail with "the plan runs node 2, which the chain has no parameters for". The picture of a node that only gives its key is not needed in that view, so it is no longer asked for. (Found by the graph test on a Mac with seed 296. A plain delete of a Colour Uniform node was checked on the graphics card too, with and without its mask view left on, and it renders and updates correctly; the stuck preview after a delete is not explained by this.)
- **Pick colour on a Colour Uniform node shows when it is on.** After adding the node, the Pick colour button looked off although picking was on, so the first click turned it off. Any pressed button inside a tooltip now keeps its pressed look; Pick colour was the only one affected.
- **Removing a node also clears a mask display of it.** A view of a deleted node's mask is now ended with the node, in the page before the patch is sent and in the app when the patch lands, so that the viewport never keeps a mask view for a node the photo does not have. This is a safeguard: the stuck preview after removing a node was not reproduced off the Mac (the sequence leaves the preview working on the processor and on a software graphics card), so it is not known to be the cause.
- **Removing a node while a slider is still being dragged is no longer refused.** A slider drag that was still waiting for a node is dropped when the same send deletes the node, where the core would have refused the whole delete. Also a safeguard, for the same reason.

### Known limits

- On a Mac whose graphics card cannot run the Blur node, Lens, Motion and Zoom render on the processor instead, and slowly at large sizes: a large Lens, Motion or Zoom on a full-size photo can take minutes, where Soft takes seconds. On the graphics card the node is estimated at a few milliseconds a megapixel for a small blur and tens of milliseconds for the largest Lens, but its speed has not been measured on a Mac yet. (`docs/33` sections 9 and 11, items 65 and 75 to 80, have the numbers.)
- A Zoom blur makes a tiny bright light (a few pixels wide) streak wider and dimmer than an exact streak would; smooth edges and large areas are right. A sharper streak may come later.
- Opening an album does not show "This file has changed since the album was saved." for a photo whose file differs from the one the album saw; its settings still apply. (`ym render --json` and `ym info` do say it.)
- Face Refinement finds the teeth even when all three teeth controls are 0, so a photo with faces takes a little longer than the sliders suggest.
- Very yellow teeth can look greyish with Whitening at 100; lower Whitening a little.
- The gum guard goes by colour, not by place: a tooth much redder than the rest of that face's teeth (a strong reddish reflection from the lips, say) is held back like gum, and the teeth mask itself still includes the strip of gum. A photo with no teeth or gums in the mask is not affected.
- The Mac-only parts of this release are built but not yet checked on hardware: Colour Uniform and Blur on Metal (speed and the pick handles in the app), VoiceOver, the edited dot, the file dialog's filter for photos and albums together, the teeth sliders and the filmstrip on a real Mac, Intel Macs and 8 GB machines.

## [0.2.4-beta.3] - 2026-11-20

A third pre-release (a beta) for testing. It adds two nodes, **Colour Uniform** and **Blur**, and re-derives the constants of the raw processing. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.14.0 (beta 2 had 0.12.2), and most photos look slightly different because of the new constants. A settings file, preset or album that uses a Colour Uniform or Blur node needs this version: an older build refuses it.

### Added

- **Colour Uniform.** A new node that makes colours more alike. **Add node › Colour Uniform**, then click a colour on the photo: the node pulls the colours its mask lets through toward it, and hue, saturation and lightness each have their own amount, from 0 to 100 %. A dress that is one hue in the light and another in the shade, or skin with a green cast on one side, comes together. The first pick sets Hue and Saturation to 50 % and adds a Colour range mask on the colour you picked, so the change stays near it; you can widen the mask, add others or delete it in the Mask tab. You can also drag or type the target's Hue, Saturation and Lightness. Greys are left alone. A node with no target, or with every amount at 0, changes nothing. It works in `ym` too: a settings file can hold `"kind": "color_uniform"`.
- **Blur.** A new node that blurs the photo, or only the part its masks let through. **Add node › Blur**, then pick one of four types: **Soft** (a smooth blur), **Lens** (the blur of an out-of-focus lens: lights become crisp discs, round or with 5 to 9 blades, and **Highlights** makes bright lights count for more), **Motion** (along a line, at the angle you choose) and **Zoom** (stronger the farther from a centre, which you pick by clicking the photo or dragging the handle on it). Sizes are a share of the photo's size, so what you see on screen is what you export. **Respect mask edges** is on for a new node: the colours of what is outside the mask are not blurred in, so a blurred background has no glow around the subject; turn it off for the plain blur-then-blend of a corrector, where a glow is what you want. With a **Depth** mask, or a Subject mask inverted, the node blurs the background. It takes masks and links like any corrector, travels in presets and albums, and a settings file for `ym` can hold it (`"kind": "blur"`).
- **Pipeline version 0.14.0.** The two new nodes change no picture that does not use them; the slight change in most photos comes from the re-derived constants below. The version is written into exports, `ym --version`, `ym doctor` and `ym info`. An older Yellowmoon refuses a photo or album that holds a Colour Uniform or Blur node.

### Changed

- **Demosaic and output sharpening constants re-derived.** The constants of the demosaic's chroma step, its shadow steps and the output sharpening kernel were taken over from research. They are now fitted or derived by the project on public test images and our own synthetic scenes, and each has its derivation in `docs/29`. Pictures change slightly: on the 64 pictures of the test set, 58 change and 6 stay bit for bit; the typical pixel moves by a median of ΔE00 0.09 (0.03 to 0.27 per picture), and the largest change is ΔE00 21.1, on the edge of a saturated colour patch (14.7 on the 61 older pictures). The two values of the demosaic's chroma step moved every one of those pictures; the output sharpening and the colour-fringe path changed none of them. The constants take the pipeline version from 0.13.0 (Colour Uniform) to 0.13.1, and the Blur node then to 0.14.0.
- The raw-algorithm constants have recorded derivations and two classes of test vectors.

### Fixed

- **Show mask on a Film, Face Refinement or Colour Uniform node showed the photo instead of the mask.** Only a corrector's mask could be shown; for the other nodes the view stayed on the photo. Show mask now shows the node's mask on every node that has one.

### Known limits

- On a Mac whose graphics card cannot run the Blur node, Lens, Motion and Zoom render on the processor instead, and slowly at large sizes: a large Lens, Motion or Zoom on a full-size photo can take minutes, where Soft takes seconds. On the graphics card the node is estimated at a few milliseconds a megapixel for a small blur and tens of milliseconds for the largest Lens, but its speed has not been measured on a Mac yet. (`docs/33` sections 9 and 11, items 65 and 75 to 80, have the numbers.)
- A Zoom blur makes a tiny bright light (a few pixels wide) streak wider and dimmer than an exact streak would; smooth edges and large areas are right. A sharper streak may come later.
- Opening an album does not show "This file has changed since the album was saved." for a photo whose file differs from the one the album saw; its settings still apply. (`ym render --json` and `ym info` do say it.)
- Face Refinement finds the teeth even when all three teeth controls are 0, so a photo with faces takes a little longer than the sliders suggest.
- Very yellow teeth can look greyish with Whitening at 100; lower Whitening a little.
- The gum guard goes by colour, not by place: a tooth much redder than the rest of that face's teeth (a strong reddish reflection from the lips, say) is held back like gum, and the teeth mask itself still includes the strip of gum. A photo with no teeth or gums in the mask is not affected.
- The Mac-only parts of this release are built but not yet checked on hardware: Colour Uniform and Blur on Metal (speed and the pick handles in the app), VoiceOver, the edited dot, the file dialog's filter for photos and albums together, the teeth sliders and the filmstrip on a real Mac, Intel Macs and 8 GB machines.

## [0.2.4-beta.2] - 2026-11-17

A second pre-release (a beta) for testing. It fixes problems found in beta 1 (Save Preset on a photo with Face Refinement, exporting after opening an album, the filmstrip after a removal and after Export, and gums turning grey under Teeth whitening) and adds two teeth controls, **Desaturation** and **Gamma**. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.12.2 (was 0.12.1), because the gum guard changes teeth pixels whenever a teeth control is above 0; a photo with no Face Refinement node, or with all three teeth controls at 0, comes out with the same pixels as in beta 1. A settings file or preset that uses Desaturation or Gamma needs this version: an older build refuses the new fields.

### Added

- **Teeth: Desaturation and Gamma.** The **Teeth** card of Face Refinement has two more sliders under **Whitening**, both at 0 for a new node and set for each face like the others (**Same for all faces** and **Copy to other faces** cover them). **Desaturation** (0 to 100) takes the colour cast out of the teeth without making them brighter: at 100 they are neutral grey-white. **Gamma** (-100 to 100) brightens the teeth's midtones above 0 and darkens them below 0, and the brightest tooth stays as it is. At 0 both leave the picture as it was, so existing photos come out the same. A settings file that uses `teeth_desaturation` or `teeth_gamma` needs Yellowmoon 0.2.4-beta.2 or later.

### Fixed

- **Teeth whitening no longer greys the gums.** In a smile the teeth mask can take in the strip of pink gum above the teeth, and Whitening turned it grey-white. The teeth adjustment (Whitening, Desaturation and Gamma) now holds back on pixels much pinker than that face's own teeth: from 1.15 times the red-to-green ratio of the teeth it starts to ease off, and from 1.45 times it leaves the pixel alone. Teeth themselves are whitened as before. In a test portrait at Whitening 100, the gum kept nearly twice as much of its pink as before. The pipeline version is 0.12.2, because teeth pixels change whenever a teeth control is above 0.

- **Save Preset could fail on a photo with a Face Refinement node, with "This file isn't a Yellowmoon preset."** Saving a preset with the Nodes group ticked left the Face Refinement nodes out but kept the links to them, so the preset could not be made, and the error said the file was not a preset when no file had been written. Face Refinement nodes are now saved with the other nodes, without the strokes painted on one photo (Protect strokes, Brush strokes and Object clicks), like the other nodes. A preset is also checked before it is written: if it could not be read back, nothing is written and the message says so, so a saved preset is never listed as damaged. A preset that cannot be made now has its own message.

- **Removing a photo no longer scrolls the filmstrip back to the start.** The strip stays where it was and the next photo (the previous one at the end) is selected.

- **The filmstrip no longer looks empty after coming back from Export.** Going to Export and back to Photos could leave the strip blank, with its scroll bar but no photos, because the strip was built again and kept drawing for the place it had been. The strip now stays the same strip: it keeps its place, its photos and the photo on screen. The thumbnails also no longer stand a cell apart after the trip: each one sits in a box of exactly its own size, and the strip measures its cells again whenever their size changes.

- **Exporting after opening an album no longer stays at 0 %.** With Apple Auto (or another Auto provider) on, an export waited for every photo to have the provider's answer. A photo of an album that has no stored answer (the provider failed on it, or it was saved without one) is never asked, so the export waited for an answer nobody would produce. Such a photo now counts as ready: it keeps its stored answer if it has one, and otherwise the grade Default Auto gives, which is the picture on screen. Opening an album still asks no provider, and Re-run still asks and the export then waits for the new answer. Such a photo no longer says Apple Intelligence is looking at it: the Automatic card shows no provider line for it, and the Start screen does not count it as waiting.

- **The library that reads look archives is updated** (`zip` 9.0.5) for a security advisory published on 17 November 2026 (RUSTSEC-2026-0548). The advisory is about a way of unpacking archives that Yellowmoon does not use, so look imports were not affected; nothing changes in how they work.

### Known limits

- Opening an album does not show "This file has changed since the album was saved." for a photo whose file differs from the one the album saw; its settings still apply. (`ym render --json` and `ym info` do say it.)
- Face Refinement finds the teeth even when all three teeth controls are 0, so a photo with faces takes a little longer than the sliders suggest.
- Very yellow teeth can look greyish with Whitening at 100; lower Whitening a little.
- The gum guard goes by colour, not by place: a tooth much redder than the rest of that face's teeth (a strong reddish reflection from the lips, say) is held back like gum, and the teeth mask itself still includes the strip of gum. A photo with no teeth or gums in the mask is not affected.
- The Mac-only parts of this release (VoiceOver, the edited dot, the file dialog's filter for photos and albums together, the new teeth sliders and the filmstrip after a removal on a real Mac, Intel Macs and 8 GB machines) are built but not yet checked on hardware.

## [0.2.4-beta.1] - 2026-11-17

A pre-release (a beta) for testing: **Face Refinement**, a node that retouches the faces in a photo, and **presets and albums**, so a way of working can be saved and a strip of photos can be picked up again later. It is offered on GitHub Releases only, and the app's updater does not offer it. The pipeline version is 0.12.1 (was 0.11.0), because Face Refinement is a new kind of node, which an older build cannot open, and because the anamorphic fixes below and the lens tables of two cameras change pixels. A photo with no Face Refinement node comes out with the same pixels as in 0.2.3, unless it is from a Sony NEX-5N or NEX-7, or has Anamorphic above 0 and bright lights of the kinds the fixes name. The files differ in bytes in two ways that leave the pixels alone: TIFF exports are ZIP by default, and every export's XMP has one more property.

### Added

- **Face Refinement.** **Add node** offers **Face Refinement**: "Refines each face: skin, under-eyes and teeth." The node finds the faces in the photo by itself (faces at least 200 px across and turned towards the camera; the first time takes a few seconds, and the photo stays as it is until then) and works on each one. Its **Face** tab has five cards, and its **Mask** tab is a corrector's:
  - **Faces** shows each face found as a round picture ("3 found"). **Same for all faces** gives every face one set of controls; turn it off to set each face on its own, and click a face to choose it.
  - **Face 1** (the card is named after the chosen face) has **Blemish** (30 for a new node), **Dark circles** (30, the area under the eyes), **Even skin** (25) and **Texture** (0, from -100 to 100, under Even skin). The eye button, **Show skin areas**, tints where the tools work on the photo: skin, under the eyes, even skin and grading, and teeth, with a key under the sliders.
  - **Skin grading** has **Contrast**, **Shadow desaturation** and **Shine removal**, all at 0 for a new node.
  - **Teeth** has **Whitening** (0), and **Copy to other faces** when the faces have their own settings. The teeth are found with SAM 2.1, steered by the face's outline, so a brighter or greyer photo gives the same teeth.
  - **Protect** keeps what you want as it is: **Paint** over moles, freckles and scars and **Erase** (hold ⌥ to erase while you paint), with **Size** and **Clear**.
  - With no face found the card says "No faces found in this photo." and the node changes nothing. The Before view does not look for faces.
  - Face Refinement runs on the graphics card, in the app and in `ym`, and gives the same bytes in both. A settings file takes `{ "kind": "face_refinement" }` nodes (`docs/10-cli.md`; `docs/27-skin-retouch.md` has the rest).
- **Presets.** A preset is a saved recipe: a name and some of a photo's settings. Choosing it on another photo sets those settings and nothing else, and **Auto stays Auto**: a preset never gives a photo another photo's exposure or white balance, and never holds a crop, an orientation, a picked white, Object clicks or Brush strokes. The **Presets** card is the last card of the Look tab:
  - **Apply to** (This photo, Picked or All) and tiles that show your photo with each preset on it; six show at first, and **Show all 14** (or **Show fewer**) opens the rest. A ring marks a preset the photo already has. Presets stack: each one sets only its own groups, and the later one wins where two share a group.
  - **Save…** (or **Save preset…** when there is none yet, or Looks › **Save Preset…** ⌥⌘S) asks for a name and ticks the groups the photo changed from its defaults: Look, Lens, Light, Colour, Detail, Curve, RAW and Nodes. A name that exists asks "Replace Warm evening?".
  - Right-click a tile for **Apply to Picked Photos**, **Update from This Photo**, **Rename…**, **Export…**, **Show in Finder** and **Delete** (to the Trash).
  - A preset is a `.ympreset` file in a `presets` folder beside the looks. Drop one on the window, or use Looks › **Import Presets…**, to add it, and **Export…** to give one away. A preset that names a look you have not imported applies everything else and says which look is missing. Nothing ships in the card: there are no starter presets.
  - The Looks menu also has **Apply Preset** (a submenu of your presets, with a tick on the ones the photo has), **New Preset from Exported Photo…** (reads the settings out of a JPEG, TIFF, PNG or DNG that this version exported and opens the Save dialog) and **Show Presets Folder**.
- **Albums.** **File › Save** (⌘S) writes the filmstrip to a `.ymalbum` file you name: the photos in order, which are picked, the one you were on, each photo's whole settings (Auto stays Auto) and the answers of Claude Code, Antigravity or Apple Intelligence where a photo used them. **File › Save As…** (⇧⌘S) writes it to a new file. **File › Open Files…** (⌘O) opens an album, and so does dropping one on the window; open it on its own, not with photos.
  - While an album is open the folder cell shows its name, and "EDITED" and the dot in the close button show when it has changes you have not saved. Closing, quitting or opening something else then asks "Save changes to the album Lisbon?" with Save, Don't Save and Cancel.
  - The photos themselves are not in the file. A photo is found where the album is (the path from the album's folder), then at the path it had. One that is in neither place shows CAN'T OPEN with "Not found:" and its path; its settings stay in the album, so saving again keeps them.
  - Nothing else is kept: no list of albums, no recent albums, no autosave and no undo history. An album is written only when you choose Save.
- **Presets and albums in `ym`.** `ym presets` has `list`, `save`, `import`, `export` and `remove`; `ym render --preset <name or file>` applies a preset (repeat it to stack them), after `--settings` and before the other flags; `ym render` and `ym info` take an album and treat its photos in order. The app and `ym` give the same bytes for the same preset or album. `docs/10-cli.md` has the rows.

### Changed

- **The Look tab is Automatic, Look and Presets.** The Tone card is gone. Temperature is in Colour › White balance, Contrast in Light › Exposure and Saturation in Colour › Colour balance; they are the same settings as before. The Automatic card's Contrast and Saturation rows now open the Light and Colour tabs.
- **⌥⌘S saves a preset.** ⇧⌘S is now File › Save As… and ⌘S File › Save.
- **TIFF exports are ZIP by default.** `ym render --compression` and the Export panel start at ZIP instead of LZW: on a 24 MP photo the 16-bit file is 108 MB instead of 134 MB for about the same time. A stored preference of LZW stays LZW; `--compression lzw` still works.
- **An export's XMP says which values were Auto.** The new `ym:AutoFields` property lets New Preset from Exported Photo keep Auto as Auto. An export made by an older Yellowmoon has no such property: its numbers stay fixed, and the Save dialog says so.
- **The Sony NEX-5N and NEX-7 get their lens corrections.** Their vignetting, colour-fringe and distortion tables sit in a part of the file that was not read; they are now, the three corrections switch on for these two bodies, and `ym info` lists the tables. Photos from these bodies render differently.
- **Plainer messages for files and folders.** A damaged file says whether it is empty, incomplete or damaged and what to do; a folder that cannot be read is named instead of reading as "No ARW files"; a file that goes away or changes while it is open says so; a file on a slow or hung drive says "This file didn't answer. Check the drive or the network connection, then open it again."
- **Opening a folder shows its progress.** "Reading 120 of 2000 files…" with **Cancel**. The Start list, the filmstrip and the export queue draw only the rows in view, so a folder of 2000 photos scrolls as one of 500 does.
- **Exports stop when the destination cannot take them.** A full disk, a read-only folder or a folder that is gone stops the export at the first photo with a sentence that names the folder, instead of failing every photo in turn. A warning shows before an export when the free space is under 1.35 times what it needs. Temporary files older than a day are cleared.
- **Less memory on a small Mac.** The memory the app counts now includes the caches it keeps, and it lets them go before it refuses work. The Object and Depth models are unloaded after five minutes unused. When macOS says memory is short, the app frees what the other photos hold and shows "Your Mac is short of memory, so Yellowmoon paused background work. Close other apps to speed it up again." once. The graphics card's share of memory follows what Metal reports for the Mac.
- **Easier with the keyboard and a screen reader.** Preferences has **Single-key shortcuts** (on by default; turn it off if you use speech input or a screen reader, and every action stays in the menu bar); a **Photo** menu and **Looks › Apply Look 1 to 9** give every key an item; the Photos screen says what a shortcut did ("Look: Film warm.", "Picked. 4 picked."); a zoomed photo takes the arrow keys to pan (⇧ for larger steps), Home to recentre and I to read the centre pixel; an Object mask takes points from the keyboard (Return adds one, Backspace removes the last). The app follows macOS's Reduce Transparency, Reduce Motion and Increase Contrast. The camera line, menus, dialogs and the focus ring read over any photo.
- **The import dialog says "Import LUTs and look files…"**, in the menu, the Look tab, the wizard and the dialog's title.

### Fixed

- **Anamorphic: a light the frame cuts was stretched into a pillar.** A defocused light at the edge or corner of the picture was not taken for a light, so Anamorphic smeared it into a tall shape with straight sides. It is now read as part of a round light and stretched into an oval as the others are.
- **Anamorphic: a bright light that is not round was smeared into a rounded rectangle.** A tube light, two lights that overlap or a light a subject cuts is now kept as the photo has it, not stretched. Splitting overlapping lights into separate ones is not done, so these lights are not stretched at all.
- **A look file whose numbers break a colour is refused.** A look with a luma curve that lifts red and a very large red power was accepted and then produced a broken colour; it is now refused when it is read.

### Known limits

- Opening an album does not show "This file has changed since the album was saved." for a photo whose file differs from the one the album saw; its settings still apply. (`ym render --json` and `ym info` do say it.)
- Face Refinement finds the teeth even when Whitening is 0, so a photo with faces takes a little longer than the sliders suggest.
- Very yellow teeth can look greyish with Whitening at 100.
- The Mac-only parts of this release (VoiceOver, the edited dot, the file dialog's filter for photos and albums together, Intel Macs and 8 GB machines) are built but not yet checked on hardware.

### Credits

- Faces are found and measured by three networks that Google publishes in **MediaPipe**: BlazeFace (full range), Face Mesh V2 and Selfie Multiclass (Copyright 2021 The MediaPipe Authors, Google LLC), under the Apache License 2.0: [github.com/google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe). Yellowmoon bundles Google's weights converted to safetensors and runs them with its own code; they are not trained or changed further. The notice is item 14 of `NOTICE`, which ships in the app, and the model card is `data/models/mediapipe/MODEL_CARD.md`. The teeth are found by **SAM 2.1** (Meta, Apache-2.0), credited with the Object masks in 0.2.0.

## [0.2.3] - 2026-11-10

The mixers: nodes that join the pictures a graph has split. **Add node** offers **Parallel**, **Layer** and **Splitter and combiner**, in place of the three items that said "Later". The pipeline version is 0.11.0 (was 0.10.0), because an older build cannot open a graph with a mixer. A photo with no mixer comes out byte for byte as in 0.2.2.

### Added

- **Parallel.** "Grade branches side by side." It adds the change each of its inputs makes to the picture they started from, so a Skin corrector and a Sky corrector, each with its own mask, both apply to Main's picture. Where two changes overlap, they add. The node has no controls of its own, and its **Inputs** tab says where each input comes from and which picture they start from.
- **Layer.** "Blend one branch over another." Input 1 is at the bottom and a higher number sits on top. Each input shows where the mask of the node that feeds it is on, times the Layer's **Opacity**. **Mode** is Normal, Add, Subtract, Multiply, Lighten, Darken or Difference, worked out in linear light. The **Blend** tab has Mode and Opacity and the list of inputs; drag a row to change which input sits on top.
- **Splitter and combiner.** "Split a picture, then join it again." The Splitter sends the red, green and blue of a picture to three outputs, each a grey picture of one channel, and the Combiner joins three pictures into one, a channel from each. One Add node item makes the pair with a corrector on each channel (Red, Green and Blue) between them. The ports are tinted, with R, G and B beside them.
- **Add node beside the selected node.** Parallel and Layer add a corrector beside the selected node, as Resolve does: the selected node and the new corrector both feed the mixer, which feeds what the selected node fed. A mixer takes up to eight inputs; drop a link on the "+" port under the last one to add the next.
- **Mixers in the panels.** The histogram, the scatter and Pick colour at a mixer, a Splitter or a Combiner read the picture after the node. A Splitter has no picture of its own, so they read the picture that goes into it.
- **Mixers in `ym`.** A settings file takes `parallel`, `layer` (with `mode` and `opacity`), `splitter` and `combiner` nodes, with numbered ports `picture.1` to `picture.8` on a mixer and `red`, `green` and `blue` on a Splitter and a Combiner. The app and `ym` give the same bytes. Settings with a mixer need this version or later. `docs/10-cli.md` has two examples and `docs/25-mixers.md` the rules.

## [0.2.2] - 2026-11-09

The Depth mask: a mask that selects by distance from the camera, from a depth map a small model makes from the photo on your Mac. The app is about 50 MB larger, because the model is bundled. The pipeline version stays 0.10.0, and a photo with no Depth row comes out byte for byte as in 0.2.1.

### Added

- **The Depth mask.** **Add mask** now offers **Depth**, after Background. It is a gradient straight from the depth map: the nearest part of the photo is fully selected, the farthest not at all, and everything in between is graded. The sky counts as the farthest. The map is made once per photo, in the background, by Depth Anything V2-Small (bundled, run on your Mac's processor); until it is ready the row selects nothing, and the photo never waits for it. The Depth card has:
  - **Pick depth**, on for a new row: click the photo and the mask fades out just past the depth you clicked. Everything nearer stays fully selected.
  - **Focus plane**: the same at the camera's focus point, on files that record one.
  - **Show depth**: the depth map in grey, white for near.
  - A line that says where the mask fades out ("Fades out at 35 % of the depth") and **Reset**, which puts it back at the farthest point. The row reads "Whole depth" or "To 35 %".
  - **Try again**, when a map could not be made.
  - Refine edges, Feather, Grow and Opacity, as on the other masks found from the photo.
- **Depth in `ym`.** A Depth row goes in a settings file as `{ "kind": "depth", "far": 0.35 }` (`far` from 0.02 to 1, where 1 is the whole depth). `ym` makes the map when it exports, so the same file gives the same mask in the app and in `ym`. `ym doctor`'s **Masks** line lists Depth when the model is there. Settings with a Depth row need 0.2.2 or later. `docs/10-cli.md` has the form.

### Changed

- **About's trademark line** now names every film and paper maker and mark the stock picker shows.

## [0.2.1] - 2026-11-06

The Film node: a node that makes a photo look as if it had been shot on a colour film, printed on paper and scanned. Panning and zooming are much faster, and every layout of nodes now renders on the graphics card. The pipeline version is 0.10.0 (was 0.9.0), because an older build cannot open a graph with a Film node. A photo with no Film node comes out byte for byte as in 0.2.0.

### Added

- **The Film node.** **Add node** now offers **Film**: "Models a colour negative, a print and a scan." It takes the picture through a film stock, an enlarger, a paper and a scan, from the makers' published data, and hands LogC4 back, so the nodes after it, the masks and the DNG work as they do for a corrector. A new Film node is Portra 400 on its matching paper. Its panel has the tabs **Film**, **Print**, **Halation**, **Grain** and **Mask**:
  - **Film** picks the stock from tiles that show your photo in each one (20 stocks in three groups: colour negative, cine negative and slide), with Exposure and Strength. The line under the field gives the kind and ISO.
  - **Print** picks the paper (Matching paper, or one of six), with Print exposure and the enlarger's Lights, Yellow and Magenta, and Cyan under More. A slide is scanned as it is, so its Print tab says "Slide film is scanned as it is. There is no print."
  - **Halation** and **Grain** each have an Amount and a Size, where 100 % is the stock's own. The grain is the same on every render of the same photo and settings.
  - **Mask** is a corrector's: masks, links, Bypass, Reset, rename, copy and paste work the same way. Reset puts the stock back to Portra 400 and every number to its start, and keeps the grain's seed.
  - The Output's Look tab says "The look acts after the Film node. Choose Neutral to see the print as scanned." while a Film node is on. The Film node runs on the graphics card, in the app and in `ym`, exports included.
- **`ym film list`.** It lists the stocks and papers a Film node of a `--settings` file can name, with ids, kinds, ISO numbers and matching papers (`--json` too). A Film node goes in a settings file as `{ "kind": "film", "film": { "stock": "kodak_portra_400" } }`. `ym doctor` has a **Film** line with the number of profiles and the data version, and an export's XMP says which data made the picture (`ym:FilmData`). `docs/10-cli.md` has the form.
- **Already-rendered pictures when you pan and zoom.** At a zoom up to 150 % the app renders the whole photo once, at that zoom, when your settings hold still, and keeps it on the graphics card. A pan then shows that picture at once. When you zoom, you see a draft of the nearest picture right away, and the exact one replaces it when it is ready. While you move a slider, the part you can see is drawn first and the rest follows. Exports and thumbnails go first, before this work.

### Changed

- **Every layout of nodes renders on the graphics card.** Masks before a Film node, a Film node after a mask, branches and links in any order no longer send the photo or the export to the processor. The processor is used only when the graphics card reports an error, or when a piece of the view cannot fit it.
- **Zoomed views with a Film node and masks are far faster.** A view is now cut to what the graphics card can hold, not to a small fixed size, so a zoomed view that took seconds is drawn in one piece.
- **Pans snap to whole screen pixels, and the 8-bit dither stays with the image.** While you pan, the photo moves by whole pixels, and the dither's pattern moves with the picture and not with the screen. A pan can differ by at most one code from before. Exports are not affected.
- **The app reopens a lost graphics device.** If macOS takes the device away, the next request opens a new one and the picture returns to the graphics card. If the device is lost three times within a minute, the processor keeps the rest of the session.
- **"Rendering on the CPU" shows for every frame the processor draws,** not only the first.

### Fixed

- **The stock picker could not be read over a bright photo.** It opens over the photo, where the glass had nothing to blur; it is now dense enough to read.
- **The graphics device was lost on a Mac with very large views or many nodes.** Metal allows only so many unfinished command lists, and a view with a long list of passes went past it. Passes are now sent in groups, and a large view is cut into pieces small enough for Metal's watchdog.
- **Masks before a Film node sent the view to the processor.** A Brush, Object, Subject or Background mask on a node before a Film node made every frame and export slow, with no note. They now stay on the graphics card.
- **A zoomed view with raster masks fell back to the processor** when the graphics card could have drawn it in pieces. It now draws it in pieces.
- **The Before view no longer makes masks or Film pictures it does not show.**

### Credits

- The Film node's film and paper profiles are by **Andrea Volpato**, from [spektrafilm](https://github.com/andreavolpato/spektrafilm), under CC BY-SA 4.0 ([creativecommons.org/licenses/by-sa/4.0](https://creativecommons.org/licenses/by-sa/4.0/)). Yellowmoon ships the 28 profiles unmodified as data files and uses none of spektrafilm's code: the engine, the spectral upsampling table and the grain are our own. The profiles were made by the author from the makers' published data sheets; the original data belong to their holders. The notice is item 11 of `NOTICE`, which ships in the app; item 12 covers the CIE colour tables the engine reads.
- Modelled on published data. Not affiliated with Kodak or Fujifilm. Kodak, Portra, Ektar, Vision3, Ektachrome, Kodachrome, Fujifilm and Velvia are trademarks of their owners; the names say only which published data a profile models.

## [0.2.0] - 2026-11-04

Nodes and masks: a node view for grading part of a photo, with masks that are drawn, found from a range of colour or brightness, or found by a model. The pipeline version is 0.9.0 (was 0.8.2). Photos with a curve and a look other than Neutral come out a little differently; every other photo comes out as before. **`--json` is no longer part of `ym`, and settings files of Yellowmoon 0.1 are refused.**

### Added

- **The node view.** The **Nodes** button in the header (or N, or View › Nodes) turns the photo into a graph of nodes. The photo stays on top, with the graph under it and the tool panel on the right, which now edits the node you select. A photo's **Input** reads the raw and sets its light, white balance, noise reduction, sharpening, lens and crop; **corrector** nodes grade (Light, Colour, Curve), each with its own masks; the **Output** holds the look and the display rendering. The links are drawn by hand: drag from a node's output to another node's input, pick up an end to move it, and Delete removes the selected link. Add up to 64 correctors, rename, bypass, reorder and delete them; every change is one undo step. Each node's card shows the photo as it is after that node. The simple view stays the default and works as before; when a photo has nodes the simple view cannot show, it says so and offers **Open nodes**.
- **Masks in every corrector.** A node's **Mask** tab lists its masks, which add up or take away and can be inverted as a whole, each with a switch that turns it on and off, a mode, an opacity, and an eye that shows that one mask on the photo. The kinds are **Linear** and **Radial** (with handles on the photo), **Colour range** and **Brightness range** (pick the colour or the tone on the photo), **Brush** (paint and erase on the photo, with Grow, Feather and Refine edges), **Background** (what is out of focus, from the blur map the Lens tab already makes), **Object** (click the object, or draw a box; found by SAM 2.1 small, which is bundled with the app and runs on your Mac's processor, taking about 2 to 5 seconds a photo and then a fraction of a second a click), and **Subject** and **People** (found by Apple's Vision framework, on Macs that support them: the menu leaves them out elsewhere, and a settings file that holds one fails with a sentence that says what to do). Nothing leaves the computer. The same file and settings give the same mask in the app and in `ym`.
- **Show mask.** A toggle in the node view's toolbar (key M) shows the selected node's mask over the photo, or on its own in grey; the View card chooses **Overlay** or **Mask only**.
- **Pick white in the Colour tab.** Pick white has moved from the header into Colour › White balance (key W still starts it) and belongs to the Input. Pick colour for Colour warp is unchanged.
- **`ym` takes the new settings.** `--settings` reads a graph of nodes, masks and links; each settings flag sets a field of the Input, Main or the Output as before. `ym doctor` has a **Masks** line with the kinds this computer can make and why it cannot make the others, and a photo that needs a mask this computer cannot make fails with `error.kind` `mask` (exit 1) and goes unwritten. `docs/10-cli.md` has the form, with examples.

### Changed

- **The curve comes before the look.** The tone curve now acts on the picture before the look is applied, and the look is the Output's. A photo with a curve and a look other than Neutral comes out a little differently (the curve now acts on the picture the look sees); a photo with no curve, or the Neutral look, is byte for byte what it was. The looks of ARRI's Rec.709 sets already ran the curve first. The pipeline version is 0.9.0.
- **`--json` is no longer part of `ym`.** `ym render --json` and `ym info --json` are hidden: they are out of the help and the documentation, and Yellowmoon's own tools and tests keep using them. They may come back later. A photo's settings are in the `ym:Settings` of an export's XMP, and they read back with `--settings`. The flags of `ym render` are unchanged. (`ym doctor --json`, `ym looks list --json` and `ym lenses list --json` stay.)
- **Settings files of Yellowmoon 0.1 are refused.** A `--settings` file in the flat form of 0.1 (`{ "look": …, "contrast": … }`) stops `ym` with exit 2 and the sentence "This settings file is in the old form of Yellowmoon 0.1. Settings are now a graph of nodes: `ym render --help` shows the new form." Settings were never saved in 0.1 (the only copy is the XMP of an exported file), so the app has nothing to carry over.
- **Before, Crop and Nodes have icons.** The three buttons in the header show an icon before their name; in a window narrower than 1360 points they show the icon alone, with the name in their tooltip.
- **The first frame of a view no longer waits for the graphics card's programs.** The app prepares them in the background as soon as it opens, so the first time you show a mask, zoom in or change a view, the frame is as quick as the next one.
- **"Rendering on the CPU" shows whenever the processor makes the picture.** The note on the photo now also appears when the graphics card could not make a view and the processor took over, from the first such frame.
- **A JPEG's XMP that is too long is left out with a note.** A graph with a lot of brush work can pin more settings than a JPEG's XMP packet holds (65,502 bytes); the export then says "The settings of this photo are too long for a JPEG's XMP, so they are not recorded." in `notes`. TIFF, PNG and DNG have no such limit.

### Credits

- Object masks are found by **SAM 2.1** (the small size), Segment Anything Model 2 by Meta (Copyright (c) Meta Platforms, Inc. and affiliates), under the Apache License 2.0: [github.com/facebookresearch/sam2](https://github.com/facebookresearch/sam2). Yellowmoon bundles Meta's checkpoint converted to f16 safetensors and cut down to the image path, and runs it with its own code; the weights are not trained or changed further. The notice is item 10 of `NOTICE`, which ships in the app, and the model card is `data/models/sam2/MODEL_CARD.md`. The node graph is drawn with [xyflow](https://github.com/xyflow/xyflow) (MIT; its notice is in `THIRD-PARTY.md`, which a release generates).

## [0.1.17] - 2026-11-01

Saturation for each Colour warp pin; Pick colour turns off when you leave the Colour tab; the Lens tab's Edges follows the aperture and no longer turns bright detail into white blobs (pipeline 0.8.2, was 0.8.1).

### Added

- **A Saturation slider for each pin in Colour warp.** A pin now has a Saturation slider after Exposure, from −100 %, which turns the colours it reaches grey, to +100 %, which puts them twice as far from grey; 0 % changes nothing. It follows the pin's Range, Shadows and Highlights like the rest of the pin, never touches greys, and two pins on one colour share the effect rather than add it up. A locked pin has no Saturation. Photos and copied settings made before this open as they were, and a picture whose pins have Saturation at 0 comes out exactly as before (the pipeline version stays 0.8.2). In a `ym render --settings` file a pin takes `saturation` from −1 to 1 (`docs/02`, `docs/11`).

### Changed

- **Pick colour turns off when you switch to another tab.** Pick colour now ends as soon as the Colour tab is no longer the one you see, whether you click another tab or press ⌘1 to ⌘7, and also when you open Export, change photo or leave the photos. The photo takes clicks as usual straight away, and Colour shows Pick colour off when you come back. Pick white is unchanged.

- **Edges follows the aperture and no longer turns bright detail into white blobs.** A photo full of small bright things, such as a cherry tree in bloom, came out of the Lens tab with its blossoms turned into flat white blobs: every small clipped patch was treated as a lone light and given a glow of its own, and in a crowd those glows filled the gaps. Now only a light that stands alone (a star, a lamp, the sun) gets that extra light; a crowd of bright patches is treated as a surface. Edges also follows the aperture the photo was taken at: a photo taken at f/8 stays nearly sharp, a photo taken wide open keeps the full look of the lens, and a photo with no aperture recorded is treated as wide open. Pictures with the Lens off are unchanged. A picture made with Edges or Anamorphic above 0 changes when its photo was taken stopped down or holds many small bright areas, and the pipeline version is 0.8.2.

## [0.1.16] - 2026-10-30

A display rendering of our own in place of ACES 2, with ARRI's brightness and reds; the Lens tab with a learned bokeh map and anamorphic lines with the mustache shape; a gentler highlight range; Claude Code and Antigravity as Auto grading; the white lift removed. Every photo renders differently (pipeline 0.8.1, was 0.5.2).

### Added

- **Claude Code and Antigravity can grade your photos.** Preferences has a new row, **Auto grading**, where you choose who sets each photo's Auto values: Default Auto (the fixed rule, the same on every computer), Apple Intelligence, or the Claude Code or Antigravity (agy) you have installed and signed in to. Yellowmoon runs the program on your computer and hands it a small copy of each photo (768 pixels on the long side) and your instructions; the program sends them to its own service with your own account, and Yellowmoon makes no connection and never touches your sign-in. The first time you choose one, a dialog says what is sent and to whom, and Cancel keeps your previous choice. A program that is installed but not usable is listed greyed out and says why; if no grader is installed or available, the row is hidden. Antigravity is marked experimental. Your instructions go to whichever grader you choose. A program runs only when it is needed: opening Preferences checks the installed ones, photos that need grading start the chosen one once per photo, which closes when it answers, and nothing runs when Yellowmoon starts; quitting, or Ctrl-C in `ym`, stops a program that is still working and deletes the copy it was given. `ym render` and `ym info` take `--auto-provider yellowmoon|apple|claude|agy` (naming a program is your agreement to send photos to it for that run and is never saved; `--apple-auto on|off` still works, and `--apple-auto-instructions` is now also `--auto-instructions`), print once what a cloud provider sends, and `ym doctor` lists each grader. Answers from Claude Code and Antigravity can differ from run to run, so every export records which Auto made it, the program's version and the model (`ym:Auto` and the new `ym:AutoAdvisor`, which replaces `ym:AppleAuto`; `ym --json` has `auto_advisor` and keeps `apple_auto` for one version), and the saved settings still reproduce the picture. The old Apple Intelligence on/off switch becomes the dropdown, keeping your choice. A photo shows Default Auto's values at once and updates when the answer arrives; a grader that fails leaves the photo with Default Auto's values.
- **Lens tab.** Lens has a tab of its own, the second one (⌘1 to ⌘7 now follow the bar: Look, Lens, Light, Colour, Detail, Curve, RAW), in a soft violet. A Lens card lists the seven lenses with a line under each name, and an Amounts card has the three sliders. Choose one of seven lenses (Default, Classic, Vintage, Petzval, Triplet, Sonnar and Detuned) and set three amounts. **Flares** adds glow around bright lights, veiling glare, ghosts and starbursts, and counts the light the sensor clipped. **Edges** softens and darkens the corners and adds colour fringes, distortion and swirl. **Anamorphic** puts a 2x attachment in front of the lens: out-of-focus lights become tall ovals, flares become horizontal streaks, and the picture takes the anamorphic bend, zoomed so no corner is empty. Choosing a lens moves Flares and Edges to its own starting amounts. With all three at 0 the photo is exactly as before, and Before (`\`) always shows it without the lens. The lens runs on the graphics card, and `ym render` takes `--lens`, `--flares`, `--edges` and `--anamorphic` (`ym lenses list` shows the seven lenses). (`docs/21`)
- **A learned bokeh map.** The Lens card reshapes the blur a photo already has and never adds any. A small model finds the out-of-focus areas (1.5 million parameters, trained on synthetic blur of CC BY photos, run in Rust on the Mac's processor once per photo; `data/models/bokeh/MODEL_CARD.md`). A photo with little blur keeps its bokeh, the card says so, and Flares and Edges still apply. If the model files are missing, a classical detector takes over.

### Changed

- **Anamorphic bends lines like real anamorphic lenses, including the mustache shape.** The picture's bend followed one traced design; it now follows the shape real 2x anamorphic lenses draw, taken from measurements of lenses of normal focal lengths whose lines turn back near the edge. The left and right sides are drawn in, horizontal lines near the top and bottom bow, and towards the corners that bow reverses (the mustache), so the outer part of a top line curves back the other way. At Anamorphic 100 the sides are drawn in by 2.5 % of the half-width (5.3 % before), a line near the top bows by 3 % of the picture's height (2.4 % before), and the picture zooms in by 7.3 % (5.7 % before) so that no corner is empty; the other positions of the slider give a quarter, a half and three quarters of the bend. Vertical lines away from the centre now bend a little too, as they do through a real lens; the vertical through the centre stays straight. Anamorphic 0 is still the photo exactly as it is. Photos with Anamorphic above 0 come out differently, in the app and in `ym`.
- **Lens card, after a review of 85 photos.** Flares: ghosts are soft and pale, and the brightest few small lights draw a soft horizontal streak (the light's colour at the core, a pale blue along the tail, gone before half the frame; a very bright light such as the moon draws a shorter streak than before, one that fades out at about 48 % of the frame's width where it used to reach 57 % to 60 %; lamps in a row draw one, and a lit wall, a window or blinds draw none). A light the lens spreads keeps the light's colour: a white star no longer turns violet when Edges or Anamorphic blur it (a small clipped light is spread with the light the sensor clipped away, so its halo is white), and a pixel the lens leaves alone, such as a bright window or sky, is rendered as with the lens off. Ghosts follow the glass: faint for a coated lens (never the brightest thing on a dark area), shaded across and soft at the edge, and amber, magenta, blue or cyan in turn instead of all lilac. Vintage's veiling glare is a neutral haze that no longer lifts the blacks into a fog. Edges: the falloff towards the corners is smooth, with no flat patch or band at the highest amounts (a plain sky, fog or snow shows no band and no dark frame at Vintage 100 / 100 / 100: the outer 20 px keep 0.6 to 0.8 of the light), and the colour fringes are smaller.
- **Bokeh keeps its light.** Out-of-focus lights are stretched from the photo's own pixels, so the tall ovals of Anamorphic no longer show a dark ring or a hard white edge and keep their colour and glow. The Petzval swirls with the Anamorphic slider, mixed with the attachment's own stretch: towards the edges its blurred lights become tangential ovals with the cat's-eye cut (about 2 to 1 halfway out and 3 to 1 at the corner at Anamorphic 100, taller still at the sides where the two stretches add), and a mildly blurred background is smeared along the circles; Edges keeps the softening, darkening, fringes and distortion and no longer swirls (it softens the Petzval's outer field about a third as wide as before). Every lens draws its own swirl and cat's-eye under Anamorphic now, where they were under Edges. The Vintage has a third of the Petzval's swirl. The stretch fades in with the distance from a sharp subject, so no straight-edged band hangs from it. The stretch gives the photo's grain back (a stretched background has the grain of the rest: no faint bands where the stretch stops, and faint thin lines or hairs the stretch smooths are not drawn back as grain), and a thin bright end beside a sharp subject, such as the tip of a leaf, is not stretched into a spur. A soft bright patch that is much larger than the blur around it, such as a white petal, a lit leaf or a patch of sun, is a surface and not a light: it is stretched with the background like the rest of the blur, and no longer drawn as a flat tall oval with a hard edge.
- **A display rendering of our own.** The picture is now made by a display transform that Yellowmoon owns, in place of ACES 2. It follows ARRI's own rendering of LogC4, brightness included: middle grey sits at 11 % display light (sRGB code 94) where the old setup, which lifted everything by 0.85 stop, put it at 19 % (code 120), so photos come out about three quarters of a stop darker. A neutral reaches pure white by itself, 10.4 stops over middle grey, so highlights need no help. Display P3 and Rec.2020 exports use their wider gamut instead of the sRGB one. The model has 57 numbers, written in `docs/02`, and runs on the graphics card and on the processor alike. Every photo renders differently (pipeline 0.8.0, was 0.7.0), and a DNG opens in Adobe's apps with a profile refitted to the new rendering (the median colour difference between Adobe's picture and ours is 0.1 or less on the test sets; `docs/09`). The look files of ARRI's Rec.709 sets keep ARRI's own rendering.
- **Reds come from the new rendering.** The two steps that were added in front of ACES 2 for reds (a chroma step and a density step, set by `red_chroma` and `red_density` in a look file) are gone with ACES 2. The new rendering handles reds itself: it was fitted with extra weight on reds, skin and greys, and a saturated red comes out darker than a grey of the same brightness with its hue kept. Look files that still carry `red_chroma` or `red_density` open as before and ignore them. A bright, saturated red can still look different from ARRI's picture; the Signature look no longer has a special red.
- **A gentler highlight range.** Highlights near the clipping point roll off more gently and keep their texture, so bright skin no longer shows a hard edge and then a flat white. The steepest part of the roll-off is about half as steep, and a clipped area lands just under pure white (about 247 of 255) instead of at it. RAW › Range › Highlights now starts at 0.60 instead of 1.00; the same number is the default of `ym render --rolloff` (`0.6,0.5`). A settings file or copied settings that name a Highlights value, 1.00 included, keep that value and get the gentler knee with it. Everything under two stops below the camera's clipping point is unchanged. Every picture with bright areas changes a little, and the pipeline version is 0.8.1.
- **Very saturated highlights keep their colour.** The highlight range expanded every bright pixel by the same number of stops, so a clipped red or a neon sign was pushed towards pink. It now expands grey and slightly coloured highlights as before and expands a very saturated colour less (fully up to 60 % purity, not at all from 90 %). Skin moves by less than 0.01 in colour difference (CIEDE2000); imported looks get this change too. A picture without very saturated bright colours does not change.
- **Oranges, ochres and reds come out less crimson.** Photos of ochre walls, oranges and reds leaned towards crimson next to the camera's own picture. The ALEXA stand-in behind the colour (an estimate made from ARRI's published matrices) now renders orange, red and ochre four and a half degrees of hue toward yellow, further than ARRI's matrices alone ask for: it is a choice made for the picture, not a measurement. On warm colours the result moves about 3.5 degrees closer to the camera's picture (Neutral on the A1, median of 25 patches: 5.5 degrees away before, 2.0 after); skin warms slightly, and greys do not move. The walls are still paler than the camera's picture. Every picture changes, and the sensor-map check against the ALEXA estimate now misses on seven of nine test lights for the A7R IV where it missed on one (`docs/03`, *The ALEXA estimate*).
- **White balance reads right on thirteen more cameras.** Cameras without colour data of their own borrow the A7R IV's, which made Auto read their light too warm or too cool (the RX100's Daylight preset came out at 3450 K, labelled 5500 K). The A7, A6000, A6300, A6500, A7R, A7S, A6700, ZV-E10, NEX-5R, RX100, RX100 II, RX100 VII and RX10 IV now carry a small correction taken from the white-balance presets the camera writes into its own files, so the Kelvin, the light type and the colour map follow the light as the camera saw it. Where the files of one model disagree (A7 II), or the only files we have do not allow this use (A300, A500, A5000, NEX-5N, NEX-7), nothing is corrected. Cameras with colour data of their own are unchanged. These cameras now show their names ("Sony A7", not "Sony ILCE-7") in the Camera card. (`docs/03`)

### Removed

- **The white lift and the White offset.** The automatic lift of the brightest tones, the White card of the Light tab with its Offset slider, the White row of the Automatic card and `ym render --white-offset` are gone. The new display rendering reaches white on its own, and a photo whose brightest areas sit well under the camera's clip keeps them where they are. Settings saved with a White offset still open (the number is ignored), and a copied set from an older version still pastes.

## [0.1.15] - 2026-10-23

Auto crop. (0.1.14 was the number of two test builds and was not released.)

### Added

- **Auto crop.** The Crop panel has an Auto toggle. While it is on, Yellowmoon levels a tilted horizon or tilted verticals and proposes a frame for the chosen aspect. The frame comes from a small crop model that looks at the photo (1.1 million parameters, trained on 108,000 CC BY photos, run in Rust on the Mac's processor in about a tenth of a second; `data/models/crop/MODEL_CARD.md`). Changing the aspect or turning the photo proposes again, and moving the frame or the Straighten slider by hand turns Auto off. A photo without a clear horizon or straight lines is not turned, and the model keeps the whole photo when it finds nothing to trim. `ym info --suggest-crop` prints the same proposal, and `ym render --auto-crop` exports with it. Nothing about it is saved with the photo beyond the crop itself.

### Changed

- **No empty corners when straightening.** Straightening a photo used to leave black corners in the export unless you shrank the frame yourself. The crop frame now always stays inside the straightened photo: moving Straighten shrinks the frame as much as the angle needs and grows it back as the angle returns, and dragging the frame stops at the photo's edge. Auto crop follows the same rule.

## [0.1.13] - 2026-10-22

Cleaner colour in flat areas at high ISO.

### Changed

- **Smoother colour in flat areas.** After the noise reduction of 0.1.12, plain surfaces such as walls, sky and skin could show soft colour blotches a few dozen pixels across, which the fine grain used to hide. A second, coarse colour pass now evens out colour that varies by less than the photo's colour noise over areas of about 4 to 70 pixels, and leaves brightness, colour edges and real colour detail alone. On a flat wall at ISO 3200 the blotches drop to about a quarter. Colour sets its strength with the rest of the colour noise reduction (0 turns it off). Every export's pixels change (pipeline 0.5.2).

## [0.1.12] - 2026-10-21

A new noise reduction for the 100 % view and every export, and a sign when the photo is rendered on the CPU.

### Added

- While the CPU renders the photo (when the graphics card can't), the photo shows "Rendering on the CPU" with a spinner at the top, so a frame that takes a few seconds no longer looks stuck.

### Changed

- **New noise reduction.** The 100 % view and every export now remove noise by matching similar small blocks across the photo and filtering them together, in place of the light smoothing and detail re-injection used until now. Grain and colour blotches go further while fine texture stays (at very high ISO a little colour grain remains in darker mid-tones, about 1.6 times the old amount on a test chart at ISO 12800), colours keep crisp edges instead of bleeding into their neighbours, and a clean low-ISO photo is no longer softened. Fine stripes (blinds, fabric) stay free of false colour, as before. On public test pictures with simulated sensor noise the result is closer to the clean picture at every ISO (by 0.2 to 2.5 dB). Luminance, Colour and Detail keep their Auto values and their meaning: Luminance and Colour set how much noise is removed, Detail how much of the original fine luminance grain is mixed back. The fit view and the thumbnails are unchanged. Every export's pixels change (pipeline 0.5.1).

### Security

- The updater's TLS libraries are updated (rustls-webpki 0.103.16, webpki-root-certs 1.0.10) for RUSTSEC-2026-0382 and RUSTSEC-2026-0383, which let certificate checks accept distrusted intermediates.

## [0.1.11] - 2026-10-20

Auto with Apple Intelligence grades each photo on the Mac, Contrast and Saturation are redesigned, the Signature look is richer, and there is a full-screen view (F) and Remove from filmstrip.

### Added

- **Auto with Apple Intelligence** (macOS 27 on Apple silicon, with Apple Intelligence turned on). Apple's on-device model looks at each photo and grades it, as a colourist would, into the best finished photograph the scene allows while keeping its light (a night stays dark, golden hour stays warm): it sets the exposure, highlights, shadows, black level, contrast and saturation, and makes the white warmer or cooler and greener or more magenta. Its default instructions ask for this base look with no style; your own instructions can also ask it to colour the shadows and the highlights (teal shadows and warm highlights, for example). It runs on the Mac and sends nothing anywhere. It is on by default where it is available and can be turned off in Preferences; on other Macs the setting is not shown and Auto works as before. Only values left on Auto change. A photo appears at once and updates when the answer arrives; exports wait for the answers, and each export records which Auto made it. The Automatic card lists each value Apple's model set, with its short plan for the photo. `ym` follows the same setting, `--apple-auto on|off` overrides it for one run, and `ym doctor` says whether it is available.
- **Instructions for Apple Intelligence** in Preferences, under the Apple Auto switch: the text Apple's model reads before each photo, which you can rewrite (up to 2000 characters) to steer the grade, and **Reset to default** to go back. A change asks every photo again. `ym` uses the same instructions, and `--apple-auto-instructions FILE` uses a file's for one run. Reports and export metadata say whether the default or your own instructions were used.
- Contrast, saturation, highlights, shadows and black, and the shadows and highlights colour wheels, now have an Auto value, like exposure: 0 (the centre for a wheel) unless Apple Intelligence chose one. Re-run on the Automatic card puts them back to Auto only while Apple Intelligence acts on the photo; otherwise it leaves them as you set them. `ym render` takes `--contrast auto`, `--saturation auto`, `--highlights auto`, `--shadows auto` and `--black auto`.
- **Remove from filmstrip.** Right-click a photo in the filmstrip and choose "Remove from filmstrip" (or "Remove picked photos" while some are picked), or press Delete or Backspace to remove the photo on screen. The photo leaves the strip and its edits go with it; the file on disk is never touched, and the notice says so ("Removed 3 photos. The files are still on disk."). If the photo on screen was removed the next one is shown (the previous one when it was the last); with no photo left the start screen shows. The notice has an Undo button, and ⌘Z does the same while nothing was changed after the removal: the photos come back where they were, with their settings. Only the last removal can be undone, until the next removal or until the session is closed. An export that is already running finishes the photos it was started with. Burst frames that stay share the median exposure of the frames that are left.
- **Full screen.** Press F to see the photo alone, filling the screen; F or Esc goes back. The arrows, P, Before (`\`) and the zoom keys keep working; Crop (C) and Pick white (W) go back first.

### Changed

- Colour warp: a new pin's Range starts at 2 (it was 4), so a pin moves a narrower band of colours. Pins you already placed keep their range.
- Choosing a look now changes only the photo on screen; use Apply to › Picked or All to copy it.
- The photo is drawn straight from the graphics card's memory, without a copy through the processor, so panning and zooming are lighter.
- Zoomed in past 100 %, the photo is now enlarged and sharpened on the graphics card too, so panning and zooming there are as light as at the other zooms. The enlarged photo looks the same as before.
- **Contrast** works around mid grey as before but no longer pushes the darkest and brightest tones past black and white: it bends toward them instead, so blacks stay black. Colours keep their hue as contrast changes, and more contrast adds some colour as it adds contrast (less contrast takes some away).
- **Saturation** no longer makes colours darker. More saturation makes colours stronger at the same brightness, about as strongly as before, and less makes them greyer, down to grey at -100. Muted colours gain the most, colours that are already strong gain less, and no colour is pushed past black. The Signature look and other looks are unchanged. Photos with Contrast and Saturation at 0 render exactly as before (pipeline 0.4.3).
- `ym render --json` and `ym info --json`, and the settings an export records in its metadata (`ym:Settings`), now write contrast, saturation, highlights, shadows and black as Auto or a value, for example `{"kind": "manual", "value": 0}`, where they used to write a plain number, and the shadows and highlights colour wheels as `{"kind": "manual", "point": [0, 0]}` where they used to write a point. The JSON's `auto` object also lists these automatic values and where Auto came from. Scripts that read them as numbers or points need updating; older settings files still read as before.
- The Signature look, the default look for new photos, is richer: more contrast (a steeper curve around mid grey, darker shadows, brighter lights) and more colour (saturation 1.45, was 1.20). Mid grey stays where it was. Built-in looks are now prepared at a finer grid of 65 points, so the stronger curve stays smooth (pipeline 0.4.2).
- Output sharpening: the halo limiter no longer switches on tiny differences, so the graphics card and the CPU sharpen hard edges and clipped areas alike. Sharpened pictures change very slightly at a few edge pixels (pipeline 0.4.1).

### Fixed

- With Auto with Apple Intelligence on, the start screen said every photo was ready before Apple Intelligence had looked at them, and the photos then changed in the editor. It now waits for Apple Intelligence too: "Grading 12 photos with Apple Intelligence" until every answer is in, then "12 photos ready". You can still open the photos while it finishes.
- The ring around the look in use is no longer cut off. A tile in the first row, the first column or the last column of a section of the Look tab lost the 4 px of its ring that stood outside the grid; the ring is whole now, and so is the focus ring when you Tab to a tile.
- Crop: the handles on the right and bottom edges of the frame were cut off by up to 4 px when the frame is the whole photo, as it is when Crop opens. They are drawn just inside the photo, and the focus rings of the frame and of the handles on the edge are drawn inside them too.
- A look picked on one photo could end up on, or be shown wrongly for, another open photo when you moved to the next photo before the app had finished: the Look tab could keep showing the old look for a photo that had been given the new one, two picks made in turn on different photos could leave every photo with the first look, and the rest of a slider, wheel, curve or colour-warp drag could be sent to the next photo. Each pick and each drag now belongs to the photo it was made on, and the photo you are looking at shows the look it really has.
- Colour warp: Range now limits how far a pin's change reaches, even after a long drag; before, a long drag widened it so far that most of the picture moved. Colours that lie in the way of a long drag still move with it. Short moves look as they did (pipeline 0.4.4).

## [0.1.10] - 2026-10-17

Highlights that end where an ALEXA's would: the camera's clipping point now lands at white, and can be placed anywhere from where it was recorded up to white.

### Changed

- **RAW › Range › Highlights** (the card was Roll-off) now moves where the camera's clipping point lands, from where it was recorded (0) to white (1), as an ALEXA's own video output places its clip at white. Everything up to a stop under the clip is left alone, so mid grey never moves. The default is 1, the clip at white. The old highlight roll-off changed at most a few codes on real photos and is gone.
- Imported ARRI display LUTs and the LogC3-to-Rec.709 looks now receive the full highlight range, up to the clip an ALEXA at EI 800 would have, and apply ARRI's own shoulder to it.
- The white lift (Light › White) now sizes itself after the highlight range: a photo whose highlights the range already took to white gets less lift, and a photo whose brightest areas sit well under the clip gets the lift it had before.
- Every picture's brightest tones change (pipeline 0.4.0).

### Fixed

- A cancelled export gives its graphics memory back before the next picture is drawn. Work of the export that had not started yet used to keep its memory until its own turn in the queue.

## [0.1.9] - 2026-10-17

A colour warp on the Colour tab: pins that move chosen colours across a colour plane, as in DaVinci Resolve.

### Added

- **Colour warp** on the Colour tab, like DaVinci Resolve's Color Warper: drag on the colour plane to move a colour, and nearby colours follow smoothly. Lock holds a colour in place, Pick colour takes a colour from the photo, and each pin has Range, Shadows, Highlights, Pivot and Exposure. Greys never move. The plane shows your photo's own colours as faint dots.

## [0.1.8] - 2026-10-17

A neutral graphite interface, so nothing on screen tints your photo, with centred tabs, smaller slider knobs and a smaller point on the colour wheels.

### Changed

- The interface is now a neutral graphite grey instead of a cool blue. Nothing behind the panes or in them has a hue any more, so the colour on screen is your photo's, the yellow buttons' and the tabs'.
- The tool tabs sit in the middle of their row, sliders have a small round knob that leaves more room to drag, and the point on the colour wheels is smaller.

## [0.1.7] - 2026-10-17

The first release for macOS 14 Sonoma and later; Macs on macOS 12 and 13 stay on 0.1.6.

### Changed

- Yellowmoon now needs macOS 14 Sonoma or later. If your Mac runs macOS 12 or 13, keep version 0.1.6: this update installs by itself but will not open there, so download 0.1.6 again from GitHub Releases if that happens.

## [0.1.6] - 2026-10-16

A new dark interface of glass panes over a still, cool glow, so the photo is the brightest thing on screen.

### Changed

- A new dark glass interface: the same layout with new controls throughout, yellow kept for buttons, the photo count in the filmstrip's caption ("4 of 12 · 3 picked"), and larger thumbnails.
- The new interface needs a recent web engine from macOS (Safari 16.4 or later). On macOS 12 and 13, install the latest system and Safari updates before you update Yellowmoon, or the controls may not draw correctly.

## [0.1.5] - 2026-10-16

Before matches the camera more closely: no lens vignetting correction, and colours for the A1 II and A3000.

### Changed

- Before no longer brightens the corners: like the camera's own picture, it leaves out the lens vignetting correction. The A1 II uses the A1's colours, and the A3000 the generic E-mount colours.

## [0.1.4] - 2026-10-16

Before shows the photo as the camera renders it, photos can be added and settings copied between them, and the app feels like a Mac app: a pan moves only the photo, pinch zooms, text stays put, and it keeps up while you work.

### Added

- An **Add photos** button on the Photos screen, after Pick white. It opens the file dialog and adds what you choose after the photos that are open; the photo you are looking at stays where it is, and the new ones develop in the filmstrip. Files or a folder dropped anywhere on the Photos screen are added the same way, and ⌘O does the same as the button. A notice says what happened: "Added 3 photos. 2 were already open.", or "These photos are already open." when there was nothing new. In a window narrower than 1274 px the render status text beside the buttons is left out to make room.
- **Copy settings and Paste**, to move a photo's settings onto other photos. A row at the foot of the tool panel has the two buttons; the keys ⇧⌘C, ⇧⌘V and ⌥⇧⌘V (when no text box has focus) and the Edit menu's Copy Settings, Paste Settings and Paste Settings to Picked do the same, the last one pasting onto every picked photo in one go. Everything is copied except the crop, the turn and the Pick white point, which belong to the photo itself; settings that are Automatic stay Automatic, so each photo keeps its own exposure, white balance and noise, and a white balance that came from a picked white is pasted as the Kelvin and tint it found. Each photo's paste is one step of that photo's Undo. Photos that are still developing or can't be opened are skipped, and the notice says how many. What you copied stays in the app until you quit, also when you open another folder; it is never saved and never put on the system clipboard.

### Changed

- Before shows the photo as a Sony camera would render it by default: its own white balance, colours and tone, without anything Yellowmoon adds. It used to show the flat log picture.

### Fixed

- The notice bar on the Photos screen no longer covers the tool panel, so the buttons at its foot (Copy settings, Paste, and the Export panel's buttons) stay in reach while a notice shows.
- A two-finger pan over the photo moves only the photo. The whole window no longer moves with it, and nothing else on the screen bounces or scrolls under your fingers: the header, the filmstrip, the dialogs and the ends of the tool panel stay where they are.
- Pinching on the trackpad zooms the photo about your fingers. Before, it did nothing. ⌘ or Ctrl with the scroll still zooms.
- Text in the app is no longer selectable, so dragging over the window, a double click on the photo or ⌘A selects nothing. What you may want to copy still is: fields, the command line in the Export panel and the folder it saves to, the path of the command-line tool, error messages, file names and the About text. Buttons show the arrow, and only links show the pointing hand. The web page's own right-click menu (Reload, Back) no longer opens.
- The app keeps up while you drag a slider or pan the photo. Scrolling, pinching and dragging over the photo are sent once for each frame that is drawn, and the screen redraws only what changed instead of the whole window for every frame, every step of a zoom and every file an export finishes. The histogram and the middle readout on the Light and Curve tabs update up to five times a second while you work, and once more when you stop, instead of after every frame.
- The Look tab stays quick with hundreds of looks. Only the looks you can see are drawn again after an edit, and only once you have stopped moving a slider for a moment; the ones you scrolled away from keep their picture until you come back.

## [0.1.3] - 2026-10-16

ARRI Look Files, a section per look library, and no duplicate looks.

### Added

- ARRI Look Files. Yellowmoon now imports `.alf4` (ALEXA 35 looks), `.alf4c` (the creative look of a custom colour management; its own display transforms are not used, Yellowmoon's display rendering is) and `.aml` (looks for LogC3 cameras, made for Rec.709) next to `.cube` files, from the same places: Looks › Import, a folder, a zip or a single file, and `ym looks import`. A look file says what it expects as input, so it asks no question: a LogC4 look gets its colour correction and LUT, a Rec.709 look takes the place of the display rendering. The two Look Files downloads on ARRI's page (87 LogC4 looks, 261 LogC3 looks in three strengths) are recognised as packages, and ARRI's LogC4 library, which comes both as 3D LUTs and as `.alf4` files, stays one entry per look (the 3D LUT, which has more points, is kept). The LogC3 look files are listed as their own looks, one per strength. The file is kept byte for byte and checked on every load. Files for another colour space, ARRI's older `.xml` look files (ALF-1), damaged files and files with nothing to import are refused with a plain sentence, and the rest of a folder or zip still imports: the files that were left out are named on the Recognise step, and `ym looks import` prints them and exits 1. The look's Intensity setting inside a file is not read (a look opens at 100 %). `docs/08-looks.md` has the formats and what is still open.

### Changed

- The Look tab lists each library in its own section, which folds away, and a name that appears in two libraries says which one ("Film · LogC3"). ARRI's LogC4, LogC3, LogC3 to Rec.709 and ALF2 looks and your own LUTs each have a heading with a count, a search opens the sections that match, and a look's tooltip says what it is ("3D LUT, 65 points"). `ym looks list` has a LIBRARY column, and its JSON gains `library`, `format` and `lut_size`.
- Importing again never duplicates a look. The same file under another name is not added a second time (a renamed copy of your own LUT stays one entry, and a file you imported on its own that is one of ARRI's looks becomes that ARRI look when you import ARRI's download), a folder that holds both ARRI libraries (3D LUTs and look files) gives one entry per look, and an import that adds nothing leaves the list of looks untouched. A single file of ARRI's library gets the same name and id as it has in the whole download, so importing it alone and the download later never lists a look twice. If a file you had made your default look turns out to be one of ARRI's, the default follows it. If the 3D LUT of a look went missing, importing the look files brings the look back.

## [0.1.2] - 2026-10-16

Updates install themselves.

### Changed

- Updates install themselves. The app checks for a new version every hour (was every 6 hours) and, when it finds one, downloads and installs it in the background; the header then says Update ready, which restarts into it at once, and the next launch runs it anyway. Until now the app only offered the update ("Update available") and waited for a click. An update still never interrupts an export, and "Check for updates automatically" in Preferences still switches all of it off.

## [0.1.1] - 2026-10-15

Fixes for what the first test release showed on a Mac.

### Fixed

- The photo shows in the main view on a Mac. In 0.1.0 the picture was drawn on the graphics card behind the page, but the page's own white background covered it, so the photo cell stayed blank while the thumbnails and looks showed. The Photos screen now lets the picture through, and the window behind the page is paper white, so nothing else changes. A check on a Mac in CI opens photos and fails if the page covers the picture again.
- No more "method `backend` is never used" warning when building the app for release.
- The ARRI import wizard recognises ARRI's real 3D-LUT downloads. "ARRI Look Library LogC4 (log-to-log) 3D-LUTs" (87 looks, one folder, files called `1110 Black and White.cube`) was shown as "Not from a package we know" and locked Import: the rules asked for group folders the real zip does not have. Now the zip or folder name, the LUT size and the look codes (the first digit is the group) identify it, in any layout, and the three 3D-LUT packages are known by their file checksums. ARRI's camera look-file zips (`.alf4`, `.aml`) are told apart and the wizard says which 3D-LUT download to take.
- Import is no longer locked when a chosen package is missing but something else can be imported; an unknown set whose input was answered counts for the chosen package with the same input.

## [0.1.0] - 2026-10-15

The first test release, a universal disk image for Apple silicon and Intel Macs on GitHub Releases. It is not signed with an Apple Developer ID: the README says how to allow it to open the first time. It updates itself: each later 0.1.x is published with the signed update files, and the app offers it. These entries cover everything so far: the M0 skeleton, the `ym` command-line tool, the raw algorithms (`docs/algorithms/`) and the GPU path, with the owner's decisions (`docs/16`).

### Changed

- The Signature look is the default (the owner's decisions of 2026-10-14; pipeline version 0.3.0, was 0.2.0, golden images re-baselined). Every photo opens with more contrast and more colour than before: a soft curve on the brightness of the scene (slope 1.25 through the middle, a soft toe and shoulder) and a colour boost of 1.20, with middle grey exactly where it was. Neutral stays in the list as the look that changes nothing. The name may change later. An ARRI look you imported still replaces it, as before.
- Cameras without their own colour data can now read white balance correctly, starting with the A1. The A1 (and the A1 II) borrows the A7R IV's colour profile and used to read a daylight photo as about 4400 K, which made pictures too warm; it now reads about 5200 K, and its Daylight preset (labelled 5500 K) reads within 300 K of its label. The correction is a small factor on the body's red and blue white, taken from the white-balance presets the camera writes into its own files. Cameras with their own colour data are unchanged, and so are the other borrowing bodies until files with presets are available for them (`docs/03`).
- Highlights reach a real white. Each photo gets a small automatic lift of its brightest tones (at most about one stop on the 12 test photos, nothing for a photo whose highlights are not bright; middle grey and everything below one stop over it stay put), sized from the photo's own highlights. The Automatic card shows it as a White row, the Light tab has a White offset slider (0 is the automatic amount; bring the lift to nothing by moving it down), and `ym render --white-offset EV` does the same. The DNG carries the lift. An imported ARRI display LUT and the LogC3-to-Rec.709 looks keep ARRI's own highlights.
- Exposure, brightness and the DNG (the owner's decisions of 2026-10-14; pipeline version 0.2.0, was 0.1.2, golden images re-baselined). Auto uses the camera's own exposure and your exposure compensation in full: a fixed +1.11 EV, the median gain of the camera JPEG engines on twelve Sony photos, with a highlight guard that can only lower it, and the compensation you dialled on the camera reaches the picture as it does in the camera's JPEG. The brightness of the photo no longer moves Auto, so a shot taken too dark stays dark until you move the Exposure slider; this is an interim rule until the intelligent automatic settings arrive. Pictures are 0.85 EV brighter on screen, about as bright as a Sony JPEG, with the ARRI colours unchanged (the lift comes after the look, so a look still sees middle grey where it expects it). ARRI's own display renderings, an imported ARRI display LUT and the LogC3-to-Rec.709 looks, keep ARRI's brightness, so the Intensity slider of such a look also changes brightness. The DNG opens in Adobe's apps as bright as the app and carries every change except sharpening (no capture or output sharpening; the demosaic's shadow step stays). It now works with the LogC3-to-Rec.709 looks and an imported display LUT, approximately: the DNG is close to, not the same as, the picture in the app.
- The classical demosaic (R6) is now the adaptive ratio demosaic (`docs/05`; the owner's decision of 2026-10-13 after a blind look). In linear light its mean PSNR over nine cells is 36.05 dB against 34.43 for Menon, the previous default, and 20 % of edge pixels show zipper artefacts against 39 %. The demosaic stage takes 1.5 to 1.7 times Menon's CPU time, which adds 3 to 13 % to an export. Menon, LMMSE, bilinear and the log-guided demosaic stay available to tests through a switch; the method is not a setting. A photo whose noise model is missing or unusable renders as if it had no noise, instead of failing. Every default render changes, so the pipeline version is 0.1.2 (was 0.1.1) and the golden images are re-baselined.
- Lateral chromatic aberration is corrected on the mosaic before the demosaic (R5b), not in the lens resample after it. On the real files measured, with two independent estimators, it leaves less red/blue misregistration than correcting after the demosaic (`docs/05`, R9, has the numbers). The binned fit view and the thumbnails still correct it in R9 (`docs/05`).
- Saturation is subtractive: more saturation makes colours denser and darker, less makes them paler, and neutrals and the brightest channel stay (`docs/02`, C9). Renders at 0 are unchanged.
- The command-line tool is called `ym` everywhere (decision 2026-10-12): the binary, `--version`
  (`ym <version> (pipeline <v>, <sha>)`), the help text, the sidecar (`Contents/MacOS/ym`, so it cannot
  collide with the app's `Yellowmoon` binary), the Homebrew cask's `binary` stanza, the issue forms
  (`ym doctor`), the README and the docs. The sidecar files are `src-tauri/binaries/ym-<triple>`
  (`tools/dev/prepare-sidecar.sh`, `release.yml`).

### Added

- On a Mac, everything after decoding runs on the graphics card (Metal through wgpu), in the app and in `ym`, exports included: the raw chain, the lens corrections, the fit view, the colour chain, output sharpening, the resize and the export encoding (`docs/17-gpu.md`). The CPU stays the reference and the fallback: a graphics-card error makes the whole photo again on the CPU, with a note, and `ym render --cpu` asks for the CPU. Exports from the app and from `ym` are byte-identical on the same machine. A 50 MP export holds no full picture in memory any more (215 MiB of host memory at its peak, was 791 MiB).
- Output sharpening: the develop setting `output_sharpening` (0 to 200 %, default 100), the Output slider in Detail › Sharpening and `ym render --output-sharpening`. A linear-light luma unsharp mask with halo control, applied to every picture at the size it is shown or written, in JPEG, TIFF and PNG exports after the resize, never in a DNG; 0 switches it off. It makes a quality 92 JPEG 0.4 to 4.3 % larger (three real files, full size and 2048 px).
- The Tone card on the Look tab: Temperature, Contrast and Saturation, the same settings as on the Colour and Light tabs.
- Diffraction deconvolution for capture sharpening (R8), an Airy-pattern PSF from the f-number and the pixel pitch, with sensor widths in the camera registry for 27 of 28 bodies. It is not the default and has no setting; Richardson–Lucy stays until the owner decides.
- A log-guided fast demosaic, internal and not used by any render.
- WGSL kernels with parity tests on software Vulkan for the adaptive ratio demosaic, the log-guided demosaic, diffraction deconvolution and output sharpening. None is wired into a render yet.
- `docs/algorithms/`: the four algorithm specifications of the raw-algorithms package, the integration guide and the test vectors.
- `ym render` with every option of `docs/10-cli.md`: files, folders (`--recursive`) and `-` for paths on
  stdin; look, intensity, exposure (`--exposure`, `--exposure-offset`), white balance and light presets, the
  grade, noise reduction, sharpening, the RAW switches, roll-off, a forced profile and the display rendering;
  JPEG, TIFF, PNG and DNG with their options, `--out`, `--name`, `--skip-existing`/`--overwrite`; `--settings`
  (a file or stdin, one document or one per file name); `--json` (one object per file, as each finishes);
  `--require-gpu` (exit 4); a progress line on a terminal; Ctrl-C stops after the current tile, deletes the
  partial file and exits 130. Exit codes 0 to 5 as documented (M1-14, M3-14).
- `ym info` shows the camera profile and why it was chosen and the automatic estimates (exposure, white
  balance, light, noise model, sharpening, noise reduction), with `--json` in the shape of `render --json`.
- `ym looks list`, `import`, `verify`, `default` and `bake` (a 33-point `.cube` and a contact sheet), and
  `ym doctor` (GPU, render path, model weights with hashes, profiles, looks, folders; `--json` too).
- App and CLI parity test: the same job through the app's export path and through the binary is
  byte-identical for JPEG, TIFF (8 and 16 bit, none, LZW, ZIP), PNG (8 and 16 bit) and DNG, with options and
  settings (M3-14).
- Cargo workspace with the `ym-*` library crates, the `ym-cli` binary (`ym`), the `src-tauri` app crate
  and the test-only tools, with empty documented APIs and an explicit member list (M0-01).
- React, TypeScript and Vite frontend skeleton with Vitest and Playwright, the design tokens and a placeholder
  Start screen (M0-01).
- Continuous integration (`.github/workflows/ci.yml`): frontend tests and build with an npm licence check,
  Playwright end-to-end tests, Rust format, clippy and tests, `cargo deny`, a self-test that proves `deny.toml`
  rejects GPL, LGPL and banned crates, and checks for the fetch scripts.
  Later jobs (GPU on software Vulkan, decoder oracle, golden images, DNG validation, training dry run) are
  present as comments and are switched on as their tasks land (M0-02).
- Licence policy in `deny.toml`: Apache-2.0-compatible licences only; GPL, LGPL and AGPL crates and the crates
  `dng`, `rawler`, `rawloader`, `ljpeg` and `jpegxl-rs` are rejected in shipped code (M0-02).
- Issue forms for bug reports (asks for `ym doctor` output, macOS version, camera and steps) and feature
  requests, and a pull request template (M0-02).
- Release pipeline (`.github/workflows/release.yml`): a version bump on `main` builds the universal macOS
  bundle with a universal command-line sidecar, signs the updater artefacts, publishes the release with
  `latest.json` and updates the Homebrew cask in `Casks/yellowmoon.rb` (M0-03).
- `docs/release-signing.md`: the steps to create the updater signing key and set the repository secrets (M0-03).
- Test data fetching (`tools/fetch/`): `samples.sh` for CC0 Sony ARW files from RawDB and raw.pixls.us and
  `golden.sh` for the golden photo set, both checking SHA-256 against `tools/fetch/manifest.json` (M0-09).
- `docs/validation-data.md`: the public dataset or independent tool behind every gate in `docs/13`, so no
  gate needs a test shoot (M0-10).

[Unreleased]: https://github.com/ngriaznov/yellowmoon/commits/main
