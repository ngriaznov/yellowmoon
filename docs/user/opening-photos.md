# Opening photos

Drop files or a folder onto the window, or use **File › Open Files…** (⌘O) or **File › Open Folder…** (⇧⌘O). You can open as many as you like. Inside a folder, Yellowmoon looks one level deep.

Opening never changes, moves or renames your files.

While photos develop you see **Developing** and a count. Photos already open are not added again. **Add photos** at the top (or ⌘O) adds more to the filmstrip, and **Start over** on the start screen clears the list.

## File kinds

- **ARW**, Sony's raw format.
- **DNG**, the raw format of many phones, cameras and converters.
- **RAF**, Fujifilm's raw format, from the X and GFX cameras.

JPEG, TIFF and other finished pictures cannot be opened as photos.

## Sony cameras

Yellowmoon has colour profiles measured for these bodies: A7 III, A7 IV, A7C II, A7R II, A7R III, A7R IV, A7S II, A7S III, A9, A6400 and RX100 IV.

A camera that shares its sensor with one of these uses that profile. Any other Sony camera borrows a profile, usually the A7R IV's. Its colours are then an estimate. The **RAW** tab, under **Camera**, says which profile is used and why. A borrowed profile is marked **stand-in**.

**A7 V and A7R VI:** their ARW 6.0 compressed files are not supported yet. Lossless files from these cameras work.

**Lossless M and S** files have already been processed in the camera, so the result is approximate. For best results use Lossless L or uncompressed.

**Pixel-shift ARQ** files are not supported. Open the single ARW frames instead.

## Fujifilm cameras

Measured profiles exist for the X-T3, X-T4 and GFX 100. Cameras with a sensor of the same kind (for example X-T30, X-Pro3, X-S10, X-E4 and X100V, or GFX100S) use one of them. Other X and GFX cameras borrow one, and the Camera card says so.

Fujifilm's film simulations are not applied. The picture gets Yellowmoon's own look.

The first X100 works. RAF files from other FinePix models, from the EXR and Super CCD cameras and from the GX680 are refused. Some of these cameras' photos open once a converter has made a DNG of them (see below). Some compressed files are also refused; the message says that the camera's uncompressed files can be read.

## DNG files

A DNG from a Sony camera that still holds the camera's raw data is treated like an ARW. Any other DNG is placed using the colour information inside it. The Camera card then says **Colours come from the matrices in the file**, and may add notes, for example:

- a black and white raw, where colour controls do nothing;
- a picture Apple has already processed (ProRAW), whose colour and noise follow Apple's settings;
- a picture a converter has already demosaiced (turned from the sensor's colour grid into full colour);
- no white balance in the file, or unusual light;
- a DNG that Yellowmoon itself wrote, which already has a look in it. Yellowmoon adds its own on top.

For a DNG that is not from a Sony or Fujifilm camera, the **Before** view shows a generic camera rendering. Lens corrections that the file carries are applied where Yellowmoon can apply them, and the Camera card says if one is not.

Some phone sensors group four pixels of one colour (Quad Bayer). By default Yellowmoon averages each group, which gives a picture with a quarter of the pixels. The command line has an option to keep the full size (see [the command line](command-line.md)).

## Files that are refused

A file that cannot be opened shows **This file can't be opened.** in the filmstrip, with a reason. The others still open. The common reasons:

- the file is empty or ends before its picture does (copy it from the card again);
- the file is damaged;
- the DNG holds a finished picture and not raw data, has no colour information, or uses a compression or colour pattern Yellowmoon cannot read;
- the camera or raw mode is not supported (see above);
- macOS will not let Yellowmoon read it (see [Problems and answers](problems-and-privacy.md)).

## Damage you cannot see coming

A raw file has no checksum (a number that shows whether the data is still intact). Yellowmoon notices a file that is cut short or badly broken. It cannot notice damage inside the pixel values, and it shows what is there. Check your copies before you erase a card.
