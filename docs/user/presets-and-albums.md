# Presets and albums

## What is saved, and what is not

Yellowmoon keeps no catalogue, no sidecar files and no edit history. When you close the app, the changes to your photos are gone unless you saved an album or a preset, or exported them.

These are kept on their own, in `~/Library/Application Support/app.yellowmoon`: imported looks, presets, your preferences and a small local log file.

## Presets

A **preset** is a set of settings to use again on other photos.

1. Set a photo the way you like it.
2. On the Look tab, under **Presets**, press **Save…** (or **Looks › Save Preset…**, ⌥⌘S).
3. Tick the parts to keep: **Look**, **Lens**, **Light**, **Colour**, **Detail**, **Curve**, **RAW**, **Nodes**. The parts you changed are ticked already.

   ![The Save preset dialog with Look, Light, Colour and Detail ticked](../images/guide/save-preset.png)

Click a preset to apply it, or choose **Apply to** first for picked or all photos. Right-click a preset for **Apply to Picked Photos**, **Update from This Photo**, **Rename…**, **Export…**, **Show in Finder** and **Delete**. Deleting moves it to the Trash.

Values on Auto stay Auto, so each photo keeps its own exposure and white balance unless you set them by hand. A preset never holds crop, rotation, the picked white, brush strokes, Object clicks or Object Removal spots and strokes.

Share presets as `.ympreset` files with **Export…** and **Looks › Import Presets…**. **Looks › New Preset from Exported Photo…** reads the settings back from a picture Yellowmoon exported.

## A preset, or an album?

Use a **preset** when you like a style and want it on other photos, now or next month. Use an **album** when you are part way through a shoot and want to stop and carry on later. An **export** is the only way to get a finished picture out.

## Albums

An **album** is your filmstrip saved to a file: which photos, in what order, with every setting and pick.

- **File › Save** (⌘S) and **File › Save As…** (⇧⌘S) write it to a file you name, ending in `.ymalbum`.
- Open it with ⌘O or by dropping it on the window. It replaces what is open. Open one album at a time, and not together with loose photos.
- If you have unsaved changes, Yellowmoon asks whether to save the changes to the album: **Save**, **Don't Save** or **Cancel**.

An album holds where the photos are and your settings. It does not hold the pictures, so keep your raw files. If you move them together with the album, it can still find them. A photo it cannot find is listed as not found and stays in the album. If a file has changed since you saved, it says so.

An album holds the paths of your photos and the settings you made. Share it only with someone you would share those with. It holds no GPS positions.

There is no automatic saving and no list of recent albums. An album made by a newer version of Yellowmoon asks you to update.

## Copy and paste

For a quick move from one photo to others, use **Copy settings** and **Paste**. It copies everything except crop, rotation and the picked white. It is forgotten when you quit.
