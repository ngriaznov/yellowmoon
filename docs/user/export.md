# Export

Press **Export** or ⌘E. Then choose what to export: **This photo**, the **Picked** ones or **All**.

![The export panel](../images/readme/photo-export.png)

## Common choices

- **To post or send:** JPEG, **sRGB**, Long edge (for example 3000 pixels).
- **To keep editing in a picture editor:** TIFF, 16 bits.
- **To keep editing in Lightroom:** DNG.

The panel shows how large the files are likely to be.

## Format

| Format | For | Options |
|---|---|---|
| **JPEG** | Sharing and the web | Quality 50 to 100 (92 to begin with) |
| **TIFF** | Further editing | 8 or 16 bits; no compression, LZW or ZIP |
| **PNG** | Lossless pictures | 8 or 16 bits |
| **DNG** | Further editing in a raw program | none |

## Size and colour

**Size** is **Full** or **Long edge** in pixels. It never makes a picture larger than it is.

**Colour space** says which range of colours the file can hold:

- **sRGB:** best for sharing and the web.
- **Display P3:** wider colours, for recent Macs, iPhones and iPads.
- **Rec.2020:** very wide colours, for video and HDR work.

A DNG has no colour space or size setting.

## The DNG export

The DNG is a linear picture (already demosaiced) with your look built in. It leaves room to adjust exposure, highlights and white balance, but note:

- Adobe's apps, such as Lightroom, show it close to what you see in Yellowmoon.
- **Other raw programs show it much darker** until their own exposure controls are applied.
- With a look that includes its own display rendering, the DNG is close to, but not the same as, your picture.
- White balance changes in another app are approximate, because they come after the look.

This product includes DNG technology under license by Adobe.

## Where files go and what they are called

**Save to** is shown in the panel. When the photos come from one folder, the default is a folder next to it, named after it with "export" at the end. **Choose…** picks another.

**File name** is a pattern. It starts as `{name}_{look}`. You can use `{name}`, `{look}`, `{date}`, `{seq}` (a running number) and `{camera}`.

**If it exists:** **Keep both** (the default), **Replace** or **Skip**. Exports never overwrite your original raw files.

Press **Export** (⌘↩). You can **Cancel** while it runs. When it is done, **Show in Finder** opens the folder. The app remembers your export choices; you can also edit them under **Preferences › Export defaults**. The panel shows the matching command for the command line, with a **Copy** button.

## What is written into the file

The exported file carries the usual camera information: camera and lens, shutter speed, aperture, ISO, focal length, the time taken and, if the raw file has it, the GPS position. To leave out the position, turn on **Remove location from exports** in Preferences. Serial numbers and the camera's private notes are not copied, and no thumbnail is written.

The file also records how it was made: the Yellowmoon version, the look, the camera profile, the settings and which Auto was used. If Claude Code, Antigravity or Apple Intelligence was used, it records that and the model. **Looks › New Preset from Exported Photo…** can read the settings back. Remove this data with another tool if you do not want to share it.
