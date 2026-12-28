# Looks, adjustments and Auto

Every photo is developed automatically when you open it. Then you pick a look, and change what you want.

Nothing you change is saved by itself. See [Presets and albums](presets-and-albums.md).

## Looks

A **look** is the colour and tone style of the finished picture. The **Look** tab lists the built-in looks, **Neutral** and **Signature**, then any ARRI looks and your own LUTs. Search narrows the list.

- **Intensity** sets how strongly the look is applied.
- **Apply to** chooses **This photo**, the **Picked** photos or **All** of them.
- **Make default** uses the current look for every new photo. You can also set **Default look** in Preferences.

![The Look tab](../images/readme/photo-look.png)

## Automatic

The **Automatic** card at the top of the Look tab lists what was chosen for this photo, such as exposure and white balance. **Re-run** does it again. A value marked **AUTO** follows Auto until you change it yourself. Once you change it, your value stays.

The card lists up to a dozen values: exposure, white balance, highlights, shadows, black, contrast, saturation, the colours of shadows and highlights, noise reduction and the camera profile. Which of them change depends on who makes the choices (see below). Default Auto sets exposure and white balance and leaves the tone and colour values at 0. Noise reduction and sharpening are set for each photo from the file.

## A few common changes

- **The face is dark against a bright sky.** Raise **Shadows** and lower **Highlights**. For the face alone, add a Corrector node with a **People** or **Radial** mask.
- **Everything looks orange or blue.** Set the kind of light on the Colour tab, or use **Pick white**.
- **The picture is flat.** Raise **Contrast** a little, or set **Black** lower.
- **The night photo is grainy.** Open **Detail** and raise **Luminance** noise reduction. Too much removes fine texture.
- **The colours are too strong.** Lower **Saturation**, or lower the look's **Intensity**.

Look at the photo at 100% (Z) before you judge sharpening or noise.

## The tabs

**Light** has **Exposure**, **Contrast** and **Brightness**, and under **High dynamic range** the **Highlights**, **Shadows**, **White** and **Black**. Highlights and Shadows change the bright and dark parts; White and Black set the ends of the range.

![The Light tab](../images/readme/photo-light.png)

**Colour** has:

- **White balance.** Choose the kind of light (**Auto**, **Day**, **Shade**, **Tung.**, **LED**, **Fluor.**), set **Kelvin** and **Tint**, or press **Pick white** (W) and click something that should be white or grey.
- **Colour balance:** wheels for shadows, midtones and highlights, and **Saturation**.
- **Colour warp:** drag a colour to move it. The pin tool's **Lock** holds a colour in place.

![The Colour tab](../images/readme/photo-colour.png)

**Curve** changes brightness with a curve you can shape, for all colours together or for red, green or blue.

**Detail** has **Sharpening** (amount, radius and the sharpening applied to the output) and **Noise reduction** (luminance, colour and detail). Noise is the grain that shows in dim light.

![The Detail tab](../images/readme/photo-detail.png)

**Lens** imitates how a lens draws light: **Default**, **Classic**, **Vintage**, **Petzval**, **Triplet**, **Sonnar** and **Detuned**, each with a short description. **Flares**, **Edges** and **Anamorphic** set how much. It is off until you raise a slider.

**RAW** shows the camera and profile, and holds the switches for how the raw file is read: **Neural demosaic**, **Highlight recovery**, **Lens corrections from camera** and **Chromatic aberration** (colour fringes). Under **Range**, **Highlights** moves the brightest tones the camera recorded, and **Low light** softens the noise near black.

Double-click a slider to reset it. Each card has a **Reset**.

## Choosing who makes the automatic values

Open **Preferences › Auto grading**. The row appears when Apple Intelligence is available, or Claude Code or Antigravity is installed. Without it, Default Auto is always used.

| Choice | What it does | Network |
|---|---|---|
| **Default Auto** | Sets exposure and white by a fixed rule and leaves the tone and colour values at 0. The same on every computer. | None. |
| **Apple Intelligence** | Apple's model on your Mac looks at the photo. | None. Nothing leaves the Mac. |
| **Claude Code** | A program you installed and signed in to yourself. Yellowmoon gives it a small copy of the photo (768 pixels on the long side) and instructions. | Claude Code sends them to Anthropic, or to the service you set it up to use, with your sign-in. |
| **Antigravity** | As Claude Code, with Google's program. This choice is experimental. | It sends them to Google, which may keep and review them unless you opt out. |

Yellowmoon itself makes no connection for any of these. The program you chose does. Yellowmoon asks before it first sends photos, in a dialog such as **Send photos to Claude Code?**. The original file, its name and its place on your disk are not sent. Answers from Claude Code and Antigravity can differ from one run to the next.

A provider can change exposure, highlights, shadows, black, contrast, warmth, tint, saturation and the colour of shadows and highlights, and only values still on Auto. Export waits for the answer. An exported file records which Auto was used.

If the chosen program cannot answer (not signed in, update needed, not working), the card says so and Default Auto is used. You can also write your own **Instructions** (up to 2,000 characters) and go back with **Reset to default**.

## Reference Grade

Reference Grade matches your photo to a picture you choose. It is a node, and needs Claude Code or Antigravity. See [Nodes](nodes.md#reference-grade).
