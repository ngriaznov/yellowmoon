# Nodes

The tabs change the whole photo. A **node** is one step of work on it, and you can add steps of your own, such as "brighten the face" or "blur the background". Press **Nodes** (N).

## The node view

The photo is on top and the graph is below it, in place of the filmstrip. You can still move to the previous or next photo.

The graph runs from **Input** (the raw file) through **Main** (the values of your tabs) to **Output** (the look). Click a node to show its controls on the right. The **Look** tab belongs to Output; **Lens**, **Detail** and **RAW** to Input; **Light**, **Colour** and **Curve** to Main. A photo with extra nodes says so on the other view, with an **Open nodes** button.

## Adding, order and switching off

Press **Add node**. A new node goes after the selected one, except Object Removal, which always goes right after Main. A photo can have up to 64 nodes.

- **Bypass** (B) switches a node off and on, so you can compare.
- **Delete**, or the Delete key, removes a node. Main cannot be deleted or moved.
- **Move earlier** and **Move later** (⌥← and ⌥→) change the order. Order matters: each node works on the result of the one before.
- The node's **More** menu also has **Rename**, **Edit note**, **Link picture to**, **Link key to** and **Remove link**. Double-click a name to rename it.

A node that is not connected to the output says **Not connected to the output.** and changes nothing.

## An example: a brighter face

1. Press **N** for the node view, select **Main**, press **Add node** and choose **Corrector**.
2. Open its **Mask** tab, press **Add mask** and choose **People** (or **Radial** and drag the oval over the face).
3. Press **M** to see where the mask is. Raise **Feather** if the edge shows.
4. On the node's **Light** tab, raise **Exposure trim** a little.
5. Press **B** to switch the node off and on, and compare.

## Masks and keys

A **mask** says where a node acts. White parts are changed, black parts are not. Open the node's **Mask** tab and press **Add mask**.

**Find** (worked out by models on your Mac):

- **Object:** click something in the photo, or draw a box around it. **Add point** and **Remove point** refine it.
- **Subject:** the main thing in the photo.
- **People:** each person.
- **Background:** what is out of focus.
- **Depth:** near or far. **Pick depth** and **Focus plane** choose the distance.

**Shapes:** **Linear** (a gradient), **Radial** (an oval with a soft edge) and **Brush** (paint where the node acts, with **Paint** and **Erase**, **Size** and **Hardness**).

**Keys** choose by the picture itself: **Colour range** and **Brightness range**.

Several masks can be combined. **Add** joins them; **Intersect** keeps only where they overlap. Each can also **Subtract**, be inverted or be switched off. Sliders such as **Feather** (soft edge) and **Grow** shape them. **Show mask** (M) draws the mask over the photo (**Overlay**) or on its own (**Mask only**). A **linked key** lets one node use another node's mask.

![The node view: a Corrector with an Object mask on a yellow poppy, shown as an overlay](../images/guide/nodes.png)

Masks are worked out from each photo. When you paste settings, Subject, People, Background and Depth are found again; Object masks arrive empty, to be clicked again.

## Corrector

Grades all or part of the photo. It has **Light** (with **Exposure trim**), **Colour** (temperature and tint, colour balance, warp), **Curve** and **Mask**.

## Film

Imitates a colour negative film, a print on paper and a scan.

- **Film:** choose a **Stock**, its **Exposure** and the **Strength**.
- **Print:** paper, print exposure and the printing lights. A slide film has no print.
- **Halation** (the glow around bright lights) and **Grain**: amount and size.

The stock names belong to their makers. The node is a simulation and is not endorsed by them.

## Face Refinement

Finds faces and gently retouches skin, under-eyes and teeth. **Same for all faces** keeps one set of controls; turn it off to set each face apart. **Protect** lets you paint over moles, freckles and scars you want to keep. It works on faces at least 200 pixels across that look towards the camera. It changes nothing until it finds a face.

## Colour Uniform

Pulls colours toward one colour, for example to even out skin or a wall. Press **Pick colour** and click the photo, then set how far **Hue**, **Saturation** and **Lightness** move toward it.

## Blur

**Soft**, **Lens** (a round or bladed aperture), **Motion** or **Zoom** blur. **Respect mask edges** stops colours from outside the mask bleeding in, so there is no glow around a sharp subject. Put a Background or Depth mask on it to blur only behind.

## Relight

Adds light to the scene: **Directional**, **Point**, **Spot** or **Fill**. Set where it comes from and how soft it is, and use **Show light** to see its reach. The strength and colour of the light are on the node's **Light** and **Colour** tabs. It does not cast shadows, and it does not light the sky. Auto and Reference Grade do not use it.

## Reference Grade

Matches the photo to a **reference picture**: a JPEG, PNG or TIFF at least 256 pixels on the short side. It needs Claude Code or Antigravity (choose one in **Preferences › Auto grading**).

Press **Choose reference…** (an **Image file…** or a **Photo in the strip**) and **Grade**. Yellowmoon asks first. The program receives the reference, small copies of your photo, pictures of masks and some measurements, several times per grade (up to seven). A grade has up to six rounds and can take up to half an hour. **Cancel** or Esc stops it.

Afterwards you can set the **Strength**, look through the **Rounds** and **Use this round**, or **Show nodes**. The result is a group of ordinary nodes; **Ungroup nodes** takes them apart. The rounds are kept until you close the photo.

![A photo graded to match a reference picture](../images/readme/reference-grade-result.jpg)

## Parallel, Layer, Splitter and combiner

These join several branches.

- **Parallel:** grade branches side by side. Their changes add up.
- **Layer:** blend one branch over another, with a **Mode** (such as Multiply or Lighten) and an **Opacity**.
- **Splitter and combiner:** split the picture into its red, green and blue channels, change them, and join them again.

They have no masks of their own.

## Object Removal

This node has [its own page](object-removal.md).
