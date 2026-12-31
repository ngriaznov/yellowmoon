# Object Removal

Object Removal takes away dust, marks and unwanted things. In the node view, press **Add node** and choose **Object Removal**. It goes right after Main. You mark what should go, and Yellowmoon fills the place from the picture around it. Your original file is not changed.

## Mark what to remove

The **Tools** card has three ways.

**Spot** is ready on a new node. It is for dust, pimples and small marks. Click the photo to place a spot; drag to set its size. **Add a spot in the middle** places one without the mouse.

**Brush** is for lines, wires and shapes. Paint over what should go. Hold ⌥ and drag to take part of the paint away. Hold ⇧ and drag to start a separate removal. Set **Size** and **Hardness**.

**Click object** is for a whole thing. Click it in the photo, or use **Box** to draw around it. ⌥-click takes a part away; ⇧-click starts a separate removal.

Esc switches the tool off. Click a tool to use it again.

## Three examples

**Dust on a sky.** Turn on **Show spots** so the dust stands out. With the **Spot** tool, click each mark and drag to fit it. Auto heals each one.

**A wire or a line on the road.** Choose **Brush** and paint along it, over the line only. If the result repeats or smears, switch the **Method** to **Fill** or **Heal** and compare.

**A mole or a pimple.** Put a **Spot** over it. The source is taken from skin. **Refresh** tries another patch, and **Grow** catches a soft edge. If you only want to soften skin, use a [Face Refinement](nodes.md#face-refinement) node instead.

## The list of removals

Each removal is a row in **Removals**. You can switch it off with the eye, or delete it. A photo can have up to 200.

![Object Removal: a post in the sea and a small rock have been removed; the panel lists the two removals](../images/guide/object-removal.png)

Each removal has its own **Method** under **Selected removal**:

- **Auto** chooses for you. A line below says whether it is healing, filling, or both.
- **Heal** copies a nearby patch and matches its tone. It suits dust, skin marks and thin lines on even or regular surfaces.
- **Fill** makes new content from the rest of the photo, using a model on your Mac. It suits larger things.

On faces, Yellowmoon copies from skin only, so it does not paste lips or hair onto a cheek.

## Change where it copies from

**Source** is **Automatic** to begin with. **Refresh** tries another source (there are eight). On the photo you can also drag the second outline to choose the source yourself (**By hand**). **Reset source** goes back.

## Grow and Edge

**Grow** makes the fix reach further past what you marked, or less far. Use it to catch a soft edge or a halo. Removals made with **Click object** start a little grown.

**Edge** sets how softly the fix blends in at its border.

## Grain

The fix gets grain that matches the photo's own noise, so it does not look smoother than its surroundings. There is nothing to set.

## Finding dust

Turn on **Show spots** in the **View** card. It makes small spots stand out on skies and plain walls; **Threshold** sets how much. To see the marked areas, use **Show mask** (M).

Sensor dust sits in the same place in every frame. Make your spots on one photo, then use **Copy settings** and **Paste** to carry them to the rest of the shoot. Check each one.

## What it cannot do well

- It does not find things on its own. You mark them.
- It does not remove an object's shadow or reflection by itself. Mark those too.
- It does not clone a patch exactly, without matching the tone.
- Large objects, or objects in front of detailed or unique things (faces, lettering, patterns with a particular order), may come out wrong. The filled part is invented from what is around it.
- It works with one photo, so it cannot use a second frame that shows what was behind.

Try the other method, press **Refresh**, change **Grow**, or remove the thing in smaller pieces.

## Messages

- **Nothing to copy from here. Mark a smaller area, or check that there is similar texture nearby.** On a face it reads **Nothing to copy from on this face. Mark a smaller area.**
- **This area is too big to remove. Mark a smaller part, or remove it in pieces.**
- **The removal model is missing. Reinstall the app.**
- **Click the object on this photo.** Object clicks belong to one picture and are not carried to another.

If a removal cannot be made, export stops with a message naming it. Mark a smaller area or delete it, and export again.

Albums keep your removals. Presets do not: a removal belongs to one place on one photo.
