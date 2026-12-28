# The command line

`ym` does from Terminal what the app does, with the same results for the same files and settings. You do not need it to use the app.

Install it in **Preferences › Command-line tool**, or choose **Yellowmoon › Install Command-Line Tool…**.

## Help

```sh
ym --help
ym render --help
```

## Develop and export

Export every raw file in a folder:

```sh
ym render ~/Pictures/2026-10-04
```

Choose the look, format and size:

```sh
ym render ~/Pictures/2026-10-04 --look neutral --format jpeg --long-edge 3000 --out ~/Exports
```

Change one photo a little (half a stop darker, a set white balance) and name the result:

```sh
ym render DSC04204.ARW --exposure-offset -0.5 --wb 5200,4 --out ~/Exports --name '{name}_warm'
```

With no `--out`, files go to a folder next to the source folder, named after it with "export" at the end. Add `--recursive` to include subfolders.

Other useful options:

- `--preset NAME` applies a saved preset.
- `--settings FILE` uses a settings file.
- `--skip-existing` or `--overwrite` sets what happens to files already there.
- `--cpu` does not use the graphics card.
- `--auto-provider yellowmoon|apple|claude|agy` chooses who makes the automatic values. Naming `claude` or `agy` is your agreement to send photos for that run.
- `--auto-crop` crops and levels automatically.
- `--cfa-full` keeps the full size of a Quad Bayer DNG.

An album works as an input too: `ym render trip.ymalbum`.

## Look at a file

```sh
ym info DSC04204.ARW
```

It shows the camera, the profile, the lens, the exposure and what Auto would choose.

## Looks, presets and more

```sh
ym looks list
ym looks import ~/Downloads/looks.zip
ym presets list
ym film list
ym lenses list
```

`ym grade` matches a photo to a reference picture with Claude Code or Antigravity. See `ym grade --help`.

## Report a problem

```sh
ym doctor
```

It lists your graphics card, the camera profiles, the version and the app's folders. It contains no photos, file names, locations or look names.

## Exit codes

Useful in scripts: 0 all files done; 1 some failed; 2 the command was wrong; 3 a look is missing; 4 no usable graphics card (with `--require-gpu`); 5 no input files; 130 stopped by you.
