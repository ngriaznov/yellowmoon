# 10 · Command line

The `ym` command: its commands, options, output, exit codes and the rules it follows. Crate `ym-cli` (binary `ym`), built with `clap` (derive) and `serde_json` output, with no Tauri dependency. The command is `ym` everywhere: the binary, the Homebrew cask, the link "Install Command-Line Tool…" creates, the help text, the docs and `ym doctor`.

The CLI is a second front end on the same core. A file rendered from the terminal matches the app's export byte for byte: same decoder, same automatic exposure and white balance, same looks, same export code (`ym_core::export::export_photo`, the one function that makes a file; the CLI drives the app's export queue). It is also the golden-image test harness. The CLI is thin: it parses, calls `ym-core` and prints.

## Commands

| Command | What it does |
|---|---|
| `ym render <files or folders…>` | Develop and export. Defaults match the app: automatic development and the user's default look. Flags change them for this run only. |
| `ym render -` | Read file paths from stdin, one per line (composes with `find`, `fd`, `xargs`). |
| `ym render <album.ymalbum>` | Render every photo of an album in album order with its stored settings; the flags and `--preset` go over them (*Albums*). |
| `ym info <file…>` | Metadata and automatic estimates without rendering, with what Auto grading did (`docs/19-apple-auto.md`, `docs/22-auto-providers.md`). `--suggest-crop[=ASPECT]` adds Auto crop's proposal (below). For a DNG it also prints a **Route** row ("Sony (registry)", "Sony (stand-in)", "Matrix" or "Own export"; `--json`: `route`, one of `sony_registry`, `sony_stand_in`, `matrix`, `own_export`, absent for an ARW), and the Profile row of a matrix-route file says "Matrices in the file" (`docs/38` §11, §29). An exposure field that is 0 or absent (a manual lens records an aperture of 0) is left out of the Exposure row and is `null` in the JSON, never "f/0". `--json`: `raw.cfa` is the Bayer order (`RGGB`, `BGGR`, `GRBG`, `GBRG`) for a Bayer mosaic, and also for an ARW without a mosaic, as before; a DNG with another layout names it (DN-18): the colour letters (R, G, B, C, M, Y, W) of its smallest repeat, row by row with `/` between rows (an X-Trans file has six rows of six), `mono` for one plane, `none` for LinearRaw. For a RAF (`docs/39` section 5) the Image row and `raw.decode` say the compression (`raf_uncompressed`, `raf_lossless`, `raf_lossy`), `raw.cfa` the mosaic, the route is `fujifilm_registry` or `fujifilm_stand_in`, and the card sentence, lens line, dynamic range and exposure offset are printed (`--json`: `camera.note`, `camera.lens_corrections`, `raf.dynamic_range_percent`, `raf.exposure_offset_ev`). |
| `ym info <album.ymalbum>` | List an album's photos (name, path, picked, found, fingerprint) and the versions that wrote it, and the estimates of each photo found (*Albums*). |
| `ym grade <photo> --reference <picture> [--auto-provider claude or agy] [--settings <file>] [--node <id>] [--out-settings <file>] [--json] [--cpu]` | Reference Grade from the command line: grade one photo against a reference picture with the person's own Claude Code or Antigravity, and write the settings (*`grade`*). |
| `ym presets list [--json]` | The saved presets with their groups and looks (*`presets`*). |
| `ym presets save <name> --from <file> [--groups look,light,…] [--replace]` | Save a preset from a settings file, or from a JPEG, TIFF, PNG or DNG that Yellowmoon exported. |
| `ym presets import <file.ympreset…> [--replace]` | Add preset files to the saved presets. |
| `ym presets export <name> <file.ympreset>` | Write a saved preset to a file, over one that is there. |
| `ym presets remove <name>` | Move a saved preset to the Trash. |
| `ym looks list` | Built-in and imported looks, with ids, names, groups, libraries, inputs, and which is default. |
| `ym looks import <zip or folder or .cube or look file…> [--input logc4 or logc3 or logc3-rec709]` | The wizard's importer without the UI: same library folder, recognition rules and checksums. Sources are zips, folders, `.cube` files and ARRI Look Files (`.alf4`, `.alf4c`, `.aml`). `--input` answers the generic question for non-ARRI `.cube` files; look files say what they expect and ignore it. |
| `ym looks verify` | Re-hash every imported look; report missing or changed files. |
| `ym looks default <look>` | Set the default look. |
| `ym looks bake <look.json> [--preview <ARW>…] [--out <dir>]` | Developer tool for the Signature look: bake to a 33-point LUT and render a contact sheet. |
| `ym lenses list [--json]` | The seven lenses `--lens` knows, with ids, names, lines, starting amounts and design sources (`docs/21-lens-character.md`). |
| `ym film list [--json]` | The film stocks and papers a Film node of a `--settings` file can name, with ids, kinds, ISO numbers and matching papers, and the credit line of the film data (`docs/24-film.md`). |
| `ym doctor` | GPU (name, backend, limits), the graphics policy and the stages it runs, the memory budgets, runtime chosen, each Auto provider's state (Apple Intelligence, Claude Code, Antigravity), where `claude` and `agy` were found and which model answers, model weights and hashes, profiles and versions, imported looks count, preferences path, version. For bug reports. `ym doctor --bench FILE.ARW` times the render path on one photo instead. |
| `ym --version` | Version, pipeline version, git SHA: `ym <version> (pipeline <pipeline version>, <sha>)`. |

Global options: `--quiet` (`-q`, only errors on stderr) and `--verbose` (`-v`, stages, timings and notes on stderr; `ym render -v` ends with "Ledger peak: {n} bytes ({m} MiB).", the memory ledger's peak, the number the `memory-8gb` CI job compares with the process's peak memory, `docs/13`; and the technical `detail` of a failed file or write); the two exclude each other.

Folders are walked for `*.ARW`, `*.DNG` and `*.RAF` (case-insensitive). `--recursive` walks subfolders.

**Removing photos is app-only.** Removing a photo from the filmstrip, and its Undo (`docs/11-ui.md`, Removing photos), belong to the app's session, which lasts while the person works. `ym render` opens the photos it is given, develops them and exits, so it has no removal and no flag for it: to leave a photo out, leave it out of the command.

## `render` options

The options mirror the app's controls and are grouped as in `ym render --help`. Anything not given uses the automatic value or the user's preference. Numeric options are checked against the ranges below: a value outside a range is a usage error (exit 2), never a quietly clamped value (a settings *file* is different, see Settings).

### Where the flags land

**A photo's settings are a graph of nodes** (`docs/23-nodes.md`, `docs/01` *DevelopSettings*): the Input, node 1 (Main, the first corrector) and the Output of every photo, and any other nodes a settings file adds. There are **no new flags** and none was removed: **each settings flag sets one field of one node**, as a node patch (`docs/23` §3.7), applied on top of the photo's settings and of `--settings`. The table lists every flag of `RenderArgs` that touches the settings; `crates/ym-cli/tests/docs.rs` checks it against `cli.rs` and the help.

| Flag | Node | Field it sets |
|---|---|---|
| `--exposure auto or <EV>` | Input | `exposure` |
| `--exposure-offset <EV>` | Input | `exposure`, as `Manual(EV_auto + offset)` per photo |
| `--wb auto or <K>[,<tint>]` | Input | `white_balance` |
| `--light <preset>` | Input | `light_source` |
| `--lens <lens>`, `--flares`, `--edges`, `--anamorphic` | Input | `lens` (`kind`, `flares`, `edges`, `anamorphic`) |
| `--nr auto or <L>,<C>,<D>` | Input | `noise_reduction` |
| `--sharpen auto or <amount>,<radius>` | Input | `sharpen` |
| `--rolloff <highlights>,<low-light>` | Input | `rolloff` |
| `--no-neural` | Input | `decode.neural_demosaic` = false |
| `--no-highlight-recovery` | Input | `decode.highlight_recovery` = false |
| `--no-lens` | Input | `decode.lens_corrections` = false |
| `--no-ca` | Input | `decode.chromatic_aberration` = false |
| `--auto-crop[=<aspect>]` | Input | `crop` (the proposal's angle and first frame; `orientation` stays as the file has it; a perspective correction of `--settings` stays with its angle, and the frame lies inside the corrected photo) |
| `--contrast auto or <N>` | Main (node 1) | `grade.contrast` |
| `--brightness <N>` | Main | `grade.brightness` |
| `--highlights auto or <N>`, `--shadows auto or <N>`, `--black auto or <N>` | Main | `grade.highlights`, `grade.shadows`, `grade.black` |
| `--white <N>` | Main | `grade.white` |
| `--saturation auto or <N>` | Main | `grade.saturation` |
| `--look <look>` | Output | `look` |
| `--intensity <0–100>` | Output | `look_intensity` |
| `--output-sharpening <0–200>` | Output | `output_sharpening` |
| `--settings <file or ->` | the whole graph | replaces the photo's settings wholesale (*Settings*) |

The other options are not settings and touch no node: `--profile` forces the camera profile of the run, and the Output and Run groups (`--format` … `--overwrite`, `--jobs`, `--cpu`, `--require-gpu`, `--auto-provider`, `--apple-auto`, `--auto-instructions`) say how the files are written and who grades; the Auto providers write Auto's values of the Input and Main only (`docs/23` §3.2). `--display` was removed (below). The flag help in `--help` is unchanged flag by flag; its closing paragraph says which nodes the flags set (*The help text*).

### Photos

| Option | Values | Notes |
|---|---|---|
| `<files or folders>` | paths, or `-` | `-` is replaced by the paths on stdin |
| `--recursive` | flag | walk the subfolders of folders too |

### Look and display

| Option | Values | Notes |
|---|---|---|
| `--look <look>` | full id (`builtin:neutral`), its slug after the colon (`neutral`), or the display name, case-insensitive | ambiguous: exit 2 listing the matches; missing: exit 3 |
| `--intensity <0–100>` | percent | default 100 |
| `--preset <name or file>` | a saved preset's name (any case, exactly, then as a prefix), or the path of a `.ympreset` file; repeatable | layered after `--settings` and before the flags: each preset in the order given sets the fields of its groups, and a flag always has the last word. No match exits 3, several matches exit 2 and list them, a file that is not a preset exits 2, all before a photo is opened. A look the library lacks is a warning on stderr and the rest applies (exit 0). `--json` adds `presets` to each photo's record (*`presets`*) |
| `--settings <file or ->` | a JSON graph of nodes, the `ym:Settings` form (`docs/23` §3; the `ym:Settings` of an export's XMP is one) | covers everything the flags can't: **the other nodes, their trims, grades, masks and the links between them**, colour balance (`{ "kind": "auto" }` puts a shadows or highlights wheel of Main back to Auto), colour warp (`{ "pins": [...] }` in a node's `grade`; a pin names its `source` and may leave out the rest: `target`, `locked`, `range`, `shadows`, `highlights`, `pivot_ev`, `exposure_ev` and `saturation`, −1 to 1, 0 by default; `docs/01`, `docs/02` C9b), curve, crop, orientation, white pick. Flags given alongside it override it. A file with several photos' settings is an object keyed by file name. A file in the form of Yellowmoon 0.1 is refused (*Settings*) |
| `--auto-crop[=<aspect>]` | `original` (the default), `free`, `1:1` or `square`, `4:5`, `16:9` | crops each photo as the Crop panel's Auto does (`docs/20-auto-crop.md` §8): the proposal's straighten angle and first frame for the aspect, at the photo's orientation, with `auto: true`; the whole photo at 0° is no crop. Replaces a crop from `--settings`, except its perspective correction and that correction's Straighten angle (`docs/40` section 3). |

### Light

| Option | Values | Notes |
|---|---|---|
| `--exposure auto or <EV>` | absolute EV −4…+4, or `auto` | conflicts with `--exposure-offset` |
| `--exposure-offset <EV>` | stops | added to each photo's automatic exposure: resolved per file to `Manual(EV_auto + offset)`, so there is no extra settings field. It is relative to the photo's *served* automatic exposure (`auto.input.exposure_ev` in the JSON: the burst median when the photo has neighbours, `docs/02-colour-pipeline.md`). When automatic exposure plus offset passes the limit of 4 EV, the exposure is limited to it and a warning names the photo |
| `--contrast auto or <N>` | −100…100, or `auto` | `auto` is the photo's Auto value: 0, or the value the provider chose (`docs/19-apple-auto.md` section 5); it is the default, and it puts back a value a `--settings` file set by hand. A number is a manual value. Bends the tones around mid grey and keeps black and the top code value (`docs/02-colour-pipeline.md` C9) |
| `--highlights auto or <N>`, `--shadows auto or <N>`, `--black auto or <N>` | −100…100, or `auto` | as `--contrast`: `auto` is the photo's Auto value, 0 or the value the provider chose, and the default. The shadows and highlights colour-balance wheels take Auto in a `--settings` file (`{ "kind": "auto" }`) |
| `--brightness <N>`, `--white <N>` | −100…100 | |

### Colour

| Option | Values | Notes |
|---|---|---|
| `--wb auto or <K>[,<tint>]` | 2000–11000 K, tint −50…50 | `--wb 5200` without a tint keeps the automatic tint (the semantics of moving the Kelvin slider, `docs/01-architecture.md`) |
| `--light auto or day or shade or tungsten or led or fluorescent` | | light preset instead of the estimated light: day 5500 K, shade 7500 K, tungsten 3200 K; LED and fluorescent at the estimated colour. `auto` clears a preset a settings file chose |
| `--saturation auto or <N>` | −100…100, or `auto` | as `--contrast`. Scales colour about each pixel's luminance (`docs/02-colour-pipeline.md` C9): more makes colours stronger, less makes them greyer, and brightness and neutrals stay |

### Lens

The Look tab's Lens card (`docs/21-lens-character.md` §1 and §8). They are the `lens` field of the **Input** node (`{ kind, flares, edges, anamorphic }`), which `--settings` takes too.

| Option | Values | Notes |
|---|---|---|
| `--lens default or classic or vintage or petzval or triplet or sonnar or detuned` | case-insensitive; `ym lenses list` shows them | the lens. Flares and Edges take the lens's starting amounts (`ym lenses list`) unless `--flares` or `--edges` is given, as when the lens is chosen in the card; Anamorphic stays as it is. Needs the lens data (`data/lenses`): without them it is a usage error (exit 2) |
| `--flares <0–100>`, `--edges <0–100>`, `--anamorphic <0–100>` | amounts | Flares (glow, veiling glare, ghosts, starbursts), Edges (softness, darkening, fringes, distortion) and Anamorphic (an anamorphic attachment: taller bokeh that takes the lens's own swirl and cat's-eye shapes, streaks, the bend). Without `--lens` an amount changes that amount of the lens in the settings (the Default lens, or the settings file's). All three at 0 is no lens, whatever the lens is. Today the amounts are recorded in the settings (`ym:Settings`) and the stages that draw them arrive with `docs/21` |

### Detail

| Option | Values | Notes |
|---|---|---|
| `--nr auto or <L>,<C>,<D>` | 0–100 each | luminance, colour and detail strengths |
| `--sharpen auto or <amount>,<radius>` | amount 0–300, radius 0.3–2.5 px | capture sharpening (R8) |
| `--output-sharpening <0–200>` | percent, default 100 | Detail › Sharpening › Output (`docs/algorithms/04-output-sharpening.md`): sharpens JPEG, TIFF and PNG files at the size they are written, right after the resize. 0 is off and leaves the bytes of an export without the stage. A DNG is never sharpened: `--output-sharpening` and `--sharpen` with `--format dng` are warned about and ignored, because a DNG carries no capture sharpening either (`docs/09-export.md`). It is the field `output_sharpening` of the **Output** node |

### RAW

| Option | Values | Notes |
|---|---|---|
| `--no-neural` | flag | the classical demosaic instead of the learned one |
| `--no-highlight-recovery` | flag | switch highlight reconstruction off |
| `--no-lens` | flag | switch the lens corrections (vignetting, distortion) off |
| `--no-ca` | flag | switch the chromatic-aberration correction off |
| `--rolloff <highlights>,<low-light>` | 0–1 each, default 0.6,0.5 | RAW › Range (`docs/02-colour-pipeline.md` C7). Highlights is the **highlight range**: where the camera's clipping point lands, from where it was recorded (0) to white, the clip of an ALEXA at EI 800 (1); mid grey and everything under the knee two stops below the clip never move. Low light is the toe near black |
| `--profile <id>` | camera profile id, e.g. `sony-ilce-7rm4` | forces a profile, for comparisons |

### Output

| Option | Values | Notes |
|---|---|---|
| `--format jpeg or tiff or png or dng` | `jpg` and `tif` are accepted | default from the preferences, else jpeg. The help text of `dng` is "DNG with the look baked in. Apps other than Adobe's show the stored linear image darker until their own exposure handling is applied. With a look that includes its own display rendering, the DNG is close to, not the same as, the picture you see." The second and third sentences are `ym_export::dng::OTHER_APPS_NOTE` and `ym_export::dng::OWN_DISPLAY_NOTE`, used word for word by the Export panel's DNG paragraph; tests compare both with the constants (`docs/09-export.md`) |
| `--quality <50–100>` | JPEG | default 92 |
| `--bits 8 or 16` | TIFF, PNG | default 16 |
| `--compression none or lzw or zip` | TIFF | default zip |
| `--colour-space srgb or p3 or rec2020` | alias `--color-space` | default srgb; not for DNG |
| `--long-edge <px>` | 16–65535 | scales so the long edge has this many pixels, never enlarges; not for DNG |
| `--out <dir>` | | default: `<source folder> export` |
| `--name <template>` | `{name}`, `{look}`, `{date}`, `{seq}`, `{camera}` | default `{name}_{look}` |
| `--skip-existing` or `--overwrite` | | default keeps both (" 2" suffix). Both look at the files that were there **before the run**: a name that an earlier photo of the same run has already written is always numbered, whatever is chosen (two folders that both hold `DSC00001.ARW`, or `--name {date}` with no `{seq}`), and the run says so once in a note. The two options exclude each other |

An option that does not apply to the format (`--quality` with PNG, `--long-edge` with DNG) is a warning and is ignored.

### Run

| Option | Values | Notes |
|---|---|---|
| `--jobs <n>` | 1–64 | photos read and analysed at the same time; the export itself renders one photo at a time |
| `--cpu` | | render on the CPU only and open no graphics device. The golden images are made this way (`tools/golden` passes it). Beats `YELLOWMOON_GPU`; with `--require-gpu` it is a usage error (exit 2) |
| `--cfa-full` | | read a DNG block mosaic (Quad Bayer and larger) at full resolution; without it each block is averaged into one photosite (`docs/38` §24). A decode option, not a setting: it sets no node |
| `--require-gpu` | | exit 4 if no usable GPU opens at the start, instead of falling back to the CPU; with it, a GPU error on a photo fails that photo (kind `gpu`) instead of re-rendering it on the CPU. Same as `YELLOWMOON_GPU=require` |
| `--auto-provider yellowmoon, apple, claude or agy` | | Who grades each photo for this run (`docs/22-auto-providers.md`; any case): `yellowmoon` is Default Auto (the rule), `apple` Apple's on-device model on a Mac with Apple Intelligence, `claude` the Claude Code installed on this computer, `agy` the Antigravity (`agy`) installed on this computer. They set Auto's exposure, highlights, shadows, black, contrast, warmth, tint, saturation and the colours of the shadows and highlights. Default: the app's setting (`auto_provider` in the preferences) where that provider is available and, for `claude` and `agy`, where the consent saved in the app allows it; otherwise `yellowmoon`. **Naming `claude` or `agy` is the consent for this run** (never saved): it sends a 768 px picture of each photo and the instructions to that service through the installed program, which makes its own connection; `ym` itself makes none. Answers from them can differ from run to run. Also on `ym info` |
| `--apple-auto on or off` | | An alias: `on` is `--auto-provider apple` (`docs/19-apple-auto.md`, below), `off` is `--auto-provider yellowmoon`. Giving both is a usage error (exit 2). Also on `ym info` |
| `--auto-instructions <file>` | UTF-8 text, at most 2000 characters | the instructions the chosen provider reads for this run, instead of those saved in Preferences (`apple_auto_instructions`, `docs/19-apple-auto.md` section 2). The file's final line break is not part of them; an empty file is the default instructions. A file that cannot be read or is too long is a usage error (exit 2). `--apple-auto-instructions` is the same option under its old name; giving both is a usage error. Also on `ym info` |

## Inputs

`-` among the inputs is replaced by the paths on stdin (blank lines and a trailing carriage return are dropped). `--settings -` also reads stdin, and giving both is a usage error.

Folders are walked by the rules of `Session::open`: `*.ARW`, `*.DNG` and `*.RAF` in any case, names starting with a dot ignored (macOS leaves `._DSC0001.ARW` on exFAT cards), other files ignored, one level unless `--recursive`. Photos are developed and exported in the order a session lists them (by absolute path, ignoring case), each file once.

A photo that could not be written has `error.kind` `disk_full` (the disk or the quota is full), `destination` (the folder is read-only, is not there, or may not be written) or `write` (anything else), and `error.message` is the `ym` sentence of `docs/09` (Write errors), which names the folder by its full path and the option to change; the operating system's own text is `error.detail` (and, with `-v`, a second stderr line), never part of the sentence. The exit code is 1.

A file that is deleted, cut short or replaced after `ym` opened it (a long run on a card that is pulled, `docs/26` H-04) fails that photo only, before it is read again: `error.kind` `io` when it happens while the photos are being developed (`detail` "the file changed after it was opened", or the one of the `NotFound` error), `decode` when it is the export that reads the file again, `error.message` the `NotFound` sentence of `docs/04` or "This file changed after it was opened. Remove it from the filmstrip and open it again." The other photos go on and the exit code is 1.

A `disk_full` or `destination` failure **stops the run** at that photo (H-06, `docs/09` Queue): the photos after it are not decoded or rendered. stderr then has the one error line (the sentence above, once, not once per photo) and "Stopped after {k} of {n}. {n − k} not exported." (`k` counts the files written or skipped before the stop, `n` the photos of the run that were being exported; the photo that hit the failure is among the `n − k`), and the exit code is 1 as for any failed file (the owner's default, `docs/STATUS.md` question 44: a script that needs to tell "the disk is full" from "one file was bad" reads the `stopped` event). With `--json`, after the error object of that photo, one more line: `{"event":"stopped","kind":"disk_full","exported":k,"not_tried":m}` (`kind` is `disk_full` or `destination`; `m` is the number of photos after the failing one). A run without a stop has no such line.

**A warning before the run (H-07).** When the free space of the destination is under 1.35 times the size estimate (`docs/09` Queue), `ym render` prints once on stderr, before the first photo, "Warning: This export needs about {size} and {free} is free in {folder}. It may stop part way." (`{folder}` is the full path of the first photo's destination; `--quiet` hides it like any warning) and carries on. With `--json` it also writes one line to stdout before the first photo's record: `{"event":"low_space","estimate_bytes":n,"free_bytes":n,"folder":"…","message":"…"}`. A run with room has no such line. It never changes the exit code. Stale `.yellowmoon-*.tmp` files (older than 24 hours) in the destination are removed when the run starts (`docs/09`).

A path the user named that cannot be a photo (it does not exist, or is not an ARW, DNG or RAF file) is reported as an error (`kind` `not_found` or `not_arw`) and counts as a failure, but when no raw file is left to render at all the exit code is 5. A folder that exists but cannot be read (no permission, a drive that went away; a subfolder under `--recursive` too) is an error of `kind` `unreadable` ("Yellowmoon can't read the folder {name}. Check that it is still there and that you may open it, then try again."; on macOS with the privacy block, the sentence that names System Settings), one per folder, and it is not "no input": with nothing left to render the exit code is **1**, and the "No raw files were found" line is not printed. `ym info` takes files only, so it has no folder to read. For a file that exists but cannot be read, `message` is one of the catalogue sentences of `docs/04` (Errors) and `error.detail` carries the technical cause (the damage or the I/O error); with `-v` the detail is also printed on stderr after the message. The `kind` of such a file is the one of the decode error (`corrupt`, `io`, `not_arw`, `arq`, `unsupported`), also for a file whose directories read fine but whose raw data is cut short; the old `decode` kind is gone for a file that was refused when it was developed. (`decode` remains the kind of a photo whose file the export could no longer read, above.) `analysis` is for a photo that decoded and was then refused by the automatic estimates (not a raw-file problem).

## Settings

1. The photo starts as the session opens it: automatic development and the effective default look (the default graph: Input → Main → Output, `docs/23` §3.1).
2. `--settings` replaces that wholesale. The file is read over the default graph like `DevelopSettings::from_json`, so it may hold only what it changes (the nodes it names, partially); unknown fields are an error; out-of-range numbers are limited and a warning names the fields (as `<node>.<field>`, for example `1.grade.contrast`).
3. The options are applied as node patches (*Where the flags land*).

### The node-first form

A settings file is `{ "nodes": { "items": [ … ], "links": [ … ] } }`. The items are the nodes: **`"input"`** (the raw, light and framing fields: `exposure`, `light_source`, `white_balance`, `white_pick`, `rolloff`, `decode`, `noise_reduction`, `sharpen`, `lens`, `crop`, `orientation`), **`"output"`** (`look`, `look_intensity`, `output_sharpening`) and the numbered nodes: the correctors, **1** (Main) and any others (`name`, `bypass`, `pos`, `trim`, `grade`, `masks`; the grade has the fields `contrast`, `brightness`, `highlights`, `shadows`, `white`, `black`, `color_balance`, `saturation`, `color_warp`, `curve`), and **Film nodes** (`"kind": "film"`: `name`, `bypass`, `pos`, `film`, `print`, `halation`, `grain`, `strength`, `masks`; `docs/24-film.md` §4.5). From milestone X (`docs/25-mixers.md` §2) the numbered nodes also include the **mixers** (`"kind": "parallel"`: `name`, `bypass`, `pos`; `"kind": "layer"`: those and `mode`, `opacity`), each with the inputs `picture.1` to `picture.N` (N at most 8, numbered from 1 with no gap) and one `picture` output, and the **Splitter** and **Combiner** (`"splitter"`, `"combiner"`: `name`, `pos`), whose channel ports are `red`, `green` and `blue`; two example files are below (*Mixers, splitters and combiners*). From milestone S (`docs/27-skin-retouch.md`) the numbered nodes also include the **Face Refinement** node (`"kind": "face_refinement"`: `name`, `bypass`, `pos`, `same_for_all`, `all`, `faces`, `protect`, `masks`; *Face Refinement nodes* below). From milestone U (`docs/32-color-uniform.md`) the numbered nodes also include the **Colour Uniform** node (`"kind": "color_uniform"`: `name`, `bypass`, `pos`, `target`, `compress`, `masks`; *Colour Uniform nodes* below). From milestone B (`docs/33-blur.md`) the numbered nodes also include the **Blur** node (`"kind": "blur"`: `name`, `bypass`, `pos`, `type`, `soft`, `lens`, `motion`, `zoom`, `respect_mask_edges`, `masks`; *Blur nodes* below) and the **Relight** node (`"kind": "relight"`: `name`, `bypass`, `pos`, `trim`, `grade`, `light`, `masks`; *Relight nodes* below). From milestone OR (`docs/37-object-removal.md`) the numbered nodes also include the **Object Removal** node (`"kind": "removal"`: `name`, `bypass`, `pos`, `removals`; *Object Removal nodes* below). The numeric Reference Grade node of the 0.2.5 betas is gone; a file that holds one is read without it (*A Reference Grade node of the 0.2.5 test versions* below). A file with these nodes is read, checked and rendered like any other. Every field has the name and the type it always had in `ym:Settings`; it has moved into its node. The fixed three need not be listed, a listed node may be partial, and `links` left out are the default links (Input → Main → Output). The full rules, the ranges and the Auto rule (**only node 1 can be Auto**; in another corrector Auto reads as a manual 0) are `docs/23` §3.

The Input's `crop` may hold `perspective` (`{ "vertical_deg", "horizontal_deg", "amount", "aspect", "lines" }`, `docs/40` section 4); rendering reads the four numbers and not the lines.

A complete small file: the Input's exposure at +0.3 EV, Main's contrast at 20, a second corrector, Sky, with a Linear mask and a cooler trim, and the Output's Neutral look at 80 %:

```json
{
  "nodes": {
    "items": [
      { "id": "input", "exposure": { "kind": "manual", "ev": 0.3 } },
      { "id": 1, "grade": { "contrast": { "kind": "manual", "value": 20 } } },
      { "id": 2, "kind": "corrector", "name": "Sky", "pos": [1, 0],
        "trim": { "temperature": -18, "tint": 4 },
        "masks": { "invert": false, "items": [
          { "kind": "linear", "center": [0.5, 0.2], "angle_deg": 4, "feather": 0.25 } ] } },
      { "id": "output", "look": "builtin:neutral", "look_intensity": 80 }
    ],
    "links": [
      { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
      { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
      { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
    ]
  }
}
```

A new node (id 2) needs its `kind`; because it is new, `links` must link it (a node nothing links to is kept and does nothing). The `ym:Settings` of an export's XMP (`docs/09`) holds a photo's settings in this form, written in full, and feeding them back with `--settings` reproduces the file.

**One document for every photo, or one for each.** A settings file whose only key is `nodes` (or that is empty) is one document for every photo. One whose keys are all names of ARW files (`DSC00001.ARW`, in any case) is an object keyed by file name: each value is a document in the form above, matched exactly, else ignoring case, else by absolute path; a photo without an entry is developed automatically, and an entry that names no photo is a warning:

```json
{
  "DSC04204.ARW": { "nodes": { "items": [ { "id": "input", "exposure": { "kind": "manual", "ev": -0.3 } } ] } },
  "DSC04213.ARW": { "nodes": { "items": [ { "id": "output", "look": "builtin:neutral" } ] } }
}
```

A file that mixes the two is a usage error, and so is a key that is neither (a misspelt `nodes` with an object as its value would otherwise pass for a photo's file name and change nothing). All of it is checked before any photo is opened, so a typo costs nothing.

**Masks that are drawn (from 0.2.0).** A Brush row is a list of strokes, drawn into a mask with Grow, Feather and Refine edges after it (`docs/23` §3.3, `docs/algorithms/06` §5). A stroke's points are in the photo frame (fractions of its width and height from the top left, `docs/23` §3.6), its `size` is the brush's diameter as a fraction of the photo's long edge, `hardness` is 0 to 1 and `erase` takes away what the strokes before it painted; Grow (−1 to 1), Feather and Refine edges (0 to 1) are fractions of the long edge too. This row paints a soft stroke across the photo, takes a round hole out of it, and then grows it a little, softens it and pulls its edge to the picture's:

```json
{ "kind": "brush", "mode": "add", "grow": 0.2, "feather": 0.3, "refine": 0.5,
  "strokes": [
    { "size": 0.12, "hardness": 0.4, "erase": false, "points": [[0.15, 0.6], [0.45, 0.4], [0.8, 0.55]] },
    { "size": 0.04, "hardness": 1, "erase": true, "points": [[0.45, 0.4]] } ] }
```

The strokes are drawn in the order they are listed into a plane of 2048 pixels on the long edge, and the plane is taken to the picture being made (a fit view, a thumbnail, an export: sizes are fractions of the long edge, so one setting looks the same at every size), so `ym` and the app write the same bytes for the same file. A Brush row is a row of the node's `masks` like any other (`mode`, `invert`, `enabled` and `opacity` apply).

**Masks that are found from blur (from 0.2.0).** A Background row selects what is out of focus: `{ "kind": "background", "level": 0.5, "softness": 0.5, "feather": 0, "grow": 0, "refine": 0.5 }` (all five fields are optional and these are their defaults). `level` (0 to 1) says how much of the photo counts as background: at 0.5 the edge falls where the photo's blur map itself decides (`P = 0.5`), a higher level lets more count and a lower one only what is strongly out of focus; `softness` (0 to 1) widens the ramp of the edge; `feather`, `grow` and `refine` act after it as for a Brush row (`docs/algorithms/06` §5.4). The blur map is made from the photo itself, once per run and per photo (the learned model of the lens's bokeh, `docs/21` §7, or the classical detector when it cannot run), so `ym` makes no network access and needs no extra file, and it is the same map the lens's Anamorphic uses. The map is made from the raw group, so it does not move when the lens sliders do. A photo that is sharp everywhere gets an empty Background mask. `ym` and the app write the same bytes for the same file.

**The form of Yellowmoon 0.1 is refused.** Until 0.1.x a settings document was flat: `{ "look": "builtin:neutral", "contrast": … }`, with every field at the top level. Settings were never saved in 0.1 (they lived in the session, and the only copies were the XMP of an exported file), so there is nothing to carry over, and the core reads only the node-first form. A file whose keys are all fields of the 0.1 form is a usage error (exit 2, before any photo is opened) with this sentence:

> This settings file is in the old form of Yellowmoon 0.1. Settings are now a graph of nodes: `ym render --help` shows the new form.

`crates/ym-cli/tests/docs.rs` compares this sentence with the code's and with `docs/23` §3.12.

**Graph rules.** A file that breaks one (a cycle, a link between ports of different types, two links on one input, no link or two to the output, Main not linked to the input, an unknown node kind, a node or link that does not exist, a field the node's kind does not have, more than 64 nodes) is refused for that file (exit 2, before any photo is opened) with the plain sentence of `docs/23` §3.5, after the words "The settings file can't be used:" (for example "The settings file can't be used: Node 1, Main, must take its picture from the input."; a field or a mask kind the core does not know reads "The settings file can't be used: The settings can't be read: unknown field `bogus`, …"), and **a file with a node kind this version does not know is refused with "This settings file has a node of a kind (“outside”) that this version of Yellowmoon does not have. Update Yellowmoon."** (A mixer's own rules, numbered inputs with no gap and at most 8, are `docs/25-mixers.md` §2.3.) **Sanity bounds** on what a file may hold, so that a broken or hostile file cannot hang `ym` or use all its memory: 64 nodes, 64 masks in a node, 100,000 brush points in a mask, 256 points in an Object mask; a number outside a range is limited and a warning names the field, as for any field. A hand-written graph may hold key links and branches; `ym` renders them as the app does.

**Masks that are found from clicks (from 0.2.0).** An Object row selects the object under the person's clicks, found by SAM 2.1 small (`docs/23` §4.4, `docs/algorithms/06` §6). Every field but `kind` is optional (`points` are `[x, y, positive]` in the photo frame, at most 256, `box` is `[x0, y0, x1, y1]` or `null`, and `feather`, `grow` and `refine` act after the model as for a Brush row):

```json
{ "kind": "object", "points": [[0.52, 0.41, true], [0.6, 0.55, false]], "box": [0.4, 0.3, 0.7, 0.6],
  "feather": 0, "grow": 0, "refine": 0.5 }
```

A click on the object is positive, a click on a part to take away is negative, and the model reads the points and the box together. A row with no point and no box selects nothing (the node changes nothing). `ym` makes the mask itself, from the stored points, at export time: it makes the picture the model reads (the Input's picture, with the Neutral look and no node's grade, no output sharpening, no crop and no turn: `docs/algorithms/06` §5.7), runs the encoder once for the photo (about 4 seconds on four cores, 2 to 5 on Apple silicon) and the decoder once for each distinct set of points and box, so the same file gives the same mask on every run and every machine, and **the app writes the same bytes** (the app's click stores exactly the points the file holds). The weights are `data/models/sam2/` of the shipped data folder; `ym` makes no network access. Without them an Object row is the `mask` error below.

**Masks that Apple's Vision finds (from 0.2.0).** A Subject row selects the main thing in the photo and a People row each person: `{ "kind": "subject", "feather": 0, "grow": 0, "refine": 0.5 }` and `{ "kind": "people", … }` (every field but `kind` is optional and these are the defaults; `feather`, `grow` and `refine` act after Vision as for a Brush row). They are made by Apple's Vision framework, **on a Mac only** (`VNGenerateForegroundInstanceMaskRequest` and `VNGeneratePersonInstanceMaskRequest`, macOS 14 or later, run on this Mac, nothing sent anywhere): `ym` makes the Input's picture (the one the Object mask reads: the photo frame, the Neutral look, no node's grade, no output sharpening, 8 bits, sRGB, 1024 px on the long edge), hands it to Vision and takes **the union of all the instances** as the row's mask (`docs/algorithms/06` §5.3). A photo in which Vision finds no subject, or no person, gets an empty mask: the row selects nothing and the node changes nothing (the app's row says "Nothing found"). `ym` asks the computer once per run whether it can run each request (each is tried on a 64 × 64 picture) and makes each mask once per photo, at export time, so the app, which makes its own at export time too, **writes the same bytes on the same Mac**. Vision may answer differently on another macOS version, so the same file can differ between two Macs; Linux and the golden images do not cover it. Where the computer cannot run a request the row is the `mask` error below.

**Masks that are found from depth (from 0.2.2, milestone D).** A Depth row is a gradient over the distance in the photo, from a depth map that a small model, Depth Anything V2-Small, makes from the photo itself (`docs/23` §4.8, `docs/algorithms/06` §5.8 and §8): the mask is full at the nearest part of the photo and fades to none at a far limit, as Resolve's depth map mask does. `{ "kind": "depth", "far": 1, "feather": 0, "grow": 0, "refine": 0.5 }` (every field but `kind` is optional and these are the defaults). `far` (0.02 to 1; a value outside is held to it) is a place in the photo's depth order, 0 the nearest part of the photo and 1 the farthest, so `"far": 0.35` fades the mask out at 35 % of the photo's depth order whatever the scene; the mask is `1 − z / far` for a cell's depth position `z`, clamped to 0 to 1, and at the default 1 it is the depth map itself, white for near. `near` and `softness` are not fields of a Depth row: a file that has either is refused like any unknown field (exit 2, nothing rendered). `feather`, `grow` and `refine` act after the gradient as for a Background row, and `refine` is what takes the edge to the photo. `"invert": true` (the row's own field) selects everything but the gradient. Pick depth and Focus plane are the app's ways to fill `far` (the depth they pick plus 0.1, at most 1); a file holds the one number and `ym` has no flag for either. `ym` makes the map itself, at export time: it makes the picture the Object mask reads (the Input's picture, with the Neutral look and no node's grade, no output sharpening, no crop and no turn: `docs/algorithms/06` §5.7), runs the network once for the photo on the CPU (about 2 to 2.5 seconds on four cores by our own count, to be measured by D-03), ranks the map and makes the gradient, so the same file gives the same mask on every run and every machine, and **the app writes the same bytes**. The weights are `data/models/depth/` of the shipped data folder; `ym` makes no network access. Without them a Depth row is the `mask` error below. A Depth row counts toward the 48 drawn or found masks like the other raster rows.

**A mask this machine cannot make.** A photo whose settings need a raster mask of a kind this computer cannot make **stops with a plain error** and the other photos go on: `error.kind` **`mask`**. The kinds are Object (without the SAM weights), Depth (without the depth weights) and Subject and People (they need a Mac that supports them: macOS 14 or later, and a Mac where Vision runs the two requests), and the sentence says what to do:

- Object, with the weights missing or damaged: "This copy of Yellowmoon has no Object model. Reinstall the app."
- Subject or People on a computer that cannot make them (not a Mac, a macOS older than 14, a Mac whose Vision does not run the request, a build of Yellowmoon without the Vision code): "Node 2 has a Subject mask, and this computer cannot make one. Use a Mac that supports Subject masks, or remove the mask." (the node's number and the kind, "Subject" or "People", filled in; the sentence is `docs/23` §3.10's, and the same whatever the reason)
- Depth, with the weights missing or damaged: "This copy of Yellowmoon has no Depth model. Reinstall the app."
- A Face Refinement node that does something (not bypassed, an amount above 0 for some face), with the weights missing or damaged: "Node 2 is a Face Refinement node, and the face models are missing. Reinstall Yellowmoon, or remove the node." (the node's id in its place)
- Object, when the model cannot run on the photo: "The Object mask can't be made: <the model's text>."
- Depth, when the model cannot run on the photo (it failed, or gave a value that is not a number): "The Depth mask can't be made: <the model's text>."
- A request that runs and then fails on a photo (Vision's own error): "The Subject mask can't be made: <Vision's text>. Try again, or remove the mask."

Only a row that is in the picture counts: a row with the eye off (`"enabled": false`) and a row of a node the Output does not need are not. The photo is never written without its mask, and a mask is never taken as one that selects nothing. The exit code is **1** (some files failed; *Exit codes*), as for every kind of failure after a photo is opened. In the JSON the record has `"status": "error"`, `"output": null` and `"error": { "kind": "mask", "message": "…" }`; it still carries `camera`, `look`, `auto` and `settings`. More than 48 drawn or found masks in the nodes the Output needs is the same error ("This photo has more than 48 masks that are drawn or found. Remove some of them."). `ym doctor` prints a **Masks** line with the kinds this machine can make and why it cannot make the others (*`doctor`*).

**Mixers, splitters and combiners (from 0.2.3, milestone X, `docs/25-mixers.md`).** A Parallel adds the change each of its inputs makes to the picture they started from; a Layer stacks its inputs and blends each over the ones below it (`mode`: `normal`, `add`, `subtract`, `multiply`, `lighten`, `darken` or `difference`; `opacity` 0 to 1); a Splitter sends the red, green and blue of a picture to three outputs, and a Combiner joins three pictures into one. They are numbered nodes like correctors (they count toward the 64), with no masks, no key ports and no Auto. A mixer's inputs are `picture.1` to `picture.8` (there is no bare `picture` input), a Splitter has the outputs `red`, `green` and `blue`, a Combiner the inputs `red`, `green` and `blue`, and all of these ports carry pictures. A Parallel of two correctors, Skin and Sky, each with its own mask, both fed by Main:

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "corrector", "name": "Skin", "pos": [1, -0.5],
      "grade": { "saturation": { "kind": "manual", "value": 15 } },
      "masks": { "invert": false, "items": [
        { "kind": "color_range", "center": [0.06, 0.04], "width": 0.05, "softness": 0.5 } ] } },
    { "id": 3, "kind": "corrector", "name": "Sky", "pos": [1, 0.5],
      "trim": { "temperature": -18 },
      "masks": { "invert": false, "items": [
        { "kind": "linear", "center": [0.5, 0.2], "angle_deg": 4, "feather": 0.25 } ] } },
    { "id": 4, "kind": "parallel", "pos": [2, 0] }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 3, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": 4, "port": "picture.1" } },
    { "from": { "node": 3, "port": "picture" }, "to": { "node": 4, "port": "picture.2" } },
    { "from": { "node": 4, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

A Splitter and a Combiner around three correctors (the red channel lifted by 0.2 EV and the blue lowered by 0.2 EV):

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "splitter", "pos": [1, 0] },
    { "id": 3, "kind": "corrector", "name": "Red", "pos": [2, -1], "trim": { "exposure_ev": 0.2 } },
    { "id": 4, "kind": "corrector", "name": "Green", "pos": [2, 0] },
    { "id": 5, "kind": "corrector", "name": "Blue", "pos": [2, 1], "trim": { "exposure_ev": -0.2 } },
    { "id": 6, "kind": "combiner", "pos": [3, 0] }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "red" },     "to": { "node": 3, "port": "picture" } },
    { "from": { "node": 2, "port": "green" },   "to": { "node": 4, "port": "picture" } },
    { "from": { "node": 2, "port": "blue" },    "to": { "node": 5, "port": "picture" } },
    { "from": { "node": 3, "port": "picture" }, "to": { "node": 6, "port": "red" } },
    { "from": { "node": 4, "port": "picture" }, "to": { "node": 6, "port": "green" } },
    { "from": { "node": 5, "port": "picture" }, "to": { "node": 6, "port": "blue" } },
    { "from": { "node": 6, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

A Layer as the core writes it: `{ "id": 7, "kind": "layer", "name": "Layer", "bypass": false, "pos": [4, 0], "mode": "normal", "opacity": 1 }`. A mixer whose linked inputs leave a gap, a ninth input and a bare `picture` input are refused with the sentences of `docs/25` §2.3 ("A mixer can have up to 8 inputs."; "Node 7 has a link on input 3 and none on input 2. A mixer's inputs are numbered from 1 with no gap."; "Node 7 has no port called “picture”."). A photo whose graph has one of these nodes renders on the CPU (the device runs them from task X-05), and the two example files above export the same bytes through the app and through `ym`.

**Face Refinement nodes (milestone S, `docs/27-skin-retouch.md` section 10, task S-11).** A Face Refinement node (`"kind": "face_refinement"`) retouches the faces it finds in the picture: Blemish, Dark circles, Even skin and Texture, Skin grading (Contrast, Shadow desaturation, Shine removal) and Teeth (Whitening, Desaturation, Gamma). Faces are found automatically and numbered from 1, left to right; nothing about them is in the file. It is a numbered node with a `picture` and a `key` port and masks like a corrector (`name`, `bypass`, `pos`, `masks`), and its own fields: `same_for_all` (true, "Same for all faces"), `all` (the amounts every face takes while `same_for_all` is true, and when `faces` is empty), `faces` (a list of up to 32 amounts, entry *n* for face *n* + 1; a face past the end of the list takes face 1's) and `protect` (strokes painted on the photo in the format of a Brush row: `strokes`, `feather`, `grow`, `refine`; painted areas are left alone by every tool). The amounts are `blemish`, `dark_circles`, `even_skin` (0 to 100), `texture` (-100 to 100), `skin_contrast` (-100 to 100), `shadow_desaturation`, `shine_removal`, `teeth_whitening` and `teeth_desaturation` (0 to 100) and `teeth_gamma` (-100 to 100; Desaturation and Gamma need Yellowmoon 0.2.4-beta.2 or later: an older `ym` refuses the unknown field); a left-out amount takes its default (Blemish 30, Dark circles 30, Even skin 25, everything else 0), and a number out of range is clamped. `ym` finds the faces itself, at export time, as the app's export does: it makes the picture the Object mask reads but in the photo's final frame (the Input's picture, with the Neutral look and no node's grade, 1400 px on the long edge at most, no crop or turn removed), runs the three face networks once for the photo on the CPU (about 1.7 s for one face of a 24 MP photo on four cores), keeps only the faces of 200 px or more across in the full-resolution photo (at most 32, numbered from left to right), and retouches them, so the same file gives the same bytes on every run and every machine, and **the app writes the same bytes**. A photo with no face in it is written as it would be without the node. The weights are `data/models/mediapipe/` of the shipped data folder; `ym` makes no network access. Without them a node that does something (not bypassed, an amount above 0) is the `mask` error below ("Node 2 is a Face Refinement node, and the face models are missing. Reinstall Yellowmoon, or remove the node."). A node for two faces, the second with her teeth whitened, and one mole protected:

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "face_refinement", "pos": [1, 0],
      "same_for_all": false,
      "all": { "blemish": 30, "dark_circles": 30, "even_skin": 25 },
      "faces": [ { "blemish": 45 }, { "blemish": 20, "teeth_whitening": 40 } ],
      "protect": { "strokes": [
        { "size": 0.02, "hardness": 0.5, "erase": false, "points": [[0.41, 0.33], [0.42, 0.34]] } ] } }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

**Colour Uniform nodes (milestone U, `docs/32-color-uniform.md` section 5, task CU-03).** A Colour Uniform node (`"kind": "color_uniform"`) pulls the colours its masks let through toward one target colour. It is a numbered node with a `picture` and a `key` port and masks like a corrector (`name`, `bypass`, `pos`, `masks`; the name is "Uniform" when left out), and two fields of its own: `target` (`null`, the default, or an object with all three of `hue_deg`, `saturation` and `lightness_ev`) and `compress` (`hue`, `saturation` and `lightness`, each 0 to 100 percent, a left-out one 0). `hue_deg` is any finite number, read modulo 360; `saturation` is the colour's chroma times 100, 2 to 50 (a lower value is held at 2); `lightness_ev` is stops from middle grey, -4 to +8; a number out of range is clamped. The node has no range of its own: its masks are its whole selection, and a node with no mask acts on the whole photo. Written by hand, `target` comes from a colour you know (there is no `ym` command that reads a pixel), and a `color_range` row keeps the node local, as the example does. With no target, or with all three amounts 0, the node changes nothing. A field the kind does not have, `range` among them, is a usage error: "A Colour Uniform node has no field called “range”." Until the render step of task CU-04 lands, a render passes the picture through such a node unchanged. A node that pulls skin tones halfway to one orange:

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "color_uniform", "name": "Uniform", "bypass": false, "pos": [1, 0],
      "target": { "hue_deg": 26, "saturation": 9.7, "lightness_ev": -0.03 },
      "compress": { "hue": 60, "saturation": 60, "lightness": 0 },
      "masks": { "invert": false, "items": [
        { "kind": "color_range", "mode": "add", "invert": false, "enabled": true, "opacity": 1,
          "center": [0.0875, 0.0423], "width": 0.05, "softness": 0.5 } ] } }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

**Light, Colour and Curve on a Colour Uniform node (from 0.2.4, `docs/32` section 12a, tasks CG-02 to CG-07).** A `color_uniform` node also takes a corrector's **`trim`** (`exposure_ev`, `temperature` and `tint`, as in `docs/23` section 3.2) and **`grade`** (`contrast`, `brightness`, `highlights`, `shadows`, `white`, `black`, `color_balance`, `saturation`, `color_warp` and `curve`, with the names and types of a corrector's grade), under the same names. They run **after** the pull, on its result, in a corrector's own order (trims, the grade, the colour warp, the curve), and the node's masks blend the whole result once: `out = in + m (grade(compress(in)) - in)`. The node is not Main, so an `auto` in its grade reads as a manual 0. **They are written only when they differ from their defaults** (as `masks.combine` is), so a node that uses neither is written as the example above shows it, and an older Yellowmoon still reads it; a file that has either is refused by an older version (pipeline 0.15.0 or earlier) with "A Colour Uniform node has no field called “grade”." (or “trim”), and an album or a preset that has either with its "newer version" sentence. To grade the example above, add to node 2 `"trim": { "exposure_ev": 0.5 }` and `"grade": { "contrast": { "kind": "manual", "value": 15 }, "saturation": { "kind": "manual", "value": -20 }, "curve": { "luma": [[0, 0], [0.5, 0.55], [1, 1]] } }`; the docs test does so and reads the result (`crates/ym-cli/tests/docs.rs`).

**A Reference Grade node of the 0.2.5 test versions (`docs/35` section 12, task AG-03).** The numeric Reference Grade node of the 0.2.5 betas (`"kind": "reference_grade"`, with its hue curves and element grades) is gone. A file that holds one is still read: the node is **removed when the file is read**, its picture input is joined to whatever its picture output fed (so the photo renders as if the node were bypassed), its key links are dropped, and `ym render` says so on stderr, as a warning, and goes on: "This photo had a Reference Grade from a test version. It was removed; add Reference Grade to grade it again." (with the entry's file name in front for a file keyed by photo). Any other kind this version does not know is still refused: "This settings file has a node of a kind (“outside”) that this version of Yellowmoon does not have. Update Yellowmoon."

**Blur nodes (milestone B, `docs/33-blur.md` section 5, task BL-02).** A Blur node (`"kind": "blur"`) blurs the picture: soft (a Gaussian), lens (a disc or a polygon of blades), motion (a line) or zoom (a radial line about a centre). It is a numbered node with a `picture` and a `key` port and masks like a corrector (`name`, `bypass`, `pos`, `masks`; the name is "Blur" when left out), and these fields of its own: `type` (`"soft"`, the default, `"lens"`, `"motion"` or `"zoom"`), a group of values for each type, which a file may hold all of so that switching `type` keeps them (`soft`: `radius`; `lens`: `radius`, `blades`, `rotation_deg`, `highlights`; `motion`: `length`, `angle_deg`; `zoom`: `amount`, `center`) and `respect_mask_edges` (`true`, the default). A group that is partial is read over the defaults. The sizes are in the units the panel shows, 0 to 100, as a share of the picture's long edge: `radius` 100 is 4 % of it, `length` 100 is 8 %, and `amount` 100 spreads a pixel over a tenth of its distance from the centre; every amount starts at 20, so a new node blurs a little at once, and 0 in the chosen type's own amount changes nothing. `blades` is 0 (a disc) or 3 to 12 (1 and 2 are held at 3); `rotation_deg` and `angle_deg` are any finite number, read modulo 360 and 180; `center` is `[x, y]` in the photo's frame, each 0 to 1, and starts at the middle; a number out of range is clamped. With `respect_mask_edges` on, colours from outside the node's masks are not blurred in, so a blur of the background leaves no glow around the subject; off, the whole picture is blurred and the masks decide where the blur shows. A field the kind does not have, `range` among them, is a usage error ("A Blur node has no field called “range”."), and so is a `type` it does not have ("A Blur node has no type called “spin”."). Until the render step of task BL-04 lands, a render passes the picture through such a node unchanged. A 6-blade lens blur of everything but what a Radial mask holds:

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "blur", "name": "Blur", "bypass": false, "pos": [1, 0],
      "type": "lens",
      "soft": { "radius": 20 },
      "lens": { "radius": 50, "blades": 6, "rotation_deg": 15, "highlights": 60 },
      "motion": { "length": 20, "angle_deg": 0 },
      "zoom": { "amount": 20, "center": [0.5, 0.5] },
      "respect_mask_edges": true,
      "masks": { "invert": false, "items": [
        { "kind": "radial", "mode": "add", "invert": true, "enabled": true, "opacity": 1, "feather": 0.08 } ] } }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

**Blur the background (`docs/33` section 5.5, task BL-10).** There is no flag and no preset for it (`docs/33` section 10, answer 7): it is a Blur node whose mask is the subject or the near part of the photo, inverted. With Respect mask edges on, which is the default, nothing from the subject is blurred into the background, so there is no glow around it. With Depth, which runs on any computer (the depth weights are in the data folder), the row is the gradient from the nearest part of the photo to `far`, and `"invert": true` blurs everything but it; `"far": 0.35` keeps the nearest third sharp:

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "blur", "name": "Background", "pos": [1, 0],
      "type": "lens",
      "lens": { "radius": 40, "blades": 7, "highlights": 50 },
      "masks": { "invert": false, "items": [
        { "kind": "depth", "mode": "add", "invert": true, "far": 0.35, "feather": 0.02 } ] } }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

With Subject, which needs a Mac that supports it (Apple's Vision, above; on another computer the file is the `mask` error), the row is the main thing in the photo, inverted:

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "blur", "name": "Background", "pos": [1, 0],
      "type": "lens",
      "lens": { "radius": 40, "blades": 7, "highlights": 50 },
      "masks": { "invert": false, "items": [
        { "kind": "subject", "mode": "add", "invert": true, "feather": 0.02 } ] } }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

Nothing is saved per photo: the settings live with the photo for this run, and each run starts from the automatic development and the default look.

**Relight nodes (`docs/36-relight.md` section 6, task RL-04).** A Relight node (`"kind": "relight"`) casts one light on the surface the photo shows. It is a numbered node with a `picture` and a `key` port and masks like a corrector (`name`, `bypass`, `pos`, `masks`; the name is "Relight" when left out), a corrector's **`trim`** and **`grade`** (as on a Colour Uniform node, run after the light, an `auto` in the grade reading as a manual 0) and a **`light`** group of its own: `type` (`"directional"`, the default, `"point"`, `"spot"` or `"fill"`), `softness` (0 to 100, default 20) and a group of values for each type, which a file may hold all of so that switching `type` keeps them (`directional`: `azimuth_deg`, `elevation_deg`; `point`: `position`, `height`, `reach`; `spot`: `position`, `target`, `height`, `reach`, `beam_deg`, `beam_edge`; `fill`: `azimuth_deg`, `elevation_deg`, `spread`, `occlusion`, `radius`). A group that is partial is read over the defaults. The numbers are the ones the panel shows: `position` and `target` are `[x, y]` in the photo's frame, each 0 to 1 (so they follow the crop and the rotation), `height`, `reach`, `beam_edge`, `spread`, `occlusion`, `radius` and `softness` are 0 to 100, the elevations are 0 to 90, `beam_deg` is 10 to 120, and an azimuth is any finite number, read modulo 360. **The Exposure trim of this kind starts at +1.0**, not 0 (a trim with only `temperature` is read with the Exposure at +1.0, and `"exposure_ev": 0` is a node that adds no light), and `trim` is always written; **`grade` is written only when it differs from its defaults**, as a Colour Uniform node's is. A number out of range is clamped and reported by its path; a type that is not one of the four is refused with "A Relight node has no type called “x”."; any other field is refused with "A Relight node has no field called “x”." (`relief`, `range`, `strength_ev` and `color` of the first plans are such fields). **There is no field for the surface**: it is made from the photo and never saved, in a settings file, an album or a preset. A file that holds the node is refused by an older Yellowmoon with "This settings file has a node of a kind (“relight”) that this version of Yellowmoon does not have. Update Yellowmoon." The node lights the picture on the CPU and on the device alike, and `ym` writes the same bytes as the app; the surface is made by the surface model (`data/models/normal`) and `YELLOWMOON_TEST_SURFACE` is for tests only. A copy of Yellowmoon without the surface model stops a photo that needs it with `error.kind` **`surface_model`** and "This copy of Yellowmoon has no Surface model. Reinstall the app." (exit 1). The example is the node of `docs/36` section 6.1 with a Radial row, which needs no depth map:

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "relight", "name": "Relight", "bypass": false, "pos": [3, 0],
      "trim": { "exposure_ev": 1.5, "temperature": 40, "tint": 0 },
      "light": { "type": "point", "softness": 20,
        "directional": { "azimuth_deg": 315, "elevation_deg": 45 },
        "point": { "position": [0.30, 0.45], "height": 5, "reach": 15 },
        "spot": { "position": [0.3, 0.3], "target": [0.6, 0.6], "height": 25, "reach": 60, "beam_deg": 50, "beam_edge": 40 },
        "fill": { "azimuth_deg": 0, "elevation_deg": 0, "spread": 0, "occlusion": 60, "radius": 20 } },
      "masks": { "invert": false, "items": [
        { "kind": "radial", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "feather": 0.3 } ] } }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

**Add light from the left to a portrait.** A Directional light from the left, high and soft, on the people in the photo (a People row needs a Mac that supports it, as above; on another computer the file is the `mask` error):

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "relight", "name": "Light from the left", "pos": [1, 0],
      "light": { "type": "directional", "softness": 40, "directional": { "azimuth_deg": 270, "elevation_deg": 35 } },
      "masks": { "invert": false, "items": [ { "kind": "people", "mode": "add", "feather": 0.02 } ] } }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

**Light a wall with a lamp.** A Point light in the photo's frame, held to the far part of the picture by a Depth row (the depth weights are in the data folder):

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "relight", "name": "Lamp", "pos": [1, 0],
      "light": { "type": "point", "softness": 30, "point": { "position": [0.7, 0.35], "height": 5, "reach": 30 } },
      "masks": { "invert": false, "items": [ { "kind": "depth", "mode": "add", "far": 0.8, "feather": 0.05 } ] } }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

**Shine a spot on a corner.** A Spot light from the upper left, aimed at the middle of the right half, with a Radial row that keeps it to a round part of the picture (a Radial row needs no depth map, so the file works on every computer):

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "relight", "name": "Spot", "pos": [1, 0],
      "trim": { "exposure_ev": 1.5, "temperature": 0, "tint": 0 },
      "light": { "type": "spot", "softness": 30,
        "spot": { "position": [0.25, 0.2], "target": [0.6, 0.6], "height": 25, "reach": 60, "beam_deg": 50, "beam_edge": 40 } },
      "masks": { "invert": false, "items": [
        { "kind": "radial", "mode": "add", "invert": false, "enabled": true, "opacity": 1, "feather": 0.3 } ] } }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

**Object Removal nodes (`docs/37-object-removal.md` section 6, task OR-04).** An Object Removal node (`"kind": "removal"`) takes out what should not be in the photo. It is a numbered node with a `picture` and a `key` port and no masks, no trims and no grade (`name`, `bypass`, `pos`, `removals`; the name is "Object Removal" when left out). Its **`removals`** is a list of at most 200 rows, each with `id` (unique in the node; 0 or left out reads as the next free number), `select`, `method` (`"auto"`, the default, `"heal"` or `"fill"`), `source` (`{ "mode": "auto" }` or `{ "mode": "offset", "offset": [dx, dy] }`, each 0.30 either way, in fractions of the long edge), `variant` (0 to 99), `edge` (0 to 100, default 30) and `enabled`. A `select` has a `kind` and that kind's own fields: `"brush"` (`strokes`, each with `size` 0.001 to 0.25, `hardness`, `erase` and `points`; `grow` -1 to 1; `refine` 0 to 1), `"object"` (`points` `[x, y, positive]`, at most 256; `box` or `null`; `grow`, which **reads 0.2 when left out** on this node; `refine`, default 0.5) or `"spot"` (`center`, `radius` 0.0005 to 0.1, `grow`). Sizes are fractions of the photo's long edge and points are in the photo's frame. A number out of range is clamped and reported; a value that is not finite is refused. Any other field is refused with "An Object Removal node has no field called “x”." (a removal: "A removal has no field called “x”."; a selection: "A spot selection has no field called “x”."); a `method` that is not one of the three with "A removal has no method called “x”."; a `select.kind` that is not one of the three with the sentence naming them; two removals with one id with "Two removals have the id 3."; a list over 200 with "A node can have up to 200 removals."; and the 64-node limit counts this node. There is no field for the hole or the filled picture: they are made from the photo and never saved. `ym` makes the analyses a photo needs itself, waits for them and keeps none: **Heal needs no weights**, and **Fill needs Big-LaMa's** (`models/inpaint/big_lama.f16.safetensors`, listed by `ym doctor`'s `Fill model` row); a copy without them can't make a Fill, so the photo stops with `error.kind` `removal` and "Removal 2 can't be made. This copy of Yellowmoon has no Fill model. Reinstall the app, or delete the removal, and export again." while a photo whose removals all heal is exported as usual. The node is in `ym:Settings` of every format that has one and **the DNG has the removals baked into its pixels**, like every node; the app and `ym` write the same bytes in JPEG, TIFF 16, PNG 16 and DNG, on the CPU and on the device (`tests/parity.rs`). A removal that can't be made stops a photo with `error.kind` **`removal`** and the sentence of the first such removal, for example "Removal 3 can't be made. Nothing to copy from here. Mark a smaller area, or delete the removal, and export again." (exit 1). The example is the node of `docs/37` section 6.1, a Spot and a Brush whose Heal copies from just above:

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "removal", "name": "Object Removal", "bypass": false, "pos": [1, 0],
      "removals": [
        { "id": 1, "select": { "kind": "spot", "center": [0.31, 0.12], "radius": 0.004, "grow": 0 },
          "method": "auto", "source": { "mode": "auto" }, "variant": 0, "edge": 30, "enabled": true },
        { "id": 2, "select": { "kind": "brush", "grow": 0, "refine": 0,
            "strokes": [ { "size": 0.012, "hardness": 0.6, "erase": false,
                           "points": [[0.10, 0.84], [0.48, 0.80], [0.91, 0.77]] } ] },
          "method": "heal", "source": { "mode": "offset", "offset": [0.0, -0.02] },
          "variant": 0, "edge": 30, "enabled": true } ] }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

Render it with `ym render DSC00001.ARW --settings removal.json --format tiff --bits 16 --out ~/Exports`. A second example takes out a bigger thing with a **Fill**: a Brush over a sign that is too wide to heal (`"method": "fill"`; `"auto"` would choose it too), after a Spot that heals a speck of dust. A Fill ignores `source`; its `variant` is part of the seed, so another value is another fill. The node holds both rows and nothing else:

```json
{ "nodes": {
  "items": [
    { "id": 2, "kind": "removal", "name": "Object Removal",
      "removals": [
        { "id": 1, "select": { "kind": "spot", "center": [0.62, 0.42], "radius": 0.003 }, "method": "heal" },
        { "id": 2, "select": { "kind": "brush", "grow": 0.1,
            "strokes": [ { "size": 0.03, "hardness": 0.5, "points": [[0.20, 0.30], [0.34, 0.31]] } ] },
          "method": "fill", "variant": 0 } ] }
  ],
  "links": [
    { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
    { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
    { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
  ] } }
```

`ym render DSC00001.ARW --settings fill.json --format png --bits 16 --out ~/Exports` writes the photo without the sign, and `ym render DSC00001.ARW --settings fill.json --format dng --out ~/Exports` writes the same picture as a DNG whose raw data holds it. `ym info --json` (and `render --json`) print the node as the document holds it. A removal row with `"enabled": false` is left out of the picture and its analysis; a node with `"bypass": true` passes the photo through.

**Masks that intersect (from 0.2.4, Mask Intersect, `docs/23` §3.3 and §4.2).** A node's `masks` has `"combine"`, `"add"` (the default: the rows add up and a Subtract row cuts out) or `"intersect"` (only where every mask overlaps: the rows multiply, a row at Opacity 0 narrows nothing, a Subtract row cuts out, an Object row with no point empties the mask). It is one switch for the node, on every node that has masks, and `ym` writes it (in the `ym:Settings` of an export too) only at `"intersect"`: a file without it reads as `"add"`. Any other value is refused for that file with "The settings file can't be used: The masks of node 3 combine as “add” or “intersect”, not “merge”." An older `ym` that meets the field says "The settings can't be read: unknown field `combine`, expected `invert` or `items`", so a file that uses it needs this version (the pipeline version is 0.15.0). An example, a node whose two Radial rows must overlap:

```json
{
  "nodes": {
    "items": [
      { "id": 2, "kind": "corrector", "name": "Overlap", "pos": [1, 0],
        "trim": { "exposure_ev": -1 },
        "masks": { "invert": false, "combine": "intersect", "items": [
          { "kind": "radial", "center": [0.38, 0.5], "radii": [0.25, 0.25], "feather": 0.1 },
          { "kind": "radial", "center": [0.62, 0.5], "radii": [0.25, 0.25], "feather": 0.1 } ] } }
    ],
    "links": [
      { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
      { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
      { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
    ]
  }
}
```

### The help text

`ym render --help` changes in three places (the snapshot `crates/ym-cli/tests/snapshots/cli__help_render.snap`; the flags' own lines are as they were, and the other snapshots change only as the paragraph after this list says):

- **The closing paragraph** (`after_help`, after the examples) says what the flags set and where the new form is. It reads: "Settings are a graph of nodes. The options set fields of three of them: the Input (--exposure, --exposure-offset, --wb, --light, --lens, --flares, --edges, --anamorphic, --nr, --sharpen, --rolloff, --no-neural, --no-highlight-recovery, --no-lens, --no-ca, --auto-crop), node 1, Main (--contrast, --brightness, --highlights, --shadows, --white, --black, --saturation) and the Output (--look, --intensity, --output-sharpening). Everything else goes in a JSON file given with --settings: other nodes (correctors, Colour Uniform nodes, Blur nodes, Relight nodes, Object Removal nodes, mixers, splitters and combiners, Face Refinement nodes, and Film nodes whose stocks `ym film list` shows), masks and links, colour balance, curves, crop, orientation, white pick. The file is a graph, for example {"nodes":{"items":[{"id":1,"grade":{"contrast":{"kind":"manual","value":20}}}]}}; the `ym:Settings` of an export's XMP holds a photo's settings in that form. A file in the form of Yellowmoon 0.1 is refused. Options given alongside --settings override it. A file with several photos' settings is an object keyed by file name." (It replaces the old "Per-photo settings beyond these options go in a JSON file given with --settings (the `ym:Settings` schema of an exported file)…".)
- **The `--settings` option** reads: "A JSON file of settings, or `-` for stdin: a graph of nodes (the `ym:Settings` of an export's XMP is one). It covers what these options can't: other nodes and their masks, links, colour balance (`{ "kind": "auto" }` puts a shadows or highlights wheel of Main back to Auto), curves, crop, orientation, white pick."
- **`--json`** is not in the help any more: it is a hidden flag (`hide = true`) of `render` and `info` that Yellowmoon's own tools and tests use (`docs/13-testing.md`, *`ym`'s hidden `--json`*). Where a user finds a photo's settings: the `ym:Settings` of an export's XMP, which `--settings` reads back.


`ym --help` lists `film` among the commands ("Show the film stocks and papers that a Film node of a `--settings` file can use."; the snapshots `cli__help_ym.snap`, `cli__help_film.snap` and `cli__help_film_list.snap`), and the closing paragraph above names Film nodes and `ym film list`.

## Export options and preferences

Only `--format` takes its default from the preferences. The others start from the defaults of `docs/09-export.md` (`--quality` 92, `--bits` 16, `--compression` zip, `--colour-space` srgb, `{name}_{look}`, keep both), so the command `cli_preview` prints, which leaves those defaults out, does what the panel does whatever the preferences say. The preference "Remove location from exports" applies to the CLI too. The CLI never writes the preferences: `--out` is not remembered as the app's last-used folder, and `--look` does not change the default look (`ym looks default` does).

## `--look`

`--look` resolves through the look library (`LookService::resolve`) before anything is opened: a name that matches nothing exits 3, one that matches several exits 2 and lists them, a look whose file is gone exits 3. A look named in a settings file that turns out to be missing fails that photo only (`error.kind` `look`); when every failure of a run is a missing look, the exit code is 3.

**`--display` is gone.** It chose ARRI's display LUT (`arri`, or a display LUT id) as the rendering instead of the default one. Yellowmoon always uses its own display rendering now (owner, 2026-10-29, `docs/02` C12), so there is nothing to choose. The option is still read, hidden from `--help`, so that a script that passes it gets a usage error that says what to do and not clap's "unexpected argument": exit 2, before any photo is read, "--display was removed. Yellowmoon always uses its own display rendering, so there is nothing to choose. Leave the option out. To change how photos look, use --look." (`ym_cli::render::DISPLAY_REMOVED`). A display LUT that an earlier version imported, or an earlier choice of one in the app's preferences, is ignored (`docs/01` Persistence).

## Running

The core is opened without thumbnails (an export waits behind thumbnail work). Photos are developed in the session's decode pool (`--jobs` sets its size). The CLI waits until every photo is developed (burst medians and noise pools depend on the whole set), then queues one export job over exactly the photos that were developed and given their settings, and prints each file as the queue reports it. A photo that fails does not stop the others.

A closed stdout (`| head -n 1`) stops the output, not the export or the library command: the files and the library are the product (`render`, `info` and every `looks` command write their data lines through a writer that ignores a reader that has gone).

The CLI runs headless through wgpu (Metal on a Mac) with no window or surface. It is safe to run while the app is open: both use the same library folder, and imports take a lock.

## Graphics device

One policy for the app and `ym` (`ym_core::app::gpu`, `docs/17-gpu.md` section 1):

| Policy | Meaning |
|---|---|
| `auto` (default) | a hardware adapter only, never a software one such as Mesa lavapipe or WARP, running the stages in `GpuStages::SIGNED_OFF`, which is every stage |
| `on` | any adapter, software ones too, every stage; for CI and development |
| `off` | never: the CPU reference |
| `require` | like `on`, strict: no silent fallback |

**Precedence: the flag, then `YELLOWMOON_GPU`, then `auto`.** `--cpu` is `off`, `--require-gpu` is `require`, and the two together are a usage error (exit 2). A flag beats the variable whatever it says. The variable takes `auto`, `on`, `off` or `require` in any case (and `1` and `0` for `on` and `off`); anything else is a warning on stderr ("YELLOWMOON_GPU=maybe is not a graphics setting. Use auto, on, off or require.") and `auto`. The app reads the same variable (it has no flags) through the same function.

**Opening the device.** A policy that needs a device (`require`) opens it first: exit 4 and nothing rendered when none opens ("No usable GPU was found (…). --require-gpu was given, so nothing was rendered."; for the variable: "YELLOWMOON_GPU=require is set, so nothing was rendered."). Every other policy opens the device while the photos develop, on its own thread, and gives it to the core (`Core::attach_gpu`) before the export is queued, so that one export is wholly on the device or wholly on the CPU. "No usable GPU was found. Rendering on the CPU, which is slower." is a warning on stderr when `auto` or `on` found no adapter; a software adapter under `auto` is a line of detail (`--verbose`), not a warning.

**What runs on the device.** An export runs the raw front, the raw chain of every tile and the export tail on the device (`GpuStages::USED_BY_EXPORTS` is `RAW_FRONT`, `RAW_CHAIN` and `EXPORT_TAIL`); decoding, the estimates and the encoders stay on the CPU (`docs/17-gpu.md` section 11). Where `auto` finds only a software adapter, an export is the CPU's, byte for byte, and `device` in the JSON is `cpu`. When the stages run on the device, `device` is `gpu` and the file is not the CPU's bytes: the kernels agree with the CPU within the tolerances of `docs/05-raw-processing.md`, not bit for bit, so a photo's pixels differ in the last bits and at the few places where a direction test is a tie. The app and `ym` give the same bytes for the same job on the same machine (tested for JPEG, 16-bit TIFF and PNG, with one photo and several in flight). The golden hashes pin the CPU path (`ym render --cpu`).

**Device errors.** A device error during a photo (a lost device, an out-of-memory that a second try after trimming the buffer pool did not cure, a shader that does not compile) re-renders the whole photo on the CPU and adds a note to the photo ("The graphics card could not render this photo, so the CPU did: …"); a shader error also switches the raw chain off on the device for the rest of the process. Under `require` the same error fails the photo (`error.kind` `gpu`) instead. A cancelled or superseded render never reaches the device twice: its queued device jobs are dropped.

A device that does open leaves the graphics driver to write its own shader cache (Mesa on Linux does, under `~/.cache/mesa_shader_cache`); that file is the driver's. Yellowmoon itself writes nothing but the exports, the preferences and the look library (`ym` passes no pipeline-cache folder).

## Exit codes

| Code | Meaning |
|---|---|
| 0 | every file rendered |
| 1 | some files failed (others succeeded), a photo that needs a mask this machine cannot make (`error.kind` `mask`) included; also an import in which some files were refused |
| 2 | usage error (also a settings file that cannot be used, the form of Yellowmoon 0.1 among them, and a data folder or home folder that can't be found: set `YELLOWMOON_DATA` or `YELLOWMOON_HOME`) |
| 3 | a requested look is missing |
| 4 | `--require-gpu` (or `YELLOWMOON_GPU=require`) and no usable GPU |
| 5 | no input files found (a folder that could not be read is exit 1, kind `unreadable`, not this) |
| 130 | interrupted with Ctrl-C (`ym grade` has written the last good round first) |

`ym grade` uses the same codes with its own meaning for 0 and 1: 0 when the grade ended `done` or at its limit of rounds or minutes, 1 when it failed (the program is not installed or signed in, a rate limit, a crash, two answers it could not use; the last good round is written all the same), 2 for a usage error (no program named or saved, `--node` that is not a Reference Grade, a reference that cannot be used, `--out-settings` naming the photo or the reference), 4 for `YELLOWMOON_GPU=require` with no usable GPU, 5 when the photo is not found, 130 for Ctrl-C.

## Output streams and behaviour

- **stdout carries data only:** the path of every file written (one per line; a skipped file prints nothing). The lines of data on stdout (the path of every file written, `looks bake`) are the exact path when stdout is a pipe or a file, because the next program needs the real name, and are escaped like the rest when stdout is a terminal (see Text from outside).
- **stderr carries everything for a person:** warnings, per-file errors, the summary ("Exported 3 photos to … in 4.2 s. 1 photo already existed and was skipped. 2 photos failed."), the progress line (after the first second of opening the files of a slow volume, "Reading {n} of {total} files…", on a terminal only; each file has the time limit of `docs/26` H-15: a file that does not answer is reported with "This file didn't answer. Check the drive or the network connection, then open it again.", `error.kind` `io`, `error.detail` "the file did not answer in time") and, once, the note that the classical demosaic was used. The progress bar shows when stderr is a TTY and `--quiet` is not set; it is redrawn in place, so a file name longer than 32 characters is shortened with an ellipsis to keep the line on one terminal row. `--quiet` leaves errors; `--verbose` adds per-file timings and the `tracing` messages of our crates (`RUST_LOG` overrides the filter).
- **Determinism.** The same inputs, settings and version give the same output bytes. With Apple Auto the version includes the macOS build, the model, the prompt and table versions and the instructions (`docs/19-apple-auto.md` section 7); with Claude Code or Antigravity the answers are **not reproducible** (no seed: the same photo can be graded differently from run to run; `auto_advisor.reproducible` is false and the export records the program, its version and the model, `docs/22-auto-providers.md` section 14.4), but an export's `ym:Settings` pins every Auto value, so `--settings` reproduces its pixels; `--auto-provider yellowmoon` (or `--apple-auto off`) gives the same bytes on every machine.
- **Ctrl-C, SIGTERM and SIGHUP.** Once photos are being developed (`render`, `info`), imported (`looks import`) or rendered into a contact sheet (`looks bake --preview`), the first signal only asks the command to stop. During an export it asks the export queue to finish the current tile or band, delete the partial file and skip the rest; the CLI waits for that, prints "Interrupted: N of M photos exported. Nothing half-written is left behind." and exits 130. Before that point (reading the list on stdin, opening the library, `doctor`, `looks list`) nothing would look at a flag and nothing is half-written, so the first signal ends the process at once with 130. Before it does any of that, and before it ends the process, the handler stops the programs Auto started (Claude Code, Antigravity): it tells each to stop, makes the session ask and probe nothing more and waits up to 4 s until the programs are gone and their temporary folders removed (`ym` ends with 130 either way; a program that ignores the polite stop is killed after 2 s, so 4 s leaves it 2 s of margin on a loaded machine; a program that stops at once is waited for only until it is reaped). A second signal always ends the process at once, which can leave the temporary `.yellowmoon-<pid>-<n>.tmp` file of the photo that was being written in the destination folder. A folder created for the export stays (empty) when the first photo was cancelled. **`ym grade`** registers a cancel hook with the handler: the first signal cancels the grade at once (the program's process group is stopped, its temporary folder deleted), the last good round is written, the command says how far the grade got ("Cancelled. Your grade is at round 2.") and exits 130; before the grade starts (opening the photo, waiting for the program) the first signal ends the process with 130 and writes nothing.

## Text from outside

A file name (a folder unpacked from a downloaded archive) or a tag in a file can hold characters that a terminal obeys: ESC and the other C0 controls, DEL, and the C1 controls U+0080 to U+009F. Every line meant for a person goes through one function (`crates/ym-cli/src/text.rs`) that shows them as escapes: `\x1b` for a C0 control or DEL, `\u{9b}` for a C1 control, `\xNN` for a byte of a path that is not UTF-8. That covers the paths in the progress line, the error and warning lines, `ym info` (stdout), `ym doctor`, `ym looks list` (the name of an imported `.cube` is its file name), `ym looks import` and `bake`; as a last net, `Console` escapes every line it prints to stderr.

## `grade`

`docs/35-agent-reference-grade.md` section 10 is the spec; this is what the command does. `ym grade` is a second front end of the grade service the app uses (`ym_agents::grade_service`, `docs/35` decision 51): the rounds, the repair try, the revert to the last good round, the caps and the pictures are the service's, so the app and `ym` grade the same way. The command parses, holds the reference, prints and turns the end into an exit code.

```
ym grade <photo> --reference <picture> [--auto-provider claude|agy] [--settings <file>] [--node <id>] [--out-settings <file>] [--json] [--cpu]
```

| Option | Meaning |
|---|---|
| `<photo>` | One raw file: ARW, DNG or RAF (not a folder). A path that is not a photo is exit 5. |
| `--reference <picture>` | A JPEG, PNG or TIFF of at least 256 px on its short side, read as the app reads a reference (`docs/34` section 9, `docs/35` section 9): ICC, orientation and black bars. It is **held in memory for the run** and written nowhere. A file that cannot be used is exit 2 with the sentence of the app. Required. |
| `--auto-provider claude or agy` | The program that grades (any case). **Naming it is the consent for this run** (`docs/35` section 7.5, as for Auto, `docs/22` decision D16): never saved. `yellowmoon` and `apple` are exit 2 ("Reference Grade needs Claude Code or Antigravity."). Without it the program saved in Preferences > Auto grading is used when it is `claude` or `agy` **and** the app saved its consent for Reference Grade (`grade_consent`, which is not Auto's `auto_consent`); otherwise exit 2 saying what to pass. |
| `--settings <file>` | The photo's settings before the grade, as `ym render --settings` reads them (`-` is stdin; the warnings are the same). Default: the photo's own. |
| `--node <id>` | Grade this Reference Grade node, from the graph it holds now. A node that is not a Reference Grade is exit 2 ("Node 1 is a corrector, not a Reference Grade. Give the number of a Reference Grade node, or leave out --node to add one after Main."). Default: add one after Main. |
| `--out-settings <file>` | Write the settings document here, over a file that is there. It cannot be the photo or the reference (exit 2): originals are read-only. Default: print it on stdout. |
| `--json` | Print one JSON object on stdout when the grade ends (below). |
| `--cpu` | Render the grade's pictures on the CPU; `YELLOWMOON_GPU` is read as for `render`. |

**The container.** Without `--node` the command adds a Reference Grade after Main as the Add node menu does (`docs/23` section 7.2): its number is one more than the largest in use, it goes into Main's picture link that leads to the Output (`Main → X` becomes `Main → new → X`), one unit right of Main with what follows moved right as far as it takes, and it says "Added a Reference Grade after Main as node 2." A photo with 64 nodes, or whose Main has no picture link, is exit 2.

**The grade.** The photo is opened and developed (its own Auto is Default Auto, the rule: only the grade asks the program), the reference is chosen for the container, the program is checked (not installed, signed out and too old are exit 1 with the sentence of the app, nothing is written) and the service runs. Before it starts the command says where the pictures go ("Claude Code will send the reference picture, 768 px copies of the photo as it is graded and pictures of its masks and measurements to Anthropic, up to seven times."; for Claude Code, "the service your Claude Code is set up to use" when it does not use Anthropic's own; `ym` itself makes no connection, rule 7). The service's one patch of the container is applied to the photo's settings when it ends, and the settings are written.

**stderr** carries the rounds as they happen, one line per step when stderr is not a terminal (redrawn in place on one):

```
Added a Reference Grade after Main as node 2.
Warning: Claude Code will send the reference picture, 768 px copies of the photo ...
Preparing
Reading the look · Asking Claude Code
Reading the look · Rendering
Reading the look · Measuring
Structure · A warm, low-key look. · 14 of 16 rows in tolerance; no flags
Round 1 of 6 · Asking Claude Code
...
Round 1 · Lowered the frame a little. · 15 of 16 rows in tolerance; no flags
Graded in 3 rounds
Look: A warm, low-key look.
Settings written to grade.json.
```

A small model's notice is a warning, the end is the service's own sentence (*Graded in N rounds*, *Stopped after 6 rounds*, *Stopped after 30 minutes*, *Cancelled. Your grade is at round N.*, or an error such as *Claude Code reported a rate limit. Your grade is back to round 3.* after `Error:`; `docs/35` decision 59). `--quiet` leaves the errors.

**stdout** carries data only: the settings document (`{"nodes": …}`, pretty-printed; the whole graph of the photo, the container with its inner graph, notes and summary included), which `ym render --settings` reads, or nothing when `--out-settings` names a file. With `--json` it is one object on one line instead:

```
{ "photo", "provider": "claude", "node": 2, "added": true,
  "end": "done" | "stopped" | "cancelled" | "error", "stopped_by": "rounds" | "minutes" | null,
  "message", "kept_round", "summary", "model", "notice",
  "rounds": [ { "round": 0, "sentence", "summary", "flagged" }, … ],
  "settings_file": "<path>" | null, "settings": { … } }
```

`settings` is there when `--out-settings` is not given. Round 0 is the structure pass; `sentence` is the agent's sentence and `summary` the line of the tables ("14 of 16 rows in tolerance; no flags").

**Exit codes** (*Exit codes* above): 0 when the grade ended `done` or at a limit; 1 on an error, **with the last good round written** (a grade that fails before any round leaves the container as it was: empty when the command added it); 130 after Ctrl-C, the last good round written. Answers differ from run to run (`docs/22`), so a grade is not reproducible; the document it writes is, and `ym render` renders it to the same bytes as the app would.

**Nothing is saved per photo** (rule 4): the rounds and the reference live for the run; the only file is the one `--out-settings` names.

## `looks`

- **`list`** prints a table with the columns ID, NAME, GROUP, LIBRARY, INPUT and a last one for `default` and `missing: import again`. `--json` prints an object with `looks`, the shape of `looks_list` (earlier versions also listed ARRI's display LUTs, in a second table and under `display_luts`; they are not imported any more, `docs/02` C12). LIBRARY is the library the Look tab lists the look under, in its short word: `Built in`, `LogC4`, `LogC3`, `LogC3 to Rec.709`, `ALF2` or `Your LUTs` (`docs/08-looks.md`, Look model, Library). A look in `--json` has `library` (`built_in`, `arri_logc4`, `arri_logc3`, `arri_logc3_to_rec709`, `arri_alf2` or `user`), `format` (`cube`, `alf4`, `alf4c` or `aml`; `null` for a built-in look) and `lut_size` (points per axis; `null` for a built-in look) next to `group` and `input`. The rows are in the core's order (built-in looks, ARRI's by group number and name, then the person's own by name), so ARRI's libraries are mixed there; the Look tab groups them by library.
- **`import`** prints the id of every look it added (stdout) and a summary (stderr).
  - A `.cube` that no known package claims needs `--input` (exit 2 otherwise; the message names the three words). An ARRI Look File does not need it (it says what it expects).
  - A file that cannot be used (damaged, an `.alf4c` with no creative look, an `.aml` made for another display) is refused in plain words, exit 1.
  - In a folder or zip the other files are still imported. Each refused file is named on stderr with its reason ("`<source>`: Torn.alf4 cannot be used. Its checksum does not match, so the file is damaged. Download it again.", also with `--quiet`) and the exit code is 1, so a script can tell that not everything arrived.
  - ARRI's display LUTs are not imported (`docs/08`): a package or file that holds only those is refused in one sentence, exit 1, nothing written ("This package has only display renderings. Yellowmoon uses its own rendering, so there is nothing to import."); beside looks they are left out and one note says so ("2 files are display renderings, so they were left out. Yellowmoon uses its own rendering."). The summary no longer counts display LUTs.
  - Notes about what an import did print on stderr too: an `.alf4c`'s display transforms are not used; looks that stayed or became the 3D-LUT version of a library; own LUTs that turned out to be ARRI's files, with their old and new ids, and the default look moved along with its id; files that are the same as a LUT already imported under another name.
  - Importing again never duplicates a look, so a repeat import prints no ids and leaves the looks list untouched. Ctrl-C stops between files.
- **`verify`** prints one line per missing or changed file and exits 1 when there is one.
- **`default <look>`** takes what `--look` takes.
- **`bake`** writes `<name>.cube` (33 points, `TITLE` the look's name) into `--out` (default: the folder of the look file) and, with `--preview`, `<name>_contact.png`: a row per photo, Neutral on the left and the baked look on the right, each 480 px on the long edge, in sRGB. The paths are printed on stdout.

## `presets`

`docs/30-presets.md` section 11 is the spec; the commands use the app's folder, file format, lock and Trash, so a preset made here shows up in the app.

- **`list`** prints NAME, GROUPS (ids, as `--groups` takes them) and LOOK (`Film warm (not imported)` when the library lacks it), one line a preset, sorted as the app sorts; a file that cannot be read is a line after the table, `file: reason`. `--json`: `{ "folder", "presets": [{ "name", "file", "groups", "look": { "id", "name" } or null, "look_missing" }], "damaged": [{ "file", "reason" }] }`.
- **`save <name> --from <file>`** reads a settings file (the form of `--settings`) or an exported photo (`docs/30` section 12) and saves the groups in `--groups`, or the groups that differ from the default settings. Nothing differing and no `--groups` is exit 2; a name that exists is exit 2 unless `--replace`; a `--from` that is not a file is exit 2. It prints the name on stdout.
- **`import <file…>`** adds files; a name that exists is exit 2 unless `--replace`, a refused file is exit 2 with its sentence, and the other files still come in. **`export <name> <file>`** overwrites its destination. **`remove <name>`** moves the file to the Trash; these two take a name exactly (any case). A missing preset is exit 3.
- **`render --preset`** is described with the other options; **`render --json`** has `presets: [{ "name", "file", "missing_look" }]` in each photo's record, in the order given (`file` is the path of a preset read from a file, else `null`; an empty list without `--preset`).

## Albums

`docs/31-albums.md` section 8 is the spec. **`ym render <album.ymalbum> [options]`** renders every photo of the album in album order: its stored settings replace the photo's defaults as `--settings` does, then each `--preset`, then the flags, which have the last word. An album with `--settings` is exit 2 ("The album already has the settings of its photos."), and an album with photos, folders or another album is exit 2 ("Give an album on its own, or photos."). A photo that neither of the album's paths finds is an error of `error.kind` `not_found` ("Not found: <path>"); the others go on and the exit code is 1, or 5 when none was found. A file that has changed since the album was saved renders with its settings and says "This file has changed since the album was saved." in `notes`. The album's stored Auto answers are used and no provider is asked, unless `--auto-provider` or `--apple-auto` is given, which asks that provider anew. The files are byte for byte what the app exports for the same album. **`ym info <album.ymalbum>`** prints the album's photos in order with their path, `picked`, whether the file was found and whether its fingerprint matched, and the versions that wrote it (`--json`: one object, `written_by`, `photos`), then the usual `info` block of each photo found. A file that is not an album, is too new or too large is exit 2 with its sentence. `ym` never writes an album.

## `film`

A Film node (`"kind": "film"`) makes the picture look as if it had been shot on a colour film, printed on paper and scanned (`docs/24-film.md`). It has no flag: it goes in a `--settings` file, for example

```json
{ "nodes": { "items": [
  { "id": 2, "kind": "film", "film": { "stock": "kodak_portra_400" }, "grain": { "amount": 120 } }
], "links": [
  { "from": { "node": "input", "port": "picture" }, "to": { "node": 1, "port": "picture" } },
  { "from": { "node": 1, "port": "picture" }, "to": { "node": 2, "port": "picture" } },
  { "from": { "node": 2, "port": "picture" }, "to": { "node": "output", "port": "picture" } }
] } }
```

A stock or paper that is not in the list is a usage error before any photo is opened: `Unknown film stock "x". Run "ym film list" to see the stocks.` (or `Unknown film paper "x". Run "ym film list" to see the papers.`). A photo with a live Film node is rendered on the device when there is one, like any other (`docs/24` §3.9c); on the CPU (`--cpu`, or no device) it is slow (about 15 seconds for 24 MP on four threads for the Film node alone).

- **`list`** prints a table with the columns ID, NAME, KIND (`colour negative`, `cine negative`, `slide`, `paper`), ISO and MATCHING PAPER (the paper `"paper": null` stands for; `-` for a slide and for a paper), the 20 film stocks first and then the 6 papers, in the order of `data/film/params/names.json`, then a blank line and the credit line: "Modelled on published data. Film profiles by Andrea Volpato (spektrafilm), CC BY-SA 4.0. Not affiliated with Kodak or Fujifilm." The two cine print films are not listed (they stay hidden until their lamp is sourced); a cine negative's matching paper is the still paper `kodak_portra_endura`, which stands in for them. `--json` prints `{ "stocks": [...], "papers": [...], "profile_version", "credit" }`: a stock is `{ "id", "name", "kind" (`colour_negative`, `cine_negative` or `slide`), "maker", "iso", "paper" }` (`paper` null for a slide) and a paper `{ "id", "name", "maker" }`. A missing or damaged `data/film` is exit 2 with "Yellowmoon's film data is missing." and what to do.
- **The export's XMP** says which data made the picture: `ym:FilmData` holds, for each live Film node, `<stock> on <paper>` (a slide: the stock alone), then `profiles <data version>; engine <engine version>` and the credit line. A photo without a live Film node has no `ym:FilmData`.
- **`ym doctor`** has a `Film` row, `28 profiles, data version 0.3.2` (the profile files present and the version of `names.json`; a checksum that does not match `SHA256SUMS` is added to the row), and `--json` a `film` object `{ "profiles", "data_version", "problem" }`.

## `lenses`

- **`list`** prints a table with the columns ID, NAME, FLARES, EDGES (the starting amounts the card moves to when the lens is chosen), DESIGN (the design the lens was computed from) and LINE (the sentence the card shows under the name), in the menu's order. `--json` prints `{ "lenses": [...] }`, one object per lens in the shape of the app's `lens_list` and `Core::lens_list`: `kind` (the id), `name`, `line`, `start_flares`, `start_edges`, `version` and `design_source`. A missing or damaged `data/lenses` is exit 2 with a sentence that says so.

## `doctor`

A text report whose first sentence says what it includes (the version, the GPU, the render path, whether each Auto provider is available, the model weights and their hashes, the camera profiles, how many looks are imported, the folders and where Claude Code and Antigravity were found) and that it leaves out photos, file names, locations and look names. `--json` prints the same facts as one object. Model weights are everything under `data/models/` except the illuminant models of `models/illum/` (listed separately, each with its SHA-256) and the metrics: today Auto crop's model, `crop/cropnet.safetensors`.

- **GPU.** The section reads "none, CPU fallback (reason)" when no device opens. It reports the adapter whatever the policy does with it (a software adapter that `auto` leaves alone, and the one on a machine where `YELLOWMOON_GPU=off`, are listed), then the policy in force and where it came from (`GPU policy`, for example `auto (default): uses the CPU, only a software adapter was found; YELLOWMOON_GPU=on uses it`), the stages `auto` runs and the ones `on` and `require` run (`GPU stages`) the Metal working-set limit (`GPU Metal limit`, for example `1.5 GiB (working set; the GPU budget uses 0.75 of it)`, or `none (…)` with the reason in a short sentence: `not a Mac, so no Metal limit`, `Metal did not answer`, `no Metal device has the adapter's name`, `N Metal devices have the adapter's name, so the right one is not known`, `Metal gave no limit for the device`, `no GPU adapter opened`) and the memory budgets (`RAM  8 GiB (set by YELLOWMOON_RAM_GB)`, a row that appears only when the development switch of `docs/17` is in force; `Memory budget`: CPU and GPU, lowered for a GPU that shares the memory of the CPU and capped by the Metal limit, `docs/01-architecture.md`, `docs/17-gpu.md` section 8). `--json` adds `gpu_policy` (`setting`, `source`, `warning`, `uses_gpu`, `reason`, `stages`, `auto_stages`, `all_stages`) and `memory_budget` (`cpu_bytes`, `gpu_bytes`, `shared_memory`, `ram_override_bytes`, and, from H-17, `metal_limit_bytes`: the limit in bytes or `null`; `metal_limit_reason`: the sentence or `null`; `metal_factor`: the share the budget uses, 0.75; `metal_devices`: the Metal devices read, each with `name`, `recommended_max_working_set_bytes`, `has_unified_memory`, `is_low_power`, `is_removable`, empty when no adapter opened or off macOS).
- **Scene model** (`docs/35` §6.2, kept from `docs/34` §8, RG-09). The row `Scene model`, before `Masks`, says whether the scene model (the segmenter that finds the sky, the foliage and the rest) can run: `ready · segmenter sha256 1ff3664ebcff247f · skin sha256 …` (the first 16 characters of each SHA-256), `ready, without skin (the skin weights are missing) · segmenter sha256 …` (a scene with no skin), or `not available (the segmenter's weights are missing)` (or `damaged`: the file is not the one `models/eomt/SHA256SUMS` lists). The segmenter is `models/eomt/eomt_coco_panoptic_small.f16.safetensors` and the skin network `models/mediapipe/selfie_multiclass_256.f32.safetensors`; both files are read and hashed for this row, and also listed with `Model weights` (from the same hash). `--json` has `scene_model: { "available": bool, "skin": bool, "segmenter": { "file", "state", "sha256" }, "skin_network": { "file", "state", "sha256" } }` with `state` one of `ready`, `missing` (the file or its line of `SHA256SUMS` is not there; `sha256` is `null` for a missing file) and `damaged`.
- **Surface model** (`docs/36` §3.2, RL-07). The row `Surface model`, after `Scene model`, says whether the Relight node's surface model can run: `ready · sha256 a171cc9b3c5629c9` (the first 16 characters of the SHA-256), or `not available (the surface weights are missing)` (or `damaged`: the file is not the one `models/normal/SHA256SUMS` lists). The file is `models/normal/moge_2_vits_normal.f16.safetensors`; it is read and hashed for this row, and also listed with `Model weights` (from the same hash). `--json` has `surface_model: { "available": bool, "weights": { "file", "state", "sha256" } }` with `state` as for `scene_model`.
- **Fill model** (`docs/37` §6.5, OR-14). The row `Fill model`, after `Surface model`, says whether the Object Removal node's Fill method can run: `ready · sha256 2154bf288efb2a80` (the first 16 characters of the SHA-256 of Big-LaMa's weights, which is the pin of `models/inpaint/SHA256SUMS`), or `not available (the Fill weights are missing)` (or `damaged`: the file is not the one the pin lists). Heal needs no weights, so the node still heals without them. The file is `models/inpaint/big_lama.f16.safetensors`; it is read and hashed for this row, and also listed with `Model weights` (from the same hash). `--json` has `fill_model: { "available": bool, "weights": { "file", "state", "sha256" } }` with `state` as for `scene_model`.
- **Masks** (from 0.2.0, `docs/23` §9). The row `Masks`, after `Model weights` (and before `Illuminant models`), lists the kinds of mask this machine can make, in the order of the Add mask menu, and, for the others, why not, kinds that share a reason named together. **Subject and People are as this machine answers**: on a Mac `ym doctor` asks Vision (each request is tried on a 64 × 64 picture, once), so with the SAM weights on a Mac that supports both the row is `Object, Subject, People, Background, Linear, Radial, Brush, Colour range, Brightness range` (from 0.2.2, with the depth weights too, `Object, Subject, People, Background, Depth, Linear, …`), on Linux `Object, Background, Linear, Radial, Brush, Colour range, Brightness range · not available: Subject and People (this is not a Mac that supports them)`, and on a Mac whose Vision does not run the requests (a virtual Mac) `… · not available: Subject and People (this computer can't make them)`, or `(this Mac's macOS is too old for them)` below macOS 14 (a reason that only one kind has says "it", and Subject may be supported while People is not); without the weights `Subject, People, Background, … · not available: Object (the SAM weights are missing)`, and, from 0.2.2, without the depth weights `… · not available: Depth (the depth weights are missing)` (the two weights are two files with two reasons, so Object and Depth are not named together even when both are missing: `Object (the SAM weights are missing), Depth (the depth weights are missing)`). Depth runs on the CPU, so no computer lacks it for any other reason. **The weights are read and checked against `SHA256SUMS` for this row**, so a file that is cut short or changed is `weights_missing` here as it is for an export. `--json` has `masks: { "kinds": [ "object", "subject", "people", "background", "linear", "radial", "brush", "color_range", "brightness_range" ], "unavailable": {} }` (from 0.2.2 `"depth"` follows `"background"`) where both are supported, and `"unavailable": { "subject": "not_a_mac", "people": "not_a_mac" }` with the two kinds left out of `kinds` where they are not (without the weights `object` is not in `kinds` and `"object": "weights_missing"` is in `unavailable`), the wire names of the reasons being `weights_missing` (the SAM weights are missing or damaged: Object; the depth weights: Depth), `not_a_mac` (Subject and People on a computer that is not a Mac), `macos_too_old` (a Mac whose macOS is older than the Vision requests need) and `not_supported` (the Mac cannot run the Vision request, or this build of Yellowmoon has no Vision code). The list is the one `mask_kinds()` gives the app, and a photo that needs a kind that is not in it fails with `error.kind` `mask` (*Settings*).
- **Apple Auto** (`docs/19-apple-auto.md` section 8). The row `Apple Auto` after `Render path` reads `available · Apple Intelligence · AFM 3 Core · macOS 27.0.1 (27A404) · prompt 3 · table 2` (the version string of `docs/19-apple-auto.md` section 7, with ` · edited instructions (<digest>)` when the preference holds the person's own instructions and ` · turned off in Preferences` when the preference is off) or `not available (this is not a Mac)`. `--json` has `apple_auto: { "available", "reason", "model", "os", "preference", "instructions", "instructions_sha256", "prompt", "table" }` (`reason` the wire name, `not_a_mac`, …, or null; `model` and `os` null where it is not available). It is `Core::apple_auto_status` without a session: the advisor `ym` uses (`ym_apple::system_advisor`, read now) and the preference. The report writes nothing.

### `doctor --bench FILE [--repeat N]`

Instead of the diagnostics, times the render path on one photo, on the path the graphics policy picks (`YELLOWMOON_GPU`, else `auto`; `off` is the CPU reference), and prints the result as short lines or, with `--json`, as one object (`"bench": 1`). It reports:

- the compile time of each kernel set on the device (`view`, `raw`, `tail`);
- the decode;
- the views: fit in a 1440 x 960 and a 2880 x 1920 cell, cold and with the frame cache off, the first sharp 100 % frame, a colour-only edit and the thumbnail, each with the wall time of its stages as the renderer reports them and the device that made it;
- the exports through the queue the app and `ym render` share (JPEG, 16-bit TIFF, 16-bit PNG): wall time, render and encode time, size, device;
- the repeat check (`--repeat N`, 1–1000, default 10): the same JPEG at a long edge of 2000 px N times, whose bytes must be equal (`repeat.identical`);
- the peaks (the host ledger, the device pool in use and allocated) and the device counters;
- where the adapter has `TIMESTAMP_QUERY` (Metal, Vulkan on hardware; not a software adapter), the GPU time of each pass label in each phase (`gpu_passes`: label, count, total and longest in ms, from timestamp queries).

It names no file, no folder and no look: the photo is its camera model and size. Apple Auto is off for the bench (the core gets no advisor): it times the render path, and a call to Apple's model is not part of it. A policy that needs a device and finds none is exit 4. `tools/dev/mac-gpu-check.sh` runs it for the Mac session and puts it in one JSON file with the suites.

## Auto providers on the command line

`docs/19-apple-auto.md` describes Apple's model, the picture every provider sees, the steps and the table; `docs/22-auto-providers.md` the four providers (Default Auto, Apple Intelligence, Claude Code, Antigravity). This section is what the CLI does with them (`docs/22` sections 13 and 14 have the decisions).

**Wiring.** `render` and `info` hand the core the advisors the app has (`ym_apple::system_advisor()`: Apple's on-device model where it is available, the reason it is not everywhere else, the test advisor with `YELLOWMOON_TEST_APPLE_AUTO=fake`; and `ym_agents::system_advisors(StartProbe::Never)`: Claude Code and Antigravity, or what `YELLOWMOON_TEST_AUTO_PROVIDERS` says they are, `docs/22` section 15.3) and the choice of the run: `AutoChoice::FromPreference` without `--auto-provider`, so by default `ym` makes the app's picture on the same computer, and `Provider(p)` with it. It reads the saved `auto_provider` and `auto_consent` with `PreferencesStore` first. When the provider the run will use is a program (named, or saved in the preferences with its consent saved), it calls `refresh` and `settle` (30 s at most) on that one advisor before the core opens, so no run starts with `checking`; a run that does not use a program never starts one, and a saved program whose consent is not saved is not started by any command (its photos say `not_consented`). `--auto-provider` and `--apple-auto` are one option in two spellings (`--apple-auto on` is `--auto-provider apple`, `off` is `--auto-provider yellowmoon`), and giving both is a usage error (exit 2). `--auto-instructions FILE` (or `--apple-auto-instructions FILE`, giving both is a usage error) is read as before and goes to whichever provider acts. Ctrl-C stops the programs a request or a probe started and waits for them (the advisors are registered with the interrupt handler before the start-up probe), and the session's drop cancels them and waits too.

**What it prints on stderr.** Once per run each, as warnings (`--quiet` hides them), after the core opens:

- **Not available**, only when the run **named** the provider: for Apple Intelligence "Apple Auto is not available on this computer (<reason in words>). Default Auto is used."; for Claude Code and Antigravity "Claude Code is not available on this computer (it isn't installed). Default Auto is used." or, for a program that is there but cannot be used, the hint of `docs/22` section 3.4 followed by " Default Auto is used." (for example "Claude Code is installed but not signed in. Open Terminal, run claude and sign in. Default Auto is used."). A run that only follows the saved choice says nothing, as the app hides its row. The run goes on with the same exit code and Default Auto. `render` reads the availability again just before it queues the export, as the app does before each export (`docs/19-apple-auto.md` section 1; with the same short wait while a program still reads `checking`): when the run wanted a provider (named, or saved with its consent), it was available and has gone since, it prints the same sentence then (still once per run) and the export uses Default Auto.
- **A cloud provider acts**, named or saved: "Claude Code will send a 768 px picture of each photo and the instructions to Anthropic." ("…to the service your Claude Code is set up to use." when its `apiProvider` is not `firstParty`); "Antigravity (agy) will send a 768 px picture of each photo and the instructions to Google." (`ym_core::auto_provider::cloud_notice`).
- **The breaker**: "Claude Code failed three times in a row (<the last failure in words>). Photos it doesn't answer use Default Auto." when an advisor stopped asking during the run (read after the run's waits).

**Auto crop.** `ym info FILE --suggest-crop[=ASPECT]` (ASPECT `original`, the default, `free`, `1:1` or `square`, `4:5`, `16:9`; any other is a usage error, exit 2) adds the proposal of the Crop panel's Auto (`docs/20-auto-crop.md` §8) for the photo as the camera turned it: a text row **Auto crop**, for example `Levelled by 1.4° · frame 0.0412 0.0310 0.9176 0.9380 (from the picture)` or `Already level · whole photo kept (from the picture)`. Without the flag `info` renders nothing. `ym render --auto-crop[=ASPECT]` applies the proposal: each photo gets its angle and first frame (no crop for the whole photo at 0°), its settings show the crop; a photo with no proposal keeps its settings' crop, with a warning. The crop is the one the panel's Done sends, so an app export with an Auto crop and `ym render --auto-crop` (or `--settings` with that crop) write the same bytes. Every frame lies inside the straightened photo at its full size, so an Auto crop has no empty corner ("No border in photos", `docs/20` §7 step 8). Tests: `tests/info.rs` (the row, the hidden JSON equal to the session's answer, a bad aspect), `tests/render.rs` (`--auto-crop` crops to the proposal and matches the same crop through `--settings` byte for byte; the whole photo is no crop; a crop from `--settings` is replaced; a bad aspect).

**Waiting.** When a provider acts, `ym render` and `ym info` wait for the answers of the photos they develop (`Session::wait_idle` waits for the session's Auto workers too), so the settings, the JSON and the files carry the provider's values. The export of a photo waits for its burst's answers, as the app's does. While every photo is developed and answers are still coming, the progress line (a terminal only) reads `Asking Claude Code [bar] 3/12` (the provider's name) instead of `Developing` (`Reading` for `info`). With Claude Code, two photos are asked at once.

**The hidden JSON** (`docs/22` section 14.1). `--json` is not part of `ym` for users (0.2.0); this is the shape Yellowmoon's own tools and tests read, described in `docs/13-testing.md`.

- `auto_source` is `rule`, `apple`, `claude` or `agy`: which Auto made the photo's automatic values, as `ym:Auto` records it (the provider's name also for a photo that failed but takes its burst's steps).
- `auto_advisor` is in every `info --json` record of a developed photo and in a `render --json` record of a photo a provider acted on (answered, failed or pending); keys sorted, all present: `{ "api", "image", "instructions", "instructions_sha256", "model", "os", "prompt", "provider", "reason", "reproducible", "schema", "state", "table", "tool_version" }` with `steps`, `scene` and `plan` when the photo was answered.
  - `provider` is `yellowmoon`, `apple`, `claude` or `agy`. `state` is `answered`, `failed`, `off`, `unavailable` (or `pending`, only for a run that was interrupted).
  - `reason` is the wire name of why the provider is not available (`not_a_mac`, `apple_intelligence_off`, `not_installed`, `signed_out`, `too_old`, `not_consented`, …) or why the request failed (`timeout`, `rate_limited`, `not_signed_in`, `cli_failed`, …), else null.
  - `model` names the model that answered or was asked (for Claude Code the id the service served, as the alias `sonnet` is not a fixed model); `os` is Apple's macOS build (null for the programs); `tool_version` and `api` come from the program; `instructions` (`default` or `edited`) and `instructions_sha256` (the first 12 hex digits of their SHA-256) name the instructions it read, null when none was; `prompt`, `table`, `schema` and `image` are the provider's constants (null for `yellowmoon`; `schema` and `image` null for Apple); `reproducible` is true for Apple, false for the programs and null for `yellowmoon`. The program's path and messages are never in it.
  - `steps` are the photo's own answer, as `ym:AutoAdvisor` records them (the steps in effect can be its burst's, `docs/19-apple-auto.md` section 5; a program's or Apple's message of a failure is `auto.apple.message`): `exposure` −3…3; `highlights`, `shadows`, `blacks`, `contrast`, `white` (the warmth), `tint`, `saturation` −2…2; `shadow_color` `none`, `teal`, `blue`, `green`, `amber` or `magenta` and `highlight_color` `none`, `warm`, `gold`, `cool` or `pink`, each with a `…_strength` 1…3; `null` for a value the model left empty, which sets nothing.
- `apple_auto` stays for **one version** and is deprecated: exactly what `docs/19` section 8 described, for the provider `apple` (`{ "state", "reason", "model", "os", "instructions", "instructions_sha256", "prompt", "table" }` with `steps`, `scene` and `plan` when answered); for every other provider it is `{ "state": "off" }` (`info --json` has it for every developed photo; `render --json` only for a photo Apple Intelligence acted on), so a script that looks for `apple_auto.state == "answered"` still finds the photos Apple graded and none of Claude Code's.
- In every run, whoever acted: `auto` has `provider` (the chosen provider's wire name), `source` (the four values of `auto_source`), `apple` (`{ "state": "off" }`, or `{ "state": "unavailable", "reason": "not_installed" }` and the like, or the provider's answer with its `info`: `provider`, `model`, `os` (`""` for the programs), `prompt`, `instructions`, and for the programs `tool` as `{ "version", "api", "auth" }`; the key keeps the name `apple`), `apple_steps` (null without an answer), `auto.main` has `contrast`, `saturation`, `highlights`, `shadows`, `black` (0 without an answer), `balance_shadows`, `balance_highlights` (`[0, 0]`); the object has `auto_source`; in `settings`, Main's `grade.contrast`, `.saturation`, `.highlights`, `.shadows` and `.black` are `{ "kind": "manual", "value": 0 }` and its `grade.color_balance.shadows` and `.highlights` are `{ "kind": "manual", "point": [0, 0] }`: Auto pinned to the number or point it resolved to, as for exposure (`docs/19-apple-auto.md` section 5). A script must read those as objects, not as numbers or points. `auto.contrast` and the rest are `auto.main.contrast` and so on (`auto` is grouped by node, above).

**The text of `ym info`** has a row **Auto grading** after Auto white (where the Automatic card puts the provider's rows). It starts with the provider's name, then says what the steps in effect do, in the order of the table (exposure, highlights, shadows, black, contrast, warmth, tint, saturation, the shadows' colour, the highlights' colour) and only those that were set and change something, then the scene and the plan, joined with ` · `:

- `Claude Code · Brighter +0.3 EV · highlights -20 · contrast +15 · teal shadows (medium) · scene "Harbour in morning light" · plan "Cool, crisp morning with teal shadows"`
- `Apple Intelligence · Darker -0.3 EV · warmer 10 mired · tint +5 · saturation -15 · scene "…" · plan "…"` (the table's numbers; the white in mired of a warmer or cooler picture)
- `Claude Code · No change · scene "…"` when every step that was set is keep or none
- ` (shared with its burst)` after the changes when the burst's steps are not the photo's own
- `Default Auto` (provider `yellowmoon`)
- `Failed (Claude Code reported a rate limit); Default Auto` (the failure in words, `docs/22` section 9.1; for a failure of no known kind: `Failed (an error: <message>)`), or `Failed (…); its burst's answer: <changes>` when the burst has steps
- `Not available (Claude Code isn't signed in)` (the clause of `docs/22` section 3.4; for a saved program whose consent is not saved the row says `Not available (you haven't agreed to send photos to Claude Code yet)`, because such a run does not start the program)
- `Waiting for Claude Code` (an interrupted run)

The scene, the plan and a message go through the escaping of text from outside.

**`doctor`** refreshes every advisor and waits at most 30 s for them (a program that hangs ends at its own probe limit). `doctor --json` (a different command: it stays, see `docs/13-testing.md`) has an `auto` object (`docs/22` section 13.3): the saved choice (`preference`), the provider in effect (`effective`), the `consent`, the instructions (`instructions`, `instructions_sha256`), the `table` and each provider under `providers` (`state`, `reason` and, for Apple, `model`, `os` and `prompt`; for the programs also `path`, `tool_version`, `model` (the alias or slug until a request has answered), `api`, `auth`, `prompt`, `schema` and `image`); `path` is the person's own and appears here only. The old `apple_auto` object stays for one version, for Apple only. The text rows after **Render path** are **Auto grading**, **Apple Intelligence**, **Claude Code** and **Antigravity (agy)**; the first sentence of the report names the two programs' places among what it includes.

**`ym grade`** (`docs/35` section 10) is the one command whose provider is a program and nothing else: `--auto-provider claude` or `agy` is the consent for the run (as `docs/22` D16), without it the saved `auto_provider` is used when it is a program and the app saved its Reference Grade consent. The photo's own Auto stays Default Auto, whatever the saved choice is; the advisor of the program is probed and waited for (30 s at most) before the core opens, and Ctrl-C cancels the grade as well as stopping the programs the advisors started.

**What does not use a provider.** `doctor --bench` and `looks bake --preview` (a contact sheet of the Signature look's development against Neutral, from its own session) give the core no advisor. The golden tool (`tools/golden`: `ym render --cpu --apple-auto off`, and its stand-in binary refuses a render without it), the parity tests' Default Auto legs (`tests/parity.rs`, `tests/parity_gpu.rs`), the snapshots of `render --json` and `info --json`, the auto-exposure study (`tools/eval/autoexp.py`), the blind demosaic test (`tools/eval/demosaic/blind_look.py`) and the metadata oracle (`tools/oracle/compare_metadata.py`) pass `--apple-auto off` or `--auto-provider yellowmoon` (the same): they are about Default Auto or the metadata, the same on every machine, and a provider's answers never tune anything of ours (`docs/19-apple-auto.md` section 7). `tools/readme` and `tools/social-card` do not run `ym`.

The tests of this crate run the binary with `YELLOWMOON_TEST_FACES=fake` where a Face Refinement node is rendered (`ym_core::pipeline::FaceModel::fake_default`: two faces at fixed places of the picture, a 24 px floor, `ym-retouch`'s mock models, so the 20 MB of face weights are not needed; the app reads the same variable, so the parity tests give the same bytes). `YELLOWMOON_TEST_SCENE=fake` gives `ym` and the app the deterministic fake scene model (`ym_core::pipeline::SceneModel::fake_default`), so that the 48 MB of segmenter weights are not needed by a test; no test of `ym` uses it until the Reference Grade of `docs/35` measures elements (AG-06); without it `ym` uses the weights in `data/models/eomt` and `data/models/mediapipe`. They run the binary with `YELLOWMOON_TEST_DEPTH=fake` where a Depth row is rendered (`ym_core::pipeline::DepthModel::fake_default`: a map made from the picture's own tones and rows, so the 50 MB of depth weights are not needed; the app reads the same variable, so the parity tests give the same bytes); without it `ym` uses the weights in `data/models/depth` and a copy with none stops a photo with a Depth row at the `mask` error (`docs/23` §3.10a). Nothing in the command line changed with the interface of the Depth mask (the retry and the Show depth view are the app's). They also run the binary with `YELLOWMOON_TEST_VISION=none` (Subject and People not supported, whatever this computer can do, so the sentences of `docs/23` §3.10 are the same on a Mac with Vision), and with `YELLOWMOON_TEST_VISION=fake` (`ym_core::vision::FakeVision`: both requests supported, a soft mask made up from the picture) for the tests of what a Subject or People row does; `system` is this computer's own Vision (the parity leg that CI's macOS jobs run). The tests of this crate run the binary with `YELLOWMOON_TEST_APPLE_AUTO=none` (Apple Auto not available, for the reason a build without the bridge gives on that platform, so they get the rule even on a Mac with Apple Intelligence) **and** `YELLOWMOON_TEST_AUTO_PROVIDERS=none` (neither program is found, so a developer's own Claude Code is never started): `Sandbox::ym`, the `ym()` helpers of `tests/cli.rs` and `tests/info.rs` and every direct spawn of the binary set both (`common::NO_APPLE_AUTO`, `common::NO_AUTO_PROVIDERS`); they ask for the test advisor where they want it (`Sandbox::ym_fake`) and for the two programs' doubles through `Sandbox::ym_provider` (`YELLOWMOON_TEST_AUTO_PROVIDERS=claude=available` for the in-process fake, `claude=exec:<ym-fake-claude>` for the real advisor against the double). `src-tauri/tests/app_cli_parity.rs` and the golden tool pass `--apple-auto off`.

## Examples

```
ym render ~/Pictures/Lisbon --look neutral --format jpeg --long-edge 3000 --out ~/Exports
fd -e ARW . /Volumes/A1 | ym render - --format tiff --bits 16 --out ~/Exports
ym looks import ~/Downloads/<ARRI look package>.zip
ym render ~/Pictures/Lisbon --apple-auto off --contrast 10
ym render DSC04204.ARW --lens vintage --flares 60 --anamorphic 40
ym render ~/Pictures/Lisbon --settings sky.json --look neutral   # sky.json is a graph of nodes (Settings)
ym lenses list --json | jq '.lenses[].kind'
ym grade DSC04204.ARW --reference still.jpg --auto-provider claude --out-settings grade.json
ym render DSC04204.ARW --settings grade.json --out ~/Exports   # renders the grade like the app
```

## Install

- The binary ships inside the app bundle as a Tauri sidecar (`bundle.externalBin` is `binaries/ym`, so it is `Contents/MacOS/ym`), so it is signed, shipped and auto-updated with the app. It cannot collide with the app's own binary `Yellowmoon` on a case-insensitive volume.
- The Homebrew cask links it onto PATH (`binary` stanza).
- A `.dmg` install gets the menu item "Install Command-Line Tool…", which creates `/usr/local/bin/ym` (asking for admin rights through macOS) or `~/.local/bin/ym` if the user prefers, as VS Code does for `code` (`docs/12-distribution.md`, Install paths).
- Scope for V2: a CLI-only Homebrew formula; Shortcuts actions through App Intents.

## Manual pages

`man ym` and one page for each command, named as `git` names its pages: `man ym-render`, `man ym-looks-import`. One page for everything would be some 25 screens with options of the same name under different commands.

The pages are generated files, committed in `crates/ym-cli/man/`. They are made from the clap definitions in `crates/ym-cli/src/cli.rs` by the test module `crates/ym-cli/src/man.rs` with `clap_mangen`, which is a dev-dependency only and not in `ym`. After a change of a command, an option or a help text, update them and commit the result:

```
YM_UPDATE_MAN=1 cargo test -p ym-cli --bin ym man
```

`cargo test` fails when a committed page differs, when a visible option is missing from its page or when a page holds the version or the commit. The pages have no date, version or commit, so a version bump does not change them. Every sentence in them is one that `--help` prints. The synopsis is the usage line of `--help`; the section headings are those of a manual page (NAME, SYNOPSIS, DESCRIPTION, OPTIONS, SUBCOMMANDS, EXAMPLES, EXIT STATUS) and the option groups of `--help`. There is no FILES section.

## Tests

- `assert_cmd` and `insta` snapshot tests for `--help` of every command, the hidden `info --json` on fixtures, and the exit code of each failure.
- **The documentation is tested** (`crates/ym-cli/tests/docs.rs`, `the_cli_documentation_and_the_help_agree`; `docs/23` §11): it reads this file and `ym render --help` and fails on any difference. Every long option of `RenderArgs` that sets a field of a node has a row in *Where the flags land* with the node and field it sets, and every row names a real option; the help's closing paragraph lists the same flags for the Input, Main and the Output; the example file of *The node-first form* is extracted from this file, read with `DevelopSettings::from_value`, validated and written back unchanged; the per-file example parses as `--settings` does; and the sentence for the form of Yellowmoon 0.1 is the same here, in `docs/23` §3.12 and in the error the code returns.
- **Snapshots and tests that change with node-first settings (N-02)**: `snapshots/cli__help_render.snap` (the closing paragraph and the `--settings` text above; every other `--help` snapshot is unchanged); `snapshots/render__render_json_shape.snap` and `snapshots/apple_auto__render_json_shape_apple_auto.snap` (the `settings` and `auto` objects); `snapshots/info__json_snapshot_of_a_synthetic_a7r_iv.snap` (the same two objects of `info --json`); the tests that read paths such as `["settings"]["exposure"]` or `["auto"]["exposure_ev"]` in `render.rs`, `parity.rs`, `info.rs`, `apple_auto.rs`, `auto_providers.rs` and `lenses.rs` (now `["settings"]["nodes"]["items"]…` through a small helper of `tests/common`, and `["auto"]["input"]["exposure_ev"]`); every settings file the tests write (`render.rs`, `parity.rs`, `lenses.rs`: node-first); and one new test that a flat file is refused with the sentence above (exit 2, nothing rendered). The golden tool's manifest and `truth_settings` are node-first (`tools/golden/README.md`). **N-03** (pipeline 0.9.0) changed `tests/cli.rs` (`ym --version` and `ym doctor --json` print `pipeline 0.9.0`) and `snapshots/info__json_snapshot_of_a_synthetic_a7r_iv.snap` (`pipeline_version`); the doctor snapshot holds only the shape (`"string"`) and did not change. **N-13** (raster masks, Brush) changed `snapshots/cli__doctor_json_shape_no_adapter.snap` (the `masks` object), `tests/cli.rs` (the Masks row and the `masks` object), `tests/render.rs` (a Brush row renders from `--settings`; a Subject, Object or Background row fails with `mask` while the other photos go on), `tests/parity.rs` (`masked_nodes()` has a Brush row with Grow, Feather and Refine edges in place of the Object row that selected nothing) and `tests/parity_gpu.rs` (a Brush on six export tiles); the help text did not change. **N-15** (Background from blur) changed `snapshots/cli__doctor_json_shape_no_adapter.snap` (`background` leaves `masks.unavailable`), `tests/cli.rs` (the Masks row and the `masks` object: Background first among the kinds, a reason that one kind has to itself says "it"), `tests/render.rs` (a Background row renders from `--settings`; an Object row fails with `mask`), `tests/parity.rs` (`masked_nodes()` gains a Background row; the app and `ym` write the same bytes); the help text did not change. **D-04** (Depth) changes the same files again: `snapshots/cli__doctor_json_shape_no_adapter.snap` (`depth` in `masks.kinds` or `masks.unavailable`), `tests/cli.rs` (the Masks row and the `masks` object), `tests/render.rs` (a Depth row renders from `--settings` with a fake or the real model; without the weights it fails with `mask` while the other photos go on) and `tests/parity.rs` (the app and `ym` write the same bytes for a Depth row); the help text does not change. **Later tasks** change these again where they change `ym`: the `mask` error and the Masks line follow Object (N-18) and Subject and People (N-19) as each is built.
- App/CLI parity (`tests/parity.rs`): export through `ym-core`'s app path (`Core::export_start`, what the Tauri commands call) and through the binary; the files must be byte-identical. It covers JPEG, TIFF (8 and 16 bit, none, LZW and ZIP), PNG (8 and 16 bit), DNG, the Display P3 and Rec.2020 spaces, a long edge, a folder with a name template, settings given as options, settings given as a file, and a photo of several export tiles exported with different decode-thread counts. It runs with Default Auto on both sides (no advisor in the app's core, `--apple-auto off` for the binary). Its Apple Auto leg gives both sides the test advisor (`FakeAdvisor` in the core, `YELLOWMOON_TEST_APPLE_AUTO=fake` for the binary) and compares a JPEG, a 16-bit TIFF and a DNG of a folder of two photos; its Claude Code leg does the same with the in-process fake provider (`FakeProvider` in the core, `YELLOWMOON_TEST_AUTO_PROVIDERS=claude=available` and `--auto-provider claude` for the binary), and the files record `ym:Auto` `claude` and a `ym:AutoAdvisor` that says the answer is not reproducible.
- Apple Auto (`tests/apple_auto.rs`, with the test advisor on every machine): the hidden `render --json` (`auto_source`, `apple_auto`, the values in the settings), `--apple-auto off` and `on` (the notice where Apple Auto is not available), the saved choice and its migration from the old `apple_auto` field, `info --json` and its text row, `doctor` JSON and text, `--contrast`, `--saturation`, `--highlights`, `--shadows` and `--black auto`, the instructions (the preference, `--auto-instructions` and its old name on `render` and `info`, an empty file, a final line break, a file too long or missing), `ym:Auto` and `ym:AutoAdvisor` in the XMP, two renders byte-identical and their settings reproducing the file.
- Auto providers (`tests/auto_providers.rs`, on Linux and macOS in `.github/workflows/agents.yml`, `docs/22-auto-providers.md` section 16): `--auto-provider` and its alias, `--auto-instructions`, the saved choice and its consent, the stderr sentences, `auto_advisor` and the legacy `apple_auto` shapes, `doctor` with each provider in each state, and a full `render` against the test double `ym-fake-claude` (the real process route, two photos at once, Ctrl-C leaving no child running and no temporary folder, also with a program that ignores `SIGTERM` and during the start-up probe, a saved program nobody agreed to starting no process, the breaker's sentence) and against in-process fake providers (`YELLOWMOON_TEST_AUTO_PROVIDERS`).
- Film (`tests/film.rs`, `tests/docs.rs`, `tests/parity.rs`): `ym film list` as text and as JSON against the core's catalogue (20 stocks, 6 papers, the matching papers, the credit line), a missing film folder (exit 2), the `Film` row of `ym doctor`, a Film node in a `--settings` file and an unknown stock refused before any photo is opened (exit 2), the documentation of `docs/10` against the list and the code word for word, and the app and `ym` writing the same JPEG, TIFF 16, PNG 16 and DNG for a graph with a Film node, a mask and grain.
- Lens (`tests/lenses.rs`, over a synthetic `data/lenses`): `ym lenses list` as text and as JSON equal to `Core::lens_list`, a missing lens folder, `--lens` with its starting amounts and an amount that beats them, the options against a settings file, out-of-range amounts. `tests/parity.rs` has the same lens through the app's export, the options and a settings file, byte for byte.
- `ym grade` (`tests/grade.rs`, over the test double `ym-fake-claude`: `cargo test -p ym-agents` builds it, `YM_REQUIRE_FAKE_CLI` makes a missing one a failure): a grade ending `done` writes the container and exits 0; the rounds limit exits 0 with its sentence; a rate limit after round 1 exits 1 with round 1 written; a crash before any round exits 1 with an empty container; `--node` on a container (second run from the first run's document, no second container) and on a node that is not one; `--json`; the rounds and their order on stderr; the small-model warning; no program named or saved, `apple` and `yellowmoon`; the saved program with and without the app's grade consent; a program that is not installed; a reference that is too small and a photo that is missing; the photo never written; the document rendering with `ym render`; Ctrl-C (`SIGINT` to the child during round 1: exit 130, the structure pass written, no temporary folder left). Unit tests in `src/grade.rs` cover where the container goes. `crates/ym-agents/tests/no_network.rs` covers `ym-cli`.
- Hostile text (`tests/hostile_text.rs`) and `doctor --bench` (`tests/doctor_bench.rs`).
- Golden runner (`tools/golden`) calls `ym render --json` (the hidden flag) on the golden set on every commit and compares ΔE00 to stored references.

Not covered by a test: the progress line and the TTY-only behaviour (a test would need a pseudo-terminal; the unit tests cover the bar), and a missing data folder at the level of the binary (it is covered at the unit level, `core_failure`, because debug builds fall back to the workspace's `data/`, `docs/01-architecture.md` Finding `data/`). The notice before the export, when a provider goes away during a run, is covered by a unit test over a core with a switchable advisor (`runtime::tests`), since the test advisors of the binary do not change while it runs.
