/**
 * Types for the IPC contract between the webview and the Rust core (`docs/01-architecture.md`
 * §IPC between webview and core). Everything that crosses the bridge is typed here, and
 * nowhere else.
 *
 * This file is the hand-written contract the screens are written against. `bindings.ts` is what
 * `tauri-specta` generates from the Rust commands and types (`cargo test -p yellowmoon-app
 * bindings` keeps it current); `contract.ts` makes `tsc` fail when the two disagree, and the
 * Rust tests compare the field names and variants of this file with the generated ones, so a
 * drift on either side is an error in CI rather than a surprise at run time. The generated file
 * is looser in places (`NodePatch` allows `null` in every field, `UpdateState.percent` may
 * be null) and has one named enum per setting where this file has the generic `AutoOr`; the
 * JSON is the same.
 *
 * Conventions, matching serde's defaults on the Rust side:
 *  - Payload fields are snake_case, as in `docs/01` (`job_id`, `look_intensity`, `radius_px`).
 *  - Tagged unions use `kind` as the tag, with snake_case variant names, for example
 *    `{ kind: "auto" } | { kind: "manual", ev: number }`.
 *  - Command names are snake_case and their arguments camelCase (Tauri 2 converts them);
 *    see `src/api.ts`.
 *  - Units are in the names: `_ev`, `_k` / `kelvin`, `_px`, `_deg`, `_s`, `_ms`.
 *
 * Fields marked "(addition)" are not spelled out in `docs/01` but the screens in
 * `design/mockups/` need them; they are listed in the M0-01 report for the spec owners.
 */

// ---------------------------------------------------------------------------
// Identifiers
// ---------------------------------------------------------------------------

/** Identifies a photo for the lifetime of the session only (`docs/01` §Session). */
export type PhotoId = number;

/**
 * Identifies a look: `"builtin:neutral"`, `"builtin:signature"`, `"arri:<group>:<slug>"` or
 * `"user:<slug>"` (`docs/08` §Look model).
 */
export type LookId = string;

/** Identifies a queued export job. */
export type ExportJobId = number;

// ---------------------------------------------------------------------------
// Camera and photo summary
// ---------------------------------------------------------------------------

/**
 * Why a camera profile was chosen (`docs/03` §Detection, `CameraMatch.how`).
 * `exact`: the body's own measured profile. `sensor_family`: borrowed from a body with the
 * same sensor (`via` names it). `default`: the A7R IV stand-in.
 */
export type MatchKind =
  | { kind: "exact" }
  | { kind: "sensor_family"; via: string }
  | { kind: "default" };

/** The detected body and the profile used for it (`docs/03` §Detection). */
export interface CameraInfo {
  /** Body as shown in the UI, from the registry or the Model string: "Sony A1". */
  body: string;
  /** The camera's own model string, "ILCE-1", for the RAW tab's "Detected" row (addition). Empty when the file has none. */
  model: string;
  /** Sony's model ID (maker note 0xB001), when the file has one. */
  model_id: number | null;
  /** Display name of the profile used: "A7R IV". */
  profile: string;
  /** Profile id: "sony-ilce-7rm4". */
  profile_id: string;
  /** Profile version (semver). */
  profile_version: string;
  /** How the profile was chosen. */
  match_kind: MatchKind;
  /** Show the stand-in tag next to the profile; a matrix-route DNG has none, whatever its match. */
  stand_in: boolean;
  /** A DNG whose colours come from the matrices in the file: the Look tab names no profile. */
  matrix_route: boolean;
  /** The sentence under the card where the app's own would not be true (Fujifilm, a matrix-route DNG); absent or null otherwise. */
  note?: string | null;
  /** The lens corrections line of such a camera: "Lens data: none". */
  lens_line?: string | null;
}

/** A photo's place in the development pipeline (the Start screen's list, `docs/11` §Start). */
export type PhotoStatus =
  | { kind: "waiting" }
  /** `stage` is the stage in flight (see `PhotoStage`). */
  | { kind: "developing"; stage: PhotoStage }
  | { kind: "ready" }
  /** A file that can't be developed stays in the filmstrip with this plain-words reason. */
  | { kind: "skipped"; reason: string };

/**
 * Stages of the background job that develops a freshly opened photo (`docs/01` §Session), and `apple`: the answer of the provider that
 * grades (Apple Intelligence, Claude Code or Antigravity; `docs/19` section 6, the name kept, `docs/22` D3), started while the photo
 * waits for it and done when it arrived, failed or the provider stopped acting on the photo. The
 * photo is ready (it can be edited) before `apple` is done; that stage changes `PhotoSummary.apple_pending`, never the status.
 */
export type PhotoStage = "probe" | "decode" | "estimate" | "thumbnail" | "apple";

/** What the UI needs to know about one photo without asking for its settings. */
export interface PhotoSummary {
  id: PhotoId;
  /** File name with its extension: "DSC04204.ARW". */
  file_name: string;
  camera: CameraInfo;
  iso: number;
  /** Exposure time in seconds: 0.008 for 1/125. */
  shutter_s: number;
  /** F-number: 2.8. */
  aperture_f: number;
  /** Capture time as local ISO 8601 without a zone: "2026-10-04T17:42:10". */
  captured_at: string;
  /** Full-frame width in pixels, after the camera's orientation (addition: "Full · 8640 px"). */
  width_px: number;
  /** Full-frame height in pixels, after the camera's orientation (addition). */
  height_px: number;
  status: PhotoStatus;
  picked: boolean;
  /** Lossless M or S: the camera already processed it, so colour emulation is approximate. */
  reduced: boolean;
  /** Apple Auto acts on the photo and has not answered for it yet: its Auto values are Yellowmoon's own until the answer. */
  apple_pending: boolean;
  /** The focal length in diagonals of the canvas, as the renderer uses it under a perspective correction (`docs/40` §2.2). */
  focal_diagonals: number;
}

/** The session as the webview mirrors it (`session_state`). */
export interface SessionState {
  /** Name of the folder the photos came from, for the header cell: "Lisbon" (addition). */
  folder_name: string | null;
  photos: PhotoSummary[];
  /** Index into `photos` of the current photo; null when the session is empty. */
  current_index: number | null;
  /** Ids of the picked photos. The same information as `PhotoSummary.picked`. */
  picked: PhotoId[];
  /** Where Export saves by default: "<source folder> export" (addition, `docs/09` Save to). */
  default_export_folder: string | null;
  /**
   * What the `open_paths` or `open_dialog` call that answered with this state did; null (or absent) in every other answer. It lets
   * Photos say "Added 3 photos. 2 were already open." when files are added to a session (addition, 2026-10-16).
   */
  opened?: OpenSummary | null;
  /** The open album (`docs/31` section 7): its name, its file and whether it has unsaved changes; null with no album. Absent counts as null. */
  album?: AlbumState | null;
}

/**
 * The answer of `remove_photos` and `restore_photos` (addition, the owner's request "I also want to remove photos from the film
 * strip"): the photos that were taken out of the filmstrip or put back, and the session afterwards.
 */
export interface SessionChange {
  /** The photos taken out (those of the ids that were in the session) or put back, in filmstrip order. */
  photo_ids: PhotoId[];
  /** `restore_photos` only: photos of the removal that stayed out because their file had been added again meanwhile. 0 otherwise. */
  already_open: number;
  /** The session afterwards. A snapshot, as every answer with a session is (see `mergeSession`). */
  session: SessionState;
}

/** What one `open_paths` or `open_dialog` call did to the session. */
export interface OpenSummary {
  /** ARW files added to the filmstrip. */
  added: number;
  /** ARW files that were already in the session and were not added again. */
  already_open: number;
  /** True when `cancel_open` stopped the call: `added` files were read before that and kept (`docs/26` H-10). The core always says; absent means false. */
  cancelled?: boolean;
  /** What an album held that is not kept (`docs/35` §12): the sentence of a Reference Grade node of the test versions that was removed on reading. Absent when there is none. */
  notice?: string | null;
}

/**
 * `open_progress { done, total }` (`docs/26` H-10): how many of the files of an `open_paths` or `open_dialog` call have been read.
 * Sent at the start (`done` is 0), after every 50 files and at the end. Start and Photos say "Reading {done} of {total} files…".
 */
export interface OpenProgress {
  /** Files read so far. */
  done: number;
  /** Files to read. */
  total: number;
}

// ---------------------------------------------------------------------------
// Develop settings (docs/01 §DevelopSettings)
// ---------------------------------------------------------------------------

/**
 * A value that is either resolved from the automatic estimates or set by hand. Moving a
 * slider turns `auto` into `manual`; "Reset" turns it back (`docs/01` §DevelopSettings).
 */
export type AutoOr<Manual extends object> = { kind: "auto" } | ({ kind: "manual" } & Manual);

/**
 * `contrast`, `highlights`, `shadows`, `black` and `saturation` (`docs/19` section 5): Auto, which is 0 or Apple Auto's value for
 * the photo (`AutoEstimates.contrast`, `.highlights`, …), or a manual value in −100…100. A slider dropped on the Auto value sends
 * Auto (`manualOrAuto`).
 */
export type PercentSetting = AutoOr<{ value: number }>;

/** `light_source`: Colour › White balance, the segmented control. */
export type LightSource = "auto" | "day" | "shade" | "tungsten" | "led" | "fluorescent";

/** A point in the colour-balance disc: `[a, b]`, each within the unit disc. */
export type ColorBalancePoint = [a: number, b: number];

/**
 * The shadows or highlights colour-balance wheel (`docs/19` section 5): Auto, which is `[0, 0]` or the colour Apple Auto gave that
 * zone (`AutoEstimates.balance_shadows`, `.balance_highlights`), or a manual point. A puck dropped on the Auto point sends Auto.
 */
export type BalanceSetting = AutoOr<{ point: ColorBalancePoint }>;

/** Colour balance wheels: the shadows and highlights wheels are Auto (the default) or a point; the midtones wheel is a point, `[0, 0]` by default. */
export interface ColorBalance {
  shadows: BalanceSetting;
  midtones: ColorBalancePoint;
  highlights: BalanceSetting;
}

/** The three wheels' points in effect (`ResolvedValues.color_balance`): a manual point, or the photo's Auto point. */
export interface ColorBalancePoints {
  shadows: ColorBalancePoint;
  midtones: ColorBalancePoint;
  highlights: ColorBalancePoint;
}

/** A curve control point, `[x, y]` within [0, 1]². */
export type CurvePoint = [x: number, y: number];

/** Luma plus R, G and B curves, up to 16 control points each; identity is `[[0,0],[1,1]]`. */
export interface Curves {
  luma: CurvePoint[];
  red: CurvePoint[];
  green: CurvePoint[];
  blue: CurvePoint[];
}

/**
 * A point of the colour warp's chroma plane, `[a, b]` = `(e1·v, e2·v)` of a LogC4 pixel `v` (`docs/02` C9b): `a` red against cyan,
 * `b` green against blue. Scaled back to `|c| ≤ 0.5` by the core.
 */
export type ChromaPoint = [a: number, b: number];

/**
 * One pin of Colour › Colour warp (`docs/02` C9b, `docs/01` `color_warp`). A moving pin takes the colours near `source` to `target`; a
 * locked pin holds the colours within its range in place (its target is its source, its weights, pivot, exposure and saturation the defaults).
 */
export interface ColorWarpPin {
  source: ChromaPoint;
  /** Where the colour goes; equal to `source` for a pin that has not moved and for a locked pin. */
  target: ChromaPoint;
  locked: boolean;
  /** How far the pin reaches across the plane, 0.01–0.25, default 0.02 (the card shows it ×100). */
  range: number;
  /** How much of the move the shadows take, 0–1, default 1. */
  shadows: number;
  /** How much of the move the highlights take, 0–1, default 1. */
  highlights: number;
  /** Where the shadows end and the highlights begin, in stops from middle grey, −6…6, default 0. */
  pivot_ev: number;
  /** A change of brightness for the pin's colours, in stops, −2…2, default 0. */
  exposure_ev: number;
  /** A change of saturation for the pin's colours, −1…1 (shown as −100…+100 %), default 0: −1 turns them grey, +1 doubles their distance from neutral. */
  saturation: number;
}

/** Colour › Colour warp: at most 16 pins; no pins is the identity. A patch replaces the whole list. */
export interface ColorWarp {
  pins: ColorWarpPin[];
}

/** RAW › Decode switches; all true by default. */
export interface DecodeOptions {
  neural_demosaic: boolean;
  highlight_recovery: boolean;
  lens_corrections: boolean;
  chromatic_aberration: boolean;
}

/** RAW › Range, each 0–1: Highlights 0.6 and Low light 0.5 by default (`docs/02` C7). */
export interface Rolloff {
  /**
   * The highlight range: where the camera's clipping point lands, from where it was recorded (0) to white (1, the clip of an
   * ALEXA at EI 800). Mid grey and everything up to two stops under the clip stay where they are.
   */
  highlights: number;
  /** The low-light toe: how much the noise near black is softened. */
  low_light: number;
}

/** The Lens tab: which lens (`docs/21` §2). The ids are those of `data/lenses/` and of `ym render --lens`. */
export type LensKind = "default" | "classic" | "vintage" | "petzval" | "triplet" | "sonnar" | "detuned";

/**
 * The Lens tab (`docs/21` §2): a lens and three amounts, each 0–100, step 1. All three at 0 is no lens, whatever the lens is. Choosing a
 * lens does not move the amounts by itself: the card sends `kind` with the lens's `start_flares` and `start_edges` (`LensInfo`) in one
 * patch. A patch may carry only the parts it changes.
 */
export interface LensSettings {
  kind: LensKind;
  /** Glow, veiling glare, ghosts and starbursts. */
  flares: number;
  /** Edge softness and darkening, colour fringes and distortion. */
  edges: number;
  /** An anamorphic attachment: taller bokeh with the lens's own swirl and cat's-eye shapes, horizontal streaks, the anamorphic bend. */
  anamorphic: number;
}

/** One lens of the Lens card's list: `lens_list()` answers the seven, in list order (`docs/21` §1 and §10). */
export interface LensInfo {
  kind: LensKind;
  /** The name shown in the list. */
  name: string;
  /** The line under the name, and in the card's note. */
  line: string;
  /** Flares (0–100) the card moves to when this lens is chosen. */
  start_flares: number;
  /** Edges (0–100) the card moves to when this lens is chosen. */
  start_edges: number;
  /** The data version, raised whenever the lens's files change. */
  version: number;
  /** The design the lens was computed from: a patent number or a publication. */
  design_source: string;
}

/** A rectangle in image coordinates normalised to [0, 1]². */
export interface NormRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** Crop aspect presets; the labels are Free, Original, 1:1, 4:5, 16:9. */
export type CropAspect = "free" | "original" | "square" | "four_by_five" | "sixteen_by_nine";

/** The crop (per photo, in memory only): a rectangle, a straighten angle and an aspect. */
export interface Crop {
  rect: NormRect;
  /** Straighten angle, −45…45. */
  angle_deg: number;
  aspect: CropAspect;
  /** The rect and angle came from Auto crop (`docs/20-auto-crop.md` §2); absent is false. */
  auto?: boolean;
  /** The perspective correction (`docs/40-perspective.md` §4); absent or null is none. */
  perspective?: Perspective | null;
}

/** What a line drawn along an edge should become: upright or level, as the person sees the photo. */
export type PerspectiveLineKind = "vertical" | "level";

/** A line drawn along an edge: its ends are fractions of the photo as the camera oriented it, after the lens corrections. */
export interface PerspectiveLine {
  kind: PerspectiveLineKind;
  from: [x: number, y: number];
  to: [x: number, y: number];
}

/** The perspective correction: the four sliders and the lines that set them (`docs/40` §4). Rendering reads the numbers, never the lines. */
export interface Perspective {
  /** −30…30. */
  vertical_deg: number;
  /** −30…30. */
  horizontal_deg: number;
  /** Percent, 0…120, 100 at rest. */
  amount: number;
  /** −50…50. */
  aspect: number;
  /** At most four, at most two of a kind, oldest first. */
  lines: PerspectiveLine[];
}

/** `solve_perspective` (`docs/40` §4.1): what the lines set the sliders to, or why they cannot be used. */
export type PerspectiveSolve =
  | { kind: "solved"; vertical_deg: number; horizontal_deg: number; straighten_deg: number; limited: boolean }
  | { kind: "crossing" }
  | { kind: "too_short" };

/** Auto crop's straightener: within 0.2° of level, levelled by `angle_deg`, or no answer (`docs/20-auto-crop.md` §3). */
export type StraightenKind = "level" | "rotate" | "unsure";

/** Where Auto crop's subject came from: the picture alone (the crop model), or the camera's focus point (no longer answered). */
export type SubjectSource = "camera" | "picture";

/** One frame Auto crop proposes: a rect of the canvas, as `Crop.rect`, and its score (its overlap with the crop model's crop, 0 to 1). */
export interface CropFrame {
  rect: NormRect;
  score: number;
}

/** `suggest_crop(photo_id, aspect, orientation)`: Auto crop's proposal (`docs/20-auto-crop.md` §3). */
export interface CropSuggestion {
  straighten: StraightenKind;
  /** The straighten angle the frames are made for: 0 unless `straighten` is `rotate`. */
  angle_deg: number;
  /** Best first, at most 3, never empty. */
  frames: CropFrame[];
  /** The first frame is the largest frame of the aspect at that angle: the whole photo is kept. */
  keep: boolean;
  subject: SubjectSource;
}

/** Orientation applied after the camera's EXIF orientation, in degrees. */
export type Orientation = 0 | 90 | 180 | 270;

// ---------------------------------------------------------------------------
// The settings are a graph of nodes (docs/23 §3, §9)
// ---------------------------------------------------------------------------

/**
 * A node's id: `"input"`, `"output"` or a whole number from 1 (Main is 1). Stable within a photo; links, selection, thumbnails and undo
 * use it. (The generated bindings give every node struct the whole union for `id`, as `specta` cannot narrow it, so the interfaces
 * below do too; `kind` is what tells the nodes apart.)
 */
export type NodeId = "input" | "output" | number;

/** What a node is. */
export type NodeKind =
  | "input"
  | "output"
  | "corrector"
  | "film"
  | "face_refinement"
  | "color_uniform"
  | "blur"
  | "relight"
  | "removal"
  | "agent_grade"
  | "parallel"
  | "layer"
  | "splitter"
  | "combiner";

/**
 * A port of a node: a picture (the LogC4 picture) or a key (a mask). A mixer's inputs are `picture.1` to `picture.8`; a Splitter's
 * outputs and a Combiner's inputs are `red`, `green` and `blue`. All of these but `key` carry pictures (`docs/25` section 2.2).
 */
export type Port =
  | "picture"
  | "key"
  | "picture.1"
  | "picture.2"
  | "picture.3"
  | "picture.4"
  | "picture.5"
  | "picture.6"
  | "picture.7"
  | "picture.8"
  | "red"
  | "green"
  | "blue";

/** A card's place on the canvas, in grid units (`docs/23` section 3.2). */
export type NodePos = [x: number, y: number];

/** One end of a link: a node and one of its ports. */
export interface NodeRef {
  node: NodeId;
  port: Port;
}

/** A link from an output port to an input port (`docs/23` section 3.4). */
export interface NodeLink {
  from: NodeRef;
  to: NodeRef;
}

/** A corrector's trims: an exposure trim in stops and a temperature and tint trim (`docs/23` section 1.3). */
export interface NodeTrim {
  /** Stops, −4…4. */
  exposure_ev: number;
  /** −100…100. */
  temperature: number;
  /** −100…100. */
  tint: number;
}

/**
 * A corrector's grade: the fields the settings had before they were nodes, with the same names and types (`docs/23` section 3.2). Auto
 * belongs to Main: in any other corrector Auto reads as a manual 0.
 */
export interface NodeGrade {
  /** Light › Exposure › Contrast (and Look › Tone): `Auto` (the default) or `Manual(value)` in −100…100. */
  contrast: PercentSetting;
  /** −100…100, default 0. */
  brightness: number;
  /** Light › High dynamic range, each −100…100: Highlights and Shadows are `Auto` (the default: 0, or Apple Auto's value) or a value. */
  highlights: PercentSetting;
  shadows: PercentSetting;
  white: number;
  /** Light › High dynamic range › Black: `Auto` (the default: 0, or Apple Auto's black level) or a value in −100…100. */
  black: PercentSetting;
  color_balance: ColorBalance;
  /** Colour › Colour balance › Saturation (and Look › Tone): `Auto` (the default) or `Manual(value)` in −100…100. */
  saturation: PercentSetting;
  /** Colour › Colour warp: the pins of stage C9b, `{ pins: [] }` by default. */
  color_warp: ColorWarp;
  curve: Curves;
}

/** Whether a mask row adds to the node's mask or takes away from it. */
export type MaskMode = "add" | "subtract";

/** How a node's mask rows combine (`docs/23` §3.3): `"add"` (the default, left out of a written document) or `"intersect"` (only where every row overlaps). */
export type MaskCombine = "add" | "intersect";

/** One stroke of a Brush mask: its size (0.001…0.25 of the long edge), hardness (0…1), whether it erases, and its points in the photo frame. */
export interface BrushStroke {
  size: number;
  hardness: number;
  erase: boolean;
  points: Array<[x: number, y: number]>;
}

/** What every mask row has (`docs/23` section 3.3); the kind's own fields follow. */
type MaskBase = {
  mode: MaskMode;
  /** This mask alone is inverted. */
  invert: boolean;
  /** Off (the eye) counts as absent. */
  enabled: boolean;
  /** 0…1. */
  opacity: number;
};

/** The fields Subject, People, Background, Depth, Object and Brush rows share. */
type MaskEdge = {
  /** 0…1. */
  feather: number;
  /** −1…1. */
  grow: number;
  /** Refine edges, 0…1. */
  refine: number;
};

/** One row of a node's masks: `kind`, the fields every row has, then the kind's own (`docs/23` section 3.3). */
export type MaskItem =
  | ({ kind: "object" } & MaskBase & MaskEdge & { points: Array<[x: number, y: number, positive: boolean]>; box: [x0: number, y0: number, x1: number, y1: number] | null })
  | ({ kind: "subject" } & MaskBase & MaskEdge)
  | ({ kind: "people" } & MaskBase & MaskEdge)
  | ({ kind: "background" } & MaskBase & MaskEdge & { level: number; softness: number })
  | ({ kind: "depth" } & MaskBase & MaskEdge & { far: number })
  | ({ kind: "linear" } & MaskBase & { center: [x: number, y: number]; angle_deg: number; feather: number })
  | ({ kind: "radial" } & MaskBase & { center: [x: number, y: number]; radii: [rx: number, ry: number]; angle_deg: number; feather: number })
  | ({ kind: "brush" } & MaskBase & MaskEdge & { strokes: BrushStroke[] })
  | ({ kind: "color_range" } & MaskBase & { center: [a: number, b: number]; width: number; softness: number })
  | ({ kind: "brightness_range" } & MaskBase & { low: number; high: number; softness: number });

/** A node's masks: its Invert (`m = 1 − m`) and the rows, in the order they are drawn and combined, at most 64. */
export interface MaskSettings {
  invert: boolean;
  /** Left out (read as `"add"`) unless the node intersects its masks; the core never sends `null`. */
  combine?: MaskCombine | null;
  items: MaskItem[];
}

/** The Input: the raw, light and framing settings (`docs/23` section 3.2), under the names and types the settings always had. */
export interface InputNode {
  /** `"input"`. */
  id: NodeId;
  pos: NodePos;
  /** Light › Exposure: `Auto` or `Manual(ev)` in −4…+4, step 0.01. */
  exposure: AutoOr<{ ev: number }>;
  /** Colour › White balance, segmented control. */
  light_source: LightSource;
  /** Colour › White balance: `Auto` or `Manual { kelvin 2000–11000 step 50, tint −50…50 }`. */
  white_balance: AutoOr<{ kelvin: number; tint: number }>;
  /** Pick white (Colour › White balance): the sampled point as `[x, y]` in [0, 1]² image coordinates. */
  white_pick: [x: number, y: number] | null;
  rolloff: Rolloff;
  decode: DecodeOptions;
  /** Detail › Noise reduction: `Auto` or `{ luminance, color, detail }`, each 0–100. */
  noise_reduction: AutoOr<{ luminance: number; color: number; detail: number }>;
  /** Detail › Sharpening: `Auto` or `{ amount 0–300, radius_px 0.3–2.5 }`. */
  sharpen: AutoOr<{ amount: number; radius_px: number }>;
  /** The Lens tab: the lens and its Flares, Edges and Anamorphic, `{ kind: "default", flares: 0, edges: 0, anamorphic: 0 }` (no lens) by default. */
  lens: LensSettings;
  /** Crop (header); `null` when the photo isn't cropped. */
  crop: Crop | null;
  orientation: Orientation;
}

/** The Output: the look and the output sharpening (`docs/23` section 3.2). */
export interface OutputNode {
  /** `"output"`. */
  id: NodeId;
  pos: NodePos;
  /** Look tab. Defaults to the user's default look (Neutral out of the box). */
  look: LookId;
  /** 0–100 %, default 100. */
  look_intensity: number;
  /**
   * Detail › Sharpening › Output: the strength in percent of the sharpening applied to the picture at the size it is shown or written
   * (every viewport frame, thumbnail and JPEG, TIFF or PNG export; never a DNG). 0–200, step 5, default 100; a plain number, not Auto;
   * 0 is off. The owner's decision of 2026-10-13 (`docs/algorithms/04-output-sharpening.md`).
   */
  output_sharpening: number;
}

/** A corrector node, Main (id 1) included (`docs/23` section 3.2). */
export interface CorrectorNode {
  /** 1 to 2³¹ − 1; Main is 1. */
  id: NodeId;
  /** The card's name, 1 to 32 characters. */
  name: string;
  /** A bypassed node passes its picture through. */
  bypass: boolean;
  pos: NodePos;
  trim: NodeTrim;
  grade: NodeGrade;
  masks: MaskSettings;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing (`docs/35` §2.1). Left out when there is none. */
  note?: string;
}

/** A Film node's negative (`docs/24` section 4.5). */
export interface FilmStockSettings {
  /** The profile id of a camera film (`ym film list`). */
  stock: string;
  /** Stops, -4 to 4; 0 is the Input's exposure. */
  exposure_ev: number;
}

/** The enlarger's filtration, shifts from neutral in Kodak CC units, -50 to 50. */
export interface PrintLights {
  c: number;
  m: number;
  y: number;
}

/** A Film node's enlarger and paper. */
export interface PrintSettings {
  /** The paper's profile id; null is the stock's matching paper (a slide takes none). */
  paper: string | null;
  /** Stops, -3 to 3; 0 keeps the app's brightness. */
  exposure_ev: number;
  lights: PrintLights;
}

/** A Film node's halation, in percent (100 is the stock's own). */
export interface HalationSettings {
  /** 0 to 300. */
  amount: number;
  /** 50 to 200. */
  size: number;
}

/** A Film node's grain, in percent (100 is the stock's own). */
export interface GrainSettings {
  /** 0 to 200. */
  amount: number;
  /** 50 to 200. */
  size: number;
  /** Not in the interface; it keeps the grain a function of the settings. */
  seed: number;
}

/** A Film node: a colour negative, an enlarger, a print and a scan (`docs/24` section 4.5). */
export interface FilmNode {
  /** 2 to 2³¹ − 1; correctors and Film nodes share the numbers. */
  id: NodeId;
  /** The card's name, 1 to 32 characters. */
  name: string;
  /** A bypassed node passes its picture through. */
  bypass: boolean;
  pos: NodePos;
  film: FilmStockSettings;
  print: PrintSettings;
  halation: HalationSettings;
  grain: GrainSettings;
  /** How much of the film look is applied, 0 to 100 percent. */
  strength: number;
  masks: MaskSettings;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing (`docs/35` §2.1). Left out when there is none. */
  note?: string;
}

/**
 * The amounts of the Face Refinement tools for one face (`docs/27` section 3). Defaults: Blemish 30, Dark circles 30, Even skin 25 and
 * everything else 0; Reset returns to them.
 */
export interface FaceSettings {
  /** Blemish, 0 to 100. */
  blemish: number;
  /** Dark circles, 0 to 100. */
  dark_circles: number;
  /** Even skin, 0 to 100. */
  even_skin: number;
  /** Texture, -100 to 100. */
  texture: number;
  /** Skin grading › Contrast, -100 to 100. */
  skin_contrast: number;
  /** Skin grading › Shadow desaturation, 0 to 100. */
  shadow_desaturation: number;
  /** Skin grading › Shine removal, 0 to 100. */
  shine_removal: number;
  /** Teeth › Whitening, 0 to 100. */
  teeth_whitening: number;
  /** Teeth › Desaturation, 0 to 100. */
  teeth_desaturation: number;
  /** Teeth › Gamma, -100 to 100. */
  teeth_gamma: number;
}

/** A plane of brush strokes in the format of a Brush mask row: a Face Refinement node's protection. */
export interface BrushMask {
  /** The strokes in the order they were drawn, at most 100,000 points in all. */
  strokes: BrushStroke[];
  /** 0…1. */
  feather: number;
  /** −1…1. */
  grow: number;
  /** Refine edges, 0…1. */
  refine: number;
}

/**
 * A Face Refinement node: retouches the faces it finds, in the node graph only (`docs/27`). Faces are found automatically and numbered
 * from 1, left to right; nothing about them is saved.
 */
export interface FaceRefinementNode {
  /** 2 to 2³¹ − 1; every numbered node shares the numbers. */
  id: NodeId;
  /** The card's name, 1 to 32 characters ("Face Refinement"). */
  name: string;
  /** A bypassed node passes its picture through. */
  bypass: boolean;
  pos: NodePos;
  /** "Same for all faces": `all` serves every face and `faces` is kept but not used. */
  same_for_all: boolean;
  /** The amounts every face takes while `same_for_all` is on, and when `faces` is empty. */
  all: FaceSettings;
  /** The amounts per face; index = face number − 1, at most 32. A face past the end takes face 1's. */
  faces: FaceSettings[];
  /** The protection plane: painted areas are left alone by every tool. One plane for the node. */
  protect: BrushMask;
  masks: MaskSettings;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing (`docs/35` §2.1). Left out when there is none. */
  note?: string;
}

/** A Colour Uniform node's target colour, in the units the panel shows (`docs/32` section 5.1). */
export interface TargetValue {
  /** Degrees, [0, 360) as the core stores it; any finite number is read modulo 360. */
  hue_deg: number;
  /** The chroma times 100, 2 to 50 (a lower value is held at 2). */
  saturation: number;
  /** Stops from middle grey, −4 to +8. */
  lightness_ev: number;
}

/** A Colour Uniform node's Compress amounts, in percent, 0 to 100 each. */
export interface UniformAmounts {
  hue: number;
  saturation: number;
  lightness: number;
}

/**
 * A Colour Uniform node: pulls the colours its masks let through toward one target colour (`docs/32`). It has no range of its own: the
 * masks are its whole selection.
 */
export interface ColorUniformNode {
  /** 2 to 2³¹ − 1; every numbered node shares the numbers. */
  id: NodeId;
  /** The card's name, 1 to 32 characters ("Uniform"). */
  name: string;
  /** A bypassed node passes its picture through. */
  bypass: boolean;
  pos: NodePos;
  /** The colour pulled toward; `null` is none, and then the node does nothing. */
  target: TargetValue | null;
  compress: UniformAmounts;
  /** A corrector's trims, run after the pull (`docs/32` §12a); the core leaves it out when all 0, and a left-out one reads as all 0. */
  trim?: NodeTrim | null;
  /** A corrector's grade, run after the trims; the core leaves it out at the neutral grade (a manual 0 everywhere), and a left-out one reads so. */
  grade?: NodeGrade | null;
  masks: MaskSettings;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing (`docs/35` §2.1). Left out when there is none. */
  note?: string;
}

/** The kind of blur a Blur node makes (`docs/33` section 2.1). `"spin"` is not a type until BL-17. */
export type BlurType = "soft" | "lens" | "motion" | "zoom";

/** A Blur node's Soft values. */
export interface BlurSoft {
  /** Radius, 0 to 100: a share of the picture's long edge, 100 being 4 %. */
  radius: number;
}

/** A Blur node's Lens values. */
export interface BlurLens {
  /** Radius, 0 to 100: a share of the long edge, 100 being 4 %. */
  radius: number;
  /** 0 for a disc, 3 to 12 blades for a polygon (the panel offers 5 to 9; 1 and 2 are held at 3). */
  blades: number;
  /** Degrees, [0, 360) as the core stores it; any finite number is read modulo 360. */
  rotation_deg: number;
  /** Highlights, 0 to 100: how much bright lights count for in the blur. */
  highlights: number;
}

/** A Blur node's Motion values. */
export interface BlurMotion {
  /** Length, 0 to 100: a share of the long edge, 100 being 8 %. */
  length: number;
  /** Degrees, [0, 180) as the core stores it; any finite number is read modulo 180. */
  angle_deg: number;
}

/** A Blur node's Zoom values. */
export interface BlurZoom {
  /** Amount, 0 to 100. */
  amount: number;
  /** The centre, `[x, y]` in the photo frame, 0 to 1 each way (so it follows crop and rotation). */
  center: [number, number];
}

/**
 * A Blur node: Soft, Lens, Motion or Zoom blur, with the masks as weights (`docs/33`). Every type's values are kept, so switching the type
 * finds each where it was.
 */
export interface BlurNode {
  /** 2 to 2³¹ − 1; every numbered node shares the numbers. */
  id: NodeId;
  /** The card's name, 1 to 32 characters ("Blur"). */
  name: string;
  /** A bypassed node passes its picture through. */
  bypass: boolean;
  pos: NodePos;
  /** The chosen type. */
  type: BlurType;
  soft: BlurSoft;
  lens: BlurLens;
  motion: BlurMotion;
  zoom: BlurZoom;
  /** Whether colours from outside the mask are kept out of the blur (`docs/33` section 2.3). */
  respect_mask_edges: boolean;
  masks: MaskSettings;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing (`docs/35` §2.1). Left out when there is none. */
  note?: string;
}

/** The light a Relight node casts (`docs/36` section 2.1). */
export type RelightType = "directional" | "point" | "spot" | "fill";

/** A Relight node's Directional values. */
export interface RelightDirectional {
  /** Degrees, [0, 360) as the core stores it. */
  azimuth_deg: number;
  /** Degrees, 0 to 90. */
  elevation_deg: number;
}

/** A Relight node's Point values. */
export interface RelightPoint {
  /** Where the bulb is, `[x, y]` in the photo frame, 0 to 1 each way (so it follows crop and rotation). */
  position: [number, number];
  /** Height above the surface, 0 to 100. */
  height: number;
  /** How far the light reaches, 0 to 100. */
  reach: number;
}

/** A Relight node's Spot values. */
export interface RelightSpot {
  /** Where the lamp is, `[x, y]` in the photo frame. */
  position: [number, number];
  /** What the lamp points at, `[x, y]` in the photo frame. */
  target: [number, number];
  /** Height above the surface, 0 to 100. */
  height: number;
  /** How far the light reaches, 0 to 100. */
  reach: number;
  /** The beam's width, degrees. */
  beam_deg: number;
  /** How soft the beam's edge is, 0 to 100. */
  beam_edge: number;
}

/** A Relight node's Fill values. */
export interface RelightFill {
  /** Degrees, [0, 360) as the core stores it. */
  azimuth_deg: number;
  /** Degrees, 0 to 90. */
  elevation_deg: number;
  /** Spread, 0 to 100. */
  spread: number;
  /** Occlusion, 0 to 100. */
  occlusion: number;
  /** Radius, 0 to 100. */
  radius: number;
}

/** A Relight node's `light` group: the type, the softness and every type's values (switching the type finds each where it was). */
export interface RelightLight {
  /** The chosen type. */
  type: RelightType;
  /** Softness, 0 to 100. */
  softness: number;
  directional: RelightDirectional;
  point: RelightPoint;
  spot: RelightSpot;
  fill: RelightFill;
}

/** A Relight node's `light` group in a patch: a part of a group keeps the rest of it. Pick position and Pick target send one point each. */
export interface RelightLightPatch {
  type?: RelightType;
  softness?: number;
  directional?: Partial<RelightDirectional>;
  point?: Partial<RelightPoint>;
  spot?: Partial<RelightSpot>;
  fill?: Partial<RelightFill>;
}

/**
 * A Relight node: one light cast on the surface the photo shows, with the masks as weights (`docs/36`). Its trim and grade are a
 * corrector's, but the Exposure trim starts at +1.0 here.
 */
export interface RelightNode {
  /** 2 to 2³¹ − 1; every numbered node shares the numbers. */
  id: NodeId;
  /** The card's name, 1 to 32 characters ("Relight"). */
  name: string;
  /** A bypassed node passes its picture through. */
  bypass: boolean;
  pos: NodePos;
  /** A corrector's trims, run after the light; the Exposure starts at +1.0. */
  trim: NodeTrim;
  /** A corrector's grade, run after the trims; the core leaves it out at the neutral grade, and a left-out one reads so. */
  grade?: NodeGrade | null;
  light: RelightLight;
  masks: MaskSettings;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing. Left out when there is none. */
  note?: string;
}

/** How an Object Removal node fills a gap (`docs/37` section 2.3). */
export type RemovalMethod = "auto" | "heal" | "fill";

/** Where a Heal copies from: found by the node, or the gap moved by an offset (`[dx, dy]`, fractions of the long edge, each -0.30 to 0.30). */
export type RemovalSource = { mode: "auto" } | { mode: "offset"; offset: [number, number] };

/** One stroke of a Brush removal (the size starts at 0.008 of the long edge). */
export interface RemovalStroke {
  /** 0.001 to 0.25 of the long edge. */
  size: number;
  /** 0 to 1. */
  hardness: number;
  /** An eraser stroke. */
  erase: boolean;
  /** The stroke's points in the photo frame. */
  points: [number, number][];
}

/** What a removal selects: `kind` and the kind's own fields (`docs/37` section 6.1). */
export type RemovalSelect =
  | { kind: "brush"; strokes: RemovalStroke[]; grow: number; refine: number }
  | { kind: "object"; points: [number, number, boolean][]; box: [number, number, number, number] | null; grow: number; refine: number }
  | { kind: "spot"; center: [number, number]; radius: number; grow: number };

/** One removal of an Object Removal node (`docs/37` section 6.1). */
export interface Removal {
  /** Numbers the row; unique in the node. 0 in a patch reads as the next free number. */
  id: number;
  select: RemovalSelect;
  method: RemovalMethod;
  source: RemovalSource;
  /** 0 to 99: which of the best 8 candidates (Heal), or part of the seed (Fill). */
  variant: number;
  /** How softly the fix blends in at its edge, 0 to 100. */
  edge: number;
  /** Off (the eye) counts as absent. */
  enabled: boolean;
}

/** An Object Removal node: a list of removals (`docs/37`). It has no trims, no grade and no masks. */
export interface RemovalNode {
  /** 2 to 2³¹ − 1; every numbered node shares the numbers. */
  id: NodeId;
  /** The card's name, 1 to 32 characters ("Object Removal"). */
  name: string;
  /** A bypassed node passes its picture through. */
  bypass: boolean;
  pos: NodePos;
  /** The removals, at most 200. */
  removals: Removal[];
  /** The reason for the node, plain text, at most 240 characters; it renders nothing. Left out when there is none. */
  note?: string;
}

/** One removal to change, by `id`; a part left out keeps the removal's value, `select` replaces whole. */
export interface RemovalChange {
  id: number;
  select?: RemovalSelect;
  method?: RemovalMethod;
  source?: RemovalSource;
  variant?: number;
  edge?: number;
  enabled?: boolean;
}

/** An Object Removal node's `removals` in a patch: a list patch applied in the order `set`, `remove`, `change`, `add`, `order` (`docs/37` section 6.3). */
export interface RemovalsPatch {
  set?: Removal[];
  remove?: number[];
  change?: RemovalChange[];
  /** An id of 0 is the next free number. */
  add?: Removal[];
  order?: number[];
}

/** How a Layer blends an input over the ones below it (`docs/25` section 3.3), computed in linear light. */
export type BlendMode =
  | "normal"
  | "add"
  | "subtract"
  | "multiply"
  | "lighten"
  | "darken"
  | "difference";

/** A Parallel mixer: adds the change each of its inputs makes to the picture they started from (`docs/25`). */
export interface ParallelNode {
  /** 2 to 2³¹ − 1; every numbered node shares the numbers. */
  id: NodeId;
  /** The card's name, 1 to 32 characters. */
  name: string;
  /** A bypassed Parallel outputs its base. */
  bypass: boolean;
  pos: NodePos;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing (`docs/35` §2.1). Left out when there is none. */
  note?: string;
}

/** A Layer mixer: stacks its inputs and blends each over the ones below it (`docs/25`). */
export interface LayerNode {
  id: NodeId;
  name: string;
  /** A bypassed Layer outputs its input 1. */
  bypass: boolean;
  pos: NodePos;
  mode: BlendMode;
  /** 0 to 1. */
  opacity: number;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing (`docs/35` §2.1). Left out when there is none. */
  note?: string;
}

/** A Splitter: sends the red, green and blue of a picture to three outputs (`docs/25`). */
export interface SplitterNode {
  id: NodeId;
  name: string;
  pos: NodePos;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing (`docs/35` §2.1). Left out when there is none. */
  note?: string;
}

/** A Combiner: joins three pictures into one, a channel from each (`docs/25`). */
export interface CombinerNode {
  id: NodeId;
  name: string;
  pos: NodePos;
  /** The reason for the node, plain text, at most 240 characters; it renders nothing (`docs/35` §2.1). Left out when there is none. */
  note?: string;
}

/** The inner Input or Output of a Reference Grade container: no settings, only a place. Written without a `kind`. */
export interface InnerEnd {
  /** `"input"` or `"output"`. */
  id: NodeId;
  /** Left out, the default place. */
  pos?: NodePos | null;
}

/** A node of a container's inner graph: the inner Input or Output, or an ordinary node told by its `kind` (never a Reference Grade). */
export type InnerItem = InnerEnd | NodeItem;

/** The graph inside a Reference Grade container: the same shape as the photo's, with its own ids (`docs/35` §2.2). */
export interface InnerGraph {
  items: InnerItem[];
  links: NodeLink[];
}

/**
 * A Reference Grade container: a node that holds a graph of its own, the nodes a coding agent built to match the photo to a
 * reference picture (`docs/35`). It renders as its inner nodes placed in its place.
 */
export interface AgentGradeNode {
  /** 2 to 2³¹ − 1; every numbered node shares the numbers. */
  id: NodeId;
  /** The card's name, 1 to 32 characters ("Reference Grade"). */
  name: string;
  /** A bypassed container passes its picture and key through. */
  bypass: boolean;
  pos: NodePos;
  /** 0 to 1: how much of the inner result is mixed over the container's input picture. */
  strength: number;
  /** The agent's sentence for the look, at most 240 characters; left out until graded. */
  summary?: string;
  /** The inner graph; left out, Input → Output. */
  graph?: InnerGraph;
  /** The reason for the node, at most 240 characters; left out when there is none. */
  note?: string;
}

/** A node of the graph, told by its `kind`. */
export type NodeItem =
  | ({ kind: "input" } & InputNode)
  | ({ kind: "output" } & OutputNode)
  | ({ kind: "corrector" } & CorrectorNode)
  | ({ kind: "film" } & FilmNode)
  | ({ kind: "face_refinement" } & FaceRefinementNode)
  | ({ kind: "color_uniform" } & ColorUniformNode)
  | ({ kind: "blur" } & BlurNode)
  | ({ kind: "relight" } & RelightNode)
  | ({ kind: "removal" } & RemovalNode)
  | ({ kind: "agent_grade" } & AgentGradeNode)
  | ({ kind: "parallel" } & ParallelNode)
  | ({ kind: "layer" } & LayerNode)
  | ({ kind: "splitter" } & SplitterNode)
  | ({ kind: "combiner" } & CombinerNode);

/** The graph of a photo: its nodes, the Input first, the correctors by id, the Output last, and the links between them. */
export interface NodesSettings {
  items: NodeItem[];
  links: NodeLink[];
}

/**
 * The settings of a photo are the graph of its nodes and nothing else (`docs/23` section 3.1, the owner, 2026-11-01). Every control in
 * the UI and every CLI flag is a field of one node; the simple view reads the Input, Main and the Output of it through `inputOf`,
 * `mainOf` and `outputOf` (`src/state/settingsGraph.ts`). Defaults reproduce the automatic development (`docs/01` §DevelopSettings).
 */
export interface DevelopSettings {
  nodes: NodesSettings;
}

/** `trim` in a patch: the parts to change. */
export interface TrimPatch {
  exposure_ev?: number;
  temperature?: number;
  tint?: number;
}

/** `grade` in a patch: the fields to change (each one whole; `color_balance` and `curve` may carry only the wheels or curves to change). */
export interface GradePatch {
  contrast?: PercentSetting;
  brightness?: number;
  highlights?: PercentSetting;
  shadows?: PercentSetting;
  white?: number;
  black?: PercentSetting;
  color_balance?: Partial<ColorBalance>;
  saturation?: PercentSetting;
  color_warp?: ColorWarp;
  curve?: Partial<Curves>;
}

/**
 * A partial of one mask row's fields (`masks.edit`, `docs/23` section 3.7); it cannot change the row's kind. A Brush row also takes
 * `strokes_append` (strokes added after the existing ones) and `strokes_keep` (keep only the first n strokes, the inverse of an append).
 */
export interface MaskPatch {
  /** The row's own kind, or nothing: a row patch cannot change it. */
  kind?: string;
  mode?: MaskMode;
  invert?: boolean;
  enabled?: boolean;
  opacity?: number;
  feather?: number;
  grow?: number;
  refine?: number;
  /** An Object row's clicks, replaced whole. */
  points?: Array<[x: number, y: number, positive: boolean]>;
  /** An Object row's box; `null` takes it away. */
  box?: [x0: number, y0: number, x1: number, y1: number] | null;
  level?: number;
  /** A Depth row's `far`: where the mask fades out, a place in the photo's depth order (0.02 to 1; 1 is the whole depth). */
  far?: number;
  /** The softness of a Background, Colour range or Brightness range row. */
  softness?: number;
  center?: [x: number, y: number];
  angle_deg?: number;
  radii?: [rx: number, ry: number];
  /** A Brush row's strokes, replaced whole. */
  strokes?: BrushStroke[];
  strokes_append?: BrushStroke[];
  strokes_keep?: number;
  width?: number;
  low?: number;
  high?: number;
}

/** `masks` in a patch: the node's Invert, how its rows combine, the whole list of rows, and row patches by index (a string), applied after `items`. */
export interface MasksPatch {
  invert?: boolean;
  /** The node's `"add"` or `"intersect"`. */
  combine?: MaskCombine;
  items?: MaskItem[];
  edit?: Record<string, MaskPatch>;
}

/**
 * A partial of one node's fields (`docs/23` section 3.7), the fields of every kind in one flat object: a field the node's kind does not
 * have is refused. Nested fields may carry only the parts to change (`decode`, `rolloff`, `lens`, `trim`, `grade`, `color_balance`,
 * `curve`); `crop: null` clears the crop and `white_pick: null` the picked white. A node the photo does not have is added when `kind`
 * is given.
 */
export interface NodePatch {
  /** The node's kind: needed to add a node. */
  kind?: NodeKind;
  pos?: NodePos;
  exposure?: AutoOr<{ ev: number }>;
  light_source?: LightSource;
  white_balance?: AutoOr<{ kelvin: number; tint: number }>;
  white_pick?: [x: number, y: number] | null;
  rolloff?: Partial<Rolloff>;
  decode?: Partial<DecodeOptions>;
  noise_reduction?: AutoOr<{ luminance: number; color: number; detail: number }>;
  sharpen?: AutoOr<{ amount: number; radius_px: number }>;
  /** The Input's lens parts, or a Blur node's own `lens` group (`radius`, `blades`, `rotation_deg`, `highlights`); a patch may not mix the two. */
  lens?: Partial<LensSettings> & Partial<BlurLens>;
  crop?: Crop | null;
  orientation?: Orientation;
  look?: LookId;
  look_intensity?: number;
  output_sharpening?: number;
  name?: string;
  bypass?: boolean;
  trim?: TrimPatch;
  grade?: GradePatch;
  masks?: MasksPatch;
  /** A Film node's negative. */
  film?: Partial<FilmStockSettings>;
  /** A Film node's enlarger and paper; `paper: null` is the matching paper. */
  print?: { paper?: string | null; exposure_ev?: number; lights?: Partial<PrintLights> };
  halation?: Partial<HalationSettings>;
  grain?: Partial<GrainSettings>;
  /** A Film node's Strength, percent. */
  /** A Film node's Strength in percent, or a Reference Grade's, 0 to 1. */
  strength?: number;
  /** A Face Refinement node's "Same for all faces". */
  same_for_all?: boolean;
  /** A Face Refinement node's amounts for every face; each one whole, or only the amounts to change. */
  all?: Partial<FaceSettings>;
  /** A Face Refinement node's amounts per face, replaced whole (index = face number − 1). */
  faces?: FaceSettings[];
  /** A Face Refinement node's protection plane: the strokes of a Brush row (`strokes`, `strokes_append`, `strokes_keep`) and the edge amounts. */
  protect?: {
    strokes?: BrushStroke[];
    strokes_append?: BrushStroke[];
    strokes_keep?: number;
    feather?: number;
    grow?: number;
    refine?: number;
  };
  /** A Colour Uniform node's target, all three numbers; `null` clears it. */
  target?: TargetValue | null;
  /** A Colour Uniform node's Compress amounts; only the amounts to change. */
  compress?: Partial<UniformAmounts>;
  /** A Blur node's type. */
  type?: BlurType;
  /** A Blur node's Soft values; only the parts to change. */
  soft?: Partial<BlurSoft>;
  /** A Blur node's Motion values; only the parts to change. */
  motion?: Partial<BlurMotion>;
  /** A Blur node's Zoom values; only the parts to change. Pick centre and a drag of the handle send `center` alone. */
  zoom?: Partial<BlurZoom>;
  /** A Blur node's Respect mask edges. */
  respect_mask_edges?: boolean;
  /** A Relight node's light; only the parts to change. */
  light?: RelightLightPatch;
  /** An Object Removal node's removals, as a list patch. */
  removals?: RemovalsPatch;
  /** A Layer's blend mode. */
  mode?: BlendMode;
  /** A Layer's opacity, 0 to 1. */
  opacity?: number;
  /** A node's new note, at most 240 characters (empty clears it). */
  note?: string;
  /** A Reference Grade's new summary, at most 240 characters. */
  summary?: string;
  /** A Reference Grade's inner graph to change: a patch of the same shape, in the container's id space (`docs/35` §11). */
  graph?: SettingsPatch;
}

/**
 * A node-level partial update (`update_settings(photo_id, patch)`, `docs/23` section 3.7): `nodes` maps node ids as strings (`"input"`,
 * `"output"`, `"1"`, `"2"`) to what changes in each, `remove` lists the corrector nodes to delete, and `links`, when present, replaces
 * the links whole. A slider drag sends one node's partial, never the graph (`patchOf`, `src/state/settingsGraph.ts`).
 */
export interface SettingsPatch {
  nodes?: Record<string, NodePatch>;
  remove?: NodeId[];
  links?: NodeLink[];
}

/**
 * What `paste_settings` did to one photo: the nodes and fields it changed, as two patches that make one undo step. `before` is what Undo
 * sends and `after` what Redo sends; both are empty when the photo already had the pasted settings (addition, 2026-10-16).
 */
export interface PastedPhoto {
  id: PhotoId;
  before: SettingsPatch;
  after: SettingsPatch;
}

/** The answer of `paste_settings` (addition, 2026-10-16). */
export interface PasteReport {
  /** The photos that took the settings, in the order they were asked for. */
  pasted: PastedPhoto[];
  /** The photos left out: still developing, failed or not in the session. */
  skipped: PhotoId[];
}

/** One inner node of an ungrouped Reference Grade and the id it has in the photo's graph now. */
export interface UngroupedNode {
  /** The id inside the container. */
  inner: number;
  /** The id in the photo's graph. */
  node: number;
}

/** The answer of `ungroup_nodes` (`docs/35` §4.5): send `patch` with `update_settings`, so that Ungroup is one undo step. */
export interface UngroupPlan {
  patch: SettingsPatch;
  /** The new id of each inner node, in the order of the inner places. */
  nodes: UngroupedNode[];
  /** The ids of the Layer "Strength" and the Parallel "Pass" that stand for a Strength below 1; `null` at Strength 1. */
  strength: [layer: number, pass: number] | null;
}

/** Which of the Input's `Auto` fields are still automatic; the UI shows the AUTO tag for these. */
export interface InputAutoFlags {
  exposure: boolean;
  light_source: boolean;
  white_balance: boolean;
  sharpen: boolean;
  noise_reduction: boolean;
}

/** Which of Main's `Auto` fields are still automatic. */
export interface MainAutoFlags {
  contrast: boolean;
  highlights: boolean;
  shadows: boolean;
  black: boolean;
  balance_shadows: boolean;
  balance_highlights: boolean;
  saturation: boolean;
}

/** Which `Auto` fields are still automatic, by node: only the Input and Main can be Auto (`docs/23` section 3.2). */
export interface AutoFlags {
  input: InputAutoFlags;
  main: MainAutoFlags;
}

/** Light classes of the illuminant estimate (`docs/02`). */
export type LightClass = "daylight" | "tungsten" | "fluorescent" | "led";

/**
 * Which Auto made a photo's automatic values: Yellowmoon's own (`rule`), or the answer of Apple Intelligence (`apple`, `docs/19`), Claude
 * Code (`claude`) or Antigravity (`agy`, `docs/22` section 14.1).
 */
export type AutoSource = "rule" | "apple" | "claude" | "agy";

/**
 * Why a provider is not available on this computer: Apple's nine reasons in the order `docs/19` section 1 checks them, then the seven
 * of `docs/22` section 3 that the two programs (and the consent) add. `not_consented` is never a provider's own state: only a photo's
 * (`AppleAuto`) says it, when a cloud provider is chosen and available but the person has not agreed yet.
 */
export type AppleAutoReason =
  | "not_a_mac"
  | "intel_mac"
  | "built_without_support"
  | "macos_too_old"
  | "device_not_eligible"
  | "apple_intelligence_off"
  | "model_not_ready"
  | "unavailable"
  | "no_image_input"
  | "not_installed"
  | "too_old"
  | "signed_out"
  | "probe_failed"
  | "unsafe_launcher"
  | "checking"
  | "not_consented";

/** Why one request to Apple's model failed (`docs/19` sections 6 and 8). A failed photo uses Default Auto. */
export type AppleAutoFailure =
  | "unavailable"
  | "rate_limited"
  | "timeout"
  | "refused"
  | "guardrail"
  | "unsupported_language"
  | "context_too_large"
  | "assets_unavailable"
  | "concurrent_requests"
  | "bad_answer"
  | "not_signed_in"
  | "cli_failed"
  | "other";

/** Whether Apple's model read the default instructions or the person's own (`docs/19` section 2). */
export type AppleAutoInstructions = "default" | "edited";

/**
 * Who grades: Default Auto (the rule, `docs/02`), Apple Intelligence (`docs/19`), or Claude Code or Antigravity (the `agy` program),
 * which the person installed and signed in to themselves (`docs/22` section 1). The order is the dropdown's.
 */
export type AutoProvider = "yellowmoon" | "apple" | "claude" | "agy";

/** Whether the person agreed to send photos through a program (`docs/22` section 10.2). Apple and Default Auto need none. */
export interface AutoConsent {
  claude: boolean;
  agy: boolean;
}

/**
 * Which model answers: "AFM 3 Core" on macOS "27.0.1 (27A404)", or Claude Code 2.1.310 (`tool_version`) with `claude-sonnet-5-5` (`os` is ""
 * for the programs), with which prompt and instructions (the first 12 hex digits of their SHA-256). `api` says where Claude Code's
 * pictures go (`firstParty`: Anthropic).
 */
export interface AppleAutoInfo {
  provider: AutoProvider;
  model: string;
  os: string;
  tool_version: string | null;
  api: string | null;
  prompt: number;
  instructions: AppleAutoInstructions;
  instructions_sha256: string;
}

/** The colour Apple Auto gives the shadows (`docs/19` section 4). */
export type AppleShadowColor = "none" | "teal" | "blue" | "green" | "amber" | "magenta";

/** The colour Apple Auto gives the highlights. */
export type AppleHighlightColor = "none" | "warm" | "gold" | "cool" | "pink";

/**
 * The steps of an answer (`docs/19` sections 4 and 5), each null when the model left the field empty (nothing is set for that
 * control): exposure −3…+3; highlights, shadows, blacks, contrast, white (the model's warmth), tint and saturation −2…+2, 0 for keep;
 * the colours of the shadows and the highlights with their strengths 1 (subtle) to 3 (strong), a strength only with a colour other
 * than none.
 */
export interface AppleAutoSteps {
  exposure: number | null;
  highlights: number | null;
  shadows: number | null;
  blacks: number | null;
  contrast: number | null;
  white: number | null;
  tint: number | null;
  saturation: number | null;
  shadow_color: AppleShadowColor | null;
  shadow_color_strength: number | null;
  highlight_color: AppleHighlightColor | null;
  highlight_color_strength: number | null;
}

/** One answer of Apple's model. `scene` is a few words about the photo, for reports only; `plan` the look it gives the photo (the Automatic card shows it). */
export interface AppleAutoAnswer {
  steps: AppleAutoSteps;
  scene: string;
  plan: string;
}

/**
 * Where a photo stands with the provider that grades it (`docs/19` sections 6 and 12, `docs/22` section 10.4). `off`: Yellowmoon's own
 * Auto is chosen, or the app has no advisor (the browser build); `unavailable`: the chosen provider cannot answer (`reason`; a program
 * the person has not agreed to is `not_consented`); `pending`: asked, or waiting for its turn (Auto is the rule until the answer);
 * `answered` (`info.provider` says who); `failed` (Auto is the rule). The Automatic card shows its rows and its line while the state is
 * `pending`, `answered` or `failed`, and a line for a program that was chosen and `unavailable`.
 */
export type AppleAuto =
  | { state: "off" }
  | { state: "unavailable"; reason: AppleAutoReason }
  | { state: "pending" }
  | { state: "answered"; answer: AppleAutoAnswer; info: AppleAutoInfo }
  | { state: "failed"; kind: AppleAutoFailure; message: string; info: AppleAutoInfo };

/** Where one provider stands (`docs/22` section 3.1). */
export type ProviderState = "available" | "not_installed" | "too_old" | "signed_out" | "unavailable" | "checking";

/**
 * One provider of `auto_status()` (`docs/22` sections 3.1 and 11). `listed`: the dropdown shows it; `selectable`: it can be chosen
 * (`false` for a listed program that is signed out, too old or not working: shown disabled with a note). `consent` is whether the person
 * agreed to send photos through it; `experimental` marks Antigravity. `info` is there while it is available.
 */
export interface ProviderStatus {
  provider: AutoProvider;
  state: ProviderState;
  /** Why it is not available (`null` while it is). */
  reason: AppleAutoReason | null;
  info: AppleAutoInfo | null;
  /** The version the program printed, also while it is too old or signed out. */
  tool_version: string | null;
  consent: boolean;
  experimental: boolean;
  listed: boolean;
  selectable: boolean;
}

/**
 * `auto_status()` and `auto_status_cached()` (`docs/22` sections 11 and 12.6; they replace `apple_auto_status()`): the four providers in the
 * dropdown's order, the saved choice, the one that grades now (`effective`: the chosen one while it is available and agreed to, else
 * `yellowmoon`) and whether any provider calls for the "Auto grading" row and the instructions (`visible`: Apple Intelligence is available,
 * or one of the programs is listed). Preferences shows the row while `visible` or while the saved choice is a program (`autoRowShown`).
 */
export interface AutoStatus {
  providers: ProviderStatus[];
  /** The saved choice (`Preferences.auto_provider`). */
  preference: AutoProvider;
  /** The provider the session asks: the saved choice in the app. */
  chosen: AutoProvider;
  /** The provider that grades now. */
  effective: AutoProvider;
  /** `effective` is not `yellowmoon`. */
  active: boolean;
  /** A provider is there: Preferences shows its "Auto grading" row and the instructions (also while the saved choice is a program). */
  visible: boolean;
  consent: AutoConsent;
  /** The table's version (`docs/19` section 5). */
  table: number;
  /** Which instructions the model reads: the default or the person's own, and the first 12 hex digits of their SHA-256. */
  instructions: AppleAutoInstructions;
  instructions_sha256: string;
  /** The person's own instructions (`Preferences.apple_auto_instructions`), "" for the default. */
  own_instructions: string;
  /** The default instructions, for Preferences' text field and its Reset to default. */
  default_instructions: string;
  /** The longest instructions the model is given, in characters (2000). */
  instructions_max_chars: number;
}

/** What Auto resolves to for the Input (`estimates.input`, `docs/23` section 3.9). */
export interface InputEstimates {
  exposure_ev: number;
  kelvin: number;
  tint: number;
  /** What `sharpen: Auto` resolves to. */
  sharpen: { amount: number; radius_px: number };
  /** What `noise_reduction: Auto` resolves to. */
  noise_reduction: { luminance: number; color: number; detail: number };
}

/** What Auto resolves to for Main (`estimates.main`). */
export interface MainEstimates {
  /** What `contrast: Auto` resolves to: 0, or Apple Auto's contrast (the Contrast slider's detent). */
  contrast: number;
  /** What `saturation: Auto` resolves to: 0, or Apple Auto's saturation (the Saturation slider's detent). */
  saturation: number;
  /** What `highlights: Auto` resolves to: 0, or Apple Auto's highlights (the Highlights slider's detent). */
  highlights: number;
  /** What `shadows: Auto` resolves to: 0, or Apple Auto's shadows. */
  shadows: number;
  /** What `black: Auto` resolves to: 0, or Apple Auto's black level. */
  black: number;
  /** What the shadows wheel's Auto resolves to: `[0, 0]`, or Apple Auto's shadow colour. */
  balance_shadows: ColorBalancePoint;
  /** What the highlights wheel's Auto resolves to: `[0, 0]`, or Apple Auto's highlight colour. */
  balance_highlights: ColorBalancePoint;
}

/**
 * Per-photo automatic estimates, computed once and recomputed by "Re-run" (`docs/01` `AutoEstimates`; the shape of the `auto` object in
 * `docs/10` `--json` output), grouped by the node each number is for: `input` and `main` (`docs/23` section 3.9), with what belongs to the
 * photo beside them. With an answer from Apple Auto, the exposure, the Kelvin, the contrast and the saturation are Apple's (`docs/19`
 * section 5).
 */
export interface AutoEstimates {
  /** What Auto resolves to for the Input. */
  input: InputEstimates;
  /** What Auto resolves to for Main. */
  main: MainEstimates;
  /** Which Auto made these values. */
  source: AutoSource;
  /**
   * The provider `apple` and `apple_steps` belong to (`docs/22` section 14.1): the chosen provider while it acts or is asked about (so
   * the card can name it while the photo is `pending` or `unavailable`), `yellowmoon` while the state is `off`.
   */
  provider: AutoProvider;
  /** Where the photo stands with Apple Auto. */
  apple: AppleAuto;
  /** Apple Auto's steps in effect (the photo's answer, or its burst's), null when Auto is the rule. */
  apple_steps: AppleAutoSteps | null;
  light_class: LightClass;
  /** 0–1. */
  light_confidence: number;
  /** Poisson–Gaussian noise model, `variance = a · signal + b`. */
  noise: { a: number; b: number };
}

/** The Input with every `Auto` replaced by the number it resolves to (`values.input`). */
export interface ResolvedInput {
  pos: NodePos;
  exposure_ev: number;
  light_source: LightSource;
  kelvin: number;
  tint: number;
  sharpen: { amount: number; radius_px: number };
  noise_reduction: { luminance: number; color: number; detail: number };
  lens: LensSettings;
  decode: DecodeOptions;
  rolloff: Rolloff;
  crop: Crop | null;
  orientation: Orientation;
  white_pick: [x: number, y: number] | null;
}

/** A corrector's grade with every `Auto` replaced by the number it resolves to. */
export interface GradeValues {
  /** The contrast in effect: the manual value, or the photo's Auto contrast. */
  contrast: number;
  brightness: number;
  /** Highlights, shadows and black in effect: the manual value, or the photo's Auto value. */
  highlights: number;
  shadows: number;
  white: number;
  black: number;
  /** The wheels' points in effect. */
  color_balance: ColorBalancePoints;
  /** The saturation in effect: the manual value, or the photo's Auto saturation. */
  saturation: number;
  color_warp: ColorWarp;
  curve: Curves;
}

/** A corrector with its grade resolved (`values.main`, `values.nodes[…]`); only Main has Auto. */
export interface ResolvedCorrector {
  /** The node's id (Main is 1). */
  id: number;
  name: string;
  bypass: boolean;
  pos: NodePos;
  trim: NodeTrim;
  grade: GradeValues;
  masks: MaskSettings;
}

/** The Output (it has no Auto). */
export interface ResolvedOutput {
  pos: NodePos;
  look: LookId;
  look_intensity: number;
  output_sharpening: number;
}

/** The settings with every `Auto` replaced by the number it resolves to, node by node (`docs/23` section 3.9). */
export interface ResolvedValues {
  input: ResolvedInput;
  /** Main, node 1. */
  main: ResolvedCorrector;
  /** The other correctors, by id (their values are their fields: they have no Auto). */
  nodes: ResolvedCorrector[];
  output: ResolvedOutput;
}

/** What `get_settings` and `update_settings` return: the panel's whole state for one photo. */
export interface ResolvedSettings {
  photo_id: PhotoId;
  /** The stored settings, with `Auto` kept as `Auto`. */
  settings: DevelopSettings;
  /** The same settings with every `Auto` resolved against `estimates`. */
  values: ResolvedValues;
  auto: AutoFlags;
  estimates: AutoEstimates;
}

/** "Apply to" on the Look card, and the scope of `apply_look`. */
export type ApplyScope = "this" | "picked" | "all";

// ---------------------------------------------------------------------------
// Looks (docs/08 §Look model)
// ---------------------------------------------------------------------------

/** Where a look comes from. ARRI looks keep their numbered group ("3000 Film"). */
export type LookGroup =
  | { kind: "built_in" }
  | { kind: "arri"; no: number; name: string }
  | { kind: "user" };

/** What a look's LUT expects as input (`docs/08`). */
export type LookInput = "logc4" | "logc3_ei800" | "logc3_to_rec709";

/**
 * The library a look belongs to: the Look tab shows one section per library, in this order (`docs/08` §Look model). The core works it
 * out from the group, the input and the file format, so the app and `ym looks list` agree.
 */
export type LookLibrary = "built_in" | "arri_logc4" | "arri_logc3" | "arri_logc3_to_rec709" | "arri_alf2" | "user";

/** The kind of file an imported look is kept as (`aml` is ARRI's ALF2). */
export type LookFormat = "cube" | "alf4" | "alf4c" | "aml";

/** One entry of the look library. */
export interface Look {
  id: LookId;
  name: string;
  group: LookGroup;
  input: LookInput;
  /** The section the look is listed in. */
  library: LookLibrary;
  /** The kind of file it is kept as; null for a built-in look. */
  format: LookFormat | null;
  /** Points per axis of its 3D table (65, 33, …); null for a built-in look. */
  lut_size: number | null;
  /** The user's default look (a preference, shown with the DEFAULT tag). */
  is_default: boolean;
  /** The look's file is gone or its hash changed: shown disabled, "File missing or changed". */
  missing: boolean;
}

/** What `looks_import` reports (addition: `docs/01` names the command, not the result). */
export interface LooksImportResult {
  /** Looks added by this import; empty when everything was already there. */
  added: Look[];
  /** Files whose hash matched a look that was already imported (a re-import adds nothing, `docs/08`). */
  unchanged: number;
}

// ---------------------------------------------------------------------------
// Presets (docs/30 sections 5 to 8): the wire types of the core's `presets` module.
// ---------------------------------------------------------------------------

/** The eight groups of fields a preset holds, in the order of `docs/30` section 2 (UI labels: Look, Lens, Light, Colour, Detail, Curve, RAW, Nodes). */
export type PresetGroup = "look" | "lens" | "light" | "color" | "detail" | "curve" | "raw" | "nodes";

/** The look of a preset that holds the `look` group: its id, and its name so that a missing look can be named. */
export interface PresetLook {
  id: LookId;
  name: string;
}

/** One preset of `presets_list`. */
export interface PresetEntry {
  /** The name, which is the identity (ignoring case). */
  name: string;
  /** The groups it holds, in the order of `docs/30` section 2. */
  groups: PresetGroup[];
  /** The look it names, with the `look` group; `null` without. */
  look: PresetLook | null;
  /** The look is not in the library, or its file is gone or changed. */
  look_missing: boolean;
  /** Applying the preset to the asked photo would change nothing (the ring on its tile); false for no photo. */
  matches: boolean;
  /** The first 12 hex digits of the file's SHA-256: the thumbnail's key, new when the preset is saved again. */
  revision: string;
}

/** A file of the presets folder that could not be used (`docs/30` section 6). */
export interface DamagedPreset {
  /** The file's name in the folder. */
  file: string;
  /** Why, in the closed list of `docs/30` section 6. */
  reason: string;
}

/** The answer of `presets_list(photo_id)`. */
export interface PresetList {
  presets: PresetEntry[];
  damaged: DamagedPreset[];
  /** The presets folder. */
  folder: string;
}

/** Where a preset is made from (`preset_inspect`, `preset_save`). */
export type PresetSource = { kind: "photo"; photo_id: PhotoId } | { kind: "file"; path: string };

/** The answer of `preset_inspect(source)`: what the Save dialog needs. */
export interface PresetInspect {
  /** The groups to tick (`docs/30` section 4.1). */
  changed: PresetGroup[];
  /** The source is an export that has no `ym:AutoFields` (`docs/30` section 12). */
  older_export: boolean;
  /** The name of the source's look, when it is in the library. */
  look: string | null;
}

/** The answer of `preset_apply`: the fields of `PasteReport` and the look that was left out. */
export interface PresetApplyReport {
  pasted: PastedPhoto[];
  skipped: PhotoId[];
  /** The name of the preset's look when the library has none ("Warm evening uses the look Film warm, which isn't imported. Everything else was applied."); `null` otherwise. */
  missing_look: string | null;
  /** The sentence of a Reference Grade node of the test versions that the preset held and that was removed on reading (`docs/35` §12); `null` when there was none. */
  notice: string | null;
}

/** A name of an import that exists and was not replaced. */
export interface ImportExists {
  name: string;
  /** The file it came from. */
  path: string;
}

/** A file of an import that was refused. */
export interface ImportRefused {
  file: string;
  reason: string;
}

/** The answer of `presets_import` and `presets_import_dialog`. */
export interface ImportResult {
  added: string[];
  replaced: string[];
  exists: ImportExists[];
  refused: ImportRefused[];
}

/** The open album (`docs/31` section 6): its file, its name and whether it has changes that are not saved. */
export interface AlbumState {
  /** The album's name: the file's name without its extension ("Lisbon"). */
  name: string;
  /** The album file. */
  path: string;
  /** Something changed since the album was opened or last saved (the edited dot, "12 PHOTOS · EDITED"). */
  edited: boolean;
}

// ---------------------------------------------------------------------------
// The ARRI import wizard (docs/08 §Wizard, §Recognition rules, §Any other .cube). Additions to
// `docs/01`: the wizard needs to ask what a file is before anything is copied.
// ---------------------------------------------------------------------------

/**
 * The three free look packages ARRI publishes (`docs/08` §What users can import). The ids are the ones
 * of `data/looks/arri-packages.json`, except that the two look libraries that also come as ARRI Look Files
 * (the LogC4 one as `.alf4`, the LogC3 to Rec.709 one as `.aml`) are the same package here. ARRI's two display
 * LUT packages are not offered: Yellowmoon uses its own display rendering, and a display package that is chosen
 * anyway comes back `unusable` with a sentence that says so.
 */
export type PackageId = "look_library_logc4" | "look_library_logc3" | "look_library_logc3_to_rec709";

/** What a chosen source is: a zip, an unpacked folder, or a single `.cube` or look file. */
export type SourceKind = "zip" | "folder" | "file";

/**
 * What the recogniser made of one source (`looks_recognise`):
 *  - `package`: one of the five packages (an exact hash match, or by names and headers). `contents`
 *    reads "87 .cube · 65-point", or "87 .alf4 · 33-point" for the same looks as ARRI Look Files (the
 *    LogC4 library as `.alf4`, the LogC3 to Rec.709 one as `.aml`); `note` carries a remark that does not
 *    stop the import (more files than expected).
 *  - `look_files`: ARRI Look Files (`.alf4`, `.alf4c`, `.aml`) that are not part of a package: the person's
 *    own looks. Each file says what it expects, so nothing is asked. `input` is what they all expect, or
 *    null when they differ; `note` says how they are imported (and that an `.alf4c`'s display transforms are
 *    not used).
 *  - `needs_answer`: `.cube` files that match no package. The person says what they expect as input
 *    (`looks_import` takes it as `input`); `note` says why, and `suggestion` is what the names suggest.
 *  - `unusable`: nothing can be imported. `reason` is the plain explanation, for example "Its checksum does
 *    not match, so the file is damaged. Download it again." When the
 *    package is known but damaged (`package_id` set), the reason says what to download again.
 *  - `missing`: the file is not there (moved or deleted since it arrived).
 */
export type Recognition =
  | {
      kind: "package";
      package_id: PackageId;
      /** "Look Library · LogC4". */
      title: string;
      /** "Look Library · LogC4 · log to log". */
      what: string;
      /** "87 .cube · 65-point". */
      contents: string;
      /** Files that will be copied. */
      file_count: number;
      /** The person's own look files (`.alf4`, `.alf4c`, `.aml`) in the same source, copied too as their own looks; 0 or absent when there are none. */
      look_file_count?: number;
      note: string | null;
    }
  | {
      kind: "look_files";
      /** "ARRI Look Files · LogC4". */
      what: string;
      /** "3 .alf4 · 33-point". */
      contents: string;
      /** Files that will be copied. */
      file_count: number;
      /** What every file expects as input; null when they differ. */
      input: LookInput | null;
      note: string | null;
    }
  | {
      kind: "needs_answer";
      file_count: number;
      /** The LUT size when every file has the same one. */
      lut_size: number | null;
      suggestion: LookInput | null;
      /** The person's own look files in the same source, copied too; 0 or absent when there are none. */
      look_file_count?: number;
      note: string;
    }
  | { kind: "unusable"; reason: string; package_id: PackageId | null }
  | { kind: "missing"; reason: string };

/** `looks_recognise(path)`: one source and what it is. Nothing is copied. */
export interface SourceRecognition {
  path: string;
  /** File or folder name: "ARRI_LookLibrary_LogC4.zip". */
  name: string;
  source: SourceKind;
  /** Size on disk; null for a folder or a missing file. */
  size_bytes: number | null;
  recognition: Recognition;
}

/** `looks_import_progress`: files copied so far from one source. */
export interface LooksImportProgress {
  path: string;
  done: number;
  total: number;
  /** The file just copied, when known. */
  file: string | null;
}

/** `looks_watch_downloads(enabled)`: whether the watcher is running, and why not when it was asked to. */
export interface WatchStatus {
  watching: boolean;
  /** Plain words, when macOS did not allow access to the Downloads folder. */
  problem: string | null;
}

/**
 * `download_found`: a zip whose name matches one of the packages has landed in Downloads and its size has been
 * stable for 2 s (`docs/08` §Wizard step 2).
 */
export interface DownloadFound {
  path: string;
  file_name: string;
  size_bytes: number;
  /** The package the name suggests, if exactly one. */
  package_hint: PackageId | null;
}

// ---------------------------------------------------------------------------
// Viewport
// ---------------------------------------------------------------------------

/** The photo cell's rectangle in CSS pixels (`viewport_set_rect`, `docs/01` §Native viewport). */
export interface ViewportRect {
  x: number;
  y: number;
  width: number;
  height: number;
  /** Device pixels per CSS pixel. */
  scale: number;
}

/** Pointer input over the photo, forwarded to the core. Coordinates are CSS px in the cell. */
export type ViewportInput =
  | { kind: "zoom"; factor: number; x: number; y: number }
  | { kind: "pan"; dx: number; dy: number }
  | { kind: "toggle_zoom"; x: number; y: number }
  | { kind: "pick_white"; x: number; y: number };

/**
 * What the open Crop panel shows instead of the stored crop and orientation (`viewport_set_crop`, `docs/11` §Crop): the whole crop canvas at this
 * angle and correction, turned by `orientation`. It belongs to the view: nothing of it is stored.
 */
export interface CropView {
  angle_deg: number;
  orientation: Orientation;
  /** Its lines are not needed for the picture. */
  perspective?: Perspective | null;
}

/** Fit to the cell, or a fixed zoom (50, 100, 200 %). */
export type ViewportMode = { kind: "fit" } | { kind: "percent"; value: number };

/**
 * How the mask view shows a node's mask: tinted over the photo as it is, or alone as grey (`docs/23` §5.8). A Relight node has two more (`docs/36` §2.5): `surface_map`
 * (the surface it is lit through, as colour, `rgb = (n + 1) / 2`) and `light` (its key `m · L` as grey, a Fill's occlusion included).
 */
export type MaskStyle = "overlay" | "mask_only" | "surface_map" | "light" | "spots";

/**
 * The mask view of the viewport (`viewport_set_mode`'s second argument): the mask of a corrector shown in the frame by the core, over
 * the photo or alone. `null` on the wire is the photo.
 */
export interface MaskView {
  /** The corrector whose mask is shown. */
  node: number;
  style: MaskStyle;
  /**
   * The row of that corrector whose own mask is shown instead of the corrector's (its place in the list, rows that are off included): the row
   * as it enters the node's fold, with its own Invert and Opacity (`docs/23` §5.8). Left out, or `null`, for the corrector's mask.
   */
  row?: number | null;
  /**
   * Show depth (`docs/23` §4.8): with `row` naming a Depth row, the frame shows the photo's depth map as grey, white for near, whole and not cut to the
   * row's band, whatever `style` says. A row that is not a Depth row shows its own mask. Left out is `false`.
   */
  depth?: boolean;
  /**
   * Show skin areas (`docs/27` S-11c): with `node` naming a Face Refinement node, the frame shows face `face`'s skin areas (1-based) tinted over
   * the photo, whatever `style` says. Left out, or `null`, is the node's mask as usual.
   */
  face?: number | null;
  /**
   * A node inside a Reference Grade container (`docs/35` §3.3): with `node` naming the container, the mask of the inner node with this inner
   * id is shown, as an ordinary node's is outside. Left out, or `null`, is `node` itself.
   */
  inner?: number | null;
  /**
   * Show spots (`docs/37` §2.6): with `style` `"spots"` and `node` naming an Object Removal node, the frame shows the node's output as a high-pass grey, so
   * a spot stands out; this is its Threshold, 0 to 100. Left out, or `null`, is 50.
   */
  spots?: number | null;
}

/**
 * `chroma_scatter(photo_id)`: the photo's colours on the colour warp's plane, at the warp's input (after C9, before the pins), for the
 * faint scatter behind the plane. A flat list `[a0, b0, a1, b1, …]` of at most 2048 points.
 */
export interface ChromaScatter {
  points: number[];
}

/** A kind of mask row, as the row's `kind` is written (`docs/23` §3.3). */
export type MaskKind = MaskItem["kind"];

/**
 * Which side of `viewport_map_points` the points are given in (`docs/23` §9): `"photo"` (points `[x, y]` in the photo frame, answered as CSS
 * pixels from the cell's corner, which may lie outside the cell) or `"cell"` (CSS pixels, answered as photo-frame fractions, `null` for a
 * point on the paper).
 */
export type MapFrom = "photo" | "cell";

/**
 * What the person did on the photo to find an object: `mask_find`'s `prompt` (`docs/23` §9), in the photo frame. A click is `point` (`positive`
 * for a part of the object, not for a part to take away); a drag with the Box tool is `box`.
 */
export type MaskFindPrompt = { kind: "point"; x: number; y: number; positive: boolean } | { kind: "box"; x0: number; y0: number; x1: number; y1: number };

/**
 * The answer of `mask_find` (`docs/23` §9). `found` carries what the Object row's `points` and `box` become (the click or box added to what the
 * row had) and the time the decoder took; the page sends it as one `masks.edit` row patch. `nothing` is no object there: the page adds no point and
 * changes nothing, and the error bar says "Nothing found there. Click another part of the object, or draw a box."
 */
export type MaskFindResult = { kind: "found"; points: Array<[number, number, boolean]>; box: [number, number, number, number] | null; took_ms: number } | { kind: "nothing" };

/**
 * The answer of `sample_depth` (`docs/23` §9, Pick depth): the far limit for the depth under the click, in the photo's depth order (0 is the nearest part of the
 * photo, 1 the farthest): the depth plus 0.1, at most 1. The page writes it as one `masks.edit` row patch (`far`): one undo step.
 */
export interface DepthFar {
  far: number;
}

/**
 * Why `focus_plane` has no far limit (`docs/23` §9): `no_focus_point` (an older body, a panorama, a file that is not from a Sony camera; answered at once, without
 * waiting for the depth map: the card says "This photo has no focus point." and the button stays off) or `map_failed` (the depth map could not be made).
 */
export type FocusReason = "no_focus_point" | "map_failed";

/**
 * The answer of `focus_plane` (`docs/23` §9, Focus plane): with a limit `far` is set as `sample_depth`'s and `reason` is `null`; without one it is
 * `null` and `reason` says why. The page writes the limit as one `masks.edit` row patch: one undo step. `exact_centre` is true when the camera's point is exactly
 * the frame's centre, which Sony also writes when it does not know where it focused: the card says "The camera may not have recorded where it focused. Check
 * the result."
 */
export interface FocusPlaneResult {
  far: number | null;
  exact_centre: boolean;
  reason: FocusReason | null;
}

/**
 * One face of a photo as the Face Refinement node's panel lists it (`docs/27` §10, S-11b): its number (1 for the leftmost, up to 32) and its box in the
 * oriented photo frame, the picture as it is shown (crop and turn applied), as shares of the frame's width and height.
 */
export interface FaceBox {
  number: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Where the faces of a photo are (`docs/27` decision 9): `finding` (the node says "Finding faces…" and the photo is shown without its effect), `ready` (the
 * faces are known; there may be none), `failed` (`message` says why; nothing asks again until the picture changes) and `models_missing` (this copy has no face
 * models: the node passes its picture through).
 */
export type FacePhase = "finding" | "ready" | "failed" | "models_missing";

/**
 * `face_state` (addition; also the answer of the `face_state` command): where the faces of a photo are. Sent when the core's face worker starts on a photo
 * (`finding`) and when it ends (`ready` with the numbered faces, or `failed`). While it runs the viewport is `viewport_busy { busy: true, finding: true }`; when
 * it ends the photo is drawn again with the retouch. `message` is the plain sentence of the failure or of the missing models, else `null`.
 */
export interface FaceState {
  photo_id: PhotoId;
  phase: FacePhase;
  faces: FaceBox[];
  message: string | null;
}

/** Where one removal's analysis is (`removal_state`, `docs/37` §3.3): being made, made, or not made. */
export type RemovalPhaseKind = "finding" | "ready" | "failed";

/** Why a removal can't be made, when the page has a word for it (`docs/37` §6.2). Another reason has only its sentence. */
export type RemovalReasonKind = "no_source" | "too_big" | "nothing_found" | "model_missing" | "no_skin_source";

/** What the line under Method adds about the source: a Heal copied from skin only, or the face is too small to find (`docs/37` §3.5). */
export type RemovalSkinKind = "skin" | "small_face";

/** What Auto chose for a removal: its pieces heal, fill, or both. */
export type RemovalResolvedKind = "heal" | "fill" | "both";

/** One removal's state in a `removal_state` event. */
export interface RemovalRowState {
  id: number;
  phase: RemovalPhaseKind;
  /** `failed` only: the reason, when the page has a word for it. */
  reason: RemovalReasonKind | null;
  /** `failed` only: the core's plain sentence (what went wrong and what to do). */
  message: string | null;
  /** `failed` only: whether "Try again" (`retry_removals`) can change it (the picture or a model failed, not the selection). */
  retry: boolean;
  resolved: RemovalResolvedKind | null;
  /** What the source line says of skin, once the analysis exists; null when it has nothing to say. */
  skin: RemovalSkinKind | null;
  /** The pieces of the hole, when it has more than one. */
  pieces: number | null;
  /** The offset the first Heal piece copies from, `[dx, dy]` in long edges (the unit of `source.offset`); null for a Fill and while there is no analysis. */
  source: [number, number] | null;
  /** An Object removal's hole as rings of photo-frame points (shares of the width and height); empty for the other kinds and while there is no analysis. */
  hole: Array<Array<[number, number]>>;
}

/** One Object Removal node's removals in a `removal_state` event. */
export interface RemovalNodeState {
  node: number;
  /** The removals that are on and select something. */
  removals: RemovalRowState[];
}

/** The head's "Finding… (n of m)": the analyses the running pass has made and has to make. */
export interface RemovalProgress {
  done: number;
  total: number;
}

/**
 * `removal_state` (addition): the core's removal worker for a photo started, made an analysis, or ended (`docs/37` §3.3), with where every removal stands, each Heal's
 * chosen source and each Object's hole outline. `progress` is null when the worker is idle. A node with no removal that is on and selects something is not listed.
 * While it runs the viewport is `viewport_busy.finding`. "Try again" is `retry_removals`.
 */
export interface RemovalState {
  photo_id: PhotoId;
  progress: RemovalProgress | null;
  nodes: RemovalNodeState[];
}

/** Where a photo's surface is (`surface_state`, `docs/36` §3.7): being made, made, or not made. */
export type SurfacePhase = "finding" | "ready" | "failed";

/**
 * `surface_state` (addition): the core's surface worker for a photo started (`finding`) or ended (`ready`, or `failed` with the plain sentence), for the head and
 * Light card of the photo's Relight nodes (`docs/36` §3.7). While it runs the viewport is `viewport_busy.finding`; when it ends the photo is drawn again with the
 * light. "Try again" is `retry_surface`.
 */
export interface SurfaceState {
  photo_id: PhotoId;
  phase: SurfacePhase;
  /** The sentence of a failure ("The surface can't be made: the surface model did not finish."), else null. */
  message: string | null;
}

/**
 * The answer of `relight_surface_depth` (`docs/36` §2.4): what the page needs to draw a Point or Spot light's Reach ring and a Spot's beam outline at the depth of the
 * surface under a handle. `rho` is `Z / Z_med` under each point asked, in order, from 1/64 to 64, `null` for sky or invalid pixels (drawn as 1); `f_tilde` is the focal
 * length in long edges at the median distance and `aspect` the frame's width over its height.
 */
export interface SurfaceDepth {
  f_tilde: number;
  aspect: number;
  rho: Array<number | null>;
}

/** Where a held reference came from (`docs/35` §9): an image file the person chose, or another photo of the strip. */
export type ReferenceKind = "file" | "photo";

/**
 * What the card shows of a reference the core holds for a node, for the session (`docs/35` §9; the answer of `reference_choose_file` and
 * `reference_choose_photo`): a label ("harbour-dusk.jpg", "Photo 3 of 7"), the sentences of the notes (`docs/34` §9.3) and the address of a small PNG of it on the
 * `ym-frame` scheme. The picture itself never crosses the bridge, and nothing here is saved.
 */
export interface ReferenceInfo {
  photo_id: PhotoId;
  node_id: number;
  label: string;
  source: ReferenceKind;
  notes: string[];
  grey: boolean;
  thumbnail: string;
}

/** What the grade service is doing (`docs/35` §5.1). */
export type GradeStage = "preparing" | "asking" | "rendering" | "measuring";

/** How a grade ended: `done` is *Graded*, `stopped` is the sixth round, 30 minutes or Cancel, `error` is a failure (`docs/35` §5). */
export type GradeEndKind = "done" | "stopped" | "error";

/**
 * `grade_progress` (`docs/35` §5.1): a step of a running grade. `round` is 0 for the structure pass (*Reading the look*) and 1 to `of` after. `line` is
 * the sentence for the panel ("Round 3 of 6 · Asking Claude Code"), `sentence` the agent's last one, `notice` the sentence for a small model
 * (§7.4), set once one has answered.
 */
export interface GradeProgress {
  photo_id: PhotoId;
  node_id: number;
  stage: GradeStage;
  round: number;
  of: number;
  line: string;
  sentence: string | null;
  notice: string | null;
}

/** One round of the grade for the Rounds tab (`docs/35` §5.7, §8.2). Session memory only: it is never saved. */
export interface GradeRoundInfo {
  /** 0 is the structure pass (the tab says *Structure*). */
  round: number;
  sentence: string;
  /** "14 of 16 rows in tolerance; no flags". */
  summary: string;
  /** A shading flag was raised: the line is amber. */
  flagged: boolean;
  /** The address of a PNG of the round's render (at most 160 px on the long edge) on the `ym-frame` scheme. */
  thumbnail: string;
  /** This round is what the node holds now. */
  in_use: boolean;
}

/**
 * `grade_round`: a round of a running grade got through (validated, rendered and measured). `patch` is the container as one patch from what the
 * photo holds, with this round's inner graph, notes and summary in it, and `summary` the look it says: the page shows them read-only inside the
 * container while the grade runs (`docs/35` §4.3) and never applies them; `grade_ended` carries the one patch that is. `patch` is `null` when the photo
 * can no longer take the graph.
 */
export interface GradeRoundEvent {
  photo_id: PhotoId;
  node_id: number;
  entry: GradeRoundInfo;
  patch: SettingsPatch | null;
  summary: string;
}

/**
 * `grade_ended` (`docs/35` §5): the grade is over; always the last event of a grade. `patch` is the container with the last good round in it: apply it
 * with `update_settings` as one undo step, then clear the run. `null` when nothing is to change.
 */
export interface GradeEnded {
  photo_id: PhotoId;
  node_id: number;
  end: GradeEndKind;
  /** "Graded in 4 rounds", "Stopped after 6 rounds", "Claude Code reported a rate limit. Your grade is back to round 3.". */
  message: string;
  /** The round the node holds now (0 is the structure pass); `null` when no round got through. */
  kept_round: number | null;
  summary: string;
  patch: SettingsPatch | null;
  model: string | null;
  notice: string | null;
}

/** `use_grade_round`'s answer: the patch that puts a round back (one undo step), and the summary it carries. */
export interface UsedGradeRound {
  round: number;
  patch: SettingsPatch;
  summary: string;
}

/**
 * `depth_state` (addition): the core's depth worker for a photo has ended (`docs/23` §4.8). `failed` is the plain sentence of the failure ("The Depth mask can't
 * be made: …") or `null` when the map is ready. The Depth rows with the eye on say "Finding…" while it runs (`viewport_busy.finding`); when it ends the photo is
 * drawn again with the mask, and a row whose map failed says "Can't be made".
 */
export interface DepthState {
  photo_id: PhotoId;
  failed: string | null;
}

/**
 * `object_state` (addition): SAM's encoder is working for a photo (`preparing`), or has stopped. The Object rows of that photo say "Getting ready…" while
 * it is (`docs/23` §7.6); when it stops with the features made the photo is drawn again.
 */
export interface ObjectState {
  photo_id: PhotoId;
  preparing: boolean;
}

/**
 * `vision_state` (addition): the core's worker for the Subject and People masks of a photo has ended its work (`docs/23` §4.5). `nothing_found` lists the
 * kinds whose newest mask for the photo found nothing: their rows say "Nothing found" (§7.6). The rows say "Finding…" while the worker runs
 * (`viewport_busy.finding`); when it ends the photo is drawn again with the masks. Sent each time the worker ends, with the list as it is then.
 */
export interface VisionState {
  photo_id: PhotoId;
  nothing_found: MaskKind[];
}

/**
 * Where in a node `sample_chroma` reads the colour (`docs/23` §9): `"warp_input"` (left out, or `null`) is the input of the node's colour warp,
 * after the node's own trim and grade (Pick colour of the Colour warp); `"node_input"` is the picture the node reads, before its trim and
 * grade, which is what a Colour range selects on (Pick colour of a Colour range).
 */
export type ChromaTap = "warp_input" | "node_input";

/** `sample_chroma(x, y, at, tap)`: the chroma of the pixel under a point of the photo cell, in the plane of the colour warp and of a Colour range's centre. */
export interface ChromaSample {
  a: number;
  b: number;
  /**
   * The mean of the three LogC4 codes of the same pixel (`docs/32` §3.11), which Pick colour of a Colour Uniform node turns into Lightness.
   * Additive: a core that does not answer it (before CU-04) leaves it out, and that pick does nothing.
   */
  tone?: number;
}

/** Display values under the pointer, 0–255 per channel (`sample_pixel`). */
export interface PixelSample {
  r: number;
  g: number;
  b: number;
}

/** Which backend draws the photo (`viewport_info`): see `ViewportInfo`. */
export type ViewportBackendKind = "native" | "fallback";

/**
 * `viewport_info` (addition): which backend draws the photo, so the photo cell knows whether to stay transparent
 * (`native`: a wgpu surface behind the webview) or to show the `viewport_frame` images (`fallback`).
 */
export interface ViewportInfo {
  backend: ViewportBackendKind;
}

/**
 * `viewport_frame` (addition, fallback viewport only): a new frame of the photo cell is ready. `url` is a PNG
 * (`ym-frame://localhost/<launch>/frame-<seq>.png`) of the cell's size in device pixels, letterbox included, in Display P3.
 * An empty `url` with a size of 0 × 0 says there is no picture any more: take the image away.
 */
export interface ViewportFrame {
  /** Counts up with every frame; also in `url`, so a changed frame is a new address. */
  seq: number;
  /** Width in device pixels. */
  width: number;
  /** Height in device pixels. */
  height: number;
  /** False when the frame was made from a coarser image while sharper tiles render; a sharp frame follows. */
  sharp: boolean;
  /** Where the PNG is; empty when there is no picture. */
  url: string;
}

/** One node's picture in `node_thumbnails_ready`: the corrector and the address of its thumbnail. */
export interface NodeThumbnail {
  /** The corrector (a card of the node view). */
  node: number;
  /**
   * With `node` a Reference Grade container: the inner id of the node inside it that this is the picture of (`docs/35` §3.3).
   * Without it, the picture is of `node` itself, which for a container is the picture at its output.
   */
  inner?: number | null;
  /**
   * Where the PNG is (`ym-frame://localhost/<launch>/node-<photo>-<node>-<version>.png`, `http://ym-frame.localhost/…` on Windows):
   * the picture after the node and then through the Output, about 160 px on its long edge. A new picture has a new address, and an
   * address names the same picture for as long as the app runs. The mock makes `blob:` ones.
   */
  url: string;
}

/**
 * `node_thumbnails_ready { photo_id, thumbnails }` (`docs/23` §5.7, §9): the answer to `node_thumbnails(photo_id)`, and only the
 * thumbnails that changed: a node that is not in the list keeps the address it has. The picture does not cross the bridge, as for
 * `thumbnail_ready`.
 */
export interface NodeThumbnailsReady {
  photo_id: PhotoId;
  thumbnails: NodeThumbnail[];
}

/**
 * `settings_changed` (addition): the core changed a photo's settings by itself: after a `viewport_input` Pick white
 * click, and once for each photo a `paste_settings` changed. Ask `get_settings` again (the webview skips the photos it is
 * pasting onto: the paste's answer says what changed).
 */
export interface SettingsChanged {
  photo_id: PhotoId;
}

/** `export_busy` (addition): an export is queued or running. "Update ready" waits while this is true. */
export interface ExportBusy {
  busy: boolean;
}

/**
 * `display_options` (addition, `docs/28` A-P12, `docs/11` *Display options*): the system's Reduce Transparency, Reduce Motion and
 * Increase Contrast settings, as the command `display_options()` answers them and as the event sends them when one changes. The page sets
 * `data-reduce-transparency`, `data-reduce-motion` and `data-increase-contrast` on `<html>` from them. All false off macOS.
 */
export interface DisplayOptions {
  reduce_transparency: boolean;
  reduce_motion: boolean;
  increase_contrast: boolean;
}

/**
 * `memory_notice` (addition, `docs/26` H-14): the computer is short of memory. `message` is the sentence the error bar shows as a
 * notice, or `null` when the level is normal again and the sentence goes. Sent once on the way into the critical level and once when
 * the level is normal; the core owns the words.
 */
export interface MemoryNotice {
  message: string | null;
}

/**
 * `viewport_busy` (addition): whether the viewport is working on a frame of the photo on screen, or on the full-resolution tiles a
 * frame needs, and whether the raw stages of that photo run on the CPU (no usable graphics card, a device error ended the route, the
 * device is lost, or a method the device does not run), which can take seconds. Sent when it changes (at most about 30 times a
 * second); `busy` goes false when the work is done or stopped, and when the cell shows no photo. The photo cell shows "Rendering on
 * the CPU" while both have held for 250 ms.
 */
export interface ViewportBusy {
  /** A frame, or the tiles a frame needs, is being made. */
  busy: boolean;
  /** The raw stages of the photo run on the CPU. */
  cpu: boolean;
  /**
   * The core makes the photo's first blur map for a Background mask in the round, or its Subject and People masks in the background (`docs/23`
   * §7.6): the Background, Subject and People rows say "Finding…" until `busy` goes false. While the Subject and People worker runs, `busy` and
   * `finding` stay true after the round that asked for the masks has ended. False otherwise, and once the photo has its map and its masks.
   */
  finding: boolean;
}

/**
 * Per-channel histogram of the current render, for the Light tab and the Curve plot
 * (addition: `docs/01` lists no command for it; see `Api.histogram`). Each array holds the
 * same number of bins from black (first) to white (last), normalised so the tallest bin of
 * any channel is 1.
 */
export interface HistogramData {
  red: number[];
  green: number[];
  blue: number[];
}

/** Colour spaces the viewport and the exports can use. */
export type ColorSpace = "srgb" | "display_p3" | "rec2020";

/** Demosaic path of the last render (header status "Neural · 42 ms · Display P3"). */
export type RenderPath = "neural" | "classical";

/** `render_stats` event payload. */
export interface RenderStats {
  ms: number;
  path: RenderPath;
  space: ColorSpace;
  /**
   * The zoom the last viewport frame was drawn at, in percent (device pixels per pixel of the final image, times 100), not rounded.
   * The core's own, which knows the lens crop, the straighten angle and the crop that the screen can only guess. `null` when the
   * sender has none (the mock): the screen then estimates it from the photo and the cell (`fitZoomExact`).
   */
  zoom_percent: number | null;
  /** The zoom at which the whole final image fits the cell, in percent and not rounded; `null` as `zoom_percent`. */
  fit_percent: number | null;
  /**
   * What the lens's bokeh reshaping did for the photo (`docs/21` §10), once the photo's planes exist: `reshaped`, and when it was not,
   * why (`not_asked`: no slider asks for it; `little_blur`: the photo has little out-of-focus background). `null` without a lens;
   * optional so that a sender with no lens to report (the mock) leaves it out.
   */
  lens?: { reshaped: boolean; reason: "not_asked" | "little_blur" | null } | null;
}

// ---------------------------------------------------------------------------
// Export (docs/09 §Options)
// ---------------------------------------------------------------------------

export type ExportFormat = "jpeg" | "tiff" | "png" | "dng";
export type TiffCompression = "none" | "lzw" | "zip";
export type BitDepth = 8 | 16;
/** What to do when the target file exists. */
export type IfExists = "skip" | "replace" | "keep_both";
/** Export size: the full frame, or the long edge in pixels (1000 to full, 20 px steps). */
export type ExportSize = { kind: "full" } | { kind: "long_edge"; px: number };

/**
 * The options of `docs/09`. Defaults: JPEG, quality 92, 16-bit, ZIP, sRGB, full size,
 * `{name}_{look}`, keep both. Colour space and size don't apply to DNG.
 */
export interface ExportOptions {
  format: ExportFormat;
  /** JPEG quality, 50–100. */
  jpeg_quality: number;
  /** TIFF and PNG share this preference. */
  bit_depth: BitDepth;
  tiff_compression: TiffCompression;
  color_space: ColorSpace;
  size: ExportSize;
  /** Destination folder; null means the default (`SessionState.default_export_folder`). */
  destination: string | null;
  /** Template with `{name}`, `{look}`, `{date}`, `{seq}`, `{camera}`. */
  name_template: string;
  if_exists: IfExists;
}

/** What to export and how. Settings are snapshotted by the core when the job is queued. */
export interface ExportJob {
  /** This photo, the picked photos, or all. */
  scope: ApplyScope;
  options: ExportOptions;
}

/** `export_estimate(job)`: the size and time shown in the Export panel ("≈ 120 MB"). */
export interface ExportEstimate {
  bytes: number;
  seconds: number;
  /**
   * Photos in the job with adjustments beyond the look. The command line preview cannot carry
   * them on one line, so the panel says "N photos have adjustments this command doesn't include."
   * (addition, `docs/09` §Options).
   */
  adjusted_photos: number;
  /**
   * A DNG of this job is close to, not the same as, the picture in the app: a photo in the job uses a look
   * with its own display rendering (LogC3 to Rec.709) at an intensity above 0. The panel then adds one sentence
   * to the DNG note (addition, `docs/09` §What a DNG carries).
   */
  dng_approximate: boolean;
  /**
   * Bytes available on the volume of the destination folder, read when the estimate is asked for
   * (`docs/26-hardening.md` P2-3); null when it cannot be read.
   */
  free_bytes: number | null;
  /** The destination folder `free_bytes` was read for, by its last component; null with it. */
  folder: string | null;
  /**
   * `free_bytes` is under 1.35 times `bytes` (the estimate's documented 90th-percentile error): the panel says
   * "This export needs about {size} and {free} is free in {folder}. It may stop part way." under the button.
   * A warning only; the export is never refused.
   */
  low_space: boolean;
}

/** `export_progress` event payload. */
export interface ExportProgress {
  job_id: ExportJobId;
  /** Output file name now being written. */
  file: string;
  /** Files finished. */
  done: number;
  total: number;
  /** Progress of `file`, 0–100 (addition: the panel's "45%" per-file tag). */
  file_percent: number | null;
  /**
   * Plain-words error for `file`, when it failed. A failed file counts in `done`, so the event that
   * reports it names that file and carries the new count; the queue goes on with the next one.
   */
  error: string | null;
  /** `file` already existed and "If it exists" is Skip: it counts in `done` but was not written (addition). */
  skipped: boolean;
  /**
   * `file` failed because of the destination (the disk is full, the folder is read-only or gone) and the job stopped
   * there: this is the job's last event and the files after `done` were not tried (`docs/26` P2-2).
   */
  stopped: boolean;
}

// ---------------------------------------------------------------------------
// Preferences (docs/01 §Persistence)
// ---------------------------------------------------------------------------

/** Folders remembered between runs. */
export interface LastUsedFolders {
  open: string | null;
  export: string | null;
  looks_import: string | null;
}

/** Everything that persists besides imported looks. The list is exhaustive (hard rule 4). */
export interface Preferences {
  default_look: LookId;
  /** Export defaults: format, quality, bits, compression, colour space, size, destination, name template, if-exists. */
  export_defaults: ExportOptions;
  remove_location_from_exports: boolean;
  check_for_updates_automatically: boolean;
  watch_downloads_during_import: boolean;
  last_used_folders: LastUsedFolders;
  /**
   * Who grades (`docs/22` section 10.1): Apple Intelligence by default. A provider that is not available, or a program the person has not
   * agreed to yet, acts as `yellowmoon`; the choice stays saved.
   */
  auto_provider: AutoProvider;
  /** Whether the person agreed to send photos through Claude Code and through Antigravity (`docs/22` section 10.2). */
  auto_consent: AutoConsent;
  /**
   * Whether the person agreed to Reference Grade sending its pictures through Claude Code and through Antigravity (`docs/35` section 7.5):
   * a consent of its own for each program, asked on the first Grade. Both false by default.
   */
  grade_consent: AutoConsent;
  /**
   * Instructions for the grading model (`docs/19` section 2, `docs/22` D1): the person's own instructions, at most 2000 characters, one
   * text for every provider; "" (the default) means `AutoStatus.default_instructions`.
   */
  apple_auto_instructions: string;
  /**
   * Single-key shortcuts (`docs/28` A-P11): on by default. Off, P, Z, C, W, N, F, B, M, A, `\`, 1 to 9, Delete and Backspace do nothing
   * outside a text box, and every action stays in the menu bar.
   */
  single_key_shortcuts: boolean;
}

/** A partial update of the preferences. */
export type PreferencesPatch = Partial<Preferences>;

// ---------------------------------------------------------------------------
// Events and errors
// ---------------------------------------------------------------------------

/** `photo_progress { id, stage, done }`: a stage of a photo's development started or finished. */
export interface PhotoProgress {
  id: PhotoId;
  stage: PhotoStage;
  /** True when `stage` has finished. A photo is ready when `thumbnail` is done. */
  done: boolean;
  /** Plain-words reason when the photo can't be developed (it becomes `skipped`). */
  error: string | null;
}

/**
 * `thumbnail_ready { id, url }`: the photo's thumbnail, a PNG of at most 240 px on its long edge, is at `url`. The picture does not
 * cross the bridge (as an array of byte values it was four times its size in JSON, 125 MB for 500 photos): the shell serves it on the
 * `ym-frame` scheme and an `<img>` loads it. A new thumbnail of the same photo (a look, a crop or a turn was applied) has a new
 * address, and so does the same thumbnail in the next launch of the app (`<launch>`). `url` is any address an `<img>` can load: the mock makes `blob:` ones.
 */
export interface ThumbnailReady {
  id: PhotoId;
  /** Where the PNG is (`ym-frame://localhost/<launch>/thumb-<id>-<version>.png`, `http://ym-frame.localhost/…` on Windows; `<launch>` is the app's
   * start time in hex milliseconds, a hyphen and a count). */
  url: string;
}

/** Updater phases (`docs/12` §In the app). */
export type UpdatePhase = UpdateState["phase"];

/**
 * `update_state { phase, version?, percent?, message? }`, as a union that says which fields each
 * phase carries. On the wire this is the flat object of `docs/01` with the optional fields
 * absent where they don't apply.
 */
export type UpdateState =
  | { phase: "idle" }
  | { phase: "available"; version: string }
  /** `percent` is 0–100; absent when the server sends no content length. */
  | { phase: "downloading"; version: string; percent?: number }
  | { phase: "ready"; version: string }
  /** `message` is the reason, shown on hover. */
  | { phase: "error"; message: string };

/** Where an error came from. */
export type ErrorScope =
  | "open"
  | "decode"
  | "render"
  | "export"
  | "looks"
  | "preferences"
  | "viewport"
  | "mask"
  | "presets"
  | "album"
  | "app";

/**
 * An error that reaches the UI: a plain message that also says what to do next
 * (`docs/01` §Errors and logging). Commands reject with it; the `error` event carries it.
 */
export interface AppError {
  scope: ErrorScope;
  message: string;
}

/** `install_cli_link` result: where the `ym` link was created (addition). */
export interface CliLinkResult {
  path: string;
}

/** What `open_dialog` offers. */
export type OpenKind = "files" | "folder";

/** One camera film of the Film node's picker (`docs/24` section 4.1); the list is `names.json` through the core. */
export interface FilmStockInfo {
  /** The profile id ("kodak_portra_400"). */
  id: string;
  /** The name shown to the person ("Kodak Portra 400"). */
  name: string;
  /** The group of the picker: `colour_negative`, `cine_negative` or `slide` (see `FILM_GROUPS`). */
  kind: string;
  /** The maker. */
  group: string;
  iso: number | null;
  /** The profile id of the paper "Matching paper" means for it; null for a slide. */
  matching_paper: string | null;
}

/** One still paper of the Film node's paper picker. */
export interface FilmPaperInfo {
  id: string;
  name: string;
}

/** `film_catalogue`: what the Film node's pickers list, and the credit lines (`docs/24` sections 4.6, 6.2 and 6.5). */
export interface FilmCatalogue {
  /** The 20 camera films in the order of the picker. */
  stocks: FilmStockInfo[];
  /** The 6 still papers (the cine print films are not listed). */
  papers: FilmPaperInfo[];
  /** The version of the film data ("0.3.2"). */
  profile_version: string;
  /** The credit line of the film data (`docs/24` section 6.2); the Film tab and About show it with its link. */
  credit: string;
  /** "Modelled on published data. Not affiliated with Kodak or Fujifilm." */
  disclaimer: string;
  /** "Kodak, Portra, Ektar, Vision3, Ektachrome, Kodachrome, Fujifilm, Velvia and the other film and paper names shown are trademarks of their owners." */
  trademarks: string;
}

/** What the app knows about itself, for About (addition). */
export interface AppInfo {
  /** The app and CLI version: "0.1.0". */
  version: string;
  /** The pipeline version written into exports (`docs/01` §Versions written into outputs). */
  pipeline_version: string;
  /** The operating system the app runs on, as Rust names it (`std::env::consts::OS`): "macos", "windows" or "linux" (`docs/22` section 12.3). */
  os: string;
  /** Whether this copy of Yellowmoon has the surface model (`docs/36` §3.7): without it Add node's Relight item is off. */
  surface_model: boolean;
}

/** `cli_link_status`: whether "Install Command-Line Tool…" has been done (addition, Preferences). */
export interface CliLinkStatus {
  installed: boolean;
  /** Where the `ym` link is, when installed. */
  path: string | null;
}

/**
 * The items of the native menu bar (`docs/11` §Menus) that need the webview. The core sends `menu_action` with one
 * of them; the items it handles itself (Show Looks Folder, the Help links) are not listed.
 */
export type MenuAction =
  | "about"
  | "preferences"
  | "check_for_updates"
  | "install_cli"
  | "open_files"
  | "open_folder"
  | "export"
  | "close_session"
  | "undo"
  | "redo"
  | "pick"
  | "pick_all"
  | "clear_picks"
  | "before_after"
  | "nodes"
  | "fit"
  | "zoom_100"
  | "zoom_in"
  | "zoom_out"
  | "next_photo"
  | "previous_photo"
  | "import_arri_looks"
  | "import_cube"
  | "make_default_look"
  | "copy_settings"
  | "paste_settings"
  | "paste_settings_to_picked"
  | "crop"
  | "auto_crop"
  | "draw_lines"
  | "pick_white"
  | "remove_photo"
  | "bypass_node"
  | "mask_view"
  | "save_preset"
  | "import_presets"
  | "new_preset_from_export"
  | "apply_preset"
  | "save"
  | "save_as"
  | "look_1"
  | "look_2"
  | "look_3"
  | "look_4"
  | "look_5"
  | "look_6"
  | "look_7"
  | "look_8"
  | "look_9";

/**
 * `set_menu_state(state)` (addition, 2026-10-16): which of the Edit menu's settings items are available. The webview knows (a developed
 * current photo, something copied, photos picked) and the native menu does not.
 */
export interface MenuState {
  /** Copy Settings: the current photo is developed. */
  copy_settings: boolean;
  /** Paste Settings: something is copied and the current photo is developed. */
  paste_settings: boolean;
  /** Paste Settings to Picked: something is copied and a photo is picked. */
  paste_settings_to_picked: boolean;
  /** Looks › Save Preset…: a developed current photo, and no dialog open (`docs/30` section 8). */
  save_preset: boolean;
  /** Looks › Apply Preset: the same. */
  apply_preset: boolean;
  /** File › Save: a photo is open and no dialog is (`docs/31` section 7). */
  save: boolean;
  /** File › Save As…: the same. */
  save_as: boolean;
}

/** `menu_action` event payload. `preset` is the name of the preset of `apply_preset` (`docs/30` section 8). */
export interface MenuActionEvent {
  action: MenuAction;
  preset?: string | null;
}

/** Event name → payload type, for the typed `on()`. `looks_changed` carries no data. */
export interface ApiEvents {
  photo_progress: PhotoProgress;
  /** Files of an open read so far (`open_paths`, `open_dialog`). */
  open_progress: OpenProgress;
  thumbnail_ready: ThumbnailReady;
  /** The thumbnails of a photo's nodes that changed (answers `node_thumbnails`; `docs/23` §5.7). */
  node_thumbnails_ready: NodeThumbnailsReady;
  render_stats: RenderStats;
  export_progress: ExportProgress;
  looks_changed: null;
  /** A preset was saved, renamed, replaced, imported or removed, by the app or by `ym` (`docs/30` section 8): read `presets_list` again. */
  presets_changed: null;
  /** The open album's state changed: an edit, a save, an open or a close (`docs/31` section 7): read `album_state` again. */
  album_changed: null;
  /** A provider's availability changed (a program found, signed in or out, a probe ended): read `auto_status_cached()` again (`docs/22` section 12.6). */
  auto_status_changed: null;
  update_state: UpdateState;
  error: AppError;
  /** Files of one source copied so far during `looks_import` (the wizard's Import step). */
  looks_import_progress: LooksImportProgress;
  /** The Downloads watcher found a package zip (`looks_watch_downloads`). */
  download_found: DownloadFound;
  /** A menu item that needs the webview was chosen. */
  menu_action: MenuActionEvent;
  /** The fallback viewport has a new frame of the photo cell, or none any more. */
  viewport_frame: ViewportFrame;
  /** The core changed a photo's settings by itself (a Pick white click, a paste); ask for them again. */
  settings_changed: SettingsChanged;
  /** An export is queued or running, or the queue has just gone quiet. */
  export_busy: ExportBusy;
  /** The viewport is working on a frame (and whether on the CPU), or has stopped. */
  viewport_busy: ViewportBusy;
  /** SAM's encoder started or stopped working for a photo (`docs/23` §7.6: the Object rows say "Getting ready…"). */
  object_state: ObjectState;
  /** The Subject and People worker ended its work for a photo, and which kinds found nothing (`docs/23` §7.6: those rows say "Nothing found"). */
  vision_state: VisionState;
  /** The depth worker ended its work for a photo, and whether the map failed (`docs/23` §7.6: a failed row says "Can't be made"). */
  depth_state: DepthState;
  /** The surface worker started or ended its work for a photo, and whether the surface failed (`docs/36` §3.7: a Relight node's head says "Finding surfaces…" or "Can't be made"). */
  surface_state: SurfaceState;
  /** The removal worker started, made an analysis or ended its work for a photo, with where each removal stands (`docs/37` §3.3: the Removal node's head says "Finding… (n of m)"). */
  removal_state: RemovalState;
  /** The face worker started or ended its work for a photo, and where the faces are (`docs/27` S-11b: the Face Refinement node says "Finding faces…"). */
  face_state: FaceState;
  /** A step of a running Reference Grade (`docs/35` §5.1): the stage, the round and the sentence for the panel. */
  grade_progress: GradeProgress;
  /** A round of a running grade got through (`docs/35` §5.7). */
  grade_round: GradeRoundEvent;
  /** The grade is over; its patch is the one undo step (`docs/35` §5). */
  grade_ended: GradeEnded;
  /** The computer is short of memory and background work is paused (the sentence), or it is not any more (`null`). */
  memory_notice: MemoryNotice;
  /** One of the system's display options changed (Reduce Transparency, Reduce Motion, Increase Contrast; macOS only). */
  display_options: DisplayOptions;
}

/** Names of the events the core emits. */
export type ApiEventName = keyof ApiEvents;

// ---------------------------------------------------------------------------
// Presets and albums: the shell's answers (the core's types are above, beside `LooksImportResult`)
// ---------------------------------------------------------------------------

/** `preset_export`'s answer: where the shell wrote the file. */
export interface PresetExported {
  path: string;
}

/** What `album_save` answers when a file was written: where, and the album's name. */
export interface AlbumSaved {
  path: string;
  name: string;
}
