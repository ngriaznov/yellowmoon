import { useCallback, useEffect, useRef, useState } from "react";
import type {
  CropAspect,
  CropSuggestion,
  CropView,
  InputNode,
  Orientation,
  Perspective,
  PerspectiveLine,
  PerspectiveSolve,
  PhotoId,
  PhotoSummary,
  ResolvedSettings,
} from "../../api/types";
import { isReady } from "../../state/photo";
import { inputOf, inputPatch } from "../../state/settingsGraph";
import type { AppStore } from "../../state/store";
import {
  angleLabel,
  canvasOf,
  constrainFrame,
  fitInOutline,
  fitInside,
  fitRatio,
  FIT_MARGIN_PX,
  FULL_RECT,
  imageAspectOf,
  isFullRect,
  largestInOutline,
  outlineOf,
  planOf,
  presetRatio,
  project,
  rotateRect90,
  sameRect,
} from "./cropMath";
import type { Canvas, CorrectionPlan, Outline, Rect } from "./cropMath";
import { addLine, correctionOf, NO_PERSPECTIVE, PERSPECTIVE_LINES, storedPerspective, turnPerspective } from "./perspective";

/** What the crop panel is editing. Nothing reaches the settings until Done. */
export interface CropDraft {
  /**
   * The frame as the person set it (the base). The frame shown, drawn and sent is this one fitted inside the straightened photo
   * ({@link shownFrame}): it shrinks as the angle grows and grows back to the base towards 0°.
   */
  rect: Rect;
  angle_deg: number;
  aspect: CropAspect;
  orientation: Orientation;
  /** Auto crop is on (`docs/20-auto-crop.md` §1): the angle and the frame follow the core's proposal for the aspect and orientation. */
  auto: boolean;
  /** The perspective correction (`docs/40` §4); null while nothing has been done to it. Amount alone is kept here, not in the crop. */
  perspective?: Perspective | null;
  /** The correction `rect` was set under (`docs/40` §4.2). */
  under?: Perspective | null;
  /** The person (or Auto) set the frame. Until then it is the largest frame of the aspect inside a corrected photo. */
  moved?: boolean;
}

/**
 * What the Frame card's note says about Auto crop: a proposal on its way, the proposal in effect, or that none could be made (for
 * {@link AUTO_CROP_FAILED_MS}, with Auto off). Null: nothing.
 */
export type AutoCropNote = { kind: "asking" } | { kind: "answer"; suggestion: CropSuggestion } | { kind: "failed" } | null;

/** How long the note says that no frame could be suggested. */
export const AUTO_CROP_FAILED_MS = 4000;

/** How long a refused line and its sentence are shown. */
export const REFUSED_LINE_MS = 4000;

/** The two sliders whose value is the truth over the lines, and the two that leave the lines alone. */
export type PerspectiveSlider = "vertical_deg" | "horizontal_deg" | "amount" | "aspect";

/** A line the core refused, with the one it crosses, drawn in red for a moment. */
export interface RefusedLines {
  line: PerspectiveLine;
  other: PerspectiveLine | null;
}

/** The Perspective card and the lines on the photo. */
export interface PerspectiveSession {
  /** What the view shows (`viewport_set_crop`), as one string: places on the photo are mapped again when it changes. */
  viewKey: string;
  /** The sliders' values (all at rest without a correction). */
  value: Perspective;
  /** The corrected photo on its crop canvas after Straighten, or null without a correction. */
  outline: Outline | null;
  /** The correction is at its limit. */
  limited: boolean;
  setSlider: (slider: PerspectiveSlider, value: number) => void;
  /** The card's Reset: no lines, no sliders. The frame and Straighten stay. */
  reset: () => void;
  /** Draw lines is on. */
  drawing: boolean;
  setDrawing: (on: boolean) => void;
  /** The lines as they are drawn now, oldest first. */
  lines: PerspectiveLine[];
  /** The selected line, as an index into `lines`. */
  selected: number | null;
  select: (index: number | null) => void;
  /** A line was drawn; it is added as `addLine` says and solved for. */
  add: (line: PerspectiveLine) => void;
  /** An end was moved: the line shows there, and `settle` asks the core. */
  move: (index: number, line: PerspectiveLine) => void;
  /** The pointer was let go, or the key: the core is asked for the angles of the lines as they are drawn. */
  settle: (index: number) => void;
  remove: (index: number) => void;
  refused: RefusedLines | null;
  /** The last line was too short to use: the card says so, as long as it shows a crossing pair. */
  tooShort: boolean;
  /** A new line that the page dropped as too short. */
  short: () => void;
}

/** The crop session: the draft and the actions of the panel and the frame over the photo. */
export interface CropSession {
  draft: CropDraft;
  /** What the view is told to show (`viewport_set_crop`). */
  view: CropView;
  /** The frame shown over the photo and sent with Done: the draft's frame fitted inside the photo straightened by its angle. */
  frame: Rect;
  /** Width ÷ height of the whole photo as it is turned now. */
  imageAspect: number;
  /** The pixel ratio the frame is locked to, or null for Free. */
  lockedRatio: number | null;
  /** Auto crop can't be asked for: the photo is still developing (as Crop itself can't start). */
  autoLocked: boolean;
  /** What the Frame card's note says about Auto crop. */
  autoNote: AutoCropNote;
  /** The Perspective card and the lines (`docs/40`). */
  perspective: PerspectiveSession;
  /**
   * A drag or an arrow key asks for this frame (worked out from {@link CropSession.frame}). It is kept inside the straightened photo
   * ({@link constrainFrame}) and becomes the draft's frame.
   */
  setRect: (rect: Rect) => void;
  setAspect: (aspect: CropAspect) => void;
  setAngle: (degrees: number) => void;
  rotate: () => void;
  reset: () => void;
  /** The Auto toggle and A: on asks the core for a proposal; off puts back the draft from just before it was turned on. */
  toggleAuto: () => void;
  /** Stores the draft and closes the panel. False when nothing was stored: the core refused it, or Done was already under way. */
  done: () => Promise<boolean>;
  cancel: () => void;
}

const normalise = (degrees: number): Orientation => ((((Math.round(degrees / 90) * 90) % 360) + 360) % 360) as Orientation;

/** The canvas of `photo` (its pixels) turned by `orientation`. */
const canvasFor = (photo: PhotoSummary, orientation: Orientation): Canvas => canvasOf(photo.width_px, photo.height_px, orientation);

/** A draft's correction on the canvas of its orientation, or null when the photo is left as it is. */
export function planFor(draft: Pick<CropDraft, "orientation">, perspective: Perspective | null | undefined, photo: PhotoSummary): CorrectionPlan | null {
  const correction = correctionOf(perspective, photo.focal_diagonals);
  return correction ? planOf(correction, canvasFor(photo, draft.orientation)) : null;
}

/** The pixel ratio of the frame that has not been moved: the chosen aspect's; Free is the photo's own shape. */
function unmovedRatio(aspect: CropAspect, rect: Rect, orientation: Orientation, photo: PhotoSummary): number {
  const imageAspect = imageAspectOf(photo.width_px, photo.height_px, orientation);
  return presetRatio(aspect, imageAspect, rect.width * imageAspect >= rect.height) ?? imageAspect;
}

/** The frame a draft that was not moved shows: the largest of its aspect inside the (straightened, corrected) photo. */
function unmovedFrame(draft: CropDraft, photo: PhotoSummary): Rect {
  const plan = planFor(draft, draft.perspective, photo);
  const ratio = unmovedRatio(draft.aspect, draft.rect, draft.orientation, photo);
  if (plan) return largestInOutline(ratio, outlineOf(plan, draft.angle_deg));
  const whole = fitRatio(FULL_RECT, ratio, imageAspectOf(photo.width_px, photo.height_px, draft.orientation));
  return fitInside(whole, draft.angle_deg, canvasFor(photo, draft.orientation));
}

const sameNumbers = (a: Perspective | null | undefined, b: Perspective | null | undefined, focal: number): boolean => {
  const [x, y] = [correctionOf(a, focal), correctionOf(b, focal)];
  if (!x || !y) return x === y;
  return x.vertical_deg === y.vertical_deg && x.horizontal_deg === y.horizontal_deg && x.amount === y.amount && x.aspect === y.aspect;
};

/** One crop canvas a frame can be a fraction of: the photo's canvas, the correction on it and Straighten. */
interface CanvasView {
  canvas: Canvas;
  plan: CorrectionPlan | null;
  angle_deg: number;
}

/**
 * `rect` of one crop canvas on another: its centre stays on the same point of the photo, and its size in pixels stays. With `turned`
 * the second canvas is the first a quarter turn clockwise, and the frame's sides change places. The frame is shrunk about its centre,
 * keeping its shape, until it lies on the canvas.
 */
function mapFrame(rect: Rect, from: CanvasView, to: CanvasView, turned: boolean): Rect {
  const size = (view: CanvasView): Canvas => view.plan?.size ?? view.canvas;
  const turn = (view: CanvasView): [number, number] => {
    const t = view.angle_deg * (Math.PI / 180);
    return [Math.cos(t), Math.sin(t)];
  };
  const middle = (view: CanvasView): [number, number] => view.plan?.centre ?? [view.canvas.width / 2, view.canvas.height / 2];
  const fromSize = size(from);
  const toSize = size(to);
  // The centre of the frame as a point of the photo's canvas: back through the Aspect, Straighten and the turned camera.
  const [fc, fs] = turn(from);
  const [ax, ay] = from.plan?.stretch ?? [1, 1];
  let x = ((rect.x + rect.width / 2 - 0.5) * fromSize.width) / ax;
  let y = ((rect.y + rect.height / 2 - 0.5) * fromSize.height) / ay;
  [x, y] = [fc * x + fs * y + middle(from)[0], -fs * x + fc * y + middle(from)[1]];
  if (from.plan) [x, y] = project(from.plan.inverse, x, y) ?? [from.canvas.width / 2, from.canvas.height / 2];
  if (turned) [x, y] = [from.canvas.height - y, x];
  // And forth again.
  if (to.plan) [x, y] = project(to.plan.forward, x, y) ?? [to.canvas.width / 2, to.canvas.height / 2];
  const [tc, ts] = turn(to);
  const [bx, by] = to.plan?.stretch ?? [1, 1];
  [x, y] = [x - middle(to)[0], y - middle(to)[1]];
  [x, y] = [tc * x - ts * y, ts * x + tc * y];
  const cx = Math.min(1, Math.max(0, (bx * x) / toSize.width + 0.5));
  const cy = Math.min(1, Math.max(0, (by * y) / toSize.height + 0.5));
  const width = (turned ? rect.height * fromSize.height : rect.width * fromSize.width) / toSize.width;
  const height = (turned ? rect.width * fromSize.width : rect.height * fromSize.height) / toSize.height;
  const s = Math.max(0, Math.min(1, (2 * cx) / width, (2 * (1 - cx)) / width, (2 * cy) / height, (2 * (1 - cy)) / height));
  return { x: cx - (s * width) / 2, y: cy - (s * height) / 2, width: s * width, height: s * height };
}

/** The canvas view of a draft under a correction. */
const viewOf = (draft: CropDraft, perspective: Perspective | null | undefined, photo: PhotoSummary): CanvasView => ({
  canvas: canvasFor(photo, draft.orientation),
  plan: planFor(draft, perspective, photo),
  angle_deg: draft.angle_deg,
});

/**
 * The draft's frame under the correction it has now (`docs/40` §4.2): its centre stays on the same point of the photo and its size in
 * pixels stays. Under the correction it was set under it is the frame itself.
 */
export function carriedFrame(draft: CropDraft, photo: PhotoSummary): Rect {
  if (sameNumbers(draft.under, draft.perspective, photo.focal_diagonals)) return draft.rect;
  return mapFrame(draft.rect, viewOf(draft, draft.under, photo), viewOf(draft, draft.perspective, photo), false);
}

/**
 * The frame a draft shows and sends: its frame fitted inside the photo straightened by its angle, on the canvas of its orientation, so
 * that the picture has no empty corner (`docs/11-ui.md` §Crop, the owner's decision of 2026-10-22). At 0° it is the draft's own. Under a
 * perspective correction (`docs/40` §4.2) it is the largest frame of the aspect until it is moved, and after that the moved frame carried
 * along with the photo and fitted inside the corrected outline.
 */
export function shownFrame(draft: CropDraft, photo: PhotoSummary): Rect {
  const plan = planFor(draft, draft.perspective, photo);
  if (plan && !draft.moved) return unmovedFrame(draft, photo);
  const base = draft.moved ? carriedFrame(draft, photo) : draft.rect;
  if (plan) return fitInOutline(base, outlineOf(plan, draft.angle_deg), FIT_MARGIN_PX);
  return fitInside(base, draft.angle_deg, canvasFor(photo, draft.orientation));
}

/**
 * Turns a draft into the `crop` setting: nothing when it is the whole photo, straight and uncorrected. While Auto crop is on the crop
 * says so (`auto: true`); off, the field is left out, as the core leaves `false` out (`docs/20-auto-crop.md` §2). So is `perspective`
 * when there is none (`docs/40` §4).
 */
export function draftToCrop(draft: CropDraft): InputNode["crop"] {
  const perspective = storedPerspective(draft.perspective);
  if (isFullRect(draft.rect) && Math.abs(draft.angle_deg) < 1e-9 && !perspective) return null;
  const crop = { rect: draft.rect, angle_deg: draft.angle_deg, aspect: draft.aspect, ...(perspective ? { perspective } : {}) };
  return draft.auto ? { ...crop, auto: true } : crop;
}

/** What the view shows of a draft: the whole crop canvas at its angle and correction, turned by its orientation. */
const viewFor = (draft: CropDraft): CropView => ({ angle_deg: draft.angle_deg, orientation: draft.orientation, perspective: storedPerspective(draft.perspective) });

/** The draft without its lines: for a Straighten that no longer is the one they asked for. */
const withoutLines = (p: Perspective | null | undefined): Perspective | null => (p && p.lines.length > 0 ? { ...p, lines: [] } : (p ?? null));

/** What a solve did, in the words of the sliders. */
export function solvedSentence(answer: Extract<PerspectiveSolve, { kind: "solved" }>): string {
  const values = `Vertical ${angleLabel(answer.vertical_deg)}, Horizontal ${angleLabel(answer.horizontal_deg)}, Straighten ${angleLabel(answer.straighten_deg)}.`;
  return answer.limited ? `${PERSPECTIVE_LINES.limit} ${values}` : values;
}

/**
 * Starts and ends a crop (`docs/11-ui.md` §Crop). While it is open nothing is stored: the core is told only what to show
 * (`viewport_set_crop`: the whole crop canvas at the draft's angle, correction and orientation), so the viewport shows the whole (turned,
 * straightened, corrected) photo while the webview draws the frame over it. Done stores the frame, the angle, the correction and the
 * orientation as one change that undo takes back in one step, and then ends the view; Cancel only ends the view.
 *
 * No border in photos (the owner's decision of 2026-10-22): the draft keeps the frame the person set (the base), and the frame shown,
 * drawn and sent is the base fitted inside the straightened photo ({@link shownFrame}). Straighten changes only the angle, so the shown
 * frame shrinks as the angle grows and grows back to the base towards 0°. A drag, a handle or an arrow key acts on the shown frame, is
 * kept inside ({@link constrainFrame}) and becomes the new base; an aspect, Rotate 90° and Reset set the base as before; Auto crop's
 * frame, inside already, is fitted all the same and becomes the base.
 *
 * Auto crop (`docs/20-auto-crop.md` §1): while the toggle is on, the angle and the frame follow the core's proposal for the draft's
 * aspect and orientation, asked again when either changes; moving the frame, a handle or Straighten, and Reset, turn it off. Only the
 * answer to the latest request counts, and only while Auto is still on in the open panel.
 */
export function useCropSession(
  store: AppStore,
  photo: PhotoSummary | null,
  rs: ResolvedSettings | null,
  /** Says a sentence to a screen reader (the screen's announcer). */
  say: (sentence: string) => void = () => {},
): { session: CropSession | null; start: () => void; active: boolean } {
  const [draft, setDraft] = useState<CropDraft | null>(null);
  const [autoNote, setAutoNote] = useState<AutoCropNote>(null);
  const original = useRef<{ crop: InputNode["crop"]; orientation: Orientation } | null>(null);
  /** Counts the times the panel opened and closed: a Done that answers after another did is not used. */
  const opening = useRef(0);
  /** A Done is on its way. */
  const finishing = useRef(false);
  /** The photo the crop was started on: its changes go there, wherever the person is when they are sent. */
  const target = useRef<PhotoId | undefined>(undefined);
  const latest = useRef(draft);
  latest.current = draft;
  /** The photo as it is now, for an answer that arrives later (its canvas is what the answer's frame is fitted to). */
  const latestPhoto = useRef(photo);
  latestPhoto.current = photo;
  /** The draft from just before Auto was turned on in this panel; null when the panel opened with Auto on. */
  const beforeAuto = useRef<CropDraft | null>(null);
  /** Counts the requests for a proposal. An answer is used only when no request, Auto off or close came after it. */
  const request = useRef(0);
  const failedTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Perspective: the tool, the lines that wait for their angles (drawn at once, kept when the core has answered) and what was refused.
  const [drawing, setDrawingState] = useState(false);
  const [pending, setPendingState] = useState<PerspectiveLine[] | null>(null);
  const pendingLines = useRef<PerspectiveLine[] | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [refused, setRefused] = useState<RefusedLines | null>(null);
  const [tooShort, setTooShort] = useState(false);
  const [solveLimited, setSolveLimited] = useState(false);
  /** Counts the solves; an answer is used only when nothing that overrules it came after. */
  const solving = useRef(0);
  const refusedTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const saying = useRef(say);
  saying.current = say;

  const setPending = useCallback((lines: PerspectiveLine[] | null) => {
    pendingLines.current = lines;
    setPendingState(lines);
  }, []);

  const clearRefused = useCallback(() => {
    if (refusedTimer.current !== null) clearTimeout(refusedTimer.current);
    refusedTimer.current = null;
    setRefused(null);
    setTooShort(false);
  }, []);

  /**
   * Shows why a line was not taken, for {@link REFUSED_LINE_MS}, and says it. One at a time: the last one takes the place of the one
   * before and starts the time again.
   */
  const refuse = useCallback(
    (pair: RefusedLines | null) => {
      clearRefused();
      if (pair) setRefused(pair);
      else setTooShort(true);
      refusedTimer.current = setTimeout(clearRefused, REFUSED_LINE_MS);
      saying.current(pair ? PERSPECTIVE_LINES.crossing : PERSPECTIVE_LINES.short);
    },
    [clearRefused],
  );

  /** The lines are overruled: a slider moved by hand, a Reset, a turn, the panel closing. */
  const forgetLines = useCallback(() => {
    solving.current += 1;
    setPending(null);
    setSelected(null);
    setSolveLimited(false);
    clearRefused();
  }, [setPending, clearRefused]);

  /** Sets the draft, and at once what an answer arriving before the next render reads. */
  const commit = useCallback((next: CropDraft | null) => {
    latest.current = next;
    setDraft(next);
  }, []);

  const clearFailedTimer = useCallback(() => {
    if (failedTimer.current === null) return;
    clearTimeout(failedTimer.current);
    failedTimer.current = null;
  }, []);

  /** Auto turns off, or the panel closes: a proposal on its way is not used, and the note goes. */
  const forgetAuto = useCallback(() => {
    request.current += 1;
    clearFailedTimer();
    setAutoNote(null);
  }, [clearFailedTimer]);

  // An answer that arrives after the screen has gone is not used either.
  useEffect(
    () => () => {
      request.current += 1;
      solving.current += 1;
      if (failedTimer.current !== null) clearTimeout(failedTimer.current);
      if (refusedTimer.current !== null) clearTimeout(refusedTimer.current);
    },
    [],
  );

  /** Shows the draft: the view only, nothing stored. */
  const push = useCallback(
    (next: CropDraft) => {
      if (target.current === undefined) return;
      store.setCropView(target.current, viewFor(next));
    },
    [store],
  );

  /** Ends the panel: the core shows the stored photo again, and nothing more of Auto or of a solve arrives. */
  const end = useCallback(() => {
    opening.current += 1;
    finishing.current = false;
    forgetAuto();
    forgetLines();
    setDrawingState(false);
    commit(null);
    store.setCropOpen(false);
    if (target.current !== undefined) store.setCropView(target.current, null);
  }, [store, commit, forgetAuto, forgetLines]);

  // Another photo came on the screen by whatever way, or the screen goes: the crop ends without being kept.
  const current = photo?.id;
  useEffect(() => {
    if (latest.current && current !== target.current) end();
  }, [current, end]);
  const ending = useRef(end);
  ending.current = end;
  useEffect(
    () => () => {
      if (latest.current) ending.current();
    },
    [],
  );

  /**
   * Asks the core for its proposal at an aspect and orientation. The answer sets the draft's angle (told to the core, as Straighten
   * does) and its frame (the first, best one); a failure turns Auto off and says so for {@link AUTO_CROP_FAILED_MS}.
   */
  const ask = useCallback(
    (aspect: CropAspect, orientation: Orientation) => {
      const id = target.current;
      if (id === undefined) return;
      request.current += 1;
      const asked = request.current;
      clearFailedTimer();
      setAutoNote({ kind: "asking" });
      // With a correction the proposal keeps it and the angle, and only proposes frames (`docs/40` §4.1).
      const now = latest.current;
      const perspective = storedPerspective(now?.perspective ?? null);
      const under: [] | [number, Perspective] = now && perspective ? [now.angle_deg, perspective] : [];
      void store.suggestCrop(id, aspect, orientation, ...under).then((answer) => {
        const current = latest.current;
        if (asked !== request.current || !current?.auto) return;
        if (!answer) {
          request.current += 1;
          commit({ ...current, auto: false });
          setAutoNote({ kind: "failed" });
          failedTimer.current = setTimeout(() => {
            failedTimer.current = null;
            setAutoNote((note) => (note?.kind === "failed" ? null : note));
          }, AUTO_CROP_FAILED_MS);
          return;
        }
        // The core's frame is inside already; the fit is a guard (a whole-photo frame at 0° stays the whole photo).
        const proposed = answer.frames[0]?.rect ?? current.rect;
        const summary = latestPhoto.current;
        const kept = answer.angle_deg === current.angle_deg ? current.perspective : withoutLines(current.perspective);
        const plan = summary ? planFor(current, kept, summary) : null;
        const rect = !summary
          ? proposed
          : plan
            ? fitInOutline(proposed, outlineOf(plan, answer.angle_deg), FIT_MARGIN_PX)
            : fitInside(proposed, answer.angle_deg, canvasFor(summary, current.orientation));
        const next: CropDraft = { ...current, rect, angle_deg: answer.angle_deg, perspective: kept, under: kept, moved: true };
        if (summary) next.moved = !sameRect(rect, unmovedFrame({ ...next, moved: false }, summary));
        commit(next);
        if (next.angle_deg !== current.angle_deg) push(next);
        setAutoNote({ kind: "answer", suggestion: answer });
      });
    },
    [store, push, commit, clearFailedTimer],
  );

  const start = useCallback(() => {
    if (!rs) return;
    const { crop, orientation } = inputOf(rs.settings);
    original.current = { crop, orientation };
    target.current = rs.photo_id;
    opening.current += 1;
    finishing.current = false;
    store.setCropOpen(true);
    beforeAuto.current = null;
    forgetAuto();
    forgetLines();
    setDrawingState(false);
    const perspective = crop?.perspective ?? null;
    const next: CropDraft = {
      rect: crop?.rect ?? FULL_RECT,
      angle_deg: crop?.angle_deg ?? 0,
      aspect: crop?.aspect ?? "original",
      orientation,
      auto: crop?.auto === true,
      perspective,
      under: perspective,
      moved: false,
    };
    const summary = latestPhoto.current;
    if (crop && summary) {
      // A stored frame that is exactly the largest of its aspect counts as not moved, so that it grows back when the correction goes.
      next.moved = !sameRect(crop.rect, unmovedFrame(next, summary));
      if (!next.moved && perspective) {
        const imageAspect = imageAspectOf(summary.width_px, summary.height_px, orientation);
        next.rect = fitRatio(FULL_RECT, unmovedRatio(next.aspect, crop.rect, orientation, summary), imageAspect);
      }
    }
    // A stored crop that pokes past the straightened photo (an older crop, or one from a settings file) is the base: the panel shows and
    // sends its fit, and Cancel leaves the stored one as it was.
    commit(next);
    push(next);
    // A crop made by Auto opens with Auto on, and the proposal is asked for again to fill the note (it is the same, docs/20 §9).
    if (next.auto) ask(next.aspect, next.orientation);
  }, [store, rs, ask, commit, forgetAuto, forgetLines, push]);

  if (!draft || !photo) return { session: null, start, active: false };

  const imageAspect = imageAspectOf(photo.width_px, photo.height_px, draft.orientation);
  const frame = shownFrame(draft, photo);
  const lockedRatio = presetRatio(draft.aspect, imageAspect, frame.width * imageAspect >= frame.height);
  const autoLocked = !isReady(photo);
  const plan = planFor(draft, draft.perspective, photo);
  const outline = plan ? outlineOf(plan, draft.angle_deg) : null;
  const value = draft.perspective ?? NO_PERSPECTIVE;
  const lines = pending ?? value.lines;

  /** A change of the Perspective card or a line: Auto goes off, as it does for Straighten. */
  const overruleAuto = (current: CropDraft): CropDraft => {
    if (current.auto) forgetAuto();
    return { ...current, auto: false };
  };

  /** Asks the core for the angles of `next`; `changed` is the line that was drawn or moved, which is the one refused. */
  const solve = (next: PerspectiveLine[], changed: PerspectiveLine | null): void => {
    const id = target.current;
    const current = latest.current;
    if (id === undefined || !current) return;
    solving.current += 1;
    const asked = solving.current;
    if (next.length === 0) {
      // No line is left: the sliders stay as they are.
      setPending(null);
      setSolveLimited(false);
      const emptied = { ...overruleAuto(current), perspective: withoutLines(current.perspective) };
      commit(emptied);
      push(emptied);
      return;
    }
    setPending(next);
    void store.solvePerspective(id, next, current.orientation, current.perspective?.aspect ?? 0).then((answer) => {
      const now = latest.current;
      if (asked !== solving.current || !now) return;
      setPending(null);
      if (answer?.kind === "crossing" && changed) {
        refuse({ line: changed, other: next.find((l) => l !== changed && l.kind === changed.kind) ?? null });
        return;
      }
      // The lines go back to the ones kept.
      if (answer?.kind === "too_short") {
        refuse(null);
        return;
      }
      if (answer?.kind !== "solved") return;
      const solved: CropDraft = {
        ...overruleAuto(now),
        angle_deg: answer.straighten_deg,
        perspective: { ...(now.perspective ?? NO_PERSPECTIVE), vertical_deg: answer.vertical_deg, horizontal_deg: answer.horizontal_deg, lines: next },
      };
      commit(solved);
      push(solved);
      setSolveLimited(answer.limited);
      saying.current(solvedSentence(answer));
    });
  };

  const drawnLines = (): PerspectiveLine[] => pendingLines.current ?? latest.current?.perspective?.lines ?? [];

  const perspective: PerspectiveSession = {
    viewKey: JSON.stringify(viewFor(draft)),
    value,
    outline,
    limited: (plan?.limited ?? false) || solveLimited,
    setSlider: (slider, to) => {
      const now = latest.current ?? draft;
      if ((now.perspective ?? NO_PERSPECTIVE)[slider] === to) return;
      const current = overruleAuto(now);
      const was = current.perspective ?? NO_PERSPECTIVE;
      const truth = slider === "vertical_deg" || slider === "horizontal_deg";
      if (truth) forgetLines();
      // What the last solve said about the limit is not about these sliders; the plan's own limit still counts.
      setSolveLimited(false);
      const next = { ...current, perspective: { ...was, [slider]: to, lines: truth ? [] : was.lines } };
      commit(next);
      push(next);
      // Reaching the limit with a slider is said too.
      if (!planFor(current, was, photo)?.limited && planFor(next, next.perspective, photo)?.limited) saying.current(PERSPECTIVE_LINES.limit);
    },
    reset: () => {
      forgetLines();
      const next = { ...overruleAuto(latest.current ?? draft), perspective: null };
      commit(next);
      push(next);
    },
    drawing,
    setDrawing: (on) => {
      setDrawingState(on);
      if (on && lines.length === 0) saying.current(PERSPECTIVE_LINES.draw);
      if (!on) {
        setSelected(null);
        clearRefused();
      }
    },
    lines,
    selected,
    select: setSelected,
    add: (line) => {
      clearRefused();
      setSelected(null);
      solve(addLine(drawnLines(), line), line);
    },
    move: (index, line) => {
      clearRefused();
      // A solve on its way is for the line where it was.
      solving.current += 1;
      setPending(drawnLines().map((l, i) => (i === index ? line : l)));
    },
    settle: (index) => {
      const next = pendingLines.current;
      if (next) solve(next, next[index] ?? null);
    },
    remove: (index) => {
      clearRefused();
      setSelected(null);
      solve(
        drawnLines().filter((_, i) => i !== index),
        null,
      );
    },
    refused,
    tooShort,
    short: () => {
      // The tool can have been put away while the press was being placed on the photo.
      if (latest.current) refuse(null);
    },
  };

  const withAspect = (rect: Rect, aspect: CropAspect, orientation: Orientation): Rect => {
    const aspectOfImage = imageAspectOf(photo.width_px, photo.height_px, orientation);
    const ratio = presetRatio(aspect, aspectOfImage, rect.width * aspectOfImage >= rect.height);
    return ratio === null ? rect : fitRatio(rect, ratio, aspectOfImage);
  };

  const session: CropSession = {
    draft,
    view: viewFor(draft),
    frame,
    imageAspect,
    lockedRatio,
    autoLocked,
    autoNote,
    perspective,
    // A drag or an arrow key: what was moved stays and Auto turns off. A drag keeps the callbacks of the render it began in, so the
    // draft is read as it is now. The frame asked for is kept inside the straightened photo, going from the frame shown now (inside)
    // as far towards it as it can (constrainFrame: the closed form of a bisection between the two), and becomes the base. At 0° every
    // frame on the photo is inside, so nothing changes there.
    setRect: (rect) => {
      const current = latest.current ?? draft;
      if (current.auto) forgetAuto();
      const canvas = canvasFor(photo, current.orientation);
      const from = shownFrame(current, photo);
      const corrected = planFor(current, current.perspective, photo);
      const within = corrected ? outlineOf(corrected, current.angle_deg) : null;
      const aspectNow = imageAspectOf(photo.width_px, photo.height_px, current.orientation);
      const locked = presetRatio(current.aspect, aspectNow, from.width * aspectNow >= from.height) !== null;
      const held = constrainFrame(from, rect, current.angle_deg, canvas, locked, FIT_MARGIN_PX, within);
      commit({ ...current, rect: held, under: current.perspective, moved: true, auto: false });
    },
    setAspect: (aspect) => {
      // A moved frame is reshaped where it is shown under the correction of now; one that was not moved stays the largest.
      const corrected = draft.moved && planFor(draft, draft.perspective, photo) !== null;
      const base = corrected ? shownFrame(draft, photo) : draft.rect;
      const next = { ...draft, aspect, rect: withAspect(base, aspect, draft.orientation), under: corrected ? draft.perspective : draft.under };
      commit(next);
      push(next);
      if (next.auto) ask(aspect, next.orientation);
    },
    setAngle: (angle_deg) => {
      const current = latest.current ?? draft;
      if (current.auto) forgetAuto();
      // Straighten moved by hand: the lines no longer say what the photo does.
      forgetLines();
      const next = { ...current, angle_deg, perspective: withoutLines(current.perspective), auto: false };
      commit(next);
      push(next);
    },
    rotate: () => {
      const orientation = normalise(draft.orientation + 90);
      // The corrected picture turns as it is seen: the correction is written again on the new canvas (`docs/40` §4.2).
      forgetLines();
      const now = draft.perspective ? turnPerspective(draft.perspective, draft.angle_deg, photo.focal_diagonals, canvasFor(photo, draft.orientation)) : null;
      const after: CropDraft = { ...draft, orientation, angle_deg: now?.angle_deg ?? draft.angle_deg, perspective: now?.perspective ?? null };
      const from = viewOf(draft, draft.perspective, photo);
      const to = viewOf(after, after.perspective, photo);
      // Without a correction the whole canvas turns, and the frame with it. With one the crop canvas may change with the turn, so the
      // frame is taken over by the point of the photo at its centre.
      const turned = from.plan || to.plan ? mapFrame(draft.moved ? carriedFrame(draft, photo) : shownFrame(draft, photo), from, to, true) : rotateRect90(draft.rect);
      const next = { ...after, rect: withAspect(turned, draft.aspect, orientation), under: after.perspective };
      commit(next);
      push(next);
      if (next.auto) ask(next.aspect, orientation);
    },
    reset: () => {
      if (draft.auto) forgetAuto();
      // The correction stays, turned back with the photo; a Straighten that goes takes the lines with it.
      let kept = Math.abs(draft.angle_deg) < 1e-9 ? draft.perspective : withoutLines(draft.perspective);
      for (let orientation = draft.orientation; kept && orientation !== 0; orientation = normalise(orientation + 90)) {
        kept = turnPerspective(kept, 0, photo.focal_diagonals, canvasFor(photo, orientation)).perspective;
      }
      forgetLines();
      const next: CropDraft = { rect: FULL_RECT, angle_deg: 0, aspect: "original", orientation: 0, auto: false, perspective: kept, under: kept, moved: false };
      commit(next);
      push(next);
    },
    toggleAuto: () => {
      if (autoLocked) return;
      if (!draft.auto) {
        beforeAuto.current = draft;
        const next = { ...draft, auto: true };
        commit(next);
        ask(next.aspect, next.orientation);
        return;
      }
      forgetAuto();
      // Back to the draft from before Auto was turned on here; when the panel opened with Auto on, the whole photo, straight, in the
      // aspect chosen now.
      const before = beforeAuto.current;
      const next: CropDraft = before
        ? { ...before, auto: false }
        : {
            ...draft,
            rect: withAspect(FULL_RECT, draft.aspect, draft.orientation),
            angle_deg: 0,
            auto: false,
            perspective: Math.abs(draft.angle_deg) < 1e-9 ? draft.perspective : withoutLines(draft.perspective),
            moved: false,
          };
      forgetLines();
      commit(next);
      push(next);
    },
    // The frame stored is the one shown: the base fitted inside the straightened photo. The whole photo at 0° is still no crop. The view
    // ends when the core has the change, so that no other picture comes between; a change it refuses leaves the panel and its draft.
    done: () => {
      const draft = latest.current;
      const id = target.current;
      if (!draft || id === undefined || finishing.current) return Promise.resolve(false);
      finishing.current = true;
      forgetAuto();
      forgetLines();
      setDrawingState(false);
      let sent = draftToCrop({ ...draft, rect: shownFrame(draft, photo) });
      const stored = original.current?.crop;
      // A frame that differs from the stored one by rounding alone is the stored one: Done without a change changes nothing.
      if (sent && stored && sameRect(sent.rect, stored.rect)) sent = { ...sent, rect: stored.rect };
      const asked = opening.current;
      return store.commit(inputPatch({ crop: sent, orientation: draft.orientation }), id).then((taken) => {
        // The panel can have gone meanwhile (another photo): what was stored stays stored, and there is nothing to close.
        if (asked === opening.current) {
          if (taken) end();
          else finishing.current = false;
        }
        return taken;
      });
    },
    cancel: () => {
      if (!finishing.current) end();
    },
  };
  return { session, start, active: true };
}
