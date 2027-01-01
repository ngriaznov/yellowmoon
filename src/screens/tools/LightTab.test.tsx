/** The line at the right of the Light tab's histogram: the photo's ISO, shutter and aperture, without the ones the file does not have. */
import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import type { PhotoSummary } from "../../api/types";
import { createMockApi } from "../../api.mock";
import { StoreProvider } from "../../state/context";
import { createStore } from "../../state/store";
import { LightHistogram } from "./LightTab";

const photo = (over: Partial<PhotoSummary>): PhotoSummary => ({
  id: 4,
  file_name: "DSC04204.ARW",
  camera: { body: "Sony A1", model: "ILCE-1", model_id: 384, profile: "A7R IV", profile_id: "sony-ilce-7rm4", profile_version: "1.0.0", match_kind: { kind: "default" }, stand_in: true, matrix_route: false },
  iso: 400,
  shutter_s: 1 / 125,
  aperture_f: 2.8,
  captured_at: "2026-10-04T15:20:00",
  width_px: 8640,
  height_px: 5760,
  status: { kind: "ready" },
  picked: false,
  reduced: false,
  apple_pending: false,
  focal_diagonals: 0.8,
  ...over,
});

let unmount: (() => void) | undefined;
afterEach(() => {
  unmount?.();
  unmount = undefined;
});

function show(p: PhotoSummary): void {
  const store = createStore(createMockApi({ speed: Number.POSITIVE_INFINITY }), 0);
  unmount = render(
    <StoreProvider store={store}>
      <LightHistogram store={store} photo={p} />
    </StoreProvider>,
  ).unmount;
}

describe("the Light tab's exposure line", () => {
  it("shows ISO, shutter and aperture", () => {
    show(photo({}));
    expect(screen.getByText("ISO 400 · 1/125 · f/2.8")).toBeInTheDocument();
  });

  it("leaves out an aperture of 0 instead of showing f/0", () => {
    show(photo({ aperture_f: 0 }));
    expect(screen.getByText("ISO 400 · 1/125")).toBeInTheDocument();
    expect(screen.queryByText(/f\/0/)).toBeNull();
  });

  it("leaves out every field the file lacks", () => {
    show(photo({ aperture_f: 0, shutter_s: 0, iso: 0 }));
    expect(screen.queryByText(/ISO|f\/|1\//)).toBeNull();
  });
});
