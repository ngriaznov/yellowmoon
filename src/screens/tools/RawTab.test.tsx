import { describe, expect, it } from "vitest";
import type { CameraInfo } from "../../api/types";
import { cameraNote, detectedLabel, shortBody } from "./RawTab";

const fuji = (model: string, over: Partial<CameraInfo>): CameraInfo => ({
  body: `Fujifilm ${model}`,
  model,
  model_id: null,
  profile: "X-T3",
  profile_id: "fujifilm-x-t3",
  profile_version: "1.0.0",
  match_kind: { kind: "exact" },
  stand_in: false,
  matrix_route: false,
  ...over,
});

describe("the Camera card of a Fujifilm photo", () => {
  it("names a measured body without Sony or a doubled model", () => {
    const camera = fuji("X-T3", {});
    expect(detectedLabel(camera)).toBe("Fujifilm X-T3");
    expect(shortBody(camera.body)).toBe("X-T3");
    expect(cameraNote(camera)).toBe("The X-T3 has its own measured profile.");
  });

  it.each([
    ["X-T30", { kind: "sensor_family", via: "Fujifilm X-T3" } as const, "Uses the X-T3 profile, a camera with the same published colour data."],
    [
      "X-A5",
      { kind: "default" } as const,
      "No measured profile for this camera. Its colours are borrowed from the Fujifilm X-T3, so they are an estimate.",
    ],
  ])("says the core's sentence for the %s", (model, match_kind, note) => {
    const camera = fuji(model, { match_kind, note });
    expect(cameraNote(camera)).toBe(note);
    expect(`${detectedLabel(camera)} ${cameraNote(camera)}`).not.toMatch(/Sony|ARW/);
  });
});
