/** The light ball (`docs/36` §2.4; RL-15): the geometry, the keys, and a drag that sends one patch a frame and a final one. */
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { installManualRaf } from "../../test/raf";
import type { ManualRaf } from "../../test/raf";
import { mockRect } from "../../test/raf";
import { BALL_SIZE, directionAt, directionWords, LightBall, puckAt } from "./LightBall";

describe("the ball's geometry", () => {
  it("puts the puck at the azimuth round the ball and cos(elevation) of the way to the rim", () => {
    const top = puckAt(0, 0);
    expect(top.x).toBeCloseTo(0, 6);
    expect(top.y).toBeLessThan(0);
    const right = puckAt(90, 0);
    expect(right.x).toBeCloseTo(-top.y, 6);
    expect(right.y).toBeCloseTo(0, 6);
    const centre = puckAt(123, 90);
    expect(Math.hypot(centre.x, centre.y)).toBeCloseTo(0, 6);
    const half = puckAt(180, 60);
    expect(half.y).toBeCloseTo(-top.y * 0.5, 6);
  });

  it("reads a point back as the azimuth and elevation that put the puck there", () => {
    for (const [az, el] of [[315, 45], [0, 0], [90, 30], [200, 70], [45, 10]] as const) {
      const at = puckAt(az, el);
      expect(directionAt(at.x, at.y, 0)).toEqual({ azimuth: az, elevation: el });
    }
    expect(directionAt(0, 0, 123)).toEqual({ azimuth: 123, elevation: 90 });
    // Past the rim it is grazing, at the same azimuth.
    expect(directionAt(500, 0, 0)).toEqual({ azimuth: 90, elevation: 0 });
  });

  it("says the direction in words", () => {
    expect(directionWords(315, 45).text).toBe("From the upper left, 45° up");
    expect(directionWords(0, 0).text).toBe("From the top, 0° up");
    expect(directionWords(180, 10).side).toBe("From the bottom");
    expect(directionWords(270, 90).text).toBe("From the camera, straight on");
  });
});

describe("the ball as a control", () => {
  let raf: ManualRaf;
  beforeEach(() => {
    raf = installManualRaf();
  });
  afterEach(() => raf.restore());

  const setup = (azimuth = 315, elevation = 45) => {
    const onChange = vi.fn();
    render(<LightBall azimuth={azimuth} elevation={elevation} softness={20} temperature={0} onChange={onChange} />);
    const ball = screen.getByRole("slider", { name: "Light direction" });
    mockRect(ball, { left: 100, top: 100, width: BALL_SIZE, height: BALL_SIZE });
    return { ball, onChange };
  };

  it("has the accessible name and a value text, and takes the focus", () => {
    const { ball } = setup();
    expect(ball).toHaveAttribute("aria-valuetext", "From the upper left, 45° up");
    expect(ball).toHaveAttribute("tabindex", "0");
  });

  it("moves 1° with an arrow and 10° with Shift, sends a final value each time, and wraps the azimuth", () => {
    const { ball, onChange } = setup(359, 89);
    fireEvent.keyDown(ball, { key: "ArrowRight" });
    expect(onChange).toHaveBeenLastCalledWith(0, 89, true);
    fireEvent.keyDown(ball, { key: "ArrowUp", shiftKey: true });
    expect(onChange).toHaveBeenLastCalledWith(359, 90, true);
    fireEvent.keyDown(ball, { key: "ArrowDown" });
    expect(onChange).toHaveBeenLastCalledWith(359, 88, true);
    fireEvent.keyDown(ball, { key: "Home" });
    expect(onChange).toHaveBeenLastCalledWith(359, 90, true);
  });

  it("sends one patch a frame while it is dragged, and one final patch on release", () => {
    const { ball, onChange } = setup();
    const centre = 100 + BALL_SIZE / 2;
    const at = puckAt(90, 0);
    fireEvent.pointerDown(ball, { pointerId: 1, button: 0, clientX: centre, clientY: centre });
    fireEvent.pointerMove(ball, { pointerId: 1, clientX: centre + at.x / 2, clientY: centre });
    fireEvent.pointerMove(ball, { pointerId: 1, clientX: centre + at.x, clientY: centre });
    expect(onChange).not.toHaveBeenCalled();
    raf.flush();
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenLastCalledWith(90, 0, false);
    fireEvent.pointerUp(ball, { pointerId: 1, clientX: centre + at.x, clientY: centre });
    expect(onChange).toHaveBeenCalledTimes(2);
    expect(onChange).toHaveBeenLastCalledWith(90, 0, true);
    fireEvent.pointerMove(ball, { pointerId: 1, clientX: centre, clientY: centre });
    raf.flush();
    expect(onChange).toHaveBeenCalledTimes(2);
  });
});
