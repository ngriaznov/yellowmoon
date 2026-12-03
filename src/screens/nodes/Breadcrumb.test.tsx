import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { Breadcrumb } from "./Breadcrumb";

describe("the breadcrumb inside a Reference Grade (docs/35 section 4.2)", () => {
  it("is a navigation called Graph path with two buttons, and the name is the current one", () => {
    render(<Breadcrumb name="Reference Grade" onLeave={() => undefined} />);
    const nav = screen.getByRole("navigation", { name: "Graph path" });
    expect(nav).toBeInTheDocument();
    const [graph, here] = screen.getAllByRole("button");
    expect(graph).toHaveTextContent("Graph");
    expect(here).toHaveTextContent("Reference Grade");
    expect(here).toHaveAttribute("aria-current", "location");
    expect(graph).not.toHaveAttribute("aria-current");
  });

  it("leaves on Graph, and the name goes nowhere", async () => {
    const user = userEvent.setup();
    const leave = vi.fn();
    render(<Breadcrumb name="Look" onLeave={leave} />);
    await user.click(screen.getByRole("button", { name: "Look" }));
    expect(leave).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: "Graph" }));
    expect(leave).toHaveBeenCalledTimes(1);
  });
});
