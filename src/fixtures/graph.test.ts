import { describe, expect, it } from "vitest";
import { clampSettings, MOCK_ESTIMATES, resolveSettings } from "../api.mock";
import type { DevelopSettings, MaskItem, NodeLink, Removal, SettingsPatch } from "../api/types";
import {
  applyPatch,
  defaultLinks,
  defaultSettings,
  diffGraph,
  faceSettingsFor,
  inputOf,
  inputPatch,
  newBlur,
  newColorUniform,
  newCorrector,
  newFaceRefinement,
  newMixer,
  newRelight,
  newRemoval,
  nodeOf,
  outputPatch,
} from "../state/settingsGraph";
import { copiedPatch, COPY_LEAVES_OUT, GRAPH_TEXT, MAX_NODES, pastedOnto, portsOf, refusalOfPatch, validateGraph } from "./graph";

const picture = (from: number | "input", to: number | "output"): NodeLink => ({ from: { node: from, port: "picture" }, to: { node: to, port: "picture" } });
const key = (from: number, to: number): NodeLink => ({ from: { node: from, port: "key" }, to: { node: to, port: "key" } });

/** Main, then nodes 2 and 3 in a line. */
function line(): DevelopSettings {
  const base = defaultSettings();
  return {
    nodes: {
      items: [...base.nodes.items.slice(0, 2), newCorrector(2, [1, 0]), newCorrector(3, [2, 0]), ...base.nodes.items.slice(2)],
      links: [picture("input", 1), picture(1, 2), picture(2, 3), picture(3, "output")],
    },
  };
}

const withLinks = (s: DevelopSettings, links: NodeLink[]): DevelopSettings => ({ nodes: { ...s.nodes, links } });

describe("validateGraph: the core's rules, with the core's words (docs/23 section 3.5)", () => {
  it("accepts the default graph, a line of nodes and a key link", () => {
    expect(validateGraph(defaultSettings())).toBeNull();
    expect(validateGraph(line())).toBeNull();
    // A node that only makes a mask for another: node 3 reads Main's picture (a dead branch with a live key), and its key feeds node 2.
    const keyed = withLinks(line(), [picture("input", 1), picture(1, 2), picture(2, "output"), picture(1, 3), key(3, 2)]);
    expect(validateGraph(keyed)).toBeNull();
  });

  it("wants the Input, the Output and Main", () => {
    const base = defaultSettings();
    const noOutput: DevelopSettings = { nodes: { items: base.nodes.items.slice(0, 2), links: [picture("input", 1)] } };
    expect(validateGraph(noOutput)).toBe(GRAPH_TEXT.missingFixed);
    expect(GRAPH_TEXT.missingFixed).toBe("A photo needs its input, its output and node 1, Main.");
  });

  it("refuses two nodes with one id", () => {
    const s = line();
    const twice: DevelopSettings = { nodes: { ...s.nodes, items: [...s.nodes.items, newCorrector(2, [5, 5])] } };
    expect(validateGraph(twice)).toBe("Two nodes have the id 2.");
  });

  it("refuses a link that leaves the Output or enters the Input", () => {
    const direction = "A link goes from the output of one node to the input of another.";
    expect(validateGraph(withLinks(defaultSettings(), [...defaultLinks(), { from: { node: "output", port: "picture" }, to: { node: 1, port: "key" } }]))).toBe(direction);
    expect(validateGraph(withLinks(defaultSettings(), [...defaultLinks(), picture(1, "input" as never)]))).toBe(direction);
  });

  it("refuses a link that names a node the photo does not have, or a port the node does not have", () => {
    expect(validateGraph(withLinks(line(), [...line().nodes.links, picture(3, 7)]))).toBe("A link names node 7, which this photo does not have.");
    const noKey = { from: { node: "input", port: "key" }, to: { node: 1, port: "key" } } as NodeLink;
    expect(validateGraph(withLinks(line(), [noKey]))).toBe("The input has no port called “key”.");
    const toOutputKey = { from: { node: 1, port: "key" }, to: { node: "output", port: "key" } } as NodeLink;
    expect(validateGraph(withLinks(line(), [toOutputKey]))).toBe("The output has no port called “key”.");
  });

  it("refuses a picture joined to a key", () => {
    const mixed = { from: { node: 1, port: "picture" }, to: { node: 2, port: "key" } } as NodeLink;
    expect(validateGraph(withLinks(line(), [...line().nodes.links, mixed]))).toBe("A link joins a picture to a picture, or a key to a key.");
  });

  it("refuses an input with two links", () => {
    expect(validateGraph(withLinks(line(), [...line().nodes.links, picture(1, 3)]))).toBe("An input can have one link. Node 3 has two on its picture input.");
    expect(validateGraph(withLinks(line(), [picture("input", 1), picture(1, "output"), picture(1, 2), picture(2, 3), picture(3, "output")]))).toBe(
      "An input can have one link. The output has two on its picture input.",
    );
  });

  it("wants one picture link to the Output, and Main's picture from the Input", () => {
    expect(validateGraph(withLinks(line(), line().nodes.links.slice(0, 3)))).toBe("The output needs one picture link.");
    expect(validateGraph(withLinks(line(), [picture("input", 2), picture(2, 1), picture(1, 3), picture(3, "output")]))).toBe(
      "Node 1, Main, must take its picture from the input.",
    );
  });

  it("refuses circles, through picture links, key links or both", () => {
    const circle = "The nodes of this photo are linked in a circle. Remove a link.";
    expect(validateGraph(withLinks(line(), [picture("input", 1), picture(1, "output"), picture(2, 3), picture(3, 2)]))).toBe(circle);
    const throughKeys = withLinks(line(), [picture("input", 1), picture(1, 2), picture(1, 3), key(3, 2), key(2, 3), picture(2, "output")]);
    expect(validateGraph(throughKeys)).toBe(circle);
    const both = withLinks(line(), [picture("input", 1), picture(1, 2), picture(2, 3), key(3, 2), picture(3, "output")]);
    expect(validateGraph(both)).toBe(circle);
  });

  it("allows 64 correctors, Main included, and no more", () => {
    const many = (n: number): DevelopSettings => {
      const base = defaultSettings();
      const extra = Array.from({ length: n - 1 }, (_, i) => newCorrector(i + 2, [i + 1, 0]));
      const chain = [picture("input", 1), ...Array.from({ length: n - 1 }, (_, i) => picture(i + 1, i + 2)), picture(n, "output")];
      return { nodes: { items: [base.nodes.items[0]!, base.nodes.items[1]!, ...extra, base.nodes.items[2]!], links: chain } };
    };
    expect(validateGraph(many(MAX_NODES))).toBeNull();
    expect(validateGraph(many(MAX_NODES + 1))).toBe("A photo can have up to 64 nodes.");
  });

  it("holds the masks to their limits", () => {
    const row = { kind: "linear", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.5, 0.5], angle_deg: 0, feather: 0.2 } as const;
    const withMasks = (items: unknown[]): DevelopSettings => applyPatch(defaultSettings(), { nodes: { "1": { masks: { items: items as never } } } });
    expect(validateGraph(withMasks(Array.from({ length: 64 }, () => row)))).toBeNull();
    expect(validateGraph(withMasks(Array.from({ length: 65 }, () => row)))).toBe("A node can have up to 64 masks.");
    const object = (n: number) => ({ kind: "object", mode: "add", invert: false, enabled: true, opacity: 1, points: Array.from({ length: n }, () => [0.5, 0.5, true]), box: null, feather: 0, grow: 0, refine: 0.5 });
    expect(validateGraph(withMasks([object(256)]))).toBeNull();
    expect(validateGraph(withMasks([object(257)]))).toBe("An Object mask can have up to 256 points.");
    const brush = (n: number) => ({ kind: "brush", mode: "add", invert: false, enabled: true, opacity: 1, strokes: [{ size: 0.03, hardness: 0.5, erase: false, points: Array.from({ length: n }, () => [0.1, 0.1]) }], feather: 0, grow: 0, refine: 0 });
    expect(validateGraph(withMasks([brush(100_000)]))).toBeNull();
    expect(validateGraph(withMasks([brush(100_001)]))).toBe("A brush mask can have up to 100,000 points.");
  });
});

describe("refusalOfPatch: what the core refuses before it applies a patch", () => {
  const s = line();
  const refuse = (patch: SettingsPatch): string | null => refusalOfPatch(s, patch);

  it("lets a node's own fields through, and a node that is added with its kind", () => {
    expect(refuse(inputPatch({ exposure: { kind: "manual", ev: 1 } }))).toBeNull();
    expect(refuse(outputPatch({ look: "builtin:signature" }))).toBeNull();
    expect(refuse({ nodes: { "2": { trim: { tint: 4 }, grade: { white: 3 }, masks: { invert: true }, name: "x" } } })).toBeNull();
    expect(refuse({ nodes: { "9": { kind: "corrector", name: "New" } } })).toBeNull();
    expect(refuse({ remove: [3], links: [] })).toBeNull();
  });

  it("refuses to remove the Input, the Output or Main", () => {
    for (const id of ["input", "output", 1] as const) expect(refuse({ remove: [id] })).toBe("The input, the output and node 1, Main, can't be removed.");
  });

  it("refuses a node the photo does not have, unless the patch gives its kind", () => {
    expect(refuse({ nodes: { "7": { name: "Peak" } } })).toBe("The patch names node 7, which this photo does not have.");
  });

  it("refuses a kind other than the node's", () => {
    expect(refuse({ nodes: { "2": { kind: "input" } } })).toBe("Node 2 is a corrector, not an input.");
    expect(refuse({ nodes: { input: { kind: "corrector" } } })).toBe("The input is an input, not a corrector.");
    expect(refuse({ nodes: { output: { kind: "input" } } })).toBe("The output is an output, not an input.");
    expect(refuse({ nodes: { "7": { kind: "output" } } })).toBe(GRAPH_TEXT.missingFixed);
  });

  it("refuses a field the node's kind does not have", () => {
    expect(refuse({ nodes: { "2": { exposure: { kind: "auto" } } } })).toBe("A corrector has no field called “exposure”.");
    expect(refuse({ nodes: { input: { grade: { white: 1 } } } })).toBe("An input has no field called “grade”.");
    expect(refuse({ nodes: { output: { name: "x" } } })).toBe("An output has no field called “name”.");
  });
});

describe("Copy and Paste: the core's rules (docs/23 section 3.8)", () => {
  it("copies the whole graph, with the Input's crop, orientation and white pick left out", () => {
    const edited = applyPatch(
      line(),
      {
        nodes: {
          input: { exposure: { kind: "manual", ev: 0.8 }, crop: { rect: { x: 0, y: 0, width: 0.5, height: 0.5 }, angle_deg: 1, aspect: "free" }, orientation: 90, white_pick: [0.5, 0.5] },
          "2": { name: "Peak", trim: { exposure_ev: 0.4 }, pos: [3, 1] },
        },
      },
    );
    const patch = copiedPatch(resolveSettings(1, edited, MOCK_ESTIMATES));
    expect(Object.keys(patch.nodes ?? {}).sort()).toEqual(["1", "2", "3", "input", "output"]);
    for (const field of COPY_LEAVES_OUT) expect(patch.nodes?.input).not.toHaveProperty(field);
    expect(patch.nodes?.input).toMatchObject({ kind: "input", exposure: { kind: "manual", ev: 0.8 } });
    expect(patch.nodes?.["2"]).toMatchObject({ kind: "corrector", name: "Peak", pos: [3, 1], trim: { exposure_ev: 0.4 } });
    expect(patch.links).toEqual(edited.nodes.links);
    expect(patch.remove).toBeUndefined();
  });

  it("copies Auto as Auto in the Input and Main, and Main's Auto stays Auto", () => {
    const patch = copiedPatch(resolveSettings(1, defaultSettings(), MOCK_ESTIMATES));
    expect(patch.nodes?.input).toMatchObject({ exposure: { kind: "auto" }, white_balance: { kind: "auto" }, sharpen: { kind: "auto" } });
    expect(patch.nodes?.["1"]?.grade?.contrast).toEqual({ kind: "auto" });
  });

  it("copies the node's combine mode with its masks, only at Intersect", () => {
    const linear: MaskItem = { kind: "linear", mode: "add", invert: false, enabled: true, opacity: 1, center: [0.5, 0.2], angle_deg: 4, feather: 0.25 };
    const s = applyPatch(line(), { nodes: { "2": { masks: { items: [linear], combine: "intersect" } }, "3": { masks: { items: [linear] } } } });
    const copy = copiedPatch(resolveSettings(1, s, MOCK_ESTIMATES));
    expect(copy.nodes?.["2"]?.masks?.combine).toBe("intersect");
    expect(copy.nodes?.["3"]?.masks && "combine" in copy.nodes["3"].masks).toBe(false);
  });

  it("refuses a combine other than add or intersect with the core's sentence", () => {
    const s = applyPatch(line(), { nodes: { "3": { masks: { combine: "merge" as never } } } });
    expect(validateGraph(s)).toBe("The masks of node 3 combine as “add” or “intersect”, not “merge”.");
    expect(GRAPH_TEXT.maskCombine(3, "merge")).toBe("The masks of node 3 combine as “add” or “intersect”, not “merge”.");
    expect(validateGraph(applyPatch(line(), { nodes: { "3": { masks: { combine: "intersect" } } } }))).toBeNull();
  });

  it("copies an Object mask empty, so it selects nothing on the new photo until it is clicked", () => {
    const object: MaskItem = { kind: "object", mode: "add", invert: false, enabled: true, opacity: 1, points: [[0.4, 0.4, true]], box: [0.1, 0.1, 0.5, 0.5], feather: 0, grow: 0, refine: 0.5 };
    const linear: MaskItem = { kind: "linear", mode: "subtract", invert: false, enabled: true, opacity: 1, center: [0.5, 0.2], angle_deg: 4, feather: 0.25 };
    const s = applyPatch(line(), { nodes: { "2": { masks: { items: [object, linear] } } } });
    const rows = copiedPatch(resolveSettings(1, s, MOCK_ESTIMATES)).nodes?.["2"]?.masks?.items;
    expect(rows?.[0]).toMatchObject({ kind: "object", points: [], box: null, refine: 0.5 });
    expect(rows?.[1]).toEqual(linear);
  });

  it("pastes without the Input's crop, orientation and white pick, whatever the patch says", () => {
    const target = line();
    const sneaky: SettingsPatch = { nodes: { input: { exposure: { kind: "manual", ev: 1 }, crop: null, orientation: 270, white_pick: [0.1, 0.1] } } };
    const pasted = pastedOnto(target, sneaky);
    expect(pasted.nodes?.input).toEqual({ exposure: { kind: "manual", ev: 1 } });
    expect(pasted.remove).toBeUndefined();
  });

  it("replaces the target's graph: a copy with links removes the target's correctors the copy does not have", () => {
    const source = copiedPatch(resolveSettings(1, defaultSettings(), MOCK_ESTIMATES));
    const pasted = pastedOnto(line(), source);
    expect(pasted.remove?.slice().sort()).toEqual([2, 3]);
    expect(refusalOfPatch(line(), pasted)).toBeNull();
    const result = applyPatch(line(), pasted);
    expect(validateGraph(result)).toBeNull();
    expect(result.nodes.items.map((n) => n.id)).toEqual(["input", 1, "output"]);
    expect(inputOf(result).exposure).toEqual({ kind: "auto" });
    expect(nodeOf(result, 2)).toBeUndefined();
  });
});

// ---------------------------------------------------------------------------
// The mixers, the Splitter and the Combiner (docs/25 section 2)
// ---------------------------------------------------------------------------

const link = (from: number | "input", fromPort: string, to: number | "output", toPort: string): NodeLink => ({ from: { node: from, port: fromPort }, to: { node: to, port: toPort } }) as NodeLink;

/** Main -> a Layer (node 2, input 1) -> the Output, with the Layer's other links given. */
function withLayer(more: NodeLink[] = [], kind: "layer" | "parallel" = "layer"): DevelopSettings {
  const base = defaultSettings();
  return {
    nodes: {
      items: [...base.nodes.items.slice(0, 2), newMixer(kind, 2, [1, 0]), ...base.nodes.items.slice(2)],
      links: [picture("input", 1), link(1, "picture", 2, "picture.1"), picture(2, "output"), ...more],
    },
  };
}

describe("the nodes of docs/25: ports and rules, with the core's words (docs/25 section 2.3)", () => {
  it("has the ports of each kind", () => {
    expect(portsOf("parallel")).toEqual([["picture.1", "picture.2", "picture.3", "picture.4", "picture.5", "picture.6", "picture.7", "picture.8"], ["picture"]]);
    expect(portsOf("layer")[1]).toEqual(["picture"]);
    expect(portsOf("splitter")).toEqual([["picture"], ["red", "green", "blue"]]);
    expect(portsOf("combiner")).toEqual([["red", "green", "blue"], ["picture"]]);
    expect(portsOf("corrector")).toEqual([["picture", "key"], ["picture", "key"]]);
  });

  it("accepts a Layer, a Parallel and the Splitter and Combiner of docs/25, with a channel swap", () => {
    expect(validateGraph(withLayer())).toBeNull();
    expect(validateGraph(withLayer([link(1, "picture", 2, "picture.2")], "parallel"))).toBeNull();
    const base = defaultSettings();
    const trio: DevelopSettings = {
      nodes: {
        items: [...base.nodes.items.slice(0, 2), newMixer("splitter", 2, [1, 0]), newMixer("combiner", 3, [2, 0]), ...base.nodes.items.slice(2)],
        links: [picture("input", 1), picture(1, 2), link(2, "red", 3, "green"), link(2, "green", 3, "blue"), link(2, "blue", 3, "red"), picture(3, "output")],
      },
    };
    expect(validateGraph(trio)).toBeNull();
  });

  it("refuses a ninth input", () => {
    expect(validateGraph(withLayer([link(1, "picture", 2, "picture.9")]))).toBe("A mixer can have up to 8 inputs.");
    expect(validateGraph(withLayer([link(1, "picture", 2, "picture.10")]))).toBe("A mixer can have up to 8 inputs.");
    expect(validateGraph(withLayer([link(1, "picture", "output", "picture.9")]))).toBe("The output has no port called “picture.9”.");
  });

  it("refuses a gap in a mixer's inputs", () => {
    const text = "Node 2 has a link on input 3 and none on input 2. A mixer's inputs are numbered from 1 with no gap.";
    expect(validateGraph(withLayer([link(1, "picture", 2, "picture.3")]))).toBe(text);
    expect(validateGraph(withLayer([link(1, "picture", 2, "picture.3")], "parallel"))).toBe(text);
    const first = withLayer();
    const noFirst = withLinks(first, [picture("input", 1), link(1, "picture", 2, "picture.2"), picture(2, "output")]);
    expect(validateGraph(noFirst)).toBe("Node 2 has a link on input 2 and none on input 1. A mixer's inputs are numbered from 1 with no gap.");
  });

  it("refuses a port the kind does not have, with the existing text", () => {
    for (const port of ["picture", "picture.0", "picture.01", "key", "red"]) {
      expect(validateGraph(withLayer([link(1, "picture", 2, port)])), port).toBe(`Node 2 has no port called “${port}”.`);
    }
    expect(validateGraph(withLayer([link(1, "key", 2, "key")]))).toBe("Node 2 has no port called “key”.");
    expect(validateGraph(withLayer([link(2, "key", 1, "key")]))).toBe("Node 2 has no port called “key”.");
    expect(validateGraph(withLayer([link(2, "red", 1, "picture")]))).toBe("Node 2 has no port called “red”.");
  });

  it("joins pictures to pictures and refuses a key into a mixer", () => {
    const keyInto = { from: { node: 1, port: "key" }, to: { node: 2, port: "picture.2" } } as NodeLink;
    expect(validateGraph(withLayer([keyInto]))).toBe(GRAPH_TEXT.linkPortTypes);
  });

  it("refuses two links on one mixer input, and counts the new kinds toward the 64 nodes", () => {
    expect(validateGraph(withLayer([link("input", "picture", 2, "picture.1")]))).toBe("An input can have one link. Node 2 has two on its picture.1 input.");
    const base = defaultSettings();
    const many = (n: number): DevelopSettings => ({
      nodes: {
        items: [...base.nodes.items.slice(0, 2), ...Array.from({ length: n }, (_, i) => newMixer("splitter", 2 + i, [1, 0])), ...base.nodes.items.slice(2)],
        links: defaultLinks(),
      },
    });
    expect(validateGraph(many(MAX_NODES - 1))).toBeNull();
    expect(validateGraph(many(MAX_NODES))).toBe("A photo can have up to 64 nodes.");
  });

  it("refuses a field of another kind in a patch, with the kind's name", () => {
    const s = withLayer();
    expect(refusalOfPatch(s, { nodes: { "2": { mode: "add", opacity: 0.5, bypass: true, name: "Glow" } } })).toBeNull();
    expect(refusalOfPatch(s, { nodes: { "2": { masks: { invert: true } } } })).toBe("A layer mixer has no field called “masks”.");
    expect(refusalOfPatch(s, { nodes: { "2": { kind: "corrector" } } })).toBe("Node 2 is a layer mixer, not a corrector.");
    expect(refusalOfPatch(s, { nodes: { "5": { kind: "combiner" } } })).toBeNull();
    expect(refusalOfPatch(s, { nodes: { "5": { kind: "splitter", bypass: true } } })).toBe("A splitter has no field called “bypass”.");
  });

  it("adds each kind with its defaults, changes mode and opacity, and copies the nodes whole", () => {
    let s = defaultSettings();
    s = applyPatch(s, {
      nodes: { "2": { kind: "layer", mode: "multiply", opacity: 0.4 }, "3": { kind: "parallel" }, "4": { kind: "splitter" }, "5": { kind: "combiner" } },
    });
    expect(nodeOf(s, 2)).toMatchObject({ kind: "layer", name: "Layer", bypass: false, mode: "multiply", opacity: 0.4 });
    expect(nodeOf(s, 3)).toMatchObject({ kind: "parallel", name: "Parallel", bypass: false });
    expect(nodeOf(s, 4)).toMatchObject({ kind: "splitter", name: "Splitter" });
    expect(nodeOf(s, 5)).toMatchObject({ kind: "combiner", name: "Combiner" });
    s = applyPatch(s, { nodes: { "2": { mode: "darken" } } });
    expect(nodeOf(s, 2)).toMatchObject({ mode: "darken", opacity: 0.4 });
    const copy = copiedPatch(resolveSettings(1, s, MOCK_ESTIMATES));
    expect(copy.nodes?.["2"]).toMatchObject({ kind: "layer", mode: "darken", opacity: 0.4 });
    expect(copy.nodes?.["4"]).toEqual({ kind: "splitter", name: "Splitter", pos: [3, 0] });
  });
});

describe("the Face Refinement node (docs/27 S-11a)", () => {
  const threeNodes = (): DevelopSettings => {
    const base = defaultSettings();
    return {
      nodes: {
        items: [...base.nodes.items.slice(0, 2), newFaceRefinement(2, [1, 0]), ...base.nodes.items.slice(2)],
        links: [picture("input", 1), picture(1, 2), picture(2, "output")],
      },
    };
  };

  it("starts at the approved amounts, with Same for all faces on and nothing protected", () => {
    expect(newFaceRefinement(2, [1, 0])).toEqual({
      kind: "face_refinement",
      id: 2,
      name: "Face Refinement",
      bypass: false,
      pos: [1, 0],
      same_for_all: true,
      all: { blemish: 30, dark_circles: 30, even_skin: 25, texture: 0, skin_contrast: 0, shadow_desaturation: 0, shine_removal: 0, teeth_whitening: 0, teeth_desaturation: 0, teeth_gamma: 0 },
      faces: [],
      protect: { strokes: [], feather: 0, grow: 0, refine: 0 },
      masks: { invert: false, items: [] },
    });
  });

  it("has the ports of a corrector, and the core's sentences for its fields", () => {
    expect(portsOf("face_refinement")).toEqual(portsOf("corrector"));
    const s = threeNodes();
    expect(validateGraph(s)).toBeNull();
    expect(refusalOfPatch(s, { nodes: { "2": { same_for_all: false, all: { blemish: 5 }, faces: [], protect: { strokes_keep: 0 }, masks: { invert: true } } } })).toBeNull();
    expect(refusalOfPatch(s, { nodes: { "2": { trim: { tint: 1 } } } })).toBe("A face refinement node has no field called “trim”.");
    expect(refusalOfPatch(s, { nodes: { "1": { faces: [] } } })).toBe("A corrector has no field called “faces”.");
    expect(refusalOfPatch(s, { nodes: { "2": { kind: "corrector" } } })).toBe("Node 2 is a face refinement node, not a corrector.");
    expect(refusalOfPatch(defaultSettings(), { nodes: { "2": { kind: "face_refinement" } } })).toBeNull();
  });

  it("refuses more than 32 faces and holds the protection to the brush limit", () => {
    const s = threeNodes();
    const face = (nodeOf(s, 2) as ReturnType<typeof newFaceRefinement>).all;
    const many = (n: number): DevelopSettings => applyPatch(s, { nodes: { "2": { faces: Array.from({ length: n }, () => face) } } });
    expect(validateGraph(many(32))).toBeNull();
    expect(validateGraph(many(33))).toBe(GRAPH_TEXT.tooManyFaces);
    const stroke = { size: 0.02, hardness: 0.5, erase: false, points: Array.from({ length: 100_001 }, (): [number, number] => [0.5, 0.5]) };
    expect(validateGraph(applyPatch(s, { nodes: { "2": { protect: { strokes: [stroke] } } } }))).toBe(GRAPH_TEXT.tooManyBrushPoints);
  });

  it("merges `all` by amount and applies the protection as a Brush row does", () => {
    let s = applyPatch(threeNodes(), { nodes: { "2": { all: { blemish: 70, texture: -20 } } } });
    expect(nodeOf(s, 2)).toMatchObject({ all: { blemish: 70, texture: -20, dark_circles: 30, even_skin: 25 } });
    const stroke = (x: number) => ({ size: 0.02, hardness: 0.5, erase: false, points: [[x, 0.5]] as [number, number][] });
    s = applyPatch(s, { nodes: { "2": { protect: { strokes_append: [stroke(0.1)] } } } });
    s = applyPatch(s, { nodes: { "2": { protect: { strokes_append: [stroke(0.2), stroke(0.3)] } } } });
    expect(nodeOf(s, 2)).toMatchObject({ protect: { strokes: [stroke(0.1), stroke(0.2), stroke(0.3)] } });
    s = applyPatch(s, { nodes: { "2": { protect: { strokes_keep: 1, feather: 0.4 } } } });
    expect(nodeOf(s, 2)).toMatchObject({ protect: { strokes: [stroke(0.1)], feather: 0.4 } });
  });

  it("gives face N the Nth entry, a face past the list face 1's, and `all` while Same for all faces is on", () => {
    const entry = (blemish: number) => ({ ...newFaceRefinement(2, [0, 0]).all, blemish });
    let s = applyPatch(threeNodes(), { nodes: { "2": { same_for_all: false, all: { blemish: 11 }, faces: [entry(40), entry(50)] } } });
    const node = () => nodeOf(s, 2) as ReturnType<typeof newFaceRefinement>;
    expect([1, 2, 3, 9, 0].map((n) => faceSettingsFor(node(), n).blemish)).toEqual([40, 50, 40, 40, 40]);
    s = applyPatch(s, { nodes: { "2": { same_for_all: true } } });
    expect([1, 2, 9].map((n) => faceSettingsFor(node(), n).blemish)).toEqual([11, 11, 11]);
    s = applyPatch(s, { nodes: { "2": { same_for_all: false, faces: [] } } });
    expect(faceSettingsFor(node(), 3).blemish).toBe(11);
  });

  it("copies the node whole with its masks", () => {
    const s = applyPatch(threeNodes(), { nodes: { "2": { same_for_all: false, faces: [{ ...newFaceRefinement(2, [0, 0]).all, blemish: 12 }] } } });
    const copy = copiedPatch(resolveSettings(1, s, MOCK_ESTIMATES));
    expect(copy.nodes?.["2"]).toMatchObject({ kind: "face_refinement", same_for_all: false, masks: { invert: false, items: [] } });
    expect(copy.nodes?.["2"]?.faces?.[0]?.blemish).toBe(12);
  });
});

describe("the Colour Uniform node (docs/32 section 5, CU-03)", () => {
  const withNode = (): DevelopSettings => {
    const base = defaultSettings();
    return {
      nodes: {
        items: [...base.nodes.items.slice(0, 2), newColorUniform(2, [1, 0]), ...base.nodes.items.slice(2)],
        links: [picture("input", 1), picture(1, 2), picture(2, "output")],
      },
    };
  };

  it("starts with no target and Compress at 0, and has the ports of a corrector", () => {
    const n = newColorUniform(2, [1, 0]);
    expect(n).toMatchObject({ kind: "color_uniform", name: "Uniform", bypass: false, target: null, compress: { hue: 0, saturation: 0, lightness: 0 } });
    expect(portsOf("color_uniform")).toEqual(portsOf("corrector"));
    expect(validateGraph(withNode())).toBeNull();
  });

  it("refuses a field of another kind, and a range, with the kind's name", () => {
    const s = withNode();
    expect(refusalOfPatch(s, { nodes: { "2": { target: null, compress: { hue: 10 } } } })).toBeNull();
    expect(refusalOfPatch(s, { nodes: { "2": { film: { stock: "x" } } } })).toBe("A Colour Uniform node has no field called “film”.");
    expect(refusalOfPatch(s, { nodes: { "1": { target: null } } })).toBe("A corrector has no field called “target”.");
    expect(refusalOfPatch(s, { nodes: { "2": { kind: "corrector" } } })).toBe("Node 2 is a Colour Uniform node, not a corrector.");
  });

  it("adds the node with a patch, sets a target whole, merges Compress and clears the target with null", () => {
    let s = applyPatch(defaultSettings(), { nodes: { "2": { kind: "color_uniform", target: { hue_deg: 26, saturation: 9.7, lightness_ev: -0.03 }, compress: { hue: 50 } } } });
    expect(nodeOf(s, 2)).toMatchObject({ kind: "color_uniform", compress: { hue: 50, saturation: 0, lightness: 0 }, target: { hue_deg: 26 } });
    s = applyPatch(s, { nodes: { "2": { compress: { lightness: 20 } } } });
    expect(nodeOf(s, 2)).toMatchObject({ compress: { hue: 50, saturation: 0, lightness: 20 } });
    s = applyPatch(s, { nodes: { "2": { target: null } } });
    expect(nodeOf(s, 2)).toMatchObject({ target: null });
  });

  it("copies the node whole, with an Object row emptied, and counts it toward the 64 nodes", () => {
    const rs = resolveSettings(1, withNode(), MOCK_ESTIMATES);
    const copy = copiedPatch(rs);
    expect(copy.nodes?.["2"]).toMatchObject({ kind: "color_uniform", target: null });
    const many: DevelopSettings = { nodes: { items: [...defaultSettings().nodes.items, ...Array.from({ length: MAX_NODES }, (_, i) => newColorUniform(i + 2, [i, 0]))], links: defaultLinks() } };
    expect(validateGraph(many)).toBe(GRAPH_TEXT.tooManyNodes);
  });
});

describe("the Blur node (docs/33 section 5, BL-02)", () => {
  const withNode = (): DevelopSettings => {
    const base = defaultSettings();
    return {
      nodes: {
        items: [...base.nodes.items.slice(0, 2), newBlur(2, [1, 0]), ...base.nodes.items.slice(2)],
        links: [picture("input", 1), picture(1, 2), picture(2, "output")],
      },
    };
  };

  it("starts as Soft at 20 with Respect mask edges on, and has the ports of a corrector", () => {
    const n = newBlur(2, [1, 0]);
    expect(n).toMatchObject({ kind: "blur", name: "Blur", bypass: false, type: "soft", soft: { radius: 20 }, respect_mask_edges: true });
    expect(n.lens).toEqual({ radius: 20, blades: 0, rotation_deg: 0, highlights: 0 });
    expect(n.motion).toEqual({ length: 20, angle_deg: 0 });
    expect(n.zoom).toEqual({ amount: 20, center: [0.5, 0.5] });
    expect(portsOf("blur")).toEqual(portsOf("corrector"));
    expect(validateGraph(withNode())).toBeNull();
  });

  it("refuses a field of another kind with the kind's name, and tells the two lens groups apart", () => {
    const s = withNode();
    expect(refusalOfPatch(s, { nodes: { "2": { type: "zoom", soft: { radius: 5 }, lens: { blades: 6 }, motion: { length: 3 }, zoom: { center: [0.2, 0.3] }, respect_mask_edges: false } } })).toBeNull();
    expect(refusalOfPatch(s, { nodes: { "2": { film: { stock: "x" } } } })).toBe("A Blur node has no field called “film”.");
    expect(refusalOfPatch(s, { nodes: { "1": { type: "soft" } } })).toBe("A corrector has no field called “type”.");
    expect(refusalOfPatch(s, { nodes: { "2": { kind: "corrector" } } })).toBe("Node 2 is a Blur node, not a corrector.");
    expect(refusalOfPatch(s, { nodes: { "2": { lens: { kind: "vintage" } } } })).toBe("A Blur node has no field called “lens.kind”.");
    expect(refusalOfPatch(s, { nodes: { input: { lens: { radius: 30 } } } })).toBe("An input has no field called “lens.radius”.");
    expect(refusalOfPatch(s, { nodes: { input: { lens: { flares: 30 } } } })).toBeNull();
  });

  it("adds the node with a patch, merges the groups part by part and keeps every type's values", () => {
    let s = applyPatch(defaultSettings(), { nodes: { "2": { kind: "blur", type: "lens", lens: { radius: 50, blades: 6 }, zoom: { center: [0.3, 0.6] } } } });
    expect(nodeOf(s, 2)).toMatchObject({ kind: "blur", type: "lens", lens: { radius: 50, blades: 6, rotation_deg: 0, highlights: 0 }, zoom: { amount: 20, center: [0.3, 0.6] } });
    s = applyPatch(s, { nodes: { "2": { type: "zoom" } } });
    s = applyPatch(s, { nodes: { "2": { type: "lens", lens: { highlights: 60 } } } });
    expect(nodeOf(s, 2)).toMatchObject({ type: "lens", soft: { radius: 20 }, lens: { radius: 50, blades: 6, highlights: 60 }, zoom: { center: [0.3, 0.6] } });
    // The Input's lens still merges its own parts.
    s = applyPatch(s, { nodes: { input: { lens: { flares: 40 } } } });
    expect(inputOf(s).lens.flares).toBe(40);
  });

  it("is held to its ranges as the core holds it: amounts 0 to 100, blades 0 or 3 to 12, the centre 0 to 1, the angles read modulo", () => {
    const wild = applyPatch(withNode(), {
      nodes: {
        "2": {
          name: "  ",
          soft: { radius: 140 },
          lens: { radius: -5, blades: 2, rotation_deg: -15, highlights: 101 },
          motion: { length: 200, angle_deg: 200 },
          zoom: { amount: -1, center: [1.5, -0.25] },
        },
      },
    });
    expect(nodeOf(clampSettings(wild), 2)).toMatchObject({
      name: "Blur",
      soft: { radius: 100 },
      lens: { radius: 0, blades: 3, rotation_deg: 345, highlights: 100 },
      motion: { length: 100, angle_deg: 20 },
      zoom: { amount: 0, center: [1, 0] },
    });
    const round = applyPatch(withNode(), { nodes: { "2": { lens: { blades: 0 }, respect_mask_edges: false } } });
    expect(nodeOf(clampSettings(round), 2)).toMatchObject({ lens: { blades: 0 }, respect_mask_edges: false });
  });

  it("copies the node whole, with an Object row emptied, and counts it toward the 64 nodes", () => {
    const rs = resolveSettings(1, withNode(), MOCK_ESTIMATES);
    const copy = copiedPatch(rs);
    expect(copy.nodes?.["2"]).toMatchObject({ kind: "blur", type: "soft", respect_mask_edges: true });
    const many: DevelopSettings = { nodes: { items: [...defaultSettings().nodes.items, ...Array.from({ length: MAX_NODES }, (_, i) => newBlur(i + 2, [i, 0]))], links: defaultLinks() } };
    expect(validateGraph(many)).toBe(GRAPH_TEXT.tooManyNodes);
  });
});

describe("the Relight node (docs/36 section 6, RL-04)", () => {
  const withNode = (): DevelopSettings => {
    const base = defaultSettings();
    return {
      nodes: {
        items: [...base.nodes.items.slice(0, 2), newRelight(2, [1, 0]), ...base.nodes.items.slice(2)],
        links: [picture("input", 1), picture(1, 2), picture(2, "output")],
      },
    };
  };

  it("starts as a Directional light from the upper left with the Exposure at +1.0, and has the ports of a corrector", () => {
    const n = newRelight(2, [1, 0]);
    expect(n).toMatchObject({ kind: "relight", name: "Relight", bypass: false, trim: { exposure_ev: 1, temperature: 0, tint: 0 } });
    expect(n.light).toMatchObject({ type: "directional", softness: 20, directional: { azimuth_deg: 315, elevation_deg: 45 } });
    expect(n.light.point).toEqual({ position: [0.3, 0.3], height: 5, reach: 15 });
    expect(n.light.spot).toEqual({ position: [0.3, 0.3], target: [0.6, 0.6], height: 25, reach: 60, beam_deg: 50, beam_edge: 40 });
    expect(n.light.fill).toEqual({ azimuth_deg: 0, elevation_deg: 0, spread: 0, occlusion: 60, radius: 20 });
    expect(portsOf("relight")).toEqual(portsOf("corrector"));
    expect(validateGraph(withNode())).toBeNull();
  });

  it("refuses a field of another kind with the kind's name and accepts its own", () => {
    const s = withNode();
    expect(refusalOfPatch(s, { nodes: { "2": { trim: { temperature: 5 }, grade: { contrast: { kind: "manual", value: 3 } }, light: { type: "spot", spot: { target: [0.2, 0.3] } } } } })).toBeNull();
    expect(refusalOfPatch(s, { nodes: { "2": { soft: { radius: 5 } } } })).toBe("A Relight node has no field called “soft”.");
    expect(refusalOfPatch(s, { nodes: { "2": { kind: "blur" } } })).toBe("Node 2 is a Relight node, not a Blur node.");
    expect(refusalOfPatch(s, { nodes: { "1": { light: {} } } })).toBe("A corrector has no field called “light”.");
  });

  it("adds the node with a patch and merges the light group by group, keeping every type's values", () => {
    let s = applyPatch(defaultSettings(), { nodes: { "2": { kind: "relight", light: { type: "point", point: { position: [0.7, 0.2] } } } } });
    expect(nodeOf(s, 2)).toMatchObject({ kind: "relight", trim: { exposure_ev: 1 }, light: { type: "point", point: { position: [0.7, 0.2], height: 5, reach: 15 } } });
    // A pick is one patch: the position alone, the rest of the group stays.
    s = applyPatch(s, { nodes: { "2": { light: { type: "spot" } } } });
    s = applyPatch(s, { nodes: { "2": { light: { spot: { position: [0.8, 0.2] }, softness: 55 } } } });
    expect(nodeOf(s, 2)).toMatchObject({ light: { type: "spot", softness: 55, point: { position: [0.7, 0.2] }, spot: { position: [0.8, 0.2], target: [0.6, 0.6], reach: 60 } } });
    s = applyPatch(s, { nodes: { "2": { trim: { temperature: 25 } } } });
    expect(nodeOf(s, 2)).toMatchObject({ trim: { exposure_ev: 1, temperature: 25 } });
  });

  it("is held to its ranges as the core holds it", () => {
    const wild = applyPatch(withNode(), {
      nodes: {
        "2": {
          name: "  ",
          trim: { exposure_ev: 9 },
          light: {
            softness: 140,
            directional: { azimuth_deg: -45, elevation_deg: 120 },
            point: { position: [1.5, -0.25], height: 300 },
            spot: { beam_deg: 5, target: [2, 2] },
            fill: { azimuth_deg: 725, radius: -3 },
          },
        },
      },
    });
    expect(nodeOf(clampSettings(wild), 2)).toMatchObject({
      name: "Relight",
      trim: { exposure_ev: 4 },
      light: {
        softness: 100,
        directional: { azimuth_deg: 315, elevation_deg: 90 },
        point: { position: [1, 0], height: 100 },
        spot: { beam_deg: 10, target: [1, 1] },
        fill: { azimuth_deg: 5, radius: 0 },
      },
    });
  });

  it("copies the node whole and counts it toward the 64 nodes", () => {
    const rs = resolveSettings(1, withNode(), MOCK_ESTIMATES);
    const copy = copiedPatch(rs);
    expect(copy.nodes?.["2"]).toMatchObject({ kind: "relight", light: { type: "directional" } });
    const many: DevelopSettings = { nodes: { items: [...defaultSettings().nodes.items, ...Array.from({ length: MAX_NODES }, (_, i) => newRelight(i + 2, [i, 0]))], links: defaultLinks() } };
    expect(validateGraph(many)).toBe(GRAPH_TEXT.tooManyNodes);
  });
});

describe("the Object Removal node (docs/37 section 6, OR-04)", () => {
  const spot = (id: number, x = 0.3): Removal => ({
    id,
    select: { kind: "spot", center: [x, 0.2], radius: 0.004, grow: 0 },
    method: "auto",
    source: { mode: "auto" },
    variant: 0,
    edge: 30,
    enabled: true,
  });
  const object = (id: number): Removal => ({
    id,
    select: { kind: "object", points: [[0.4, 0.5, true]], box: [0.1, 0.1, 0.5, 0.5], grow: 0.2, refine: 0.5 },
    method: "heal",
    source: { mode: "offset", offset: [0, -0.02] },
    variant: 3,
    edge: 30,
    enabled: true,
  });
  const withNode = (removals: Removal[] = []): DevelopSettings => {
    const base = defaultSettings();
    return {
      nodes: {
        items: [...base.nodes.items.slice(0, 2), { ...newRemoval(2, [1, 0]), removals }, ...base.nodes.items.slice(2)],
        links: [picture("input", 1), picture(1, 2), picture(2, "output")],
      },
    };
  };

  it("starts empty with the ports of a corrector, and its name is Object Removal", () => {
    const n = newRemoval(2, [1, 0]);
    expect(n).toMatchObject({ kind: "removal", name: "Object Removal", bypass: false, removals: [] });
    expect(portsOf("removal")).toEqual(portsOf("corrector"));
    expect(validateGraph(withNode())).toBeNull();
  });

  it("refuses a field of another kind with the kind's name and accepts its own", () => {
    const s = withNode([spot(1)]);
    expect(refusalOfPatch(s, { nodes: { "2": { removals: { change: [{ id: 1, edge: 10 }] } } } })).toBeNull();
    expect(refusalOfPatch(s, { nodes: { "2": { strength: 5 } as never } })).toBe("An Object Removal node has no field called “strength”.");
    expect(refusalOfPatch(s, { nodes: { "1": { removals: { set: [] } } } })).toBe("A corrector has no field called “removals”.");
    expect(refusalOfPatch(s, { nodes: { "2": { kind: "blur" } } })).toBe("Node 2 is an Object Removal node, not a Blur node.");
    expect(refusalOfPatch(s, { nodes: { "2": { removals: { remove: [9] } } } })).toBe("The patch names removal 9, which this node does not have.");
  });

  it("applies a list patch in the core's order and gives an id of 0 the next free number", () => {
    let s = applyPatch(defaultSettings(), { nodes: { "2": { kind: "removal", removals: { add: [spot(0)] } } } });
    expect(nodeOf(s, 2)).toMatchObject({ kind: "removal", name: "Object Removal", removals: [{ id: 1 }] });
    s = applyPatch(s, { nodes: { "2": { removals: { add: [spot(0, 0.6), object(0)] } } } });
    expect((nodeOf(s, 2) as { removals: Removal[] }).removals.map((r) => r.id)).toEqual([1, 2, 3]);
    s = applyPatch(s, { nodes: { "2": { removals: { change: [{ id: 2, edge: 80, enabled: false }], remove: [1], order: [3] } } } });
    expect((nodeOf(s, 2) as { removals: Removal[] }).removals.map((r) => [r.id, r.edge, r.enabled])).toEqual([
      [3, 30, true],
      [2, 80, false],
    ]);
  });

  it("is held to its ranges as the core holds it", () => {
    const wild = applyPatch(withNode(), {
      nodes: {
        "2": {
          name: "  ",
          removals: {
            add: [
              { ...spot(1), edge: 400, variant: 140, select: { kind: "spot", center: [1.5, -1], radius: 3, grow: 9 }, source: { mode: "offset", offset: [0.9, -0.9] } },
            ],
          },
        },
      },
    });
    expect(nodeOf(clampSettings(wild), 2)).toMatchObject({
      name: "Object Removal",
      removals: [{ edge: 100, variant: 99, select: { center: [1, 0], radius: 0.1, grow: 1 }, source: { offset: [0.3, -0.3] } }],
    });
  });

  it("copies the node with Object clicks empty and counts it toward the 64 nodes", () => {
    const rs = resolveSettings(1, withNode([object(1), spot(2)]), MOCK_ESTIMATES);
    const copy = copiedPatch(rs);
    const set = copy.nodes?.["2"]?.removals?.set;
    expect(set?.[0]?.select).toMatchObject({ kind: "object", points: [], box: null, grow: 0.2 });
    expect(set?.[1]?.select).toMatchObject({ kind: "spot", center: [0.3, 0.2] });
    const many: DevelopSettings = { nodes: { items: [...defaultSettings().nodes.items, ...Array.from({ length: MAX_NODES }, (_, i) => newRemoval(i + 2, [i, 0]))], links: defaultLinks() } };
    expect(validateGraph(many)).toBe(GRAPH_TEXT.tooManyNodes);
  });

  it("refuses more than 200 removals and a removal id twice, in the core's words", () => {
    expect(validateGraph(withNode(Array.from({ length: 201 }, (_, i) => spot(i + 1))))).toBe("A node can have up to 200 removals.");
    expect(validateGraph(withNode(Array.from({ length: 200 }, (_, i) => spot(i + 1))))).toBeNull();
    expect(validateGraph(withNode([spot(3), spot(3)]))).toBe("Two removals have the id 3.");
  });

  it("undoes a change as one patch that sets the list back", () => {
    const before = withNode([spot(1)]);
    const after = applyPatch(before, { nodes: { "2": { removals: { add: [object(0)] } } } });
    const d = diffGraph(before, after);
    expect(d).not.toBeNull();
    expect(applyPatch(after, d?.before as SettingsPatch)).toEqual(before);
    expect(applyPatch(before, d?.after as SettingsPatch)).toEqual(after);
  });
});
