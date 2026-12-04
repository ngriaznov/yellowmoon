import { ContrastIcon, FilmIcon, SparklesIcon } from "lucide-react";
import type { NodeItem } from "../../api/types";
import { Card } from "../../components";
import { say } from "../../state/gradeCopy";
import { cardStates } from "../../state/graphOps";
import { innerId, innerView } from "../../state/scope";
import type { AgentGradeItem } from "../../state/settingsGraph";

export interface NodesTabProps {
  item: AgentGradeItem;
  /** The container's number on its card: the first part of each chip ("2·4"). */
  number: number;
  /** A name was chosen: goes inside with that inner node (by its inner id) selected. */
  onEnter: (inner: number) => void;
}

/** An inner node as the tab reads it: the name and the agent's note are on every kind. */
type Named = NodeItem & { name: string; note?: string };

/** The masks an inner node has, for its glyphs: an Object mask (the sparkle), any mask (the half-disc). A Film node has the film strip. */
function glyphsOf(node: NodeItem): { object: boolean; mask: boolean; film: boolean } {
  const rows = (node as { masks?: { items?: Array<{ kind: string }> } }).masks?.items ?? [];
  return { object: rows.some((m) => m.kind === "object"), mask: rows.length > 0, film: node.kind === "film" };
}

/**
 * The Nodes tab (`docs/35` §8.3; `design/agent-grade/10`): the inner nodes in plan order, each with its chip ("2·4"), name, the agent's note and its glyphs. A row
 * goes inside with that node selected (`enter(id, inner)`). The quick answer to "what did it make?" without leaving the graph.
 */
export function NodesTab({ item, number, onEnter }: NodesTabProps) {
  const view = innerView(item);
  const rows = [...cardStates(view)]
    .filter(([, state]) => state.number > 0)
    .map(([id, state]) => ({ node: view.nodes.items.find((n) => n.id === id) as Named, number: state.number }))
    .filter((row) => row.node !== undefined);
  return (
    <Card title={say("nodes.title")} tag={<span className="ym-agent__tagline">{say("nodes.hint")}</span>} last>
      {rows.length === 0 ? (
        <p className="ym-agent__empty">{say("nodes.empty")}</p>
      ) : (
        <ul className="ym-agent__nodes" aria-label={say("nodes.title")}>
          {rows.map(({ node, number: n }) => {
            const chip = `${number}·${n}`;
            const glyphs = glyphsOf(node);
            return (
              <li key={String(node.id)}>
                <button type="button" className="ym-agent__node" aria-label={say("nodes.row.aria", { chip, name: node.name })} onClick={() => onEnter(innerId(node.id as number))}>
                  <span className="ym-agent__chip" aria-hidden="true">
                    {chip}
                  </span>
                  <span className="ym-agent__node-text">
                    <span className="ym-agent__node-name" aria-hidden="true">
                      {node.name}
                      {glyphs.film ? <span className="ym-agent__node-kind">{say("nodes.film")}</span> : null}
                    </span>
                    {node.note ? (
                      <span className="ym-agent__node-note" aria-hidden="true">
                        {node.note}
                      </span>
                    ) : null}
                  </span>
                  <span className="ym-agent__node-glyphs" aria-hidden="true">
                    {glyphs.object ? <SparklesIcon /> : null}
                    {glyphs.mask ? <ContrastIcon /> : null}
                    {glyphs.film ? <FilmIcon /> : null}
                  </span>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </Card>
  );
}
