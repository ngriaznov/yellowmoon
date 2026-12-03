import { Button, Card, NodesGlyph } from "../../components";
import { countText } from "../../state/scope";
import type { AgentGradeItem } from "../../state/settingsGraph";

export interface AgentGradeBodyProps {
  node: AgentGradeItem;
  /** *Show nodes*: goes inside with the first inner node selected (`docs/35` §4.2). */
  onShowNodes: () => void;
}

/**
 * What the panel of a Reference Grade holds in this task (`docs/35` §8): the look the agent wrote and **Show nodes**, which goes inside. AG-10
 * puts the Grade, Rounds and Nodes tabs in its place (`NODE_TABS.agent_grade`), with this card's Show nodes at the foot of the Grade tab.
 */
export function AgentGradeBody({ node, onShowNodes }: AgentGradeBodyProps) {
  const summary = node.summary ?? "";
  return (
    <Card title="Nodes">
      <p className="ym-agent__summary" data-summary>
        {summary === "" ? "Nothing has graded this node yet." : summary}
      </p>
      <p className="ym-agent__count">{countText(node)}</p>
      <Button variant="secondary" block icon={<NodesGlyph />} onClick={onShowNodes}>
        Show nodes
      </Button>
    </Card>
  );
}
