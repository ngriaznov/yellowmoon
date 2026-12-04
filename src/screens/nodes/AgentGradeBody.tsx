import type { PhotoId } from "../../api/types";
import type { TabId } from "../../components";
import type { AgentGradeItem } from "../../state/settingsGraph";
import type { AppStore } from "../../state/store";
import { GradeTab } from "./GradeTab";
import { NodesTab } from "./NodesTab";
import { RoundsTab } from "./RoundsTab";

export interface AgentGradeBodyProps {
  store: AppStore;
  photoId: PhotoId;
  node: number;
  item: AgentGradeItem;
  /** The tab on show: `grade`, `rounds` or `nodes` (`NODE_TABS.agent_grade`). */
  tab: TabId;
  /** The container's number on its card, for the chips of the Nodes tab. */
  number: number;
  /** *Show nodes* and a name of the Nodes tab: goes inside (`enter(id, inner?)`), with that inner node selected when one is named. */
  onEnter: (id: number, inner?: number) => void;
}

/** What the panel of a Reference Grade holds under its tabs (`docs/35` §8): the Grade, Rounds or Nodes tab. */
export function AgentGradeBody({ store, photoId, node, item, tab, number, onEnter }: AgentGradeBodyProps) {
  if (tab === "rounds") return <RoundsTab store={store} photoId={photoId} node={node} />;
  if (tab === "nodes") return <NodesTab item={item} number={number} onEnter={(inner) => onEnter(node, inner)} />;
  return <GradeTab store={store} photoId={photoId} node={node} item={item} onShowNodes={() => onEnter(node)} />;
}
