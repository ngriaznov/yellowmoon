import { ChevronRightIcon } from "lucide-react";
import { Button } from "../../components";

export interface BreadcrumbProps {
  /** The name of the Reference Grade the graph is inside. */
  name: string;
  /** *Graph*: leaves the container; the container is selected again (`docs/35` §4.4). */
  onLeave: () => void;
}

/**
 * The path of the node view while it is inside a Reference Grade (`docs/35` §4.2): *Graph › Reference Grade*, in the graph's toolbar after
 * Delete and before the photo switcher, so Add node, Bypass and Delete stay where they are when going in. A `nav` named "Graph path", each
 * part a button; the current one is the name, bold, and goes nowhere (`aria-current`). It is drawn only inside.
 */
export function Breadcrumb({ name, onLeave }: BreadcrumbProps) {
  return (
    <nav aria-label="Graph path" className="ym-crumbs">
      <Button variant="quiet" size="sm" className="ym-crumbs__part" title="Back to the photo's graph (Esc)" onClick={onLeave}>
        Graph
      </Button>
      <ChevronRightIcon className="ym-crumbs__sep" aria-hidden="true" />
      <Button variant="quiet" size="sm" className="ym-crumbs__part" aria-current="location" data-current="">
        {name}
      </Button>
    </nav>
  );
}
