/**
 * The Object Removal node's glyph (`docs/37` §5, drawn in `design/object-removal/states.jpg`): a dashed ring, the selection, with a stroke that runs past it.
 * It marks the node on its card's footer and in the Add node menu. Drawn in the current colour and decorative: the text beside it, or the tooltip around it, names it.
 */
export function RemovalGlyph({ size = 13 }: { size?: number }) {
  return (
    <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
      <circle cx="11" cy="11" r="7" strokeDasharray="3 3" />
      <path d="M5 21 21 5" />
    </svg>
  );
}
