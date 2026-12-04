import { useEffect } from "react";
import type { PhotoId } from "../../api/types";
import { Button, Card } from "../../components";
import { useAppState } from "../../state/context";
import { say } from "../../state/gradeCopy";
import { EMPTY_PANEL, panelKey, roundTitle } from "../../state/gradePanel";
import type { AppStore } from "../../state/store";

export interface RoundsTabProps {
  store: AppStore;
  photoId: PhotoId;
  node: number;
}

/**
 * The Rounds tab (`docs/35` §8.2; `design/agent-grade/09`): the session's rounds, newest first. Each has its thumbnail, its title (*Round n*; the structure pass is
 * *Structure*), the agent's sentence, the table summary (amber when it has a flag) and **Use this round**, or an off **In use** on the round the node holds. The
 * history is the core's; it is asked for when the tab opens, and a running grade adds its rounds as they get through. Use this round is one undo step and is not
 * offered while a grade runs.
 */
export function RoundsTab({ store, photoId, node }: RoundsTabProps) {
  const panel = useAppState((s) => s.gradePanels[panelKey(photoId, node)] ?? EMPTY_PANEL);
  const grading = useAppState((s) => s.gradeRuns[photoId]?.[node]?.kind === "grading");
  useEffect(() => {
    void store.refreshGradeRounds(photoId, node);
  }, [store, photoId, node]);
  const rounds = [...panel.rounds].sort((a, b) => b.round - a.round);
  return (
    <Card title={say("rounds.title")} tag={<span className="ym-agent__tagline">{say("rounds.hint")}</span>} last>
      {rounds.length === 0 ? (
        <p className="ym-agent__empty">{say("rounds.empty")}</p>
      ) : (
        <>
          <ol className="ym-agent__rounds" aria-label={say("rounds.title")}>
            {rounds.map((round) => (
              <li key={round.round} className="ym-agent__round-row" data-round={round.round}>
                <img src={round.thumbnail} alt="" draggable={false} />
                <div className="ym-agent__round-text">
                  <h4 className="ym-agent__round-title">{roundTitle(round.round)}</h4>
                  <p className="ym-agent__round-sentence">{round.sentence}</p>
                  <p className="ym-agent__round-summary" data-flags={round.flagged || undefined}>
                    {round.summary}
                  </p>
                  {round.in_use ? (
                    <Button variant="secondary" size="sm" disabled data-testid="round-in-use">
                      {say("rounds.inuse")}
                    </Button>
                  ) : (
                    <Button variant="secondary" size="sm" disabled={grading} onClick={() => void store.useGradeRound(node, round.round)}>
                      {say("rounds.use")}
                    </Button>
                  )}
                </div>
              </li>
            ))}
          </ol>
          <p className="ym-agent__quiet">{say("rounds.note")}</p>
        </>
      )}
    </Card>
  );
}
