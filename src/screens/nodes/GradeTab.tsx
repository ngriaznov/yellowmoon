import { useRef, useState } from "react";
import { ChevronDownIcon, CircleAlertIcon, ImageIcon, ImagesIcon, InfoIcon } from "lucide-react";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/glass/dropdown-menu";
import { Item, ItemContent } from "@/components/glass/item";
import { Spinner } from "@/components/glass/spinner";
import type { PhotoId } from "../../api/types";
import { Button, Card, formats, NodesGlyph, ProgressBar, Slider } from "../../components";
import { PROVIDER_NAMES } from "../../state/autoProviders";
import type { CloudProvider } from "../../state/autoProviders";
import { isCloud } from "../../state/autoProviders";
import { useAppState } from "../../state/context";
import { say } from "../../state/gradeCopy";
import { EMPTY_PANEL, panelKey, roundLine, stageText } from "../../state/gradePanel";
import { heldBy } from "../../state/scope";
import { cardKey } from "../../state/reference";
import { patchOf } from "../../state/settingsGraph";
import type { AgentGradeItem } from "../../state/settingsGraph";
import type { AppStore } from "../../state/store";
import { GradeConsent } from "../dialogs/GradeConsent";

export interface GradeTabProps {
  store: AppStore;
  photoId: PhotoId;
  node: number;
  item: AgentGradeItem;
  /** *Show nodes*: goes inside with the first inner node selected. */
  onShowNodes: () => void;
}

/**
 * The Grade tab of a Reference Grade (`docs/35` §8.1; `design/agent-grade/04` to `08`): two cards. **Reference** holds the picture, its name,
 * Choose reference… (Image file… or Photo in the strip) and Clear. **Grade** holds, before a grade, the primary Grade button and its hint; while one runs,
 * the round, a progress bar, the stage, the agent's last sentence and Cancel (Esc); after, Grade again (its menu holds Start over), the look, how
 * it ended, Strength and Show nodes. The program is Auto's effective one (`docs/22` §10.4): without Claude Code or Antigravity, Grade is off and
 * says why. The first Grade with a program asks the question of §7.5.
 */
export function GradeTab({ store, photoId, node, item, onShowNodes }: GradeTabProps) {
  const panel = useAppState((s) => s.gradePanels[panelKey(photoId, node)] ?? EMPTY_PANEL);
  const run = useAppState((s) => s.gradeRuns[photoId]?.[node]);
  const card = useAppState((s) => s.references[cardKey(photoId, node)]);
  const effective = useAppState((s) => s.auto?.effective);
  const consent = useAppState((s) => s.preferences?.grade_consent);
  const choosing = useAppState((s) => s.choosing !== null && s.choosing.node === node && s.choosing.photo === photoId);
  const [asking, setAsking] = useState<{ provider: CloudProvider; startOver: boolean } | null>(null);
  const wantStrip = useRef(false);

  const provider: CloudProvider | null = effective !== undefined && isCloud(effective) ? effective : null;
  const info = card?.info ?? null;
  const grading = run?.kind === "grading";
  const held = heldBy(item);
  const summary = item.summary ?? "";
  const graded = summary !== "" || held > 0;
  const ready = info !== null && provider !== null;

  /** Grade, Grade again and Start over: asks the §7.5 question first with a program that was never agreed to. */
  const go = (startOver: boolean): void => {
    if (!ready || provider === null || grading) return;
    if (consent?.[provider] !== true) setAsking({ provider, startOver });
    else void store.startGrade(node, provider, startOver);
  };
  const answer = async (agreed: boolean): Promise<void> => {
    const question = asking;
    setAsking(null);
    if (!agreed || question === null) return;
    // Agreeing is recorded first; the grade starts once the core has it.
    if (await store.answerGradeConsent(question.provider, true)) void store.startGrade(node, question.provider, question.startOver);
  };
  const hint = provider === null ? say("grade.hint.provider") : info === null ? say("grade.hint.none") : say("grade.hint.ready");
  const toolName = PROVIDER_NAMES[panel.provider ?? provider ?? "claude"];

  return (
    <>
      <Card title={say("ref.title")}>
        <div className="ym-agent__ref" data-small={grading || undefined}>
          <div className="ym-agent__thumb" data-empty={info ? undefined : ""}>
            {info ? <img src={info.thumbnail} alt="" draggable={false} /> : <ImagesIcon aria-hidden="true" />}
          </div>
          <p className="ym-agent__name" data-testid="reference-name">
            {info ? info.label : say("ref.none")}
          </p>
          <div className="ym-agent__row">
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button variant="header" className="ym-agent__choose" pressed={choosing} disabled={grading} icon={<ImageIcon aria-hidden="true" />} aria-haspopup="menu">
                  {say("ref.choose")}
                  <ChevronDownIcon data-icon="inline-end" aria-hidden="true" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent
                align="start"
                aria-label="Choose reference"
                // The strip chooser starts once the menu has closed and takes the keyboard (`Filmstrip`, mode `choose`).
                onCloseAutoFocus={(event) => {
                  if (!wantStrip.current) return;
                  wantStrip.current = false;
                  event.preventDefault();
                  store.startChoosingReference(node);
                }}
              >
                <DropdownMenuItem onSelect={() => void store.chooseReferenceFile(node)}>{say("ref.menu.file")}</DropdownMenuItem>
                <DropdownMenuItem
                  onSelect={() => {
                    wantStrip.current = true;
                  }}
                >
                  {say("ref.menu.photo")}
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
            <Button variant="header" disabled={grading || info === null} onClick={() => void store.clearReference(node)}>
              {say("ref.clear")}
            </Button>
          </div>
          <div role="status" aria-live="polite" className="ym-agent__notes">
            {card?.error ? (
              <Item variant="muted" size="sm" className="ym-agent__notice" data-testid="reference-error">
                <CircleAlertIcon aria-hidden="true" />
                <ItemContent>{card.error}</ItemContent>
              </Item>
            ) : null}
            {(info?.notes ?? []).map((text) => (
              <Item key={text} variant="muted" size="sm" className="ym-agent__notice" role="note">
                <InfoIcon aria-hidden="true" />
                <ItemContent>{text}</ItemContent>
              </Item>
            ))}
          </div>
        </div>
      </Card>

      <Card title={say("grade.title")} last>
        {grading ? (
          <div className="ym-agent__run" data-testid="grade-running">
            <p className="ym-agent__round">{panel.progress ? roundLine(panel.progress) : run.kind === "grading" && run.stage ? run.stage : say("grade.stage.preparing")}</p>
            <ProgressBar value={panel.progress ? Math.max(5, (panel.progress.round / panel.progress.of) * 100) : 5} label="Grade progress" className="ym-agent__bar" />
            <p className="ym-agent__stage" data-testid="grade-stage">
              <Spinner aria-hidden="true" />
              <span>{panel.progress ? stageText(panel.progress.stage, toolName) : say("grade.stage.preparing")}</span>
            </p>
            {panel.progress?.sentence ? <p className="ym-agent__said">{panel.progress.sentence}</p> : null}
            <p className="sr-only" role="status">
              {run.kind === "grading" ? run.stage : ""}
            </p>
            <Button variant="secondary" block onClick={() => void store.cancelGrade(node)}>
              {say("grade.cancel")}
            </Button>
          </div>
        ) : (
          <div className="ym-agent__after">
            {graded ? (
              <div className="ym-agent__actions">
                <Button variant="secondary" className="ym-agent__again" disabled={!ready} onClick={() => go(false)}>
                  {say("grade.again")}
                </Button>
                <DropdownMenu>
                  <DropdownMenuTrigger asChild>
                    <Button variant="secondary" className="ym-agent__caret" aria-label="More ways to grade" disabled={!ready}>
                      <ChevronDownIcon aria-hidden="true" />
                    </Button>
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align="end" aria-label="Grade again">
                    <DropdownMenuItem onSelect={() => go(true)}>{say("grade.again.menu")}</DropdownMenuItem>
                  </DropdownMenuContent>
                </DropdownMenu>
              </div>
            ) : (
              <Button variant="primary" className="ym-agent__grade" disabled={!ready} onClick={() => go(false)}>
                {say("grade.button")}
              </Button>
            )}
            {!graded || !ready ? <p className="ym-agent__hint">{hint}</p> : null}
            {panel.refusal ? (
              <Item variant="muted" size="sm" className="ym-agent__notice" data-testid="grade-refusal">
                <CircleAlertIcon aria-hidden="true" />
                <ItemContent>{panel.refusal}</ItemContent>
              </Item>
            ) : null}
            {summary !== "" ? (
              <p className="ym-agent__summary" data-summary>
                {summary}
              </p>
            ) : null}
            {panel.outcome ? (
              <p className="ym-agent__end" data-end={panel.outcome.end} role="status">
                {panel.outcome.end === "error" ? <CircleAlertIcon aria-hidden="true" /> : null}
                <span>{panel.outcome.message}</span>
              </p>
            ) : null}
            {graded ? (
              <>
                <Slider
                  label={say("grade.strength")}
                  value={Math.round(item.strength * 100)}
                  min={0}
                  max={100}
                  step={1}
                  defaultValue={100}
                  format={formats.percent}
                  onChange={(value, final) => void store.update(patchOf(node, { strength: value / 100 } as never), final, photoId)}
                />
                {held > 0 ? (
                  <Button variant="secondary" block icon={<NodesGlyph />} onClick={onShowNodes}>
                    {say("grade.show")}
                  </Button>
                ) : null}
              </>
            ) : null}
          </div>
        )}
        {panel.notice ? (
          <Item variant="muted" size="sm" className="ym-agent__notice" role="note" data-testid="grade-model-notice">
            <InfoIcon aria-hidden="true" />
            <ItemContent>{panel.notice}</ItemContent>
          </Item>
        ) : null}
      </Card>
      {asking ? <GradeConsent provider={asking.provider} onAnswer={(agreed) => void answer(agreed)} /> : null}
    </>
  );
}
