import { Button } from "../../components";
import type { CloudProvider } from "../../state/autoProviders";
import { PROVIDER_NAMES } from "../../state/autoProviders";
import { say } from "../../state/gradeCopy";
import { Dialog } from "./Dialog";

export interface GradeConsentProps {
  provider: CloudProvider;
  /** `true` for the primary button; `false` for Cancel, Esc and a click outside. */
  onAnswer: (agreed: boolean) => void;
}

/**
 * "Grade with Claude Code?" (`docs/35` §7.5): the one-time question before the first Grade with a program, with the sentences of the spec word for word. It is
 * the Auto consent's twin (`AutoConsent`) and asks again for the other program. The focus starts on Cancel: sending pictures away takes a deliberate move.
 */
export function GradeConsent({ provider, onAnswer }: GradeConsentProps) {
  const tool = PROVIDER_NAMES[provider];
  return (
    <Dialog
      title={say("consent.title", { tool })}
      width={540}
      onClose={() => onAnswer(false)}
      footer={
        <>
          <Button variant="secondary" data-autofocus="" onClick={() => onAnswer(false)}>
            {say("consent.cancel")}
          </Button>
          <Button onClick={() => onAnswer(true)}>{say("consent.agree", { tool })}</Button>
        </>
      }
    >
      <p className="ym-dialog__text">{say(provider === "claude" ? "consent.body.claude" : "consent.body.agy")}</p>
    </Dialog>
  );
}
