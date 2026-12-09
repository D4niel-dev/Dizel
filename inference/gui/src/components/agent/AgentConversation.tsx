import { useRef, useState } from "react";

import { ChatView } from "../ChatView";
import { Icon } from "../Icon";
import { AgentBrief } from "./AgentBrief";
import { formatDuration, STATUS_LABEL, statusTone } from "./agentMeta";
import { useChat } from "../../store/chatStore";
import type { AgentTask } from "../../types";

/**
 * The Agent conversation is the Chat surface with one substitution: the
 * composer is the Agent composer, so a follow-up stays a task instruction
 * instead of becoming a plain Chat turn.
 */
export function AgentConversation({
  task,
  live,
  goal,
  setGoal,
  onFollowUp,
  onShowTask,
  onStop,
}: {
  task: AgentTask;
  live: boolean;
  goal: string;
  setGoal: (value: string) => void;
  onFollowUp: (text: string) => void;
  onShowTask: () => void;
  onStop: () => Promise<void>;
}) {
  const messages = useChat((state) => state.messages);
  const sessionId = useChat((state) => state.sessionId);
  const composerRef = useRef<HTMLDivElement>(null);
  const [stopping, setStopping] = useState(false);
  // A task that was opened from the rail has its own saved session. Until that
  // session is in the shared transcript, do not let Chat's messages stand in
  // for the task's. A task whose first stream has not yet reported a session
  // is identified by the prompt it launched with.
  const transcriptReady = !task.session_id || sessionId === task.session_id;
  const goalText = task.goal.trim();
  const ownsMessages =
    Boolean(task.session_id) ||
    (goalText.length > 0 &&
      messages.some(
        (message) =>
          message.role === "user" &&
          (message.display?.text ?? "").trim() === goalText,
      ));
  const doneSteps = task.plan.filter((step) => step.status === "done").length;
  // The run strip answers "what is it doing right now". A plan step turns
  // active as the child reaches it, so this line is the same source the Run
  // details view reads — no second progress channel to keep in sync.
  const activeStep = task.plan.find((step) => step.status === "active");
  const failedStep = task.plan.find((step) => step.status === "failed");
  const nextStep = task.plan.find((step) => step.status === "pending");
  const meta = [
    task.plan.length > 0 ? `${doneSteps}/${task.plan.length} steps` : "",
    task.elapsed_ms ? formatDuration(task.elapsed_ms) : "",
  ]
    .filter(Boolean)
    .join(" · ");

  const stop = async () => {
    if (stopping) return;
    setStopping(true);
    try {
      await onStop();
    } finally {
      setStopping(false);
    }
  };

  return (
    <div className="ag-conv">
      <div className="ag-conv-bar">
        <span className={"ag-status is-" + statusTone(task.status)}>
          <span className="ag-status-dot" />
          {STATUS_LABEL[task.status]}
        </span>
        {meta && <span className="ag-conv-meta">{meta}</span>}
        <span className="ag-conv-spacer" />
        <button type="button" className="ag-conv-link" onClick={onShowTask}>
          <Icon name="listChecks" size={13} />
          Run details
        </button>
        {live && (
          <button type="button" className="ag-stop" disabled={stopping} onClick={() => void stop()}>
            <Icon name="stop" size={12} />
            {stopping ? "Stopping…" : "Stop"}
          </button>
        )}
      </div>

      {(live || failedStep || activeStep) && (
        <div className="ag-run-strip" aria-live="polite">
          {doneSteps > 0 && (
            <span className="ag-run-chip is-done">
              <Icon name="check" size={10} />
              {doneSteps} done
            </span>
          )}
          {failedStep ? (
            <span className="ag-run-now is-failed">
              <Icon name="close" size={11} />
              {failedStep.text}
            </span>
          ) : activeStep ? (
            <span className="ag-run-now">
              <span className="ag-spinner" />
              {activeStep.text}
            </span>
          ) : live ? (
            <span className="ag-run-now">
              <span className="ag-spinner" />
              {task.plan.length === 0
                ? "Reading the workspace and drafting the plan…"
                : "Picking up the next step…"}
            </span>
          ) : null}
          {nextStep && !failedStep && (
            <span className="ag-run-next">Next · {nextStep.text}</span>
          )}
        </div>
      )}

      {task.error && (
        <div className="ag-conv-notice" role="alert">
          <Icon name="alert" size={14} />
          <span>{task.error}</span>
        </div>
      )}

      {transcriptReady && ownsMessages && messages.length > 0 ? (
        <ChatView composerHostRef={composerRef} />
      ) : (
        <div className="ag-conv-wait" role="status">
          {live || !transcriptReady ? (
            <span className="ag-spinner" />
          ) : (
            <Icon name="chat" size={16} />
          )}
          {!transcriptReady
            ? "Opening this task's conversation…"
            : live
              ? "Dizel is starting the conversation…"
              : "No conversation was recorded for this run."}
        </div>
      )}

      <AgentBrief
        variant="followup"
        lockWorkspace
        goal={goal}
        setGoal={setGoal}
        onStart={onFollowUp}
        loading={live || stopping || !transcriptReady}
      />
    </div>
  );
}
