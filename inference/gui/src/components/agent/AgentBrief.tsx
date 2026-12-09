import { useState } from "react";

import { AgentGit } from "./AgentGit";
import { Composer } from "../Composer";
import { Icon } from "../Icon";
import { Picker } from "../Picker";
import { useAgent } from "../../store/agentStore";
import { useChat } from "../../store/chatStore";
import { fileName } from "./agentMeta";
import type { IconName } from "../Icon";

/** One launch-pad prompt is chosen per app load, not per render. */
const WORK_HEADLINES = [
  "What can I help with?",
  "What's on your mind?",
  "What are you working on?",
  "What should we work on?",
  "What are we building today?",
  "Where should we start?",
  "What needs doing?",
  "What's the job?",
  "What are we shipping?",
  "What should we tackle next?",
  "What's on the workbench?",
  "What can we make happen?",
  "What's the next move?",
  "What are we fixing?",
  "What should this become?",
  "What are we figuring out?",
  "What's the part that's stuck?",
  "What are we improving?",
];

const HEADLINE_KEY = "dizel.agent.headline";

function pickWorkHeadline(): string {
  let previous: string | null = null;
  try {
    previous = sessionStorage.getItem(HEADLINE_KEY);
  } catch {
    // Storage can be unavailable in restricted windows; random still works.
  }
  let index = Math.floor(Math.random() * WORK_HEADLINES.length);
  // A refresh should feel different, so reroll the rare immediate repeat.
  if (WORK_HEADLINES.length > 1 && WORK_HEADLINES[index] === previous) {
    index =
      (index + 1 + Math.floor(Math.random() * (WORK_HEADLINES.length - 1))) %
      WORK_HEADLINES.length;
  }
  const headline = WORK_HEADLINES[index];
  try {
    sessionStorage.setItem(HEADLINE_KEY, headline);
  } catch {
    // Ignore storage failures; the picked headline is still usable.
  }
  return headline;
}

const WORK_HEADLINE = pickWorkHeadline();

const APPROVAL_MODES: Array<{
  value: "ask" | "auto" | "full";
  label: string;
  icon: IconName;
  detail: string;
}> = [
  {
    value: "ask",
    label: "Ask first",
    icon: "hand",
    detail: "Ask before commands and file changes.",
  },
  {
    value: "auto",
    label: "Auto",
    icon: "shield",
    detail: "Approve routine edits. Deletes and commands still ask.",
  },
  {
    value: "full",
    label: "Full access",
    icon: "shieldAlert",
    detail: "Allow commands and edits without prompts. Deletes still ask.",
  },
];

/**
 * The Agent composer. It deliberately borrows the chat composer instead of
 * inventing a second input: one familiar place to type, one small tray for the
 * folder, files, and plugins that make this a task. The follow-up variant
 * docks the same control under an active task's transcript.
 */
export function AgentBrief({
  goal,
  setGoal,
  onStart,
  loading,
  variant = "brief",
  lockWorkspace = false,
}: {
  goal: string;
  setGoal: (value: string) => void;
  onStart: (text: string) => void;
  loading: boolean;
  /** The same composer, docked under an active task's conversation. */
  variant?: "brief" | "followup";
  /** A task's folder is fixed; the follow-up composer only reports it. */
  lockWorkspace?: boolean;
}) {
  const followup = variant === "followup";
  const workspace = useAgent((state) => state.workspace);
  const autonomy = useAgent((state) => state.autonomy);
  const enterToSend = useChat((state) => state.prefs.enterToSend);
  const requestAutonomy = useAgent((state) => state.requestAutonomy);
  const chooseWorkspace = useAgent((state) => state.chooseWorkspace);
  const addFiles = useChat((state) => state.addFiles);
  const openPlugins = useChat((state) => state.openPlugins);
  const [approvalOpen, setApprovalOpen] = useState(false);
  const currentApproval =
    APPROVAL_MODES.find((mode) => mode.value === autonomy) ?? APPROVAL_MODES[0];

  return (
    <div className={"ag-work" + (followup ? " is-followup" : "")}>
      {!followup && (
        <header className="ag-work-head">
          <h1>{WORK_HEADLINE}</h1>
        </header>
      )}

      <div className="ag-work-composer">
        <Composer
          // The launch pad has room below it; a follow-up sits at the bottom of
          // the stage, so its drawer has to open upward or it is cut off.
          emptyState={!followup}
          draft={goal}
          onDraftChange={setGoal}
          onSubmit={onStart}
          placeholderText={
            followup
              ? "Ask for a change, or push this task further…"
              : "Ask anything, or tell Dizel what to do…"
          }
          allowCommands
          commandScope="skills"
          allowEmptySubmit={false}
          modelOnRight
          submitDisabled={loading}
          leadingControls={
            <div className="ag-approval-picker">
              <Picker
                open={approvalOpen}
                onOpenChange={setApprovalOpen}
                placement="up"
                triggerClassName={
                  "ag-approval-trigger" +
                  (autonomy === "full"
                    ? " is-full"
                    : autonomy === "auto"
                      ? " is-auto"
                      : "")
                }
                triggerTitle={"Approval mode: " + currentApproval.label}
                triggerDataCapability="agent-approval-mode"
                label={
                  <>
                    <Icon name={currentApproval.icon} size={15} />
                    <span>{currentApproval.label}</span>
                    <Icon name="chevronDown" size={11} className="ag-approval-caret" />
                  </>
                }
              >
                <div className="ag-approval-title" role="presentation">
                  How should actions be approved?
                </div>
                {APPROVAL_MODES.map((mode) => {
                  const selected = autonomy === mode.value;
                  return (
                    <button
                      key={mode.value}
                      type="button"
                      role="menuitemradio"
                      aria-checked={selected}
                      className={
                        "popover-item ag-approval-option" +
                        (selected ? " is-selected" : "") +
                        (mode.value === "full" ? " is-full" : "")
                      }
                      onClick={() => {
                        requestAutonomy(mode.value);
                        setApprovalOpen(false);
                      }}
                    >
                      <span className="ag-approval-option-icon" aria-hidden="true">
                        <Icon name={mode.icon} size={15} />
                      </span>
                      <span className="ag-approval-option-copy">
                        <strong>{mode.label}</strong>
                        <small>{mode.detail}</small>
                      </span>
                      {selected && (
                        <Icon
                          name="check"
                          size={13}
                          className="ag-approval-check"
                        />
                      )}
                    </button>
                  );
                })}
              </Picker>
            </div>
          }
          showHint={false}
        />

        <div className="ag-work-tray" aria-label="Agent tools">
          {lockWorkspace ? (
            <span
              className="ag-tray-btn is-static"
              title={workspace?.root ?? "The task's workspace"}
            >
              <Icon name="folder" size={14} />
              <span>Project</span>
              {workspace?.root && (
                <span className="ag-tray-current">{fileName(workspace.root)}</span>
              )}
            </span>
          ) : (
            <button
              type="button"
              className="ag-tray-btn"
              onClick={chooseWorkspace}
              title={workspace?.root ?? "Choose a folder for this task"}
            >
              <Icon name="folder" size={14} />
              <span>Choose project</span>
              {workspace?.root && (
                <span className="ag-tray-current">{fileName(workspace.root)}</span>
              )}
            </button>
          )}
          <span className="ag-tray-rule" aria-hidden="true" />
          <button
            type="button"
            className="ag-tray-btn"
            onClick={() => void addFiles()}
            title="Attach files to this task"
          >
            <Icon name="file" size={14} />
            <span>Files</span>
          </button>
          <span className="ag-tray-rule" aria-hidden="true" />
          <button
            type="button"
            className="ag-tray-btn"
            onClick={() => openPlugins()}
            title="Manage plugins and MCP tools"
          >
            <Icon name="plug" size={14} />
            <span>Plugins</span>
          </button>
          <span className="ag-tray-spacer" aria-hidden="true" />
          <AgentGit root={workspace?.root ?? ""} />
        </div>
      </div>

      {followup && (
        <p className="composer-hint ag-work-hint">
          <span>{enterToSend ? "Enter to send" : "Ctrl+Enter to send"}</span>
          <i />
          <span>{enterToSend ? "Shift+Enter for new line" : "Enter for new line"}</span>
          <i />
          <span>
            {goal.trimStart().startsWith("/")
              ? "/skills lists prompt skills"
              : "Dizel can make mistakes. Please verify important information."}
          </span>
        </p>
      )}
    </div>
  );
}
