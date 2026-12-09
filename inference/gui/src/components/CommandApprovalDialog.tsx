import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { useChat } from "../store/chatStore";
import type { CommandApproval } from "../types";
import { Icon } from "./Icon";

export interface CommandApprovalPanelProps {
  onEscapeReady: (handler: () => void) => void;
}

export function CommandApprovalDialog({ onEscapeReady }: CommandApprovalPanelProps) {
  const approval = useChat((s) => s.commandApproval);
  const resolve = useChat((s) => s.resolveCommand);
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  const lastApproval = useRef<CommandApproval | null>(null);
  if (approval) lastApproval.current = approval;
  const shown = approval ?? lastApproval.current;

  const decide = async (decision: string) => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    try {
      await resolve(decision);
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  };

  useEffect(() => {
    if (!approval) return;
    busyRef.current = false;
    setBusy(false);
  }, [approval]);

  useLayoutEffect(() => {
    onEscapeReady(() => {
      if (!busyRef.current) void decide("deny");
    });
    return () => onEscapeReady(() => undefined);
  }, [onEscapeReady, decide]);

  if (!shown) return null;
  const isPreview = shown.source === "preview";

  return (
    <>
      <div className="modal-head tool-approval-head">
        <h2>{isPreview ? "Start live preview" : "Run command"}</h2>
        <span className="tool-approval-kind">{shown.shell}</span>
      </div>
      <div className="tool-approval-body command-approval-body">
        <div className="tool-approval-path">
          <Icon name="folder" size={13} />
          <code>{shown.cwd === "." ? "Workspace root" : shown.cwd}</code>
        </div>
        <pre className="command-approval-code" aria-label="Command to run">
          {shown.command}
        </pre>
        <div className="command-approval-meta">
          <span>
            {shown.subagentTitle
              ? `Sub-agent · ${shown.subagentTitle}`
              : isPreview
                ? "Live preview process"
                : shown.source === "agent"
                  ? "Agent terminal"
                  : "Agent terminal · shared session"}
          </span>
          <span>{isPreview ? `Waits ${shown.timeout}s for a local URL` : `Times out after ${shown.timeout}s`}</span>
          <span>User permissions</span>
        </div>
        <p className="tool-approval-warning">
          {isPreview
            ? "This starts a local preview server that stays running until you stop it. It uses your user permissions; the workspace sets the starting folder, not a sandbox."
            : "This runs on your machine with your user permissions in the shared Agent terminal. Review it; the workspace sets the starting folder, not a sandbox."}
        </p>
        <p className="tool-approval-trust-hint">
          {isPreview
            ? "Full access on this Agent run skips preview prompts for the rest of that run."
            : "Commands ask by default. Full access on this Agent run skips the prompt for the rest of that run."}
        </p>
      </div>
      <div className="tool-approval-actions">
        <button className="btn ghost" type="button" disabled={busy} onClick={() => void decide("deny")} autoFocus>
          Reject
        </button>
        <button className="btn primary" type="button" disabled={busy} onClick={() => void decide("allow_once")}>
          {isPreview ? "Start preview" : "Run once"}
        </button>
      </div>
    </>
  );
}
