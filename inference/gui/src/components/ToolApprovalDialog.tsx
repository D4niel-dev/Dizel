import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { useChat } from "../store/chatStore";
import type { ToolApproval } from "../types";
import { Icon } from "./Icon";

function lineClass(line: string): string {
  if (line.startsWith("+++") || line.startsWith("---")) return "is-meta";
  if (line.startsWith("@@")) return "is-hunk";
  if (line.startsWith("+")) return "is-add";
  if (line.startsWith("-")) return "is-del";
  return "";
}

export interface ToolApprovalPanelProps {
  onEscapeReady: (handler: () => void) => void;
}

export function ToolApprovalDialog({ onEscapeReady }: ToolApprovalPanelProps) {
  const approval = useChat((s) => s.approval);
  const resolve = useChat((s) => s.resolveApproval);
  const [busy, setBusy] = useState(false);
  const [confirming, setConfirming] = useState<null | "session" | "persistent">(null);
  const busyRef = useRef(false);
  const lastApproval = useRef<ToolApproval | null>(null);
  if (approval) lastApproval.current = approval;
  const shownApproval = approval ?? lastApproval.current;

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
    setConfirming(null);
  }, [approval]);

  useLayoutEffect(() => {
    onEscapeReady(() => {
      if (busyRef.current) return;
      if (confirming) {
        setConfirming(null);
        return;
      }
      void decide("deny");
    });
    return () => onEscapeReady(() => undefined);
  }, [onEscapeReady, confirming, decide]);

  if (!shownApproval) return null;

  const action = {
    create: "Create file",
    overwrite: "Overwrite file",
    edit: "Edit file",
    delete: "Delete file",
  }[shownApproval.action] ?? "Write file";
  const isDelete = shownApproval.action === "delete";
  const warning = isDelete
    ? "This moves the file to the recycle bin. Every deletion needs your explicit approval — it can never be auto-approved."
    : "This changes the file on disk. Review the diff before approving.";

  return (
    <>
      <div className="modal-head tool-approval-head">
        <h2>{action}</h2>
        {shownApproval.synthetic && <span className="tool-approval-fixture">debug fixture</span>}
        <span className="tool-approval-kind">{shownApproval.tool}</span>
      </div>
      <div className="tool-approval-body">
        <div className="tool-approval-path">
          <Icon name="file" size={13} />
          <code>{shownApproval.path}</code>
        </div>
        <div className="tool-approval-stats">
          <span className="is-add">+{shownApproval.additions}</span>
          <span className="is-del">−{shownApproval.deletions}</span>
        </div>
        <pre className="tool-approval-diff" aria-label="Proposed file diff">
          {shownApproval.diff.split("\n").map((line, index) => (
            <span className={lineClass(line)} key={`${index}-${line}`}>
              {line || " "}
              {"\n"}
            </span>
          ))}
        </pre>
        <p className="tool-approval-warning">{warning}</p>
        {!isDelete && (
          <p className="tool-approval-trust-hint">
            Standing permissions stay on until you revoke them in Settings → Chat →
            File writes.
          </p>
        )}
      </div>
      <div className="tool-approval-actions">
        {confirming ? (
          <>
            <div
              className={`tool-approval-confirm${confirming === "persistent" ? " is-danger" : ""}`}
              role="alert"
            >
              {confirming === "persistent" ? (
                <>
                  <strong>Stop asking before every write?</strong> Writes in{" "}
                  <b>every project</b> will be applied without asking — until you revoke
                  it in Settings → Chat → File writes.
                </>
              ) : (
                <>
                  <strong>Skip the prompt for this chat?</strong> Every write in this
                  chat will apply without asking, until you close it.
                </>
              )}
            </div>
            <button
              className="btn ghost"
              disabled={busy}
              onClick={() => setConfirming(null)}
              autoFocus
            >
              Cancel
            </button>
            <button
              className={confirming === "persistent" ? "btn danger" : "btn primary"}
              disabled={busy}
              onClick={() =>
                void decide(
                  confirming === "persistent" ? "always_persistent" : "always_session",
                )
              }
            >
              {confirming === "persistent" ? "Enable anyway" : "Allow for session"}
            </button>
          </>
        ) : (
          <>
            <button className="btn ghost" disabled={busy} onClick={() => void decide("deny")} autoFocus>
              Reject
            </button>
            {isDelete ? (
              <button className="btn primary" disabled={busy} onClick={() => void decide("allow_once")}>
                Approve
              </button>
            ) : (
              <>
                <button className="btn primary" disabled={busy} onClick={() => void decide("allow_once")}>
                  Allow once
                </button>
                <div className="tool-approval-standing">
                  <span className="tool-approval-standing-label">Standing decisions</span>
                  <button
                    className="btn ghost"
                    disabled={busy}
                    onClick={() => setConfirming("session")}
                  >
                    Always this session
                  </button>
                  <button
                    className="btn ghost is-warning"
                    disabled={busy}
                    onClick={() => setConfirming("persistent")}
                  >
                    Always allow
                  </button>
                </div>
              </>
            )}
          </>
        )}
      </div>
    </>
  );
}
