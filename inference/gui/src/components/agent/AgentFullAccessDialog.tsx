import { useEffect, useRef } from "react";
import { createPortal } from "react-dom";

import { Icon } from "../Icon";
import { useAgent } from "../../store/agentStore";

const modeLabel = {
  ask: "Ask first",
  auto: "Auto",
  full: "Full access",
} as const;

function folderName(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() || "this workspace";
}

/**
 * Full access is the only Agent approval that removes the command prompt, so
 * it gets a deliberate acknowledgement instead of a one-click toggle.
 */
export function AgentFullAccessDialog() {
  const open = useAgent((state) => state.fullAccessPrompt);
  const autonomy = useAgent((state) => state.autonomy);
  const workspace = useAgent((state) => state.workspace);
  const confirm = useAgent((state) => state.confirmFullAccess);
  const cancel = useAgent((state) => state.cancelFullAccess);
  const dialogRef = useRef<HTMLDivElement>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);
  const returnFocus = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return undefined;
    returnFocus.current = document.activeElement as HTMLElement | null;
    const frame = window.requestAnimationFrame(() => cancelRef.current?.focus());
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        // AgentView closes the Workbench on Escape; the warning owns that
        // key while it is open.
        event.stopPropagation();
        cancel();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = Array.from(
        dialogRef.current?.querySelectorAll<HTMLElement>(
          'button:not(:disabled), [href], input:not(:disabled), [tabindex]:not([tabindex="-1"])',
        ) ?? [],
      );
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (!dialogRef.current?.contains(document.activeElement)) {
        event.preventDefault();
        first.focus();
        return;
      }
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      window.cancelAnimationFrame(frame);
      document.removeEventListener("keydown", onKey);
      const target = returnFocus.current;
      if (target?.isConnected) target.focus();
      else document.querySelector<HTMLElement>("[data-capability='agent-approval-mode']")?.focus();
    };
  }, [open, cancel]);

  if (!open) return null;

  const current = modeLabel[autonomy];
  const folder = workspace?.root ? folderName(workspace.root) : "this workspace";

  return createPortal(
    <div
      className="ag-risk-backdrop"
      onPointerDown={(event) => {
        if (event.target === event.currentTarget) cancel();
      }}
    >
      <div
        ref={dialogRef}
        className="ag-risk-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="ag-risk-title"
        aria-describedby="ag-risk-desc ag-risk-list"
      >
        <div className="ag-risk-head">
          <span className="ag-risk-icon" aria-hidden="true">
            <Icon name="shieldAlert" size={19} />
          </span>
          <span className="ag-risk-kicker">Agent approval</span>
        </div>
        <h2 id="ag-risk-title">Allow Full access?</h2>
        <p id="ag-risk-desc" className="ag-risk-lead">
          Dizel can run commands and edit files in <strong>{folder}</strong> without
          asking first.
        </p>
        <ul id="ag-risk-list" className="ag-risk-list">
          <li>
            <Icon name="code" size={14} />
            <span>Commands run on your machine with your user permissions.</span>
          </li>
          <li>
            <Icon name="file" size={14} />
            <span>Changes inside the workspace can be written automatically.</span>
          </li>
          <li>
            <Icon name="shield" size={14} />
            <span>Deletes still ask. You can switch back to {current} at any time.</span>
          </li>
        </ul>
        <p className="ag-risk-note">
          Only continue if you trust this folder and the work you are asking for.
        </p>
        <div className="ag-risk-actions">
          <button
            ref={cancelRef}
            type="button"
            className="ag-risk-cancel"
            onClick={cancel}
          >
            Cancel, keep {current}
          </button>
          <button type="button" className="ag-risk-confirm" onClick={confirm}>
            I understand, enable Full access
          </button>
        </div>
      </div>
    </div>,
    document.body,
  );
}