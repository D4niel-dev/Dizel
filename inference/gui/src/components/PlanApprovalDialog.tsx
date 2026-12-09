import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { useChat } from "../store/chatStore";
import type { PlanApproval } from "../types";
import { Icon } from "./Icon";

export interface PlanApprovalPanelProps {
  onEscapeReady: (handler: () => void) => void;
}

export function PlanApprovalDialog({ onEscapeReady }: PlanApprovalPanelProps) {
  const plan = useChat((s) => s.planApproval);
  const resolve = useChat((s) => s.resolvePlan);
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  const lastPlan = useRef<PlanApproval | null>(null);
  if (plan) lastPlan.current = plan;
  const shownPlan = plan ?? lastPlan.current;

  const decide = async (approved: boolean) => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    try {
      await resolve(approved);
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  };

  useEffect(() => {
    if (!plan) return;
    busyRef.current = false;
    setBusy(false);
  }, [plan]);

  useLayoutEffect(() => {
    onEscapeReady(() => {
      if (!busyRef.current) void decide(false);
    });
    return () => onEscapeReady(() => undefined);
  }, [onEscapeReady, decide]);

  if (!shownPlan) return null;

  return (
    <>
      <div className="modal-head plan-approval-head">
        <span className="plan-approval-title">
          <Icon name="listChecks" size={16} />
          <h2>Plan approval</h2>
        </span>
        {shownPlan.synthetic && <span className="tool-approval-fixture">debug fixture</span>}
        <span className="tool-approval-kind">{shownPlan.steps.length} steps</span>
      </div>
      <div className="plan-approval-body">
        {shownPlan.task && (
          <div className="plan-approval-task">
            <span className="plan-approval-task-label">Task</span>
            <p>{shownPlan.task}</p>
          </div>
        )}
        <ol className="plan-approval-steps">
          {shownPlan.steps.map((step, index) => (
            <li key={`${index}-${step}`}>{step}</li>
          ))}
        </ol>
        <p className="plan-approval-warning">
          <Icon name="alert" size={13} />
          <span>The model runs these steps with its tools. Every write still needs your approval.</span>
        </p>
      </div>
      <div className="tool-approval-actions plan-approval-actions">
        <span className="plan-approval-hint">Esc to discard</span>
        <button
          className="btn ghost"
          disabled={busy}
          onClick={() => void decide(false)}
          autoFocus
        >
          Discard
        </button>
        <button className="btn primary" disabled={busy} onClick={() => void decide(true)}>
          Execute plan
        </button>
      </div>
    </>
  );
}
