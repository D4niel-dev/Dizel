import { useEffect, useState } from "react";

import { Icon } from "../Icon";
import type { AgentTask } from "../../types";
import { Markdown } from "../MessageBubble";
import {
  activityTone,
  formatDuration,
  shortPath,
  STATUS_LABEL,
  statusTone,
  timeAgo,
  toolMeta,
} from "./agentMeta";

export function AgentRun({
  task,
  workspace,
  model,
  live,
  onStop,
  onFollowUp,
  onOpenChat,
}: {
  task: AgentTask;
  workspace: string;
  model: string;
  live: boolean;
  onStop: () => Promise<void>;
  onFollowUp: (text: string) => Promise<void>;
  onOpenChat: () => void;
}) {
  const [now, setNow] = useState(Date.now());
  const [followUp, setFollowUp] = useState("");
  const [sending, setSending] = useState(false);
  const [stopping, setStopping] = useState(false);

  useEffect(() => {
    if (!live) return undefined;
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [live]);

  const elapsed =
    task.status === "running" || task.status === "waiting" || task.status === "queued"
      ? Math.max(0, now - new Date(task.created).getTime())
      : task.elapsed_ms || 0;
  const doneSteps = task.plan.filter((step) => step.status === "done").length;
  const activity = task.activity.filter((row) => row.name !== "plan");
  const tone = statusTone(task.status);

  const submitFollowUp = async () => {
    const text = followUp.trim();
    if (!text || sending || live) return;
    setSending(true);
    try {
      await onFollowUp(text);
      setFollowUp("");
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="ag-run">
      <header className="ag-run-head">
        <div className="ag-run-heading">
          <div className="ag-overline">
            Task
            <span className="ag-dot-sep">·</span>
            {timeAgo(task.created)}
          </div>
          <h1 className="ag-run-title">{task.title}</h1>
        </div>
        <div className="ag-run-actions">
          <span className={"ag-status is-" + tone}>
            <span className="ag-status-dot" />
            {STATUS_LABEL[task.status]}
          </span>
          <button type="button" className="ag-icon-btn" onClick={onOpenChat} title="Open this task's chat">
            <Icon name="chat" size={15} />
            <span>Chat</span>
          </button>
          {live && (
            <button
              type="button"
              className="ag-stop"
              disabled={stopping}
              onClick={async () => {
                setStopping(true);
                try {
                  await onStop();
                } finally {
                  setStopping(false);
                }
              }}
            >
              <Icon name="stop" size={12} />
              {stopping ? "Stopping…" : "Stop"}
            </button>
          )}
        </div>
      </header>

      <p className="ag-goal">{task.goal}</p>

      <div className="ag-run-meta">
        <span>
          <Icon name="folder" size={13} />
          {workspace || "Current project"}
        </span>
        <span>
          <Icon name="sparkles" size={13} />
          {model}
        </span>
        <span className="ag-mono">{formatDuration(elapsed)}</span>
      </div>

      {task.status === "waiting" && (
        <div className="ag-wait" role="status">
          <span className="ag-wait-dot" />
          <div>
            <strong>Dizel needs your call.</strong>
            <span>
              Approve the plan or the pending file change in the dialog. The run continues
              as soon as you decide.
            </span>
          </div>
        </div>
      )}

      {task.status === "paused" && (
        <div className="ag-wait is-muted" role="status">
          <Icon name="refresh" size={15} />
          <div>
            <strong>This run was interrupted.</strong>
            <span>Send a follow-up below to pick the task back up in the same workspace.</span>
          </div>
        </div>
      )}

      <section className="ag-plan" aria-label="Plan">
        <div className="ag-section-head">
          <span>Plan</span>
          {task.plan.length > 0 && (
            <span className="ag-section-count">
              {doneSteps}/{task.plan.length}
            </span>
          )}
        </div>
        {task.plan.length > 0 ? (
          <ol className="ag-plan-list">
            {task.plan.map((step, index) => (
              <li key={index} className={"ag-step is-" + step.status}>
                <span className="ag-step-node" aria-hidden="true">
                  {step.status === "done" ? (
                    <Icon name="check" size={10} />
                  ) : step.status === "failed" ? (
                    <Icon name="close" size={10} />
                  ) : (
                    index + 1
                  )}
                </span>
                <span className="ag-step-text">{step.text}</span>
              </li>
            ))}
          </ol>
        ) : live ? (
          <div className="ag-plan-pending">
            <span className="ag-spinner" />
            Dizel is reading the workspace and drafting the plan…
          </div>
        ) : (
          <p className="ag-plan-empty">No plan was recorded for this run.</p>
        )}
      </section>

      <section className="ag-activity" aria-label="Activity">
        <div className="ag-section-head">
          <span>Activity</span>
          {activity.length > 0 && (
            <span className="ag-section-count">{activity.length} steps</span>
          )}
        </div>
        {activity.length > 0 ? (
          <div className="ag-act-list">
            {activity.map((row, index) => {
              const meta = toolMeta(row.name);
              const rowTone = activityTone(row.status);
              const detail = row.path || row.detail || "";
              return (
                <div key={String(row.id ?? index)} className={"ag-act is-" + rowTone}>
                  <span className="ag-act-icon">
                    <Icon name={meta.icon} size={14} />
                  </span>
                  <div className="ag-act-body">
                    <div className="ag-act-line">
                      <strong>{meta.verb}</strong>
                      <span className="ag-act-name">{row.name?.replace(/_/g, " ")}</span>
                      {row.additions || row.deletions ? (
                        <span className="ag-diff">
                          {row.additions ? <em className="is-add">+{row.additions}</em> : null}
                          {row.deletions ? <em className="is-del">-{row.deletions}</em> : null}
                        </span>
                      ) : null}
                    </div>
                    {detail && (
                      <div className="ag-act-detail" title={detail}>
                        {shortPath(detail, workspace)}
                      </div>
                    )}
                  </div>
                  <span className={"ag-act-state is-" + rowTone}>
                    {row.status === "running" ? (
                      <span className="ag-spinner is-small" />
                    ) : row.status === "failed" ? (
                      "failed"
                    ) : (
                      "done"
                    )}
                  </span>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="ag-empty-row">
            <span className={live ? "ag-spinner" : "ag-empty-dot"} />
            {live ? "Waiting for the first tool call…" : "No tool activity was recorded."}
          </div>
        )}
      </section>

      {(task.result || task.error || task.status === "done" || task.status === "failed" || task.status === "stopped") && (
        <section className="ag-result" aria-label="Result">
          <div className="ag-section-head">
            <span>{task.status === "failed" ? "Run failed" : "Report"}</span>
            {task.status === "done" && <span className="ag-result-ok">Complete</span>}
          </div>
          {task.error && (
            <div className="ag-error-inline">
              <Icon name="alert" size={15} />
              <span>{task.error}</span>
            </div>
          )}
          {task.result ? (
            <div className="ag-result-md">
              <Markdown text={task.result} highlight live={false} />
            </div>
          ) : (
            !task.error && (
              <p className="ag-plan-empty">
                {task.status === "stopped"
                  ? "The run was stopped before Dizel wrote a report."
                  : "The run ended without a written report."}
              </p>
            )
          )}
        </section>
      )}

      <form
        className="ag-followup"
        onSubmit={(event) => {
          event.preventDefault();
          void submitFollowUp();
        }}
      >
        <div className={"ag-followup-inner" + (live ? " is-locked" : "")}>
          <textarea
            className="ag-followup-input"
            value={followUp}
            onChange={(event) => setFollowUp(event.target.value)}
            placeholder={
              live
                ? "Dizel is working. Stop the run to send a new instruction."
                : "Ask for a change, or push this task further…"
            }
            rows={1}
            disabled={live}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                void submitFollowUp();
              }
            }}
          />
          <button
            type="submit"
            className="ag-followup-send"
            disabled={!followUp.trim() || sending || live}
            aria-label="Send follow-up"
          >
            {sending ? <span className="ag-spinner is-small" /> : <Icon name="arrowUp" size={15} />}
          </button>
        </div>
        <span className="ag-followup-hint">
          {live
            ? "The task keeps running while you watch."
            : "Enter to send · Shift+Enter for a new line"}
        </span>
      </form>
    </div>
  );
}
