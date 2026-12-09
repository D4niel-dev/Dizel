import { useId, useState } from "react";

import { Icon } from "./Icon";
import { usePresence } from "../hooks/usePresence";
import { useAgent } from "../store/agentStore";
import { useChat } from "../store/chatStore";
import type { SubagentRun } from "../types";

function shortDuration(run: SubagentRun): string {
  const ms = run.elapsedMs;
  if (!ms) return "";
  if (ms < 1000) return "<1s";
  if (ms < 60_000) return `${Math.round(ms / 1000)}s`;
  return `${Math.floor(ms / 60_000)}m ${Math.round((ms % 60_000) / 1000)}s`;
}

/**
 * One delegated child, drawn with the same row language as a tool call.
 *
 * A sub-agent is a `spawn_agent` call, so it reads as one: a single line with
 * a status glyph, the title, its latest activity, and a drawer for the goal
 * and the child's report. The card treatment this replaced made delegation
 * look like a different kind of object from the tools it was using.
 */
function SubagentRow({ run }: { run: SubagentRun }) {
  const [open, setOpen] = useState(false);
  const drawer = usePresence<HTMLDivElement>(open, { enterMs: 260, exitMs: 190 });
  const drawerId = useId();
  const live = run.status === "running" || run.status === "waiting";
  const output = (run.result || run.error || "").trim();
  const icon = run.status === "done" ? "check" : run.status === "failed" ? "close" : "alert";
  const openRun = () => {
    void (async () => {
      try {
        const agent = useAgent.getState();
        if (!agent.tasks.some((task) => task.id === run.id)) await agent.refresh();
        await useAgent.getState().select(run.id);
        useChat.getState().setSurface("agent");
      } catch {
        /* the task rail reports its own load error */
      }
    })();
  };
  const meta = [
    run.toolCount
      ? `${run.toolCount} ${run.toolCount === 1 ? "tool" : "tools"}`
      : "",
    live ? "" : shortDuration(run),
    run.synthetic ? "fixture" : "",
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <div className={`tool-entry${open ? " is-open" : ""}`}>
      <button
        type="button"
        className={`tool-row subagent-row is-${run.status}`}
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        aria-controls={drawerId}
        title={`${open ? "Hide" : "Show"} ${run.title} details`}
        aria-label={`${open ? "Hide" : "Show"} sub-agent details: ${run.title}. ${run.goal}`}
      >
        <span className="tool-status" aria-hidden="true">
          {live ? (
            <span className="tool-spinner" />
          ) : (
            <Icon name={icon} size={12} />
          )}
        </span>
        <span className="tool-name">{run.title}</span>
        <span className="tool-detail">{run.detail || run.goal}</span>
        {meta ? (
          <span className="tool-stats">
            <span>{meta}</span>
          </span>
        ) : null}
        <span className="tool-open" aria-hidden="true">
          <Icon name="chevronRight" size={11} />
        </span>
      </button>
      {drawer.mounted && (
        <div
          {...drawer.presenceProps}
          ref={drawer.ref}
          id={drawerId}
          className="tool-drawer-wrap"
        >
          <div className="subagent-drawer">
            <p className="subagent-goal">{run.goal}</p>
            {output ? (
              <pre className="subagent-report">{output}</pre>
            ) : (
              <p className="subagent-empty">
                {live ? "Working…" : "No report."}
              </p>
            )}
            {run.synthetic ? null : (
              <div className="subagent-drawer-actions">
                <button type="button" className="subagent-open-run" onClick={openRun}>
                  Open run
                  <Icon name="chevronRight" size={11} />
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

/** Delegated child runs, kept in the same list language as tool calls. */
export function SubagentLog({ runs }: { runs: SubagentRun[] }) {
  if (runs.length === 0) return null;
  return (
    <div className="subagent-log" aria-label="Sub-agent activity">
      {runs.map((run) => (
        <SubagentRow key={run.id} run={run} />
      ))}
    </div>
  );
}
