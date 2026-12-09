import { useId, useState } from "react";

import { usePresence } from "../hooks/usePresence";
import type { IconName } from "./Icon";
import { Icon } from "./Icon";
import { ToolDetailPanel } from "./ToolDetailPanel";
import { InlinePreview } from "./agent/AgentPreview";
import type { ToolCall } from "../types";

const SEARCH_TOOLS = new Set(["grep", "search", "find_files", "web_search"]);
const READ_TOOLS = new Set(["read_file", "list_dir", "file_info", "fetch_url"]);
const WRITE_TOOLS = new Set(["write_file", "edit_file"]);

function iconFor(tool: ToolCall): IconName {
  const name = tool.name.toLowerCase();
  if (SEARCH_TOOLS.has(name)) return "search";
  if (READ_TOOLS.has(name)) return "file";
  if (WRITE_TOOLS.has(name)) return "compose";
  if (name === "preview") return "monitor";
  return "check";
}

function label(name: string): string {
  return name.replace(/_/g, " ");
}

interface ToolEntryProps {
  tool: ToolCall;
  open: boolean;
  drawerId: string;
  onToggle: () => void;
  showPreview: boolean;
}

function ToolEntry({ tool, open, drawerId, onToggle, showPreview }: ToolEntryProps) {
  const drawer = usePresence<HTMLDivElement>(open, { enterMs: 260, exitMs: 190 });

  return (
    <div className={`tool-entry${open ? " is-open" : ""}`}>
      <button
        type="button"
        className={`tool-row is-${tool.status}`}
        onClick={onToggle}
        aria-expanded={open}
        aria-controls={drawerId}
        title={`${open ? "Hide" : "Show"} ${label(tool.name)} details`}
        aria-label={`${open ? "Hide" : "Show"} ${label(tool.name)} tool details: ${tool.detail}`}
      >
        <span className="tool-status" aria-hidden="true">
          {tool.status === "running" ? (
            <span className="tool-spinner" />
          ) : (
            <Icon name={tool.status === "failed" ? "close" : iconFor(tool)} size={12} />
          )}
        </span>
        <span className={`tool-name${tool.status === "running" ? " is-sweeping" : ""}`}>
          {tool.status === "running"
            ? Array.from(label(tool.name)).map((letter, index) => (
                <span
                  key={index}
                  style={{ animationDelay: `${Math.min(index, 2) * 40}ms` }}
                >
                  {letter === " " ? "\u00A0" : letter}
                </span>
              ))
            : label(tool.name)}
        </span>
        <span className="tool-detail">{tool.detail}</span>
        {tool.additions !== undefined && tool.deletions !== undefined && (
          <span className="tool-stats">
            <span className="is-add">+{tool.additions}</span>
            <span className="is-del">−{tool.deletions}</span>
          </span>
        )}
        <span className="tool-open" aria-hidden="true">
          <Icon name="chevronRight" size={11} />
        </span>
      </button>
      {showPreview && tool.preview_url && <InlinePreview tool={tool} />}
      {drawer.mounted && (
        <div
          {...drawer.presenceProps}
          ref={drawer.ref}
          id={drawerId}
          className="tool-drawer-wrap"
        >
          <ToolDetailPanel tool={tool} />
        </div>
      )}
    </div>
  );
}

/** Inline agent-log rows with an expandable result drawer per call. */
export function ToolLog({ tools }: { tools: ToolCall[] }) {
  const [expanded, setExpanded] = useState<string | null>(null);
  const baseId = useId();
  // Delegation has its own richer run card; do not also print the raw tool row.
  const visible = tools.filter((tool) => tool.name !== "spawn_agent");
  if (visible.length === 0) return null;
  // Only the newest preview is still the live one: starting another page
  // replaces the workspace session, so older cards would point at a dead port.
  const livePreviewId = [...visible].reverse().find((tool) => tool.preview_url)?.id;

  return (
    <div className="tool-log" aria-label="Tool activity">
      {visible.map((tool) => (
        <ToolEntry
          key={tool.id}
          tool={tool}
          open={expanded === tool.id}
          drawerId={`${baseId}-tool-${tool.id}`}
          onToggle={() => setExpanded(expanded === tool.id ? null : tool.id)}
          showPreview={tool.id === livePreviewId}
        />
      ))}
    </div>
  );
}
