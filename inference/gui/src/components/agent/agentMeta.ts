import type { AgentStatus, ToolStatus } from "../../types";
import type { IconName } from "../Icon";

export type AgentTone = "run" | "wait" | "ok" | "bad" | "idle";

export const STATUS_LABEL: Record<AgentStatus, string> = {
  queued: "Starting",
  running: "Working",
  waiting: "Needs you",
  done: "Done",
  failed: "Failed",
  stopped: "Stopped",
  paused: "Paused",
};

export function statusTone(status: AgentStatus): AgentTone {
  if (status === "running" || status === "queued") return "run";
  if (status === "waiting" || status === "paused") return "wait";
  if (status === "done") return "ok";
  if (status === "failed") return "bad";
  return "idle";
}

export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "0s";
  const seconds = Math.round(ms / 1000);
  if (seconds < 60) return seconds + "s";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return minutes + "m " + (seconds % 60 ? (seconds % 60) + "s" : "");
  const hours = Math.floor(minutes / 60);
  return hours + "h " + (minutes % 60) + "m";
}

export function timeAgo(iso: string): string {
  const then = new Date(iso).getTime();
  if (!Number.isFinite(then)) return "";
  const diff = Math.max(0, Date.now() - then);
  const minutes = Math.floor(diff / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return minutes + "m ago";
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return hours + "h ago";
  const days = Math.floor(hours / 24);
  if (days < 7) return days + "d ago";
  return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export function fileName(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() ?? path;
}

export function shortPath(path: string, workspace?: string): string {
  if (!path) return "";
  if (workspace && path.toLowerCase().startsWith(workspace.toLowerCase())) {
    const tail = path.slice(workspace.length).replace(/^[\\/]/, "");
    return tail || fileName(path);
  }
  return path;
}

export function toolMeta(name?: string): { icon: IconName; verb: string } {
  switch (name) {
    case "read_file":
      return { icon: "file", verb: "Reading" };
    case "list_dir":
      return { icon: "folder", verb: "Listing" };
    case "write_file":
      return { icon: "compose", verb: "Writing" };
    case "edit_file":
      return { icon: "code", verb: "Editing" };
    case "delete_file":
      return { icon: "trash", verb: "Deleting" };
    case "web_search":
      return { icon: "search", verb: "Searching" };
    case "fetch_url":
      return { icon: "globe", verb: "Fetching" };
    case "file_info":
      return { icon: "info", verb: "Inspecting" };
    case "plan":
      return { icon: "listChecks", verb: "Planning" };
    case "spawn_agent":
      return { icon: "sparkles", verb: "Delegating" };
    case "run_command":
      return { icon: "bolt", verb: "Running" };
    default:
      return { icon: "bolt", verb: "Using" };
  }
}

export function activityTone(status?: ToolStatus): AgentTone {
  if (status === "running") return "run";
  if (status === "failed") return "bad";
  return "ok";
}
