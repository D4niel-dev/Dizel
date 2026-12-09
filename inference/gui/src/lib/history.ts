import type { Message, ThoughtSegment, ToolCall } from "../types";

/** What a saved session stores: role, text, and the display copy. */
export interface StoredMessage {
  role: string;
  content: string;
  /** Epoch ms written with the turn, so a reload can rebuild "Worked for 7s". */
  at?: number;
  /** Reasoning for this round, saved beside the reply. */
  thinking?: string;
  thinking_ms?: number;
  display?: {
    text: string;
    skills: { name: string; title: string; args?: string }[];
  };
}

const TOOL_TAG = /<tool\s+name\s*=\s*["']?([^"'>\s]+)["']?\s*>([\s\S]*?)<\/tool>/gi;
const TOOL_RESULT = /<tool_result\s+name\s*=\s*["']?([^"'>\s]+)["']?\s*>([\s\S]*?)<\/tool_result>/gi;
/** The sidecar's internal continuation prompt, not something the user typed. */
const TOOL_OUTPUT_PREFIX = "Tool output://n//n";

/** A short human line for a tool row, mirroring the backend's display_detail. */
function detailFor(name: string, args: Record<string, unknown>): string {
  const pick = (...keys: string[]): string => {
    for (const key of keys) {
      const value = args[key];
      if (typeof value === "string" && value.trim()) return value.trim();
    }
    return "";
  };
  switch (name) {
    case "plan": {
      const steps = args.steps;
      const count = Array.isArray(steps)
        ? steps.length
        : String(steps ?? "").split("\n").filter(Boolean).length;
      return `Plan · ${Math.min(count, 8)} steps`;
    }
    case "list_dir":
      return pick("path") || ".";
    case "find_files":
      return pick("pattern", "path") || "*";
    case "grep":
      return pick("pattern", "path");
    case "web_search":
      return pick("query");
    case "fetch_url":
      return pick("url");
    case "calc":
      return pick("expression");
    case "now":
    case "system_info":
      return "";
    default:
      return pick("path", "query", "url", "text", "expression");
  }
}

function parseArgs(raw: string): Record<string, unknown> {
  const text = raw.trim();
  if (!text) return {};
  try {
    const parsed = JSON.parse(text);
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

function stripTags(text: string): string {
  return text
    .replace(TOOL_TAG, "")
    .replace(/<tool\s+name[\s\S]*$/i, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

/**
 * Rebuild a saved transcript for display.
 *
 * History stores the protocol verbatim: an assistant turn that called tools is
 * just `<tool name="…">{…}</tool>`, followed by a synthetic user message
 * carrying `<tool_result>`. Rendering that directly showed raw tags and the
 * "Tool output://n//n" prompt in the transcript. This folds those rounds back
 * into the answer they produced, so a reopened session reads like the live one:
 * one bubble per answer, with its tool rows attached.
 */
export function restoreTranscript(
  sessionId: string,
  stored: StoredMessage[],
): Message[] {
  const out: Message[] = [];
  type Phase = { thought?: ThoughtSegment; tools: ToolCall[] };
  let pending: Phase[] = [];
  let pendingTools: ToolCall[] = [];
  let pendingIndex = 0;
  let thoughtIndex = -1;
  // Wall clock of the user turn these answers belong to.
  let turnStart: number | undefined;

  const flush = () => {
    pending = [];
    pendingTools = [];
    pendingIndex = 0;
    thoughtIndex = -1;
  };

  /** One reasoning segment for an entry, if the backend saved any. */
  const thoughtOf = (entry: StoredMessage): ThoughtSegment | undefined => {
    const text = String(entry.thinking ?? "").trim();
    if (!text) return undefined;
    thoughtIndex += 1;
    return { text, startedAt: 0, ms: entry.thinking_ms };
  };

  stored.forEach((entry, index) => {
    const role =
      entry.role === "assistant" ? "assistant" : entry.role === "system" ? "system" : "user";
    const raw = String(entry.content ?? "");
    const id = `${sessionId}_${index}`;

    if (role === "user" && raw.startsWith(TOOL_OUTPUT_PREFIX)) {
      // Attach each result to the call it answers, in order.
      TOOL_RESULT.lastIndex = 0;
      let match: RegExpExecArray | null;
      while ((match = TOOL_RESULT.exec(raw)) !== null) {
        const call = pendingTools[pendingIndex];
        if (call) {
          call.result = match[2].trim().slice(0, 4000);
          call.status = "done";
          pendingIndex += 1;
        }
      }
      return;
    }

    const calls: ToolCall[] = [];
    TOOL_TAG.lastIndex = 0;
    let found: RegExpExecArray | null;
    while ((found = TOOL_TAG.exec(raw)) !== null) {
      const name = found[1];
      const args = parseArgs(found[2]);
      calls.push({
        id: `${id}_t${calls.length}`,
        name,
        detail: detailFor(name, args),
        status: "done",
      });
    }

    if (role === "user") turnStart = entry.at;

    const content = stripTags(raw);
    if (role === "assistant" && calls.length > 0 && !content) {
      // A pure tool round: it belongs to the answer that follows, and it keeps
      // the reasoning that led to it so the blocks stay in order.
      const thought = thoughtOf(entry);
      calls.forEach((call) => {
        call.phase = Math.max(thoughtIndex, 0);
      });
      pending.push({ thought, tools: calls });
      pendingTools = [...pendingTools, ...calls];
      return;
    }

    const durationMs =
      role === "assistant" && entry.at && turnStart && entry.at > turnStart
        ? entry.at - turnStart
        : undefined;

    out.push({
      id,
      role,
      content,
      createdAt: Date.now(),
      durationMs,
      thoughts: (() => {
        const own = thoughtOf(entry);
        const phases: Phase[] = own ? [...pending, { thought: own, tools: [] }] : pending;
        calls.forEach((call) => {
          call.phase = Math.max(thoughtIndex, 0);
        });
        const segments = phases
          .map((phase) => phase.thought)
          .filter((segment): segment is ThoughtSegment => Boolean(segment));
        return segments.length ? segments : undefined;
      })(),
      tools:
        calls.length || pendingTools.length
          ? [...pendingTools, ...calls]
          : undefined,
      display:
        entry.display && typeof entry.display.text === "string" && Array.isArray(entry.display.skills)
          ? {
              text: entry.display.text,
              skills: entry.display.skills
                .filter((skill) => skill && typeof skill.name === "string")
                .map((skill) => ({
                  name: skill.name,
                  title: String(skill.title ?? skill.name),
                  ...(skill.args ? { args: skill.args } : {}),
                })),
            }
          : undefined,
    });
    if (role === "assistant") flush();
  });

  return out;
}
