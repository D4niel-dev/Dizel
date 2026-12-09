import { useEffect, useRef, useState } from "react";

import { Icon } from "../Icon";
import type { PointerEvent as ReactPointerEvent } from "react";
import { AgentTerminal } from "./AgentTerminal";
import { Markdown } from "../MessageBubble";
import type { AgentTask, AgentWorkspace, SystemStats } from "../../types";
import * as api from "../../services/api";
import {
  fileName,
  shortPath,
  STATUS_LABEL,
  statusTone,
} from "./agentMeta";

type WorkbenchView = "overview" | "files" | "terminal";

type DirEntry = { name: string; path: string; dir: boolean };

type ProjectScript = { id: string; name: string; command: string };

const SCRIPTS_PREFIX = "dizel.agent.scripts:";

function readScripts(root: string): ProjectScript[] {
  try {
    const raw = window.localStorage.getItem(SCRIPTS_PREFIX + (root || "default"));
    const parsed = raw ? JSON.parse(raw) : null;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item): item is ProjectScript =>
          Boolean(item) &&
          typeof item.id === "string" &&
          typeof item.name === "string" &&
          typeof item.command === "string",
      )
      .slice(0, 24);
  } catch {
    return [];
  }
}

function countTokens(value: number): string {
  if (!Number.isFinite(value) || value <= 0) return "0";
  if (value >= 1_000_000) {
    const millions = value / 1_000_000;
    return (millions >= 10 ? Math.round(millions) : millions.toFixed(1)) + "m";
  }
  if (value >= 1_000) return Math.round(value / 1_000) + "k";
  return String(Math.round(value));
}

/** The VS Code ribbon, drawn at the same optical size as the other row icons. */
function VsCodeMark() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true" focusable="false">
      <path
        fill="#3b9cf5"
        fillRule="evenodd"
        d="M17.4 2.2 8.9 10 4.7 7 2 8.2v7.6L4.7 17l4.2-3 8.5 7.8L22 20V4zM17.4 6.8v10.4L12.9 12z"
      />
    </svg>
  );
}
type FilePreview = {
  entry: DirEntry;
  content?: string;
  image?: string;
  truncated?: boolean;
  error?: string;
};

const IMAGE_EXT = new Set(["png", "jpg", "jpeg", "webp", "gif", "bmp", "svg"]);
const MARKDOWN_EXT = new Set(["md", "mdx", "markdown"]);
const HTML_EXT = new Set(["html", "htm"]);

function extOf(path: string): string {
  const name = path.split(/[\\/]/).pop() ?? path;
  const dot = name.lastIndexOf(".");
  // Dotfiles have no extension: ".gitignore" would otherwise be labelled "gitignore".
  return dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
}

function commandForFile(path: string): string {
  const quoted = '"' + path.replace(/"/g, '') + '"';
  switch (extOf(path)) {
    case "py":
      return "python " + quoted;
    case "js":
    case "mjs":
    case "cjs":
      return "node " + quoted;
    case "ts":
    case "tsx":
      return "npx tsx " + quoted;
    case "ps1":
      return "& " + quoted;
    case "sh":
      return "bash " + quoted;
    default:
      return "";
  }
}

function entryIcon(entry: DirEntry) {
  if (entry.dir) return "folder" as const;
  const ext = extOf(entry.name);
  if (IMAGE_EXT.has(ext)) return "image" as const;
  if (["py", "js", "ts", "tsx", "jsx", "css", "html", "json", "md", "sh", "ps1"].includes(ext)) {
    return "code" as const;
  }
  return "file" as const;
}

const MAX_CODE_LINES = 2000;

function CodePreview({ text }: { text: string }) {
  const all = text.replace(/\n$/, "").split("\n");
  const lines = all.slice(0, MAX_CODE_LINES);
  return (
    <>
      <div className="agw-code-scroll">
        <div className="agw-code-inner">
          <pre className="agw-code-gutter" aria-hidden="true">
            {lines.map((_, index) => (
              <span key={index}>{index + 1}</span>
            ))}
          </pre>
          <pre className="agw-code">
            <code>{lines.join("\n")}</code>
          </pre>
        </div>
      </div>
      {all.length > MAX_CODE_LINES && (
        <p className="agw-note">Preview limited to the first {MAX_CODE_LINES.toLocaleString()} lines.</p>
      )}
    </>
  );
}

function FilesPane({
  root,
  onRunFile,
  onPreviewFile,
}: {
  root: string;
  onRunFile: (command: string) => void;
  onPreviewFile: (path: string) => void;
}) {
  const [dir, setDir] = useState(root);
  const [entries, setEntries] = useState<DirEntry[]>([]);
  const [truncated, setTruncated] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [preview, setPreview] = useState<FilePreview | null>(null);

  const load = async (target: string) => {
    const bridge = window.dizel;
    if (!bridge?.listDirectory) {
      setError("Folder browsing is available in the desktop app.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const result = await bridge.listDirectory(target, root);
      if (!result.ok) {
        setError(result.error ?? "Could not read that folder.");
        return;
      }
      setDir(result.path ?? target);
      setEntries(result.entries ?? []);
      setTruncated(Boolean(result.truncated));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    setPreview(null);
    setDir(root);
    if (root) void load(root);
    else {
      setEntries([]);
      setError("");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [root]);

  const openEntry = async (entry: DirEntry) => {
    if (entry.dir) {
      setPreview(null);
      await load(entry.path);
      return;
    }
    const bridge = window.dizel;
    if (!bridge) return;
    setPreview({ entry });
    if (IMAGE_EXT.has(extOf(entry.name))) {
      const image = await bridge.readDataUrl(entry.path);
      setPreview({
        entry,
        image: image.ok ? image.dataUrl : undefined,
        error: image.ok ? undefined : image.error ?? "Could not read this image.",
      });
      return;
    }
    const file = await bridge.readTextFile(entry.path);
    setPreview({
      entry,
      content: file.ok ? file.content ?? "" : undefined,
      truncated: file.truncated,
      error: file.ok ? undefined : file.error ?? "Could not read this file.",
    });
  };

  if (!root) {
    return (
      <div className="ag-wb-empty">
        <Icon name="folder" size={18} />
        <strong>No workspace yet</strong>
        <span>Choose a folder in Environment, then files appear here.</span>
      </div>
    );
  }

  const inside = dir.toLowerCase().startsWith(root.toLowerCase());
  const relative = inside ? dir.slice(root.length).replace(/^[\\/]/, "").replace(/\\/g, "/") : "";
  const parent = dir.replace(/[\\/][^\\/]+$/, "");
  const canGoUp = Boolean(relative) && parent.toLowerCase().startsWith(root.toLowerCase());
  const runCommand = preview ? commandForFile(preview.entry.path) : "";

  return (
    <div className="ag-wb-files">
      <div className="agw-path">
        <button
          type="button"
          className="agw-path-btn"
          onClick={() => void load(root)}
          title={root}
        >
          <Icon name="folder" size={12} />
          {fileName(root) || "Workspace"}
        </button>
        {relative && (
          <>
            <Icon name="chevronRight" size={10} />
            <span className="agw-path-here" title={relative}>
              {relative}
            </span>
          </>
        )}
        <span className="agw-path-actions">
          <button
            type="button"
            className="agw-icon"
            onClick={() => void load(dir)}
            title="Refresh folder"
            aria-label="Refresh folder"
          >
            <Icon name="refresh" size={12} />
          </button>
          <button
            type="button"
            className="agw-icon"
            onClick={() => void window.dizel?.openPath(dir)}
            title="Open this folder"
            aria-label="Open this folder"
          >
            <Icon name="folder" size={12} />
          </button>
        </span>
      </div>

      {preview ? (
        <div className="agw-preview">
          <div className="agw-preview-head">
            <button
              type="button"
              className="agw-icon"
              onClick={() => setPreview(null)}
              title="Back to files"
              aria-label="Back to files"
            >
              <Icon name="chevronLeft" size={13} />
            </button>
            <span className="agw-preview-name" title={preview.entry.path}>
              {preview.entry.name}
            </span>
            <span className="agw-preview-kind">
              {IMAGE_EXT.has(extOf(preview.entry.name))
                ? "IMG"
                : MARKDOWN_EXT.has(extOf(preview.entry.name))
                  ? "MD"
                  : extOf(preview.entry.name).toUpperCase() || "TEXT"}
            </span>
            {HTML_EXT.has(extOf(preview.entry.name)) && (
              <button
                type="button"
                className="agw-run agw-preview-open"
                onClick={() => onPreviewFile(preview.entry.path)}
                title={"Preview " + preview.entry.name + " in the live preview"}
              >
                <Icon name="monitor" size={11} />
                Preview
              </button>
            )}
            {runCommand && (
              <button
                type="button"
                className="agw-run"
                onClick={() => onRunFile(runCommand)}
                title={"Run " + preview.entry.name}
              >
                <Icon name="bolt" size={11} />
                Run
              </button>
            )}
          </div>

          <div className="agw-preview-body">
            {preview.error ? (
              <p className="agw-note is-error">{preview.error}</p>
            ) : preview.image ? (
              <img className="agw-image" src={preview.image} alt={preview.entry.name} />
            ) : MARKDOWN_EXT.has(extOf(preview.entry.name)) ? (
              <div className="ag-result-md agw-markdown">
                <Markdown text={preview.content ?? ""} highlight={false} live={false} />
              </div>
            ) : (
              <CodePreview text={preview.content ?? ""} />
            )}
            {preview.truncated && <p className="agw-note">Preview cut at 200 KB.</p>}
          </div>

          <div className="agw-preview-foot">
            <button type="button" onClick={() => void window.dizel?.openPath(preview.entry.path)}>
              Open
            </button>
            <button
              type="button"
              onClick={() => void window.dizel?.revealInFolder(preview.entry.path)}
            >
              Show in folder
            </button>
          </div>
        </div>
      ) : (
        <div className="agw-list" role="list">
          {canGoUp && (
            <button
              type="button"
              className="agw-row is-up"
              onClick={() => void load(parent)}
            >
              <span className="agw-row-icon">
                <Icon name="chevronLeft" size={13} />
              </span>
              <span className="agw-row-name">Up one level</span>
            </button>
          )}
          {entries.map((entry) => (
            <button
              key={entry.path}
              type="button"
              className="agw-row"
              role="listitem"
              onClick={() => void openEntry(entry)}
              title={entry.path}
            >
              <span className={"agw-row-icon" + (entry.dir ? " is-dir" : "")}>
                <Icon name={entryIcon(entry)} size={13} />
              </span>
              <span className="agw-row-name">{entry.name}</span>
              {!entry.dir && extOf(entry.name) && (
                <span className="agw-row-ext">{extOf(entry.name)}</span>
              )}
              {entry.dir && <Icon name="chevronRight" size={11} />}
            </button>
          ))}
          {!loading && !error && entries.length === 0 && (
            <p className="agw-note">This folder is empty.</p>
          )}
          {loading && <p className="agw-note">Reading folder…</p>}
          {error && <p className="agw-note is-error">{error}</p>}
          {truncated && <p className="agw-note">Showing the first 400 entries.</p>}
        </div>
      )}
    </div>
  );
}

function TerminalPane({ root }: { root: string; runRequest?: unknown }) {
  // A real PTY shell, not a command runner. The model's approved commands still
  // use the one-shot runner in dizel_core/terminal.py for now.
  return <AgentTerminal workspace={root} />;
}

export function AgentInspector({
  isOpen = false,
  onClose,
  task,
  workspace,
  model,
  subagents,
  parentTask = null,
  onSpawnSubagent,
  onRunSubagent,
  onOpenSubagent,
  onOpenChat,
  onCommitPush,
  onPreviewFile,
}: {
  isOpen?: boolean;
  onClose?: () => void;
  task: AgentTask | null;
  workspace: AgentWorkspace | null;
  model: string;
  subagents: AgentTask[];
  parentTask?: AgentTask | null;
  onSpawnSubagent: (goal: string) => Promise<void>;
  onRunSubagent: (id: string) => Promise<void>;
  onOpenSubagent: (id: string) => void;
  onOpenChat: () => void;
  onCommitPush: () => void;
  onPreviewFile: (path: string) => void;
}) {
  const [view, setView] = useState<WorkbenchView>("overview");
  // Dock / wide / full, plus an explicit width from dragging the left edge.
  const [size, setSize] = useState<"dock" | "wide" | "full">("dock");

  const beginResize = (event: ReactPointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    const shell = event.currentTarget.closest(".ag-shell") as HTMLElement | null;
    const startX = event.clientX;
    const startWidth =
      event.currentTarget.parentElement?.getBoundingClientRect().width ?? 440;
    setSize("dock");
    const move = (moveEvent: PointerEvent) => {
      const next = Math.min(
        Math.max(360, startWidth + (startX - moveEvent.clientX)),
        window.innerWidth - 200,
      );
      shell?.style.setProperty("--ag-wb-w", `${next}px`);
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  const [runRequest, setRunRequest] = useState<{ key: number; command: string } | null>(null);
  const [subGoal, setSubGoal] = useState("");
  const [subBusy, setSubBusy] = useState(false);
  const [subError, setSubError] = useState("");
  const [subFormOpen, setSubFormOpen] = useState(false);
  const [hostname, setHostname] = useState("");
  const [git, setGit] = useState<api.GitStatusPayload | null>(null);
  const [branchOpen, setBranchOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [actionError, setActionError] = useState("");
  const [scripts, setScripts] = useState<ProjectScript[]>([]);
  const [scriptFormOpen, setScriptFormOpen] = useState(false);
  const [scriptName, setScriptName] = useState("");
  const [scriptCommand, setScriptCommand] = useState("");
  const [scriptError, setScriptError] = useState("");
  const [compacting, setCompacting] = useState(false);
  const [compactNote, setCompactNote] = useState<{ kind: "ok" | "error"; text: string } | null>(
    null,
  );
  const [context, setContext] = useState<api.ContextUsage | null>(null);
  const panelRef = useRef<HTMLElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const root = task?.workspace || workspace?.root || "";
  const sessionName = task?.title || task?.goal.split("\n")[0] || "New session";
  const additions = task?.artifacts.reduce((sum, item) => sum + (item.additions ?? 0), 0) ?? 0;
  const deletions = task?.artifacts.reduce((sum, item) => sum + (item.deletions ?? 0), 0) ?? 0;
  const changedFiles = git?.available ? git.files.length : 0;
  const hasDiff = additions + deletions > 0;
  const liveTask =
    task?.status === "running" || task?.status === "queued" || task?.status === "waiting";

  const sessionId = task?.session_id || "";
  const contextPercent = context
    ? Math.min(100, Math.max(0, Math.round(context.percent)))
    : 0;
  const canCompact = Boolean(sessionId) && !compacting && !liveTask;

  const lineage = task?.parent_id ? (parentTask ? [parentTask] : []) : subagents.slice(0, 3);

  useEffect(() => {
    if (isOpen && window.matchMedia("(max-width: 1119px)").matches) {
      panelRef.current?.focus({ preventScroll: true });
    }
  }, [isOpen]);

  useEffect(() => {
    let alive = true;
    const bridge = window.dizel;
    if (!bridge?.systemStats) return undefined;
    void bridge
      .systemStats()
      .then((stats: SystemStats) => {
        if (alive) setHostname(stats.hostname?.trim() || "");
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    setScripts(readScripts(root));
    setScriptFormOpen(false);
    setScriptName("");
    setScriptCommand("");
    setScriptError("");
  }, [root]);

  useEffect(() => {
    let alive = true;
    if (!root) {
      setGit(null);
      setBranchOpen(false);
      return undefined;
    }
    void api
      .gitStatus(root)
      .then((status) => {
        if (alive) setGit(status);
      })
      .catch(() => {
        if (alive) setGit(null);
      });
    return () => {
      alive = false;
    };
  }, [root, task?.updated]);

  useEffect(() => {
    let alive = true;
    if (!sessionId || !isOpen) {
      setContext(null);
      return undefined;
    }
    void api
      .contextUsage(sessionId)
      .then((next) => {
        if (alive) setContext(next);
      })
      .catch(() => {
        if (alive) setContext(null);
      });
    return () => {
      alive = false;
    };
  }, [sessionId, task?.updated, isOpen]);

  useEffect(() => {
    setCompactNote(null);
  }, [sessionId]);

  useEffect(() => {
    if (!menuOpen) return undefined;
    const onPointer = (event: PointerEvent) => {
      if (menuRef.current?.contains(event.target as Node)) return;
      setMenuOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      setMenuOpen(false);
    };
    document.addEventListener("pointerdown", onPointer);
    window.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("pointerdown", onPointer);
      window.removeEventListener("keydown", onKey, true);
    };
  }, [menuOpen]);

  const open = (path: string) => {
    void window.dizel?.openPath(path);
  };

  const runFile = (command: string) => {
    setRunRequest({ key: Date.now(), command });
    setView("terminal");
    // A shell in a 440px card is a sidebar, not a terminal.
    if (size === "dock") setSize("wide");
  };

  const openEditor = async () => {
    setActionError("");
    if (!root) {
      setActionError("Choose a workspace first.");
      return;
    }
    const bridge = window.dizel;
    if (!bridge?.openInEditor) {
      setActionError("Opening an editor is available in the desktop app.");
      return;
    }
    try {
      const result = await bridge.openInEditor(root);
      if (!result.ok) setActionError(result.error || "Could not open VS Code.");
    } catch (error) {
      setActionError((error as Error).message || "Could not open VS Code.");
    }
  };

  const saveScripts = (next: ProjectScript[]) => {
    setScripts(next);
    try {
      window.localStorage.setItem(
        SCRIPTS_PREFIX + (root || "default"),
        JSON.stringify(next),
      );
    } catch {
      // A locked profile can refuse storage; the rows still work this session.
    }
  };

  const addScript = () => {
    const name = scriptName.trim();
    const command = scriptCommand.trim();
    if (!name || !command) {
      setScriptError("Give the script a name and a command.");
      return;
    }
    const id =
      typeof window.crypto?.randomUUID === "function"
        ? window.crypto.randomUUID()
        : Date.now().toString(36);
    saveScripts([...scripts, { id, name, command }]);
    setScriptName("");
    setScriptCommand("");
    setScriptError("");
    setScriptFormOpen(false);
  };

  const removeScript = (id: string) => {
    saveScripts(scripts.filter((script) => script.id !== id));
  };

  const runSubagent = async (id: string) => {
    setSubBusy(true);
    setSubError("");
    try {
      await onRunSubagent(id);
    } catch (error) {
      setSubError((error as Error).message);
    } finally {
      setSubBusy(false);
    }
  };

  const compact = async () => {
    if (!sessionId || compacting) return;
    setCompacting(true);
    setCompactNote(null);
    try {
      const result = await api.compactContext(sessionId);
      if (!result.ok) {
        setCompactNote({
          kind: "error",
          text: result.reason || "There is nothing to compact yet.",
        });
        return;
      }
      setContext(result.usage);
      setCompactNote({
        kind: "ok",
        text: "Earlier turns are now a short summary.",
      });
    } catch (error) {
      setCompactNote({ kind: "error", text: (error as Error).message });
    } finally {
      setCompacting(false);
    }
  };

  const branchLabel = !root
    ? "No workspace"
    : git?.available
      ? git.branch || "Detached HEAD"
      : "Not a git repository";

  return (
    <aside
      ref={panelRef}
      tabIndex={-1}
      className={"ag-inspect" + (isOpen ? " is-open" : "")}
      data-size={size}
      aria-label="Agent workbench"
    >
      <div
        className="agw-handle"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize workbench"
        onPointerDown={beginResize}
        onDoubleClick={() => {
          setSize("dock");
          (document.querySelector(".ag-shell") as HTMLElement | null)?.style.removeProperty(
            "--ag-wb-w",
          );
        }}
      />
      <div className="agw-head">
        <span
          className="agw-session-title"
          title={
            task
              ? task.goal + (model ? "\n" + model : "")
              : "Choose a workspace to give this session a home."
          }
        >
          {sessionName}
        </span>
        <div className="agw-head-tools" ref={menuRef}>
          <button
            type="button"
            className="agw-icon-btn"
            aria-label={size === "wide" ? "Dock the workbench" : "Widen the workbench"}
            title={size === "wide" ? "Dock the workbench" : "Widen the workbench"}
            aria-pressed={size === "wide"}
            onClick={() => setSize(size === "wide" ? "dock" : "wide")}
          >
            <Icon name="panelExpand" size={14} />
          </button>
          <button
            type="button"
            className="agw-icon-btn"
            aria-label={size === "full" ? "Exit full screen" : "Full screen workbench"}
            title={size === "full" ? "Exit full screen" : "Full screen workbench"}
            aria-pressed={size === "full"}
            onClick={() => setSize(size === "full" ? "dock" : "full")}
          >
            <Icon name="maximize" size={13} />
          </button>
          <button
            type="button"
            className="agw-icon-btn"
            aria-label="Workbench menu"
            aria-expanded={menuOpen}
            aria-haspopup="menu"
            title="Workbench menu"
            onClick={() => setMenuOpen((open) => !open)}
          >
            <Icon name="more" size={15} />
          </button>
          {menuOpen && (
            <div className="agw-menu" role="menu">
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setView("files");
                  setMenuOpen(false);
                }}
              >
                <Icon name="folder" size={14} />
                <span>Workspace files</span>
              </button>
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setView("terminal");
                  // Give the shell room the moment it opens; the header's own
                  // widen/full controls still take it further.
                  if (size === "dock") setSize("wide");
                  setMenuOpen(false);
                }}
              >
                <Icon name="code" size={14} />
                <span>Terminal</span>
              </button>
              {task && (
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setMenuOpen(false);
                    onOpenChat();
                  }}
                >
                  <Icon name="chat" size={14} />
                  <span>Conversation</span>
                </button>
              )}
              {onClose && (
                <>
                  <span className="agw-menu-rule" aria-hidden="true" />
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setMenuOpen(false);
                      onClose();
                    }}
                  >
                    <Icon name="close" size={13} />
                    <span>Close workbench</span>
                  </button>
                </>
              )}
            </div>
          )}
        </div>
      </div>

      {view === "overview" ? (
        <div className="agw-body">
          <div className="agw-scroll">
            {task && task.plan.length > 0 && (
              <>
                <section className="agw-block agw-runblock">
                  <div className="agw-run-head">
                    <span>Progress</span>
                    <span className="agw-run-count">
                      {task.plan.filter((step) => step.status === "done").length}/
                      {task.plan.length}
                    </span>
                  </div>
                  {task.plan.map((step, index) => (
                    <div
                      key={index}
                      className={"agw-row agw-run-step is-" + step.status}
                    >
                      <span className="agw-row-icon" aria-hidden="true">
                        {step.status === "done" ? (
                          <Icon name="check" size={13} />
                        ) : step.status === "failed" ? (
                          <Icon name="close" size={13} />
                        ) : step.status === "active" ? (
                          <span className="ag-spinner" />
                        ) : (
                          <span className="agw-run-index">{index + 1}</span>
                        )}
                      </span>
                      <span className="agw-row-label">{step.text}</span>
                    </div>
                  ))}
                </section>
                <div className="agw-rule" aria-hidden="true" />
              </>
            )}

            {task && (task.artifacts?.length ?? 0) > 0 && (
              <>
                <section className="agw-block agw-runblock">
                  <div className="agw-run-head">
                    <span>Outputs</span>
                    <span className="agw-run-count">{task.artifacts.length}</span>
                  </div>
                  {task.artifacts.slice(0, 6).map((file, index) => (
                    <div className="agw-row" key={index} title={file.path}>
                      <span className="agw-row-icon" aria-hidden="true">
                        <Icon name="file" size={13} />
                      </span>
                      <span className="agw-row-label">
                        {shortPath(file.path, root)}
                      </span>
                      <span className="agw-diff">
                        {(file.additions ?? 0) > 0 && (
                          <span className="is-add">+{file.additions}</span>
                        )}
                        {(file.deletions ?? 0) > 0 && (
                          <span className="is-del">−{file.deletions}</span>
                        )}
                      </span>
                    </div>
                  ))}
                </section>
                <div className="agw-rule" aria-hidden="true" />
              </>
            )}

            <section className="agw-block">
              <div
                className="agw-row is-device"
                title={root ? "Workspace: " + root : "No workspace chosen yet"}
              >
                <span className="agw-row-icon" aria-hidden="true">
                  <Icon name="monitor" size={17} />
                </span>
                <span className="agw-row-label">{hostname || "This device"}</span>
              </div>

              <button
                type="button"
                className="agw-row"
                onClick={() => void openEditor()}
                disabled={!root}
                title={root ? "Open this workspace in VS Code" : "Choose a workspace first"}
              >
                <span className="agw-row-icon" aria-hidden="true">
                  <VsCodeMark />
                </span>
                <span className="agw-row-label">Open in VS Code</span>
                <Icon name="chevronDown" size={12} className="agw-row-chev" />
              </button>
              {actionError && <p className="agw-inline-note is-error">{actionError}</p>}

              {scripts.map((script) => (
                <div className="agw-script-row" key={script.id}>
                  <button
                    type="button"
                    className="agw-row"
                    onClick={() => runFile(script.command)}
                    title={script.command}
                  >
                    <span className="agw-row-icon" aria-hidden="true">
                      <Icon name="code" size={15} />
                    </span>
                    <span className="agw-row-label">{script.name}</span>
                    <span className="agw-script-command">{script.command}</span>
                  </button>
                  <button
                    type="button"
                    className="agw-script-remove"
                    aria-label={"Remove " + script.name}
                    title="Remove script"
                    onClick={() => removeScript(script.id)}
                  >
                    <Icon name="close" size={11} />
                  </button>
                </div>
              ))}

              {scriptFormOpen ? (
                <form
                  className="agw-script-form"
                  onSubmit={(event) => {
                    event.preventDefault();
                    addScript();
                  }}
                >
                  <input
                    value={scriptName}
                    onChange={(event) => setScriptName(event.target.value)}
                    placeholder="Script name"
                    aria-label="Script name"
                    autoFocus
                  />
                  <input
                    value={scriptCommand}
                    onChange={(event) => setScriptCommand(event.target.value)}
                    placeholder="Command to run"
                    aria-label="Script command"
                    spellCheck={false}
                  />
                  <div className="agw-script-actions">
                    <button type="submit" className="is-primary" disabled={!scriptName.trim() || !scriptCommand.trim()}>
                      Save script
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setScriptFormOpen(false);
                        setScriptError("");
                      }}
                    >
                      Cancel
                    </button>
                  </div>
                  {scriptError && <p className="agw-inline-note is-error">{scriptError}</p>}
                </form>
              ) : (
                <button
                  type="button"
                  className="agw-row"
                  onClick={() => {
                    setScriptError("");
                    setScriptFormOpen(true);
                  }}
                  disabled={!root}
                  title={root ? "Save a command for this project" : "Choose a workspace first"}
                >
                  <span className="agw-row-icon" aria-hidden="true">
                    <Icon name="plus" size={15} />
                  </span>
                  <span className="agw-row-label">Add project script</span>
                </button>
              )}
            </section>

            <div className="agw-rule" aria-hidden="true" />

            <section className="agw-block">
              <button
                type="button"
                className="agw-row"
                onClick={() => setBranchOpen((open) => !open)}
                disabled={!git?.available}
                aria-expanded={branchOpen}
                title={git?.error || "Current branch"}
              >
                <span className="agw-row-icon" aria-hidden="true">
                  <Icon name="gitBranch" size={16} />
                </span>
                <span className="agw-row-label">{branchLabel}</span>
                {git?.available && (
                  <Icon
                    name={branchOpen ? "chevronUp" : "chevronDown"}
                    size={12}
                    className="agw-row-chev"
                  />
                )}
              </button>
              {branchOpen && git?.available && (
                <div className="agw-branch-files">
                  {git.files.slice(0, 6).map((file) => {
                    const fullPath =
                      root.replace(/[\\/]+$/, "") + "/" + file.path.replace(/\\/g, "/");
                    return (
                      <button
                        type="button"
                        key={file.status + file.path}
                        onClick={() => open(fullPath)}
                        title={file.path}
                      >
                        <span className="agw-git-code">{file.status || "M"}</span>
                        <span>{shortPath(file.path, root)}</span>
                      </button>
                    );
                  })}
                  {git.files.length > 6 && (
                    <button type="button" onClick={() => setView("files")}>
                      <span className="agw-git-code">…</span>
                      <span>All {git.files.length} changes</span>
                    </button>
                  )}
                </div>
              )}

              <button
                type="button"
                className="agw-row"
                onClick={onCommitPush}
                disabled={!git?.available || !root || liveTask}
                title={
                  liveTask
                    ? "Wait for the current run to finish"
                    : "Ask the Agent to commit and push this branch"
                }
              >
                <span className="agw-row-icon" aria-hidden="true">
                  <Icon name="check" size={16} />
                </span>
                <span className="agw-row-label">Commit &amp; push</span>
                <Icon name="chevronRight" size={12} className="agw-row-chev" />
              </button>

              <button
                type="button"
                className="agw-row"
                onClick={() => setView("files")}
                title="Review changed files"
              >
                <span className="agw-row-icon" aria-hidden="true">
                  <Icon name="file" size={16} />
                </span>
                <span className="agw-row-label">Changes</span>
                <span className="agw-row-meta agw-diff">
                  {hasDiff ? (
                    <>
                      <span className="is-add">+{additions}</span>
                      <span className="is-del">-{deletions}</span>
                    </>
                  ) : (
                    <span>{changedFiles ? changedFiles + " files" : "Clean"}</span>
                  )}
                </span>
              </button>
            </section>

            <div className="agw-rule" aria-hidden="true" />

            <section className="agw-context">
              <div className="agw-context-head">
                <span>Context Window</span>
                <span>
                  {context
                    ? contextPercent +
                      "% · " +
                      countTokens(context.used) +
                      "/" +
                      countTokens(context.total)
                    : "—"}
                </span>
              </div>
              <div
                className="agw-context-track"
                role="progressbar"
                aria-label="Context window used"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={contextPercent}
              >
                <span style={{ transform: "scaleX(" + contextPercent / 100 + ")" }} />
              </div>
              <button
                type="button"
                className="agw-compact"
                onClick={() => void compact()}
                disabled={!canCompact}
                title={
                  compacting
                    ? "Compacting context"
                    : !sessionId
                      ? "This session has no saved history yet"
                      : liveTask
                        ? "Wait for the current run to finish"
                        : "Summarise earlier turns and free context"
                }
              >
                <Icon name="sparkles" size={13} />
                {compacting ? "Compacting…" : "Compact context"}
              </button>
              {compactNote && (
                <p className={"agw-context-note is-" + compactNote.kind} role="status">
                  {compactNote.text}
                </p>
              )}
            </section>

            {task && (
              <>
                <div className="agw-rule" aria-hidden="true" />
                <section className="agw-lineage">
                  <div className="agw-lineage-head">
                    <h2>Lineage</h2>
                    {!task.parent_id && (
                      <button
                        type="button"
                        className="agw-lineage-add"
                        aria-label="Add sub-agent"
                        title="Add sub-agent"
                        onClick={() => {
                          setSubError("");
                          setSubFormOpen((open) => !open);
                        }}
                      >
                        <Icon name="plus" size={12} />
                      </button>
                    )}
                  </div>

                  {lineage.length > 0 ? (
                    <div className="agw-lineage-list">
                      {lineage.map((item) => {
                        const canRun = ["queued", "paused", "stopped", "failed"].includes(
                          item.status,
                        );
                        return (
                          <div className="agw-lineage-row" key={item.id}>
                            <button
                              type="button"
                              className="agw-lineage-main"
                              onClick={() => onOpenSubagent(item.id)}
                              title={item.goal}
                            >
                              <span className="agw-row-icon" aria-hidden="true">
                                <Icon name="gitBranch" size={15} />
                              </span>
                              <span className="agw-lineage-name">
                                {item.title || item.goal.split("\n")[0]}
                              </span>
                              <span className="agw-lineage-state">
                                <span
                                  className={"agw-status-dot is-" + statusTone(item.status)}
                                  aria-hidden="true"
                                />
                                {STATUS_LABEL[item.status]}
                              </span>
                            </button>
                            {canRun && (
                              <button
                                type="button"
                                className="agw-lineage-run"
                                disabled={subBusy || liveTask}
                                onClick={() => void runSubagent(item.id)}
                                title="Run this session again"
                                aria-label={"Run " + (item.title || "sub-agent")}
                              >
                                <Icon name="refresh" size={12} />
                              </button>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <p className="agw-lineage-empty">
                      {task.parent_id
                        ? "The parent session is not loaded."
                        : "No parent or child sessions."}
                    </p>
                  )}

                  {subFormOpen && (
                    <form
                      className="agw-lineage-form"
                      onSubmit={(event) => {
                        event.preventDefault();
                        const value = subGoal.trim();
                        if (!value || subBusy) return;
                        setSubBusy(true);
                        setSubError("");
                        onSpawnSubagent(value)
                          .then(() => {
                            setSubGoal("");
                            setSubFormOpen(false);
                          })
                          .catch((error: unknown) => setSubError((error as Error).message))
                          .finally(() => setSubBusy(false));
                      }}
                    >
                      <input
                        value={subGoal}
                        onChange={(event) => setSubGoal(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key === "Escape") {
                            setSubFormOpen(false);
                            setSubError("");
                          }
                        }}
                        placeholder="Give a sub-agent a clear job"
                        aria-label="Sub-agent goal"
                        disabled={subBusy}
                        autoFocus
                      />
                      <button
                        type="submit"
                        className="agw-lineage-send"
                        disabled={subBusy || !subGoal.trim()}
                        aria-label="Start sub-agent"
                        title="Start sub-agent"
                      >
                        <Icon name="arrowUp" size={12} />
                      </button>
                      <button
                        type="button"
                        className="agw-lineage-send is-cancel"
                        onClick={() => {
                          setSubFormOpen(false);
                          setSubError("");
                        }}
                        aria-label="Cancel sub-agent"
                        title="Cancel"
                      >
                        <Icon name="close" size={11} />
                      </button>
                    </form>
                  )}
                  {subError && <p className="agw-inline-note is-error">{subError}</p>}
                </section>
              </>
            )}
          </div>
        </div>
      ) : (
        <div className="agw-body is-subview">
          <div className="agw-subview-head">
            <button
              type="button"
              className="agw-back"
              onClick={() => setView("overview")}
            >
              <Icon name="chevronLeft" size={12} />
              Overview
            </button>
            <span className="agw-subview-title">
              {view === "files" ? "Workspace files" : "Terminal"}
            </span>
          </div>
          {view === "files" ? (
            <FilesPane root={root} onRunFile={runFile} onPreviewFile={onPreviewFile} />
          ) : (
            <TerminalPane root={root} runRequest={runRequest} />
          )}
        </div>
      )}
    </aside>
  );
}
