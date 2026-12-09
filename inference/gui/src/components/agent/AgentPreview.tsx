import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";

import { usePresence } from "../../hooks/usePresence";
import {
  getAgentWorkspace,
  getPreview,
  getPreviewSuggestions,
  getPreviewVersion,
  getPreviewVersions,
  readProjectFile,
  startPreview as apiStartPreview,
  stopPreview,
  type PreviewData,
  type PreviewSuggestions,
  type PreviewVersion,
  type ProjectFilePayload,
} from "../../services/api";
import {
  requestPreview,
  subscribePreview,
  type PreviewIntent,
} from "../../services/previewBus";
import { useChat } from "../../store/chatStore";
import type { ToolCall } from "../../types";
import { Icon } from "../Icon";

type Viewport = "desktop" | "tablet" | "phone";

const PAGE_LIMIT = 7;

const VIEWPORTS: { id: Viewport; label: string }[] = [
  { id: "desktop", label: "Desktop" },
  { id: "tablet", label: "Tablet" },
  { id: "phone", label: "Phone" },
];

function localUrl(raw: string): string | null {
  const value = raw.trim();
  if (!value) return null;
  const candidate = /^https?:\/\//i.test(value) ? value : `http://${value}`;
  try {
    const parsed = new URL(candidate);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    const host = parsed.hostname.toLowerCase();
    if (host !== "127.0.0.1" && host !== "localhost" && host !== "::1" && host !== "[::1]") {
      return null;
    }
    return parsed.toString();
  } catch {
    return null;
  }
}

function shortUrl(raw: string): string {
  try {
    const parsed = new URL(raw);
    return `${parsed.host}${parsed.pathname === "/" ? "" : parsed.pathname}`;
  } catch {
    return raw;
  }
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : "The preview could not start.";
}

function FakePreviewData(workspace: string, url: string): PreviewData {
  return {
    id: "",
    root: workspace,
    mode: "static",
    status: "ready",
    url,
    target: "",
    entry: "",
    command: "",
    error: "",
    output: "",
    port: 0,
    started: "",
  };
}

interface OverlayProps {
  open: boolean;
  workspace: string;
  intent: PreviewIntent | null;
  onClose: () => void;
}

/**
 * The full preview canvas. It lives inside the Agent stage rather than in a
 * separate browser window: the point is to see the work beside the
 * conversation that produced it, not to leave the task.
 */
export function AgentPreviewOverlay({ open, workspace, intent, onClose }: OverlayProps) {
  const presence = usePresence<HTMLDivElement>(open, { enterMs: 300, exitMs: 200 });
  const [data, setData] = useState<PreviewData | null>(null);
  const [suggestions, setSuggestions] = useState<PreviewSuggestions | null>(null);
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [url, setUrl] = useState("");
  const [draft, setDraft] = useState("");
  const [reload, setReload] = useState(0);
  const [viewport, setViewport] = useState<Viewport>("desktop");
  const [frameLoaded, setFrameLoaded] = useState(false);
  // Preview / Code, like Canvas and Artifacts: the same panel can show the
  // running page or the file it was built from.
  const [view, setView] = useState<"preview" | "code">("preview");
  const [code, setCode] = useState<ProjectFilePayload | null>(null);
  const [codeBusy, setCodeBusy] = useState(false);
  const [codeError, setCodeError] = useState("");
  const [copied, setCopied] = useState(false);
  const [size, setSize] = useState<"dock" | "wide" | "full">("dock");
  const [dragWidth, setDragWidth] = useState<number | null>(null);
  const [versions, setVersions] = useState<PreviewVersion[]>([]);
  const [versionId, setVersionId] = useState("latest");
  const [latestCode, setLatestCode] = useState<ProjectFilePayload | null>(null);
  const [custom, setCustom] = useState("");
  const [outputOpen, setOutputOpen] = useState(false);
  const [pagesOpen, setPagesOpen] = useState(false);
  const closeRef = useRef<HTMLButtonElement>(null);
  const previousFocus = useRef<HTMLElement | null>(null);
  const onCloseRef = useRef(onClose);
  const requestSeq = useRef(0);
  const intentKey = useMemo(
    () =>
      JSON.stringify([
        workspace,
        intent?.url ?? "",
        intent?.target ?? "",
        intent?.command ?? "",
        intent?.timeout ?? 30,
        intent?.nonce ?? 0,
      ]),
    [workspace, intent],
  );

  useEffect(() => {
    if (view !== "code") return;
    // `entry` is often just the basename; `target` is the page the preview
    // actually opened. Try both, then keep the last error.
    const candidates = Array.from(
      new Set(
        [data?.entry, data?.target]
          .map((value) => (value || "").replace(/^[/\\]+/, "").trim())
          .filter(Boolean),
      ),
    );
    if (candidates.length === 0) {
      setCode(null);
      return;
    }
    let cancelled = false;
    setCodeBusy(true);
    setCodeError("");
    void (async () => {
      let lastError = "Could not read that file.";
      for (const candidate of candidates) {
        try {
          const file = await readProjectFile(candidate);
          if (!cancelled) {
            setCode(file);
            setLatestCode(file);
            setVersionId("latest");
            setCodeBusy(false);
          }
          return;
        } catch (error: unknown) {
          lastError =
            error instanceof Error ? error.message : "Could not read that file.";
        }
      }
      if (!cancelled) {
        setCode(null);
        setCodeError(lastError);
        setCodeBusy(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [view, data?.entry, data?.target]);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    if (!code?.path || !workspace) {
      setVersions([]);
      return;
    }
    let cancelled = false;
    getPreviewVersions(workspace, code.path)
      .then((payload) => {
        if (!cancelled) setVersions(payload.items ?? []);
      })
      .catch(() => {
        if (!cancelled) setVersions([]);
      });
    return () => {
      cancelled = true;
    };
  }, [code?.path, workspace]);

  useEffect(() => {
    if (!intent) return;
    setView(intent.view === "code" ? "code" : "preview");
  }, [intent?.nonce]);

  // The panel can be docked, widened, or full screen; dragging its left edge
  // sets an explicit width. Both the panel and the chat gutter read the same
  // variables so the conversation never ends up underneath it.
  useEffect(() => {
    const root = document.documentElement;
    if (dragWidth) {
      root.style.setProperty("--agp-w", `${dragWidth}px`);
      root.style.setProperty("--agp-chat-pad", `${dragWidth}px`);
      return;
    }
    if (size === "full") {
      root.style.setProperty("--agp-w", "100%");
      root.style.setProperty("--agp-chat-pad", "0px");
    } else if (size === "wide") {
      root.style.setProperty("--agp-w", "min(900px, 76%)");
      root.style.setProperty("--agp-chat-pad", "min(900px, 76%)");
    } else {
      root.style.removeProperty("--agp-w");
      root.style.removeProperty("--agp-chat-pad");
    }
  }, [size, dragWidth]);

  const beginResize = (event: ReactPointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    const startX = event.clientX;
    const startWidth =
      event.currentTarget.parentElement?.getBoundingClientRect().width ?? 620;
    const move = (moveEvent: PointerEvent) => {
      const next = Math.min(
        Math.max(380, startWidth + (startX - moveEvent.clientX)),
        window.innerWidth - 160,
      );
      setDragWidth(next);
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  const chooseVersion = async (next: string) => {
    setVersionId(next);
    if (next === "latest") {
      if (latestCode) setCode(latestCode);
      return;
    }
    if (!code?.path || !workspace) return;
    try {
      const record = await getPreviewVersion(workspace, code.path, next);
      setCode({
        path: record.path,
        text: record.text,
        lines: record.text.split("\n").length,
      });
    } catch (error: unknown) {
      setCodeError(
        error instanceof Error ? error.message : "That version could not be read.",
      );
    }
  };

  const commitPreview = useCallback((next: PreviewData | null) => {
    setData(next);
    if (next?.status === "ready" && next.url) {
      setUrl(next.url);
      setDraft(next.url);
      setFrameLoaded(false);
    }
    if (!next) {
      setUrl("");
      setDraft("");
      setFrameLoaded(false);
    } else if (next.status !== "ready") {
      // Never leave the previous page behind a starting or failed process:
      // the address bar and the canvas should agree on what is live.
      setUrl("");
      setDraft("");
      setFrameLoaded(false);
    }
  }, []);

  const begin = useCallback(
    async (
      options: { target?: string; command?: string; cwd?: string; timeout?: number },
      seq: number,
    ) => {
      setBusy(true);
      setError("");
      setOutputOpen(false);
      try {
        const result = await apiStartPreview(workspace, options);
        if (seq !== requestSeq.current) return;
        commitPreview(result.preview);
      } catch (nextError) {
        if (seq !== requestSeq.current) return;
        setData(null);
        setUrl("");
        setError(errorText(nextError));
      } finally {
        if (seq === requestSeq.current) setBusy(false);
      }
    },
    [commitPreview, workspace],
  );

  useEffect(() => {
    if (!open || !workspace) return;
    const seq = ++requestSeq.current;
    let cancelled = false;
    setLoading(true);
    setError("");

    const run = async () => {
      let current: PreviewData | null = null;
      // A suggestion scan reads the whole workspace; it must never prevent a
      // preview that is already running from opening. Settle the two reads
      // independently and keep whichever one succeeded.
      const [previewResult, suggestionsResult] = await Promise.allSettled([
        getPreview(workspace),
        getPreviewSuggestions(workspace),
      ]);
      if (cancelled || seq !== requestSeq.current) return;
      if (suggestionsResult.status === "fulfilled") {
        setSuggestions(suggestionsResult.value);
      } else {
        setSuggestions({ files: [], commands: [] });
      }
      setPagesOpen(false);
      if (previewResult.status === "fulfilled") {
        current = previewResult.value.preview;
      } else {
        setError(errorText(previewResult.reason));
      }

      if (intent?.url) {
        const nextUrl = localUrl(intent.url);
        if (nextUrl) {
          // A card hands over only its URL. If that URL is the workspace's
          // current preview, keep the real state so a command preview is not
          // mislabeled as a static page (and keeps its entry and mode).
          const liveUrl = current?.url ? localUrl(current.url) : null;
          commitPreview(
            current && liveUrl === nextUrl
              ? current
              : FakePreviewData(workspace, nextUrl),
          );
        } else {
          setError("Previews are limited to local addresses.");
          commitPreview(current);
        }
      } else if (current) {
        commitPreview(current);
      } else {
        commitPreview(null);
      }

      if (!cancelled && seq === requestSeq.current) setLoading(false);
      if (intent?.target || intent?.command) {
        await begin(
          { target: intent.target, command: intent.command, timeout: intent.timeout ?? 30 },
          seq,
        );
      }
    };

    void run();
    return () => {
      cancelled = true;
    };
    // intentKey deliberately carries the fields that should restart a preview;
    // the object itself changes identity on every event.
  }, [open, workspace, intentKey, begin, commitPreview]);

  // A dev server can take a few seconds to print its URL. Poll while it wakes,
  // and keep a slow watch afterwards so a dead process becomes an actual error
  // instead of a silent browser failure page.
  useEffect(() => {
    if (!open || !workspace || !data) return;
    if (data.status !== "starting" && data.status !== "ready") return;
    let cancelled = false;
    const timer = window.setInterval(
      async () => {
        try {
          const next = await getPreview(workspace);
          if (cancelled) return;
          if (!next.preview) {
            commitPreview(null);
            return;
          }
          if (next.preview.status !== data.status || next.preview.url !== data.url) {
            commitPreview(next.preview);
          }
        } catch {
          // A transient read failure is not evidence that the server died.
        }
      },
      data.status === "starting" ? 700 : 3000,
    );
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [open, workspace, data?.status, data?.url, commitPreview]);

  useEffect(() => {
    if (!open) return undefined;
    previousFocus.current = document.activeElement as HTMLElement | null;
    const frame = window.requestAnimationFrame(() => closeRef.current?.focus());
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const dialog = presence.ref.current;
      if (!dialog) return;
      const nodes = Array.from(
        dialog.querySelectorAll<HTMLElement>(
          'button:not([disabled]), input:not([disabled]), iframe, [href], [tabindex]:not([tabindex="-1"])',
        ),
      ).filter((node) => node.getClientRects().length > 0);
      if (nodes.length === 0) return;
      const first = nodes[0];
      const last = nodes[nodes.length - 1];
      const active = document.activeElement;
      if (event.shiftKey && (active === first || !dialog.contains(active))) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && (active === last || !dialog.contains(active))) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("keydown", onKey);
      previousFocus.current?.focus({ preventScroll: true });
    };
  }, [open]);

  const start = async (options: {
    target?: string;
    command?: string;
    cwd?: string;
    timeout?: number;
  }) => {
    await begin(options, requestSeq.current);
  };

  const handleStop = async () => {
    if (data && !data.id) {
      // A hand-entered address has no process behind it; closing the canvas is
      // the whole stop, and must not kill an unrelated preview session.
      commitPreview(null);
      return;
    }
    setBusy(true);
    try {
      await stopPreview(workspace);
      commitPreview(null);
      setError("");
    } catch (nextError) {
      setError(errorText(nextError));
    } finally {
      setBusy(false);
    }
  };

  const handleGo = () => {
    const next = localUrl(draft);
    if (!next) {
      setError("Use a localhost address, such as http://127.0.0.1:5173.");
      return;
    }
    setError("");
    commitPreview(FakePreviewData(workspace, next));
    setReload((value) => value + 1);
  };

  const handleRetry = () => {
    if (data?.command) {
      void start({ command: data.command, cwd: data.target, timeout: 45 });
    } else if (data?.target) {
      void start({ target: data.target });
    } else {
      commitPreview(null);
    }
  };

  const modeLabel = data?.mode === "command" ? "Dev server" : data?.mode === "static" ? "Static page" : "";
  const showFrame = Boolean(url) && (!data || data.status === "ready");
  const output = data?.output?.trim() ?? "";

  if (!presence.mounted) return null;

  return (
    <div
      {...presence.presenceProps}
      ref={presence.ref}
      className="agp"
      data-size={size}
      role="complementary"
      aria-label="Live preview"
    >
      <div
        className="agp-handle"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize preview"
        onPointerDown={beginResize}
        onDoubleClick={() => {
          setDragWidth(null);
          setSize("dock");
        }}
      />
      <div className="agp-surface">
        <header className="agp-bar">
          <div className="agp-mark">
            <span className={`agp-dot${data?.status === "ready" ? " is-live" : ""}`} />
            <span className="agp-title">Preview</span>
            {modeLabel && <span className="agp-mode">{modeLabel}</span>}
          </div>

          <div className="agp-tabs" role="tablist" aria-label="Preview view">
            <button
              type="button"
              role="tab"
              aria-selected={view === "preview"}
              className={view === "preview" ? "is-on" : ""}
              onClick={() => setView("preview")}
            >
              Preview
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={view === "code"}
              className={view === "code" ? "is-on" : ""}
              disabled={!data?.entry}
              title={
                data?.entry
                  ? `Read ${data.entry}`
                  : "Start a preview to read its entry file"
              }
              onClick={() => setView("code")}
            >
              Code
            </button>
          </div>

          <div className="agp-address">
            <Icon name="globe" size={13} />
            <input
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") {
                  event.preventDefault();
                  handleGo();
                }
              }}
              aria-label="Preview address"
              placeholder="Enter a localhost address"
              spellCheck={false}
            />
            <button
              type="button"
              className="agp-icon-btn"
              aria-label="Reload preview"
              title="Reload preview"
              onClick={() => {
                setFrameLoaded(false);
                setReload((value) => value + 1);
              }}
              disabled={!url}
            >
              <Icon name="refresh" size={13} />
            </button>
          </div>

          <div className="agp-actions">
            {url && (
              <div className="agp-viewports" role="group" aria-label="Preview width">
                {VIEWPORTS.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    className={viewport === item.id ? "is-on" : ""}
                    aria-pressed={viewport === item.id}
                    onClick={() => setViewport(item.id)}
                    title={`${item.label} width`}
                  >
                    {item.label}
                  </button>
                ))}
              </div>
            )}
            {url && (
              <button
                type="button"
                className="agp-icon-btn"
                aria-label="Open in browser"
                title="Open in browser"
                onClick={() => window.open(url, "_blank", "noopener")}
              >
                <Icon name="monitor" size={14} />
              </button>
            )}
            {data && (
              <button
                type="button"
                className="agp-stop"
                onClick={() => void handleStop()}
                disabled={busy}
              >
                <Icon name="stop" size={11} />
                <span>Stop</span>
              </button>
            )}
            <button
              type="button"
              className="agp-icon-btn"
              aria-label={size === "wide" ? "Dock the preview" : "Widen the preview"}
              title={size === "wide" ? "Dock the preview" : "Widen the preview"}
              aria-pressed={size === "wide"}
              onClick={() => {
                setDragWidth(null);
                setSize(size === "wide" ? "dock" : "wide");
              }}
            >
              <Icon name="panelExpand" size={14} />
            </button>
            <button
              type="button"
              className="agp-icon-btn"
              aria-label={size === "full" ? "Exit full screen" : "Full screen preview"}
              title={size === "full" ? "Exit full screen" : "Full screen preview"}
              aria-pressed={size === "full"}
              onClick={() => {
                setDragWidth(null);
                setSize(size === "full" ? "dock" : "full");
              }}
            >
              <Icon name="maximize" size={13} />
            </button>
            <button
              ref={closeRef}
              type="button"
              className="agp-icon-btn agp-close"
              aria-label="Close preview"
              title="Close preview"
              onClick={onClose}
            >
              <Icon name="close" size={14} />
            </button>
          </div>
        </header>

        {error && (
          <div className="agp-alert" role="alert">
            <Icon name="alert" size={14} />
            <span>{error}</span>
            <button type="button" onClick={() => setError("")} aria-label="Dismiss preview error">
              <Icon name="close" size={11} />
            </button>
          </div>
        )}

        <div className="agp-stage" data-viewport={viewport}>
          {view === "code" ? (
            <div className="agp-code">
              <div className="agp-code-head">
                <span className="agp-code-path" title={code?.path || data?.entry}>
                  {code?.path || data?.entry || "No entry file"}
                </span>
                {code && <span className="agp-code-meta">{code.lines} lines</span>}
                {versions.length > 1 && (
                  <select
                    className="agp-code-version"
                    value={versionId}
                    aria-label="Preview version"
                    onChange={(event) => void chooseVersion(event.target.value)}
                  >
                    <option value="latest">Latest</option>
                    {versions.map((item, index) => (
                      <option key={item.id} value={item.id}>
                        v{versions.length - index} ·{" "}
                        {new Date(item.saved).toLocaleTimeString([], {
                          hour: "2-digit",
                          minute: "2-digit",
                        })}
                      </option>
                    ))}
                  </select>
                )}
                {code && (
                  <button
                    type="button"
                    className="agp-code-copy"
                    onClick={() => {
                      void navigator.clipboard?.writeText(code.text);
                      setCopied(true);
                      window.setTimeout(() => setCopied(false), 1400);
                    }}
                  >
                    {copied ? "Copied" : "Copy"}
                  </button>
                )}
              </div>
              {codeBusy ? (
                <div className="agp-wait" role="status">
                  <span className="agp-wait-mark">
                    <Icon name="code" size={18} />
                  </span>
                  <h2>Reading the entry file</h2>
                  <p>{data?.entry}</p>
                </div>
              ) : codeError ? (
                <div className="agp-wait is-failed" role="alert">
                  <span className="agp-wait-mark is-error">
                    <Icon name="alert" size={18} />
                  </span>
                  <h2>That file could not be read</h2>
                  <p>{codeError}</p>
                </div>
              ) : (
                <pre className="agp-code-body">{code?.text ?? ""}</pre>
              )}
            </div>
          ) : showFrame ? (
            <div className="agp-browser">
              <div className="agp-browser-top" aria-hidden="true">
                <span />
                <span />
                <span />
                <div className="agp-browser-url">{shortUrl(url)}</div>
              </div>
              <div className="agp-frame-wrap">
                {!frameLoaded && data?.status === "ready" && (
                  <div className="agp-frame-loading" role="status">
                    <span className="agp-pulse" />
                    Painting the page
                  </div>
                )}
                <iframe
                  key={`${url}-${reload}`}
                  className="agp-frame"
                  src={url}
                  title={`Live preview of ${shortUrl(url)}`}
                  onLoad={() => setFrameLoaded(true)}
                  referrerPolicy="no-referrer"
                />
              </div>
            </div>
          ) : loading ? (
            <div className="agp-wait" role="status">
              <span className="agp-wait-mark">
                <Icon name="monitor" size={20} />
              </span>
              <h2>Reading this workspace</h2>
              <p>Looking for pages and project commands.</p>
            </div>
          ) : data?.status === "starting" || busy ? (
            <div className="agp-wait" role="status">
              <span className="agp-wait-mark is-working">
                <span className="agp-orbit" />
                <Icon name="bolt" size={18} />
              </span>
              <h2>{data?.mode === "command" ? "Starting the dev server" : "Opening the page"}</h2>
              <p className="agp-wait-command">{data?.command || data?.target || "Waiting for a local address"}</p>
              {output && <pre className="agp-output">{output.slice(-1600)}</pre>}
              {!output && <p className="agp-hint">The preview appears as soon as the server answers on localhost.</p>}
            </div>
          ) : data?.status === "failed" ? (
            <div className="agp-wait is-failed" role="alert">
              <span className="agp-wait-mark is-error">
                <Icon name="alert" size={18} />
              </span>
              <h2>That preview could not start</h2>
              <p>{data.error || "The local server did not answer."}</p>
              {data.command && <p className="agp-wait-command">{data.command}</p>}
              {output && (
                <details
                  className="agp-output-details"
                  open={outputOpen}
                  onToggle={(event) => setOutputOpen((event.target as HTMLDetailsElement).open)}
                >
                  <summary>Server output</summary>
                  <pre className="agp-output">{output.slice(-3000)}</pre>
                </details>
              )}
              <div className="agp-wait-actions">
                <button type="button" className="agp-primary" onClick={handleRetry}>
                  Try again
                </button>
                <button type="button" className="agp-secondary" onClick={() => commitPreview(null)}>
                  Choose something else
                </button>
              </div>
            </div>
          ) : (
            <div className="agp-launcher">
              <div className="agp-launcher-head">
                <h2>See it running.</h2>
                <p>
                  Open a page, or run a website, app, game, or any local program on
                  localhost. It stays live while you keep working.
                </p>
              </div>

              {suggestions?.files.length ? (
                <section className="agp-source" aria-labelledby="agp-pages-title">
                  <div className="agp-source-head">
                    <h3 id="agp-pages-title">Pages</h3>
                    <div className="agp-source-meta">
                      <span>{suggestions.files.length} found</span>
                      {suggestions.files.length > PAGE_LIMIT && (
                        <button
                          type="button"
                          className="agp-source-more"
                          aria-expanded={pagesOpen}
                          onClick={() => setPagesOpen((value) => !value)}
                        >
                          {pagesOpen ? "Show fewer" : "Show all"}
                        </button>
                      )}
                    </div>
                  </div>
                  <div className="agp-source-list">
                    {(pagesOpen ? suggestions.files : suggestions.files.slice(0, PAGE_LIMIT)).map((entry, index) => (
                      <div className="agp-source-row" key={entry.path}>
                        <span className="agp-source-icon">
                          <Icon name="file" size={14} />
                        </span>
                        <span className="agp-source-copy">
                          <strong>{entry.name}</strong>
                          <span>{entry.path}</span>
                        </span>
                        {index === 0 && <span className="agp-best">Start here</span>}
                        <button
                          type="button"
                          className="agp-row-action"
                          onClick={() => void start({ target: entry.path })}
                          disabled={busy}
                        >
                          Preview
                        </button>
                      </div>
                    ))}
                  </div>
                </section>
              ) : (
                !loading && (
                  <section className="agp-source">
                    <div className="agp-source-head">
                      <h3>Pages</h3>
                    </div>
                    <p className="agp-empty-copy">
                      No HTML page here yet. Write one, or start a project command below.
                    </p>
                  </section>
                )
              )}

              {suggestions?.commands.length ? (
                <section className="agp-source" aria-labelledby="agp-commands-title">
                  <div className="agp-source-head">
                    <h3 id="agp-commands-title">Project commands</h3>
                    <span>Runs in this workspace</span>
                  </div>
                  <div className="agp-source-list">
                    {suggestions.commands.map((entry) => (
                      <div className="agp-source-row" key={entry.command}>
                        <span className="agp-source-icon is-command">
                          <Icon name="bolt" size={14} />
                        </span>
                        <span className="agp-source-copy">
                          <strong>{entry.name}</strong>
                          <code>{entry.command}</code>
                        </span>
                        <button
                          type="button"
                          className="agp-row-action"
                          onClick={() => void start({ command: entry.command, timeout: 45 })}
                          disabled={busy}
                        >
                          Start
                        </button>
                      </div>
                    ))}
                  </div>
                </section>
              ) : null}

              <form
                className="agp-custom"
                onSubmit={(event) => {
                  event.preventDefault();
                  if (custom.trim()) void start({ command: custom.trim(), timeout: 45 });
                }}
              >
                <label htmlFor="agp-custom-command">Or run a command</label>
                <div className="agp-custom-row">
                  <span className="agp-prompt" aria-hidden="true">$</span>
                  <input
                    id="agp-custom-command"
                    value={custom}
                    onChange={(event) => setCustom(event.target.value)}
                    placeholder="e.g. npm run dev"
                    spellCheck={false}
                  />
                  <button type="submit" className="agp-primary" disabled={!custom.trim() || busy}>
                    Run
                  </button>
                </div>
              </form>

              <p className="agp-launcher-foot">
                Local only. Commands run with your permissions and stop when you press Stop
                or close Dizel.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

/**
 * Chat owns its own canvas too. The transcript cards and the header button both
 * publish an intent on the preview bus; this host turns that into the same
 * full-size surface the Agent workspace uses, without leaving Chat.
 */
export function ChatPreviewHost() {
  const [open, setOpen] = useState(false);
  const [workspace, setWorkspace] = useState("");
  const [intent, setIntent] = useState<PreviewIntent | null>(null);
  const requestSeq = useRef(0);
  const nonce = useRef(0);

  const openIntent = useCallback(async (next: PreviewIntent) => {
    if (next.close) {
      setOpen(false);
      return;
    }
    const seq = ++requestSeq.current;
    let root = next.workspace?.trim() ?? "";
    if (!root) {
      try {
        root = (await getAgentWorkspace()).root?.trim() ?? "";
      } catch (error) {
        if (seq !== requestSeq.current) return;
        useChat.getState().notify(
          error instanceof Error ? error.message : "Could not read the workspace.",
        );
        return;
      }
    }
    if (seq !== requestSeq.current) return;
    if (!root) {
      useChat.getState().notify("Choose a project before opening the preview.");
      return;
    }
    setWorkspace(root);
    setIntent({ ...next, workspace: root, nonce: ++nonce.current });
    setOpen(true);
  }, []);

  useEffect(
    () =>
      subscribePreview((next) => {
        void openIntent(next);
      }),
    [openIntent],
  );

  return (
    <AgentPreviewOverlay
      open={open}
      workspace={workspace}
      intent={intent}
      onClose={() => setOpen(false)}
    />
  );
}

interface InlineProps {
  tool: ToolCall;
}

/** The small live page in the transcript, with a door into the full canvas. */
export function InlinePreview({ tool }: InlineProps) {
  const [reload, setReload] = useState(0);
  const [loaded, setLoaded] = useState(false);
  const [ended, setEnded] = useState(false);
  const src = tool.preview_url ?? "";
  const previewId = tool.preview_id ?? "";
  const workspace = tool.preview_workspace ?? "";

  // A transcript outlives a preview: the user may stop it, or start another
  // page in the same workspace. Confirm the server behind this card is still
  // the current one before claiming it is live.
  useEffect(() => {
    if (!previewId || !workspace) return undefined;
    let cancelled = false;
    const check = async () => {
      try {
        const next = await getPreview(workspace);
        if (cancelled) return;
        const preview = next.preview;
        setEnded(
          !preview ||
            preview.id !== previewId ||
            preview.url !== src ||
            preview.status === "failed",
        );
      } catch {
        // A transient read failure is not evidence that the page is gone.
      }
    };
    void check();
    const timer = window.setInterval(check, 5000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [previewId, src, workspace]);

  if (!src) return null;

  if (ended) {
    return (
      <figure className="ag-tp is-ended">
        <div className="ag-tp-bar">
          <span className="ag-tp-live is-ended">
            <span className="ag-tp-dot" />
            Ended
          </span>
          <span className="ag-tp-url" title={src}>{shortUrl(src)}</span>
        </div>
        <div className="ag-tp-ended" role="status">
          This page is no longer being served.
        </div>
      </figure>
    );
  }

  return (
    <figure className="ag-tp">
      <div className="ag-tp-bar">
        <span className="ag-tp-live">
          <span className="ag-tp-dot" />
          Live
        </span>
        <span className="ag-tp-url" title={src}>{shortUrl(src)}</span>
        <button
          type="button"
          className="ag-tp-button"
          onClick={() => {
            setLoaded(false);
            setReload((value) => value + 1);
          }}
          aria-label="Reload inline preview"
          title="Reload"
        >
          <Icon name="refresh" size={12} />
        </button>
        <button
          type="button"
          className="ag-tp-button is-expand"
          onClick={() => {
            const opened = requestPreview({ workspace: tool.preview_workspace, url: src });
            if (!opened) void window.dizel?.openExternal(src);
          }}
        >
          <Icon name="maximize" size={12} />
          Open
        </button>
      </div>
      <div className="ag-tp-view">
        {!loaded && (
          <span className="ag-tp-loading" role="status">
            <span className="agp-pulse" />
            Loading
          </span>
        )}
        <iframe
          key={reload}
          src={src}
          title={`Inline preview of ${shortUrl(src)}`}
          onLoad={() => setLoaded(true)}
          referrerPolicy="no-referrer"
        />
      </div>
    </figure>
  );
}
