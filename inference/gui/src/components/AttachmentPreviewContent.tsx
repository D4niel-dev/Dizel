import { useEffect, useMemo, useRef, useState } from "react";
import hljs from "highlight.js/lib/common";

import { Icon } from "./Icon";
import type { UsePresenceResult } from "../hooks/usePresence";
import { useChat } from "../store/chatStore";
import { formatBytes, kindOf } from "./attachmentMeta";

/** A NUL byte in the first block is the usual "this is not text" tell. */
function looksBinary(text: string): boolean {
  return text.slice(0, 2000).includes("\u0000");
}

const MIN_WIDTH = 300;
const MAX_WIDTH = 720;

/**
 * The side panel for one attached file.
 *
 * A file attached to a prompt is folded into the text the model receives, so by
 * the time you are reading the transcript the contents are gone from view. This
 * is where they come back: the exact text that was sent, not a re-read of the
 * file from disk — the file may have changed since.
 */
export function AttachmentPreviewContent({
  presence,
}: {
  presence: UsePresenceResult<HTMLDivElement>;
}) {
  const previewRequest = useChat((s) => s.preview);
  const open = Boolean(previewRequest);
  const lastPreview = useRef(previewRequest);
  if (previewRequest) lastPreview.current = previewRequest;
  const preview = previewRequest ?? lastPreview.current;
  const setPreview = useChat((s) => s.setPreview);
  // Images reach provider models that can read them; the note has to match.
  const visionReady = useChat((s) => s.status?.model_info?.vision === true);

  const [wrap, setWrap] = useState(false);
  const [copied, setCopied] = useState<"content" | "path" | null>(null);
  const [width, setWidth] = useState(() => {
    const stored = Number(localStorage.getItem("dizel.panelWidth"));
    return stored >= MIN_WIDTH && stored <= MAX_WIDTH ? stored : 380;
  });
  const [zoom, setZoom] = useState<number | null>(null);
  const [dimensions, setDimensions] = useState<{ w: number; h: number } | null>(null);

  const bodyRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{ startX: number; startWidth: number } | null>(null);

  // A new file starts fresh: no leftover zoom or scroll from the last one.
  useEffect(() => {
    setZoom(null);
    setDimensions(null);
    setWrap(false);
    if (bodyRef.current) bodyRef.current.scrollTop = 0;
  }, [preview?.id]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setPreview(null);
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open, setPreview]);

  // Drag the left edge to resize. Persisted so the panel keeps its width.
  useEffect(() => {
    const onMove = (event: MouseEvent) => {
      const drag = dragRef.current;
      if (!drag) return;
      setWidth(
        Math.min(
          MAX_WIDTH,
          Math.max(MIN_WIDTH, drag.startWidth + (drag.startX - event.clientX)),
        ),
      );
    };
    const onUp = () => {
      if (!dragRef.current) return;
      dragRef.current = null;
      document.body.classList.remove("is-resizing-panel");
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, []);

  useEffect(() => {
    localStorage.setItem("dizel.panelWidth", String(width));
  }, [width]);

  const kind = preview ? kindOf(preview.name) : null;
  const isImage = Boolean(preview?.previewUrl);

  const lines = useMemo(
    () => (preview && !isImage ? (preview.content || "").split("\n") : []),
    [preview, isImage],
  );

  const highlighted = useMemo(() => {
    if (!preview || isImage || !kind?.lang) return null;
    const text = preview.content ?? "";
    if (!text || looksBinary(text)) return null;
    try {
      if (!hljs.getLanguage(kind.lang)) return null;
      return hljs.highlight(text, { language: kind.lang, ignoreIllegals: true }).value;
    } catch {
      return null;
    }
  }, [preview, isImage, kind?.lang]);

  if (!preview || !kind) return null;

  const binary = !isImage && looksBinary(preview.content ?? "");

  const copy = async (value: string, which: "content" | "path") => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(which);
      window.setTimeout(() => setCopied(null), 1400);
    } catch {
      /* clipboard unavailable */
    }
  };

  const stepZoom = (delta: number) =>
    setZoom((current) => {
      const base = current ?? 1;
      return Math.min(4, Math.max(0.25, Math.round((base + delta) * 100) / 100));
    });

  return (
    <aside
      {...presence.presenceProps}
      ref={presence.ref}
      className="att-panel"
      style={{ flexBasis: width }}
      aria-label={`Preview of ${preview.name}`}
    >
      <div
        className="att-resize"
        onMouseDown={(event) => {
          dragRef.current = { startX: event.clientX, startWidth: width };
          document.body.classList.add("is-resizing-panel");
          event.preventDefault();
        }}
        role="separator"
        aria-label="Resize preview"
      />

      <header className="att-panel-head">
        <span className={`att-kind is-${isImage ? "image" : binary ? "binary" : "text"}`}>
          <Icon name={kind.icon} size={13} />
        </span>

        <div className="att-panel-title">
          <span className="att-panel-name" title={preview.path}>
            {preview.name}
          </span>
          <span className="att-panel-meta">
            {kind.label} · {formatBytes(preview.size)}
            {isImage
              ? dimensions
                ? ` · ${dimensions.w}×${dimensions.h}`
                : ""
              : ` · ${lines.length} ${lines.length === 1 ? "line" : "lines"}`}
            {preview.truncated ? " · truncated" : ""}
          </span>
        </div>

        <div className="att-panel-tools">
          {!isImage && !binary && (
            <button
              className={wrap ? "att-tool is-on" : "att-tool"}
              onClick={() => setWrap((value) => !value)}
              title={wrap ? "Stop wrapping long lines" : "Wrap long lines"}
            >
              <Icon name="panel" size={12} />
            </button>
          )}
          <button
            className="att-tool"
            onClick={() => void copy(preview.path, "path")}
            title="Copy file path"
          >
            <Icon name={copied === "path" ? "check" : "folder"} size={12} />
          </button>
          <button
            className="att-tool"
            onClick={() => void window.dizel?.revealInFolder(preview.path)}
            title="Show in folder"
          >
            <Icon name="search" size={12} />
          </button>
          <button
            className="att-tool"
            onClick={() => void window.dizel?.openPath(preview.path)}
            title="Open in its default app"
          >
            <Icon name="compose" size={12} />
          </button>
          <button
            className="modal-x"
            onClick={() => setPreview(null)}
            aria-label="Close preview"
          >
            <Icon name="close" size={13} />
          </button>
        </div>
      </header>

      <div className="att-panel-body-wrap" ref={bodyRef}>
        {isImage ? (
          <div className="att-image-stage">
            <img
              src={preview.previewUrl}
              alt={preview.name}
              style={zoom ? { width: `${Math.round(zoom * 100)}%` } : undefined}
              onLoad={(event) =>
                setDimensions({
                  w: event.currentTarget.naturalWidth,
                  h: event.currentTarget.naturalHeight,
                })
              }
            />
          </div>
        ) : binary ? (
          <div className="att-empty">
            <Icon name="alert" size={16} />
            <strong>Binary file</strong>
            <span>There is no text preview for this type.</span>
          </div>
        ) : (
          <div className={wrap ? "att-code-wrap is-wrapped" : "att-code-wrap"}>
            {!wrap && (
              <div className="att-gutter" aria-hidden="true">
                {lines.map((_, index) => (
                  <span key={index}>{index + 1}</span>
                ))}
              </div>
            )}
            <pre className="att-code">
              {highlighted ? (
                <code
                  className="hljs"
                  // hljs escapes the source before adding its own spans, so this
                  // is its output rather than the raw file.
                  dangerouslySetInnerHTML={{ __html: highlighted }}
                />
              ) : (
                <code>{preview.content || "(empty file)"}</code>
              )}
            </pre>
          </div>
        )}
      </div>

      {isImage ? (
        <footer className="att-zoom-bar">
          <button className="att-tool" onClick={() => stepZoom(-0.25)} title="Zoom out">
            <Icon name="minimize" size={12} />
          </button>
          <span className="att-zoom-value">
            {zoom ? `${Math.round(zoom * 100)}%` : "Fit"}
          </span>
          <button className="att-tool" onClick={() => stepZoom(0.25)} title="Zoom in">
            <Icon name="plus" size={12} />
          </button>
          <button className="att-tool" onClick={() => setZoom(null)} title="Fit to panel">
            <Icon name="maximize" size={12} />
          </button>
          <span className="spacer" />
          <span className="att-zoom-note">
            {visionReady
              ? "Sent to the model as an image."
              : "This model can't read images."}
          </span>
        </footer>
      ) : (
        <footer className="att-panel-foot">
          <span>
            {binary
              ? "Not text, so the model received a note rather than the contents."
              : preview.truncated
                ? "Only the first part was sent — the model saw this much."
                : `${lines.length} lines sent to the model.`}
          </span>
          <button
            className="att-foot-copy"
            onClick={() => void copy(preview.content, "content")}
            disabled={binary}
          >
            <Icon name={copied === "content" ? "check" : "copy"} size={11} />
            {copied === "content" ? "Copied" : "Copy"}
          </button>
        </footer>
      )}
    </aside>
  );
}
