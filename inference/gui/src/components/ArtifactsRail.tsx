import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";

import { usePresence } from "../hooks/usePresence";
import { Icon } from "./Icon";
import { kindOf } from "./attachmentMeta";
import { useChat } from "../store/chatStore";
import {
  artifactVerb,
  collectArtifacts,
  fileName,
  relativeTime,
  type CodeArtifact,
  type FileArtifact,
} from "../services/artifacts";

const ToolDetail = lazy(() =>
  import("./ToolDetailPanel").then((module) => ({ default: module.ToolDetailPanel })),
);
const CodeDetail = lazy(() =>
  import("./ToolDetailPanel").then((module) => ({ default: module.CodeView })),
);

const MIN_WIDTH = 320;
const MAX_WIDTH = 760;
const WIDTH_KEY = "dizel.artifactsWidth";
const FILE_LIMIT = 6;
const CODE_LIMIT = 4;

function countLabel(count: number, singular: string, plural: string): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

function CopyButton({ value, label }: { value: string; label: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1400);
    } catch {
      /* clipboard unavailable */
    }
  };
  return (
    <button
      className="art-tool"
      onClick={() => void copy()}
      title={copied ? "Copied" : label}
      aria-label={label}
    >
      <Icon name={copied ? "check" : "copy"} size={12} />
    </button>
  );
}

function FileRow({ artifact, now }: { artifact: FileArtifact; now: number }) {
  const [open, setOpen] = useState(false);
  const body = usePresence<HTMLDivElement>(open, { enterMs: 180, exitMs: 190 });
  const kind = kindOf(artifact.path);
  const tool = artifact.tool;
  const added = tool.additions ?? 0;
  const removed = tool.deletions ?? 0;

  return (
    <li className={open ? "art-row is-open" : "art-row"}>
      <div className="art-row-head">
        <button
          className="art-row-toggle"
          aria-expanded={open}
          onClick={() => setOpen((value) => !value)}
        >
          <span className={`art-kind is-${tool.status}`}>
            <Icon name={kind.icon} size={13} />
          </span>
          <span className="art-row-text">
            <span className="art-row-name" title={artifact.path}>
              {fileName(artifact.path)}
            </span>
            <span className="art-row-meta">
              {artifactVerb(tool)} · {relativeTime(artifact.createdAt, now)}
            </span>
          </span>
          {(added > 0 || removed > 0) && (
            <span className="art-stats">
              {added > 0 && <span className="is-add">+{added}</span>}
              {removed > 0 && <span className="is-del">−{removed}</span>}
            </span>
          )}
          <Icon name={open ? "chevronUp" : "chevronDown"} size={12} />
        </button>
        <button
          type="button"
          className="art-row-open"
          onClick={() => void window.dizel?.openPath(artifact.path)}
          title="Open file"
          aria-label={`Open ${fileName(artifact.path)}`}
        >
          Open
        </button>
      </div>
      {body.mounted && (
        <div {...body.presenceProps} ref={body.ref} className="art-row-body">
          <Suspense fallback={<div className="panel-loading" role="status">Loading diff…</div>}>
            <ToolDetail tool={tool} />
          </Suspense>
        </div>
      )}
    </li>
  );
}

function CodeCard({ artifact }: { artifact: CodeArtifact }) {
  const [open, setOpen] = useState(false);
  const body = usePresence<HTMLDivElement>(open, { enterMs: 180, exitMs: 190 });
  const lines = artifact.code.split("\n").length;
  const firstLine = artifact.code.split("\n").find((line) => line.trim()) ?? "";

  return (
    <li className={open ? "art-code is-open" : "art-code"}>
      <div className="art-code-head">
        <button
          className="art-code-toggle"
          aria-expanded={open}
          onClick={() => setOpen((value) => !value)}
        >
          <span className="art-code-lang">{artifact.language}</span>
          <span className="art-code-folded" title={firstLine}>
            {firstLine.trim()}
          </span>
          <span className="art-code-count">{lines} ln</span>
          <Icon name={open ? "chevronUp" : "chevronDown"} size={12} />
        </button>
        <CopyButton value={artifact.code} label="Copy block" />
      </div>
      {body.mounted && (
        <div {...body.presenceProps} ref={body.ref} className="art-code-body">
          <Suspense fallback={<div className="panel-loading" role="status">Loading code…</div>}>
            <CodeDetail
              code={artifact.code}
              path={artifact.language === "text" ? undefined : `snippet.${artifact.language}`}
            />
          </Suspense>
        </div>
      )}
    </li>
  );
}

/**
 * What this conversation produced.
 *
 * The desktop app had no answer to "where did that file go": a write, an edit
 * and a diff were each buried in the turn that caused them, and a code block
 * was only ever in the middle of a wall of prose. This rail collects them, so
 * the terminal's Ctrl+A has an equivalent here.
 */
export function ArtifactsRail() {
  const open = useChat((s) => s.artifactsOpen);
  const close = useChat((s) => s.closeArtifacts);
  const messages = useChat((s) => s.messages);
  const presence = usePresence<HTMLElement>(open, { enterMs: 260, exitMs: 190 });
  const [filesExpanded, setFilesExpanded] = useState(false);
  const [codeExpanded, setCodeExpanded] = useState(false);
  const [width, setWidth] = useState(() => {
    const stored = Number(localStorage.getItem(WIDTH_KEY));
    return stored >= MIN_WIDTH && stored <= MAX_WIDTH ? stored : 360;
  });
  const [now, setNow] = useState(Date.now());
  const dragRef = useRef<{ startX: number; startWidth: number } | null>(null);

  const artifacts = useMemo(() => collectArtifacts(messages), [messages]);
  const files = artifacts.files;
  const code = artifacts.code;
  const total = files.length + code.length;

  // Relative times age while the panel is open; a minute is fine.
  useEffect(() => {
    if (!open) return undefined;
    const id = window.setInterval(() => setNow(Date.now()), 60_000);
    return () => window.clearInterval(id);
  }, [open]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open, close]);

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
    localStorage.setItem(WIDTH_KEY, String(width));
  }, [width]);

  if (!presence.mounted) return null;

  const shownFiles = filesExpanded ? files : files.slice(0, FILE_LIMIT);
  const shownCode = codeExpanded ? code : code.slice(0, CODE_LIMIT);

  return (
    <aside
      {...presence.presenceProps}
      ref={presence.ref}
      className="art-panel"
      style={{ flexBasis: width }}
      aria-label="Artifacts produced in this conversation"
    >
      <div
        className="att-resize"
        onMouseDown={(event) => {
          dragRef.current = { startX: event.clientX, startWidth: width };
          document.body.classList.add("is-resizing-panel");
          event.preventDefault();
        }}
        role="separator"
        aria-label="Resize artifacts"
      />

      <header className="art-head">
        <div className="art-head-copy">
          <span className="art-title">
            Artifacts
            <span className="art-count">{total}</span>
          </span>
          <span className="art-sub">
            {total > 0
              ? `${countLabel(files.length, "file", "files")} · ${countLabel(code.length, "snippet", "snippets")}`
              : "Files and code from this chat"}
          </span>
        </div>
        <button className="modal-x" onClick={close} aria-label="Close artifacts">
          <Icon name="close" size={13} />
        </button>
      </header>

      <div className="art-body">
        {total === 0 ? (
          <div className="art-empty">
            <div className="art-empty-intro">
              <span className="art-empty-mark" aria-hidden="true">
                <Icon name="archive" size={15} />
              </span>
              <div>
                <strong>Nothing captured yet</strong>
                <span>Write a file or ask for a code block; it lands here with its diff.</span>
              </div>
            </div>
            <div className="art-empty-guide" aria-label="What appears here">
              <div>
                <span className="art-empty-icon" aria-hidden="true">
                  <Icon name="file" size={13} />
                </span>
                <div>
                  <strong>Files &amp; edits</strong>
                  <small>Writes, edits, and deletes, with the patch Dizel applied.</small>
                </div>
              </div>
              <div>
                <span className="art-empty-icon" aria-hidden="true">
                  <Icon name="code" size={13} />
                </span>
                <div>
                  <strong>Code from replies</strong>
                  <small>Fenced blocks longer than a single line.</small>
                </div>
              </div>
            </div>
            <button
              type="button"
              className="art-empty-link"
              onClick={() => {
                close();
                useChat.getState().setSurface("agent");
              }}
            >
              <Icon name="folder" size={13} />
              Browse the workspace in Agent
              <Icon name="chevronRight" size={11} />
            </button>
          </div>
        ) : (
          <div className="art-groups">
            {files.length > 0 && (
              <section className="art-group" aria-label="Files">
                <div className="art-group-head">
                  <h2>Files</h2>
                  <span>{files.length}</span>
                </div>
                <ul className="art-list">
                  {shownFiles.map((artifact) => (
                    <FileRow artifact={artifact} now={now} key={artifact.key} />
                  ))}
                </ul>
                {files.length > FILE_LIMIT && (
                  <button
                    type="button"
                    className="art-more"
                    aria-expanded={filesExpanded}
                    onClick={() => setFilesExpanded((value) => !value)}
                  >
                    {filesExpanded ? "Show fewer" : `Show ${files.length - FILE_LIMIT} more`}
                    <Icon name={filesExpanded ? "chevronUp" : "chevronDown"} size={11} />
                  </button>
                )}
              </section>
            )}
            {code.length > 0 && (
              <section className="art-group" aria-label="Code">
                <div className="art-group-head">
                  <h2>Code</h2>
                  <span>{code.length}</span>
                </div>
                <ul className="art-list">
                  {shownCode.map((artifact) => (
                    <CodeCard artifact={artifact} key={artifact.key} />
                  ))}
                </ul>
                {code.length > CODE_LIMIT && (
                  <button
                    type="button"
                    className="art-more"
                    aria-expanded={codeExpanded}
                    onClick={() => setCodeExpanded((value) => !value)}
                  >
                    {codeExpanded ? "Show fewer" : `Show ${code.length - CODE_LIMIT} more`}
                    <Icon name={codeExpanded ? "chevronUp" : "chevronDown"} size={11} />
                  </button>
                )}
              </section>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
