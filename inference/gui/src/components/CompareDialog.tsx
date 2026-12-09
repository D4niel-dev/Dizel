import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";

import { useChat } from "../store/chatStore";
import type { CompareDialogState } from "../store/chatStore";
import type { Message } from "../types";
import { listProviderModels, listProviders } from "../services/api";
import type { ProviderInfo } from "../types";
import { Icon } from "./Icon";

export interface CompareDialogProps {
  state: CompareDialogState;
  onClose: () => void;
}

/** Time and duration, so two replies are distinguishable beyond their index. */
function stamp(version: Message): string {
  const parts: string[] = [];
  if (version.createdAt) {
    parts.push(
      new Date(version.createdAt).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
    );
  }
  if (version.durationMs && version.durationMs > 200) {
    parts.push(`${(version.durationMs / 1000).toFixed(1)}s`);
  }
  return parts.join(" · ");
}

export function CompareDialog({ state, onClose }: CompareDialogProps) {
  const showSibling = useChat((s) => s.showSibling);
  const comparison = useChat((s) => s.comparison);
  const runComparison = useChat((s) => s.runComparison);
  const clearComparison = useChat((s) => s.clearComparison);
  const adoptComparison = useChat((s) => s.adoptComparison);

  const [pickerOpen, setPickerOpen] = useState(false);
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [slug, setSlug] = useState("");
  const [models, setModels] = useState<{ id: string; name: string }[]>([]);
  const [model, setModel] = useState("");
  const [loadingModels, setLoadingModels] = useState(false);

  const use = (index: number) => {
    const delta = index - state.currentIndex;
    if (delta !== 0) showSibling(state.messageId, delta);
    onClose();
  };

  useEffect(() => {
    if (!pickerOpen || providers.length > 0) return;
    void listProviders()
      .then((list) => {
        const usable = list.filter((p) => p.slug !== "local" && (p.configured || p.slug === "ollama"));
        setProviders(usable);
        setSlug((current) => current || usable[0]?.slug || "");
      })
      .catch(() => setProviders([]));
  }, [pickerOpen, providers.length]);

  useEffect(() => {
    if (!slug) return;
    setLoadingModels(true);
    setModels([]);
    setModel("");
    void listProviderModels(slug)
      .then((result) => {
        setModels(result.models);
        setModel(result.models[0]?.id ?? "");
      })
      .catch(() => setModels([]))
      .finally(() => setLoadingModels(false));
  }, [slug]);

  const running = comparison?.status === "running";

  return (
    <>
      <header className="compare-head">
        <span className="compare-mark" aria-hidden="true">
          <Icon name="compare" size={16} />
        </span>
        <div className="compare-heading">
          <h2>Compare versions</h2>
          <p>Replies to the same prompt. The highlighted one is live.</p>
        </div>
        <button className="modal-x" onClick={onClose} aria-label="Close compare">
          <Icon name="close" size={14} />
        </button>
      </header>

      <div className="compare-columns">
        {state.versions.map((version, index) => {
          const current = index === state.currentIndex;
          return (
            <section
              className={current ? "compare-col is-current" : "compare-col"}
              key={version.id}
              aria-current={current ? "true" : undefined}
            >
              <div className="compare-col-head">
                <span className="compare-badge">v{index + 1}</span>
                <span className="compare-stamp">{stamp(version)}</span>
                {current && <span className="compare-current-tag">Current</span>}
              </div>
              <div className="compare-col-body md">
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  rehypePlugins={[rehypeHighlight]}
                >
                  {version.content}
                </ReactMarkdown>
              </div>
              <div className="compare-col-foot">
                {version.tools && version.tools.length > 0 && (
                  <span className="compare-tools">
                    {version.tools.length} tool call
                    {version.tools.length === 1 ? "" : "s"}
                  </span>
                )}
                <span className="spacer" />
                {current ? (
                  <span className="compare-in-use">
                    <Icon name="check" size={12} /> In use
                  </span>
                ) : (
                  <button className="btn primary compare-use" onClick={() => use(index)}>
                    Use this version
                  </button>
                )}
              </div>
            </section>
          );
        })}

        {comparison && (
          <section className="compare-col is-extra" aria-label="Compared model">
            <div className="compare-col-head">
              <span className="compare-badge is-extra">{comparison.provider}</span>
              <span className="compare-stamp">{comparison.model}</span>
              {comparison.status === "done" && (
                <span className="compare-current-tag">
                  {(comparison.elapsedMs / 1000).toFixed(1)}s
                </span>
              )}
            </div>
            <div className="compare-col-body md">
              {comparison.status === "running" && (
                <div className="compare-skeleton" role="status" aria-label="Waiting for the model">
                  <span />
                  <span />
                  <span />
                </div>
              )}
              {comparison.status === "error" && (
                <div className="compare-error">
                  <p>{comparison.error}</p>
                  <button
                    className="btn ghost"
                    onClick={() => void runComparison(comparison.provider, comparison.model)}
                  >
                    Retry
                  </button>
                </div>
              )}
              {comparison.status === "done" && (
                <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeHighlight]}>
                  {comparison.text}
                </ReactMarkdown>
              )}
            </div>
            <div className="compare-col-foot">
              <span className="spacer" />
              <button className="btn ghost" onClick={clearComparison} disabled={running}>
                Dismiss
              </button>
              {comparison.status === "done" && (
                <button
                  className="btn primary compare-use"
                  onClick={() => {
                    adoptComparison();
                    onClose();
                  }}
                >
                  Use this version
                </button>
              )}
            </div>
          </section>
        )}
      </div>

      {pickerOpen && (
        <div className="compare-picker">
          <select
            className="set-select"
            value={slug}
            aria-label="Compare with provider"
            onChange={(event) => setSlug(event.target.value)}
            disabled={providers.length === 0}
          >
            {providers.length === 0 && <option value="">No provider available</option>}
            {providers.map((provider) => (
              <option key={provider.slug} value={provider.slug}>
                {provider.name}
              </option>
            ))}
          </select>
          <select
            className="set-select"
            value={model}
            aria-label="Compare with model"
            onChange={(event) => setModel(event.target.value)}
            disabled={models.length === 0}
          >
            {models.length === 0 && (
              <option value="">{loadingModels ? "Loading models…" : "No models"}</option>
            )}
            {models.map((entry) => (
              <option key={entry.id} value={entry.id}>
                {entry.name}
              </option>
            ))}
          </select>
          <button
            className="btn primary"
            disabled={!slug || !model || running}
            onClick={() => void runComparison(slug, model)}
          >
            {running ? "Running…" : "Run"}
          </button>
        </div>
      )}

      <footer className="compare-foot">
        <span className="compare-hint">
          Switching replaces the reply in this chat. A compared model is a second opinion only.
        </span>
        <span className="spacer" />
        <button
          className="btn ghost"
          onClick={() => setPickerOpen((open) => !open)}
          aria-expanded={pickerOpen}
        >
          Compare with another model…
        </button>
        <button className="btn ghost" onClick={onClose}>
          Close
        </button>
      </footer>
    </>
  );
}
