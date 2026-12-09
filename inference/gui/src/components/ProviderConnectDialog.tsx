import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import * as api from "../services/api";
import { useChat } from "../store/chatStore";
import type { ProviderInfo } from "../types";
import { Icon } from "./Icon";
import { Overlay } from "./Overlay";
import { ProviderAvatar } from "./ProviderAvatar";
import { formatWindow } from "../services/model";

/**
 * Connect one provider and pick its model in a single surface.
 *
 * Settings used to do this inline: a card per provider, then a key field, then
 * a `<select>` of models — and the model you actually wanted was usually found
 * in the composer's picker instead. This dialog keeps the two halves together:
 * what the provider needs on the left, everything it offers on the right.
 */

/** OpenAI-compatible endpoints worth naming, for the Custom card. */
const CUSTOM_PRESETS: { name: string; url: string }[] = [
  { name: "OpenRouter", url: "https://openrouter.ai/api/v1" },
  { name: "DeepSeek", url: "https://api.deepseek.com/v1" },
  { name: "Together AI", url: "https://api.together.xyz/v1" },
  { name: "Fireworks AI", url: "https://api.fireworks.ai/inference/v1" },
  { name: "Perplexity", url: "https://api.perplexity.ai" },
  { name: "DeepInfra", url: "https://api.deepinfra.com/v1/openai" },
  { name: "Cerebras", url: "https://api.cerebras.ai/v1" },
  { name: "Hyperbolic", url: "https://api.hyperbolic.xyz/v1" },
  { name: "Novita AI", url: "https://api.novita.ai/v3/openai" },
  { name: "SambaNova", url: "https://api.sambanova.ai/v1" },
  { name: "LM Studio (local)", url: "http://localhost:1234/v1" },
  { name: "vLLM (local)", url: "http://localhost:8000/v1" },
];

interface Props {
  provider: ProviderInfo | null;
  onClose: () => void;
  /** Fired after a successful connect so Settings can refresh its cards. */
  onConnected: () => void;
}

export function ProviderConnectDialog({ provider, onClose, onConnected }: Props) {
  const [key, setKey] = useState("");
  const [url, setUrl] = useState("");
  const [customName, setCustomName] = useState("");
  const [model, setModel] = useState("");
  const [models, setModels] = useState<{ id: string; name: string; context_length?: number }[]>([]);
  const [filter, setFilter] = useState("");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [stored, setStored] = useState(false);
  const filterRef = useRef<HTMLInputElement>(null);

  const slug = provider?.slug ?? "";
  const isCustom = slug === "custom";
  const isOllama = slug === "ollama";
  const needsKey = Boolean(provider?.requires_key);

  const requestModels = useCallback(
    async (nextKey: string, nextModel: string) => {
      if (!slug) return;
      setLoading(true);
      setError("");
      setNotice("");
      try {
        // The list endpoint reads the key the backend has on file, so a new key
        // or base URL has to be stored first — but *stored*, not activated.
        // Merely opening a provider's dialog must not switch the app to it.
        await api.setProviderKey(
          slug,
          nextKey,
          nextModel,
          isCustom
            ? { name: customName.trim() || "Custom Provider", url: url.trim() }
            : undefined,
          false,
        );
        const found = await api.listProviderModels(slug);
        setModels(found.models);
        setStored(true);
        onConnected();
        if (found.models.length === 0) {
          setNotice("This provider listed no models.");
        }
      } catch (problem) {
        setModels([]);
        setError((problem as Error).message);
      } finally {
        setLoading(false);
      }
    },
    [slug, isCustom, customName, url, onConnected],
  );

  // Opening a provider that already works should show its models, not an empty
  // list that makes the reader press a button to see what they have.
  useEffect(() => {
    if (!provider) return;
    setKey("");
    setModel(provider.model ?? "");
    setModels([]);
    setFilter("");
    setError("");
    setNotice("");
    setStored(false);
    setCustomName(isCustom ? "" : "");
    setUrl(isOllama ? "http://localhost:11434" : "");
    if (provider.configured || isOllama) {
      void requestModels("", provider.model ?? "");
    }
    // `requestModels` closes over the fields this effect just reset; running it
    // once per opened provider is the intent.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [provider?.slug]);

  const visible = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    if (!needle) return models;
    return models.filter((item) => item.id.toLowerCase().includes(needle));
  }, [models, filter]);

  const connect = async () => {
    if (!provider || !model) return;
    setSaving(true);
    setError("");
    // The welcome screen says "Connecting to <provider>" while the switch and
    // the status refresh land, instead of leaving the old model's name up.
    useChat.getState().setConnecting({ provider: provider.name, model });
    try {
      await api.setProviderKey(
        slug,
        key,
        model,
        isCustom ? { name: customName.trim() || "Custom Provider", url: url.trim() } : undefined,
      );
      onConnected();
      onClose();
      window.setTimeout(() => useChat.getState().setConnecting(null), 700);
    } catch (problem) {
      useChat.getState().setConnecting(null);
      setError((problem as Error).message);
    } finally {
      setSaving(false);
    }
  };

  const hasKey = Boolean(key.trim()) || Boolean(provider?.configured) || stored;
  const canRequest =
    Boolean(provider) && (!needsKey || hasKey) && (!isCustom || Boolean(url.trim()));

  return (
    <Overlay
      open={Boolean(provider)}
      onClose={onClose}
      label={`Connect ${provider?.name ?? "provider"}`}
      className="modal provider-connect"
      // Land on the first thing the provider needs; the filter is the fallback
      // for a provider that needs nothing (it already has its key).
      initialFocus={() =>
        document.querySelector<HTMLInputElement>(".pcd-field .set-input") ??
        filterRef.current
      }
    >
      <header className="modal-head pcd-head">
        <ProviderAvatar avatar={provider?.avatar} logo={slug === "local"} size={22} />
        <div className="pcd-head-text">
          <h2>{provider?.name}</h2>
          <span>
            {isOllama
              ? "Models come from your local Ollama daemon."
              : isCustom
                ? "Any OpenAI-compatible endpoint. Pick a name to prefill it."
                : "Paste a key, then choose the model this app should use."}
          </span>
        </div>
        <button className="modal-x" onClick={onClose} aria-label="Close">
          <Icon name="close" size={14} />
        </button>
      </header>

      <div className="pcd-body">
        <div className="pcd-form">
          {isCustom && (
            <>
              <label className="pcd-field">
                <span>Provider</span>
                <select
                  className="set-select"
                  value={CUSTOM_PRESETS.find((preset) => preset.url === url)?.name ?? ""}
                  onChange={(event) => {
                    const preset = CUSTOM_PRESETS.find((item) => item.name === event.target.value);
                    if (!preset) return;
                    setCustomName(preset.name);
                    setUrl(preset.url);
                  }}
                >
                  <option value="">Choose a provider…</option>
                  {CUSTOM_PRESETS.map((preset) => (
                    <option key={preset.name} value={preset.name}>
                      {preset.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="pcd-field">
                <span>Name</span>
                <input
                  className="set-input"
                  value={customName}
                  onChange={(event) => setCustomName(event.target.value)}
                  placeholder="OpenRouter"
                  spellCheck={false}
                />
              </label>
              <label className="pcd-field">
                <span>Base URL</span>
                <input
                  className="set-input"
                  value={url}
                  onChange={(event) => setUrl(event.target.value)}
                  placeholder="https://openrouter.ai/api/v1"
                  spellCheck={false}
                />
              </label>
            </>
          )}

          {isOllama && (
            <label className="pcd-field">
              <span>Server</span>
              <input
                className="set-input"
                value={url}
                onChange={(event) => setUrl(event.target.value)}
                placeholder="http://localhost:11434"
                spellCheck={false}
              />
            </label>
          )}

          {needsKey && (
            <label className="pcd-field">
              <span>API key</span>
              <input
                className="set-input"
                type="password"
                value={key}
                onChange={(event) => setKey(event.target.value)}
                placeholder={provider?.configured ? "Saved — leave blank to keep it" : "sk-…"}
                spellCheck={false}
              />
            </label>
          )}

          <button
            type="button"
            className="btn small pcd-request"
            onClick={() => void requestModels(key, model)}
            disabled={!canRequest || loading}
          >
            <Icon name="refresh" size={13} />
            {loading ? "Requesting…" : models.length > 0 ? "Request models again" : "Request models"}
          </button>

          {error ? (
            <p className="pcd-note is-error" role="alert">
              {error}
            </p>
          ) : notice ? (
            <p className="pcd-note">{notice}</p>
          ) : (
            <p className="pcd-note">
              {needsKey && !hasKey
                ? "A key is needed before this provider will list its models."
                : "The list comes from the provider itself, so it is never stale."}
            </p>
          )}

          {/* Pinned to the bottom of the column: what state this provider is
              in right now, so the form is not a blank wall under the fields. */}
          <div className={"pcd-status" + (provider?.active || stored ? " is-on" : "")}>
            <span className="pcd-status-dot" aria-hidden="true" />
            <span>
              {provider?.active
                ? "Connected"
                : provider?.configured || stored
                  ? "Saved, not active"
                  : "Not connected"}
            </span>
            {provider?.active && provider.model ? (
              <code title={provider.model}>{provider.model}</code>
            ) : null}
          </div>
        </div>

        <div className="pcd-models">
          <div className="pcd-models-head">
            <span>Models</span>
            <b>{models.length || ""}</b>
            <span className="pcd-models-gap" />
            <label className="pcd-search">
              <Icon name="search" size={12} />
              <input
                ref={filterRef}
                className="pcd-filter"
                value={filter}
                onChange={(event) => setFilter(event.target.value)}
                placeholder="Filter models"
                spellCheck={false}
                aria-label="Filter models"
              />
            </label>
          </div>

          <div className="pcd-model-list" role="listbox" aria-label="Models">
            {loading && models.length === 0 && (
              <div className="pcd-placeholder">
                <span className="mini-spin" />
                Asking {provider?.name} for its models…
              </div>
            )}
            {!loading && models.length === 0 && (
              <div className="pcd-placeholder">
                <Icon name="sparkles" size={16} />
                {needsKey && !hasKey
                  ? "Add a key, then request the model list."
                  : "No models listed yet."}
              </div>
            )}
            {!loading && models.length > 0 && visible.length === 0 && (
              <div className="pcd-placeholder">
                <Icon name="search" size={15} />
                Nothing matches “{filter.trim()}”.
              </div>
            )}
            {visible.map((item) => (
              <button
                key={item.id}
                type="button"
                role="option"
                aria-selected={item.id === model}
                className={"pcd-model" + (item.id === model ? " is-on" : "")}
                onClick={() => setModel(item.id)}
                onDoubleClick={() => {
                  setModel(item.id);
                  void (async () => {
                    setSaving(true);
                    try {
                      await api.setProviderKey(slug, key, item.id, isCustom ? { name: customName.trim() || "Custom Provider", url: url.trim() } : undefined);
                      onConnected();
                      onClose();
                    } catch (problem) {
                      setError((problem as Error).message);
                    } finally {
                      setSaving(false);
                    }
                  })();
                }}
                title={item.id}
              >
                <span className="pcd-model-mark" aria-hidden="true" />
                <span className="pcd-model-id">{item.id}</span>
                {item.context_length ? (
                  <span className="pcd-model-ctx">{formatWindow(item.context_length)}</span>
                ) : null}
                {item.id === model && <Icon name="check" size={13} />}
              </button>
            ))}
          </div>
        </div>
      </div>

      <footer className="pcd-foot">
        <span className="pcd-chosen" title={model}>
          {model ? (
            <>
              <Icon name="check" size={12} />
              {model}
            </>
          ) : (
            "No model selected"
          )}
        </span>
        <button className="btn" onClick={onClose}>
          Cancel
        </button>
        <button className="btn primary" onClick={() => void connect()} disabled={!model || saving}>
          {saving ? "Connecting…" : "Connect & use"}
        </button>
      </footer>
    </Overlay>
  );
}
