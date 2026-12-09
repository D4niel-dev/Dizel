import { useEffect, useState } from "react";

import { useReducedMotion } from "../hooks/useReducedMotion";
import { useChat } from "../store/chatStore";

/**
 * Compact loading strip shown where the greeting sits on a ready welcome.
 *
 * Deliberately not a full-screen splash: the welcome's other blocks (composer,
 * starters, recall) stay in place underneath, so the composer doesn't jump when
 * the model finishes loading.
 *
 * The bar is indeterminate because the backend reports a stage message but no
 * percentage — a fake percentage would be worse than none. The elapsed counter
 * is what actually reveals a stalled load.
 */
/** What each provider is actually doing while it comes up. */
const PROVIDER_STAGE: Record<string, string> = {
  ollama: "Asking the local daemon for this model…",
  openai: "Checking the key and the model…",
  anthropic: "Checking the key and the model…",
  google: "Checking the key and the model…",
  groq: "Checking the key and the model…",
  mistral: "Checking the key and the model…",
  xai: "Checking the key and the model…",
  ai21: "Checking the key and the model…",
  azure: "Reaching the Azure deployment…",
  cohere: "Checking the key and the model…",
  meta: "Checking the key and the model…",
  custom: "Reaching the endpoint…",
};

export function ModelLoader() {
  const status = useChat((s) => s.status);
  const connecting = useChat((s) => s.connecting);
  const reduced = useReducedMotion();
  const [seconds, setSeconds] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => setSeconds((n) => n + 1), 1000);
    return () => window.clearInterval(id);
  }, []);

  // A provider switch is not a model build: say which provider is being
  // reached and which model it is expected to serve.
  if (connecting) {
    return (
      <div className={reduced ? "loader is-static" : "loader"}>
        <div className="loader-head">
          <span className="loader-spinner" aria-hidden="true" />
          <h1>Connecting to {connecting.provider}</h1>
        </div>
        <p className="loader-stage">
          {PROVIDER_STAGE[status?.provider ?? ""] ??
            "Checking the key and the model…"}
          {connecting.model ? ` (${connecting.model})` : ""}
        </p>
        <div className="loader-track" aria-hidden="true">
          <span />
        </div>
      </div>
    );
  }

  const load = status?.load;
  const name = load?.display_name || "the model";
  const stage = load?.message || "Starting…";

  return (
    <div className={reduced ? "loader is-static" : "loader"}>
      <div className="loader-head">
        <span className="loader-spinner" aria-hidden="true" />
        <h1>Loading {name}</h1>
      </div>
      <p className="loader-stage">{stage}</p>
      <div className="loader-track" aria-hidden="true">
        <span />
      </div>
      <span className="loader-elapsed">{seconds}s</span>
    </div>
  );
}
