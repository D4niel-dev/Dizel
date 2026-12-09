import { Icon } from "./Icon";
import { modelName, prettyModelName, providerName } from "../services/model";
import { useChat } from "../store/chatStore";
import type { ChatStatus } from "../types";

interface HeaderState {
  /** Full diagnostic text, used as the pill's tooltip. */
  text: string;
  /** Short status eyebrow; when set, the pill shows two lines instead of one. */
  kicker?: string;
  /** The subject of the status — a model or provider name. */
  name?: string;
  /** Provider shown quietly beside the subject once a remote model is ready. */
  provider?: string;
  loading: boolean;
  failed: boolean;
  ready: boolean;
}

function headerState(status: ChatStatus | null, booted: boolean): HeaderState {
  if (!booted) {
    return {
      text: "Starting Dizel…",
      kicker: "Starting",
      name: "Dizel",
      loading: true,
      failed: false,
      ready: false,
    };
  }

  const load = status?.load;
  const provider = providerName(status);
  const remote = Boolean(status?.provider && status.provider !== "local");
  const ready = Boolean(status?.is_ready);

  if (load?.status === "loading") {
    return {
      text: remote ? `${provider} · connecting…` : load.message || "Loading model…",
      kicker: remote ? "Connecting" : "Loading",
      name: remote ? provider : modelName(status),
      loading: true,
      failed: false,
      ready,
    };
  }
  if (load?.status === "error") {
    return {
      text: remote ? `${provider} · connection failed` : "Model failed to load",
      kicker: remote ? "Connection failed" : "Load failed",
      name: remote ? provider : modelName(status),
      loading: false,
      failed: true,
      ready,
    };
  }
  if (ready) {
    if (remote) {
      const model = status?.api_model ?? "";
      return {
        // The tooltip keeps the exact catalogue id; the pill shows a name.
        text: [provider, model].filter(Boolean).join(" · "),
        provider: model ? provider : undefined,
        name: model ? prettyModelName(model) : undefined,
        loading: false,
        failed: false,
        ready: true,
      };
    }
    const info = status?.model_info;
    const bits = [modelName(status)];
    if (info?.params) bits.push(info.params);
    if (info?.d_model) {
      bits.push(info.n_layers ? `d=${info.d_model} L=${info.n_layers}` : `d=${info.d_model}`);
    }
    if (info?.device) bits.push(String(info.device).toUpperCase());
    return {
      text: bits.join(" · "),
      loading: false,
      failed: false,
      ready: true,
    };
  }
  return {
    text: remote ? `${provider} · no model selected` : "No model loaded",
    loading: false,
    failed: false,
    ready: false,
  };
}

/**
 * The model's loading/status pill and the status bar toggle, kept together.
 *
 * With "Collapse model pill when ready" enabled, the pill folds away after the
 * model loads and the toggle slides into its place, leaving one quiet control.
 */
export function HeaderStatus() {
  const status = useChat((s) => s.status);
  const booted = useChat((s) => s.booted);
  const statusBarOpen = useChat((s) => s.statusBarOpen);
  const toggleStatusBar = useChat((s) => s.toggleStatusBar);
  const collapse = useChat((s) => s.prefs.modelPillCollapse);
  const header = headerState(status, booted);
  const swapped = collapse && header.ready && !header.loading && !header.failed;
  const pillClass = [
    "status-pill",
    header.loading ? "is-loading" : "",
    header.failed ? "is-failed" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div className={"header-status" + (swapped ? " is-swapped" : "")}>
      <span
        className={pillClass}
        title={header.text}
        aria-label={header.kicker ? `${header.kicker}: ${header.name}` : undefined}
        aria-hidden={swapped || undefined}
      >
        {header.loading && <span className="pill-spinner" />}
        <span
          className="pill-text"
          key={
            header.kicker
              ? `${header.kicker}|${header.name}`
              : header.provider
                ? `${header.provider}|${header.name}`
                : header.text
          }
        >
          {header.kicker ? (
            <>
              <span className="pill-phase">{header.kicker}</span>
              <span className="pill-sep" aria-hidden="true">
                ·
              </span>
              <span className="pill-subject">{header.name}</span>
            </>
          ) : header.provider ? (
            <>
              <span className="pill-provider">{header.provider}</span>
              <span className="pill-sep" aria-hidden="true">
                ·
              </span>
              <span className="pill-subject">{header.name}</span>
            </>
          ) : (
            header.text
          )}
        </span>
      </span>
      <button
        type="button"
        className="header-status-toggle"
        onClick={toggleStatusBar}
        title={statusBarOpen ? "Hide status bar" : "Show status bar"}
        aria-label={statusBarOpen ? "Hide status bar" : "Show status bar"}
        aria-expanded={statusBarOpen}
        aria-controls="app-statusbar"
      >
        <Icon name={statusBarOpen ? "chevronDown" : "chevronUp"} size={14} />
      </button>
    </div>
  );
}
