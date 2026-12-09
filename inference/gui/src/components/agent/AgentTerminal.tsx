import { useEffect, useRef, useState } from "react";
import { FitAddon } from "@xterm/addon-fit";
import { Terminal } from "@xterm/xterm";
import "@xterm/xterm/css/xterm.css";

import { apiFetch } from "../../services/api";
import { Icon } from "../Icon";

type ShellId = "powershell" | "cmd" | "bash";

const SHELLS: { id: ShellId; label: string; exe: string }[] = [
  { id: "powershell", label: "PowerShell", exe: "powershell.exe" },
  { id: "cmd", label: "CMD", exe: "cmd.exe" },
  { id: "bash", label: "Bash", exe: "bash.exe" },
];

/**
 * A real terminal: a persistent PTY shell streamed over SSE.
 *
 * The previous panel ran one command at a time with no stdin, so `cd` never
 * stuck and Ctrl+C did nothing. This is the same shell process the backend
 * keeps per workspace, rendered with xterm — and shaped like the panel people
 * already know from VS Code: shell tabs, a path, and clear/restart on the right.
 */
export function AgentTerminal({ workspace }: { workspace: string }) {
  const hostRef = useRef<HTMLDivElement>(null);
  const termRef = useRef<Terminal | null>(null);
  const fitRef = useRef<FitAddon | null>(null);
  const [shell, setShell] = useState<ShellId>("powershell");
  const [error, setError] = useState("");
  const [ready, setReady] = useState(false);
  // Bumped by "Retry" and by a shell switch: the effect below re-subscribes.
  const [attempt, setAttempt] = useState(0);
  const [slow, setSlow] = useState(false);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !workspace) return;
    const term = new Terminal({
      convertEol: false,
      cursorBlink: true,
      fontSize: 12.5,
      lineHeight: 1.25,
      // The Nerd Font build: the shell's own prompt is full of private-use
      // icons that a plain mono face draws as boxes.
      fontFamily:
        '"JetBrainsMono NFM", ui-monospace, SFMono-Regular, "Cascadia Mono", Consolas, monospace',
      scrollback: 5000,
      allowProposedApi: true,
      theme: {
        background: "#111112",
        foreground: "#d8d8d8",
        cursor: "#7f77dd",
        selectionBackground: "#3a3a55",
      },
    });
    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(host);
    fit.fit();
    term.focus();
    termRef.current = term;
    fitRef.current = fit;

    const post = (path: string, body: unknown) =>
      apiFetch(path, { method: "POST", body: JSON.stringify(body) }).catch(
        () => undefined,
      );

    const sendSize = () => {
      fit.fit();
      void post("/agent/pty/resize", {
        workspace,
        cols: term.cols,
        rows: term.rows,
      });
    };
    sendSize();

    // xterm caches the cell width from the first fit. Measure again once the
    // face is actually available, or the whole grid sits a fraction off.
    void document.fonts
      .load('12.5px "JetBrainsMono NFM"')
      .then(() => {
        if (termRef.current !== term) return;
        fit.fit();
        sendSize();
        term.refresh(0, Math.max(0, term.rows - 1));
      })
      .catch(() => undefined);

    const dataSub = term.onData((data) => {
      void post("/agent/pty/input", { workspace, data });
    });

    const controller = new AbortController();
    let buffer = "";
    void (async () => {
      try {
        const response = await apiFetch(
          `/agent/pty/stream?workspace=${encodeURIComponent(workspace)}`,
          { signal: controller.signal },
        );
        if (!response.ok || !response.body) {
          throw new Error(`Terminal stream failed (${response.status}).`);
        }
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          let index = buffer.indexOf("\n\n");
          while (index !== -1) {
            const frame = buffer.slice(0, index);
            buffer = buffer.slice(index + 2);
            const line = frame.split("\n").find((row) => row.startsWith("data: "));
            if (line) {
              try {
                const payload = JSON.parse(line.slice(6)) as {
                  type?: string;
                  data?: string;
                };
                if (payload.type === "output" && payload.data) {
                  term.write(payload.data);
                  setReady(true);
                }
              } catch {
                /* ignore malformed frames */
              }
            }
            index = buffer.indexOf("\n\n");
          }
        }
      } catch (streamError) {
        if (!controller.signal.aborted) {
          setError(
            streamError instanceof Error
              ? streamError.message
              : "The terminal stream stopped.",
          );
        }
      }
    })();

    // The panel can mount before it has its final size; a late fit keeps the
    // shell from starting at 20 columns and painting nothing.
    const settle = window.setTimeout(() => {
      sendSize();
      term.refresh(0, Math.max(0, term.rows - 1));
    }, 250);

    // A shell that never prints is not "loading" — say so instead of spinning.
    const watchdog = window.setTimeout(() => setSlow(true), 8000);

    const observer = new ResizeObserver(() => sendSize());
    observer.observe(host);

    return () => {
      window.clearTimeout(settle);
      window.clearTimeout(watchdog);
      controller.abort();
      observer.disconnect();
      dataSub.dispose();
      term.dispose();
      termRef.current = null;
      fitRef.current = null;
    };
  }, [workspace, attempt]);

  const switchShell = async (next: ShellId) => {
    const target = SHELLS.find((item) => item.id === next);
    if (!target) return;
    setShell(next);
    setError("");
    setReady(false);
    setSlow(false);
    await apiFetch("/agent/pty/shell", {
      method: "POST",
      body: JSON.stringify({ workspace, shell: target.exe }),
    }).catch(() => undefined);
    // Re-subscribe instead of resetting the canvas: the running stream only
    // replays the snapshot it captured when it attached, so a restarted shell
    // painted a cursor and nothing else. A new shell is a new terminal.
    setAttempt((value) => value + 1);
  };

  const clear = () => {
    const term = termRef.current;
    if (!term) return;
    term.clear();
    term.focus();
  };

  return (
    <div className="ag-term">
      <div className="ag-term-bar">
        <div className="ag-term-tabs" role="tablist" aria-label="Shell">
          {SHELLS.map((item) => (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={shell === item.id}
              className={"ag-term-tab" + (shell === item.id ? " is-on" : "")}
              title={`${item.label} — ${item.exe}`}
              onClick={() => void switchShell(item.id)}
            >
              <Icon name="code" size={12} />
              <span>{item.label}</span>
            </button>
          ))}
        </div>
        <span className="ag-term-path" title={workspace}>
          {workspace}
        </span>
        <div className="ag-term-actions">
          <button
            type="button"
            className="ag-term-act"
            title="Clear"
            aria-label="Clear terminal"
            onClick={clear}
          >
            <Icon name="trash" size={13} />
          </button>
          <button
            type="button"
            className="ag-term-act"
            title="Restart shell"
            aria-label="Restart shell"
            onClick={() => void switchShell(shell)}
          >
            <Icon name="refresh" size={13} />
          </button>
        </div>
      </div>

      {error && (
        <div className="ag-term-error" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="ag-term-retry"
            onClick={() => {
              setError("");
              setReady(false);
              setSlow(false);
              setAttempt((value) => value + 1);
            }}
          >
            Retry
          </button>
        </div>
      )}

      <div className="ag-term-host" ref={hostRef}>
        {!ready && !error && (
          <div className="ag-term-boot" role="status">
            {slow ? (
              <>
                <Icon name="alert" size={13} />
                <span>The shell is not answering.</span>
                <button
                  type="button"
                  className="ag-term-retry"
                  onClick={() => {
                    setSlow(false);
                    setAttempt((value) => value + 1);
                  }}
                >
                  Restart
                </button>
              </>
            ) : (
              <>
                <span className="ag-spinner" />
                Starting {SHELLS.find((item) => item.id === shell)?.label}…
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
