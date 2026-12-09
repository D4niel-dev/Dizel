import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { usePresence } from "../hooks/usePresence";
import { useChat, type ToastState } from "../store/chatStore";
import { countCommands, DebugHelp } from "./DebugHelp";
import { Icon } from "./Icon";
import { usePanelDrag } from "./usePanelDrag";

const HELP_TITLE = "Debug commands";

/**
 * Transient message shown when a mode changes — currently only debug.
 *
 * Deliberately not a chat message: toasts are UI state, and anything added to the
 * transcript would be saved to the session and fed back to the model.
 */
export function Toast() {
  const toast = useChat((s) => s.toast);
  const [last, setLast] = useState<ToastState | null>(toast);
  useEffect(() => {
    if (toast) setLast(toast);
  }, [toast]);
  const presence = usePresence<HTMLDivElement>(Boolean(toast), { enterMs: 120, exitMs: 120 });
  if (!presence.mounted || !last) return null;
  const shown = toast ?? last;

  return createPortal(
    <div
      key={shown.id}
      {...presence.presenceProps}
      ref={presence.ref}
      className="toast"
      role="status"
      aria-live="polite"
    >
      {shown.message}
    </div>,
    document.body,
  );
}

/**
 * Debug output panel. Slash-command results land here rather than in the chat.
 */
export function DebugPanel() {
  const panel = useChat((s) => s.debugPanel);
  const close = useChat((s) => s.closeDebugPanel);
  const presence = usePresence<HTMLDivElement>(Boolean(panel), { enterMs: 180, exitMs: 190 });
  const drag = usePanelDrag(presence.ref);
  const lastPanel = useRef(panel);
  if (panel) lastPanel.current = panel;
  const shownPanel = panel ?? lastPanel.current;

  const isHelp = shownPanel?.title === HELP_TITLE;
  const commandCount = isHelp && shownPanel ? countCommands(shownPanel.body) : 0;

  useEffect(() => {
    if (!panel) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") close();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [panel, close]);

  useEffect(() => {
    if (!panel) drag.cancelDrag();
  }, [panel]);

  if (!presence.mounted || !shownPanel) return null;

  return (
    <div
      {...presence.presenceProps}
      ref={drag.ref}
      className={`debug-panel${drag.pos ? " is-moved" : ""}${
        drag.dragging ? " is-dragging" : ""
      }`}
      style={drag.pos ? { left: drag.pos.x, top: drag.pos.y } : undefined}
      role="dialog"
      aria-label={shownPanel.title}
    >
      <div
        className="debug-panel-head"
        onPointerDown={drag.beginDrag}
        onPointerMove={drag.moveDrag}
        onPointerUp={drag.stopDrag}
        onPointerCancel={drag.stopDrag}
        onLostPointerCapture={drag.stopDrag}
        onDoubleClick={drag.resetPosition}
      >
        <span
          className="debug-grip"
          role="button"
          tabIndex={0}
          aria-label="Move debug panel; arrow keys move, Home resets"
          title="Drag to move · double-click to reset · arrow keys also move"
          onKeyDown={drag.onGripKeyDown}
        >
          <Icon name="more" size={13} />
        </span>
        <span className="debug-panel-title">{shownPanel.title}</span>
        {isHelp && (
          <span className="debug-panel-count" title={`${commandCount} commands`}>
            {commandCount}
          </span>
        )}
        <button className="debug-panel-close" onClick={close} aria-label="Close command panel">
          <Icon name="close" size={12} />
        </button>
      </div>
      {isHelp ? (
        <DebugHelp body={shownPanel.body} />
      ) : (
        <pre className="debug-panel-body">{shownPanel.body}</pre>
      )}
    </div>
  );
}
