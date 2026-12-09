import { useEffect, useRef, useState } from "react";

import { contextUsage } from "../services/context";
import { useChat } from "../store/chatStore";
import { ContextPanel } from "./ContextPanel";

/**
 * The context window as a ring, in the composer.
 *
 * The status bar carries the number too, but it is a strip at the bottom of the
 * window and it can be collapsed. The ring puts the same reading where the
 * message is being written — how much room is left before the reply has to be
 * trimmed — and opens the same breakdown panel.
 */

const SIZE = 20;
const RADIUS = 7.5;
const CIRCUMFERENCE = 2 * Math.PI * RADIUS;

export function ContextRing() {
  const usage = useChat((s) => s.contextUsage);
  const messages = useChat((s) => s.messages);
  const ctxLen = useChat((s) => s.status?.model_info?.ctx_len);
  const booted = useChat((s) => s.booted);
  const [anchor, setAnchor] = useState<{
    left: number;
    top: number;
    width: number;
  } | null>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!anchor) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setAnchor(null);
    };
    const onDown = (event: MouseEvent) => {
      const target = event.target as Element | null;
      if (!target) return;
      if (!target.closest(".ctx-ring") && !target.closest(".ctx-panel")) {
        setAnchor(null);
      }
    };
    window.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onDown);
    };
  }, [anchor]);

  // Before the first server answer, the local estimate is the honest number.
  const local = contextUsage(messages, ctxLen);
  const percent = usage?.percent ?? local.percent;
  const used = usage?.used ?? local.used;
  const total = usage?.total ?? local.total;
  const filled = Math.max(0, Math.min(100, percent));
  const tone =
    percent >= 95 ? "var(--danger)" : percent >= 80 ? "var(--warn)" : "var(--accent)";

  if (!booted) return null;

  return (
    <>
      <button
        type="button"
        ref={buttonRef}
        className={"bar-btn ctx-ring" + (anchor ? " is-open" : "")}
        aria-label="Context window usage"
        aria-haspopup="dialog"
        aria-expanded={Boolean(anchor)}
        title={`${percent}% of the context window used — ${used.toLocaleString()} / ${total.toLocaleString()} tokens`}
        onClick={() => {
          if (anchor) {
            setAnchor(null);
            return;
          }
          const rect = buttonRef.current?.getBoundingClientRect();
          setAnchor(
            rect
              ? { left: rect.left, top: rect.top, width: rect.width }
              : null,
          );
        }}
      >
        <svg width={SIZE} height={SIZE} viewBox={`0 0 ${SIZE} ${SIZE}`} aria-hidden="true">
          {/* A little stronger than --border: at 0% the track is the whole
              ring, and a hairline there reads as a broken icon. */}
          <circle
            cx={SIZE / 2}
            cy={SIZE / 2}
            r={RADIUS}
            fill="none"
            stroke="color-mix(in srgb, var(--text-primary) 16%, transparent)"
            strokeWidth="2"
          />
          <circle
            cx={SIZE / 2}
            cy={SIZE / 2}
            r={RADIUS}
            fill="none"
            stroke={tone}
            strokeWidth="2"
            strokeLinecap="round"
            strokeDasharray={`${(filled / 100) * CIRCUMFERENCE} ${CIRCUMFERENCE}`}
            transform={`rotate(-90 ${SIZE / 2} ${SIZE / 2})`}
            className="ctx-ring-fill"
          />
        </svg>
      </button>

      <ContextPanel usage={usage} anchor={anchor} />
    </>
  );
}
