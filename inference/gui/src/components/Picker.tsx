import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { usePresence } from "../hooks/usePresence";
import type {
  CSSProperties,
  KeyboardEvent as ReactKeyboardEvent,
  ReactNode,
} from "react";

interface PickerProps {
  /** Content of the trigger button. */
  label: ReactNode;
  triggerClassName?: string;
  triggerTitle?: string;
  /** Inline style for the trigger, used to tint the active mode. */
  triggerStyle?: CSSProperties;
  /** Capability manifest id this trigger implements, for smoke checks. */
  triggerDataCapability?: string;
  placement?: "up" | "down";
  /** Keep a tall menu inside the main pane instead of growing the page. */
  fitViewport?: boolean;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  children: ReactNode;
}

/**
 * A trigger button plus a popover panel. Owns the outside-click and Escape
 * handling so callers only track a boolean.
 */
export function Picker({
  label,
  triggerClassName = "bar-btn",
  triggerTitle,
  triggerStyle,
  triggerDataCapability,
  placement = "up",
  fitViewport = false,
  open,
  onOpenChange,
  children,
}: PickerProps) {
  const ref = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const presence = usePresence<HTMLDivElement>(open, { enterMs: 180, exitMs: 190 });
  const [fit, setFit] = useState<{ placement: "up" | "down"; maxHeight: number } | null>(null);

  useEffect(() => {
    if (!open) return;

    const onPointerDown = (event: MouseEvent) => {
      const target = event.target as Node | null;
      if (ref.current?.contains(target)) return;
      // A nested panel rendered through a portal lives outside this subtree, so
      // `contains` can never see it and every click inside would read as an
      // outside click. Such panels opt out with this attribute instead of trying
      // to stop propagation, which does not work against a document listener.
      if (target instanceof Element && target.closest("[data-picker-keep-open]")) {
        return;
      }
      onOpenChange(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onOpenChange(false);
        triggerRef.current?.focus();
      }
    };

    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [open, onOpenChange]);

  // Put keyboard focus inside the menu so ArrowUp/Down, Home and End work.
  useEffect(() => {
    if (!open) return;
    const frame = window.requestAnimationFrame(() => {
      // Open on the current choice when the menu marks one, so the checked
      // option and the keyboard focus agree. Fall back to the first item.
      const selected = ref.current?.querySelector<HTMLButtonElement>(
        '.popover-item[aria-checked="true"]:not(:disabled)',
      );
      const first = ref.current?.querySelector<HTMLButtonElement>(
        ".popover-item:not(:disabled)",
      );
      (selected ?? first)?.focus();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [open]);

  useLayoutEffect(() => {
    if (!fitViewport || !presence.mounted) return;
    const trigger = triggerRef.current;
    const panel = ref.current?.querySelector<HTMLElement>(".popover");
    if (!trigger || !panel) return;

    const update = () => {
      const triggerBox = trigger.getBoundingClientRect();
      const main = trigger.closest("main");
      const mainBox = main?.getBoundingClientRect();
      const statusBox = document.querySelector(".statusbar")?.getBoundingClientRect();
      // Stop below the app's top bar: a menu that grows over the surface tabs
      // hides the control the user just used. The status bar sits over the
      // bottom of <main>, so use its edge rather than main's.
      const topEdge = (mainBox?.top ?? 0) + 58;
      const bottomEdge =
        Math.min(mainBox?.bottom ?? window.innerHeight, statusBox?.top ?? window.innerHeight) - 10;
      const roomBelow = Math.max(0, bottomEdge - triggerBox.bottom - 8);
      const roomAbove = Math.max(0, triggerBox.top - topEdge - 8);
      const preferred = placement;
      let next = preferred;

      // Keep the preferred side when the whole menu fits there. Otherwise use
      // the roomier side and let the panel scroll internally rather than
      // growing the main pane.
      if (preferred === "down" && roomBelow < panel.scrollHeight && roomAbove > roomBelow) {
        next = "up";
      } else if (preferred === "up" && roomAbove < panel.scrollHeight && roomBelow > roomAbove) {
        next = "down";
      }

      const room = next === "up" ? roomAbove : roomBelow;
      const maxHeight = Math.round(Math.max(140, Math.min(560, room)));
      setFit((current) =>
        current?.placement === next && current.maxHeight === maxHeight
          ? current
          : { placement: next, maxHeight },
      );
    };

    update();
    window.addEventListener("resize", update);
    const observer = new ResizeObserver(update);
    observer.observe(panel);
    return () => {
      window.removeEventListener("resize", update);
      observer.disconnect();
    };
  }, [fitViewport, placement, presence.mounted]);

  // Keep the settled side for the exit animation. Clearing fit on close makes
  // a menu that had flipped up jump below its trigger for one exit frame.
  useEffect(() => {
    if (!open && !presence.mounted) setFit(null);
  }, [open, presence.mounted]);

  const onMenuKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      onOpenChange(false);
      triggerRef.current?.focus();
      return;
    }
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;

    const items = Array.from(
      event.currentTarget.querySelectorAll<HTMLButtonElement>(
        ".popover-item:not(:disabled)",
      ),
    );
    if (items.length === 0) return;

    const current = items.indexOf(document.activeElement as HTMLButtonElement);
    let next = 0;
    if (event.key === "ArrowDown") {
      next = current < 0 ? 0 : (current + 1) % items.length;
    } else if (event.key === "ArrowUp") {
      next = current <= 0 ? items.length - 1 : current - 1;
    } else if (event.key === "End") {
      next = items.length - 1;
    }

    event.preventDefault();
    items[next]?.focus();
  };

  return (
    <div className="picker" ref={ref}>
      <button
        className={triggerClassName}
        title={triggerTitle}
        aria-label={triggerTitle}
        aria-haspopup="menu"
        aria-expanded={open}
        data-capability={triggerDataCapability}
        style={triggerStyle}
        ref={triggerRef}
        onClick={() => onOpenChange(!open)}
      >
        {label}
      </button>

      {presence.mounted && (
        <div
          {...presence.presenceProps}
          ref={presence.ref}
          className={`popover ${fit?.placement ?? placement}`}
          style={fit ? { maxHeight: `${fit.maxHeight}px` } : undefined}
          role="menu"
          onKeyDown={onMenuKeyDown}
        >
          {children}
        </div>
      )}
    </div>
  );
}
