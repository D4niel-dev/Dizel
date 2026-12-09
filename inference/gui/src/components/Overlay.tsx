import {
  useEffect,
  useLayoutEffect,
  useRef,
  type ReactNode,
  type RefObject,
} from "react";
import { createPortal } from "react-dom";
import { usePresence } from "../hooks/usePresence";

interface OverlayProps {
  open: boolean;
  onClose: () => void;
  onEscape?: () => void;
  label: string;
  children: ReactNode;
  className?: string;
  initialFocus?: RefObject<HTMLElement> | "first" | (() => HTMLElement | null);
  returnFocusRef?: RefObject<HTMLElement>;
  closeOnBackdrop?: boolean;
}

const stack: symbol[] = [];
const inertOwners = new Set<symbol>();
let previousRootInert = false;

const focusable = (root: HTMLElement): HTMLElement[] =>
  Array.from(root.querySelectorAll<HTMLElement>(
    "button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex='-1'])",
  )).filter((element) => element.getClientRects().length > 0);

const releaseInert = () => {
  if (inertOwners.size === 0) {
    const root = document.getElementById("root");
    if (root) root.inert = previousRootInert;
  }
};

export function Overlay({
  open,
  onClose,
  onEscape,
  label,
  children,
  className = "",
  initialFocus = "first",
  returnFocusRef,
  closeOnBackdrop = true,
}: OverlayProps): JSX.Element | null {
  const id = useRef(Symbol("overlay"));
  const returnTarget = useRef<HTMLElement | null>(null);
  const pendingReturn = useRef<HTMLElement | null>(null);
  const initialDone = useRef(false);
  const presence = usePresence<HTMLDivElement>(open, {
    enterMs: 320,
    exitMs: 240,
    onExited: () => {
      pendingReturn.current = returnTarget.current;
      returnTarget.current = null;
      initialDone.current = false;
    },
  });
  const panelRef = presence.ref;
  const onCloseRef = useRef(onClose);
  const onEscapeRef = useRef(onEscape);
  useLayoutEffect(() => {
    onCloseRef.current = onClose;
    onEscapeRef.current = onEscape;
  }, [onClose, onEscape]);

  useLayoutEffect(() => {
    if (!open || returnTarget.current) return;
    returnTarget.current = returnFocusRef?.current ??
      (document.activeElement instanceof HTMLElement ? document.activeElement : null);
  }, [open, returnFocusRef]);

  useLayoutEffect(() => {
    if (!presence.mounted) return;
    if (!stack.includes(id.current)) stack.push(id.current);
    if (!inertOwners.has(id.current)) {
      if (inertOwners.size === 0) {
        const root = document.getElementById("root");
        previousRootInert = root?.inert ?? false;
      }
      inertOwners.add(id.current);
      const root = document.getElementById("root");
      if (root) root.inert = true;
    }
    return () => {
      const index = stack.indexOf(id.current);
      if (index >= 0) stack.splice(index, 1);
      inertOwners.delete(id.current);
      releaseInert();
    };
  }, [presence.mounted]);

  useLayoutEffect(() => {
    if (presence.mounted) return;
    const target = pendingReturn.current;
    pendingReturn.current = null;
    if (target?.isConnected) target.focus();
  }, [presence.mounted]);

  useEffect(() => {
    if (!presence.mounted || !open || initialDone.current) return;
    const panel = panelRef.current;
    if (!panel) return;
    const focusInitial = () => {
      let target: HTMLElement | null = null;
      if (typeof initialFocus === "function") target = initialFocus();
      else if (initialFocus === "first") {
        target = focusable(panel)[0];
        if (!target) return false;
      } else target = initialFocus.current;
      if (!target) return false;
      target.focus();
      initialDone.current = true;
      return true;
    };
    if (focusInitial()) return;
    const observer = new MutationObserver(() => {
      if (focusInitial()) observer.disconnect();
    });
    observer.observe(panel, { childList: true, subtree: true });
    return () => observer.disconnect();
  }, [presence.mounted, open, initialFocus]);

  useEffect(() => {
    if (!presence.mounted) return;
    const onKey = (event: KeyboardEvent) => {
      if (stack[stack.length - 1] !== id.current) return;
      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        (onEscapeRef.current ?? onCloseRef.current)();
        return;
      }
      if (event.key !== "Tab") return;
      const panel = panelRef.current;
      if (!panel) return;
      const items = focusable(panel);
      if (items.length === 0) {
        event.preventDefault();
        panel.focus();
        return;
      }
      const first = items[0];
      const last = items[items.length - 1];
      const active = document.activeElement;
      if (!panel.contains(active)) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
      } else if (event.shiftKey && active === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && active === last) {
        event.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => document.removeEventListener("keydown", onKey, true);
  }, [presence.mounted, id]);

  if (!presence.mounted) return null;
  const state = open ? "open" : "closed";
  const kind = className.split(/\s+/).find((token) => token && token !== "modal") ?? "default";
  return createPortal(
    <>
      <div
        className="overlay-backdrop"
        data-presence={presence.phase}
        data-state={state}
        aria-hidden="true"
        onMouseDown={(event) => {
          if (event.target === event.currentTarget && closeOnBackdrop) onCloseRef.current();
        }}
      />
      <div className={`overlay-positioner overlay-kind-${kind}`}>
        <div
          {...presence.presenceProps}
          ref={panelRef}
          className={`overlay-panel ${className}`.trim()}
          role="dialog"
          aria-modal="true"
          aria-label={label}
          tabIndex={-1}
        >
          {children}
        </div>
      </div>
    </>,
    document.body,
  );
}
