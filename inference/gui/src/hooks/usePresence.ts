import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type AnimationEvent,
  type RefObject,
  type TransitionEvent,
} from "react";
import { useReducedMotion } from "./useReducedMotion";

type Phase = "entering" | "present" | "exiting";

interface PresenceOptions {
  enterMs?: number;
  exitMs?: number;
  onExited?: () => void;
}

interface PendingCompletion {
  phase: Phase;
  transitions: Set<string>;
  animation: boolean;
}

export interface UsePresenceResult<T extends HTMLElement> {
  mounted: boolean;
  phase: Phase;
  ref: RefObject<T>;
  presenceProps: {
    "data-presence": Phase;
    "data-state": "open" | "closed";
    onTransitionEnd: (event: TransitionEvent<T>) => void;
    onAnimationEnd: (event: AnimationEvent<T>) => void;
  };
}

const motionProperties = (value: string): Set<string> => {
  const result = new Set<string>();
  for (const part of value.split(",")) {
    const property = part.trim();
    if (property === "all" || property === "transform" || property === "opacity") {
      result.add(property);
    }
  }
  return result;
};

export function usePresence<T extends HTMLElement>(
  open: boolean,
  { enterMs = 0, exitMs = 0, onExited }: PresenceOptions = {},
): UsePresenceResult<T> {
  const reduced = useReducedMotion();
  const [mounted, setMounted] = useState(open);
  const [phase, setPhase] = useState<Phase>("present");
  const startEnter = useRef(open && !reduced);
  const ref = useRef<T>(null);
  const timer = useRef<number | null>(null);
  const frame = useRef<number | null>(null);
  const pending = useRef<PendingCompletion | null>(null);
  const exited = useRef(false);
  const onExitedRef = useRef(onExited);
  useLayoutEffect(() => {
    onExitedRef.current = onExited;
  }, [onExited]);

  const clearScheduled = useCallback(() => {
    if (timer.current !== null) window.clearTimeout(timer.current);
    if (frame.current !== null) window.cancelAnimationFrame(frame.current);
    timer.current = null;
    frame.current = null;
    pending.current = null;
  }, []);

  const complete = useCallback((next: Phase) => {
    clearScheduled();
    if (next === "exiting") {
      if (exited.current) return;
      exited.current = true;
      setMounted(false);
      setPhase("present");
      onExitedRef.current?.();
      return;
    }
    setPhase(next);
  }, [clearScheduled]);

  const inspectFallback = useCallback((next: Phase, fallbackMs: number) => {
    clearScheduled();
    // Schedule this before the rAF: a delayed frame must never be the only
    // thing standing between an overlay and its unmount.
    timer.current = window.setTimeout(
      () => complete(next),
      // Enter only needs paint time; waiting the full enterMs before showing
      // the element added a dead 320ms pause to every modal opening.
      next === "present" ? Math.min(80, Math.max(0, fallbackMs)) : Math.max(0, fallbackMs),
    );
    frame.current = window.requestAnimationFrame(() => {
      frame.current = null;
      const node = ref.current;
      if (!node) return;
      const style = window.getComputedStyle(node);
      const transitions = motionProperties(style.transitionProperty);
      const durations = style.transitionDuration.split(",").map((value) => Number.parseFloat(value));
      for (const property of [...transitions]) {
        const index = style.transitionProperty.split(",").findIndex((value) => value.trim() === property);
        if (!(durations[index] > 0)) transitions.delete(property);
      }
      const animation = style.animationName !== "none" &&
        style.animationDuration.split(",").some((value) => Number.parseFloat(value) > 0);
      pending.current = { phase: next, transitions, animation };
    });
  }, [clearScheduled, complete]);

  useLayoutEffect(() => {
    clearScheduled();
    if (open) {
      const reopening = mounted && phase === "exiting";
      exited.current = false;
      setMounted(true);
      if (reopening || reduced) {
        startEnter.current = false;
        setPhase("present");
      } else if (!mounted || startEnter.current) {
        startEnter.current = true;
        setPhase("present");
      } else {
        startEnter.current = false;
        setPhase("entering");
        inspectFallback("present", enterMs);
      }
      return;
    }
    startEnter.current = false;
    if (!mounted) return;
    if (reduced) {
      complete("exiting");
      return;
    }
    setPhase("exiting");
    inspectFallback("exiting", exitMs);
  }, [open, reduced, enterMs, exitMs, inspectFallback, complete, clearScheduled]);

  useLayoutEffect(() => {
    if (!open || !mounted || !startEnter.current) return;
    startEnter.current = false;
    if (reduced) {
      setPhase("present");
      return;
    }
    const node = ref.current;
    if (!node) return;
    void node.offsetWidth;
    setPhase("entering");
    inspectFallback("present", enterMs);
  }, [open, mounted, reduced, enterMs, inspectFallback]);

  useEffect(() => clearScheduled, [clearScheduled]);

  const onTransitionEnd = useCallback((event: TransitionEvent<T>) => {
    if (event.target !== ref.current) return;
    const current = pending.current;
    if (!current) return;
    if (current.transitions.has("all")) current.transitions.clear();
    else current.transitions.delete(event.propertyName);
    if (current.transitions.size === 0 && !current.animation) complete(current.phase);
  }, [complete]);

  const onAnimationEnd = useCallback((event: AnimationEvent<T>) => {
    if (event.target !== ref.current) return;
    const current = pending.current;
    if (!current || !current.animation) return;
    current.animation = false;
    if (current.transitions.size === 0) complete(current.phase);
  }, [complete]);

  return {
    mounted,
    phase,
    ref,
    presenceProps: {
      "data-presence": phase,
      "data-state": open ? "open" as const : "closed" as const,
      onTransitionEnd,
      onAnimationEnd,
    },
  };
}
