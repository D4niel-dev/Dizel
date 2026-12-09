import { useCallback, useLayoutEffect, useRef, type RefObject } from "react";
import { useReducedMotion } from "./useReducedMotion";

interface FlipOptions {
  durationMs?: number;
  thresholdPx?: number;
}

interface SavedRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface UseFlipResult<T extends HTMLElement> {
  ref: RefObject<T>;
  cancel: () => void;
}

export function useFlip<T extends HTMLElement>(
  dependency: unknown,
  { durationMs = 420, thresholdPx = 2 }: FlipOptions = {},
): UseFlipResult<T> {
  const reduced = useReducedMotion();
  const ref = useRef<T>(null);
  const frame = useRef<number | null>(null);
  const observer = useRef<ResizeObserver | null>(null);
  const previous = useRef<{ node: T; rect: SavedRect; dependency: unknown } | null>(null);
  const original = useRef<{ transform: string; transformOrigin: string; transition: string } | null>(null);
  const animatedNode = useRef<T | null>(null);
  const endListener = useRef<((event: TransitionEvent) => void) | null>(null);

  const measure = useCallback((node: T): SavedRect => {
    const rect = node.getBoundingClientRect();
    return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
  }, []);

  const restore = useCallback((node: T | null) => {
    if (frame.current !== null) window.cancelAnimationFrame(frame.current);
    frame.current = null;
    if (node && original.current && animatedNode.current === node) {
      node.style.transform = original.current.transform;
      node.style.transformOrigin = original.current.transformOrigin;
      node.style.transition = original.current.transition;
    }
    if (node && endListener.current) node.removeEventListener("transitionend", endListener.current);
    original.current = null;
    animatedNode.current = null;
    endListener.current = null;
  }, []);

  const cancel = useCallback(() => {
    restore(animatedNode.current ?? ref.current);
  }, [restore]);

  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return;
    const rect = measure(node);
    const prior = previous.current;
    previous.current = { node, rect, dependency };

    if (observer.current) observer.current.disconnect();
    observer.current = new ResizeObserver(() => {
      const current = ref.current;
      if (current) previous.current = { node: current, rect: measure(current), dependency };
    });
    observer.current.observe(node);
    const cacheRect = () => {
      const current = ref.current;
      if (current) previous.current = { node: current, rect: measure(current), dependency };
    };
    window.addEventListener("resize", cacheRect);
    document.addEventListener("scroll", cacheRect, true);
    const cleanup = () => {
      window.removeEventListener("resize", cacheRect);
      document.removeEventListener("scroll", cacheRect, true);
      restore(node);
      observer.current?.disconnect();
      observer.current = null;
    };

    if (!prior || reduced || Object.is(prior.dependency, dependency)) return cleanup;
    const dx = prior.rect.left - rect.left;
    const dy = prior.rect.top - rect.top;
    if (Math.hypot(dx, dy) < thresholdPx || prior.rect.width <= 0 || prior.rect.height <= 0 || rect.width <= 0 || rect.height <= 0) {
      return cleanup;
    }

    restore(node);
    original.current = {
      transform: node.style.transform,
      transformOrigin: node.style.transformOrigin,
      transition: node.style.transition,
    };
    animatedNode.current = node;
    node.style.transformOrigin = "top left";
    node.style.transform = `translate(${dx}px, ${dy}px) scale(${prior.rect.width / rect.width}, ${prior.rect.height / rect.height})`;
    node.style.transition = "none";
    frame.current = window.requestAnimationFrame(() => {
      frame.current = null;
      if (animatedNode.current !== node) return;
      node.style.transition = `transform ${durationMs}ms cubic-bezier(0.22, 1, 0.36, 1), opacity ${durationMs}ms cubic-bezier(0.22, 1, 0.36, 1)`;
      node.style.transform = "";
      const onEnd = (event: TransitionEvent) => {
        if (event.target !== node || event.propertyName !== "transform") return;
        restore(node);
      };
      endListener.current = onEnd;
      node.addEventListener("transitionend", onEnd);
    });

    return cleanup;
  }, [dependency, durationMs, thresholdPx, reduced, measure, restore]);

  useLayoutEffect(() => () => {
    restore(animatedNode.current ?? ref.current);
    observer.current?.disconnect();
    observer.current = null;
  }, [restore]);

  return { ref, cancel };
}
