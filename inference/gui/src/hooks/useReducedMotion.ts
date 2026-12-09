import { useEffect, useState } from "react";

const query = "(prefers-reduced-motion: reduce)";

const isOff = (node: Element | null | undefined): boolean =>
  node instanceof HTMLElement && node.dataset.motion === "off";

const readReducedMotion = (): boolean => {
  if (typeof window === "undefined") return false;
  return (
    window.matchMedia(query).matches ||
    isOff(document.documentElement) ||
    isOff(document.getElementById("root"))
  );
};

export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(readReducedMotion);

  useEffect(() => {
    const media = window.matchMedia(query);
    const update = () => setReduced(readReducedMotion());
    update();
    media.addEventListener("change", update);

    // applyPrefs() writes the flag to both nodes. Watch both so a change made
    // before React mounts the root is still picked up.
    const observers: MutationObserver[] = [];
    for (const node of [document.documentElement, document.getElementById("root")]) {
      if (!node) continue;
      const observer = new MutationObserver(update);
      observer.observe(node, { attributes: true, attributeFilter: ["data-motion"] });
      observers.push(observer);
    }
    return () => {
      media.removeEventListener("change", update);
      for (const observer of observers) observer.disconnect();
    };
  }, []);

  return reduced;
}
