import { lazy, Suspense } from "react";

import { useReducedMotion } from "../hooks/useReducedMotion";

const LottieDots = lazy(() =>
  import("./ThinkingDotsLottie").then((module) => ({ default: module.ThinkingDotsLottie })),
);

export function ThinkingDots() {
  const reduced = useReducedMotion();
  if (reduced) {
    return (
      <span className="tri-dots-static" aria-hidden="true">
        <i />
        <i />
        <i />
      </span>
    );
  }
  return (
    <Suspense
      fallback={
        <span className="tri-dots-static" aria-hidden="true">
          <i />
          <i />
          <i />
        </span>
      }
    >
      <LottieDots />
    </Suspense>
  );
}
