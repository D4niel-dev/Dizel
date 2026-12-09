import { useLayoutEffect, useRef, type ReactNode } from "react";

import { useReducedMotion } from "../hooks/useReducedMotion";

export function ContentSwap({
  swapKey,
  children,
  className = "",
}: {
  swapKey: string;
  children: ReactNode;
  className?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const reduced = useReducedMotion();
  const first = useRef(true);

  useLayoutEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    const node = ref.current;
    if (!node || reduced) return;
    const animation = node.animate(
      [
        { opacity: 0, transform: "translateY(6px)" },
        { opacity: 1, transform: "translateY(0)" },
      ],
      {
        duration: 180,
        easing: "cubic-bezier(0.22, 1, 0.36, 1)",
      },
    );
    return () => animation.cancel();
  }, [swapKey, reduced]);

  return (
    <div ref={ref} className={`content-swap ${className}`.trim()} data-swap-key={swapKey}>
      {children}
    </div>
  );
}
