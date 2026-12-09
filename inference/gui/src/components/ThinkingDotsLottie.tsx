import { useEffect, useRef } from "react";
import lottie, { type AnimationItem } from "lottie-web/build/player/lottie_light";

import dotsData from "../assets/thinking-dots.json";
import { useReducedMotion } from "../hooks/useReducedMotion";

export function ThinkingDotsLottie() {
  const host = useRef<HTMLSpanElement>(null);
  const reduced = useReducedMotion();

  useEffect(() => {
    if (!host.current) return undefined;
    const animation: AnimationItem = lottie.loadAnimation({
      container: host.current,
      renderer: "svg",
      // Lottie drives its SVG with JS, so the CSS reduced-motion rule cannot
      // stop it. Honour the flag here instead of letting it loop forever.
      loop: !reduced,
      autoplay: !reduced,
      animationData: dotsData,
    });
    if (reduced) animation.goToAndStop(0, true);
    return () => animation.destroy();
  }, [reduced]);

  return <span className="tri-dots" ref={host} aria-hidden="true" />;
}
