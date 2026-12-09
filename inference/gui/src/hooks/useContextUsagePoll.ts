import { useEffect } from "react";

import { useChat } from "../store/chatStore";

/**
 * Keep the shared context accounting fresh, once, from the root.
 *
 * The status bar's meter and the composer's ring read the same number, so the
 * request belongs here instead of inside either widget: two pollers would drift
 * apart and double the traffic while a reply streams.
 */
export function useContextUsagePoll() {
  const sessionId = useChat((s) => s.sessionId);
  const count = useChat((s) => s.messages.length);
  const streaming = useChat((s) => s.streaming);
  const ready = useChat((s) => s.status?.is_ready);
  const ctxLen = useChat((s) => s.status?.model_info?.ctx_len);
  const verbosity = useChat((s) => s.verbosity);
  const modePrompt = useChat((s) => s.modePrompt);

  useEffect(() => {
    // Debounced: a streaming reply would otherwise fire a request per token.
    const timer = window.setTimeout(() => {
      void useChat.getState().refreshContext();
    }, 400);
    return () => window.clearTimeout(timer);
  }, [sessionId, count, streaming, ready, ctxLen, verbosity, modePrompt]);
}
