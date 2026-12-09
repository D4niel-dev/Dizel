/**
 * Opening a preview can start in the transcript, the file inspector, or the
 * header. A tiny window event keeps those surfaces from threading a callback
 * through the whole surface tree just to reach the one canvas that owns it.
 */

export interface PreviewIntent {
  workspace?: string;
  url?: string;
  target?: string;
  command?: string;
  timeout?: number;
  /** Which tab to show when the panel opens. */
  view?: "preview" | "code";
  /** Ask the host to close the panel. */
  close?: boolean;
  /** Bumped by the opener so repeating the same page still restarts it. */
  nonce?: number;
}

const EVENT = "dizel:open-preview";

// A transcript can exist without a surface that owns the full preview overlay
// (for example a detached renderer). Track whether anyone is listening so the
// inline card can fall back to the system browser instead of offering an inert
// button.
let surfaces = 0;

export function requestPreview(intent: PreviewIntent = {}): boolean {
  window.dispatchEvent(new CustomEvent<PreviewIntent>(EVENT, { detail: intent }));
  return surfaces > 0;
}

export function subscribePreview(
  handler: (intent: PreviewIntent) => void,
): () => void {
  const listener = (event: Event) => {
    const detail = (event as CustomEvent<PreviewIntent>).detail;
    handler(detail && typeof detail === "object" ? detail : {});
  };
  surfaces += 1;
  window.addEventListener(EVENT, listener);
  return () => {
    surfaces = Math.max(0, surfaces - 1);
    window.removeEventListener(EVENT, listener);
  };
}
