import { lazy, Suspense } from "react";

import { usePresence } from "../hooks/usePresence";
import { useChat } from "../store/chatStore";

const PreviewContent = lazy(() =>
  import("./AttachmentPreviewContent").then((module) => ({
    default: module.AttachmentPreviewContent,
  })),
);

export function AttachmentPreview() {
  const open = useChat((state) => Boolean(state.preview));
  const presence = usePresence<HTMLDivElement>(open, { enterMs: 260, exitMs: 190 });

  if (!presence.mounted) return null;

  return (
    <Suspense fallback={<div className="panel-loading" role="status">Loading preview…</div>}>
      <PreviewContent presence={presence} />
    </Suspense>
  );
}
