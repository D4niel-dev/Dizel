import type { ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { Icon } from "./Icon";
import { CHANGELOG, LATEST_VERSION } from "../services/releaseNotes";

function ExternalLink({ href, children }: { href?: string; children?: ReactNode }) {
  return (
    <a
      href={href}
      onClick={(event) => {
        event.preventDefault();
        if (href) void window.dizel?.openExternal(href);
      }}
    >
      {children}
    </a>
  );
}

export function ReleaseNotesModal({ onClose }: { onClose: () => void }) {
  return (
    <>
      <div className="modal-head">
        <h2>Release notes</h2>
        {LATEST_VERSION && <span className="release-notes-version">v{LATEST_VERSION}</span>}
        <button className="modal-x" onClick={onClose} aria-label="Close release notes">
          <Icon name="close" size={13} />
        </button>
      </div>
      <div className="modal-body release-notes-body">
        <div className="md">
          <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ a: ExternalLink }}>
            {CHANGELOG}
          </ReactMarkdown>
        </div>
      </div>
    </>
  );
}
