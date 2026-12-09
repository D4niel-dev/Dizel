import { memo, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { Icon } from "./Icon";
import { usePresence } from "../hooks/usePresence";
import * as api from "../services/api";
import { useChat } from "../store/chatStore";
import { useOpenSession } from "../lib/useOpenSession";
import type { SessionSummary } from "../types";

interface SessionRowProps {
  session: SessionSummary;
  active: boolean;
}

/**
 * One chat row: click to open, double-click to rename, hover for a menu.
 *
 * The menu is position:fixed rather than a nested popover because the chat list
 * scrolls — an absolutely-positioned panel would be clipped by the scroll box.
 * Delete arms on the first click and fires on the second.
 */
function SessionRowInner({ session, active }: SessionRowProps) {
  const togglePin = useChat((s) => s.togglePin);
  const archiveSession = useChat((s) => s.archiveSession);
  const renameSession = useChat((s) => s.renameSession);
  const setSessionTags = useChat((s) => s.setSessionTags);
  const openInTerminal = useChat((s) => s.openInTerminal);
  const removeSession = useChat((s) => s.removeSession);
  // An Agent run owns a session too; opening one from the list has to land in
  // the Agent surface, not the plain chat, or the tools and task are lost.
  const openSessionFor = useOpenSession();

  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(session.title);
  const [editingTags, setEditingTags] = useState(false);
  const [tagDraft, setTagDraft] = useState(session.tags.join(", "));
  const [menu, setMenu] = useState<{ x: number; y: number } | null>(null);
  const [confirming, setConfirming] = useState(false);
  const presence = usePresence<HTMLDivElement>(Boolean(menu), { enterMs: 180, exitMs: 190 });
  const lastMenu = useRef(menu);
  if (menu) lastMenu.current = menu;

  const inputRef = useRef<HTMLInputElement>(null);
  const tagInputRef = useRef<HTMLInputElement>(null);
  const moreRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (editing) {
      inputRef.current?.focus();
      inputRef.current?.select();
    }
  }, [editing]);

  useEffect(() => {
    if (editingTags) {
      tagInputRef.current?.focus();
      tagInputRef.current?.select();
    }
  }, [editingTags]);

  // Close on outside click. Checking the ref keeps the mousedown that opens an
  // item from closing the menu before the click lands. The portal lives at the
  // document root, so focus moves into it explicitly.
  useEffect(() => {
    if (!menu || !presence.mounted) return;

    presence.ref.current?.querySelector<HTMLButtonElement>(".row-menu-item")?.focus();

    const onDown = (event: MouseEvent) => {
      if (presence.ref.current?.contains(event.target as Node)) return;
      setMenu(null);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setMenu(null);
        moreRef.current?.focus();
      }
    };

    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [menu, presence.mounted]);

  const openMenu = (event: React.MouseEvent<HTMLButtonElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const width = 168;
    const height = 196;
    const below = rect.bottom + 4;
    setConfirming(false);
    setMenu({
      x: Math.max(8, Math.min(rect.right - width, window.innerWidth - width - 8)),
      y:
        below + height > window.innerHeight - 8
          ? Math.max(8, rect.top - height - 4)
          : below,
    });
  };

  const commit = () => {
    const next = draft.trim();
    setEditing(false);
    if (next && next !== session.title) void renameSession(session.id, next);
    else setDraft(session.title);
  };

  const act = (run: () => void) => {
    setMenu(null);
    moreRef.current?.focus();
    run();
  };

  /** Tags are edited as one comma-separated line, not a chip editor. */
  const commitTags = () => {
    const tags = tagDraft
      .split(",")
      .map((tag) => tag.trim().replace(/^#/, ""))
      .filter(Boolean);
    setEditingTags(false);
    void setSessionTags(session.id, tags);
  };

  /** Writes the session to a JSON file the user picks. */
  const exportChat = async () => {
    try {
      const data = await api.getSession(session.id);
      const safe = data.title.replace(/[^\w\-. ]+/g, "").trim().slice(0, 48) || "chat";
      const result = await window.dizel?.saveJson(
        `${safe}.json`,
        JSON.stringify(data, null, 2),
      );
      if (result && typeof result === "object" && "error" in result) {
        useChat.setState({ error: result.error });
      }
    } catch (error) {
      useChat.setState({ error: (error as Error).message });
    }
  };

  const menuPortal =
    presence.mounted && lastMenu.current
      ? createPortal(
          <div
            {...presence.presenceProps}
            ref={presence.ref}
            className="row-menu"
            style={{ left: lastMenu.current.x, top: lastMenu.current.y }}
            role="menu"
            onKeyDown={(event) => {
              if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
              event.preventDefault();
              const items = Array.from(
                presence.ref.current?.querySelectorAll<HTMLButtonElement>(".row-menu-item") ?? [],
              );
              const index = items.indexOf(document.activeElement as HTMLButtonElement);
              const next =
                event.key === "ArrowDown"
                  ? (index + 1) % items.length
                  : (index - 1 + items.length) % items.length;
              items[next]?.focus();
            }}
          >
            <button
              role="menuitem"
              className="row-menu-item"
              onClick={() =>
                act(() => {
                  setDraft(session.title);
                  setEditing(true);
                })
              }
            >
              Rename
            </button>
            <button
              role="menuitem"
              className="row-menu-item"
              data-capability="sessions.tags"
              onClick={() =>
                act(() => {
                  setTagDraft(session.tags.join(", "));
                  setEditingTags(true);
                })
              }
            >
              {session.tags.length ? "Edit tags…" : "Add tags…"}
            </button>
            <button role="menuitem" className="row-menu-item" onClick={() => act(() => void togglePin(session.id))}>
              {session.pinned ? "Unpin" : "Pin"}
            </button>
            <button
              role="menuitem"
              className="row-menu-item"
              onClick={() => act(() => void archiveSession(session.id))}
            >
              {session.archived ? "Restore" : "Archive"}
            </button>
            <button role="menuitem" className="row-menu-item" onClick={() => act(() => void exportChat())}>
              Export JSON…
            </button>
            {window.dizel?.openInTerminal && (
              <button
                role="menuitem"
                className="row-menu-item"
                data-capability="sessions.handoff"
                onClick={() => act(() => void openInTerminal(session.id))}
              >
                Continue in terminal
              </button>
            )}
            <div className="row-menu-sep" role="separator" />
            <button
              role="menuitem"
              className="row-menu-item danger"
              onClick={() => {
                if (confirming) act(() => void removeSession(session.id));
                else setConfirming(true);
              }}
            >
              {confirming ? "Click again to delete" : "Delete"}
            </button>
          </div>,
          document.body,
        )
      : null;

  if (editing) {
    return (
      <>
        {menuPortal}
        <div className="sb-row editing">
          <input
            ref={inputRef}
            className="sb-row-input"
            value={draft}
            maxLength={80}
            spellCheck={false}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={commit}
            onKeyDown={(event) => {
              if (event.key === "Enter") commit();
              if (event.key === "Escape") {
                setDraft(session.title);
                setEditing(false);
              }
            }}
          />
        </div>
      </>
    );
  }

  if (editingTags) {
    return (
      <>
        {menuPortal}
        <div className="sb-row editing">
          <input
            ref={tagInputRef}
            className="sb-row-input"
            value={tagDraft}
            maxLength={160}
            spellCheck={false}
            placeholder="tags, comma separated"
            aria-label="Tags"
            onChange={(event) => setTagDraft(event.target.value)}
            onBlur={commitTags}
            onKeyDown={(event) => {
              if (event.key === "Enter") commitTags();
              if (event.key === "Escape") {
                setTagDraft(session.tags.join(", "));
                setEditingTags(false);
              }
            }}
          />
        </div>
      </>
    );
  }

  return (
    <>
      {menuPortal}
      <div className={active ? "sb-row active" : "sb-row"}>
      {session.pinned && (
        <span className="sb-pin" title="Pinned">
          <Icon name="pin" size={10} />
        </span>
      )}

      <button
        className="sb-row-label"
        onClick={() => openSessionFor(session.id)}
        onDoubleClick={() => {
          setDraft(session.title);
          setEditing(true);
        }}
        title={session.title}
      >
        {session.title}
        {session.tags.slice(0, 2).map((tag) => (
          <span className="sb-row-tag" key={tag}>
            #{tag}
          </span>
        ))}
        {session.tags.length > 2 && (
          <span className="sb-row-tag" title={session.tags.slice(2).join(", ")}>
            +{session.tags.length - 2}
          </span>
        )}
      </button>

      <span className="sb-row-actions">
        <button
          ref={moreRef}
          className="row-act"
          title="More"
          aria-label="Chat actions"
          aria-haspopup="menu"
          aria-expanded={Boolean(menu)}
          onClick={openMenu}
        >
          <Icon name="more" size={13} />
        </button>
      </span>
      </div>
    </>
  );
}

export const SessionRow = memo(SessionRowInner);
