import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";

import { ChatView } from "./components/ChatView";
import { HeaderStatus } from "./components/HeaderStatus";
import { AgentView } from "./components/agent/AgentView";
import { ChatPreviewHost } from "./components/agent/AgentPreview";
import { ArtifactsRail } from "./components/ArtifactsRail";
import { ToolsSheet } from "./components/ToolsSheet";
import { Composer } from "./components/Composer";
import { AttachmentPreview } from "./components/AttachmentPreview";
import { exportName, transcriptToMarkdown } from "./lib/transcript";
import { Icon } from "./components/Icon";
import { SecondarySidebar } from "./components/SecondarySidebar";
import { Sidebar } from "./components/Sidebar";
import { SurfaceTabs } from "./components/SurfaceTabs";
import { Overlay } from "./components/Overlay";
import { SettingsSkeleton } from "./components/SettingsSkeleton";
import { StatusBar } from "./components/StatusBar";
import { DebugPanel, Toast } from "./components/DebugPanel";
import { TitleBar } from "./components/TitleBar";
import { useChat, applyTheme } from "./store/chatStore";
import { useContextUsagePoll } from "./hooks/useContextUsagePoll";
import { useAgent } from "./store/agentStore";
import { requestPreview } from "./services/previewBus";
import { useUpdates } from "./hooks/useUpdates";
import { useFlip } from "./hooks/useFlip";
import { contextUsage } from "./services/context";
import type { ToolApproval } from "./types";

const PluginsPanel = lazy(() =>
  import("./components/PluginsDialog").then((module) => ({ default: module.PluginsDialog })),
);
const ReleaseNotesPanel = lazy(() =>
  import("./components/ReleaseNotesModal").then((module) => ({ default: module.ReleaseNotesModal })),
);
const ToolApprovalPanel = lazy(() =>
  import("./components/ToolApprovalDialog").then((module) => ({ default: module.ToolApprovalDialog })),
);
const CommandApprovalPanel = lazy(() =>
  import("./components/CommandApprovalDialog").then((module) => ({
    default: module.CommandApprovalDialog,
  })),
);
const PlanApprovalPanel = lazy(() =>
  import("./components/PlanApprovalDialog").then((module) => ({ default: module.PlanApprovalDialog })),
);
const CommandPalettePanel = lazy(() =>
  import("./components/CommandPalette").then((module) => ({ default: module.CommandPalette })),
);
const ComparePanel = lazy(() =>
  import("./components/CompareDialog").then((module) => ({ default: module.CompareDialog })),
);
const FeedbackPanel = lazy(() =>
  import("./components/FeedbackDialog").then((module) => ({ default: module.FeedbackDialog })),
);
const SettingsPanel = lazy(() =>
  import("./components/SettingsDialog").then((module) => ({ default: module.SettingsPanel })),
);
const ProfilePanel = lazy(() =>
  import("./components/ProfileDialog").then((module) => ({ default: module.ProfilePanel })),
);

export default function App() {
  // One poll for the context meter: the status bar and the composer's ring
  // both read it, so it lives at the root rather than in either widget.
  useContextUsagePoll();
  const boot = useChat((s) => s.boot);
  const bootError = useChat((s) => s.bootError);
  const error = useChat((s) => s.error);
  const dismissError = useChat((s) => s.dismissError);
  const status = useChat((s) => s.status);
  const streaming = useChat((s) => s.streaming);
  const surface = useChat((s) => s.surface);
  const theme = useChat((s) => s.theme);
  const openSettings = useChat((s) => s.openSettings);
  const settingsOpen = useChat((s) => s.settingsOpen);
  const closeSettings = useChat((s) => s.closeSettings);
  const profileOpen = useChat((s) => s.profileOpen);
  const closeProfile = useChat((s) => s.closeProfile);
  const pluginsOpen = useChat((s) => s.pluginsOpen);
  const closePlugins = useChat((s) => s.closePlugins);
  const releaseNotesOpen = useChat((s) => s.releaseNotesOpen);
  const closeReleaseNotes = useChat((s) => s.closeReleaseNotes);
  const paletteOpen = useChat((s) => s.paletteOpen);
  const closePalette = useChat((s) => s.closePalette);
  const approval = useChat((s) => s.approval);
  const commandApproval = useChat((s) => s.commandApproval);
  const planApproval = useChat((s) => s.planApproval);
  const statusBarOpen = useChat((s) => s.statusBarOpen);
  const booted = useChat((s) => s.booted);
  const newChat = useChat((s) => s.newChat);
  const toggleSidebar = useChat((s) => s.toggleSidebar);
  const attachPaths = useChat((s) => s.attachPaths);
  const handoff = useChat((s) => s.handoff);

  // A new conversation inherits the surface it was started from. Chat's new
  // chat belongs to Chat; in Agent it resets the task and opens the Agent brief.
  const startNew = useCallback(() => {
    if (useChat.getState().surface === "agent") {
      useAgent.getState().newTask();
      return;
    }
    newChat();
  }, [newChat]);
  const artifactsOpen = useChat((s) => s.artifactsOpen);
  const toggleArtifacts = useChat((s) => s.toggleArtifacts);
  const debug = useChat((s) => s.debug);
  const messages = useChat((s) => s.messages);
  const compareOpen = useChat((s) => s.compareOpen);
  const compare = useChat((s) => s.compare);
  const closeCompare = useChat((s) => s.closeCompare);
  const feedbackOpen = useChat((s) => s.feedbackOpen);
  const feedback = useChat((s) => s.feedback);
  const closeFeedback = useChat((s) => s.closeFeedback);
  const saveFeedback = useChat((s) => s.saveFeedback);
  const removeFeedback = useChat((s) => s.removeFeedback);
  const setFeedbackDraft = useChat((s) => s.setFeedbackDraft);
  const updateState = useUpdates();
  const updateNotified = useRef("");
  const approvalEscape = useRef<() => void>(() => undefined);
  const commandEscape = useRef<() => void>(() => undefined);
  const planEscape = useRef<() => void>(() => undefined);
  const lastApproval = useRef<ToolApproval | null>(null);
  if (approval) lastApproval.current = approval;
  const shownApproval = approval ?? lastApproval.current;

  useEffect(() => {
    if (!updateState || updateState.status !== "downloaded" || !updateState.latestVersion) {
      return;
    }
    if (updateNotified.current === updateState.latestVersion) return;
    updateNotified.current = updateState.latestVersion;
    useChat
      .getState()
      .notify(`Dizel ${updateState.latestVersion} is ready — restart to install`);
  }, [updateState]);

  // The generating row keeps animating for `holdMs` after the reply has already
  // arrived, so `streaming` alone turns the glow off mid-animation. Tick while a
  // recent message is still inside its hold window.
  const [nowTick, setNowTick] = useState(Date.now());
  const tail = messages[messages.length - 1];
  const holdingTail =
    tail?.role === "assistant" && Boolean(tail.holdMs)
      ? nowTick - tail.createdAt < (tail.holdMs ?? 0)
      : false;

  useEffect(() => {
    if (!holdingTail) return undefined;
    const id = window.setInterval(() => setNowTick(Date.now()), 200);
    return () => window.clearInterval(id);
  }, [holdingTail]);
  const sessionId = useChat((s) => s.sessionId);
  const [dragging, setDragging] = useState(false);
  const [ctxWarnDismissed, setCtxWarnDismissed] = useState(false);

  const budgetOverride = useChat((s) => s.budgetOverride);
  const serverUsage = useChat((s) => s.serverUsage);
  const sidecarDown = useChat((s) => s.sidecarDown);
  const restartSidecar = useChat((s) => s.restartSidecar);
  const localUsage = contextUsage(messages, status?.model_info?.ctx_len);
  // The server counts what the model actually receives. The local estimate also
  // counts messages that were never sent — after /ctxfull it claimed 100% while
  // the server reported 127 of 2,048.
  const baseUsage = serverUsage
    ? { used: serverUsage.used, total: serverUsage.total, percent: serverUsage.percent }
    : localUsage;
  // Debug /budget forces the displayed numbers so the warning can be exercised.
  const usage =
    budgetOverride === null
      ? baseUsage
      : {
          used: budgetOverride,
          total: baseUsage.total,
          percent: Math.min(100, Math.round((budgetOverride * 100) / baseUsage.total)),
        };
  // Re-arm the warning whenever the conversation changes.
  useEffect(() => setCtxWarnDismissed(false), [sessionId]);
  const showCtxWarning =
    (messages.length > 0 || budgetOverride !== null) && usage.percent >= 80 && !ctxWarnDismissed;

  useEffect(() => {
    void boot();
  }, [boot]);

  // Warm the Agent surface once the API is up so the first Chat → Agent switch
  // can morph the real composer instead of a loading placeholder. Background
  // init must not open the active task's chat while the reader is in Chat.
  useEffect(() => {
    if (!booted) return;
    void useAgent.getState().init(true);
  }, [booted]);

  // Whatever happened to the poll loop, coming back to the window should show
  // the truth rather than a stale "Loading…" left over from an earlier state.
  useEffect(() => {
    const refresh = () => {
      if (document.visibilityState === "visible") {
        void useChat.getState().refreshStatus();
      }
    };
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, []);

  // The model process can die at any moment — a bad checkpoint, an OOM, a tool
  // that took the interpreter with it. Without this the UI just stops answering.
  useEffect(() => {
    const off = window.dizel?.onSidecarDown?.((info) => {
      useChat.setState({ sidecarDown: info });
    });
    return () => off?.();
  }, []);

  // The tray's "New chat" entry talks to the renderer over IPC.
  useEffect(() => {
    const off = window.dizel?.onNewChat?.(() => startNew());
    return () => off?.();
  }, [startNew]);

  // A second launch — `dizel://session/<id>` or `--session=<id>` — hands the
  // running window a chat instead of opening a duplicate app.
  useEffect(() => {
    const off = window.dizel?.onOpenSession?.((sessionId) => {
      void useChat.getState().openSession(sessionId);
    });
    return () => off?.();
  }, []);

  // Global shortcuts. Listed in Settings → Shortcuts.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey)) return;
      const key = event.key.toLowerCase();
      const state = useChat.getState();

      if (event.shiftKey && key === "c" && state.prefs.copyLastReplyHotkey) {
        event.preventDefault();
        const lastReply = [...state.messages].reverse().find((m) => m.role === "assistant");
        if (!lastReply?.content) {
          state.notify("No reply to copy yet.");
        } else {
          navigator.clipboard.writeText(lastReply.content).then(
            () => state.notify(`Copied ${lastReply.content.length} characters.`),
            () => state.notify("Clipboard unavailable."),
          );
        }
      } else if (event.shiftKey && key === "x" && state.prefs.stopGenerationHotkey) {
        event.preventDefault();
        if (state.streaming) {
          void state.stop();
          state.notify("Stopped generation.");
        }
      } else if (event.shiftKey && key === "a") {
        // Ctrl+Shift+A would otherwise be "select all" in the composer; the
        // artifacts rail only exists once there is a transcript to draw from.
        if (state.messages.length > 0) {
          event.preventDefault();
          state.toggleArtifacts();
        }
      } else if (key === "n") {
        event.preventDefault();
        startNew();
      } else if (key === "k") {
        event.preventDefault();
        if (state.paletteOpen) state.closePalette();
        else state.openPalette();
      } else if (key === "b") {
        event.preventDefault();
        toggleSidebar();
      } else if (event.key === ",") {
        event.preventDefault();
        openSettings();
      }
    };

    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [startNew, toggleSidebar, openSettings]);

  useEffect(() => {
    applyTheme(theme);
    if (theme !== "system") return;
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => applyTheme(theme);
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, [theme]);

  // Drag files anywhere onto the window to attach them.
  useEffect(() => {
    const hasFiles = (event: DragEvent) => Boolean(event.dataTransfer?.types?.includes("Files"));

    const onOver = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      setDragging(true);
    };

    // dragleave also fires when moving between children; only a null
    // relatedTarget means the pointer actually left the window.
    const onLeave = (event: DragEvent) => {
      if (event.relatedTarget) return;
      setDragging(false);
    };

    const onDrop = (event: DragEvent) => {
      event.preventDefault();
      setDragging(false);
      const paths = Array.from(event.dataTransfer?.files ?? [])
        .map((file) => window.dizel?.pathForFile(file) ?? "")
        .filter(Boolean);
      if (paths.length > 0) void attachPaths(paths);
    };

    window.addEventListener("dragover", onOver);
    window.addEventListener("dragleave", onLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragover", onOver);
      window.removeEventListener("dragleave", onLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [attachPaths]);

  const updateBadge =
    updateState &&
    (updateState.status === "available" ||
      updateState.status === "downloading" ||
      updateState.status === "downloaded")
      ? updateState
      : null;
  const modelLoading = status?.load?.status === "loading";
  // On an empty, ready chat the composer sits inside the welcome flow; once
  // there's a conversation it drops back to its dock at the bottom.
  // Any empty chat keeps the composer inside the welcome flow — including while
  // the model loads, so it doesn't jump between layouts during startup.
  const inlineComposer = messages.length === 0;
  const composerFlip = useFlip<HTMLDivElement>(inlineComposer, {
    durationMs: 420,
    thresholdPx: 2,
  });
  return (
    <div className="app">
      <TitleBar />
      <ToolsSheet />

      <div className="app-body" data-surface={surface}>
        <Sidebar />
        <SecondarySidebar />

        <main
          className={
            (streaming || holdingTail || messages.length === 0 ? "main is-glowing" : "main") +
            (surface === "agent" ? " main-agent" : "")
          }
        >
          <div className="ambient" aria-hidden="true" />
          {surface === "agent" ? (
            <AgentView />
          ) : (
          <>
          {/* The split starts here, not at ChatView: the file panel has to reach
              the top of the window, past the header and the load bar. */}
          <div className="chat-split">
            <div className="chat-col">
              <div className="chat-header">
              <div className="chat-header-left">
                <HeaderStatus />

                {debug && (
                  <span className="debug-badge" title="Debug mode — type /help in the composer">
                    DEBUG
                  </span>
                )}

                {updateBadge && (
                  <button
                    className={`update-badge is-${updateBadge.status}`}
                    onClick={() => openSettings("About")}
                    title={
                      updateBadge.status === "downloaded"
                        ? `Dizel ${updateBadge.latestVersion} is ready — open Settings to restart`
                        : updateBadge.status === "downloading"
                          ? `Downloading Dizel ${updateBadge.latestVersion} — ${updateBadge.progress}%`
                          : `Dizel ${updateBadge.latestVersion} is available`
                    }
                    aria-label="Open update settings"
                  >
                    <Icon name="download" size={12} />
                    <span>
                      {updateBadge.status === "downloaded"
                        ? `v${updateBadge.latestVersion} ready`
                        : updateBadge.status === "downloading"
                          ? `${updateBadge.progress}%`
                          : `v${updateBadge.latestVersion}`}
                    </span>
                  </button>
                )}
              </div>

            {/* The switch is a launcher, not a permanent control: once the
                chat has messages the header belongs to the conversation. The
                wrapper stays so the header grid keeps its three columns. */}
            <div className="surface-switch is-header">
              {messages.length === 0 && <SurfaceTabs />}
            </div>

            <div className="header-actions">
              {messages.length > 0 && (
              <button
                className="hdr-btn"
                data-capability="app.export"
                onClick={() => {
                  const firstUser = messages.find((m) => m.role === "user");
                  const title = (firstUser?.content ?? "").trim().split("\n")[0].slice(0, 60);
                  void window.dizel?.saveText({
                    defaultName: exportName(),
                    contents: transcriptToMarkdown(messages, title),
                  });
                }}
                title="Export this conversation as Markdown"
                aria-label="Export conversation"
              >
                <Icon name="download" size={14} />
              </button>
              )}
              {messages.length > 0 && (
                <button
                  className="hdr-btn"
                  onClick={() => requestPreview()}
                  title="Live preview"
                  aria-label="Open live preview"
                >
                  <Icon name="monitor" size={14} />
                </button>
              )}
              <button
                className="hdr-btn"
                data-capability="artifacts"
                onClick={toggleArtifacts}
                title={artifactsOpen ? "Hide artifacts" : "Artifacts: files and code from this chat"}
                aria-label="Artifacts"
                aria-pressed={artifactsOpen}
              >
                <Icon name="folder" size={14} />
              </button>
              <button
                className="hdr-btn"
                data-capability="settings.open"
                onClick={() => openSettings()}
                title="Settings"
                aria-label="Settings"
              >
                <Icon name="settings" size={15} />
              </button>
            </div>
          </div>

          <div
            className={modelLoading || streaming ? "loadbar is-loading" : "loadbar"}
            aria-hidden="true"
          >
            <span />
          </div>

              <ChatView composerHostRef={composerFlip.ref} />

          {showCtxWarning && (
            <div className="banner-wrap">
              <div className="banner warn">
                <Icon name="alert" size={13} style={{ flexShrink: 0, marginTop: 2 }} />
                <span style={{ flex: 1 }}>
                  {usage.percent}% of the {usage.total}-token context is used — older
                  messages will start dropping from this conversation.
                </span>
                <button className="banner-action" onClick={() => void handoff()}>
                  Continue in a new chat
                </button>
                <button
                  className="banner-action"
                  onClick={() => {
                    newChat();
                    setCtxWarnDismissed(false);
                  }}
                  title="Clear this conversation and start with an empty context"
                >
                  Reset context
                </button>
                <button
                  className="banner-x"
                  onClick={() => setCtxWarnDismissed(true)}
                  aria-label="Dismiss"
                >
                  <Icon name="close" size={12} />
                </button>
              </div>
            </div>
          )}

          {sidecarDown && (
            <div className="banner-wrap">
              <div className="banner">
                <Icon name="alert" size={13} style={{ flexShrink: 0, marginTop: 2 }} />
                <span style={{ flex: 1 }}>
                  The model process stopped
                  {sidecarDown.code !== null ? ` (exit ${sidecarDown.code})` : ""}. Nothing
                  will answer until it comes back.
                </span>
                <button className="banner-action" onClick={() => void restartSidecar()}>
                  Restart
                </button>
              </div>
            </div>
          )}

          {(bootError || error) && (
            <div className="banner-wrap">
              <div className="banner">
                <Icon name="close" size={13} style={{ flexShrink: 0, marginTop: 2 }} />
                <span style={{ flex: 1 }}>{bootError ?? error}</span>
                <button className="banner-x" onClick={dismissError} aria-label="Dismiss">
                  <Icon name="close" size={12} />
                </button>
              </div>
            </div>
          )}

              {!inlineComposer && <Composer hostRef={composerFlip.ref} />}
            </div>

            <AttachmentPreview />
            <ArtifactsRail />
          </div>

          {/* Outside the chat column: the dock needs the main width so it can
              take space from the conversation instead of covering it. */}
          <ChatPreviewHost />
          </>
          )}
          <div className={statusBarOpen ? "statusbar-wrap is-open" : "statusbar-wrap"}>
            <StatusBar />
          </div>
          <DebugPanel />
          <Toast />
        </main>
      </div>

      <Overlay
        open={settingsOpen}
        onClose={closeSettings}
        label="Settings"
        className="modal settings-modal"
        initialFocus="first"
      >
        <Suspense fallback={<SettingsSkeleton chrome />}>
          <SettingsPanel />
        </Suspense>
      </Overlay>
      <Overlay
        open={profileOpen}
        onClose={closeProfile}
        label="Profile"
        className="modal profile-modal"
        initialFocus="first"
      >
        <Suspense fallback={<div className="overlay-loading" role="status">Loading profile…</div>}>
          <ProfilePanel />
        </Suspense>
      </Overlay>
      <Overlay
        open={pluginsOpen}
        onClose={closePlugins}
        label="Plugins"
        className="modal plugins-modal"
        initialFocus="first"
      >
        <Suspense fallback={<div className="overlay-loading" role="status">Loading plugins…</div>}>
          <PluginsPanel />
        </Suspense>
      </Overlay>
      <Overlay
        open={releaseNotesOpen}
        onClose={closeReleaseNotes}
        label="Release notes"
        className="modal release-notes-modal"
        initialFocus="first"
      >
        <Suspense fallback={<div className="overlay-loading" role="status">Loading release notes…</div>}>
          <ReleaseNotesPanel onClose={closeReleaseNotes} />
        </Suspense>
      </Overlay>
      <Overlay
        open={paletteOpen}
        onClose={closePalette}
        label="Command palette"
        className="command-palette"
        initialFocus={() => document.querySelector<HTMLInputElement>(".command-palette input")}
      >
        <Suspense fallback={<div className="overlay-loading" role="status">Loading commands…</div>}>
          <CommandPalettePanel />
        </Suspense>
      </Overlay>
      <Overlay
        open={compareOpen}
        onClose={closeCompare}
        label="Compare versions"
        className="modal compare-panel"
        initialFocus="first"
      >
        <Suspense fallback={<div className="overlay-loading" role="status">Loading comparison…</div>}>
          {compare && <ComparePanel state={compare} onClose={closeCompare} />}
        </Suspense>
      </Overlay>
      <Overlay
        open={feedbackOpen}
        onClose={closeFeedback}
        label="Response feedback"
        className={`modal feedback-modal${feedback?.rating === "up" ? " is-up" : " is-down"}`}
        initialFocus="first"
      >
        <Suspense fallback={<div className="overlay-loading" role="status">Loading feedback…</div>}>
          {feedback && (
            <FeedbackPanel
              state={feedback}
              onDraftChange={setFeedbackDraft}
              onSave={saveFeedback}
              onSkip={closeFeedback}
              onRemove={removeFeedback}
            />
          )}
        </Suspense>
      </Overlay>
      <Overlay
        open={Boolean(approval)}
        onClose={() => undefined}
        onEscape={() => approvalEscape.current()}
        label={shownApproval ? shownApproval.action === "delete" ? "Delete file" : "Approve file change" : "Tool approval"}
        className={`modal tool-approval${shownApproval?.action === "delete" ? " is-delete" : ""}`}
        closeOnBackdrop={false}
        initialFocus={() => document.querySelector<HTMLElement>(".tool-approval-actions button")}
      >
        <Suspense fallback={<div className="overlay-loading" role="status">Loading approval…</div>}>
          <ToolApprovalPanel onEscapeReady={(handler) => { approvalEscape.current = handler; }} />
        </Suspense>
      </Overlay>
      <Overlay
        open={Boolean(commandApproval)}
        onClose={() => undefined}
        onEscape={() => commandEscape.current()}
        label="Run command"
        className="modal tool-approval command-approval"
        closeOnBackdrop={false}
        initialFocus={() => document.querySelector<HTMLElement>(".command-approval .tool-approval-actions button")}
      >
        <Suspense fallback={<div className="overlay-loading" role="status">Loading command…</div>}>
          <CommandApprovalPanel
            onEscapeReady={(handler) => {
              commandEscape.current = handler;
            }}
          />
        </Suspense>
      </Overlay>
      <Overlay
        open={Boolean(planApproval)}
        onClose={() => undefined}
        onEscape={() => planEscape.current()}
        label="Plan approval"
        className="modal plan-approval"
        closeOnBackdrop={false}
        initialFocus={() => document.querySelector<HTMLElement>(".plan-approval-actions button")}
      >
        <Suspense fallback={<div className="overlay-loading" role="status">Loading plan…</div>}>
          <PlanApprovalPanel onEscapeReady={(handler) => { planEscape.current = handler; }} />
        </Suspense>
      </Overlay>

      {dragging && (
        <div className="drop-overlay">
          <div className="drop-card">
            <Icon name="file" size={22} />
            <strong>Drop to attach</strong>
            <span>Text and code files, up to 4 per message</span>
          </div>
        </div>
      )}
    </div>
  );
}
