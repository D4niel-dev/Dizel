import { useEffect, useMemo, useRef, useState } from "react";

import { Icon } from "../Icon";
import { useAgent } from "../../store/agentStore";
import { useChat } from "../../store/chatStore";
import { modelName } from "../../services/model";
import { AgentBrief } from "./AgentBrief";
import { AgentConversation } from "./AgentConversation";
import { AgentFullAccessDialog } from "./AgentFullAccessDialog";
import { HeaderStatus } from "../HeaderStatus";
import { AgentInspector } from "./AgentInspector";
import { AgentMark } from "./AgentMark";
import { AgentPreviewOverlay } from "./AgentPreview";
import { AgentRun } from "./AgentRun";
import { SurfaceTabs } from "../SurfaceTabs";
import { requestPreview, subscribePreview, type PreviewIntent } from "../../services/previewBus";

// v2: these panels now start closed. The version suffix stops an older
// "open" preference from re-opening them on first launch.
const PANEL_KEY = "dizel.agent.workbench.v3";

function readPanelPreference(): boolean | null {
  try {
    const value = window.localStorage.getItem(PANEL_KEY);
    return value === null ? null : value === "1";
  } catch {
    return null;
  }
}

function writePanelPreference(open: boolean) {
  try {
    window.localStorage.setItem(PANEL_KEY, open ? "1" : "0");
  } catch {
    // A locked-down profile can refuse storage; the dock still works for this mount.
  }
}

export function AgentView() {
  const tasks = useAgent((state) => state.tasks);
  const activeId = useAgent((state) => state.activeId);
  const workspace = useAgent((state) => state.workspace);
  const loading = useAgent((state) => state.loading);
  const error = useAgent((state) => state.error);
  const initialized = useAgent((state) => state.initialized);
  const init = useAgent((state) => state.init);
  const retry = useAgent((state) => state.retry);
  const newTask = useAgent((state) => state.newTask);
  const select = useAgent((state) => state.select);
  const start = useAgent((state) => state.start);
  const followUp = useAgent((state) => state.followUp);
  const spawnSubAgent = useAgent((state) => state.spawnSubAgent);
  const runTask = useAgent((state) => state.runTask);
  const stop = useAgent((state) => state.stop);
  const openSettings = useChat((state) => state.openSettings);
  const chatError = useChat((state) => state.error);
  const dismissChatError = useChat((state) => state.dismissError);
  const status = useChat((state) => state.status);
  const streaming = useChat((state) => state.streaming);
  const sessionId = useChat((state) => state.sessionId);

  const [goal, setGoal] = useState("");
  const [mode, setMode] = useState<"chat" | "task">("chat");
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewIntent, setPreviewIntent] = useState<PreviewIntent | null>(null);
  const previewNonce = useRef(0);
  const [panelOpen, setPanelOpen] = useState(() => {
    if (typeof window === "undefined") return true;
    // On desktop the workbench floats over the stage as a compact card. On a
    // narrow window it becomes a modal overlay, so it always starts closed.
    if (!window.matchMedia("(min-width: 1120px)").matches) return false;
    // The workbench is the run panel: progress, outputs and the workspace all
    // live here, so it opens with a task instead of floating over the stage.
    return readPanelPreference() ?? true;
  });
  const scrollRef = useRef<HTMLDivElement>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const retried = useRef(false);
  const sessionRestored = useRef(false);

  // Closing is a disclosure action. If focus was inside the panel, return it
  // to the trigger instead of dropping it on a hidden element.
  const closePanel = (returnFocus = false) => {
    const fromPanel = panelRef.current?.contains(document.activeElement) ?? false;
    setPanelOpen(false);
    writePanelPreference(false);
    if (returnFocus || fromPanel) {
      window.requestAnimationFrame(() => toggleRef.current?.focus({ preventScroll: true }));
    }
  };

  useEffect(() => {
    void init();
  }, [init]);

  useEffect(
    () =>
      subscribePreview((intent) => {
        if (intent.close) {
          setPreviewOpen(false);
          return;
        }
        setPreviewIntent({ ...intent, nonce: ++previewNonce.current });
        setPreviewOpen(true);
      }),
    [],
  );

  useEffect(() => {
    const desktop = window.matchMedia("(min-width: 1120px)");
    const onChange = (event: MediaQueryListEvent) => {
      if (!event.matches) setPanelOpen(false);
    };
    desktop.addEventListener("change", onChange);
    return () => desktop.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    if (!panelOpen) return undefined;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") closePanel();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [panelOpen]);

  const activeTask = useMemo(
    () => tasks.find((task) => task.id === activeId) ?? null,
    [tasks, activeId],
  );

  useEffect(() => {
    // No task, no preview: it renders the workspace a run is working in.
    if (!activeTask) setPreviewOpen(false);
  }, [activeTask]);

  // New task clears the active id from anywhere in the surface, including the
  // sidebar. Drop the previous run's draft and leave the task dashboard behind.
  useEffect(() => {
    if (activeId) return;
    setGoal("");
    setMode("chat");
  }, [activeId]);

  // The boot preload deliberately avoids changing the Chat session. When the
  // Agent surface opens, bring its active task's conversation in exactly once.
  // A live Chat stream owns the transcript until it settles; openSession would
  // refuse the switch anyway, so wait instead of marking the restore as done.
  useEffect(() => {
    if (!initialized || sessionRestored.current || streaming) return;
    sessionRestored.current = true;
    if (activeTask?.session_id && activeTask.session_id !== sessionId) {
      void useChat.getState().openSession(activeTask.session_id);
    }
  }, [activeTask, initialized, sessionId, streaming]);
  const topTasks = useMemo(() => tasks.filter((task) => !task.parent_id), [tasks]);
  // Openable even when empty: the panel is how you discover tasks at all.
  const subagents = useMemo(
    () => (activeTask ? tasks.filter((task) => task.parent_id === activeTask.id) : []),
    [tasks, activeTask],
  );
  const parentTask = useMemo(
    () =>
      activeTask?.parent_id
        ? (tasks.find((task) => task.id === activeTask.parent_id) ?? null)
        : null,
    [tasks, activeTask],
  );
  const model = useMemo(() => modelName(status), [status]);
  const modelReady = Boolean(status?.is_ready);
  // A preview is workspace-scoped, not task-scoped. Prefer the task that is
  // open, then the shell workspace, and let an inline card name its own root.
  const previewWorkspace =
    previewIntent?.workspace || activeTask?.workspace || workspace?.root || "";
  const live = Boolean(
    activeTask &&
      (activeTask.status === "running" ||
        activeTask.status === "waiting" ||
        activeTask.status === "queued"),
  );
  // First use looks like a launch pad, not a project manager with empty panels.
  const solo = !activeTask && topTasks.length === 0;

  // The first paint can beat the local service by a few seconds. Once the
  // model reports ready, try the list once more without hammering a dead port.
  useEffect(() => {
    if (!modelReady || retried.current || !error || tasks.length > 0) return undefined;
    retried.current = true;
    const timer = window.setTimeout(() => void retry(), 700);
    return () => window.clearTimeout(timer);
  }, [modelReady, error, tasks.length, retry]);

  // Only follow the tail when the reader is already near it; jumping the
  // viewport while someone reads an earlier step is hostile.
  useEffect(() => {
    const node = scrollRef.current;
    if (!node || !live || mode !== "task") return;
    const distance = node.scrollHeight - node.scrollTop - node.clientHeight;
    if (distance < 260) {
      node.scrollTo({ top: node.scrollHeight, behavior: "smooth" });
    }
  }, [activeTask?.activity.length, activeTask?.result, live, mode]);

  // A task opens on its conversation, not on the run report: the Agent surface
  // is the Chat transcript with the Agent composer underneath.
  useEffect(() => {
    if (!activeTask) return;
    setMode("chat");
    setGoal("");
  }, [activeTask?.id]);

  const showChat = () => setMode("chat");
  const showTask = () => setMode("task");

  const startTask = async (text: string) => {
    // Clear before the run, not after. `start` resolves when the whole task is
    // done, so the old clear ran minutes later and wiped whatever the reader
    // had typed into the follow-up box in the meantime.
    setGoal("");
    await start(text);
    if (useAgent.getState().activeId) {
      setMode("chat");
    } else {
      // The run was refused (no model loaded, say). Give the prompt back.
      setGoal(text);
    }
  };

  // "New task" must land the cursor in the composer. Clearing the active id
  // while the brief is already on screen changed nothing visible, so the
  // button read as dead.
  const startNewTask = () => {
    setGoal("");
    newTask();
    window.setTimeout(() => {
      document
        .querySelector<HTMLTextAreaElement>(".ag-brief textarea, .composer textarea")
        ?.focus();
    }, 60);
  };

  const followUpTask = async (text: string) => {
    // Same reason as `startTask`: the composer stays on screen while the run
    // streams, so a prompt that never leaves the box reads as "it didn't
    // send", and the delayed clear then ate the next prompt typed during it.
    setGoal("");
    await followUp(text);
  };

  // Commit & push is a task for the Agent, not a silent git command: the run
  // stays visible, approvals still apply, and the push happens in the same
  // shared terminal the workbench shows.
  const commitPush = () => {
    const instruction =
      "Review the working tree, stage the relevant changes, write a concise commit message, " +
      "then commit and push the current branch. Ask before anything destructive or history-rewriting.";
    if (live) {
      useAgent.setState({ error: "Stop this run before committing and pushing." });
      return;
    }
    if (streaming) {
      useAgent.setState({ error: "Wait for the current reply to finish." });
      return;
    }
    if (activeTask) {
      void followUp(instruction);
      return;
    }
    void startTask(instruction);
  };

  return (
    <div
      className={
        "ag-shell" +
        (activeTask ? "" : " is-empty") +
        (solo ? " is-solo" : "") +
        (panelOpen ? " has-run-panel" : "")
      }
    >
      <section className="ag-stage" aria-label="Agent workspace">
        <header
          className={
            "ag-top" +
            (solo ? " is-solo-top" : "") +
            (!activeTask ? " is-new" : "")
          }
        >
          <div className="ag-top-left">
            <HeaderStatus />
            {!solo && (
              <>
                <span className="ag-top-mark">
                  <AgentMark size={17} />
                </span>
                <span className="ag-top-name">Agent</span>
                {/* The task title only earns a slot once there is a task. The
                    "New task" placeholder named a button that is already
                    right there. */}
                {activeTask && (
                  <>
                    <span className="ag-top-rule" aria-hidden="true" />
                    <span className="ag-top-sub">
                      {(activeTask.parent_id ? "Sub-agent · " : "") +
                        activeTask.title}
                    </span>
                  </>
                )}
              </>
            )}
          </div>

          {/* Same rule as Chat: once a task session is open, the switch has
              done its job. The wrapper stays so the header grid keeps three
              columns. */}
          <div className="surface-switch is-header">
            {!activeTask && <SurfaceTabs />}
          </div>

          <div className="ag-top-right">
            {activeTask && (
              <button
                type="button"
                className={"ag-preview-toggle" + (previewOpen ? " is-on" : "")}
                aria-label="Open live preview"
                aria-expanded={previewOpen}
                title="Live preview"
                onClick={() => {
                  setPreviewIntent({ nonce: ++previewNonce.current });
                  setPreviewOpen(true);
                }}
              >
                <Icon name="monitor" size={14} />
              </button>
            )}
            <button
              ref={toggleRef}
              type="button"
              className="ag-wb-toggle"
              aria-label={panelOpen ? "Close workbench" : "Open workbench"}
              aria-expanded={panelOpen}
              title={panelOpen ? "Close workbench" : "Open workbench"}
              onClick={() => {
                const next = !panelOpen;
                setPanelOpen(next);
                writePanelPreference(next);
              }}
            >
              <Icon name={panelOpen ? "panelCollapse" : "panelExpand"} size={14} />
            </button>
            {activeTask && (
              <button
                type="button"
                className="ag-top-new"
                onClick={startNewTask}
              >
                <Icon name="plus" size={13} />
                New Task
              </button>
            )}
            <button
              type="button"
              className="ag-top-settings"
              aria-label="Agent settings"
              title="Model and chat settings"
              onClick={() => openSettings("Chat")}
            >
              <Icon name="settings" size={14} />
            </button>
          </div>
        </header>

        {(error || chatError) && (
          <div className="ag-error" role="alert">
            <Icon name="alert" size={15} />
            <span>{error || chatError}</span>
            <button
              type="button"
              aria-label="Dismiss"
              onClick={() => {
                useAgent.setState({ error: null });
                dismissChatError();
              }}
            >
              <Icon name="close" size={12} />
            </button>
          </div>
        )}

        {!initialized ? (
          <div className="ag-loading" role="status">
            <span className="ag-spinner" />
            Opening the task workspace…
          </div>
        ) : activeTask && mode === "task" ? (
          <div className="ag-scroll" ref={scrollRef}>
            <AgentRun
              task={activeTask}
              workspace={activeTask.workspace || workspace?.root || ""}
              model={model}
              live={live}
              onStop={stop}
              onFollowUp={followUp}
              onOpenChat={showChat}
            />
          </div>
        ) : activeTask ? (
          <AgentConversation
            task={activeTask}
            live={live}
            goal={goal}
            setGoal={setGoal}
            onFollowUp={(text) => void followUpTask(text)}
            onShowTask={showTask}
            onStop={stop}
          />
        ) : (
          <div className="ag-scroll is-brief" ref={scrollRef}>
            <AgentBrief
              goal={goal}
              setGoal={setGoal}
              onStart={(text) => void startTask(text)}
              loading={loading}
            />
          </div>
        )}

        {!activeTask && !solo && !streaming && (
          <span className="ag-stage-foot">
            Agent records stay in <code>.dizel</code> · local only
          </span>
        )}

        <AgentPreviewOverlay
          open={previewOpen}
          workspace={previewWorkspace}
          intent={previewIntent}
          onClose={() => setPreviewOpen(false)}
        />
      </section>

      {panelOpen && (
        <button
          type="button"
          className="ag-wb-scrim"
          aria-label="Close workbench"
          onClick={() => closePanel(true)}
        />
      )}

      <div
        ref={panelRef}
        className={"ag-wb-dock" + (panelOpen ? " is-open" : "")}
        aria-hidden={!panelOpen}
      >
        <AgentInspector
          isOpen={panelOpen}
          onClose={() => closePanel(true)}
          task={activeTask}
          workspace={workspace}
          model={model}
          subagents={subagents}
          parentTask={parentTask}
          onSpawnSubagent={async (goal) => {
            if (activeTask) await spawnSubAgent(activeTask.id, goal);
          }}
          onRunSubagent={runTask}
          onOpenSubagent={(id) => void select(id)}
          onOpenChat={showChat}
          onCommitPush={commitPush}
          onPreviewFile={(path) => requestPreview({ workspace: workspace?.root, target: path })}
        />
      </div>

      <AgentFullAccessDialog />
    </div>
  );
}
