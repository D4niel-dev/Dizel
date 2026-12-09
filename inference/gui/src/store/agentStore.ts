/**
 * Agent task state — the durable half of the Agent tab.
 *
 * A task is created before the first token and patched as the run moves: the
 * plan, each tool, the final report and the files it touched. The transcript
 * remains in the chat store, so the Agent surface can reopen a finished run
 * without keeping a second copy of the conversation.
 */

import { create } from "zustand";

import type {
  AgentActivity,
  AgentArtifact,
  AgentFilter,
  AgentStep,
  AgentTask,
  AgentWorkspace,
  Message,
} from "../types";
import * as api from "../services/api";
import { useChat } from "./chatStore";

const ACTIVE_KEY = "dizel.agent.active";
const MAX_ACTIVITY = 80;

type Setter = (
  partial: Partial<AgentState> | ((state: AgentState) => Partial<AgentState>),
) => void;
type Getter = () => AgentState;

interface AgentState {
  tasks: AgentTask[];
  activeId: string | null;
  workspace: AgentWorkspace | null;
  autonomy: "ask" | "auto" | "full";
  /** Full access is gated behind a risk warning before it can be selected. */
  fullAccessPrompt: boolean;
  filter: AgentFilter;
  loading: boolean;
  initialized: boolean;
  error: string | null;

  init: (background?: boolean) => Promise<void>;
  retry: () => Promise<void>;
  refresh: () => Promise<void>;
  newTask: () => void;
  select: (id: string) => Promise<void>;
  start: (
    goal: string,
    options?: { autonomy?: "ask" | "auto" | "full"; workspace?: string; title?: string },
  ) => Promise<void>;
  followUp: (text: string) => Promise<void>;
  spawnSubAgent: (parentId: string, goal: string) => Promise<void>;
  runTask: (id: string) => Promise<void>;
  stop: () => Promise<void>;
  remove: (id: string) => Promise<void>;
  setFilter: (filter: AgentFilter) => void;
  requestAutonomy: (autonomy: "ask" | "auto" | "full") => void;
  confirmFullAccess: () => void;
  cancelFullAccess: () => void;
  chooseWorkspace: () => Promise<void>;
  setWorkspace: (path: string) => Promise<void>;
}

let watchOff: (() => void) | null = null;
let stopRequested = false;
let activityTimer: ReturnType<typeof setTimeout> | null = null;
let writeQueue: Promise<unknown> = Promise.resolve();

/** The desktop shell can open this tab before the local service has a socket. */
function withTimeout<T>(work: Promise<T>, ms = 7000): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error("The local service is still starting. Agent will reconnect in a moment."));
    }, ms);
    work.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (error) => {
        clearTimeout(timer);
        reject(error);
      },
    );
  });
}

function saveActive(id: string | null): void {
  try {
    if (id) localStorage.setItem(ACTIVE_KEY, id);
    else localStorage.removeItem(ACTIVE_KEY);
  } catch {
    /* private mode */
  }
}

function localPatch(set: Setter, id: string, patch: Partial<AgentTask>): void {
  set((state) => ({
    tasks: state.tasks.map((task) => (task.id === id ? { ...task, ...patch } : task)),
  }));
}

/** Serialized so a burst of tool events cannot interleave read-modify-writes. */
function persistPatch(id: string, patch: Partial<AgentTask>): Promise<unknown> {
  writeQueue = writeQueue
    .then(() => api.updateAgentTask(id, patch))
    .catch(() => undefined);
  return writeQueue;
}

function queueActivity(id: string, activity: AgentActivity[]): void {
  if (activityTimer) clearTimeout(activityTimer);
  activityTimer = setTimeout(() => {
    activityTimer = null;
    void persistPatch(id, { activity });
  }, 500);
}

function collectActivity(messages: Message[]): AgentActivity[] {
  const rows = new Map<string, AgentActivity>();
  for (const message of messages) {
    for (const tool of message.tools ?? []) {
      const row: AgentActivity = {
        id: tool.id,
        name: tool.name,
        detail: tool.detail,
        status: tool.status,
        path: tool.path,
        action: tool.action,
        additions: tool.additions,
        deletions: tool.deletions,
      };
      // A tool is patched from running to done under the same id. Map preserves
      // the original insertion order, so the timeline stays chronological.
      rows.set(String(tool.id), row);
    }
  }
  return Array.from(rows.values()).slice(-MAX_ACTIVITY);
}

function artifactAction(value?: string): AgentArtifact["action"] | null {
  if (!value) return null;
  if (value.includes("delete")) return "delete";
  if (value.includes("edit")) return "edit";
  if (value.includes("write") || value.includes("create")) return "write";
  return null;
}

function collectArtifacts(activity: AgentActivity[]): AgentArtifact[] {
  const rows = new Map<string, AgentArtifact>();
  for (const item of activity) {
    const action = artifactAction(item.action);
    if (!item.path || !action) continue;
    rows.set(item.path, {
      path: item.path,
      action,
      additions: item.additions,
      deletions: item.deletions,
    });
  }
  return Array.from(rows.values());
}

/**
 * Private context for an Agent turn. This is not a task brief: the user's
 * message is sent exactly as typed. It only names the workspace, carries any
 * attached prompt skills, and makes clear that tool choice belongs to the
 * model. Keeping it in the system prompt means the transcript stays a normal
 * conversation rather than a hidden script wrapped around every message.
 */
function buildAgentContext(workspace: string, skillPrompts: string[] = []): string {
  const lines = [
    "You are Dizel Agent, working directly in the user's project.",
    workspace ? "Workspace: " + workspace : "Workspace: the current project.",
    "",
    "You can inspect and change files, run commands, search the web, and call any available tool.",
    "The preview tool is a live local app surface, not a screenshot: use it to run and show",
    "websites, web apps, dashboards, games, notebooks, or any program that serves localhost.",
    "Choose the tools and their order from the request itself; there is no required plan step.",
    "Inspect before editing, keep changes inside the workspace, and only claim actions the tools confirm.",
    "When the work is finished, say briefly what changed and how the user can check it.",
  ];
  if (skillPrompts.length > 0) {
    lines.push("", "Prompt skills the user attached to this chat:");
    skillPrompts.forEach((prompt, index) => {
      lines.push("", `--- Skill ${index + 1} ---`, prompt.trim());
    });
  }
  return lines.join("\n");
}

function labelSession(sessionId: string, title: string): Promise<unknown> {
  return (async () => {
    try {
      const existing = useChat.getState().sessions.find((row) => row.id === sessionId);
      const tags = Array.from(new Set([...(existing?.tags ?? []), "agent"]));
      await api.setSessionTags(sessionId, tags);
      await api.renameSession(sessionId, title);
      await useChat.getState().loadSessions();
    } catch {
      /* tagging is a convenience; the task still owns the run */
    }
  })();
}

async function finishTask(
  id: string,
  startedAt: number,
  set: Setter,
  get: Getter,
): Promise<void> {
  const chat = useChat.getState();
  const task = get().tasks.find((row) => row.id === id);
  if (!task) return;

  const last = [...chat.messages].reverse().find((message) => message.role === "assistant");
  const failed = !stopRequested && Boolean(last?.failed || chat.error);
  const status: AgentTask["status"] = stopRequested
    ? "stopped"
    : failed
      ? "failed"
      : "done";
  const activity = collectActivity(chat.messages);
  const plan: AgentStep[] = task.plan.map((step) => ({
    ...step,
    status: status === "done" ? "done" : status === "failed" ? "failed" : step.status,
  }));
  const patch: Partial<AgentTask> = {
    status,
    result: (last?.content ?? "").slice(0, 200_000),
    error: failed ? chat.error ?? "The run ended without a reply." : "",
    elapsed_ms: Math.max(0, Date.now() - startedAt),
    activity,
    artifacts: collectArtifacts(activity),
    plan,
  };
  localPatch(set, id, patch);
  await persistPatch(id, patch);

  if (chat.sessionId) void labelSession(chat.sessionId, task.title);
  watchOff?.();
  watchOff = null;
  stopRequested = false;
}

function watchTask(id: string, set: Setter, get: Getter): void {
  watchOff?.();
  watchOff = useChat.subscribe((state, previous) => {
    const task = get().tasks.find((row) => row.id === id);
    if (!task) return;

    if (state.sessionId && state.sessionId !== previous.sessionId) {
      localPatch(set, id, { session_id: state.sessionId });
      void persistPatch(id, { session_id: state.sessionId });
      // Name it now: a failed run never reaches finishTask(), and the saved
      // file kept the internal brief as its title.
      const title = get().tasks.find((row) => row.id === id)?.title;
      if (title) void labelSession(state.sessionId, title);
    }

    const plan = state.planApproval;
    if (plan && plan.id !== previous.planApproval?.id) {
      const steps: AgentStep[] = plan.steps.map((text, index) => ({
        text,
        status: index === 0 ? "active" : "pending",
      }));
      localPatch(set, id, { plan: steps, status: "waiting" });
      void persistPatch(id, { plan: steps, status: "waiting" });
    }

    const waitingApproval = state.approval ?? state.commandApproval;
    const previousWaiting = previous.approval ?? previous.commandApproval;
    if (waitingApproval && waitingApproval.id !== previousWaiting?.id) {
      localPatch(set, id, { status: "waiting" });
      void persistPatch(id, { status: "waiting" });
    } else if (!waitingApproval && previousWaiting) {
      localPatch(set, id, { status: "running" });
      void persistPatch(id, { status: "running" });
    }
    if (!state.planApproval && previous.planApproval) {
      localPatch(set, id, { status: "running" });
      void persistPatch(id, { status: "running" });
    }

    if (state.streaming && task.status !== "running") {
      localPatch(set, id, { status: "running" });
      void persistPatch(id, { status: "running" });
    }

    const activity = collectActivity(state.messages);
    const changed =
      activity.length !== task.activity.length ||
      activity.some((row, index) => row.status !== task.activity[index]?.status);
    if (changed) {
      localPatch(set, id, { activity });
      queueActivity(id, activity);
    }
  });
}

function findTask(tasks: AgentTask[], id: string | null): AgentTask | undefined {
  return id ? tasks.find((task) => task.id === id) : undefined;
}

export const useAgent = create<AgentState>()((set, get) => ({
  tasks: [],
  activeId: null,
  workspace: null,
  autonomy: "ask",
  fullAccessPrompt: false,
  filter: "active",
  loading: false,
  initialized: false,
  error: null,

  // `background` is kept for the boot call; the surface no longer resumes a
  // task on start, so nothing differs between the two entry points.
  init: async (_background = false) => {
    if (get().initialized || get().loading) return;
    set({ loading: true, error: null });
    try {
      const [listed, workspace] = await Promise.all([
        withTimeout(api.listAgentTasks()),
        withTimeout(api.getAgentWorkspace()),
      ]);
      let tasks = listed.items;
      const streaming = useChat.getState().streaming;
      if (!streaming) {
        // A process restart cannot leave a live stream behind. Showing a stale
        // "Running" forever is worse than an honest pause.
        tasks = await Promise.all(
          tasks.map(async (task) => {
            if (task.status !== "running" && task.status !== "waiting") return task;
            const paused: AgentTask = { ...task, status: "paused" };
            await api.updateAgentTask(task.id, { status: "paused" }).catch(() => undefined);
            return paused;
          }),
        );
      }
      // The surface opens on the brief. Reopening the last task made the tab
      // look like it was resuming a chat the user had already left; the task
      // is still one click away in the list.
      saveActive(null);
      set({
        tasks,
        workspace,
        activeId: null,
        loading: false,
        initialized: true,
      });
    } catch (error) {
      // Render the brief anyway; a failed bootstrap should never leave the
      // whole surface behind a permanent loading row.
      set({ loading: false, initialized: true, error: (error as Error).message });
    }
  },

  retry: async () => {
    set({ initialized: false, loading: false, error: null });
    await get().init();
  },

  refresh: async () => {
    try {
      const [listed, workspace] = await Promise.all([
        api.listAgentTasks(),
        api.getAgentWorkspace(),
      ]);
      set({ tasks: listed.items, workspace, initialized: true });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  newTask: () => {
    useChat.getState().newChat();
    stopRequested = false;
    saveActive(null);
    set({ activeId: null, fullAccessPrompt: false, error: null });
  },

  select: async (id) => {
    const task = get().tasks.find((row) => row.id === id);
    if (!task) return;
    saveActive(id);
    set({ activeId: id, autonomy: task.autonomy, fullAccessPrompt: false, error: null });

    const chat = useChat.getState();
    if (chat.streaming && chat.sessionId !== task.session_id) await chat.stop();
    if (task.session_id) {
      if (useChat.getState().sessionId !== task.session_id) {
        await useChat.getState().openSession(task.session_id);
      }
    } else if (useChat.getState().messages.length > 0) {
      useChat.getState().newChat();
    }

    try {
      const workspace = await api.setAgentWorkspace(task.workspace);
      set({ workspace });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  start: async (goal, options) => {
    const text = goal.trim();
    if (!text) return;
    const chat = useChat.getState();
    if (!chat.status?.is_ready) {
      set({ error: "Load a model before starting an Agent task." });
      return;
    }

    const autonomy = options?.autonomy ?? get().autonomy;
    const workspace = options?.workspace ?? get().workspace?.root ?? "";
    set({ loading: true, error: null });
    try {
      const task = await api.createAgentTask({
        goal: text,
        title: options?.title ?? "",
        workspace,
        autonomy,
      });
      set((state) => ({
        tasks: [task, ...state.tasks],
        activeId: task.id,
        autonomy,
        loading: false,
      }));
      saveActive(task.id);
      // The task is the source of truth for its folder: the request may have
      // left it empty so the backend could apply the default root.
      const runWorkspace = task.workspace || workspace;
      if (useChat.getState().streaming) await useChat.getState().stop();
      await api.setTools(true);
      const applied = await api.setAgentWorkspace(runWorkspace);
      set({ workspace: applied });
      // newChat clears the tray. Attached files are reattached for the send,
      // and prompt skills travel in the private system context below.
      const tray = useChat.getState();
      const attachments = tray.attachments;
      const attachedSkills = tray.attachedSkills;
      useChat.getState().newChat();
      // The run belongs to the Agent surface even after the shared transcript
      // is reset; keep the tab pinned before the first stream event lands.
      useChat.getState().setSurface("agent");
      if (attachments.length > 0) {
        useChat.setState({ attachments });
      }
      stopRequested = false;
      watchTask(task.id, set, get);
      const startedAt = Date.now();
      localPatch(set, task.id, { status: "running" });
      void persistPatch(task.id, { status: "running" });
      await useChat.getState().send(text, {
        displayText: text,
        fullAccess: autonomy === "full",
        autoApproveWrites: autonomy !== "ask",
        // Without this the first turn is an ordinary Chat stream: the
        // backend cannot attach it to the task or inherit its workspace.
        agentTaskId: task.id,
        workspace: runWorkspace,
        systemAddendum: buildAgentContext(
          runWorkspace,
          attachedSkills.map((skill) => skill.prompt),
        ),
      });
      await finishTask(task.id, startedAt, set, get);
    } catch (error) {
      const message = (error as Error).message;
      set({ loading: false, error: message });
      const active = get().activeId;
      if (active) {
        localPatch(set, active, { status: "failed", error: message });
        void persistPatch(active, { status: "failed", error: message });
      }
    }
  },

  followUp: async (text) => {
    const task = findTask(get().tasks, get().activeId);
    if (!task) return;
    const message = text.trim();
    if (!message) return;
    if (!task.session_id) {
      await get().start(message, {
        autonomy: task.autonomy,
        workspace: task.workspace,
        title: task.title,
      });
      return;
    }

    set({ error: null });
    const chat = useChat.getState();
    if (chat.streaming) await chat.stop();
    stopRequested = false;
    if (task.session_id && useChat.getState().sessionId !== task.session_id) {
      await useChat.getState().openSession(task.session_id);
    }
    try {
      await api.setTools(true);
      const applied = await api.setAgentWorkspace(task.workspace);
      set({ workspace: applied });
      watchTask(task.id, set, get);
      const startedAt = Date.now();
      localPatch(set, task.id, { status: "running", error: "" });
      void persistPatch(task.id, { status: "running", error: "" });
      await useChat.getState().send(message, {
        displayText: message,
        fullAccess: task.autonomy === "full",
        autoApproveWrites: task.autonomy !== "ask",
        agentTaskId: task.id,
        workspace: task.workspace,
        systemAddendum: buildAgentContext(task.workspace),
      });
      await finishTask(task.id, startedAt, set, get);
    } catch (error) {
      const detail = (error as Error).message;
      localPatch(set, task.id, { status: "failed", error: detail });
      void persistPatch(task.id, { status: "failed", error: detail });
      set({ error: detail });
    }
  },

  runTask: async (id) => {
    const task = findTask(get().tasks, id);
    if (!task) return;
    if (useChat.getState().streaming) await useChat.getState().stop();

    saveActive(id);
    set({ activeId: id, autonomy: task.autonomy, fullAccessPrompt: false, error: null });

    if (task.session_id) {
      await get().select(id);
      await get().followUp(
        "Continue from where you left off and finish the remaining work.",
      );
      return;
    }

    const chat = useChat.getState();
    if (!chat.status?.is_ready) {
      set({ error: "Load a model before starting this sub-agent." });
      return;
    }

    try {
      await api.setTools(true);
      const applied = await api.setAgentWorkspace(task.workspace);
      set({ workspace: applied });
      if (useChat.getState().messages.length > 0) useChat.getState().newChat();
      stopRequested = false;
      watchTask(task.id, set, get);
      const startedAt = Date.now();
      localPatch(set, task.id, { status: "running", error: "" });
      void persistPatch(task.id, { status: "running", error: "" });
      await useChat.getState().send(task.goal, {
        displayText: task.goal,
        fullAccess: task.autonomy === "full",
        autoApproveWrites: task.autonomy !== "ask",
        agentTaskId: task.id,
        workspace: task.workspace,
        systemAddendum: buildAgentContext(task.workspace),
      });
      await finishTask(task.id, startedAt, set, get);
    } catch (error) {
      const detail = (error as Error).message;
      localPatch(set, task.id, { status: "failed", error: detail });
      void persistPatch(task.id, { status: "failed", error: detail });
      set({ error: detail });
    }
  },

  spawnSubAgent: async (parentId, goal) => {
    const parent = findTask(get().tasks, parentId);
    if (!parent) throw new Error("That task is no longer open.");
    const text = goal.trim();
    if (!text) throw new Error("Give the sub-agent a job first.");
    const open = get().tasks.filter(
      (row) =>
        row.parent_id === parentId &&
        !["done", "failed", "stopped"].includes(row.status),
    );
    if (open.length >= 4) {
      throw new Error("This task already has four open sub-agents.");
    }
    const child = await api.createAgentTask({
      goal: text,
      workspace: parent.workspace || get().workspace?.root || "",
      autonomy: parent.autonomy,
      parent_id: parentId,
    });
    set((state) => ({ tasks: [child, ...state.tasks], error: null }));
  },

  stop: async () => {
    stopRequested = true;
    await useChat.getState().stop();
    const id = get().activeId;
    if (!id) return;
    const task = findTask(get().tasks, id);
    if (!task?.session_id || !useChat.getState().streaming) {
      localPatch(set, id, { status: "stopped" });
      await persistPatch(id, { status: "stopped" });
    }
  },

  remove: async (id) => {
    try {
      const children = get().tasks.filter((task) => task.parent_id === id);
      await Promise.all(
        children.map((child) => api.deleteAgentTask(child.id).catch(() => undefined)),
      );
      await api.deleteAgentTask(id);
      set((state) => {
        const removed = new Set([id, ...children.map((child) => child.id)]);
        const tasks = state.tasks.filter((task) => !removed.has(task.id));
        const activeId = removed.has(state.activeId ?? "") ? null : state.activeId;
        saveActive(activeId);
        return { tasks, activeId };
      });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  setFilter: (filter) => set({ filter }),

  requestAutonomy: (autonomy) => {
    // Turning Full access on is the one mode change that needs an explicit
    // acknowledgement. Selecting it again while already on does nothing.
    if (autonomy === "full" && get().autonomy !== "full") {
      set({ fullAccessPrompt: true });
      return;
    }
    set({ autonomy, fullAccessPrompt: false });
  },

  confirmFullAccess: () => set({ autonomy: "full", fullAccessPrompt: false }),

  cancelFullAccess: () => set({ fullAccessPrompt: false }),

  chooseWorkspace: async () => {
    const bridge = window.dizel;
    if (!bridge?.pickDirectory) {
      set({ error: "Choosing a folder is only available in the desktop app." });
      return;
    }
    try {
      const path = await bridge.pickDirectory();
      if (!path) return;
      await get().setWorkspace(path);
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  setWorkspace: async (path) => {
    try {
      const workspace = await api.setAgentWorkspace(path);
      set({ workspace, error: null });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },
}));
