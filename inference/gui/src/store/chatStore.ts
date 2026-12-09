import { create } from "zustand";

import type {
  Attachment,
  AttachedSkill,
  ChatStatus,
  CommandApproval,
  FeedbackRating,
  Fork,
  Message,
  MessageFeedback,
  ModelEntry,
  ThoughtSegment,
  PlanApproval,
  Prefs,
  ProfileDetails,
  ProviderInfo,
  RecentModelEntry,
  SavedPrompt,
  SessionSummary,
  SkillInfo,
  StartupPhase,
  SubagentRun,
  StreamEvent,
  ToolApproval,
  ToolCall,
  Verbosity,
  WorkspaceView,
  Surface,
} from "../types";
import {
  applyVariants,
  assistantTurnIndex,
  loadVariants,
  saveVariants,
} from "../lib/variants";
import type {
  RecentChat,
  DictationState,
  ContextUsage,
  TrustState,
  PreviewData,
} from "../services/api";
import { resetSidecar } from "../services/sidecar";
import * as api from "../services/api";
import { resetApi } from "../services/api";
import { startRecording } from "../services/audio";
import { modelName } from "../services/model";
import { getFeedback, persistFeedback } from "../lib/feedback";
import type { Recorder } from "../services/audio";
import { CATEGORY_ORDER, DEBUG_COMMAND_NAMES } from "../services/commands";
import { requestPreview } from "../services/previewBus";
import {
  normalizeEffort,
  normalizeSpeed,
  type FastSpeed,
  type ThinkingEffort,
} from "../services/modes";
import { LATEST_VERSION } from "../services/releaseNotes";
import { restoreTranscript } from "../lib/history";

export type ThemeName = "dark" | "light" | "dark-blue" | "system";
export type MicState = "idle" | "recording" | "transcribing";

export interface CompareDialogState {
  messageId: string;
  versions: Message[];
  currentIndex: number;
}

/** A one-off answer from another provider/model, kept out of the transcript. */
export interface ComparisonState {
  status: "running" | "done" | "error";
  provider: string;
  model: string;
  text: string;
  elapsedMs: number;
  error: string | null;
}

export interface FeedbackDialogState {
  sessionId: string;
  messageId: string;
  turn: number;
  content: string;
  prompt: string;
  model: string;
  provider: string;
  rating: FeedbackRating;
  reasons: string[];
  note: string;
  hasFeedback: boolean;
  createdAt: number;
}

export interface ToastState {
  id: number;
  message: string;
}

const THEME_KEY = "dizel.theme";
const PROMPTS_KEY = "dizel.prompts";
const RECENT_ATTACHMENTS_KEY = "dizel.recent-attachments";
const THEMES: ThemeName[] = ["dark", "light", "dark-blue", "system"];

/** The model sees the skill bodies; the transcript keeps them as chips. */
function composeSkillContent(prompts: string[], text: string): string {
  const body = prompts.map((prompt) => prompt.trim()).filter(Boolean).join("\n\n");
  return body && text ? `${body}\n\n${text}` : body || text;
}

function localProfileFamily(status: ChatStatus | null): string {
  const name = modelName(status).toLowerCase();
  if (/^dizel\b/.test(name)) return "Dizel";
  if (/^mila\b/.test(name)) return "Mila";
  return "Generic";
}

function loadRecentAttachments(): string[] {
  try {
    const raw = localStorage.getItem(RECENT_ATTACHMENTS_KEY);
    const parsed = raw ? (JSON.parse(raw) as unknown) : [];
    return Array.isArray(parsed)
      ? parsed.filter((path): path is string => typeof path === "string").slice(0, 5)
      : [];
  } catch {
    return [];
  }
}

function rememberAttachments(paths: string[]): string[] {
  const next = [...new Set([...paths, ...loadRecentAttachments()])].slice(0, 5);
  try {
    localStorage.setItem(RECENT_ATTACHMENTS_KEY, JSON.stringify(next));
  } catch {
    /* quota — recent files are a convenience */
  }
  return next;
}

function loadPrompts(): SavedPrompt[] {
  try {
    const raw = localStorage.getItem(PROMPTS_KEY);
    return raw ? (JSON.parse(raw) as SavedPrompt[]) : [];
  } catch {
    return [];
  }
}

function persistPrompts(prompts: SavedPrompt[]): void {
  try {
    localStorage.setItem(PROMPTS_KEY, JSON.stringify(prompts));
  } catch {
    /* quota — prompts are a convenience */
  }
}

const MAX_ATTACHMENTS = 4;
const MAX_ATTACHMENT_CHARS = 6000;

const RELEASE_NOTES_SEEN_KEY = "dizel.releaseNotesSeen";

function loadReleaseNotesSeen(): string {
  try {
    return localStorage.getItem(RELEASE_NOTES_SEEN_KEY) ?? "";
  } catch {
    return "";
  }
}

function initialTheme(): ThemeName {
  const stored = localStorage.getItem(THEME_KEY) as ThemeName | null;
  return stored && THEMES.includes(stored) ? stored : "dark";
}

/** System is a preference, not a CSS theme — resolve it before touching the DOM. */
export function resolveTheme(theme: ThemeName): "dark" | "light" | "dark-blue" {
  if (theme !== "system") return theme;
  if (typeof window === "undefined" || !window.matchMedia) return "dark";
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function applyTheme(theme: ThemeName): void {
  document.documentElement.dataset.theme = resolveTheme(theme);
}

const uid = () =>
  typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `m_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

/** Wait for the debug preview to finish booting so its card has a real URL. */
async function settlePreview(workspace: string, timeoutMs: number): Promise<PreviewData | null> {
  const deadline = Date.now() + timeoutMs;
  let last: PreviewData | null = null;
  while (Date.now() < deadline) {
    try {
      const result = await api.getPreview(workspace);
      last = result.preview;
      if (
        !last ||
        last.status === "ready" ||
        last.status === "failed" ||
        last.status === "stopped"
      ) {
        return last;
      }
    } catch {
      // The sidecar may still be bringing the route up; keep the deadline.
    }
    await new Promise((resolve) => window.setTimeout(resolve, 600));
  }
  return last;
}

/** The same tool payload a model call would produce, for the debug command. */
function previewFixture(preview: PreviewData): ToolCall {
  const target = preview.target.trim();
  const detail =
    preview.command.trim() ||
    preview.entry.trim() ||
    (target && target !== "." ? target : "") ||
    (preview.mode === "command" ? "Command preview" : "Live page");
  return {
    id: `debug-preview-${uid()}`,
    synthetic: true,
    name: "preview",
    detail,
    status: "done",
    result: `[preview] Live at ${preview.url} — ${detail}.`,
    preview_url: preview.url,
    preview_kind: preview.mode === "command" ? "command" : "static",
    preview_workspace: preview.root,
    preview_target: preview.target,
    preview_id: preview.id,
  };
}

/** Every markdown block and inline style the transcript can render. */
const DEBUG_MARKDOWN_SAMPLE = [
  "# Heading one",
  "## Heading two",
  "### Heading three",
  "#### Heading four",
  "##### Heading five",
  "###### Heading six",
  "",
  "A paragraph with **bold**, *italic*, ~~strikethrough~~, `inline code`, and a [link](https://example.com).",
  "",
  "> A blockquote with **weight**.",
  ">",
  "> A second paragraph inside the same quote.",
  "",
  "- Bullet one",
  "- Bullet two",
  "  - Nested bullet",
  "    - Deeper bullet",
  "",
  "1. First step",
  "2. Second step",
  "   1. Nested step",
  "",
  "- [x] Checked task",
  "- [ ] Unchecked task",
  "",
  "| Surface | Weight | Notes |",
  "| :--- | :---: | ---: |",
  "| Answer | Primary | Full size |",
  "| Thought | Muted | Compact |",
  "",
  "---",
  "",
  "![Provider icon](./providers/meta.png)",
  "",
  "```python",
  "def reverse(text: str) -> str:",
  '    """Return text with its characters in reverse order."""',
  "    return text[::-1]",
  "```",
].join("\n");

const DEFAULT_PREFS: Prefs = {
  fontScale: "Medium",
  showTimestamps: true,
  animations: true,
  syntaxHighlight: true,
  enterToSend: true,
  thinkingPause: "short",
  thinkingPauseCustom: 60,
  avatars: true,
  accent: "blue",
  density: "comfortable",
  clock24h: true,
  showSpeed: true,
  fontFamily: "system",
  messageWidth: "comfortable",
  separators: false,
  codeWrap: false,
  spellcheck: true,
  autoScroll: true,
  messageSpacing: "comfortable",
  showSuggestions: true,
  notifyOnFinish: true,
  lineHeight: "normal",
  underlineLinks: true,
  reduceTransparency: false,
  messageCorners: "rounded",
  showModelTag: false,
  modelPillCollapse: false,
  typingAnimation: "smooth",
  autoFocusComposer: true,
  escapeClearsDraft: false,
  arrowUpEditsLast: true,
  copyLastReplyHotkey: true,
  stopGenerationHotkey: true,
};

/** Reads the appearance block into the shape the components actually consume. */
export function prefsFromConfig(appearance: Record<string, unknown> | undefined): Prefs {
  const a = appearance ?? {};
  const scale = a.font_scale as Prefs["fontScale"] | undefined;
  const accent = a.accent as Prefs["accent"] | undefined;

  return {
    fontScale: scale === "Small" || scale === "Large" ? scale : "Medium",
    showTimestamps: a.show_timestamps !== false,
    animations: a.animations !== false,
    syntaxHighlight: a.syntax_highlighting !== false,
    enterToSend: a.enter_to_send !== false,
    avatars: a.avatar_display !== "Hide avatars",
    thinkingPause:
      a.thinking_pause === "Off"
        ? "off"
        : a.thinking_pause === "Long (10s)"
          ? "long"
          : a.thinking_pause === "Custom"
            ? "custom"
            : "short",
    thinkingPauseCustom: (() => {
      const seconds = Number(a.thinking_pause_custom);
      return Number.isFinite(seconds) && seconds >= 1
        ? Math.min(86400, Math.round(seconds))
        : 60;
    })(),
    accent:
      accent === "teal" || accent === "violet" || accent === "rose" ? accent : "blue",
    density: a.density === "compact" ? "compact" : "comfortable",
    clock24h: a.clock_24h !== false,
    showSpeed: a.show_speed !== false,
    fontFamily:
      a.font_family === "serif" || a.font_family === "mono" ? a.font_family : "system",
    messageWidth:
      a.message_width === "wide" || a.message_width === "full"
        ? a.message_width
        : "comfortable",
    separators: a.separators === true,
    codeWrap: a.code_wrap === true,
    spellcheck: a.spellcheck !== false,
    autoScroll: a.auto_scroll !== false,
    messageSpacing: a.message_spacing === "compact" ? "compact" : "comfortable",
    showSuggestions: a.show_suggestions !== false,
    notifyOnFinish: a.notify_on_finish !== false,
    lineHeight: a.line_height === "relaxed" ? "relaxed" : "normal",
    underlineLinks: a.underline_links !== false,
    reduceTransparency: a.reduce_transparency === true,
    messageCorners:
      a.message_corners === "soft" || a.message_corners === "sharp"
        ? a.message_corners
        : "rounded",
    showModelTag: a.show_model_tag === true,
    modelPillCollapse: a.model_pill_collapse === true,
    typingAnimation:
      a.typing_animation === "off" ||
      a.typing_animation === "fast" ||
      a.typing_animation === "cinematic"
        ? a.typing_animation
        : "smooth",
    autoFocusComposer: a.auto_focus_composer !== false,
    escapeClearsDraft: a.escape_clears_draft === true,
    arrowUpEditsLast: a.arrow_up_edits_last !== false,
    copyLastReplyHotkey: a.copy_last_reply_hotkey !== false,
    stopGenerationHotkey: a.stop_generation_hotkey !== false,
  };
}

/** Reads the user_profile block into the shape the UI consumes. */
export function profileFromConfig(raw: Record<string, unknown> | undefined): ProfileDetails {
  const p = raw ?? {};
  const accent = p.accent;
  const style = p.greeting_style;
  return {
    bio: typeof p.bio === "string" ? p.bio : "",
    pronouns: typeof p.pronouns === "string" ? p.pronouns : "",
    accent:
      accent === "teal" || accent === "violet" || accent === "rose" || accent === "amber"
        ? accent
        : "blue",
    greetingStyle: style === "simple" || style === "time" ? style : "warm",
    createdAt: typeof p.created_at === "string" ? p.created_at : "",
  };
}

/** Keeps image payloads from ballooning the request and the session JSON. */
async function prepareImageDataUrl(source: string): Promise<string> {
  return new Promise((resolve) => {
    const image = new Image();
    image.onload = () => {
      const longest = Math.max(image.naturalWidth, image.naturalHeight);
      if (longest <= 1568) {
        resolve(source);
        return;
      }
      const scale = 1568 / longest;
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
      const context = canvas.getContext("2d");
      if (!context) {
        resolve(source);
        return;
      }
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      try {
        resolve(canvas.toDataURL("image/jpeg", 0.88));
      } catch {
        resolve(source);
      }
    };
    image.onerror = () => resolve(source);
    image.src = source;
  });
}

function readImageFile(file: File): Promise<string | null> {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () =>
      resolve(typeof reader.result === "string" ? reader.result : null);
    reader.onerror = () => resolve(null);
    reader.readAsDataURL(file);
  });
}

/** One sentence that names the model and the way out of the dead end. */
export function visionUnavailableMessage(status: ChatStatus | null): string {
  if (!status?.is_ready) {
    return "Load a vision-capable model to paste or attach images.";
  }
  const name = modelName(status);
  if (status.model_info?.vision_state === "probing") {
    return `Checking whether ${name} can see images. Try again in a moment.`;
  }
  return `${name} can't see images. Switch to a vision-capable model to paste or attach images.`;
}

/** Shared by "attach files" and "attach folder". */
async function ingestPaths(
  paths: string[],
  existing: Attachment[],
  set: (partial: Partial<ChatState>) => void,
  allowImages = false,
): Promise<void> {
  const bridge = window.dizel;
  if (!bridge || paths.length === 0) return;

  const room = MAX_ATTACHMENTS - existing.length;
  if (room <= 0) {
    set({ error: `Up to ${MAX_ATTACHMENTS} attachments per message.` });
    return;
  }

  const added: Attachment[] = [];
  const failures: string[] = [];

  const IMAGE = /\.(png|jpe?g|webp|gif|bmp|svg)$/i;

  for (const path of paths.slice(0, room)) {
    const name = path.split(/[\\/]/).pop() ?? path;

    if (IMAGE.test(path)) {
      if (!allowImages) {
        failures.push(`${name} — the loaded model has no vision input`);
        continue;
      }
      const image = await bridge.readDataUrl(path);
      if (!image.ok || !image.dataUrl) {
        failures.push(`${name} — ${image.error ?? "could not be read"}`);
        continue;
      }
      added.push({
        id: uid(),
        name,
        path,
        size: image.size ?? 0,
        content: "",
        truncated: false,
        previewUrl: await prepareImageDataUrl(image.dataUrl),
      });
      continue;
    }

    const result = await bridge.readTextFile(path);

    if (!result.ok || typeof result.content !== "string") {
      failures.push(`${name} — ${result.error ?? "could not be read"}`);
      continue;
    }

    const clipped = result.content.slice(0, MAX_ATTACHMENT_CHARS);
    added.push({
      id: uid(),
      name,
      path,
      size: result.size ?? result.content.length,
      content: clipped,
      truncated: Boolean(result.truncated) || clipped.length < result.content.length,
    });
  }

  if (added.length > 0) {
    const textPaths = added.filter((item) => !item.previewUrl).map((item) => item.path);
    set({
      attachments: [...existing, ...added],
      ...(textPaths.length > 0 ? { recentPaths: rememberAttachments(textPaths) } : {}),
    });
  }
  if (failures.length > 0) {
    set({ error: failures.join(" · ") });
  }
}

/** Side effects that can't be expressed as a React prop. */
function applyPrefs(prefs: Prefs): void {
  const zoom = prefs.fontScale === "Small" ? 0.94 : prefs.fontScale === "Large" ? 1.08 : 1;
  window.dizel?.setZoom(zoom);
  const motion = prefs.animations ? "on" : "off";
  document.documentElement.dataset.motion = motion;
  const root = document.getElementById("root");
  if (root) root.dataset.motion = motion;
  document.documentElement.dataset.accent = prefs.accent;
  document.documentElement.dataset.density = prefs.density;
  document.documentElement.dataset.font = prefs.fontFamily;
  document.documentElement.dataset.width = prefs.messageWidth;
  document.documentElement.dataset.separators = prefs.separators ? "on" : "off";
  document.documentElement.dataset.codewrap = prefs.codeWrap ? "on" : "off";
  document.documentElement.dataset.spacing = prefs.messageSpacing;
  document.documentElement.dataset.lineheight = prefs.lineHeight;
  document.documentElement.dataset.linkstyle = prefs.underlineLinks ? "underline" : "plain";
  document.documentElement.dataset.transparency = prefs.reduceTransparency ? "reduced" : "full";
  document.documentElement.dataset.corners = prefs.messageCorners;
}

/** Stamp the open reasoning phase with its duration. */
/** The vision probe answers asynchronously (one /api/show round trip). Without
 *  this, the composer kept saying "Checking whether … can see images" until the
 *  next unrelated refresh, and attaching an image stayed disabled. */
let visionWatch: number | null = null;

function watchVisionProbe(
  set: (partial: Partial<ChatState>) => void,
  status: ChatStatus | null,
) {
  if (visionWatch !== null) {
    window.clearTimeout(visionWatch);
    visionWatch = null;
  }
  if (!status || status.model_info?.vision_state !== "probing") return;
  let tries = 0;
  const tick = async () => {
    visionWatch = null;
    tries += 1;
    try {
      const fresh = await api.getStatus();
      set({ status: fresh });
      if (fresh.model_info?.vision_state === "probing" && tries < 8) {
        visionWatch = window.setTimeout(tick, 700);
      }
    } catch {
      /* keep the name heuristic; the next refresh will try again */
    }
  };
  visionWatch = window.setTimeout(tick, 700);
}

function closeThoughts(thoughts?: ThoughtSegment[]): ThoughtSegment[] | undefined {
  if (!thoughts || thoughts.length === 0) return thoughts;
  const last = thoughts[thoughts.length - 1];
  if (last.ms !== undefined) return thoughts;
  const next = thoughts.slice();
  next[next.length - 1] = { ...last, ms: Math.max(0, Date.now() - last.startedAt) };
  return next;
}

function patchLast(messages: Message[], patch: (m: Message) => Message): Message[] {
  // The reply being streamed is the last *assistant* message, not necessarily the
  // last message. A notice arriving mid-stream (compaction) used to sit after it,
  // so every token was discarded and the bubble stayed on "…" forever.
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index].role === "assistant") {
      const next = messages.slice();
      next[index] = patch(messages[index]);
      return next;
    }
  }
  return messages;
}

type ToolEvent = Extract<StreamEvent, { type: "tool" }>;

function toolEventPatch(event: ToolEvent): ToolCall {
  const patch: ToolCall = {
    id: String(event.id),
    name: event.name,
    detail: event.detail,
    status: event.phase === "start" ? "running" : event.phase,
  };
  const fields = event as unknown as Record<string, unknown>;
  for (const [key, value] of Object.entries(fields)) {
    if (["type", "phase", "id", "name", "detail"].includes(key) || value === undefined) {
      continue;
    }
    (patch as unknown as Record<string, unknown>)[key] = value;
  }
  return patch;
}

/** Files are folded into the prompt as tagged blocks the model can read. */
function composePrompt(text: string, attachments: Attachment[], vision: boolean): string {
  if (attachments.length === 0) return text;
  const blocks = attachments.map((file) =>
    file.previewUrl
      ? `<file name="${file.name}" type="image">\n${
          vision
            ? "[image attached]"
            : "[image attached — this model cannot see it; ask the user to describe it if it matters]"
        }\n</file>`
      : `<file name="${file.name}">\n${file.content}${file.truncated ? "\n[truncated]" : ""}\n</file>`,
  );
  return `${blocks.join("\n\n")}\n\n${text}`;
}

export function recentFromSessions(
  sessions: SessionSummary[],
  limit = 3,
): RecentChat[] {
  return sessions
    .filter((session) => !session.archived && session.recent_summary.trim())
    .slice(0, limit)
    .map((session) => ({
      id: session.id,
      title: session.title,
      summary: session.recent_summary,
      created: session.created,
    }));
}

interface ChatState {
  phase: StartupPhase;
  booted: boolean;
  bootError: string | null;
  status: ChatStatus | null;
  messages: Message[];
  sessionId: string | null;
  sessions: SessionSummary[];
  streaming: boolean;
  error: string | null;
  theme: ThemeName;
  sidebarCollapsed: boolean;
  showRecent: boolean;
  draft: string;
  /** Skills expanded at attach time and held beside the draft. */
  attachedSkills: AttachedSkill[];
  username: string;

  models: ModelEntry[];
  recentModels: RecentModelEntry[];
  profiles: Record<string, string[]>;
  mode: string;
  /** short | normal | detailed — sent with each turn, saved to settings.json. */
  verbosity: Verbosity;
  setVerbosity: (value: Verbosity) => void;
  thinkingEffort: ThinkingEffort;
  fastSpeed: FastSpeed;
  setThinkingEffort: (effort: ThinkingEffort) => Promise<void>;
  setFastSpeed: (speed: FastSpeed | string) => Promise<void>;
  attachments: Attachment[];
  /** Paths of the last text files attached, newest first. */
  recentPaths: string[];
  /** The file whose contents are open in the side panel, if any. */
  preview: Attachment | null;
  /** The artifacts rail: what this conversation wrote and produced. */
  artifactsOpen: boolean;
  openArtifacts: () => void;
  closeArtifacts: () => void;
  toggleArtifacts: () => void;
  /** Bumped by every newChat. A counter, not a boolean, because "already empty"
   *  is a real state — pressing New Chat there must still count as a fresh start. */
  chatEpoch: number;
  /** A turn being re-asked; committed once its new reply arrives. */
  pendingFork: { prompt: string; reply: Message | null } | null;
  /** Message id a continuation should be appended to. */
  pendingContinue: string | null;
  settingsOpen: boolean;
  settingsTab: string;
  settingsError: string | null;
  micState: MicState;
  micError: string | null;
  workspaceView: WorkspaceView | null;
  /** Chat and Agent are peers; workspaces remain inside Chat. */
  surface: Surface;
  /** Bumped on every surface switch; composers remount and use it to skip
   *  grabbing focus (and playing the focus lighting) during the transition. */
  surfaceEpoch: number;
  setSurface: (surface: Surface) => void;
  prompts: SavedPrompt[];
  avatarUrl: string | null;
  /** Identity details shown in the profile modal and around the app. */
  profile: ProfileDetails;
  profileOpen: boolean;
  statusBarOpen: boolean;
  /** Remembered per surface: hiding the bar in Chat must not hide the Agent's,
   *  where the run state and the context rail matter most. */
  statusBarBySurface: Record<Surface, boolean>;
  prefs: Prefs;
  setPrefs: (patch: Partial<Prefs>) => void;
  modelVersion: string;
  providers: ProviderInfo[];
  providerModels: { id: string; name: string; context_length?: number; detected?: boolean }[];
  /** Model lists for providers that are connected but not answering. */
  connectedModels: Record<
    string,
    { id: string; name: string; context_length?: number }[]
  >;
  loadConnectedModels: (slugs: string[]) => Promise<void>;
  providerModelsFor: string;
  providerModelsError: string | null;
  loadProviderModels: () => Promise<void>;
  selectModel: (slug: string, modelId: string) => Promise<void>;

  boot: () => Promise<void>;
  setDraft: (value: string) => void;
  /** Bumped when a command places text in the composer and wants it visible. */
  composerFocus: number;
  requestComposerFocus: () => void;
  refreshStatus: () => Promise<void>;
  loadSessions: () => Promise<void>;
  loadModels: () => Promise<void>;
  loadRecentModels: () => Promise<void>;
  openSession: (id: string) => Promise<void>;
  togglePin: (id: string) => Promise<void>;
  archiveSession: (id: string) => Promise<void>;
  recent: RecentChat[];
  handoff: () => Promise<void>;
  editingId: string | null;
  beginEdit: (id: string) => void;
  cancelEdit: () => void;
  dictation: DictationState | null;
  dictationReady: boolean;
  startDictation: () => Promise<void>;
  cancelDictation: () => Promise<void>;
  dismissDictation: () => void;

  debug: boolean;
  debugPanel: { title: string; body: string } | null;
  toast: ToastState | null;
  compare: CompareDialogState | null;
  compareOpen: boolean;
  openCompare: (messageId: string) => void;
  closeCompare: () => void;
  comparison: ComparisonState | null;
  runComparison: (slug: string, model: string) => Promise<void>;
  clearComparison: () => void;
  adoptComparison: () => void;
  feedback: FeedbackDialogState | null;
  feedbackOpen: boolean;
  feedbackRevision: number;
  openFeedback: (messageId: string, rating: FeedbackRating) => void;
  closeFeedback: () => void;
  setFeedbackDraft: (reasons: string[], note: string) => void;
  saveFeedback: () => void;
  removeFeedback: () => void;
  approval: ToolApproval | null;
  resolveApproval: (decision: string) => Promise<void>;
  commandApproval: CommandApproval | null;
  resolveCommand: (decision: string) => Promise<void>;
  planApproval: PlanApproval | null;
  /** The active mode's clause, shown beneath the base prompt in Settings. */
  modePrompt: string;
  resolvePlan: (approved: boolean) => Promise<void>;
  trust: TrustState | null;
  refreshTrust: () => Promise<void>;
  setPersistentTrust: (enabled: boolean) => Promise<void>;
  revokeSessionTrust: () => Promise<void>;
  /** Prompt templates available without debug mode, invoked as /name. */
  skills: SkillInfo[];
  skillsDir: string;
  skillsProjectDir: string;
  loadSkills: () => Promise<void>;
  attachSkill: (skill: SkillInfo, args?: string) => Promise<void>;
  detachSkill: (index: number) => void;
  clearAttachedSkills: () => void;
  toggleDebug: () => void;
  notify: (message: string) => void;
  closeDebugPanel: () => void;
  runSlash: (input: string) => Promise<boolean>;
  budgetOverride: number | null;
  /** Usage as the server counts it — the only number that reflects what the model sees. */
  serverUsage: ContextUsage | null;
  /** Set while a provider is being connected: what the loader should say. */
  connecting: { provider: string; model: string } | null;
  setConnecting: (value: { provider: string; model: string } | null) => void;
  /** Live context-window usage, polled in one place and shared by the status
   *  bar and the composer's ring so they never disagree. */
  contextUsage: ContextUsage | null;
  refreshContext: () => Promise<void>;
  /** Set when the Python sidecar exits unexpectedly — the app is unusable until it returns. */
  sidecarDown: { code: number | null; signal: string | null } | null;
  restartSidecar: () => Promise<void>;
  toolsOpen: boolean;
  openTools: () => void;
  closeTools: () => void;
  paletteOpen: boolean;
  openPalette: () => void;
  closePalette: () => void;
  releaseNotesOpen: boolean;
  releaseNotesSeen: string;
  openReleaseNotes: () => void;
  closeReleaseNotes: () => void;
  markReleaseNotesSeen: (version: string) => void;
  pluginsOpen: boolean;
  openPlugins: () => void;
  closePlugins: () => void;
  setBudgetOverride: (value: number | null) => void;
  renameSession: (id: string, title: string) => Promise<void>;
  setSessionTags: (id: string, tags: string[]) => Promise<void>;
  /** Open one saved chat in the terminal client and keep this window open. */
  openInTerminal: (id: string) => Promise<void>;
  removeSession: (id: string) => Promise<void>;
  send: (
    text: string,
    options?: {
      content?: string;
      displayText?: string;
      fullAccess?: boolean;
      autoApproveWrites?: boolean;
      /** The Agent task this run belongs to; enables sub-agent task linkage. */
      agentTaskId?: string;
      /** The task's workspace, so child runs inherit the same root. */
      workspace?: string;
      /** Private context appended to the system prompt for this turn only. */
      systemAddendum?: string;
    },
  ) => Promise<void>;
  regenerate: () => Promise<void>;
  showSibling: (id: string, delta: number) => void;
  commitFork: () => void;
  commitContinue: () => void;
  continueLast: (id: string) => Promise<void>;
  showFork: (id: string, delta: number) => void;
  stop: () => Promise<void>;
  newChat: () => void;
  setTheme: (theme: ThemeName) => void;
  cycleTheme: () => void;
  toggleSidebar: () => void;
  toggleRecent: () => void;
  dismissError: () => void;

  switchModel: (path: string) => Promise<void>;
  setMode: (mode: string) => Promise<void>;
  addFiles: () => Promise<void>;
  addFolder: () => Promise<void>;
  addImages: () => Promise<void>;
  addImageFiles: (files: File[]) => Promise<void>;
  attachPaths: (paths: string[]) => Promise<void>;
  removeAttachment: (id: string) => void;
  setPreview: (attachment: Attachment | null) => void;
  openSettings: (tab?: string) => void;
  closeSettings: () => void;
  saveSettings: (patch: Record<string, unknown>) => Promise<void>;
  toggleMic: () => Promise<void>;
  micAction: () => Promise<void>;
  openWorkspace: (view: WorkspaceView) => void;
  closeWorkspace: () => void;
  addPrompt: (title: string, body: string) => void;
  removePrompt: (id: string) => void;
  importChat: () => Promise<void>;
  openProfile: () => void;
  closeProfile: () => void;
  saveProfile: (
    username: string,
    details: ProfileDetails,
    avatar?: File,
    removeAvatar?: boolean,
  ) => Promise<void>;
  toggleStatusBar: () => void;
}

let controller: AbortController | null = null;

/** How many dropped messages we have already reported, per session. */
const trimmedNoted = new Map<string, number>();
let pollTimer: number | null = null;
let recorder: Recorder | null = null;
let dictationTimer: number | null = null;
let toastSequence = 0;
let toastTimer: number | null = null;
const DEBUG_KEY = "dizel.debug";

export const useChat = create<ChatState>((set, get) => ({
  phase: "shell",
  booted: false,
  bootError: null,
  status: null,
  messages: [],
  sessionId: null,
  sessions: [],
  streaming: false,
  error: null,
  theme: initialTheme(),
  sidebarCollapsed: false,
  showRecent: true,
  draft: "",
  attachedSkills: [],
  username: "You",

  models: [],
  recentModels: [],
  profiles: {},
  mode: "Fast",
  verbosity: "normal",
  thinkingEffort: "medium",
  fastSpeed: "fast",
  attachments: [],
  recentPaths: loadRecentAttachments(),
  preview: null,
  artifactsOpen: false,
  pendingFork: null,
  pendingContinue: null,
  chatEpoch: 0,
  settingsOpen: false,
  settingsTab: "Chat",
  settingsError: null,
  micState: "idle",
  micError: null,
  workspaceView: null,
  surface: "chat",
  surfaceEpoch: 0,
  prompts: loadPrompts(),
  avatarUrl: null,
  profile: { bio: "", pronouns: "", accent: "blue", greetingStyle: "warm", createdAt: "" },
  profileOpen: false,
  statusBarOpen: true,
  // Chat starts with the rail; the Agent stage starts without it and the
  // reader opens it from the pill when the run details are wanted.
  statusBarBySurface: { chat: true, agent: false },
  prefs: DEFAULT_PREFS,
  modelVersion: "",
  recent: [],
  editingId: null,
  dictation: null,
  dictationReady: false,
  debug: false,
  debugPanel: null,
  toast: null,
  compare: null,
  compareOpen: false,
  comparison: null,
  feedback: null,
  feedbackOpen: false,
  feedbackRevision: 0,
  approval: null,
  commandApproval: null,
  planApproval: null,
  modePrompt: "",
  trust: null,
  skills: [],
  skillsDir: "",
  skillsProjectDir: "",
  budgetOverride: null,
  serverUsage: null,
  contextUsage: null,
  connecting: null,
  sidecarDown: null,
  toolsOpen: false,
  paletteOpen: false,
  releaseNotesOpen: false,
  releaseNotesSeen: loadReleaseNotesSeen(),
  pluginsOpen: false,
  providers: [],
  providerModels: [],
  connectedModels: {},
  providerModelsFor: "",
  providerModelsError: null,

  setPrefs: (patch) => {
    const next = { ...get().prefs, ...patch };
    applyPrefs(next);
    set({ prefs: next });
  },

  setVerbosity: (value) => {
    if (value === get().verbosity) return;
    set({ verbosity: value });
    // Persisted under token_budget, the key the engine already reads when a
    // request omits the parameter — and the same one /verbosity writes in the
    // terminal, so both surfaces settle on one answer after a restart.
    void api
      .saveConfig({ token_budget: { verbosity: value } })
      // The clause lives in system_content(), so the live manager must re-read
      // config before the next /chat/context or prompt reflects this choice.
      .then(() => api.reloadSettings())
      .catch(() => undefined);
  },

  setDraft: (draft) => set({ draft }),

  composerFocus: 0,
  requestComposerFocus: () =>
    set((state) => ({ composerFocus: state.composerFocus + 1 })),

  boot: async () => {
    try {
      await api.initApi();
      const [status, config] = await Promise.all([api.getStatus(), api.getConfig()]);
      const profileRaw = (config.user_profile ?? {}) as Record<string, unknown>;
      const prefs = prefsFromConfig(config.appearance as Record<string, unknown> | undefined);
      applyPrefs(prefs);

      watchVisionProbe(set, status);
      set({
        phase: "connected",
        booted: true,
        status,
        bootError: null,
        username:
          typeof profileRaw.username === "string" && profileRaw.username
            ? profileRaw.username
            : "You",
        profile: profileFromConfig(profileRaw),
        prefs,
      });

      const checkpoint =
        typeof config.checkpoint === "string" ? config.checkpoint : "";
      const device =
        typeof config.device === "string" ? config.device : undefined;
      const shouldLoadCheckpoint = !status.is_ready && Boolean(checkpoint);
      const checkpointKickoff = shouldLoadCheckpoint
        ? api.loadModel(checkpoint, device)
        : Promise.resolve();
      if (shouldLoadCheckpoint) startPolling(set);

      const pendingSession = window.dizel
        ?.pendingSession?.()
        .then((sessionId) => {
          if (sessionId) void get().openSession(sessionId);
        })
        .catch(() => undefined);

      const firstHydration = Promise.all([
        get().loadSessions(),
        get().loadSkills(),
        get().loadProviderModels(),
        api.listProviders()
          .then((providers) => set({ providers }))
          .catch(() => undefined),
      ]).then(() => set({ phase: "hydrated" }));

      void checkpointKickoff.catch((error: unknown) => {
        set({ error: (error as Error).message });
      });
      void pendingSession;
      void firstHydration.catch(() => undefined);

      const budget = (config.token_budget ?? {}) as Record<string, unknown>;
      const savedVerbosity = budget.verbosity;
      if (
        savedVerbosity === "short" ||
        savedVerbosity === "normal" ||
        savedVerbosity === "detailed"
      ) {
        set({ verbosity: savedVerbosity });
      }

      try {
        if (localStorage.getItem(DEBUG_KEY) === "1") set({ debug: true });
      } catch {
        /* storage unavailable */
      }

      const idle = () => {
        void get().loadModels();
        void get().loadRecentModels();
        void api.dictationStatus()
          .then((info) => set({ dictationReady: info.downloaded }))
          .catch(() => undefined);
        void api.getModelFacts()
          .then((facts) => {
            if (facts.version) set({ modelVersion: facts.version });
          })
          .catch(() => undefined);
        void api.getAvatarUrl()
          .then((url) => {
            if (url) set({ avatarUrl: url });
          })
          .catch(() => undefined);
        void api.listProfiles()
          .then((profiles) => set({ profiles }))
          .catch(() => undefined);
      };

      const requestIdle = (
        window as Window & {
          requestIdleCallback?: (
            callback: () => void,
            options?: { timeout: number },
          ) => number;
        }
      ).requestIdleCallback;
      if (requestIdle) {
        requestIdle(idle, { timeout: 1200 });
      } else {
        window.setTimeout(idle, 0);
      }
    } catch (error) {
      set({ phase: "shell", booted: false, bootError: (error as Error).message });
    }
  },

  setConnecting: (value) => set({ connecting: value }),

  refreshContext: async () => {
    try {
      set({ contextUsage: await api.contextUsage(get().sessionId) });
    } catch {
      /* the meter keeps its last value rather than dropping to zero */
    }
  },

  refreshStatus: async () => {
    try {
      const status = await api.getStatus();
      const changedProvider = status.provider !== get().status?.provider;
      set({ status });
      watchVisionProbe(set, status);
      // A provider switch invalidates the model list in the composer.
      if (changedProvider) void get().loadProviderModels();
    } catch {
      /* status is cosmetic; never break the UI over it */
    }
  },

  loadConnectedModels: async (slugs) => {
    const wanted = slugs.filter((slug) => slug && slug !== "local");
    if (wanted.length === 0) return;
    const results = await Promise.all(
      wanted.map(async (slug) => {
        try {
          const { models } = await api.listProviderModels(slug);
          return [slug, models] as const;
        } catch {
          // A provider that will not answer still gets an entry, so the menu
          // does not retry it on every open.
          return [slug, []] as const;
        }
      }),
    );
    set((state) => ({
      connectedModels: { ...state.connectedModels, ...Object.fromEntries(results) },
    }));
  },

  loadProviderModels: async () => {
    const slug = get().status?.provider ?? "local";
    if (slug === "local") {
      set({ providerModels: [], providerModelsFor: "local", providerModelsError: null });
      return;
    }
    try {
      const { models } = await api.listProviderModels(slug);
      set({ providerModels: models, providerModelsFor: slug, providerModelsError: null });
    } catch (error) {
      set({
        providerModels: [],
        providerModelsFor: slug,
        providerModelsError: (error as Error).message,
      });
    }
  },

  selectModel: async (slug: string, modelId: string) => {
    const previous = get().status?.provider ?? "local";
    const switching = slug !== previous;
    const label =
      get().providers.find((provider) => provider.slug === slug)?.name ?? slug;
    // Same loader as the connect dialog: a provider switch is not a model
    // build. Picking another model from the *same* provider is instant, so it
    // gets no loader — there is nothing to connect.
    if (switching) set({ connecting: { provider: label, model: modelId } });
    try {
      // An empty key keeps the stored one; only the model id changes.
      await api.setProviderKey(slug, "", modelId);
      // The provider list carries which provider is active and the model each
      // one last ran — the switcher's "Recently connected" reads both.
      set({ providers: await api.listProviders() });
      await get().refreshStatus();
    } catch (error) {
      set({ error: (error as Error).message });
    } finally {
      // Held past the refresh so the strip is actually painted: the renderer
      // can stall for a second on a provider switch, and a 300ms flag vanished
      // before it was ever drawn.
      if (switching) window.setTimeout(() => set({ connecting: null }), 900);
    }
  },

  loadSessions: async () => {
    try {
      const sessions = await api.listSessions();
      set({ sessions, recent: recentFromSessions(sessions) });
    } catch {
      /* history is optional */
    }
  },

  loadModels: async () => {
    try {
      set({ models: await api.listModels() });
    } catch {
      /* the picker falls back to the configured checkpoint */
    }
  },

  loadRecentModels: async () => {
    try {
      set({ recentModels: await api.listRecentModels() });
    } catch {
      /* history is a convenience; the picker still lists detected files */
    }
  },

  openSession: async (id: string) => {
    if (get().streaming) return;
    try {
      const session = await api.getSession(id);
      set({
        sessionId: session.id,
        error: null,
        editingId: null,
        messages: applyVariants(
          // Saved history keeps the tool protocol verbatim; rebuild it into
          // turns with real tool rows instead of printing the tags.
          restoreTranscript(session.id, session.messages ?? []),
          loadVariants(session.id),
        ),
      });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  togglePin: async (id: string) => {
    try {
      await api.togglePinSession(id);
      await get().loadSessions();
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  archiveSession: async (id: string) => {
    try {
      await api.archiveSession(id);
      await get().loadSessions();
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  beginEdit: async (id: string) => {
    const message = get().messages.find((item) => item.id === id);
    if (!message || message.role !== "user") return;
    const display = message.display;
    set({
      editingId: id,
      draft: display?.text ?? message.content,
      attachedSkills: [],
    });
    if (display?.skills?.length) {
      // Put the chips back at once. The expansion below is a round trip, and
      // waiting for it left the composer looking like the edit had dropped
      // them. The prompt text is filled in when it arrives.
      set({
        attachedSkills: display.skills.map((skill) => ({
          name: skill.name,
          title: skill.title,
          args: skill.args ?? "",
          prompt: "",
        })),
      });
      const restored: AttachedSkill[] = [];
      for (const skill of display.skills) {
        try {
          const expanded = await api.expandSkill(skill.name, skill.args ?? "");
          restored.push({
            name: skill.name,
            title: skill.title,
            args: skill.args ?? "",
            prompt: expanded.prompt,
          });
        } catch {
          // The skill file may be gone; the message still carries its body.
        }
      }
      if (restored.length === display.skills.length) {
        set({ attachedSkills: restored });
      } else {
        set({ draft: message.content, attachedSkills: [] });
        get().notify("Couldn't restore an attached skill; showing the full prompt.");
      }
    }
    document.querySelector<HTMLTextAreaElement>(".composer textarea")?.focus();
  },

  cancelEdit: () => set({ editingId: null, draft: "", attachedSkills: [] }),

  /**
   * Fetches the Whisper checkpoint the first time dictation is used.
   *
   * The download is started automatically rather than behind a confirmation —
   * it's ~140 MB and the user already asked for dictation by pressing the mic —
   * but it always shows progress and can be cancelled.
   */
  startDictation: async () => {
    try {
      set({ dictation: await api.startDictationDownload() });
    } catch (error) {
      set({ error: (error as Error).message });
      return;
    }

    if (dictationTimer !== null) return;

    dictationTimer = window.setInterval(async () => {
      try {
        const next = await api.dictationDownload();
        set({ dictation: next, dictationReady: next.downloaded });

        if (next.state !== "downloading") {
          if (dictationTimer !== null) window.clearInterval(dictationTimer);
          dictationTimer = null;

          // "Ready" shouldn't sit there forever — it's a confirmation, not a
          // panel. Failures stay until dismissed so the message is readable.
          if (next.state === "done") {
            window.setTimeout(() => {
              if (get().dictation?.state === "done") set({ dictation: null });
            }, 4000);
          }
        }
      } catch {
        if (dictationTimer !== null) window.clearInterval(dictationTimer);
        dictationTimer = null;
      }
    }, 700);
  },

  cancelDictation: async () => {
    try {
      set({ dictation: await api.cancelDictationDownload() });
    } catch {
      /* the poller will settle it */
    }
  },

  dismissDictation: () => set({ dictation: null }),

  toggleDebug: () => {
    const next = !get().debug;
    try {
      localStorage.setItem(DEBUG_KEY, next ? "1" : "0");
    } catch {
      /* storage unavailable */
    }
    set({ debug: next, debugPanel: null });
    get().notify(next ? "Debug mode on — type /help in the composer" : "Debug mode off");
  },

  notify: (message) => {
    if (toastTimer !== null) window.clearTimeout(toastTimer);
    const current = get().toast;
    const id = current?.message === message ? current.id : ++toastSequence;
    set({ toast: { id, message } });
    toastTimer = window.setTimeout(() => {
      toastTimer = null;
      if (get().toast?.id === id) set({ toast: null });
    }, 3600);
  },

  openCompare: (messageId) => {
    const message = get().messages.find((entry) => entry.id === messageId);
    if (!message?.siblings?.length) return;
    set({
      compare: {
        messageId,
        versions: [...message.siblings],
        currentIndex: message.siblingIndex ?? 0,
      },
      compareOpen: true,
    });
  },

  closeCompare: () => set({ compareOpen: false, comparison: null }),

  runComparison: async (slug, model) => {
    const { compare, messages } = get();
    if (!compare) return;
    const index = messages.findIndex((message) => message.id === compare.messageId);
    const prompt =
      index > 0
        ? [...messages.slice(0, index)].reverse().find((m) => m.role === "user")?.content ?? ""
        : "";
    if (!prompt.trim()) {
      set({
        comparison: {
          status: "error",
          provider: slug,
          model,
          text: "",
          elapsedMs: 0,
          error: "This reply has no prompt to send.",
        },
      });
      return;
    }
    set({
      comparison: { status: "running", provider: slug, model, text: "", elapsedMs: 0, error: null },
    });
    try {
      const result = await api.compareWithModel({ user_text: prompt, slug, model });
      set({
        comparison: {
          status: "done",
          provider: slug,
          model: result.model,
          text: result.text,
          elapsedMs: result.elapsed_ms,
          error: null,
        },
      });
    } catch (error) {
      set({
        comparison: {
          status: "error",
          provider: slug,
          model,
          text: "",
          elapsedMs: 0,
          error: (error as Error).message,
        },
      });
    }
  },

  clearComparison: () => set({ comparison: null }),

  adoptComparison: () => {
    const { compare, comparison, messages } = get();
    if (!compare || !comparison || comparison.status !== "done") return;
    const index = messages.findIndex((message) => message.id === compare.messageId);
    if (index < 0) return;
    const message = messages[index];
    const adopted: Message = {
      id: `cmp-${Date.now().toString(36)}`,
      role: "assistant",
      content: comparison.text,
      createdAt: Date.now(),
    };
    const siblings = [...(message.siblings ?? [message]), adopted];
    const next = messages.slice();
    next[index] = { ...message, siblings, siblingIndex: siblings.length - 1 };
    set({
      messages: next,
      comparison: null,
      compare: { ...compare, versions: siblings, currentIndex: siblings.length - 1 },
    });
  },

  openFeedback: (messageId, rating) => {
    const current = get();
    const index = current.messages.findIndex((message) => message.id === messageId);
    if (!current.sessionId || index < 0) return;
    const message = current.messages[index];
    const view = message.siblings?.[message.siblingIndex ?? 0] ?? message;
    const turn = assistantTurnIndex(current.messages, messageId);
    if (turn < 0) return;
    const prompt =
      [...current.messages.slice(0, index)]
        .reverse()
        .find((entry) => entry.role === "user")?.content ?? "";
    const stored = getFeedback(current.sessionId, turn, view.content);
    const previous = current.feedback;
    const reusable =
      previous?.messageId === messageId && previous.rating === rating ? previous : null;
    const status = current.status;
    set({
      feedback: {
        sessionId: current.sessionId,
        messageId,
        turn,
        content: view.content,
        prompt,
        model: status?.api_model || modelName(status),
        provider: status?.provider || "local",
        rating,
        reasons: reusable?.reasons ?? stored?.reasons ?? [],
        note: reusable?.note ?? stored?.note ?? "",
        hasFeedback: reusable?.hasFeedback ?? Boolean(stored),
        createdAt: reusable?.createdAt ?? stored?.createdAt ?? Date.now(),
      },
      feedbackOpen: true,
    });
  },

  closeFeedback: () => set({ feedbackOpen: false }),

  setFeedbackDraft: (reasons, note) => {
    set((state) => ({
      feedback: state.feedback ? { ...state.feedback, reasons, note } : state.feedback,
    }));
  },

  saveFeedback: () => {
    const current = get().feedback;
    if (!current) return;
    const entry: MessageFeedback = {
      rating: current.rating,
      reasons: current.reasons,
      note: current.note,
      createdAt: Date.now(),
    };
    persistFeedback({
      sessionId: current.sessionId,
      turn: current.turn,
      content: current.content,
      prompt: current.prompt,
      model: current.model,
      provider: current.provider,
      entry,
    });
    set((state) => ({
      feedback: state.feedback
        ? { ...state.feedback, ...entry, hasFeedback: true }
        : state.feedback,
      feedbackOpen: false,
      feedbackRevision: state.feedbackRevision + 1,
    }));
  },

  removeFeedback: () => {
    const current = get().feedback;
    if (!current) return;
    persistFeedback({
      sessionId: current.sessionId,
      turn: current.turn,
      content: current.content,
      prompt: current.prompt,
      model: current.model,
      provider: current.provider,
      entry: null,
    });
    set((state) => ({
      feedback: state.feedback ? { ...state.feedback, hasFeedback: false } : state.feedback,
      feedbackOpen: false,
      feedbackRevision: state.feedbackRevision + 1,
    }));
  },

  closeDebugPanel: () => set({ debugPanel: null }),

  resolveApproval: async (decision) => {
    const approval = get().approval;
    if (!approval) return;
    const approved = decision !== "deny";

    if (approval.synthetic) {
      const rowId = String(approval.toolId ?? "debug-write");
      set((state) => ({
        approval: null,
        messages: patchLast(state.messages, (message) => ({
          ...message,
          tools: message.tools?.map((tool) =>
            tool.id === rowId
              ? {
                  ...tool,
                  status: approved ? ("done" as const) : ("failed" as const),
                  detail: approved ? tool.detail : "cancelled",
                  action: approval.action,
                  path: approval.path,
                  diff: approval.diff,
                  additions: approval.additions,
                  deletions: approval.deletions,
                  result: approved
                    ? `Edited ${approval.path} (+${approval.additions}/-${approval.deletions})`
                    : "Write cancelled.",
                }
              : tool,
          ),
        })),
      }));
      get().notify(approved ? "Debug write approved." : "Debug write rejected.");
      return;
    }

    try {
      await api.resolveToolApproval(approval.id, decision);
      set({ approval: null });
      void get().refreshTrust();
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  resolveCommand: async (decision) => {
    const command = get().commandApproval;
    if (!command) return;
    try {
      await api.resolveToolApproval(command.id, decision);
      set({ commandApproval: null });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  resolvePlan: async (approved) => {
    const plan = get().planApproval;
    if (!plan) return;
    if (plan.synthetic) {
      set({ planApproval: null });
      get().notify(approved ? "Debug plan approved." : "Debug plan discarded.");
      return;
    }
    try {
      await api.resolvePlanApproval(plan.id, approved);
      set({ planApproval: null });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  refreshTrust: async () => {
    try {
      set({ trust: await api.trustState(get().sessionId) });
    } catch {
      /* sidecar may be down; the indicator simply stays hidden */
    }
  },

  setPersistentTrust: async (enabled) => {
    try {
      await api.setTrustPersistent(enabled);
      // The PUT response is not session-scoped; re-read so the chip and the
      // Revoke button reflect any live session grant immediately.
      await get().refreshTrust();
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  revokeSessionTrust: async () => {
    try {
      set({ trust: await api.revokeSessionTrust(get().sessionId || "") });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  setBudgetOverride: (value) => set({ budgetOverride: value }),

  /**
   * Slash commands. Skills run without debug mode; the debug switch still needs
   * it. Returns false when the input isn't a command, so the composer falls
   * through to a normal send.
   *
   * Output goes to a floating panel rather than the transcript: a command card
   * in the chat would be saved to the session and sent to the model as context.
   */
  runSlash: async (input) => {
    const raw = input.trim();
    if (!raw.startsWith("/")) return false;

    const [name, ...rest] = raw.slice(1).split(/\s+/);
    const arg = rest.join(" ");
    const lower = name.toLowerCase();
    const panel = (title: string, body: string) => set({ debugPanel: { title, body } });

    // Debug is the switch that unlocks the rest, so it cannot itself be gated
    // behind debug mode (or shadowed by a skill that happens to use the name).
    if (lower === "debug") {
      get().toggleDebug();
      return true;
    }

    // Skills and the plugin runner are always available; debug commands still
    // need debug mode.
    if (lower === "doctor") {
      try {
        const report = await api.doctor();
        const lines = [
          `${report.counts.ok} ok · ${report.counts.warn} warn · ${report.counts.fail} fail`,
          "",
          ...report.checks.map((row) => `[${row.status}] ${row.label} — ${row.detail}`),
        ];
        panel("Runtime doctor", lines.join("\n"));
      } catch (error) {
        panel("Runtime doctor", (error as Error).message);
      }
      return true;
    }

    if (lower === "scorecard") {
      const format = (card: {
        passed: number;
        total: number;
        avg_score: number;
        tok_per_s?: number;
        evaluated_at?: string;
        by_category?: Record<string, number>;
      }) =>
        [
          `${card.passed}/${card.total} cases passed · avg ${Number(card.avg_score).toFixed(2)}`,
          `~${Number(card.tok_per_s ?? 0).toFixed(1)} tok/s · evaluated ${card.evaluated_at ?? "unknown"}`,
          "",
          "By category:",
          ...Object.entries(card.by_category ?? {})
            .sort(([left], [right]) => left.localeCompare(right))
            .map(([name, score]) => `  ${name.padEnd(14)} ${Number(score).toFixed(2)}`),
        ].join("\n");

      const target = arg.trim();
      if (target === "run") {
        try {
          const started = await api.startScorecardRun();
          if (!started.started) {
            panel("Scorecard", started.error ?? "Could not start the evaluation.");
            return true;
          }
          panel("Scorecard", `Evaluating… 0/${started.total ?? "?"}`);
          const poll = async () => {
            try {
              const state = await api.scorecardRunStatus();
              if (state.running) {
                set({
                  debugPanel: {
                    title: "Scorecard",
                    body: `Evaluating… ${state.done}/${state.total}`,
                  },
                });
                window.setTimeout(() => void poll(), 800);
                return;
              }
              if (state.error) {
                panel("Scorecard", state.error);
                return;
              }
              panel(
                "Scorecard",
                state.scorecard
                  ? `Saved.\n\n${format(state.scorecard)}`
                  : "Finished — no card was saved.",
              );
            } catch (error) {
              panel("Scorecard", (error as Error).message);
            }
          };
          window.setTimeout(() => void poll(), 400);
        } catch (error) {
          panel("Scorecard", (error as Error).message);
        }
        return true;
      }

      try {
        const card = target
          ? await api.getScorecard(target)
          : await api.getCurrentScorecard();
        panel("Scorecard", format(card));
      } catch (error) {
        panel("Scorecard", (error as Error).message);
      }
      return true;
    }

    if (lower === "cost") {
      try {
        const report = await api.usageReport();
        const lines = [
          `${report.window_hours}-hour window`,
          "",
          ...report.providers.map((row) => {
            const cost =
              row.estimated_cost === null
                ? "—"
                : `$${Number(row.estimated_cost).toFixed(2)}`;
            const reset =
              row.resets_in_seconds > 0
                ? `${Math.floor(row.resets_in_seconds / 60)}m`
                : "now";
            return (
              `${row.provider}${row.active ? " *" : ""}  ` +
              `${Math.round(row.used)}/${Math.round(row.capacity)} (${row.percent}%)  ` +
              `reset ${reset}  ~${cost}`
            );
          }),
          "",
          "* active provider — costs are list-price estimates, not billing.",
          "Local models are free; only the tracked window is counted.",
        ];
        panel("Usage & cost", lines.join("\n"));
      } catch (error) {
        panel("Usage & cost", (error as Error).message);
      }
      return true;
    }

    if (lower === "memory") {
      const target = arg.trim();
      const show = async () => {
        const data = await api.projectMemory();
        const lines = [
          `Project: ${data.project}`,
          "",
          data.rules_summary,
          "",
          `Memory — ${data.entries.length} entries`,
          ...data.entries.map((row) => `  ${row.id}  ${row.text}`),
          ...(data.entries.length ? [] : ["  (empty — /memory add <text>)"]),
          "",
          "Commands: /memory add <text> · remove <id|index> · clear · rules",
        ];
        panel("Project memory", lines.join("\n"));
      };
      try {
        if (target === "rules") {
          const data = await api.projectMemory();
          const lines = [
            data.rules_summary,
            "",
            ...data.rules.map((row) => `${row.name} — ${row.chars.toLocaleString()} chars`),
          ];
          panel("Project rules", lines.join("\n"));
        } else if (target.startsWith("add ")) {
          await api.addMemory(target.slice(4));
          await show();
        } else if (target.startsWith("remove ")) {
          await api.removeMemory(target.slice(7).trim());
          await show();
        } else if (target === "clear") {
          const { removed } = await api.clearMemory();
          panel(
            "Project memory",
            `Cleared ${removed} entr${removed === 1 ? "y" : "ies"}.`,
          );
        } else {
          await show();
        }
      } catch (error) {
        panel("Project memory", (error as Error).message);
      }
      return true;
    }

    if (lower === "review" || lower === "commit") {
      const staged = lower === "commit";
      try {
        const change = await api.gitDiff(staged ? "staged" : "review");
        if (change.error) {
          panel(staged ? "Commit draft" : "Review", change.error);
          return true;
        }
        if (!change.prompt || !change.display) {
          panel(staged ? "Commit draft" : "Review", "The diff could not be prepared.");
          return true;
        }
        await get().send("", {
          content: change.prompt,
          displayText: change.display,
        });
      } catch (error) {
        panel(staged ? "Commit draft" : "Review", (error as Error).message);
      }
      return true;
    }

    if (lower === "plan") {
      const task = arg.trim();
      if (!task) {
        panel("Plan", "Usage: /plan <task>");
        return true;
      }
      const shown = task.length > 60 ? `${task.slice(0, 59)}…` : task;
      await get().setMode("Planning");
      await get().send("", {
        content:
          "Draft a short numbered plan for this task. Call the plan tool with a " +
          "short task line and the numbered steps; do not execute anything yet. " +
          "If tools are unavailable, reply with the numbered plan only.\n\n" +
          `Task: ${task}`,
        displayText: `Plan · ${shown}`,
      });
      return true;
    }

    if (lower === "plugins") {
      get().openPlugins();
      return true;
    }

    if (lower === "skills") {
      const action = arg.trim().toLowerCase();
      if (!get().skills.length || action === "reload") await get().loadSkills();
      if (action === "reload") {
        panel("Skills", `${get().skills.length} skill(s) available.`);
        return true;
      }
      const buckets = new Map<string, SkillInfo[]>();
      for (const skill of get().skills) {
        const category = skill.category || "General";
        const bucket = buckets.get(category);
        if (bucket) bucket.push(skill);
        else buckets.set(category, [skill]);
      }
      const rank = new Map(CATEGORY_ORDER.map((name, index) => [name, index]));
      const categories = [...buckets.keys()].sort((left, right) => {
        const leftRank = rank.get(left) ?? CATEGORY_ORDER.length;
        const rightRank = rank.get(right) ?? CATEGORY_ORDER.length;
        return leftRank - rightRank || left.localeCompare(right);
      });
      if (action) {
        const needle = action.replace(/[-_]/g, " ").trim();
        const category = categories.find((name) => name.toLowerCase() === needle);
        if (!category) {
          panel(
            "Skills",
            `Unknown skill category: ${action}\nCategories: ${categories.join(", ")}`,
          );
          return true;
        }
        const entries = buckets.get(category) ?? [];
        const rows = entries.flatMap((skill) => {
          const aliases = skill.aliases.length
            ? `\n${" ".repeat(16)}aliases: ${skill.aliases.map((alias) => `/${alias}`).join(", ")}`
            : "";
          return [`/${skill.name.padEnd(14)}${skill.description}${aliases}`];
        });
        panel(
          `Skills · ${category}`,
          [
            `${entries.length} skill(s). Type /name [input] to place one in the composer.`,
            "",
            ...rows,
          ].join("\n"),
        );
        return true;
      }

      const rows = categories.map((category) => {
        const entries = buckets.get(category) ?? [];
        if (entries.length > 10) {
          return `${category.toUpperCase()} ${entries.length} · type /skills ${category.toLowerCase()}`;
        }
        const names = entries.map((skill) => `/${skill.name}`).join(", ");
        return `${category.toUpperCase()} ${entries.length} · ${names}`;
      });
      panel(
        "Skills",
        [
          `Skills · ${get().skills.length}`,
          "",
          ...(rows.length ? rows : ["No skills found."]),
          "",
          "Type / to browse and filter every command.",
          "Type /skills <category> for descriptions and aliases.",
          `Your own skills live in ${get().skillsDir || ".dizel/skills"} — ` +
            "Markdown with name and description frontmatter.",
          `Project skills: ${get().skillsProjectDir || ".agent/skills"} — ` +
            "folders with a SKILL.md.",
          "Run /skills reload after adding one.",
          ...(get().debug ? [] : ["Debug commands: enable debug, then type /help."]),
        ].join("\n"),
      );
      return true;
    }

    if (!get().skills.length) await get().loadSkills();
    const skill = get().skills.find(
      (entry) => entry.name === lower || entry.aliases.includes(lower),
    );
    // A skill may not shadow a debug command while debug is on.
    if (skill && !(get().debug && DEBUG_COMMAND_NAMES.has(lower))) {
      await get().attachSkill(skill, arg);
      get().requestComposerFocus();
      return true;
    }

    if (!get().debug) return false;

    switch (lower) {
      case "help":
        panel(
          "Debug commands",
          [
            "Inspect",
            "/ctx              context breakdown from the server",
            "/model            model + provider facts",
            "/capabilities     what each surface can do, and what is missing",
            "/status           one-screen state dump",
            "/history          list the messages sent to the model",
            "/bundle           copy a diagnostic bundle to the clipboard",
            "",
            "UI & render",
            "/echo <text>      append a fake reply (render test)",
            "/markdown         append every markdown style (render test)",
            "/thought          append a Thought panel with every markdown style",
            "/tooltest         append inspectable tool results and a synthetic write approval",
            "/previewtest      start the first page, or pass a page path; /previewtest run <cmd> starts an app",
            "/previewtest stop stop the real preview and check the Ended card",
            "/sub [action]     sub-agent cards; demo | live | running | waiting | done | failed | clear",
            "/preview [mode]   live preview; code | versions | close",
            "/plantest         append a synthetic plan approval",
            "/filler <n>       append n words of filler (scroll test)",
            "/error <text>     raise the error banner (UI test)",
            "/simulate <state>  loading | error | streaming | off",
            "/accent <name>    blue | teal | violet | rose",
            "",
            "Session",
            "/clear            start a new chat",
            "/export           save this chat as JSON",
            "/replay           resend the last prompt",
            "/copy             copy the last reply",
            "/pin              pin or unpin this chat",
            "/archive          archive this chat",
            "/stop             stop the current generation",
            "",
            "Context & tools",
            "/budget <n>|max   force the displayed context usage",
            "/ctxfull          fill the real context window (limit test)",
            "/usage [action]   window state; fill <pct> | exhaust | reset | expire",
            "/tools [on|off]   let the model call tools (read files, grep, calc)",
            "",
            "Runtime",
            "/bench <n>        time n runs (ttft + tok/s)",
            "/reset-ui         clear local state and reload",
            "/debug            turn debug mode off",
          ].join("\n"),
        );
        return true;

      case "ctx": {
        const usage = await api.contextUsage(get().sessionId);
        panel(
          "Context",
          [
            `system       ${usage.system}`,
            `conversation ${usage.conversation}`,
            `reserved     ${usage.reserved} (${usage.task || "no reply yet"})`,
            `used         ${usage.used} / ${usage.total}  (${usage.percent}%)`,
            `counting     ${usage.exact ? "exact — model tokenizer" : "estimated — chars/4"}`,
          ].join("\n"),
        );
        return true;
      }

      case "model": {
        const info = get().status?.model_info ?? {};
        panel(
          "Model",
          [
            `name       ${modelName(get().status)}`,
            `provider   ${get().status?.provider ?? "—"}`,
            `params     ${info.params ?? "—"}`,
            `context    ${info.ctx_len ?? "—"}`,
            `device     ${info.device ? String(info.device).toUpperCase() : "—"}`,
            `mode       ${get().mode}`,
            `session    ${get().sessionId ?? "unsaved"}`,
            `messages   ${get().messages.length}`,
          ].join("\n"),
        );
        return true;
      }

      case "clear":
        get().newChat();
        panel("Cleared", "Started a new chat.");
        return true;

      case "export": {
        const id = get().sessionId;
        if (!id) {
          panel("Export", "Nothing to export — this chat has no session yet.");
          return true;
        }
        const data = await api.getSession(id);
        const safe = data.title.replace(/[^\w\-. ]+/g, "").trim().slice(0, 48) || "chat";
        const saved = await window.dizel?.saveJson(
          `${safe}.json`,
          JSON.stringify(data, null, 2),
        );
        panel("Export", saved ? `Saved to ${saved}` : "Cancelled.");
        return true;
      }

      case "echo":
        set((state) => ({
          messages: [
            ...state.messages,
            {
              id: uid(),
              role: "assistant" as const,
              content: arg || "Echo with no argument.",
              createdAt: Date.now(),
            },
          ],
        }));
        panel("Echo", "Appended a fake assistant message (not saved).");
        return true;

      case "markdown":
      case "md":
        set((state) => ({
          messages: [
            ...state.messages,
            {
              id: uid(),
              role: "assistant" as const,
              content: DEBUG_MARKDOWN_SAMPLE,
              createdAt: Date.now(),
              durationMs: 4200,
            },
          ],
        }));
        panel(
          "Markdown",
          "Appended a fake assistant reply with every markdown style (not saved).",
        );
        return true;

      case "thought":
      case "think":
        set((state) => ({
          messages: [
            ...state.messages,
            {
              id: uid(),
              role: "assistant" as const,
              content:
                "A thought fixture is above. Open **Thought for 12s** to inspect every markdown style inside the Thought UI.",
              thinking: DEBUG_MARKDOWN_SAMPLE,
              thoughtMs: 12400,
              createdAt: Date.now(),
              durationMs: 2400,
            },
          ],
        }));
        panel(
          "Thought",
          "Appended a fake reply with a full-markdown Thought panel (not saved).",
        );
        return true;

      case "plantest":
        set({
          debugPanel: null,
          planApproval: {
            id: `debug-plan-${Date.now()}`,
            task: "Ship the release checklist",
            steps: ["Tag the release", "Publish the changelog", "Smoke-test the installer"],
            synthetic: true,
          },
        });
        return true;

      case "sub": {
        const action = arg.trim().toLowerCase() || "demo";
        const kinds = ["running", "waiting", "done", "failed"] as const;
        if (action === "help" || action === "?") {
          panel(
            "Sub-agent fixtures",
            [
              "Mounted cards use the same renderer as live child runs.",
              "",
              "/sub demo       all four states",
              "/sub live       run through running → waiting → done",
              "/sub running    one live card",
              "/sub waiting    one card paused on approval",
              "/sub done       one card with an expandable report",
              "/sub failed     one failed card",
              "/sub clear      remove the fixture rows",
            ].join("\n"),
          );
          return true;
        }
        if (action === "clear") {
          set((state) => ({
            debugPanel: null,
            messages: state.messages.filter(
              (message) => !message.subagents?.some((run) => run.synthetic),
            ),
          }));
          get().notify("Removed the sub-agent fixture cards.");
          return true;
        }
        if (action !== "demo" && action !== "live" && !kinds.includes(action as (typeof kinds)[number])) {
          panel(
            "Sub-agents",
            "Usage: /sub [demo|live|running|waiting|done|failed|clear]",
          );
          return true;
        }

        const make = (
          state: (typeof kinds)[number],
          index: number,
        ): SubagentRun => {
          const id = `debug-sub-${state}-${index}-${Date.now()}`;
          if (state === "done") {
            return {
              id,
              title: "Audit the tool loop",
              goal: "Check that a finished command is not reported as a failure.",
              status: "done",
              toolCount: 4,
              elapsedMs: 18_400,
              started: Date.now() - 18_400,
              synthetic: true,
              result:
                "Checked the tool outcome mapping and the parent loop.\n\n" +
                "- A zero-exit command is classified as done.\n" +
                "- Approval denial still reports a refusal.\n" +
                "- No files were changed.",
            };
          }
          if (state === "failed") {
            return {
              id,
              title: "Find the flaky test",
              goal: "Isolate the test that fails only in the full suite.",
              status: "failed",
              toolCount: 1,
              elapsedMs: 6_200,
              started: Date.now() - 6_200,
              synthetic: true,
              error: "Stopped after the fixture deliberately raised a failure.",
            };
          }
          if (state === "waiting") {
            return {
              id,
              title: "Draft the migration",
              goal: "Write the additive migration and call out anything destructive.",
              status: "waiting",
              detail: "Waiting for command approval: npm run migrate",
              toolCount: 1,
              started: Date.now() - 4_000,
              synthetic: true,
            };
          }
          return {
            id,
            title: "Trace the redirect",
            goal: "Follow the login redirect through the router and report the first mismatch.",
            status: "running",
            detail: "Reading src/router/auth.ts",
            toolCount: 2,
            started: Date.now() - 3_000,
            synthetic: true,
          };
        };

        const messageId = uid();
        const runs =
          action === "demo"
            ? kinds.map((kind, index) => make(kind, index))
            : [make(action as (typeof kinds)[number], 0)];
        set((state) => ({
          debugPanel: null,
          messages: [
            ...state.messages,
            {
              id: messageId,
              role: "assistant" as const,
              content:
                "Synthetic sub-agent flow — each child is shown beside tool activity, with its own status and report.",
              createdAt: Date.now(),
              subagents: runs,
            },
          ],
        }));

        if (action === "live") {
          const runId = runs[0].id;
          const patch = (next: Partial<SubagentRun>) =>
            set((state) => ({
              messages: state.messages.map((message) =>
                message.id === messageId
                  ? {
                      ...message,
                      subagents: (message.subagents ?? []).map((run) =>
                        run.id === runId ? { ...run, ...next } : run,
                      ),
                    }
                  : message,
              ),
            }));
          window.setTimeout(
            () => patch({ detail: "grep · src/router", toolCount: 2 }),
            500,
          );
          window.setTimeout(
            () =>
              patch({
                status: "waiting",
                detail: "Waiting for command approval: npm test",
                toolCount: 2,
              }),
            1_500,
          );
          window.setTimeout(
            () =>
              patch({
                status: "running",
                detail: "Running the focused test",
                toolCount: 3,
              }),
            2_600,
          );
          window.setTimeout(
            () =>
              patch({
                status: "done",
                detail: "",
                toolCount: 3,
                elapsedMs: 3_800,
                result:
                  "The focused test passes. The full suite failure is in a docs " +
                  "version check, not the sub-agent path.",
              }),
            3_800,
          );
        }
        get().notify(
          action === "live"
            ? "Mounted a live sub-agent card — running → waiting → done."
            : "Mounted sub-agent fixture cards (not saved).",
        );
        return true;
      }

      case "tooltest": {
        const diff = [
          "--- a/src/App.tsx",
          "+++ b/src/App.tsx",
          "@@ -1,3 +1,4 @@",
          "-export function App() {",
          "+export function App() {",
          "+  // reviewed by the tool-approval fixture",
          "   return null;",
          " }",
        ].join("\n");
        const written = [
          "const fixture = {",
          "  surface: 'desktop',",
          "  detail: 'visible after the call',",
          "};",
          "",
          "export default fixture;",
        ].join("\n");
        set((state) => ({
          debugPanel: null,
          approval: {
            id: `debug-approval-${Date.now()}`,
            toolId: "debug-write",
            tool: "edit_file",
            path: "src/App.tsx",
            action: "edit",
            diff,
            additions: 2,
            deletions: 1,
            synthetic: true,
          },
          messages: [
            ...state.messages,
            {
              id: uid(),
              role: "assistant" as const,
              content:
                "Synthetic tool flow — resolve the write card above, then click any tool row to inspect its details.",
              createdAt: Date.now(),
              tools: [
                {
                  id: "debug-grep",
                  synthetic: true,
                  name: "grep",
                  detail: "TODO · src",
                  status: "done" as const,
                  query: "TODO",
                  path: "src",
                  glob: "*.tsx",
                  result:
                    "src/App.tsx:12: // TODO: remove the fixture marker\nsrc/lib/tools.ts:4: // TODO: shared renderer\n\n2 matches in 2 files.",
                },
                {
                  id: "debug-read",
                  synthetic: true,
                  name: "read_file",
                  detail: "src/App.tsx:1-12",
                  status: "done" as const,
                  path: "src/App.tsx",
                  result:
                    "src/App.tsx — lines 1-12 of 48\nimport { useState } from \"react\";\n\nexport function App() {\n  const [ready, setReady] = useState(false);\n\n  return (\n    <main>\n      <h1>Dizel</h1>\n      <p>{ready ? \"ready\" : \"loading\"}</p>\n    </main>\n  );\n}\n",
                },
                {
                  id: "debug-write-file",
                  synthetic: true,
                  name: "write_file",
                  detail: "src/debug-fixture.ts",
                  status: "done" as const,
                  path: "src/debug-fixture.ts",
                  action: "create",
                  content: written,
                  result: "Created src/debug-fixture.ts (+6/-0)",
                  additions: 6,
                  deletions: 0,
                },
                {
                  id: "debug-search",
                  synthetic: true,
                  name: "web_search",
                  detail: "dizel local model",
                  status: "done" as const,
                  query: "dizel local model",
                  search_url: "https://duckduckgo.com/?q=dizel+local+model",
                  result:
                    "[1] Dizel 1.5 — local-first model\nA small model and desktop app that run locally.\nSource: https://github.com/D4niel-dev/Dizel\n\n[2] Dizel documentation\nInstall, launch, and model notes.\nSource: https://d4niel-dev.github.io/Dizel/",
                },
                {
                  id: "debug-write",
                  synthetic: true,
                  name: "edit_file",
                  detail: "src/App.tsx",
                  status: "running" as const,
                  path: "src/App.tsx",
                  action: "edit",
                  diff,
                  additions: 2,
                  deletions: 1,
                },
              ],
            },
          ],
        }));
        return true;
      }

      case "preview": {
        const mode = arg.trim().toLowerCase();
        if (!mode) {
          requestPreview();
          return true;
        }
        if (mode === "code") {
          requestPreview({ view: "code" });
          return true;
        }
        if (mode === "close" || mode === "stop") {
          requestPreview({ close: true });
          return true;
        }
        if (mode === "versions") {
          try {
            const root = (await api.getAgentWorkspace()).root || "";
            const current = await api.getPreview(root);
            const entry = current.preview?.entry || current.preview?.target || "";
            if (!entry) {
              panel("Preview versions", "Start a preview first — /preview");
              return true;
            }
            const { items } = await api.getPreviewVersions(root, entry);
            panel(
              "Preview versions",
              items.length
                ? [
                    entry,
                    "",
                    ...items.map(
                      (item, index) =>
                        `v${items.length - index} · ${new Date(item.saved).toLocaleString()} · ${item.bytes} bytes`,
                    ),
                  ].join("\n")
                : `No saved versions for ${entry} yet.`,
            );
          } catch (error) {
            panel(
              "Preview versions",
              error instanceof Error ? error.message : "Could not read versions.",
            );
          }
          return true;
        }
        panel("Preview", "Usage: /preview [code|versions|close]");
        return true;
      }

      case "previewtest": {
        const wanted = arg.trim();
        let workspace = "";
        try {
          workspace = (await api.getAgentWorkspace()).root;
        } catch (error) {
          panel("Preview test", (error as Error).message);
          return true;
        }
        if (!workspace) {
          panel("Preview test", "No Agent workspace is selected.");
          return true;
        }

        if (wanted.toLowerCase() === "stop") {
          try {
            const stopped = await api.stopPreview(workspace);
            panel(
              "Preview test",
              stopped.stopped
                ? `Stopped the preview in ${workspace}.\nThe inline card should now read Ended.`
                : "No preview was running in this workspace.",
            );
          } catch (error) {
            panel("Preview test", (error as Error).message);
          }
          return true;
        }

        const runMatch = /^run\s+([\s\S]+)$/i.exec(wanted);
        const command = runMatch?.[1].trim() ?? "";
        if (/^run\b/i.test(wanted) && !command) {
          panel("Preview test", "Usage: /previewtest run <command>");
          return true;
        }

        set({ debugPanel: null });
        try {
          let preview: PreviewData | null = null;
          if (command) {
            panel("Preview test", `Starting…\n\n${command}`);
            const started = await api.startPreview(workspace, { command, timeout: 45 });
            preview = started.preview;
          } else {
            const suggestions = await api.getPreviewSuggestions(workspace);
            if (!suggestions.files.length) {
              panel(
                "Preview test",
                [
                  "No HTML page found in this workspace.",
                  "Run /previewtest run <command> to start an app or dev server.",
                  suggestions.commands.length
                    ? `Project commands: ${suggestions.commands
                        .slice(0, 3)
                        .map((entry) => entry.command)
                        .join(" · ")}`
                    : "",
                ]
                  .filter(Boolean)
                  .join("\n"),
              );
              return true;
            }
            const match = wanted
              ? suggestions.files.find(
                  (entry) => entry.path === wanted || entry.name === wanted,
                )
              : suggestions.files[0];
            const target = match?.path ?? wanted;
            const started = await api.startPreview(workspace, { target });
            preview = started.preview;
          }

          if (preview?.status === "starting") {
            preview = await settlePreview(workspace, 53_000);
          }
          if (!preview) throw new Error("The preview API returned no state.");
          if (preview.status !== "ready" || !preview.url) {
            panel(
              "Preview test",
              [
                "The preview did not become ready.",
                preview.error || "",
                preview.output ? `\n${preview.output.slice(-1200)}` : "",
              ]
                .filter(Boolean)
                .join("\n"),
            );
            return true;
          }

          const card = previewFixture(preview);
          const opened = requestPreview({ workspace: preview.root, url: preview.url });
          set((state) => ({
            messages: [
              ...state.messages,
              {
                id: uid(),
                role: "assistant" as const,
                content:
                  "**Preview test** — a synthetic `preview` call. The card below is the " +
                  "same live frame a model gets; check reload, Open, and Ended. " +
                  "Run `/previewtest stop` to test the ended state.",
                createdAt: Date.now(),
                tools: [card],
              },
            ],
          }));
          if (opened) {
            // The command preview posts a "Starting…" panel while it boots; the
            // canvas replaces the transcript, so clear it before opening.
            set({ debugPanel: null });
          } else {
            panel(
              "Preview test",
              [
                `Live at ${preview.url}`,
                `${preview.mode === "command" ? "Command" : "Static"} preview in ${preview.root}.`,
                "",
                "Inline card added to the transcript. The full canvas is available in the Agent view.",
              ].join("\n"),
            );
          }
          get().notify(opened ? "Preview test opened." : "Preview test card added.");
        } catch (error) {
          panel("Preview test", (error as Error).message);
        }
        return true;
      }

      case "ctxfull": {
        // Fills the conversation with roughly a full context window so the *real*
        // limit is hit on the next send — /budget max only fakes the meter.
        const total = get().status?.model_info?.ctx_len ?? 2048;
        const chars = Math.min(240_000, Math.round(total * 4.4));
        const body = "The quick brown fox jumps over the lazy dog. "
          .repeat(Math.ceil(chars / 45) + 1)
          .slice(0, chars);

        set((state) => ({
          messages: [
            ...state.messages,
            {
              id: uid(),
              role: "assistant" as const,
              content: `**Context filler — about ${total} tokens**\n\n${body}`,
              createdAt: Date.now(),
            },
          ],
        }));
        panel(
          "Context",
          `Added roughly ${total} tokens of filler (${chars} chars).\n` +
            "Send any message to hit the real limit. /budget max only fakes the meter.",
        );
        return true;
      }

      case "filler": {
        const words = Math.min(4000, Math.max(10, Number(arg) || 400));
        const body = Array.from({ length: words }, (_, i) => `word${i + 1}`).join(" ");
        set((state) => ({
          messages: [
            ...state.messages,
            {
              id: uid(),
              role: "assistant" as const,
              content: `**${words} words of filler**\n\n${body}`,
              createdAt: Date.now(),
            },
          ],
        }));
        panel("Filler", `Appended ${words} words (not saved).`);
        return true;
      }

      case "error":
        set({ error: arg || "Test error raised by /error" });
        panel("Error", "Raised the error banner.");
        return true;

      case "replay": {
        const lastUser = [...get().messages].reverse().find((m) => m.role === "user");
        if (!lastUser) {
          panel("Replay", "No user message to replay.");
          return true;
        }
        panel("Replay", `Re-sending: ${lastUser.content.slice(0, 80)}`);
        set({ debugPanel: null });
        void get().send(lastUser.content);
        return true;
      }

      case "simulate": {
        const mode = arg.trim().toLowerCase();
        const status = get().status;
        if (mode === "loading") {
          set({
            status: {
              ...(status as ChatStatus),
              is_ready: false,
              load: {
                status: "loading",
                message: "Simulated load — /simulate off to clear",
                error: "",
                checkpoint: "simulated.gguf",
                is_ready: false,
                display_name: "Simulated Model",
              },
            },
          });
          panel("Simulate", "Forced the loading state. Run /simulate off to restore.");
        } else if (mode === "error") {
          set({ error: "Simulated failure — /simulate off to clear" });
          panel("Simulate", "Raised the error banner.");
        } else if (mode === "streaming") {
          set({ streaming: true });
          panel("Simulate", "Forced streaming=true. Send anything to clear it.");
        } else if (mode === "off") {
          const fresh = await api.getStatus();
          set({ status: fresh, error: null, streaming: false });
          panel("Simulate", "Restored the real status.");
        } else {
          panel("Simulate", "Usage: /simulate loading | error | streaming | off");
        }
        return true;
      }

      case "capabilities": {
        try {
          const data = await api.capabilities();
          panel("Capabilities", `${data.table ?? ""}\n\n${data.report}`);
          return true;
        } catch (error) {
          panel("Capabilities", (error as Error).message);
          return true;
        }
      }

      case "tools": {
        const action = arg.trim().toLowerCase();
        try {
          if (!action || action === "list") {
            // The sheet is the discoverable surface; the command just opens it.
            get().openTools();
            return true;
          }
          const enabled = action === "on" || action === "enable" || action === "true";
          const state = await api.setTools(enabled);
          panel(
            "Tools",
            enabled
              ? `Tool calls enabled — ${state.available.length} available.\n` +
                "The model can now ask to read files, search, or calculate."
              : "Tool calls disabled. Prompts are back to their normal size.",
          );
          return true;
        } catch (error) {
          panel("Tools", (error as Error).message);
          return true;
        }
      }

      case "usage": {
        // Debug surface for the 12-hour window: fill it, exhaust it, expire it.
        const [action, raw] = arg.trim().toLowerCase().split(/\s+/);
        try {
          if (!action) {
            const window_ = await api.usageWindow();
            panel(
              "Usage window",
              [
                `used        ${window_.used.toLocaleString()} / ${window_.capacity.toLocaleString()} (${window_.percent}%)`,
                `resets in   ${window_.resets_in}`,
                `exhausted   ${window_.exhausted ? "yes — sending is blocked" : "no"}`,
                `compactions ${window_.compactions_used} used, ${window_.compactions_remaining} left`,
                "",
                "usage fill <pct>   raise usage to trigger compaction",
                "usage exhaust      block sending",
                "usage reset        back to zero",
                "usage expire       pretend the window elapsed",
              ].join("\n"),
            );
            return true;
          }
          if (action === "fill") {
            const pct = Number(raw);
            const next = await api.usageDebug("fill", Number.isFinite(pct) ? pct : 90);
            panel(
              "Usage window",
              `Usage forced to ${next.percent}%.\n` +
                "Send a message — it should compact and drop a notice in the chat.",
            );
            return true;
          }
          if (action === "exhaust" || action === "reset" || action === "expire") {
            const next = await api.usageDebug(action);
            panel(
              "Usage window",
              `\`${action}\` applied — ${next.used.toLocaleString()} / ${next.capacity.toLocaleString()} ` +
                `(${next.percent}%), resets in ${next.resets_in}.\n` +
                (action === "exhaust"
                  ? "Send a message — it should refuse with the spent message."
                  : action === "expire"
                    ? "Send a message — usage should have reset to zero first."
                    : "Back to a clean window."),
            );
            return true;
          }
          panel("Usage window", `Unknown action \`${action}\`.`);
          return true;
        } catch (error) {
          panel("Usage window", (error as Error).message);
          return true;
        }
      }

      case "budget": {
        const total = get().status?.model_info?.ctx_len ?? 2048;
        if (!arg.trim() || arg.trim() === "off") {
          set({ budgetOverride: null });
          panel("Budget", "Visual override cleared — showing real usage.");
          return true;
        }
        if (arg.trim() === "max") {
          set({ budgetOverride: total });
          panel(
            "Budget",
            `Visual usage forced to ${total} / ${total} (100%).\nThe amber warning should now show. /budget off to clear.`,
          );
          return true;
        }
        const value = Number(arg);
        if (!Number.isFinite(value) || value < 0) {
          panel("Budget", "Usage: /budget <tokens> | max | off");
          return true;
        }
        set({ budgetOverride: Math.round(value) });
        panel(
          "Budget",
          `Visual usage forced to ${Math.round(value)} / ${total} (${Math.min(
            100,
            Math.round((value / total) * 100),
          )}%).\nThis is display only — the model still gets its real budget. /budget off to clear.`,
        );
        return true;
      }

      case "copy": {
        const lastReply = [...get().messages].reverse().find((m) => m.role === "assistant");
        if (!lastReply) {
          panel("Copy", "No reply to copy yet.");
          return true;
        }
        try {
          await navigator.clipboard.writeText(lastReply.content);
          panel("Copy", `Copied ${lastReply.content.length} characters.`);
        } catch {
          panel("Copy", "Clipboard unavailable.");
        }
        return true;
      }

      case "pin": {
        const id = get().sessionId;
        if (!id) {
          panel("Pin", "No session open.");
          return true;
        }
        await get().togglePin(id);
        const now = get().sessions.find((x) => x.id === id)?.pinned;
        panel("Pin", now ? "Pinned this chat." : "Unpinned this chat.");
        return true;
      }

      case "archive": {
        const id = get().sessionId;
        if (!id) {
          panel("Archive", "No session open.");
          return true;
        }
        await get().archiveSession(id);
        panel("Archive", "Archived. Find it under Workspaces → Archived.");
        return true;
      }

      case "stop":
        if (!get().streaming) {
          panel("Stop", "Nothing is generating.");
          return true;
        }
        await get().stop();
        panel("Stop", "Stopped generation.");
        return true;

      case "accent": {
        const value = arg.trim().toLowerCase();
        const allowed = ["blue", "teal", "violet", "rose"];
        if (!allowed.includes(value)) {
          panel("Accent", `Usage: /accent ${allowed.join(" | ")}`);
          return true;
        }
        get().setPrefs({ accent: value as Prefs["accent"] });
        panel("Accent", `Accent set to ${value}.`);
        return true;
      }

      case "status": {
        const st = get();
        const info = st.status?.model_info ?? {};
        panel(
          "Status",
          [
            `ready        ${st.status?.is_ready ?? false}`,
            `streaming    ${st.streaming}`,
            `provider     ${st.status?.provider ?? "—"}`,
            `model        ${modelName(st.status)}`,
            `ctx          ${info.ctx_len ?? "—"}${info.ctx_assumed ? " (assumed)" : ""}`,
            `session      ${st.sessionId ?? "unsaved"}`,
            `messages     ${st.messages.length}`,
            `mode         ${st.mode}`,
            `debug        ${st.debug}`,
            `budget ovr   ${st.budgetOverride ?? "off"}`,
            `dictation    ${st.dictationReady ? "ready" : "not downloaded"}`,
            `attachments  ${st.attachments.length}`,
          ].join("\n"),
        );
        return true;
      }

      case "history": {
        const rows = get().messages.map(
          (m, i) => `${String(i).padStart(2, "0")} ${m.role.padEnd(9)} ${m.content.length
            .toString()
            .padStart(5)} chars  ${m.content.slice(0, 40).replace(/\n/g, " ")}`,
        );
        panel(
          "Messages sent to the model",
          rows.length
            ? [`${rows.length} message(s), oldest first:`, "", ...rows].join("\n")
            : "No messages yet.",
        );
        return true;
      }

      case "reset-ui":
        try {
          localStorage.clear();
        } catch {
          /* storage unavailable */
        }
        panel("Reset UI", "Cleared local state. Reloading…");
        window.setTimeout(() => window.location.reload(), 600);
        return true;

      case "bench": {
        const runs = Math.min(10, Math.max(1, Number(arg) || 3));
        const prompt = "Explain what a token is in one sentence.";
        const lines: string[] = [];
        for (let i = 1; i <= runs; i += 1) {
          const started = performance.now();
          let first = 0;
          let text = "";
          const controller = new AbortController();
          try {
            await api.streamChat(
              prompt,
              null,
              (event) => {
                if (event.type === "token") {
                  if (!first) first = performance.now();
                  text += event.text;
                }
              },
              controller.signal,
            );
            const total = performance.now() - started;
            const tokens = Math.round(text.length / 4);
            lines.push(
              `run ${i}: ttft ${first ? Math.round(first - started) : "—"}ms · ` +
                `${(total / 1000).toFixed(1)}s · ~${Math.round(tokens / (total / 1000))} tok/s`,
            );
          } catch (error) {
            lines.push(`run ${i}: failed — ${(error as Error).message}`);
          }
        }
        panel(`Bench (${runs} run${runs === 1 ? "" : "s"})`, lines.join("\n"));
        return true;
      }

      case "bundle": {
        const info = get().status?.model_info ?? {};
        const usage = await api.contextUsage(get().sessionId);
        const bundle = {
          generated: new Date().toISOString(),
          app: { version: window.dizel ? "desktop" : "web" },
          doctor: await api.doctor().catch(() => null),
          model: {
            name: modelName(get().status),
            params: info.params,
            ctx: info.ctx_len,
            device: info.device,
          },
          mode: get().mode,
          provider: get().status?.provider,
          session: get().sessionId,
          messages: get().messages.length,
          context: usage,
          prefs: get().prefs,
        };
        try {
          await navigator.clipboard.writeText(JSON.stringify(bundle, null, 2));
          panel("Bundle", "Copied a diagnostic bundle to the clipboard.");
        } catch {
          panel("Bundle", "Clipboard unavailable.");
        }
        return true;
      }

      default:
        panel("Unknown command", `No such command: /${name}\nType /help for the list.`);
        return true;
    }
  },

  loadSkills: async () => {
    try {
      const { skills, user_dir, project_dir } = await api.listSkills();
      set({ skills, skillsDir: user_dir, skillsProjectDir: project_dir });
    } catch {
      /* the sidecar may still be starting; a direct /skill call retries */
    }
  },

  attachSkill: async (skill, args = "") => {
    try {
      const expanded = await api.expandSkill(skill.name, args);
      set((state) => ({
        attachedSkills: [
          ...state.attachedSkills,
          {
            name: skill.name,
            title: skill.title || skill.name,
            args,
            prompt: expanded.prompt,
          },
        ],
      }));
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  detachSkill: (index) =>
    set((state) => ({
      attachedSkills: state.attachedSkills.filter((_, i) => i !== index),
    })),

  clearAttachedSkills: () => set({ attachedSkills: [] }),

  /**
   * Carries the current conversation into a fresh chat.
   *
   * The model's window is 2048 tokens, so a long thread eventually starts
   * dropping its own history. Handing off keeps a summary of what came before
   * instead of letting the beginning vanish.
   */
  handoff: async () => {
    const { messages, streaming } = get();
    if (streaming || messages.length === 0) return;

    try {
      const { summary } = await api.summarizeMessages(
        messages.map((message) => ({ role: message.role, content: message.content })),
      );
      const note = summary || "Earlier conversation context was carried over.";

      const { session_id } = await api.createSession(
        [{ role: "system", content: `Carried over from an earlier chat. ${note}` }],
        "Continued chat",
      );

      await get().loadSessions();
      await get().openSession(session_id);
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  renameSession: async (id: string, title: string) => {
    const clean = title.trim().slice(0, 80);
    if (!clean) return;
    try {
      await api.renameSession(id, clean);
      await get().loadSessions();
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  setSessionTags: async (id: string, tags: string[]) => {
    try {
      const result = await api.setSessionTags(id, tags);
      // Patch the row in place: reloading the list would close the row's editor
      // and drop focus mid-edit.
      set((state) => ({
        sessions: state.sessions.map((session) =>
          session.id === id ? { ...session, tags: result.tags } : session,
        ),
      }));
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  openInTerminal: async (id: string) => {
    if (!window.dizel?.openInTerminal) {
      set({ error: "The terminal handoff needs the desktop app." });
      return;
    }
    const result = await window.dizel.openInTerminal(id);
    if (result.ok) get().notify("Opening this chat in the terminal…");
    else set({ error: result.error ?? "Could not open the terminal." });
  },

  removeSession: async (id: string) => {
    try {
      await api.deleteSession(id);
      // Clear the open chat first so it can't keep streaming into a deleted file.
      if (get().sessionId === id) get().newChat();
      await get().loadSessions();
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  send: async (text: string, options) => {
    const trimmed = text.trim();
    const attached = options?.content ? [] : get().attachedSkills;
    if ((!trimmed && attached.length === 0 && !options?.content) || get().streaming)
      return;

    // Images are only meaningful to a model that can see them. This also catches
    // a switch to a text-only model after images were already attached.
    const pendingImages = get().attachments.some((file) => Boolean(file.previewUrl));
    const visionInfo = get().status?.model_info;
    if (
      pendingImages &&
      (!visionInfo?.vision || visionInfo.vision_state === "probing")
    ) {
      set({ error: visionUnavailableMessage(get().status) });
      return;
    }

    // A normal chat writes in the project it was opened from, never the folder
    // an Agent task switched to. Agent runs set surface="agent" and keep theirs.
    if (get().surface === "chat") {
      try {
        await api.resetAgentWorkspace();
      } catch {
        /* keep the current root; the write guard still applies */
      }
    }

    // Edit-and-resend: rewind the saved session so the replaced message and
    // everything after it are gone before the new text goes out.
    const editingId = get().editingId;
    if (editingId) {
      const index = get().messages.findIndex((message) => message.id === editingId);
      const sessionId = get().sessionId;
      if (index >= 0 && sessionId) {
        try {
          await api.truncateSession(sessionId, index);
        } catch (error) {
          set({ error: (error as Error).message, editingId: null });
          return;
        }
        // Capture the pair before the truncation removes it — this is the whole
        // point of forking: the old answer survives the edit.
        const oldUser = get().messages[index];
        const oldReply = get().messages[index + 1] ?? null;
        set({
          pendingFork: {
            prompt: oldUser?.content ?? "",
            reply: oldReply && oldReply.role === "assistant" ? oldReply : null,
          },
        });
        set((state) => ({ messages: state.messages.slice(0, index), editingId: null }));
      } else {
        set({ editingId: null });
      }
    }

    const attachments = get().attachments;
    const content =
      options?.content ?? composeSkillContent(attached.map((skill) => skill.prompt), trimmed);
    const display = options?.displayText
      ? { text: options.displayText, skills: [] }
      : attached.length
        ? {
            text: trimmed,
            skills: attached.map(({ name, title, args }) => ({
              name,
              title,
              ...(args ? { args } : {}),
            })),
          }
        : undefined;
    const visionReady = Boolean(get().status?.model_info?.vision);
    const payload = composePrompt(content, attachments, visionReady);
    const imagePayload = visionReady
      ? attachments
          .map((file) => file.previewUrl)
          .filter((url): url is string => Boolean(url))
      : [];

    // A longer question earns a longer "thinking" beat, but the floor never
    // delays a one-line answer by more than a second.
    const pauseMode = get().prefs.thinkingPause;
    const customHoldMs = Math.min(
      86_400_000,
      Math.max(1000, Math.round(get().prefs.thinkingPauseCustom * 1000)),
    );
    const holdMs =
      pauseMode === "off"
        ? 0
        : pauseMode === "custom"
          ? customHoldMs
          : pauseMode === "long"
            ? 10000
            : Math.min(4000, Math.max(800, Math.round(trimmed.length * 12)));

    const userMessage: Message = {
      id: uid(),
      role: "user",
      content,
      createdAt: Date.now(),
      display,
      // Kept for display only — composePrompt already folded the text into the
      // payload the model receives.
      attachments: attachments.length ? attachments.map((file) => ({ ...file })) : undefined,
    };
    const assistantMessage: Message = {
      id: uid(),
      role: "assistant",
      content: "",
      createdAt: Date.now(),
      streaming: true,
      holdMs,
    };

    set((state) => ({
      messages: [...state.messages, userMessage, assistantMessage],
      streaming: true,
      error: null,
      approval: null,
      commandApproval: null,
      draft: "",
      attachments: [],
      attachedSkills: options?.content ? state.attachedSkills : [],
      preview: null,
    }));

    controller = new AbortController();
    const startedAt = Date.now();

    // Thinking duration is measured from the first reasoning delta to the first
    // answer token, where the chip's "Thought for…" label comes from.
    let thoughtStartedAt: number | null = null;
    let thoughtMs: number | undefined;
    const reasoningElapsed = () => {
      if (thoughtMs !== undefined) return thoughtMs;
      if (thoughtStartedAt === null) return undefined;
      thoughtMs = Date.now() - thoughtStartedAt;
      return thoughtMs;
    };

    try {
      await api.streamChat(
        payload,
        get().sessionId,
        (event) => {
          switch (event.type) {
            case "start":
              set({ sessionId: event.session_id });
              break;
            case "thinking":
              // Same target as "token" — patchLast finds the assistant message
              // being streamed, so reasoning and answer land on one bubble.
              if (thoughtStartedAt === null) thoughtStartedAt = Date.now();
              set((state) => ({
                messages: patchLast(state.messages, (m) => ({
                  ...m,
                  thinking: (m.thinking ?? "") + event.text,
                  // A chunk after the phase closed belongs to a new one: the
                  // model reasoned again after a tool result.
                  thoughts: m.thinkingPending
                    ? (m.thoughts ?? []).map((seg, i, all) =>
                        i === all.length - 1 ? { ...seg, text: seg.text + event.text } : seg,
                      )
                    : [
                        ...(m.thoughts ?? []),
                        { text: event.text, startedAt: Date.now() },
                      ],
                  thinkingPending: true,
                  thoughtStartedAt: m.thoughtStartedAt ?? thoughtStartedAt ?? undefined,
                })),
              }));
              break;
            case "token":
              set((state) => ({
                messages: patchLast(state.messages, (m) => ({
                  ...m,
                  content: m.content + event.text,
                  // The first visible token ends the reasoning phase.
                  thinkingPending: false,
                  thoughts: closeThoughts(m.thoughts),
                  thoughtMs: reasoningElapsed() ?? m.thoughtMs,
                })),
              }));
              break;
            case "tool": {
              const patch = toolEventPatch(event);
              set((state) => ({
                messages: patchLast(state.messages, (m) => {
                  const tools = m.tools ? [...m.tools] : [];
                  const index = tools.findIndex((tool) => tool.id === patch.id);
                  // The phase that just finished thinking is the one that asked
                  // for this call; without it every tool lands after all thoughts.
                  const phase = Math.max(0, (m.thoughts?.length ?? 1) - 1);
                  if (index >= 0) tools[index] = { ...tools[index], ...patch };
                  else tools.push({ ...patch, phase });
                  // A tool call can only land after the round finished thinking.
                  return {
                    ...m,
                    tools,
                    thinkingPending: false,
                    thoughts: closeThoughts(m.thoughts),
                  };
                }),
              }));
              break;
            }
            case "approval":
              set((state) => ({
                approval: {
                  id: event.id,
                  toolId: event.tool_id,
                  tool: event.tool,
                  path: event.path,
                  action: event.action,
                  diff: event.diff,
                  additions: event.additions,
                  deletions: event.deletions,
                },
                messages: patchLast(state.messages, (m) => ({
                  ...m,
                  tools: m.tools?.map((tool) =>
                    tool.id === String(event.tool_id)
                      ? {
                          ...tool,
                          path: event.path,
                          action: event.action,
                          diff: event.diff,
                          additions: event.additions,
                          deletions: event.deletions,
                        }
                      : tool,
                  ),
                })),
              }));
              break;
            case "command":
              set({
                commandApproval: {
                  id: event.id,
                  toolId: event.tool_id,
                  tool: event.tool,
                  command: event.command,
                  cwd: event.cwd,
                  shell: event.shell,
                  timeout: event.timeout,
                  sessionId: event.session_id,
                  source: event.source,
                  subagentId: event.subagent_id,
                  subagentTitle: event.subagent_title,
                },
              });
              break;
            case "subagent": {
              set((state) => ({
                messages: patchLast(state.messages, (m) => {
                  const list = m.subagents ? [...m.subagents] : [];
                  const index = list.findIndex((run) => run.id === event.id);
                  const previous = index >= 0 ? list[index] : null;
                  const next: SubagentRun = {
                    ...(previous ?? {
                      id: event.id,
                      title: event.title,
                      goal: event.goal ?? "",
                      status: "running",
                      started: event.started,
                    }),
                    title: event.title || previous?.title || "Sub-agent",
                    status: event.status ?? previous?.status ?? "running",
                    goal: event.goal ?? previous?.goal ?? "",
                    detail: event.detail ?? previous?.detail,
                    result: event.result ?? previous?.result,
                    error: event.error ?? previous?.error,
                    elapsedMs: event.elapsed_ms ?? previous?.elapsedMs,
                    toolCount: event.tool_count ?? previous?.toolCount,
                  };
                  if (index >= 0) list[index] = next;
                  else list.push(next);
                  return { ...m, subagents: list };
                }),
              }));
              break;
            }
            case "plan":
              set({
                planApproval: {
                  id: event.id,
                  task: event.task,
                  steps: event.steps,
                },
              });
              break;
            case "done":
              set((state) => ({
                approval: null,
                commandApproval: null,
                planApproval: null,
                messages: patchLast(state.messages, (m) => ({
                  ...m,
                  content: event.text || m.content,
                  streaming: false,
                  finishedAt: Date.now(),
                  durationMs: Date.now() - startedAt,
                  thoughtMs: reasoningElapsed() ?? m.thoughtMs,
                })),
                sessionId: event.session_id ?? state.sessionId,
              }));
              // A long answer often lands while you are in another app. The
              // TUI rings a bell; a window can only flash its taskbar button.
              if (document.hidden && get().prefs.notifyOnFinish) {
                window.dizel?.attention();
              }
              break;
            case "notice":
              // Server-side housekeeping the user should see, e.g. compaction.
              set((state) => ({
                messages: [
                  ...state.messages,
                  {
                    id: uid(),
                    role: "system" as const,
                    content: event.text,
                    createdAt: Date.now(),
                  },
                ],
              }));
              break;
            case "error":
              set((state) => ({
                error: event.message,
                sessionId: event.session_id || state.sessionId,
                approval: null,
                commandApproval: null,
                planApproval: null,
                messages: patchLast(state.messages, (m) => ({
                  ...m,
                  streaming: false,
                  failed: true,
                  finishedAt: Date.now(),
                  durationMs: Date.now() - startedAt,
                  thoughtMs: reasoningElapsed() ?? m.thoughtMs,
                  content: m.content || event.message,
                  tools: m.tools?.map((tool) =>
                    tool.status === "running"
                      ? { ...tool, status: "failed" as const }
                      : tool,
                  ),
                  subagents: m.subagents?.map((run) =>
                    run.status === "running" || run.status === "waiting"
                      ? { ...run, status: "failed" as const, error: event.message }
                      : run,
                  ),
                })),
              }));
              break;
          }
        },
        controller.signal,
        Boolean(get().pendingContinue),
        imagePayload,
        display,
        get().verbosity,
        Boolean(options?.fullAccess),
        Boolean(options?.autoApproveWrites),
        options?.agentTaskId,
        options?.workspace,
        options?.systemAddendum,
      );
    } catch (error) {
      const aborted = (error as Error).name === "AbortError";
      set((state) => ({
        error: aborted ? null : (error as Error).message,
        messages: patchLast(state.messages, (m) =>
          m.streaming
            ? {
                ...m,
                streaming: false,
                failed: !aborted,
                finishedAt: Date.now(),
                durationMs: Date.now() - startedAt,
                thoughtMs: reasoningElapsed() ?? m.thoughtMs,
                content: m.content || (aborted ? "" : (error as Error).message),
              }
            : m,
        ),
      }));
    } finally {
      controller = null;
      set({ streaming: false, approval: null, commandApproval: null, planApproval: null });
      get().commitFork();
      get().commitContinue();
      void get().refreshStatus();

      // The server truncates to fit rather than erroring, so a reply can arrive
      // having silently ignored earlier turns. Ask what it dropped and say so —
      // only when the count grows, so a long chat does not stack notices.
      void (async () => {
        try {
          const sessionId = get().sessionId;
          const usage = await api.contextUsage(sessionId);
          set({ serverUsage: usage });
          const dropped = usage.trimmed ?? 0;
          const noted = trimmedNoted.get(sessionId ?? "");
          if (dropped > 0 && dropped !== noted) {
            trimmedNoted.set(sessionId ?? "", dropped);
            set((state) => ({
              messages: [
                ...state.messages,
                {
                  id: uid(),
                  role: "system" as const,
                  content:
                    `Context limit reached — the model did not see the ` +
                    `${dropped} oldest message${dropped === 1 ? "" : "s"} of this chat. ` +
                    "Start a new chat to give it the full window again.",
                  createdAt: Date.now(),
                },
              ],
            }));
          }
        } catch {
          /* usage is a nicety; never fail a reply over it */
        }
      })();
      void get().loadSessions();
    }
  },

  regenerate: async () => {
    const { messages, streaming } = get();
    if (streaming) return;

    // Drop trailing assistant turns, then re-send the last user text.
    let end = messages.length;
    while (end > 0 && messages[end - 1].role === "assistant") end -= 1;
    if (end === 0 || messages[end - 1].role !== "user") return;

    const prompt = messages[end - 1].content;
    const replaced = messages.slice(end);
    const previous = replaced[0]?.siblings ?? (replaced[0] ? [replaced[0]] : []);

    set({ messages: messages.slice(0, end - 1) });
    await get().send(prompt);

    // Keep the old reply instead of destroying it: the new message becomes a
    // sibling of the one it replaced, and the bubble gains a ‹ › switcher.
    if (previous.length === 0) return;
    set((state) => {
      const next = state.messages.slice();
      const last = next[next.length - 1];
      if (!last || last.role !== "assistant") return {};
      const clean = previous.map(({ siblings: _s, siblingIndex: _i, ...rest }) => rest);
      next[next.length - 1] = {
        ...last,
        siblings: [...clean, last],
        siblingIndex: clean.length,
      };
      return { messages: next };
    });

    const sessionId = get().sessionId;
    const after = get().messages;
    const lastId = after[after.length - 1]?.id;
    const turn = lastId ? assistantTurnIndex(after, lastId) : -1;
    if (sessionId && turn >= 0) {
      const map = loadVariants(sessionId);
      map[String(turn)] = after[after.length - 1].siblings ?? [];
      saveVariants(sessionId, map);
    }
  },

  continueLast: async (id: string) => {
    if (get().streaming) return;
    set({ pendingContinue: id });
    await get().send(
      "Continue exactly where you stopped. Do not repeat any text you already wrote.",
    );
  },

  commitContinue: () => {
    const targetId = get().pendingContinue;
    if (!targetId) return;
    set({ pendingContinue: null });

    set((state) => {
      const next = state.messages.slice();
      const last = next[next.length - 1];
      const synthetic = next[next.length - 2];
      if (!last || last.role !== "assistant" || last.failed) return {};
      if (!synthetic || synthetic.role !== "user") return {};

      const targetIndex = next.findIndex((message) => message.id === targetId);
      if (targetIndex < 0) return {};

      // Join the two halves into one reply and drop the synthetic turn, so the
      // transcript reads as a single answer rather than two.
      const joined = `${next[targetIndex].content.trimEnd()}\n\n${last.content.trim()}`;
      next[targetIndex] = { ...next[targetIndex], content: joined };
      return { messages: next.slice(0, -2) };
    });
  },

  commitFork: () => {
    const pending = get().pendingFork;
    if (!pending) return;
    set({ pendingFork: null });

    set((state) => {
      const next = state.messages.slice();
      const last = next[next.length - 1];
      const userIndex = next.length - 2;
      const user = next[userIndex];
      if (!last || last.role !== "assistant" || !user || user.role !== "user") return {};

      const base = user.forks ?? [];
      // First edit: the old pair is not in the list yet, so seed it.
      const forks: Fork[] =
        base.length > 0
          ? [...base, { prompt: user.content, reply: last }]
          : [...base, { prompt: pending.prompt, reply: pending.reply }, { prompt: user.content, reply: last }];

      next[userIndex] = { ...user, forks, forkIndex: forks.length - 1 };
      return { messages: next };
    });
  },

  showFork: (id: string, delta: number) => {
    set((state) => {
      const index = state.messages.findIndex((message) => message.id === id);
      const user = state.messages[index];
      if (index < 0 || !user?.forks?.length) return {};

      const count = user.forks.length;
      const k = (((user.forkIndex ?? 0) + delta) % count + count) % count;
      const next = state.messages.slice();
      next[index] = { ...user, content: user.forks[k].prompt, forkIndex: k };

      const reply = user.forks[k].reply;
      if (reply && next[index + 1]?.role === "assistant") {
        next[index + 1] = { ...reply, id: next[index + 1].id };
      }
      return { messages: next };
    });
  },

  showSibling: (id: string, delta: number) => {
    set((state) => ({
      messages: state.messages.map((message) => {
        if (message.id !== id || !message.siblings?.length) return message;
        const count = message.siblings.length;
        const index = (((message.siblingIndex ?? 0) + delta) % count + count) % count;
        return { ...message, siblingIndex: index };
      }),
    }));
  },

  stop: async () => {
    controller?.abort();
    try {
      await api.stopGeneration();
    } catch {
      /* the abort already stopped the client side */
    }
  },

  openTools: () => set({ toolsOpen: true }),
  closeTools: () => set({ toolsOpen: false }),
  openPalette: () => set({ paletteOpen: true }),
  closePalette: () => set({ paletteOpen: false }),
  openReleaseNotes: () => {
    get().markReleaseNotesSeen(LATEST_VERSION);
    set({ releaseNotesOpen: true });
  },
  closeReleaseNotes: () => set({ releaseNotesOpen: false }),
  markReleaseNotesSeen: (version) => {
    try {
      localStorage.setItem(RELEASE_NOTES_SEEN_KEY, version);
    } catch {
      /* quota — the badge is a convenience */
    }
    set({ releaseNotesSeen: version });
  },
  openPlugins: () => set({ pluginsOpen: true }),
  closePlugins: () => set({ pluginsOpen: false }),

  restartSidecar: async () => {
    const bridge = window.dizel;
    if (!bridge?.restartSidecar) return;
    set({ error: null });
    const result = await bridge.restartSidecar();
    if (!result.ok) {
      set({ error: result.error ?? "Could not restart the model process." });
      return;
    }
    // The port and token are new, so both caches have to go.
    resetApi();
    resetSidecar();
    set({ sidecarDown: null, phase: "shell", booted: false });
    await get().boot();
  },

  newChat: () => {
    controller?.abort();
    set({
      chatEpoch: get().chatEpoch + 1,
      messages: [],
      sessionId: null,
      error: null,
      streaming: false,
      attachments: [],
      attachedSkills: [],
      editingId: null,
      serverUsage: null,
      contextUsage: null,
      // New chat belongs to the chat surface, not whichever workspace panel
      // happened to be open when it was pressed.
      workspaceView: null,
      // An empty conversation has no artifacts; a rail that can only say "no
      // files yet" is 360px of nothing.
      artifactsOpen: false,
    });
  },

  setTheme: (theme) => {
    localStorage.setItem(THEME_KEY, theme);
    applyTheme(theme);
    set({ theme });
  },

  cycleTheme: () => {
    const index = THEMES.indexOf(get().theme);
    get().setTheme(THEMES[(index + 1) % THEMES.length]);
  },

  toggleSidebar: () => set((state) => ({ sidebarCollapsed: !state.sidebarCollapsed })),

  toggleRecent: () => set((state) => ({ showRecent: !state.showRecent })),

  dismissError: () => set({ error: null, micError: null }),

  switchModel: async (path: string) => {
    try {
      set({ error: null });
      await api.loadModel(path);
      await api.saveConfig({ checkpoint: path });
      set({ status: await api.getStatus() });
      startPolling(set);
      void get().loadRecentModels();
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  setMode: async (mode: string) => {
    set({ mode });
    try {
      const applied = await api.applyProfile(
        localProfileFamily(get().status),
        mode,
        get().thinkingEffort,
        get().fastSpeed,
      );
      set({ modePrompt: applied.mode_prompt ?? "" });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  setThinkingEffort: async (effort) => {
    const next = normalizeEffort(effort);
    set({ thinkingEffort: next });
    if (get().mode !== "Thinking") return;
    try {
      const applied = await api.applyProfile(
        localProfileFamily(get().status),
        "Thinking",
        next,
      );
      set({ modePrompt: applied.mode_prompt ?? "" });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  setFastSpeed: async (speed) => {
    const next = normalizeSpeed(speed);
    set({ fastSpeed: next });
    if (get().mode !== "Fast") return;
    try {
      const applied = await api.applyProfile(
        localProfileFamily(get().status),
        "Fast",
        get().thinkingEffort,
        next,
      );
      set({ modePrompt: applied.mode_prompt ?? "" });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },

  addFiles: async () => {
    const bridge = window.dizel;
    if (!bridge) return;

    let paths: string[] = [];
    try {
      paths = await bridge.pickFiles("attachment");
    } catch {
      return;
    }

    await ingestPaths(paths, get().attachments, set);
  },

  addFolder: async () => {
    const bridge = window.dizel;
    if (!bridge) return;

    let paths: string[] = [];
    try {
      paths = await bridge.pickFolder();
    } catch {
      return;
    }

    if (paths.length === 0) {
      set({ error: "No readable text files in that folder." });
      return;
    }

    await ingestPaths(paths, get().attachments, set);
  },

  addImages: async () => {
    const state = get();
    const info = state.status?.model_info;
    if (!info?.vision || info.vision_state === "probing") {
      set({ error: visionUnavailableMessage(state.status) });
      return;
    }

    const bridge = window.dizel;
    if (!bridge) return;

    let paths: string[] = [];
    try {
      paths = await bridge.pickFiles("image");
    } catch {
      return;
    }

    await ingestPaths(paths, get().attachments, set, true);
  },

  addImageFiles: async (files) => {
    const state = get();
    if (files.length === 0) return;

    const info = state.status?.model_info;
    if (!info?.vision || info.vision_state === "probing") {
      set({ error: visionUnavailableMessage(state.status) });
      return;
    }

    const room = MAX_ATTACHMENTS - state.attachments.length;
    if (room <= 0) {
      set({ error: `Up to ${MAX_ATTACHMENTS} attachments per message.` });
      return;
    }

    const added: Attachment[] = [];
    const failures: string[] = [];

    for (const [index, file] of files.slice(0, room).entries()) {
      if (!file.type.startsWith("image/")) continue;
      const source = await readImageFile(file);
      if (!source) {
        failures.push(`${file.name || "Image"} — could not be read`);
        continue;
      }
      const name = file.name.trim() || `Pasted image ${index + 1}.png`;
      added.push({
        id: uid(),
        name,
        path: name,
        size: file.size,
        content: "",
        truncated: false,
        previewUrl: await prepareImageDataUrl(source),
      });
    }

    if (added.length > 0) {
      set((current) => ({
        attachments: [...current.attachments, ...added],
        error: null,
      }));
    }
    if (failures.length > 0) {
      set({ error: failures.join("; ") });
    }
  },

  attachPaths: async (paths) => {
    await ingestPaths(
      paths,
      get().attachments,
      set,
      Boolean(get().status?.model_info?.vision),
    );
  },

  setPreview: (attachment) =>
    // The two right-hand rails are exclusive: both open would squeeze the
    // transcript to a column of hyphens on a 1280px window.
    set(attachment ? { preview: attachment, artifactsOpen: false } : { preview: null }),

  openArtifacts: () => set({ artifactsOpen: true, preview: null }),
  closeArtifacts: () => set({ artifactsOpen: false }),
  toggleArtifacts: () =>
    set((state) =>
      state.artifactsOpen
        ? { artifactsOpen: false }
        : { artifactsOpen: true, preview: null },
    ),

  removeAttachment: (id) =>
    set((state) => ({ attachments: state.attachments.filter((a) => a.id !== id) })),

  openSettings: (tab) => {
    set({ settingsOpen: true, settingsTab: tab || "Chat", settingsError: null });
    void api
      .getPrompts()
      .then((prompts) => set({ modePrompt: prompts.mode_prompt ?? "" }))
      .catch(() => undefined);
  },

  closeSettings: () => set({ settingsOpen: false }),

  saveSettings: async (patch) => {
    const before = get().status;
    const previousPath = before?.load?.checkpoint ?? "";
    const previousDevice = before?.model_info?.device ?? "";
    const nextPath = typeof patch.checkpoint === "string" ? patch.checkpoint : previousPath;
    const nextDevice = typeof patch.device === "string" ? patch.device : previousDevice;

    set({ settingsError: null });

    try {
      await api.saveConfig(patch);
      await api.reloadSettings();
      set({ status: await api.getStatus(), settingsOpen: false, error: null });

      // Checkpoint labels are produced by the backend from the settings just
      // saved; refresh both lists so the picker reflects the toggle at once.
      void get().loadModels();
      void get().loadRecentModels();

      const theme = (patch.appearance as { theme?: string } | undefined)?.theme;
      if (theme && (THEMES as string[]).includes(theme)) {
        get().setTheme(theme as ThemeName);
      }

      // Apply display preferences immediately rather than waiting for a restart.
      const appearance = patch.appearance as Record<string, unknown> | undefined;
      if (appearance) {
        const nextPrefs = prefsFromConfig(appearance);
        applyPrefs(nextPrefs);
        set({ prefs: nextPrefs });
      }

      // Saving a different checkpoint (or device) has to actually load it —
      // the dialog tells the user it does. Only an explicit `checkpoint` in the
      // patch counts: the panel omits it when the field was not touched.
      const askedForCheckpoint =
        typeof patch.checkpoint === "string" || typeof patch.device === "string";
      if (askedForCheckpoint && nextPath && (nextPath !== previousPath || nextDevice !== previousDevice)) {
        await api.loadModel(nextPath, nextDevice || undefined);
        set({ status: await api.getStatus() });
        startPolling(set);
        void get().loadRecentModels();
      }
    } catch (error) {
      const message = (error as Error).message;
      const dialogWasOpen = get().settingsOpen;
      set({ settingsError: message });
      // A checkpoint/device change reloads the model AFTER the dialog closes,
      // so a failure there has no visible surface unless we raise a toast.
      if (!dialogWasOpen) {
        get().notify(`Settings saved, but the model could not reload: ${message}`);
      }
    }
  },

  micAction: async () => {
    if (get().micState !== "idle") {
      await get().toggleMic();
      return;
    }

    try {
      const status = await api.dictationStatus();
      set({ dictationReady: status.downloaded });

      if (!status.available) {
        set({
          micError:
            status.reason || "Whisper is not installed on this machine.",
        });
        return;
      }

      if (!status.downloaded) {
        set({ micError: null });
        await get().startDictation();
        return;
      }

      await get().toggleMic();
    } catch (error) {
      set({
        micError: `Could not check dictation status: ${(error as Error).message}`,
      });
    }
  },

  toggleMic: async () => {
    const { micState } = get();

    if (micState === "recording") {
      const active = recorder;
      recorder = null;
      if (!active) {
        set({ micState: "idle" });
        return;
      }

      set({ micState: "transcribing" });
      try {
        const blob = await active.stop();
        if (blob.size < 1200) {
          set({ micState: "idle", micError: "That was too short to transcribe." });
          return;
        }
        const { text } = await api.transcribeAudio(blob);
        if (!text) {
          set({ micState: "idle", micError: "Nothing was transcribed — try again closer to the mic." });
          return;
        }
        const draft = get().draft;
        set({
          draft: draft ? `${draft.trimEnd()} ${text}` : text,
          micState: "idle",
          micError: null,
        });
      } catch (error) {
        set({ micState: "idle", micError: (error as Error).message });
      }
      return;
    }

    if (micState !== "idle") return;

    try {
      recorder = await startRecording();
      set({ micState: "recording", micError: null });
    } catch (error) {
      set({
        micError: `Microphone unavailable: ${(error as Error).message}`,
      });
    }
  },

  setSurface: (surface) => {
    if (get().surface === surface) return;
    set({
      surface,
      // Each surface keeps its own choice: Chat on by default, Agent off.
      statusBarOpen: get().statusBarBySurface[surface] ?? true,
      surfaceEpoch: get().surfaceEpoch + 1,
      // The Agent surface owns its own rail; a hidden workspace panel would
      // otherwise reopen the moment the user returns to Chat.
      ...(surface === "agent" ? { workspaceView: null } : {}),
    });
  },

  openWorkspace: (view) =>
    set((state) => ({ workspaceView: state.workspaceView === view ? null : view })),

  closeWorkspace: () => set({ workspaceView: null }),

  addPrompt: (title, body) => {
    const next = [{ id: uid(), title: title.trim() || "Untitled", body }, ...get().prompts];
    persistPrompts(next);
    set({ prompts: next });
  },

  removePrompt: (id) => {
    const next = get().prompts.filter((prompt) => prompt.id !== id);
    persistPrompts(next);
    set({ prompts: next });
  },

  importChat: async () => {
    const bridge = window.dizel;
    if (!bridge) return;

    const paths = await bridge.pickFiles("attachment");
    if (paths.length === 0) return;

    const result = await bridge.readTextFile(paths[0]);
    if (!result.ok || typeof result.content !== "string") {
      set({ error: "That file could not be read." });
      return;
    }

    try {
      const parsed = JSON.parse(result.content) as { messages?: unknown; title?: string };
      const raw = Array.isArray(parsed.messages) ? parsed.messages : [];
      const messages = raw
        .filter(
          (item): item is { role?: unknown; content: string } =>
            Boolean(item) &&
            typeof item === "object" &&
            typeof (item as { content?: unknown }).content === "string",
        )
        .map((item) => ({ role: String(item.role ?? "user"), content: item.content }));

      if (messages.length === 0) {
        set({ error: "No messages found in that file." });
        return;
      }

      const title =
        parsed.title ||
        messages.find((m) => m.role === "user")?.content.slice(0, 45) ||
        "Imported chat";

      await api.createSession(messages, title);
      await get().loadSessions();
      set({ error: null });
    } catch (error) {
      set({ error: `Import failed: ${(error as Error).message}` });
    }
  },

  openProfile: () => set({ profileOpen: true }),

  closeProfile: () => set({ profileOpen: false }),

  toggleStatusBar: () =>
    set((state) => {
      const open = !state.statusBarOpen;
      return {
        statusBarOpen: open,
        statusBarBySurface: { ...state.statusBarBySurface, [state.surface]: open },
      };
    }),

  saveProfile: async (username, details, avatar, removeAvatar) => {
    try {
      const result = await api.saveProfile(username, details, avatar, removeAvatar);
      const url = await api.getAvatarUrl();
      const previous = get().avatarUrl;
      if (previous && previous !== url) URL.revokeObjectURL(previous);
      set({
        username: result.username || username || "You",
        profile: profileFromConfig({ ...result }),
        avatarUrl: url,
        profileOpen: false,
        error: null,
      });
    } catch (error) {
      set({ error: (error as Error).message });
    }
  },
}));

function startPolling(set: (partial: Partial<ChatState>) => void): void {
  if (pollTimer !== null) window.clearInterval(pollTimer);
  // A cold or busy machine can take minutes to build a model. Poll until the
  // load actually settles — a wall-clock deadline here left the loader frozen
  // on "Copying checkpoint weights…" long after the sidecar had finished, so
  // the UI only ever showed stale progress.
  const giveUpAt = Date.now() + 20 * 60_000;
  let failures = 0;

  pollTimer = window.setInterval(async () => {
    try {
      const status = await api.getStatus();
      failures = 0;
      set({ status });
      const visionPending = status.model_info.vision_state === "probing";
      const loadSettled =
        status.load.status === "ready" || status.load.status === "error";
      if ((loadSettled && !visionPending) || Date.now() >= giveUpAt) {
        if (pollTimer !== null) window.clearInterval(pollTimer);
        pollTimer = null;
      }
    } catch {
      // One dropped request must not freeze the loader; give up only after
      // several in a row.
      failures += 1;
      if (failures >= 5) {
        if (pollTimer !== null) window.clearInterval(pollTimer);
        pollTimer = null;
      }
    }
  }, 800);
}

// Apply the stored theme before first paint.
applyTheme(initialTheme());
