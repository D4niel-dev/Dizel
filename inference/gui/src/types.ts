export interface SystemStats {
  cpu: number;
  ram: number;
  ramUsedMb: number;
  ramTotalMb: number;
  platform: string;
  /** The machine's name, shown in the workbench instead of a folder label. */
  hostname?: string;
  uptimeSec: number;
}

export interface ProviderInfo {
  slug: string;
  name: string;
  avatar: string | null;
  requires_key: boolean;
  active: boolean;
  configured: boolean;
  model: string;
  /** Window for the active model: detected, known, or the vendor default. */
  context_limit?: number | null;
  /** Saved per-provider override, when one exists. */
  context_limit_override?: number | null;
  /** True when the number came from the provider rather than a table. */
  context_detected?: boolean;
}

export interface ModelFacts {
  app_name?: string;
  app_version?: string;
  model_name?: string;
  version?: string;
  model_size?: string;
  context_length?: string;
  vocab_size?: string;
  author?: string;
  description?: string;
  architecture?: string;
  num_layers?: number;
  num_heads?: number;
  kv_heads?: number;
  hidden_dim?: number;
  mlp_size?: number;
  capabilities?: string[];
  training_data?: string;
  train_tokens?: string;
  train_steps?: string;
  repository?: string;
  license?: string;
  build?: string;
  error?: string;
}

export type WorkspaceView =
  | "Chats"
  | "Image"
  | "Presentation"
  | "Riset"
  | "Archived"
  | "Library"
  | "Monitor";

/** The two primary surfaces. Workspaces live inside Chat; Agent is a peer. */
export type Surface = "chat" | "agent";

export type AgentStatus =
  | "queued"
  | "running"
  | "waiting"
  | "done"
  | "failed"
  | "stopped"
  | "paused";

export type AgentFilter = "active" | "done" | "all";

export type AgentStepStatus = "pending" | "active" | "done" | "failed";

export interface AgentStep {
  text: string;
  status: AgentStepStatus;
}

export interface AgentActivity {
  id?: string | number;
  name?: string;
  detail?: string;
  status?: ToolStatus;
  path?: string;
  action?: string;
  additions?: number;
  deletions?: number;
  text?: string;
}

export interface AgentArtifact {
  path: string;
  action: "write" | "edit" | "delete";
  additions?: number;
  deletions?: number;
}

export interface AgentTask {
  id: string;
  title: string;
  goal: string;
  workspace: string;
  autonomy: "ask" | "auto" | "full";
  /** Set on tasks spawned from a top-level task's workbench. */
  parent_id?: string;
  status: AgentStatus;
  created: string;
  updated: string;
  session_id: string;
  plan: AgentStep[];
  activity: AgentActivity[];
  artifacts: AgentArtifact[];
  result: string;
  error: string;
  elapsed_ms: number;
}

export interface AgentWorkspace {
  root: string;
  default: string;
  is_default: boolean;
}

export interface SavedPrompt {
  id: string;
  title: string;
  body: string;
}

export type FontScale = "Small" | "Medium" | "Large";

/** How long a reply may run. Scales its token budget on the server. */
export type Verbosity = "short" | "normal" | "detailed";

/** Display preferences that are actually applied by the UI, not just stored. */
export type AccentName = "blue" | "teal" | "violet" | "rose";
export type Density = "comfortable" | "compact";
export type FontFamily = "system" | "serif" | "mono";

export interface Prefs {
  fontScale: FontScale;
  showTimestamps: boolean;
  animations: boolean;
  syntaxHighlight: boolean;
  enterToSend: boolean;
  avatars: boolean;
  accent: AccentName;
  density: Density;
  clock24h: boolean;
  showSpeed: boolean;
  fontFamily: FontFamily;
  /** How wide the transcript column runs. */
  messageWidth: "comfortable" | "wide" | "full";
  /** A hairline between messages. */
  separators: boolean;
  /** Wrap long code lines instead of scrolling them sideways. */
  codeWrap: boolean;
  /** Browser spellcheck in the composer. */
  spellcheck: boolean;
  /** Keep the transcript pinned to the newest message while streaming. */
  autoScroll: boolean;
  /** How long the generating row is held before the answer is shown. */
  thinkingPause: "off" | "short" | "long" | "custom";
  /** Custom hold time in seconds, used when thinkingPause is "custom". */
  thinkingPauseCustom: number;
  /** Gap between turns. */
  messageSpacing: "comfortable" | "compact";
  /** The suggestion pills on an empty chat. */
  showSuggestions: boolean;
  /** Flash the taskbar when a reply lands while the window is in the background. */
  notifyOnFinish: boolean;
  /** Line height of reply and prompt text. */
  lineHeight: "normal" | "relaxed";
  /** Underline links inside replies. */
  underlineLinks: boolean;
  /** Solid surfaces instead of blurred glass. */
  reduceTransparency: boolean;
  /** Corner radius of the user bubble. */
  messageCorners: "rounded" | "soft" | "sharp";
  /** Model name in each reply's meta line. */
  showModelTag: boolean;
  /** Collapse the header's model pill into the status bar toggle once loaded. */
  modelPillCollapse: boolean;
  /** How streamed reply text is smoothed as it arrives. */
  typingAnimation: "off" | "fast" | "smooth" | "cinematic";
  /** Focus the composer when a chat opens or the app is ready. */
  autoFocusComposer: boolean;
  /** Escape clears the draft while the composer is focused. */
  escapeClearsDraft: boolean;
  /** Arrow Up in an empty composer edits your last message. */
  arrowUpEditsLast: boolean;
  /** Ctrl+Shift+C copies the latest reply. */
  copyLastReplyHotkey: boolean;
  /** Ctrl+Shift+X stops the current generation. */
  stopGenerationHotkey: boolean;
}

export type ProfileAccent = "blue" | "teal" | "violet" | "rose" | "amber";

/** How the welcome screen greets you. */
export type GreetingStyle = "warm" | "simple" | "time";

export interface ProfileDetails {
  bio: string;
  pronouns: string;
  accent: ProfileAccent;
  greetingStyle: GreetingStyle;
  createdAt: string;
}

export interface SidecarInfo {
  port: number;
  token: string;
}

export type UpdateStatus =
  | "idle"
  | "checking"
  | "available"
  | "downloading"
  | "downloaded"
  | "up-to-date"
  | "error";

export interface UpdateState {
  status: UpdateStatus;
  currentVersion: string;
  latestVersion: string;
  notes: string;
  releaseUrl: string;
  progress: number;
  error: string;
  autoCheck: boolean;
  canInstall: boolean;
  dev: boolean;
}

export interface AttachmentFile {
  ok: boolean;
  content?: string;
  size?: number;
  truncated?: boolean;
  error?: string;
}

export interface Attachment {
  id: string;
  name: string;
  path: string;
  size: number;
  content: string;
  truncated: boolean;
  /** Data URL for image attachments — shown to you, not sent to the model. */
  previewUrl?: string;
}

export interface ModelEntry {
  name: string;
  stem: string;
  display_name: string;
  path: string;
  size: number;
  modified: number;
  kind: string;
}

export interface ScorecardSummary {
  passed: number;
  total: number;
  pass_rate: number;
  avg_score: number;
  tok_per_s: number;
  evaluated_at: string;
  by_category: Record<string, number>;
  /** Present on cards written after the protocol was pinned (v3). */
  suite_version?: number;
}

export interface ScorecardCase {
  id: string;
  category: string;
  passed: boolean;
  score: number;
  duration_ms: number;
  /** Present on cards from suite v3 onward; older cards omit them. */
  expected?: string;
  actual?: string;
  error?: string | null;
}

export interface Scorecard extends ScorecardSummary {
  name: string;
  path: string;
  checkpoint: string;
  suite: string;
  suite_version: number;
  /** The pinned protocol a v3 card was measured under. */
  eval_settings?: Record<string, unknown>;
  cases: ScorecardCase[];
}

export interface RecentModelEntry extends ModelEntry {
  exists: boolean;
  scorecard?: ScorecardSummary | null;
}

export interface AppConfig {
  checkpoint?: string;
  device?: string;
  system_prompt?: string;
  sampling?: {
    temperature?: number;
    top_k?: number;
    top_p?: number;
    repetition_penalty?: number;
    max_new_tokens?: number;
  };
  appearance?: { theme?: string };
  user_profile?: { username?: string };
  [key: string]: unknown;
}

export type Role = "user" | "assistant" | "system";

export type FeedbackRating = "up" | "down";

export interface MessageFeedback {
  rating: FeedbackRating;
  reasons: string[];
  note: string;
  createdAt: number;
}

export type ToolStatus = "running" | "done" | "failed";

/** Everything a finished tool call needs to explain itself in the detail view. */
export interface ToolPayload {
  name: string;
  detail: string;
  result?: string;
  result_truncated?: boolean;
  path?: string;
  query?: string;
  glob?: string;
  url?: string;
  search_url?: string;
  action?: string;
  diff?: string;
  diff_truncated?: boolean;
  additions?: number;
  deletions?: number;
  content?: string;
  content_truncated?: boolean;
  old?: string;
  new?: string;
  replacement_truncated?: boolean;
  /** The running local preview a `preview` call opened. */
  preview_url?: string;
  preview_kind?: "static" | "command" | "";
  preview_workspace?: string;
  preview_target?: string;
  preview_id?: string;
}

export interface ToolCall extends ToolPayload {
  id: string;
  status: ToolStatus;
  /** Index of the reasoning phase that asked for it, so the transcript can put
   *  a tool under the thought that led to it instead of after every thought. */
  phase?: number;
  /** Debug fixture: not a real tool call. */
  synthetic?: boolean;
}

export interface ToolApproval {
  id: string;
  tool: string;
  path: string;
  action: string;
  diff: string;
  additions: number;
  deletions: number;
  toolId?: number | string;
  /** Debug fixture: resolve locally instead of answering a server request. */
  synthetic?: boolean;
}

export interface PlanApproval {
  id: string;
  task: string;
  steps: string[];
  /** Debug fixture: resolve locally instead of answering a server request. */
  synthetic?: boolean;
}

export interface CommandApproval {
  id: string;
  tool: string;
  command: string;
  cwd: string;
  shell: string;
  timeout: number;
  toolId?: number | string;
  /** The shared Agent terminal session the command will run in. */
  sessionId?: string;
  /** "agent", "user", or "preview" for the live preview process. */
  source?: string;
  /** Set when a sub-agent asked for the command. */
  subagentId?: string;
  subagentTitle?: string;
}

/** One model-delegated child run, shown live in the parent transcript. */
export interface SubagentRun {
  id: string;
  title: string;
  goal: string;
  status: "running" | "waiting" | "done" | "failed" | "stopped";
  detail?: string;
  result?: string;
  error?: string;
  started?: number;
  elapsedMs?: number;
  toolCount?: number;
  /** Debug fixture: no child task exists behind this card. */
  synthetic?: boolean;
}

/** One version of a turn: the prompt as edited, and the reply it produced. */
export interface Fork {
  prompt: string;
  reply: Message | null;
}

export interface SkillChip {
  name: string;
  title: string;
  args?: string;
}

/** A skill expanded at attach time and held beside the draft, not in it. */
export interface AttachedSkill extends SkillChip {
  prompt: string;
}

/** View-only record saved with a user message that carried skills. */
export interface MessageDisplay {
  text: string;
  skills: SkillChip[];
}

export interface ThoughtSegment {
  text: string;
  startedAt: number;
  /** Filled when the phase ends, so the block can say "Thought for 6s". */
  ms?: number;
}

export interface Message {
  id: string;
  role: Role;
  content: string;
  createdAt: number;
  streaming?: boolean;
  failed?: boolean;
  durationMs?: number;
  /** When the turn stopped streaming. `createdAt` → this is the whole turn,
   *  including tool rounds, which is what "Worked for 48s" reports. */
  finishedAt?: number;
  /** Reasoning streamed before the answer, when the model exposes one. */
  thinking?: string;
  /** True between the first reasoning chunk and the first answer token. Tools
   *  only run once this is false, so the Thought block must not spin then. */
  thinkingPending?: boolean;
  /** One entry per reasoning phase. A tool round thinks again, so a turn can
   *  hold several — each gets its own Thought block. */
  thoughts?: ThoughtSegment[];
  /** Wall-clock start of the reasoning phase, for the live Thinking clock. */
  thoughtStartedAt?: number;
  /** Time spent in that reasoning phase before the first answer token. */
  thoughtMs?: number;
  /** Versions of this turn. On a user message, switching swaps the prompt AND
   *  the reply below it — that is what editing a question actually forks. */
  forks?: Fork[];
  forkIndex?: number;
  /** Other replies to the same prompt. When present, the bubble shows a ‹ ›
   *  switcher and renders `siblings[siblingIndex]` instead of its own content. */
  siblings?: Message[];
  siblingIndex?: number;
  /** How long this reply was held behind the generating row. Set at send time
   *  so the pause can scale with the prompt without the bubble knowing it. */
  holdMs?: number;
  /** Files this message carried. Their text is also folded into `content` for
   *  the model; this copy exists so the transcript can show and open them. */
  attachments?: Attachment[];
  /** Attached skill chips. `content` stays exactly what the model saw. */
  display?: MessageDisplay;
  /** Tool calls this turn made, in execution order. */
  tools?: ToolCall[];
  /** Child runs this turn delegated to, in execution order. */
  subagents?: SubagentRun[];
}

export type StartupPhase = "shell" | "connected" | "hydrated";
export type VisionState = "probing" | "confirmed" | "heuristic" | "unsupported";

export interface ModelInfo {
  provider?: string;
  params?: string;
  device?: string;
  ctx_len?: number;
  /** True when no model reported its window and the value came from settings. */
  ctx_assumed?: boolean;
  /** Whether the loaded model can accept image input. */
  vision?: boolean;
  vision_state?: VisionState;
  /** True when the provider reports a native reasoning channel. Absent means
   *  "the provider did not say", which keeps the effort control hidden. */
  thinking?: boolean;
  /** Reply budget "auto" resolves to for this model. */
  auto_output_tokens?: number;
  d_model?: number;
  n_layers?: number;
  n_heads?: number;
  vocab?: number;
}

export type LoadStatus = "idle" | "loading" | "ready" | "error";

export interface LoadState {
  status: LoadStatus;
  message: string;
  error: string;
  checkpoint: string;
  display_name?: string;
  is_ready?: boolean;
}

export interface ChatStatus {
  is_ready: boolean;
  is_generating: boolean;
  provider: string;
  api_model: string;
  model_info: ModelInfo;
  load: LoadState;
}

export interface SessionSummary {
  id: string;
  title: string;
  created: string;
  preview: string;
  recent_summary: string;
  pinned: boolean;
  archived: boolean;
  tags: string[];
}

export interface SkillInfo {
  name: string;
  title: string;
  description: string;
  aliases: string[];
  category: string;
  source: string;
  builtin: boolean;
}

export type StreamEvent =
  | { type: "start"; session_id: string }
  | { type: "thinking"; text: string }
  | { type: "token"; text: string }
  | { type: "notice"; text: string }
  | ({ type: "tool"; phase: "start" | "done" | "failed"; id: number } & ToolPayload)
  | {
      type: "approval";
      id: string;
      tool_id: number;
      tool: string;
      path: string;
      action: string;
      diff: string;
      additions: number;
      deletions: number;
    }
  | { type: "plan"; id: string; task: string; steps: string[] }
  | {
      type: "command";
      id: string;
      tool_id: number;
      tool: string;
      command: string;
      cwd: string;
      shell: string;
      timeout: number;
      session_id?: string;
      source?: string;
      task_id?: string;
      subagent_id?: string;
      subagent_title?: string;
    }
  | {
      type: "subagent";
      phase: "start" | "update" | "done";
      id: string;
      title: string;
      goal?: string;
      status: SubagentRun["status"];
      detail?: string;
      result?: string;
      error?: string;
      started?: number;
      elapsed_ms?: number;
      tool_count?: number;
      subagent_id?: string;
      subagent_title?: string;
    }
  | { type: "done"; text: string; session_id: string }
  | { type: "error"; message: string; session_id?: string };
