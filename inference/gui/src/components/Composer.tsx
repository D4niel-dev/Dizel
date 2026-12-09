import {
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type ClipboardEvent,
  type ReactNode,
  type Ref,
} from "react";
import { createPortal } from "react-dom";

import { CommandDrawer } from "./CommandDrawer";
import { ContextRing } from "./ContextRing";
import { Icon } from "./Icon";
import { kindOf } from "./attachmentMeta";
import { ModelIcon } from "./Logo";
import { ProviderAvatar } from "./ProviderAvatar";
import { Skeleton } from "./Skeleton";
import { formatWindow, modelName, prettyModelName } from "../services/model";
import { Picker } from "./Picker";
import { VerbosityPicker } from "./VerbosityPicker";
import { ModePicker } from "./ModePicker";
import * as api from "../services/api";
import { useChat, visionUnavailableMessage } from "../store/chatStore";
import { usePresence } from "../hooks/usePresence";
import { useReducedMotion } from "../hooks/useReducedMotion";
import type { ScorecardSummary } from "../types";
import {
  buildCommandGroups,
  DEBUG_COMMAND_NAMES,
  filterCommands,
  flattenGroups,
  type CommandEntry,
  type CommandGroup,
} from "../services/commands";

/** Response modes for local models; profiles supply the per-family lists. */
const DEFAULT_MODES = ["Fast", "Planning", "Coding", "Thinking"];

/** The reply-length ladder. Server-side it scales the reply's token budget. */
const extension = (name: string) => {
  const parts = name.split(".");
  return parts.length > 1 ? (parts.pop() as string).slice(0, 3).toUpperCase() : "TXT";
};

const fileName = (path: string) => path.split(/[\\/]/).pop() || path;

const formatSize = (bytes: number) => {
  if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${bytes} B`;
};

type LocalEntry = {
  path: string;
  display_name: string;
  kind: string;
  size: number;
  exists?: boolean;
  scorecard?: ScorecardSummary | null;
};

/** 131072 → "128k", 1048576 → "1M". Read at a glance in the picker. */
/** Compact scorecard chip: pass rate as a fill, ratio as the label. */
function ScoreChip({
  card,
  detail,
  stale,
}: {
  card: ScorecardSummary;
  detail?: string;
  stale?: boolean;
}) {
  const rate = card.total ? card.passed / card.total : 0;
  const tone = rate >= 0.8 ? "good" : rate >= 0.5 ? "mid" : "low";
  return (
    <span
      className={"model-score is-" + tone + (stale ? " is-stale" : "")}
      title={
        `${card.passed}/${card.total} cases · ${Math.round(rate * 100)}% pass` +
        (detail ? ` · ${detail}` : "") +
        (stale ? " · measured with an older suite" : "")
      }
    >
      <b>{card.passed}</b>
      <i>/</i>
      {card.total}
      <span className="model-score-fill" style={{ width: `${rate * 100}%` }} />
    </span>
  );
}

export function Composer({
  emptyState: emptyStateProp,
  hostRef,
  draft: draftProp,
  onDraftChange,
  onSubmit,
  placeholderText,
  leadingControls,
  allowCommands = true,
  commandScope = "all",
  allowEmptySubmit = true,
  submitDisabled = false,
  showHint = true,
  modelOnRight = false,
}: {
  emptyState?: boolean;
  hostRef?: Ref<HTMLDivElement>;
  /** Let the Agent brief own its draft instead of the chat transcript. */
  draft?: string;
  onDraftChange?: (value: string) => void;
  /** Route the send action somewhere other than the chat stream. */
  onSubmit?: (text: string) => void;
  placeholderText?: string;
  leadingControls?: ReactNode;
  allowCommands?: boolean;
  /** The Agent drawer attaches prompt skills; it does not run chat commands. */
  commandScope?: "all" | "skills";
  /** Chat can send a skill or attachment on its own; an Agent task needs a goal. */
  allowEmptySubmit?: boolean;
  submitDisabled?: boolean;
  showHint?: boolean;
  /** Agent lays the model chip next to the mic; Chat keeps it on the left. */
  modelOnRight?: boolean;
}) {
  const storeDraft = useChat((s) => s.draft);
  const setStoreDraft = useChat((s) => s.setDraft);
  const draft = draftProp ?? storeDraft;
  const setDraft = onDraftChange ?? setStoreDraft;
  const send = useChat((s) => s.send);
  const stop = useChat((s) => s.stop);
  const streaming = useChat((s) => s.streaming);
  const ready = useChat((s) => s.status?.is_ready ?? false);

  const attachments = useChat((s) => s.attachments);
  const attachedSkills = useChat((s) => s.attachedSkills);
  const detachSkill = useChat((s) => s.detachSkill);
  const recentPaths = useChat((s) => s.recentPaths);
  const prompts = useChat((s) => s.prompts);
  const addFiles = useChat((s) => s.addFiles);
  const addFolder = useChat((s) => s.addFolder);
  const addImages = useChat((s) => s.addImages);
  const addImageFiles = useChat((s) => s.addImageFiles);
  const attachPaths = useChat((s) => s.attachPaths);
  const removeAttachment = useChat((s) => s.removeAttachment);
  const visionReady = useChat(
    (state) =>
      state.status?.model_info?.vision === true &&
      state.status?.model_info?.vision_state !== "probing",
  );

  // Empty state: the composer sits mid-screen, so the menu drops down into the
  // space below it. In a conversation the composer is pinned to the bottom and a
  // downward menu would fall off the window, so it opens upward.
  const storeEmptyState = useChat((s) => s.messages.length === 0);
  const emptyState = emptyStateProp ?? storeEmptyState;
  const placement = emptyState ? "down" : "up";
  const mode = useChat((s) => s.mode);
  const setMode = useChat((s) => s.setMode);
  const thinkingEffort = useChat((s) => s.thinkingEffort);
  const setThinkingEffort = useChat((s) => s.setThinkingEffort);
  const fastSpeed = useChat((s) => s.fastSpeed);
  const setFastSpeed = useChat((s) => s.setFastSpeed);
  const profiles = useChat((s) => s.profiles);

  const micState = useChat((s) => s.micState);
  const micError = useChat((s) => s.micError);
  const micAction = useChat((s) => s.micAction);
  const dictation = useChat((s) => s.dictation);
  const startDictation = useChat((s) => s.startDictation);
  const cancelDictation = useChat((s) => s.cancelDictation);
  const dismissDictation = useChat((s) => s.dismissDictation);
  const debug = useChat((s) => s.debug);
  const runSlash = useChat((s) => s.runSlash);
  const skills = useChat((s) => s.skills);
  const booted = useChat((s) => s.booted);
  const enterToSend = useChat((s) => s.prefs.enterToSend);
  const spellcheck = useChat((s) => s.prefs.spellcheck);
  const autoFocusComposer = useChat((s) => s.prefs.autoFocusComposer);
  const escapeClearsDraft = useChat((s) => s.prefs.escapeClearsDraft);
  const arrowUpEditsLast = useChat((s) => s.prefs.arrowUpEditsLast);
  const sessionId = useChat((s) => s.sessionId);
  const surfaceEpoch = useChat((s) => s.surfaceEpoch);
  // A surface switch remounts this field. Let the tabs own focus for that
  // moment: otherwise the fresh composer grabs it, lights up, and plays the
  // focus sheen just as the view transition lands, which reads as a cut.
  const skipAutoFocus = useRef(surfaceEpoch > 0);

  const [modeOpen, setModeOpen] = useState(false);
  const [modelOpen, setModelOpen] = useState(false);
  const [providerCards, setProviderCards] = useState<Record<string, ScorecardSummary | null>>({});
  const [scoring, setScoring] = useState(false);
  /** Live suite metadata — no hard-coded case counts or mode list. */
  const [suites, setSuites] = useState<api.SuiteInfo | null>(null);
  const [scoreMode, setScoreMode] = useState("");
  const [suiteOpen, setSuiteOpen] = useState(false);
  const [suiteRect, setSuiteRect] = useState<{
    top: number;
    left: number;
    width: number;
  } | null>(null);
  const [allModelsOpen, setAllModelsOpen] = useState(false);
  const [toolsOpen, setToolsOpen] = useState(false);
  const [imageNotice, setImageNotice] = useState<string | null>(null);
  // The chip and the side panel share one selection, so the panel highlights the
  // file whose chip is open.
  const openPreview = useChat((s) => s.preview);
  const setOpenPreview = useChat((s) => s.setPreview);

  const status = useChat((s) => s.status);
  // Keep an image notice aligned with the selected model, and clear it once
  // that model can actually see images.
  useEffect(() => {
    setImageNotice((current) => {
      if (!current) return current;
      return visionReady ? null : visionUnavailableMessage(status);
    });
  }, [status, visionReady]);
  const providers = useChat((s) => s.providers);
  const providerModels = useChat((s) => s.providerModels);
  const providerModelsError = useChat((s) => s.providerModelsError);
  const selectModel = useChat((s) => s.selectModel);
  const loadProviderModels = useChat((s) => s.loadProviderModels);
  const recentModels = useChat((s) => s.recentModels);
  const localModels = useChat((s) => s.models);
  const loadRecentModels = useChat((s) => s.loadRecentModels);
  const switchModel = useChat((s) => s.switchModel);
  const openSettings = useChat((s) => s.openSettings);
  const editingId = useChat((s) => s.editingId);
  const cancelEdit = useChat((s) => s.cancelEdit);

  const activeSlug = status?.provider ?? "local";
  const isLocal = activeSlug === "local";
  const activeProvider = providers.find((provider) => provider.slug === activeSlug);
  // Providers the reader has already connected, minus the one answering now
  // (its own models are listed further down). Without this, choosing the local
  // checkpoint hid every provider model behind a trip to Settings.
  const connectedProviders = providers.filter(
    (provider) =>
      provider.slug !== "local" &&
      provider.slug !== activeSlug &&
      provider.configured &&
      Boolean(provider.model),
  );

  // The local slot describes the local checkpoint, never the provider's model.
  // It used to fall back to `status.api_model`, so on Ollama the row read
  // "gemma4:e2b · Not loaded" — a model that was in fact loaded.
  const loadedLocal = Boolean(status?.load?.checkpoint || status?.load?.display_name);
  const localName = isLocal || loadedLocal ? modelName(status) : "No checkpoint loaded";
  const localMeta =
    [status?.model_info?.params, status?.model_info?.device?.toString().toUpperCase()]
      .filter(Boolean)
      .join(" · ") || (loadedLocal ? "Not active" : "Pick a checkpoint below");
  const localLower = localName.toLowerCase();
  const modelFamily = isLocal && ready
    ? /^dizel\b/.test(localLower)
      ? "Dizel"
      : /^mila\b/.test(localLower)
        ? "Mila"
        : "Generic"
    : "";

  /** The catalogue id is a slug; show a name, keep the id for the tooltip. */
  const providerModelLabel = (model: { id: string; name?: string }) =>
    model.name && model.name !== model.id ? model.name : prettyModelName(model.id);

  const modelLabel = isLocal
    ? localName
    : status?.api_model
      ? prettyModelName(status.api_model)
      : activeProvider?.name || activeSlug;

  const loadedPath = status?.load?.checkpoint ?? "";
  const normalizedPath = (path: string) => path.replace(/\\/g, "/").toLowerCase();
  const samePath = (a: string, b: string) => {
    const left = normalizedPath(a);
    const right = normalizedPath(b);
    return (
      Boolean(left && right) &&
      (left === right || left.endsWith(`/${right}`) || right.endsWith(`/${left}`))
    );
  };
  const recentKeys = new Set(recentModels.map((entry) => normalizedPath(entry.path)));
  const otherModels = localModels.filter(
    (entry) => !recentKeys.has(normalizedPath(entry.path)),
  );

  const pickLocal = async (path: string) => {
    if (!isLocal) await selectModel("local", "");
    await switchModel(path);
  };

  const renderLocalEntry = (entry: LocalEntry, active: boolean) => (
    <button
      key={entry.path}
      className={`model-row${active ? " active" : ""}${entry.exists ? "" : " is-missing"}`}
      disabled={!entry.exists}
      title={entry.exists ? entry.path : "This checkpoint file is no longer on disk."}
      onClick={() => {
        setModelOpen(false);
        void pickLocal(entry.path);
      }}
    >
      <span className="model-row-icon">
        <ModelIcon variant="dizel" size={22} />
      </span>
      <span className="model-row-text">
        <b>{entry.display_name}</b>
        <small>
          {entry.exists
            ? `${formatSize(entry.size)} · ${entry.kind.toUpperCase()}`
            : "Missing file"}
        </small>
      </span>
      {entry.scorecard ? (
        <ScoreChip
          card={entry.scorecard}
          detail={
            Object.entries(entry.scorecard.by_category ?? {})
              .map(([name, score]) => `${name} ${Number(score).toFixed(2)}`)
              .join(" · ") + ` · ${entry.scorecard.evaluated_at ?? ""}`
          }
          stale={
            Boolean(suites?.core.version) &&
            Boolean(entry.scorecard.suite_version) &&
            entry.scorecard.suite_version! < suites!.core.version
          }
        />
      ) : null}
      {active && <Icon name="check" size={13} />}
    </button>
  );



  const ref = useRef<HTMLTextAreaElement>(null);
  const composerRef = useRef<HTMLDivElement>(null);
  const drawerHostRef = useRef<HTMLDivElement>(null);
  useImperativeHandle(hostRef, () => composerRef.current as HTMLDivElement, []);
  const reduced = useReducedMotion();

  // A bare slash prefix is a command picker; once the first argument starts,
  // the drawer gets out of the way.
  const slash = allowCommands ? /^\/(\S*)$/.exec(draft) : null;
  const slashQuery = slash ? slash[1].toLowerCase() : null;
  const commandGroups = useMemo(() => {
    if (slashQuery === null) return [];
    const groups = filterCommands(buildCommandGroups(skills, debug), slashQuery);
    if (commandScope !== "skills") return groups;
    return groups
      .map((group) => ({
        ...group,
        entries: group.entries.filter((entry) => entry.kind === "skill"),
      }))
      .filter((group) => group.entries.length > 0);
  }, [skills, debug, slashQuery, commandScope]);
  const commandMatches = useMemo(() => flattenGroups(commandGroups), [commandGroups]);
  const [drawerDismissed, setDrawerDismissed] = useState(false);
  const [activeCommand, setActiveCommand] = useState(0);
  const drawerOpen =
    slashQuery !== null && !drawerDismissed && commandMatches.length > 0 && !editingId;
  const activeCommandIndex = Math.min(activeCommand, Math.max(0, commandMatches.length - 1));

  // Keep the tray mounted through its exit animation, with its last content.
  const drawer = usePresence<HTMLDivElement>(drawerOpen, {
    enterMs: reduced ? 0 : 180,
    exitMs: reduced ? 0 : 190,
  });
  const drawerCache = useRef<{
    groups: CommandGroup[];
    count: number;
    query: string;
    activeIndex: number;
  }>({ groups: [], count: 0, query: "", activeIndex: 0 });
  // Opening the skill picker replaces the draft with "/". Keep a real brief
  // aside so picking or cancelling gives it back instead of losing it.
  const draftBeforeSkillPicker = useRef<string | null>(null);

  // If the user abandons the slash prefix by writing a new brief, that brief
  // wins; never restore the older text over it.
  useEffect(() => {
    if (
      draftBeforeSkillPicker.current !== null &&
      (commandScope !== "skills" || !draft.startsWith("/"))
    ) {
      draftBeforeSkillPicker.current = null;
    }
  }, [draft, commandScope]);

  useEffect(() => {
    if (!drawerOpen) return;
    drawerCache.current = {
      groups: commandGroups,
      count: commandMatches.length,
      query: slashQuery ?? "",
      activeIndex: activeCommandIndex,
    };
  }, [drawerOpen, commandGroups, commandMatches, slashQuery, activeCommandIndex]);

  useEffect(() => {
    setDrawerDismissed(false);
    setActiveCommand(0);
  }, [slashQuery, debug]);

  useEffect(() => {
    if (!toolsOpen && !modelOpen && !modeOpen) return;
    setDrawerDismissed(true);
    if (draftBeforeSkillPicker.current !== null) {
      const preserved = draftBeforeSkillPicker.current;
      draftBeforeSkillPicker.current = null;
      setDraft(preserved);
    }
  }, [toolsOpen, modelOpen, modeOpen, setDraft]);

  useEffect(() => {
    if (modelOpen) void loadRecentModels();
  }, [modelOpen, loadRecentModels]);

  useEffect(() => {
    if (!modelOpen) setSuiteOpen(false);
  }, [modelOpen]);

  useEffect(() => {
    if (!modelOpen || suites) return;
    void api.getSuites().then(setSuites).catch(() => undefined);
  }, [modelOpen, suites]);

  const suiteRef = useRef<HTMLDivElement>(null);
  const suiteMenuRef = useRef<HTMLDivElement>(null);

  const toggleSuite = () => {
    if (!suiteOpen && suiteRef.current) {
      const r = suiteRef.current.getBoundingClientRect();
      setSuiteRect({ top: r.top, left: r.left, width: r.width });
    }
    setSuiteOpen((open) => !open);
  };

  useEffect(() => {
    if (!suiteOpen) return;
    const onDown = (event: MouseEvent) => {
      const target = event.target as Node;
      if (!suiteRef.current?.contains(target) && !suiteMenuRef.current?.contains(target)) {
        setSuiteOpen(false);
      }
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setSuiteOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [suiteOpen]);

  const connectedModels = useChat((s) => s.connectedModels);
  const loadConnectedModels = useChat((s) => s.loadConnectedModels);

  // Only the first open pays for the extra requests; later opens reuse what is
  // already cached, and the active provider keeps its own refresh button.
  const connectedSlugs = connectedProviders.map((provider) => provider.slug).join(",");

  useEffect(() => {
    if (!modelOpen) return;
    const keys = connectedProviders.flatMap((provider) =>
      (connectedModels[provider.slug] ?? []).map(
        (model) => `provider:${provider.slug}/${model.id}`,
      ),
    );
    if (keys.length === 0) return;
    void api
      .getScorecardSummaries(keys)
      .then((cards) => setProviderCards((prev) => ({ ...prev, ...cards })))
      .catch(() => undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelOpen, connectedSlugs, connectedModels]);

  useEffect(() => {
    if (!modelOpen) return;
    const missing = connectedProviders
      .map((provider) => provider.slug)
      .filter((slug) => connectedModels[slug] === undefined);
    if (missing.length > 0) void loadConnectedModels(missing);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [modelOpen, connectedProviders.length, connectedModels, loadConnectedModels]);

  useEffect(() => {
    if (!drawerOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      if (!(event.target instanceof Node)) return;
      if (composerRef.current?.contains(event.target)) return;
      if (drawerHostRef.current?.contains(event.target)) return;
      setDrawerDismissed(true);
      if (draftBeforeSkillPicker.current !== null) {
        const preserved = draftBeforeSkillPicker.current;
        draftBeforeSkillPicker.current = null;
        setDraft(preserved);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [drawerOpen]);

  useEffect(() => {
    if (!autoFocusComposer || !booted || !ready) return;
    if (skipAutoFocus.current) {
      skipAutoFocus.current = false;
      return;
    }
    window.requestAnimationFrame(() => ref.current?.focus());
  }, [autoFocusComposer, booted, ready, sessionId]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [draft]);

  // Skills insert a long template; the user's own text sits at the end, so
  // focus the field and scroll there rather than leaving it above the fold.
  const composerFocus = useChat((s) => s.composerFocus);
  useEffect(() => {
    if (!composerFocus) return;
    window.requestAnimationFrame(() => {
      const el = ref.current;
      if (!el) return;
      el.focus();
      el.setSelectionRange(el.value.length, el.value.length);
      el.scrollTop = el.scrollHeight;
    });
  }, [composerFocus]);

  const modes = modelFamily && profiles[modelFamily]?.length
    ? profiles[modelFamily]
    : DEFAULT_MODES;

  // Fast, Planning and Coding are prompt profiles written for Dizel's own
  // checkpoints. A provider model gets one mode — Thinking, with its effort —
  // and only when the provider says the model can reason at all.
  const dizelFamily = isLocal && (modelFamily === "Dizel" || modelFamily === "Mila");
  // A local checkpoint whose family is not known yet (still loading) keeps the
  // full list: narrowing it early would silently switch the saved mode.
  const localFamilyUnknown = isLocal && !modelFamily;
  // A provider model offers Thinking only when the provider reports a reasoning
  // channel; one that cannot reason has no mode at all.
  const canThink = isLocal || Boolean(status?.model_info?.thinking);
  const pickerModes =
    dizelFamily || localFamilyUnknown
      ? modes
      : canThink
        ? modes.filter((name) => name === "Thinking")
        : [];
  const pickerModeKey = pickerModes.join("|");

  // The loaded model decides the profile family; loading another family
  // re-applies the current mode so its prompt and sampling land on it.
  const appliedFamily = useRef("");
  useEffect(() => {
    if (!isLocal || !ready || !modelFamily) return;
    if (appliedFamily.current === modelFamily) return;
    appliedFamily.current = modelFamily;
    void setMode(mode);
  }, [isLocal, ready, modelFamily, mode, setMode]);

  // Keep the active mode inside what this model actually offers. Switching to a
  // provider model while "Coding" is selected would otherwise leave a Dizel
  // clause on a model that never had that mode.
  useEffect(() => {
    if (!ready) return;
    if (pickerModes.includes(mode)) return;
    void setMode(pickerModes[0] ?? "Fast");
  }, [ready, mode, pickerModeKey, setMode]);

  const pasteText = async () => {
    let text = "";
    try {
      text = (await window.dizel?.readClipboardText?.()) ?? "";
      if (!text) text = await navigator.clipboard.readText();
    } catch {
      /* clipboard permission or empty clipboard */
    }
    const clean = text.replace(/\r\n/g, "\n").trim();
    if (!clean) {
      useChat.setState({ error: "Clipboard has no text to paste." });
      return;
    }
    const next = draft.trim() ? `${draft.replace(/\s+$/, "")}\n\n${clean}` : clean;
    setDraft(next);
    window.requestAnimationFrame(() => ref.current?.focus());
  };

  const insertCodeBlock = () => {
    const block = "```\n\n```";
    const next = draft.trim() ? `${draft.replace(/\s+$/, "")}\n\n${block}` : block;
    setDraft(next);
    window.requestAnimationFrame(() => {
      const field = ref.current;
      if (!field) return;
      field.focus();
      const caret = next.length - 3;
      field.setSelectionRange(caret, caret);
    });
  };

  // Screenshots and copied images arrive as clipboard files. Keep ordinary
  // text paste native; only claim the event when there is an image to ingest.
  const pasteImages = (event: ClipboardEvent<HTMLDivElement>) => {
    const clipboard = event.clipboardData;
    if (!clipboard) return;

    const images: File[] = [];
    for (const item of Array.from(clipboard.items)) {
      if (item.kind !== "file") continue;
      const file = item.getAsFile();
      if (file?.type.startsWith("image/")) images.push(file);
    }
    if (images.length === 0) {
      for (const file of Array.from(clipboard.files)) {
        if (file.type.startsWith("image/")) images.push(file);
      }
    }
    if (images.length === 0) return;

    event.preventDefault();

    // Rich sources can put text and an image on the clipboard together. Keep
    // the text at the caret rather than swallowing it with the image.
    const plain = clipboard.getData("text/plain");
    if (plain) {
      const field = ref.current;
      const focused = field && document.activeElement === field;
      const start = focused ? field.selectionStart : draft.length;
      const end = focused ? field.selectionEnd : start;
      const next = draft.slice(0, start) + plain + draft.slice(end);
      setDraft(next);
      window.requestAnimationFrame(() => {
        const el = ref.current;
        if (!el) return;
        el.focus();
        const caret = start + plain.length;
        el.setSelectionRange(caret, caret);
      });
    }

    if (!visionReady) {
      setImageNotice(visionUnavailableMessage(status));
      return;
    }
    setImageNotice(null);
    void addImageFiles(images);
  };

  const clearAttachments = () => {
    for (const file of attachments) removeAttachment(file.id);
    useChat.getState().notify?.("Attachments cleared");
  };

  const restoreSkillDraft = (fallback = "") => {
    const preserved = draftBeforeSkillPicker.current;
    draftBeforeSkillPicker.current = null;
    setDraft(preserved ?? fallback);
  };

  const pickCommand = (entry: CommandEntry) => {
    setDrawerDismissed(true);
    if (entry.kind === "skill") {
      // The skill becomes a chip; give back the brief that was already typed.
      restoreSkillDraft("");
    } else {
      draftBeforeSkillPicker.current = null;
      setDraft("");
    }
    void runSlash(`/${entry.name}`);
  };

  const completeCommand = (entry: CommandEntry) => {
    setDraft(`/${entry.name} `);
    useChat.getState().requestComposerFocus();
  };

  const shownDrawer = drawerOpen
    ? {
        groups: commandGroups,
        count: commandMatches.length,
        query: slashQuery ?? "",
        activeIndex: activeCommandIndex,
      }
    : drawerCache.current;

  const commandDrawer = drawer.mounted ? (
    <CommandDrawer
      groups={shownDrawer.groups}
      query={shownDrawer.query}
      activeIndex={shownDrawer.activeIndex}
      count={shownDrawer.count}
      onHover={setActiveCommand}
      onPick={pickCommand}
      rootRef={drawer.ref}
      presenceProps={drawer.presenceProps}
      scope={commandScope}
    />
  ) : null;

  const canSubmit = Boolean(draft.trim()) || (allowEmptySubmit && attachedSkills.length > 0);

  const submit = () => {
    const text = draft.trim();
    if (!canSubmit) return;

    // Debug fixtures are developer tools, not task goals. They must also win
    // over a same-named skill in the drawer, and stay usable while a model is
    // still loading. /debug itself is exempt from the debug-mode gate so it
    // can turn that mode on.
    const slashName =
      allowCommands && text.startsWith("/")
        ? text.slice(1).split(/\s+/, 1)[0].toLowerCase()
        : "";
    if (
      slashName &&
      DEBUG_COMMAND_NAMES.has(slashName) &&
      (useChat.getState().debug || slashName === "debug")
    ) {
      setDraft("");
      void runSlash(text);
      return;
    }

    if (submitDisabled) return;

    // The send button is another way to take the highlighted suggestion.
    if (drawerOpen && commandMatches.length > 0) {
      pickCommand(commandMatches[activeCommandIndex]);
      return;
    }

    // In the Agent, a typed skill name attaches it just like picking it from
    // the drawer; only a real skill matches, so a normal goal is untouched.
    if (onSubmit && allowCommands && commandScope === "skills" && text.startsWith("/")) {
      const name = text.slice(1).split(/\s+/, 1)[0].toLowerCase();
      const skill = skills.find(
        (entry) => entry.name.toLowerCase() === name || entry.aliases.includes(name),
      );
      if (skill) {
        const attachedBefore = useChat.getState().attachedSkills.length;
        void runSlash(text).then((handled) => {
          // Keep the text if expansion failed, so the user can retry it.
          if (
            handled &&
            draft.trim() === text &&
            useChat.getState().attachedSkills.length > attachedBefore
          ) {
            restoreSkillDraft("");
          }
        });
        return;
      }
    }

    // Agent briefs route the final send into a task instead of the chat stream.
    if (onSubmit) {
      if (!text || streaming || !ready) return;
      onSubmit(text);
      return;
    }

    // Slash commands run before the readiness check — /skills and /model are
    // useful precisely when the model isn't loaded.
    if (allowCommands && text.startsWith("/")) {
      void runSlash(text).then((handled) => {
        const state = useChat.getState();
        if (handled) {
          // A skill attaches as a chip; the slash text itself is consumed.
          if (state.draft.trim() === text) setDraft("");
          return;
        }
        if (!state.streaming && (state.status?.is_ready ?? false)) void send(text);
      });
      return;
    }

    if (streaming || !ready) return;
    void send(draft);
  };

  const placeholder = () => {
    if (!booted) return "Write a message while Dizel starts…";
    if (micState === "recording") return "Listening… click the mic to stop";
    if (micState === "transcribing") return "Transcribing…";
    if (!ready) return "Waiting for the model to load...";
    if (placeholderText) return placeholderText;
    if (debug) return "Message Dizel… /skills · /help";
    return "Message Dizel… or /skills";
  };

  const modelPicker = (
    <Picker
      open={modelOpen}
      placement={placement}
      fitViewport
      onOpenChange={setModelOpen}
      triggerClassName="bar-chip"
      triggerTitle="Model"
      triggerDataCapability="model.switch"
      label={
        <>
          {isLocal ? (
            <ModelIcon variant="dizel" size={16} />
          ) : (
            <ProviderAvatar
              avatar={activeProvider?.avatar}
              size={16}
            />
          )}
          {modelLabel}
          <Icon name="chevronDown" size={11} />
        </>
      }
    >
      <div className="popover-label">Model</div>

      <button
        className={
          (isLocal ? "model-row active" : "model-row") +
          (!isLocal && !loadedLocal ? " is-missing" : "")
        }
        disabled={!isLocal && !loadedLocal}
        title={
          isLocal || loadedLocal
            ? "Use the local checkpoint"
            : "No local checkpoint is loaded — pick one below."
        }
        onClick={() => {
          setModelOpen(false);
          if (!isLocal) void selectModel("local", "");
        }}
      >
        <span className="model-row-icon">
          <ModelIcon variant={modelFamily === "Mila" ? "mila" : "dizel"} size={22} />
        </span>
        <span className="model-row-text">
          <b>{localName}</b>
          <small>{localMeta}</small>
        </span>
        {isLocal && <Icon name="check" size={13} />}
      </button>

      {connectedProviders.length > 0 && (
        <>
          <div className="popover-label">Recently connected</div>
          {connectedProviders.map((provider) => {
            const all = connectedModels[provider.slug] ?? [];
            // Fall back to the remembered model while the catalogue is on its
            // way, so the section never opens empty.
            const list = all.length > 0 ? all : [{ id: provider.model, name: provider.model }];
            return list.map((model) => (
              <button
                key={`${provider.slug}:${model.id}`}
                className={
                  "model-row" + (model.id === provider.model ? " active" : "")
                }
                title={`${provider.name} · ${model.id}`}
                onClick={() => {
                  setModelOpen(false);
                  void selectModel(provider.slug, model.id);
                }}
              >
                <span className="model-row-icon">
                  <ProviderAvatar avatar={provider.avatar} size={22} />
                </span>
                <span className="model-row-text">
                  <b>{providerModelLabel(model)}</b>
                  <small>
                    {provider.name}
                    {model.context_length
                      ? ` · ${formatWindow(model.context_length)}`
                      : ""}
                  </small>
                </span>
                {providerCards[`provider:${provider.slug}/${model.id}`] ? (
                  <ScoreChip
                    card={providerCards[`provider:${provider.slug}/${model.id}`]!}
                    detail={
                      providerCards[`provider:${provider.slug}/${model.id}`]!.evaluated_at ?? ""
                    }
                    stale={
                      Boolean(suites?.core.version) &&
                      Boolean(
                        providerCards[`provider:${provider.slug}/${model.id}`]!.suite_version,
                      ) &&
                      providerCards[`provider:${provider.slug}/${model.id}`]!.suite_version! <
                        suites!.core.version
                    }
                  />
                ) : null}
                {model.id === provider.model && <Icon name="check" size={13} />}
              </button>
            ));
          })}
        </>
      )}

      {recentModels.length > 0 && (
        <>
          <div className="popover-label">Recently loaded</div>
          {/* A tick in this menu means "this is the model answering". A local
              checkpoint can stay resident while a provider model is active, and
              ticking it too made the menu look like two models were selected. */}
          {recentModels.map((entry) =>
            renderLocalEntry(entry, isLocal && samePath(entry.path, loadedPath)),
          )}
        </>
      )}

      {otherModels.length > 0 && (
        <>
          <button
            type="button"
            className="popover-collapse"
            aria-expanded={allModelsOpen}
            onClick={() => setAllModelsOpen((open) => !open)}
          >
            <span>All checkpoints</span>
            <span className="popover-collapse-count">{otherModels.length}</span>
            <Icon name="chevronDown" size={11} />
          </button>
          {allModelsOpen &&
            otherModels.map((entry) =>
              renderLocalEntry(
                { ...entry, exists: true },
                isLocal && samePath(entry.path, loadedPath),
              ),
            )}
        </>
      )}

      {!isLocal && (
        <>
          <div className="popover-label-row">
            <span className="popover-label">{activeProvider?.name ?? activeSlug}</span>
            <button
              className="popover-icon-btn"
              title="Refresh models"
              aria-label="Refresh models"
              onClick={() => void loadProviderModels()}
            >
              <Icon name="refresh" size={12} />
            </button>
          </div>

          {providerModels.map((model) => (
            <button
              key={model.id}
              className={model.id === status?.api_model ? "model-row active" : "model-row"}
              title={model.id}
              onClick={() => {
                setModelOpen(false);
                void selectModel(activeSlug, model.id);
              }}
            >
              <span className="model-row-icon">
                <ProviderAvatar
                  avatar={activeProvider?.avatar}
                      size={22}
                />
              </span>
              <span className="model-row-text">
                <b>{providerModelLabel(model)}</b>
                <small>
                  {providerModelLabel(model) === model.id
                    ? activeProvider?.name ?? activeSlug
                    : model.id}
                  {model.context_length
                    ? ` · ${formatWindow(model.context_length)}`
                    : ""}
                </small>
              </span>
              {model.id === status?.api_model && <Icon name="check" size={13} />}
            </button>
          ))}

          {providerModels.length === 0 && (
            <div className="popover-empty">
              {providerModelsError ?? "No models listed for this provider."}
            </div>
          )}
        </>
      )}

      <div className="popover-sep" />
      <div className="popover-item ev-quick-run" ref={suiteRef}>
        <button
          className="ev-suite-trigger"
          onClick={toggleSuite}
          aria-expanded={suiteOpen}
          aria-label="Scorecard suite"
          title="Which suite to run"
        >
          <span>
            {scoreMode
              ? (suites?.modes.find((mode) => mode.id === scoreMode)?.label ?? scoreMode)
              : "Core suite"}
          </span>
          <b>{scoreMode
              ? (suites?.modes.find((mode) => mode.id === scoreMode)?.cases ?? "…")
              : (suites?.core.cases ?? "…")}</b>
          <Icon name="chevronDown" size={11} />
        </button>
        {suiteOpen &&
          suiteRect &&
          createPortal(
            <div
              ref={suiteMenuRef}
              className="ev-suite-menu"
              role="menu"
              aria-label="Scorecard suite"
              style={{
                position: "fixed",
                top: Math.max(8, suiteRect.top - 235),
                left: suiteRect.left,
                width: suiteRect.width,
              }}
            >
            {[
              { id: "", label: "Core suite", cases: suites?.core.cases ?? 0 },
              ...(suites?.modes ?? []).map((mode) => ({
                id: mode.id,
                label: mode.label,
                cases: mode.cases,
              })),
            ].map((option) => (
              <button
                key={option.id || "core"}
                role="menuitemradio"
                aria-checked={scoreMode === option.id}
                className={scoreMode === option.id ? "is-on" : ""}
                onClick={() => {
                  setScoreMode(option.id);
                  setSuiteOpen(false);
                }}
              >
                <span>{option.label}</span>
                <b>{option.cases}</b>
                {scoreMode === option.id && <Icon name="check" size={12} />}
              </button>
            ))}
            </div>,
            document.body,
          )}
      </div>
      <button
        className="popover-item"
        disabled={scoring}
        onClick={() => {
          setModelOpen(false);
          setScoring(true);
          void api
            .startScorecardRun({
              ...(isLocal ? {} : { provider: activeSlug, model: status?.api_model ?? "" }),
              ...(scoreMode ? { mode: scoreMode } : {}),
            })
            .then((result) => {
              if (!result.started) {
                useChat.getState().notify(result.error ?? "Could not start the scorecard run.");
                return;
              }
              useChat
                .getState()
                .notify(
                  `Scoring ${result.total ?? 0} cases on ${isLocal ? localName : activeProvider?.name ?? activeSlug}. It runs in the background.`,
                );
            })
            .catch((error: Error) => useChat.getState().notify(error.message))
            .finally(() => setScoring(false));
        }}
      >
        <span className="popover-item-main">
          {scoring ? "Starting scorecard…" : "Run scorecard"}
        </span>
        <span className="model-score-count">
          {scoreMode
            ? (suites?.modes.find((mode) => mode.id === scoreMode)?.cases ?? "…")
            : (suites?.core.cases ?? "…")}
        </span>
      </button>
      <button
        className="popover-item"
        onClick={() => {
          setModelOpen(false);
          openSettings();
        }}
      >
        <span className="popover-item-main">Manage models…</span>
      </button>
    </Picker>
  );

  // A provider model that reasons natively gets the same mode/effort control as
  // a local checkpoint; one that does not has nothing to control, so the picker
  // stays out of the bar entirely.
  const modePicker = canThink ? (
    <ModePicker
      open={modeOpen}
      onOpenChange={setModeOpen}
      placement={placement}
      modes={pickerModes}
      mode={mode}
      effort={thinkingEffort}
      speed={fastSpeed}
      onMode={(name) => {
        // Do not close here: ModePicker closes itself when a mode row is
        // clicked, and this same handler is reached from the effort panel,
        // where switching to Thinking must leave the panel open.
        void setMode(name);
      }}
      onEffort={(next) => {
        void setThinkingEffort(next);
      }}
      onSpeed={(next) => {
        void setFastSpeed(next);
      }}
    />
  ) : null;

  const modelSlot = <span className="composer-model-slot">{modelPicker}</span>;
  const modeSlot = modePicker ? (
    <span className="composer-mode-slot">{modePicker}</span>
  ) : null;

  return (
    <div className="composer-wrap">
      {dictation && dictation.state !== "idle" && (
        <div className={dictation.state === "error" ? "dictation-bar is-error" : "dictation-bar"}>
          <Icon name="mic" size={12} />
          <span
            className="dictation-text"
            title={dictation.state === "error" ? dictation.error : undefined}
          >
            {dictation.state === "downloading" &&
              (dictation.total === 0
                ? `Preparing Whisper ${dictation.size}…`
                : `Downloading Whisper ${dictation.size} — ${dictation.percent}%`)}
            {dictation.state === "done" && `Whisper ${dictation.size} ready — click the mic`}
            {dictation.state === "error" &&
              (dictation.error
                ? `Download failed — ${dictation.error}`
                : "Dictation model download failed")}
          </span>

          {dictation.state === "downloading" && (
            <span className="dictation-track">
              <span style={{ transform: `scaleX(${dictation.percent / 100})` }} />
            </span>
          )}

          {dictation.state === "downloading" ? (
            <button className="dictation-action" onClick={() => void cancelDictation()}>
              Cancel
            </button>
          ) : dictation.state === "error" ? (
            <>
              <button className="dictation-action" onClick={() => void startDictation()}>
                Retry
              </button>
              <button className="dictation-action" onClick={dismissDictation}>
                Dismiss
              </button>
            </>
          ) : (
            <button className="dictation-action" onClick={dismissDictation}>
              Dismiss
            </button>
          )}
        </div>
      )}

      {editingId && (
        <div className="edit-bar">
          <Icon name="compose" size={12} />
          <span>Editing your message — everything after it will be replaced.</span>
          <button className="edit-bar-cancel" onClick={cancelEdit}>
            Cancel
          </button>
        </div>
      )}

      <div
        className={
          "composer-stack" +
          (drawer.mounted
            ? emptyState
              ? " has-drawer-below"
              : " has-drawer-above"
            : "")
        }
      >
        {!emptyState && drawer.mounted && (
          <div
            className="composer-drawer-host is-above"
            ref={drawerHostRef}
            aria-hidden={drawer.phase === "exiting" || undefined}
          >
            {commandDrawer}
          </div>
        )}

        <div className="composer" ref={composerRef} onPaste={pasteImages}>
        {attachedSkills.length > 0 && (
          <div className="skill-chips" aria-label="Attached skills">
            {attachedSkills.map((skill, index) => (
              <div
                className="skill-chip"
                key={`${skill.name}-${index}`}
                title={`/${skill.name}${skill.args ? ` ${skill.args}` : ""} — applies when you send`}
              >
                <span className="skill-mark" aria-hidden="true">
                  ✦
                </span>
                <span className="skill-name">{skill.title}</span>
                <button
                  className="skill-x"
                  onClick={() => detachSkill(index)}
                  aria-label={`Remove ${skill.title}`}
                >
                  <Icon name="close" size={10} />
                </button>
              </div>
            ))}
          </div>
        )}
        {imageNotice && (
          <div className="composer-notice" role="alert">
            <Icon name="alert" size={14} />
            <span>{imageNotice}</span>
            <button
              type="button"
              aria-label="Dismiss"
              onClick={() => setImageNotice(null)}
            >
              <Icon name="close" size={11} />
            </button>
          </div>
        )}
        {attachments.length > 0 && (
          <div className="chips">
            {attachments.map((file) => (
              <div
                className={openPreview?.id === file.id ? "chip open" : "chip"}
                key={file.id}
                title={`${file.path} — click to read`}
                role="button"
                tabIndex={0}
                onClick={() => setOpenPreview(file)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    setOpenPreview(file);
                  }
                }}
              >
                {file.previewUrl ? (
                  <img className="chip-thumb" src={file.previewUrl} alt="" />
                ) : (
                  <span className={`chip-badge is-${kindOf(file.name).icon}`}>
                    {extension(file.name)}
                  </span>
                )}
                <span className="chip-name">{file.name}</span>
                <span className="chip-size">{formatSize(file.size)}</span>
                {file.truncated && <span className="chip-note">trimmed</span>}
                <button
                  className="chip-x"
                  onClick={(event) => {
                    event.stopPropagation();
                    removeAttachment(file.id);
                    if (openPreview?.id === file.id) setOpenPreview(null);
                  }}
                  aria-label={`Remove ${file.name}`}
                >
                  <Icon name="close" size={10} />
                </button>
              </div>
            ))}
          </div>
        )}

        <textarea
          ref={ref}
          rows={1}
          value={draft}
          spellCheck={spellcheck}
          disabled={false}
          placeholder={placeholder()}
          aria-autocomplete="list"
          aria-expanded={drawerOpen}
          aria-controls={drawerOpen ? "command-drawer" : undefined}
          aria-activedescendant={
            drawerOpen && commandMatches[activeCommandIndex]
              ? `command-option-${commandMatches[activeCommandIndex].name}`
              : undefined
          }
          onChange={(event) => {
            setDraft(event.target.value);
            setDrawerDismissed(false);
          }}
          onKeyDown={(event) => {
            if (event.nativeEvent.isComposing) return;

            // Backspace on an empty draft removes the newest attached skill,
            // the same way it would delete a character.
            if (
              event.key === "Backspace" &&
              draft === "" &&
              attachedSkills.length > 0
            ) {
              event.preventDefault();
              detachSkill(attachedSkills.length - 1);
              return;
            }

            if (drawerOpen) {
              const active = commandMatches[activeCommandIndex];
              if (event.key === "ArrowDown") {
                event.preventDefault();
                setActiveCommand((activeCommandIndex + 1) % commandMatches.length);
                return;
              }
              if (event.key === "ArrowUp") {
                event.preventDefault();
                setActiveCommand(
                  (activeCommandIndex - 1 + commandMatches.length) % commandMatches.length,
                );
                return;
              }
              if (
                event.key === "PageDown" ||
                event.key === "PageUp" ||
                event.key === "Home" ||
                event.key === "End"
              ) {
                event.preventDefault();
                const last = commandMatches.length - 1;
                if (event.key === "PageDown") {
                  setActiveCommand(Math.min(last, activeCommandIndex + 6));
                } else if (event.key === "PageUp") {
                  setActiveCommand(Math.max(0, activeCommandIndex - 6));
                } else if (event.key === "Home") {
                  setActiveCommand(0);
                } else {
                  setActiveCommand(last);
                }
                return;
              }
              if (event.key === "Tab") {
                event.preventDefault();
                if (active) completeCommand(active);
                return;
              }
              if (event.key === "Escape") {
                event.preventDefault();
                setDrawerDismissed(true);
                if (draftBeforeSkillPicker.current !== null) restoreSkillDraft();
                return;
              }
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                if (active) pickCommand(active);
                return;
              }
            }

            if (allowCommands && event.key === "Escape" && escapeClearsDraft && draft) {
              event.preventDefault();
              setDraft("");
              return;
            }
            if (
              allowCommands &&
              event.key === "ArrowUp" &&
              arrowUpEditsLast &&
              !draft.trim() &&
              !editingId
            ) {
              const lastUser = [...useChat.getState().messages]
                .reverse()
                .find((m) => m.role === "user");
              if (lastUser) {
                event.preventDefault();
                useChat.getState().beginEdit(lastUser.id);
              }
              return;
            }
            if (event.key !== "Enter") return;
            const modifier = event.ctrlKey || event.metaKey;
            // Enter sends by default; with the pref off, only Ctrl/Cmd+Enter does.
            const shouldSend = enterToSend ? !event.shiftKey : modifier;
            if (shouldSend) {
              event.preventDefault();
              submit();
            }
          }}
        />

        <div className="composer-bar">
          <Picker
            open={toolsOpen}
            placement={placement}
            fitViewport
            onOpenChange={setToolsOpen}
            triggerClassName={toolsOpen ? "bar-btn is-open" : "bar-btn"}
            triggerTitle="Add to prompt"
            label={<Icon name="plus" size={18} />}
          >
            <div className="popover-label">Attach</div>
            <button
              className="popover-item"
              disabled={attachments.length >= 4}
              onClick={() => {
                setToolsOpen(false);
                void addFiles();
              }}
            >
              <span className="popover-item-main">
                <Icon name="file" size={14} /> Files…
              </span>
            </button>
            <button
              className="popover-item"
              disabled={attachments.length >= 4}
              onClick={() => {
                setToolsOpen(false);
                void addFolder();
              }}
            >
              <span className="popover-item-main">
                <Icon name="folder" size={14} /> Folder…
              </span>
            </button>
            <button
              className="popover-item"
              disabled={attachments.length >= 4}
              title={
                visionReady
                  ? "Attach images — or paste them into the prompt"
                  : "This model has no vision input; choose a vision model to use images"
              }
              onClick={() => {
                setToolsOpen(false);
                if (!visionReady) {
                  setImageNotice(visionUnavailableMessage(status));
                  return;
                }
                setImageNotice(null);
                void addImages();
              }}
            >
              <span className="popover-item-main">
                <Icon name="image" size={14} /> Images…
              </span>
              <span className="popover-hint">
                {visionReady ? "vision" : "no vision"}
              </span>
            </button>

            {recentPaths.length > 0 && (
              <>
                <div className="popover-label">Recent</div>
                {recentPaths.slice(0, 3).map((path) => (
                  <button
                    key={path}
                    className="popover-item"
                    disabled={attachments.length >= 4}
                    title={path}
                    onClick={() => {
                      setToolsOpen(false);
                      void attachPaths([path]);
                    }}
                  >
                    <span className="popover-item-main">
                      <Icon name="file" size={14} />
                      <span className="popover-file">{fileName(path)}</span>
                    </span>
                  </button>
                ))}
              </>
            )}

            <div className="popover-sep" />
            <div className="popover-label">Reply</div>
            <VerbosityPicker open={toolsOpen} />

            <div className="popover-sep" />
            <div className="popover-label">Insert</div>
            <button
              className="popover-item"
              onClick={() => {
                setToolsOpen(false);
                void pasteText();
              }}
            >
              <span className="popover-item-main">
                <Icon name="copy" size={14} /> Paste text
              </span>
              <span className="popover-hint">clipboard</span>
            </button>
            <button
              className="popover-item"
              onClick={() => {
                setToolsOpen(false);
                insertCodeBlock();
              }}
            >
              <span className="popover-item-main">
                <Icon name="code" size={14} /> Code block
              </span>
              <span className="popover-hint">fenced</span>
            </button>
            <button
              className="popover-item"
              onClick={() => {
                setToolsOpen(false);
                // The Agent brief survives a trip through the skill picker;
                // Chat keeps its existing command flow.
                if (commandScope === "skills") {
                  const currentDraft = draft;
                  const isSlashQuery = /^\/\S*$/.test(currentDraft);
                  if (currentDraft.trim() && !isSlashQuery) {
                    draftBeforeSkillPicker.current = currentDraft;
                  } else if (!currentDraft.trim()) {
                    draftBeforeSkillPicker.current = null;
                  }
                }
                setDrawerDismissed(false);
                setDraft("/");
                useChat.getState().requestComposerFocus();
              }}
            >
              <span className="popover-item-main">
                <Icon name="sparkles" size={14} /> Prompt skills
              </span>
              <span className="popover-hint">/</span>
            </button>
            <button
              className="popover-item"
              onClick={() => {
                setToolsOpen(false);
                useChat.getState().openPlugins();
              }}
            >
              <span className="popover-item-main">
                <Icon name="plug" size={14} /> Plugins
              </span>
              <span className="popover-hint">MCP</span>
            </button>

            {prompts.length > 0 && (
              <>
                <div className="popover-sep" />
                <div className="popover-label">Saved prompts</div>
                {prompts.slice(0, 3).map((prompt) => (
                  <button
                    key={prompt.id}
                    className="popover-item"
                    title={prompt.body}
                    onClick={() => {
                      setToolsOpen(false);
                      const next = draft.trim()
                        ? `${draft.replace(/\s+$/, "")}\n\n${prompt.body}`
                        : prompt.body;
                      setDraft(next);
                      window.requestAnimationFrame(() => ref.current?.focus());
                    }}
                  >
                    <span className="popover-item-main">
                      <Icon name="book" size={14} />
                      <span className="popover-file">
                        {prompt.title || "Saved prompt"}
                      </span>
                    </span>
                  </button>
                ))}
              </>
            )}

            {attachments.length > 0 && (
              <>
                <div className="popover-sep" />
                <button
                  className="popover-item"
                  onClick={() => {
                    setToolsOpen(false);
                    clearAttachments();
                  }}
                >
                  <span className="popover-item-main">
                    <Icon name="trash" size={14} /> Clear attachments
                  </span>
                  <span className="popover-hint">{attachments.length}</span>
                </button>
              </>
            )}

          </Picker>

          {leadingControls}

          {!booted ? (
            modelOnRight ? (
              <>
                <span className="spacer" />
                <Skeleton width={128} height={24} radius={999} />
                <Skeleton width={62} height={24} radius={999} />
              </>
            ) : (
              <>
                <Skeleton width={128} height={24} radius={999} />
                <Skeleton width={62} height={24} radius={999} />
                <span className="spacer" />
              </>
            )
          ) : modelOnRight ? (
            <>
              {modeSlot}
              <span className="spacer" />
              {/* Agent: the reading sits in front of the model it describes. */}
              <ContextRing />
              {modelSlot}
            </>
          ) : (
            <>
              {modelSlot}
              {modeSlot}
              <span className="spacer" />
            </>
          )}

          <button
            className={micState === "recording" ? "bar-btn rec" : "bar-btn"}
            onClick={() => {
              // The selected Whisper size can change at any time. Re-check it
              // before recording; a cached "ready" flag belongs to the old
              // model and would otherwise fail with a 409 mid-transcription.
              void micAction();
            }}
            disabled={micState === "transcribing"}
            title={micState === "recording" ? "Stop and transcribe" : "Dictate"}
          >
            {micState === "transcribing" ? (
              <span className="mini-spin" />
            ) : (
              <Icon name="mic" size={16} />
            )}
          </button>

          {streaming ? (
            <button className="send-circle stop" onClick={() => void stop()} title="Stop generating">
              <span className="stop-square" />
            </button>
          ) : (
            <button
              className="send-circle"
              onClick={submit}
              disabled={!canSubmit || !ready || submitDisabled}
              title={
                !allowEmptySubmit && !draft.trim()
                  ? "Describe the outcome first"
                  : submitDisabled
                    ? "Starting task…"
                    : "Send"
              }
            >
              <Icon name="arrowUp" size={16} strokeWidth={2} />
            </button>
          )}
        </div>
      </div>

        {emptyState && drawer.mounted && (
          <div
            className="composer-drawer-host is-below"
            ref={drawerHostRef}
            aria-hidden={drawer.phase === "exiting" || undefined}
          >
            {commandDrawer}
          </div>
        )}
      </div>

      {micError ? (
        <div className="composer-hint is-error">{micError}</div>
      ) : !showHint ? null : (
        <div className={drawer.mounted ? "composer-hint is-hidden" : "composer-hint"}>
          <span>{enterToSend ? "Enter to send" : "Ctrl+Enter to send"}</span>
          <i />
          <span>{enterToSend ? "Shift+Enter for new line" : "Enter for new line"}</span>
          <i />
          {allowCommands && draft.trimStart().startsWith("/") ? (
            <span>/skills lists prompt skills</span>
          ) : (
            <span>Dizel can make mistakes. Please verify important information.</span>
          )}
        </div>
      )}
    </div>
  );
}