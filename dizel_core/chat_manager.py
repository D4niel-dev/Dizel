"""
dizel_ui/logic/chat_manager.py
────────────────────────────────
Adapter between the desktop UI and the Dizel inference engine.

Design principles
-----------------
* The UI never calls torch directly — everything goes through ChatManager.
* Generation runs in a daemon background thread so the UI never freezes.
* ChatManager raises clear exceptions when the model is not ready yet.
* The caller provides two callbacks:
    on_token(str)   — called for each decoded piece (streaming)
    on_done(str)    — called once with the full response when generation ends
    on_error(str)   — called if something goes wrong

Usage (from the UI layer)
--------------------------
    mgr = ChatManager()
    mgr.load_model("checkpoints/dizel-sft-best.pt", device="cpu")

    mgr.send_message(
        user_text  = "Hello!",
        on_token   = lambda tok: print(tok, end="", flush=True),
        on_done    = lambda full: update_bubble(full),
        on_error   = lambda msg: show_error(msg),
    )
"""

import itertools
import os
import sys
import threading
import time
from typing import Any, Callable, List, Dict, Optional

# Allow importing from project root. This module lives in dizel_core/, so the
# repo root is exactly one level up; resolving further up breaks checkpoints
# whose tokenizer path is stored relative to the repo.
_UI_DIR   = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_UI_DIR)   # project root (Dizel/)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


# ---------------------------------------------------------------------------
# Lazy imports — torch / model are only loaded when load_model() is called
# ---------------------------------------------------------------------------
_torch           = None
_F               = None
_DizelLM         = None
_Tokenizer       = None
_ROLE_TOKENS     = None
_END_TOKEN       = None
_CONFIG          = None


def _lazy_import() -> None:
    """Import heavy dependencies on first use."""
    global _torch, _F, _DizelLM, _Tokenizer, _ROLE_TOKENS, _END_TOKEN, _CONFIG
    if _torch is not None:
        return
    import torch
    import torch.nn.functional as F
    from model.architecture import DizelLM
    from training.dataset   import Tokenizer, ROLE_TOKENS, END_TOKEN
    from config             import CONFIG
    _torch       = torch
    _F           = F
    _DizelLM     = DizelLM
    _Tokenizer   = Tokenizer
    _ROLE_TOKENS = ROLE_TOKENS
    _END_TOKEN   = END_TOKEN
    _CONFIG      = CONFIG


# ---------------------------------------------------------------------------
# Default system prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are Dizel. You are not any other AI model or assistant — you are only Dizel. "
    "You are a highly capable, intelligent, and helpful AI assistant. "
    "You answer thoughtfully, concisely, and accurately. "
    "You use Markdown formatting to organize your thoughts and provide clear, structured text. "
    "Adapt your tone to the context — professional when needed, warm when appropriate."
)


from .config_manager import ConfigManager

# ---------------------------------------------------------------------------
# ChatManager
# ---------------------------------------------------------------------------
# A plan approval lifts this turn's tool-round ceiling so the model can carry
# out the steps it just proposed; the next turn starts from the normal budget.
PLAN_ROUND_BUDGET = 16


def round_limit(max_rounds: int, plan_approved: bool) -> int:
    return max(max_rounds, PLAN_ROUND_BUDGET) if plan_approved else max_rounds


def plan_approved(calls: List[Dict], outcomes: List[str]) -> bool:
    return any(
        str(call.get("name") or "") == "plan"
        and str(outcome or "").startswith("[plan] Approved")
        for call, outcome in zip(calls, outcomes)
    )


def _mentions_output_limit(message: str) -> bool:
    """True when a provider's 400 is about the requested output length."""
    text = (message or "").lower()
    return any(
        token in text
        for token in ("max_tokens", "max_completion_tokens", "max output", "output tokens")
    )


class _ToolTextFilter:
    """Hold back `<tool ...>...</tool>` while tokens stream.

    Parsing needs the raw text, but the transcript does not: the tag is
    protocol, not prose. Text is emitted with a small lag so a tag split across
    tokens is still recognised, and anything left unflushed at the end is
    dropped when it looks like an unterminated call.
    """

    OPEN = "<tool"
    CLOSE = "</tool>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_tool = False
        self._swallow_break = False

    def feed(self, piece: str) -> str:
        self._buf += piece
        out: list[str] = []
        while True:
            if self._in_tool:
                end = self._buf.lower().find(self.CLOSE)
                if end == -1:
                    # Keep enough tail to catch a split closing tag.
                    keep = len(self.CLOSE) - 1
                    self._buf = self._buf[-keep:] if len(self._buf) > keep else self._buf
                    return "".join(out)
                self._buf = self._buf[end + len(self.CLOSE):]
                self._in_tool = False
                self._swallow_break = True
                continue

            start = self._buf.lower().find(self.OPEN)
            if start != -1:
                out.append(self._buf[:start])
                self._buf = self._buf[start:]
                header = self._buf.find(">")
                if header == -1:
                    return "".join(out)
                self._buf = self._buf[header + 1:]
                self._in_tool = True
                continue

            keep = len(self.OPEN) - 1
            if len(self._buf) > keep:
                out.append(self._buf[:-keep])
                self._buf = self._buf[-keep:]
            text = "".join(out)
            if self._swallow_break and text:
                text = text.lstrip("\n")
                if text:
                    self._swallow_break = False
            return text

    def flush(self) -> str:
        rest, self._buf = self._buf, ""
        if self._in_tool or rest.lower().lstrip().startswith(self.OPEN):
            return ""
        return rest


class ChatManager:
    """
    Manages model loading, conversation history, and async generation.

    Thread safety
    -------------
    load_model() and send_message() are safe to call from the UI thread.
    All heavy work happens in daemon threads and results are delivered
    via callbacks — the UI must marshal those callbacks to its own thread
    if needed (CustomTkinter's .after() is appropriate).
    """

    def __init__(self) -> None:
        self._backend        = None
        self._is_generating  = False
        self._stop_requested = False
        self._lock           = threading.Lock()
        # Guards the backend reference itself. Loading builds a backend off to
        # the side and swaps it in only after it is ready, so a failed or slow
        # load can never leave ChatManager pointing at a half-built model.
        self._backend_lock   = threading.RLock()
        self._load_in_progress = False

        # Load persistent settings
        self._cfg = ConfigManager.load()
        # Response length carries a prompt clause, so it must be live from the
        # first turn — not only after a Settings save calls reload_sampling().
        self.turn_verbosity = self._cfg.get("token_budget", {}).get(
            "verbosity", "normal"
        )

        # Conversation state
        self.history:         List[Dict] = []
        # The user owns the base prompt; the mode clause is derived from the active
        # profile on every apply_profile. Older settings stored the two composed
        # together, so a trailing mode line is dropped here.
        from .token_budget import strip_legacy_mode_clause

        self.system_prompt:   str        = strip_legacy_mode_clause(
            str(self._cfg.get("system_prompt", SYSTEM_PROMPT) or "")
        )
        # The prompt without the per-turn tool block. A forked sub-agent starts
        # from this instead of inheriting the parent's protocol instructions.
        self._base_system_prompt: str = self.system_prompt
        self.mode_prompt:     str        = ""
        self.profile_base:    str        = ""
        # Project rules and memory, refreshed before each turn.
        self.project_context: str        = ""
        self.session_id:      Optional[str] = None

        # Active model variant & mode (set via apply_profile)
        self._active_model: str = "Dizel"
        self._active_mode:  str = "Fast"
        self._active_thinking_effort: str = "medium"
        self._active_profile = None  # ModelProfile, set by apply_profile()
        self.last_budget: int = 0    # tokens granted to the most recent reply
        self.last_task: str = ""     # intent classified for that reply

        # Sampling defaults (from disk)
        samp = self._cfg.get("sampling", {})
        self.temperature         = samp.get("temperature", 0.8)
        self.top_k               = samp.get("top_k", 50)
        self.top_p               = samp.get("top_p", 0.92)
        self.repetition_penalty  = samp.get("repetition_penalty", 1.15)
        # 0 means "size the reply to the model"; a number is an explicit cap.
        self.max_new_tokens      = samp.get("max_new_tokens", 0)

        # Detect whether the user has customized sampling in Settings.
        # When customized, the active profile's / task-type sampling must
        # NOT silently replace the user's manual slider values during
        # local generation (see _generate_worker Step 6). Defaults come
        # from ConfigManager._DEFAULTS so an untouched settings.json
        # compares equal and the flag stays False.
        _default_samp = ConfigManager._DEFAULTS.get("sampling", {})
        self._sampling_customized = any(
            float(samp.get(k, _default_samp.get(k))) != float(_default_samp.get(k))
            for k in ("temperature", "top_k", "top_p", "repetition_penalty")
        )

        # ── API Provider state ──────────────────────────────────────
        self._provider_slug  = "local"
        self._api_provider   = None   # BaseProvider instance
        self._api_key        = ""
        self._api_model      = ""
        self._vision_lock = threading.Lock()
        self._vision_flags = {}
        self._vision_unknown = set()
        # Everything the provider said about the model: capabilities, parameter
        # count, window. Filled by the same background probe as vision.
        self._model_meta = {}
        # Set by a tool round that burned the whole reply on thinking. The next
        # provider call answers without a reasoning channel.
        self._retry_no_think = False
        self._vision_generation = 0
        self._vision_inflight = None
        self._vision_probe_seq = 0
        self.VISION_PROBE_TIMEOUT = 4.0
        self._load_provider_state()

    def fork(self) -> "ChatManager":
        """A clean conversation on the same model, for one sub-agent run.

        The parent is paused inside its tool round while the child works, so the
        backend/provider reference can be shared. History, callbacks and the
        generation slot are intentionally not shared.
        """
        child = ChatManager()
        with self._backend_lock:
            child._backend = self._backend
            child._device = getattr(self, "_device", None)
            child._checkpoint_path = getattr(self, "_checkpoint_path", "")
        child._cfg = dict(self._cfg)
        child._provider_slug = self._provider_slug
        child._api_provider = self._api_provider
        child._api_key = self._api_key
        child._api_model = self._api_model
        child._active_model = self._active_model
        child._active_mode = self._active_mode
        child._active_thinking_effort = self._active_thinking_effort
        child._active_profile = self._active_profile
        child.system_prompt = getattr(self, "_base_system_prompt", self.system_prompt)
        child._base_system_prompt = child.system_prompt
        child.profile_base = self.profile_base
        child.mode_prompt = self.mode_prompt
        child.turn_verbosity = self.turn_verbosity
        child.temperature = self.temperature
        child.top_k = self.top_k
        child.top_p = self.top_p
        child.repetition_penalty = self.repetition_penalty
        child.max_new_tokens = self.max_new_tokens
        child._sampling_customized = self._sampling_customized
        child._vision_flags = dict(getattr(self, "_vision_flags", {}))
        child._vision_unknown = set(getattr(self, "_vision_unknown", set()))
        child._model_meta = dict(getattr(self, "_model_meta", {}))
        child.new_session()
        return child

    def _load_provider_state(self) -> None:
        """Load API provider config from disk."""
        self._vision_generation = getattr(self, "_vision_generation", 0) + 1
        from .config_manager import decrypt_key, provider_key
        api_cfg = self._cfg.get("api_router", {})
        self._provider_slug = api_cfg.get("provider", "local")
        self._api_model = api_cfg.get("model", "")
        self._api_key = decrypt_key(provider_key(self._cfg, self._provider_slug))

        if self._provider_slug != "local":
            try:
                from .providers import get_provider
                kwargs = {}
                if self._provider_slug == "ollama":
                    kwargs["ollama_url"] = api_cfg.get("ollama_url", "http://localhost:11434")
                elif self._provider_slug == "custom":
                    kwargs["custom_name"] = api_cfg.get("custom_name", "")
                    kwargs["custom_url"] = api_cfg.get("custom_url", "")
                self._api_provider = get_provider(self._provider_slug, **kwargs)
                print(f"[ChatManager] API provider loaded: {self._provider_slug}", flush=True)
            except Exception as e:
                print(f"[ChatManager] Failed to load provider '{self._provider_slug}': {e}", flush=True)
                self._api_provider = None
                self._provider_slug = "local"

        # Auto-select first available model when none is saved
        if self._provider_slug != "local" and not self._api_model:
            avail = api_cfg.get("available_models", [])
            if avail:
                first = avail[0]
                m_id = first.get("id") if isinstance(first, dict) else getattr(first, "id", "")
                if m_id:
                    self._api_model = m_id
                    api_cfg["model"] = m_id
                    self._cfg["api_router"] = api_cfg
                    from .config_manager import ConfigManager
                    ConfigManager.save(self._cfg)
                    print(f"[ChatManager] Auto-selected model: {m_id}", flush=True)

        self._start_vision_probe()

    def _start_vision_probe(self) -> None:
        if self._provider_slug == "local" or not self._api_model:
            return
        key = (self._provider_slug, self._api_model)
        with self._vision_lock:
            if key in self._vision_flags:
                return
            if self._vision_inflight == key:
                return
            self._vision_probe_seq += 1
            probe_id = self._vision_probe_seq
            self._vision_inflight = key
            generation = self._vision_generation
            provider = self._api_provider
            model = self._api_model
        thread = threading.Thread(
            target=self._vision_probe_worker,
            args=(key, probe_id, generation, provider, model),
            daemon=True,
            name="dizel-vision-probe",
        )
        thread.start()
        timer = threading.Timer(
            self.VISION_PROBE_TIMEOUT,
            self._finish_vision_probe,
            args=(key, probe_id, generation, None, True),
        )
        timer.daemon = True
        timer.start()

    def _vision_probe_worker(self, key, probe_id, generation, provider, model) -> None:
        from .providers import probe_model

        meta = probe_model(provider, model)
        self._finish_vision_probe(key, probe_id, generation, meta, False)

    def _finish_vision_probe(
        self, key, probe_id, generation, meta, timed_out
    ) -> None:
        with self._vision_lock:
            if generation != self._vision_generation:
                return
            if self._vision_inflight != key or probe_id != self._vision_probe_seq:
                return
            self._vision_inflight = None
            if not isinstance(meta, dict):
                self._vision_unknown.add(key)
                return
            vision = meta.get("vision")
            if isinstance(vision, bool):
                self._vision_flags[key] = vision
                self._vision_unknown.discard(key)
            else:
                # The provider did not say; keep the name heuristic.
                self._vision_unknown.add(key)
            self._model_meta[key] = {
                "params": meta.get("params") or "",
                "thinking": meta.get("thinking"),
                "capabilities": meta.get("capabilities") or [],
            }

    def reload_provider(self) -> None:
        """Re-read provider config (called after settings change)."""
        self._cfg = ConfigManager.load()
        self._load_provider_state()

    def reload_sampling(self) -> None:
        """Re-read sampling settings after the user edits them.

        The values captured in __init__ go stale the moment Settings writes a
        new sampling block, so anything that saves settings must call this.
        """
        self._cfg = ConfigManager.load()
        # Response length now has a prompt clause as well as a budget. Picking it
        # saves config and calls /chat/reload_settings, which lands here.
        self.turn_verbosity = self._cfg.get("token_budget", {}).get(
            "verbosity", "normal"
        )
        samp = self._cfg.get("sampling", {})

        self.temperature = samp.get("temperature", self.temperature)
        self.top_k = samp.get("top_k", self.top_k)
        self.top_p = samp.get("top_p", self.top_p)
        self.repetition_penalty = samp.get("repetition_penalty", self.repetition_penalty)
        self.max_new_tokens = samp.get("max_new_tokens", self.max_new_tokens)

        # Settings writes the base prompt to disk; without this the edit only took
        # effect after a restart.
        from .token_budget import strip_legacy_mode_clause

        self.system_prompt = strip_legacy_mode_clause(
            str(self._cfg.get("system_prompt", self.system_prompt) or "")
        )

        defaults = ConfigManager._DEFAULTS.get("sampling", {})
        self._sampling_customized = any(
            float(samp.get(k, defaults.get(k))) != float(defaults.get(k))
            for k in ("temperature", "top_k", "top_p", "repetition_penalty")
        )

        print(
            f"[ChatManager] Sampling reloaded: temp={self.temperature} "
            f"top_k={self.top_k} top_p={self.top_p} max={self.max_new_tokens} "
            f"custom={self._sampling_customized}",
            flush=True,
        )

    def apply_profile(
        self,
        model_name: str,
        mode_name: str,
        thinking_effort: str = "",
        speed: str = "fast",
    ) -> None:
        """
        Apply a model variant + mode profile, with the Thinking effort when relevant.

        Changes the system prompt and stores the profile so that
        _generate_worker can use its sampling overrides and budget multiplier.
        """
        from .token_budget import get_model_profile, normalize_thinking_effort

        effort = normalize_thinking_effort(thinking_effort or "medium")
        profile = get_model_profile(model_name, mode_name, effort, speed)

        self._active_model   = model_name
        self._active_mode    = mode_name
        self._active_thinking_effort = effort
        self._active_profile = profile
        # Only the mode half comes from the profile. Overwriting system_prompt here
        # is what silently discarded anything the user typed in Settings.
        from .token_budget import native_thinking_clause, split_profile_prompt

        base, clause = split_profile_prompt(profile.system_prompt)
        self.profile_base = base
        # A provider model with its own reasoning channel gets the same effort
        # without the `<think>` instruction, which it would print verbatim.
        if self._provider_slug != "local" and mode_name == "Thinking":
            self.mode_prompt = native_thinking_clause(effort)
        else:
            self.mode_prompt = clause

        print(f"[ChatManager] Profile applied: {profile.label}", flush=True)

    # ── Model loading ──────────────────────────────────────────────────

    def load_model(
        self,
        checkpoint_path: str,
        device:          str = None,
        on_progress:     Callable[[str], None] = None,
    ) -> None:
        """
        Load the model from a checkpoint file.

        Runs synchronously (blocking). Call from a background thread in the
        UI to avoid freezing while the model loads.

        The new backend is built and loaded into a local variable, then swapped
        in under ``_backend_lock``. Until that swap the previously loaded model
        stays fully usable; if the load fails it is left untouched. Loading and
        generation are mutually exclusive so a backend can never be freed while
        a generation thread is still inside it.

        Parameters
        ----------
        checkpoint_path : path to the .pt checkpoint
        device          : "cuda" or "cpu"; auto-detected if None
        on_progress     : optional callback(msg: str) for status updates
        """
        def _report(msg: str) -> None:
            if on_progress:
                on_progress(msg)

        with self._backend_lock:
            if self._is_generating:
                raise RuntimeError(
                    "A response is still being generated. Stop it before "
                    "loading another model."
                )
            if self._load_in_progress:
                raise RuntimeError("A model load is already in progress.")
            self._load_in_progress = True

        backend = None
        try:
            _report("Checking checkpoint…")
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(
                    f"Checkpoint not found: '{checkpoint_path}'\n"
                    "Train the model first or update the path in Settings."
                )

            _report("Resolving device…")
            # Auto-detect GPU if no device specified
            if device is None:
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"

            _report("Importing inference backend…")
            from .model_backend import NativeBackend, GGUFBackend, SafeTensorsBackend

            _report("Preparing backend…")
            ext = os.path.splitext(checkpoint_path)[1].lower()
            if ext == ".gguf":
                backend = GGUFBackend()
                kwargs = {}
                if hasattr(self, "_cfg"):
                    kwargs["chat_format"] = self._cfg.get("advanced", {}).get("gguf_chat_format", "auto")
            elif ext == ".safetensors":
                backend = SafeTensorsBackend()
                kwargs = {}
            else:
                backend = NativeBackend()
                kwargs = {}

            _report(f"Loading {os.path.basename(checkpoint_path)}…")
            # load() runs synchronously and may take a while
            backend.load(checkpoint_path, device, _report, **kwargs)
        except BaseException:
            # A half-loaded backend can own gigabytes of native memory and a
            # llama.cpp context. Release it before the error reaches the UI.
            if backend is not None:
                try:
                    backend.close()
                except Exception:
                    pass
            raise
        else:
            with self._backend_lock:
                previous = self._backend
                self._backend = backend
                self._device = device
                self._checkpoint_path = checkpoint_path
            try:
                from . import checkpoint_history

                checkpoint_history.record(checkpoint_path)
            except Exception:
                pass  # history is a convenience; a load must never fail for it
            if previous is not None and previous is not backend:
                # Release after the swap: a failure here cannot lose the new
                # model, and the old one is no longer reachable by generation.
                _report("Releasing previous model…")
                try:
                    previous.close()
                except Exception:
                    pass
            _report("Model ready.")
        finally:
            with self._backend_lock:
                self._load_in_progress = False

    def unload_model(self) -> None:
        """Release the local model and its native memory.

        Refused while a response is generating: the generation thread holds a
        reference to the backend and would otherwise use freed weights.
        """
        with self._backend_lock:
            if self._is_generating:
                raise RuntimeError(
                    "A response is still being generated. Stop it before "
                    "unloading the model."
                )
            previous = self._backend
            self._backend = None
            self._checkpoint_path = ""
        if previous is not None:
            try:
                previous.close()
            except Exception:
                pass

    def count_tokens(self, text: str) -> int:
        """
        Real token count when a model is loaded, 4-chars/token otherwise.

        The estimate is only a fallback: it ignores the system prompt, markdown
        overhead and attachments, which is why the context meter used to read low.
        """
        if not text:
            return 0
        backend = self._current_backend()
        if backend is not None and backend.is_ready:
            try:
                return int(backend.count_tokens(text))
            except Exception:
                pass
        return max(1, len(text) // 4)

    def _current_backend(self):
        """The backend reference generation should use, read atomically."""
        with self._backend_lock:
            return self._backend

    @property
    def exact_counts(self) -> bool:
        backend = self._current_backend()
        return backend is not None and backend.is_ready

    @property
    def is_ready(self) -> bool:
        # Ready if local model loaded OR an API provider is configured
        if self._provider_slug != "local" and self._api_provider is not None:
            return True
        backend = self._current_backend()
        return backend is not None and backend.is_ready

    @property
    def is_generating(self) -> bool:
        return self._is_generating

    @property
    def is_stopping(self) -> bool:
        """True between a stop request and the worker's cleanup."""
        return self._stop_requested

    @property
    def active_provider_slug(self) -> str:
        return self._provider_slug

    @property
    def active_api_model(self) -> str:
        return self._api_model

    @property
    def effective_ctx_len(self) -> int:
        """
        Context window for whatever is actually answering.

        A local checkpoint reports its own `ctx_len`. Provider models carry no
        metadata, so their window comes from the per-provider limit table and
        the user's overrides in `api_router.provider_limits` — one shared
        number for every provider made a 128k model look like 2k.
        """
        from . import provider_limits

        if self._provider_slug == "local":
            info = self.model_info or {}
            return provider_limits.resolve("local", int(info.get("ctx_len") or 0) or None)
        overrides = (self._cfg.get("api_router") or {}).get(provider_limits.KEY)
        # The model name matters: a provider's models do not share one window.
        return provider_limits.resolve(
            self._provider_slug, None, overrides, model=self._api_model
        )

    @property
    def checkpoint_path(self) -> str:
        """Path of the checkpoint currently loaded, or "" if none."""
        return getattr(self, "_checkpoint_path", "") or ""

    @property
    def model_info(self) -> dict:
        if self._provider_slug != "local" and self._api_provider is not None:
            from .providers import resolve_vision_state

            key = (self._provider_slug, self._api_model)
            with self._vision_lock:
                cached = self._vision_flags.get(key)
                probing = self._vision_inflight == key
                meta = dict(self._model_meta.get(key) or {})
            vision, vision_state = resolve_vision_state(
                self._provider_slug, self._api_model, cached, probing
            )
            info = {
                "provider": getattr(self._api_provider, "label", self._provider_slug),
                "vision": vision,
                "vision_state": vision_state,
            }
            # Only claim what the provider actually reported: a model with no
            # `thinking` capability must not grow an effort control, and an
            # unknown parameter count must leave the status bar's default line.
            if meta.get("thinking") is not None:
                info["thinking"] = bool(meta["thinking"])
            if meta.get("params"):
                info["params"] = meta["params"]
            if meta.get("capabilities"):
                info["capabilities"] = list(meta["capabilities"])
            return info
        backend = self._current_backend()
        if backend is None or not backend.is_ready:
            return {}
        info = dict(backend.model_info)
        # Local Dizel backends are text-only; a multimodal backend must opt in
        # explicitly once it can actually accept image input.
        info.setdefault("vision", False)
        info.setdefault("vision_state", "unsupported")
        return info

    # ── Conversation management ────────────────────────────────────────

    def new_session(self) -> None:
        """Clear history and start fresh."""
        self.history.clear()
        self.session_id = None

    def clear_history(self) -> None:
        self.history.clear()

    def compact_context(self) -> str:
        """Compact conversation history into a short extractive summary.

        Keeps the last 4 messages; older messages are replaced by a system
        note containing a one-line summary. Returns the summary string.
        """
        from .context_trimmer import summarize_old_context
        if not self.history:
            return ""
        summary = summarize_old_context(self.history, max_messages=4)
        kept = self.history[-4:]
        note_content = f"[Compaction: {summary}]" if summary else "[Earlier conversation was compacted.]"
        self.history = [{"role": "system", "content": note_content}] + kept
        return summary or ""

    def get_history(self) -> List[Dict]:
        return list(self.history)

    def load_history(self, messages: List[Dict]) -> None:
        self.history = list(messages)

    def system_content(self) -> str:
        """Base prompt, then the active mode clause, then project rules and memory.

        The two prompt halves are kept apart so the mode clause can change without
        touching what the user wrote.
        """
        base = str(self.system_prompt or "").strip()
        if not base:
            base = str(getattr(self, "profile_base", "") or "").strip()
        from .token_budget import verbosity_clause

        blocks = [
            base,
            str(getattr(self, "mode_prompt", "") or "").strip(),
            verbosity_clause(getattr(self, "turn_verbosity", "normal")),
            str(self.project_context or "").strip(),
        ]
        return "\n\n".join(block for block in blocks if block)

    def refresh_project_context(self) -> None:
        """Re-read DIZEL.md/AGENTS.md and project memory for the next turn."""
        try:
            from . import project_context

            self.project_context = project_context.system_blocks(project_context.load())
        except Exception:
            self.project_context = ""

    def _record_user_turn(
        self,
        user_text: str,
        attachments: Optional[List[str]] = None,
        images: Optional[List[str]] = None,
        display: Optional[Dict] = None,
    ) -> None:
        """Append one user turn.

        `display` is view metadata for the clients (skill chips) and is never
        forwarded to a provider: `_api_messages` copies role/content/images only.
        """
        entry: Dict = {
            "role": "user",
            "content": user_text,
            # Wall clock for the transcript. A restored session has no live
            # timers, so "Worked for 7s" is rebuilt from these stamps.
            "at": int(time.time() * 1000),
        }
        if attachments:
            entry["attachments"] = attachments
        if images:
            entry["images"] = images
        if display:
            entry["display"] = display
        self.history.append(entry)

    def _api_messages(self) -> List[Dict]:
        messages = []
        system = self.system_content()
        if system:
            messages.append({"role": "system", "content": system})
        for msg in self.history:
            item = {
                "role": msg["role"],
                "content": msg.get("content", ""),
            }
            if msg.get("images"):
                item["images"] = msg["images"]
            messages.append(item)
        return messages

    # ── Message sending ────────────────────────────────────────────────

    def regenerate_last(
        self,
        on_token:    Callable[[str], None],
        on_done:     Callable[[str], None],
        on_error:    Callable[[str], None],
        verbosity:   Optional[str] = None,
    ) -> None:
        """Regenerate the last prompt by popping the assistant message."""
        if not self.history:
            on_error("History is empty.")
            return

        # Pop any trailing assistant messages
        while self.history and self.history[-1].get("role") == "assistant":
            self.history.pop()

        if not self.history or self.history[-1].get("role") != "user":
            on_error("Last message is not from the user.")
            return

        last_user_msg = self.history.pop()
        user_text = last_user_msg.get("content", "")
        attachments = last_user_msg.get("attachments", [])

        self.send_message(user_text, attachments, on_token, on_done, on_error, verbosity)

    def send_message(
        self,
        user_text:   str,
        attachments: List[str],
        on_token:    Callable[[str], None],
        on_done:     Callable[[str], None],
        on_error:    Callable[[str], None],
        verbosity:   Optional[str] = None,
        on_thinking: Optional[Callable[[str], None]] = None,
        continuation: bool = False,
        display: Optional[Dict] = None,
        eval_overrides: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Send a user message and generate a response asynchronously.

        Routes to API provider or local torch inference based on active provider.
        Callbacks are called from the background thread.

        ``eval_overrides`` is the evaluation-only protocol: when present the
        generation uses that system prompt/sampling/max_tokens, sees only the
        current turn, and leaves the transcript untouched. Ordinary chat never
        passes it.
        """
        self.refresh_project_context()

        # --- Native Tools Interception ---
        if user_text.startswith("/sh "):
            cmd = user_text[4:].strip()
            import subprocess
            try:
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
                output = result.stdout
                if result.stderr:
                    output += "\n[stderr]\n" + result.stderr
                if not output.strip():
                    output = "[Command executed successfully with no output]"
            except Exception as e:
                output = str(e)
            user_text = f"User ran shell command: `{cmd}`\nOutput:\n```\n{output}\n```\nAnalyze the output or acknowledge it."
            
        elif user_text.startswith("/read "):
            filepath = user_text[6:].strip()
            import os
            if os.path.exists(filepath):
                try:
                    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read(8000)
                    user_text = f"User requested to read file: `{filepath}`\nContents:\n```\n{content}\n```\nAnalyze the file contents."
                except Exception as e:
                    user_text = f"User requested to read file: `{filepath}`, but an error occurred: {e}"
            else:
                user_text = f"User requested to read file: `{filepath}`, but it was not found."
                
        elif user_text.startswith("/py "):
            code = user_text[4:].strip()
            import subprocess
            try:
                result = subprocess.run(["python", "-c", code], capture_output=True, text=True, timeout=10)
                output = result.stdout
                if result.stderr:
                    output += "\n[stderr]\n" + result.stderr
                if not output.strip():
                    output = "[Python script executed successfully with no output]"
            except Exception as e:
                output = str(e)
            user_text = f"User ran python code:\n```python\n{code}\n```\nOutput:\n```\n{output}\n```\nAnalyze the result."
            
        elif user_text.startswith("/fetch "):
            url = user_text[7:].strip()
            import urllib.request
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req, timeout=10) as response:
                    html = response.read().decode('utf-8', errors='ignore')
                # Simple strip of HTML tags for text context
                import re
                text_content = re.sub('<[^<]+>', ' ', html)
                text_content = " ".join(text_content.split())
                user_text = f"User requested to fetch URL: `{url}`\nExtracted Text (truncated):\n```\n{text_content[:8000]}\n```\nAnalyze the content."
            except Exception as e:
                user_text = f"User requested to fetch URL: `{url}`, but an error occurred: {e}"
        # ---------------------------------

        if not self.is_ready:
            on_error("Model not loaded. Configure a provider or checkpoint in Settings.")
            return

        # Claim the generation slot before the thread starts. load_model()
        # checks the same flags under the same lock, so a backend can never be
        # freed while a generation thread is still inside it.
        with self._backend_lock:
            if self._load_in_progress:
                on_error("A model is loading. Try again when it finishes.")
                return
            if self._is_generating:
                on_error("Already generating. Please wait.")
                return

            backend = None
            # Route: API provider or local inference
            if self._provider_slug != "local" and self._api_provider is not None:
                thread = threading.Thread(
                    target=self._generate_via_api,
                    args=(
                        user_text,
                        attachments,
                        on_token,
                        on_done,
                        on_error,
                        on_thinking,
                        continuation,
                        display,
                    ),
                    daemon=True,
                )
            elif self._backend is not None and self._backend.is_ready:
                backend = self._backend
                thread = threading.Thread(
                    target=self._generate_worker,
                    args=(
                        user_text,
                        attachments,
                        on_token,
                        on_done,
                        on_error,
                        verbosity,
                        backend,
                        continuation,
                        display,
                        eval_overrides,
                    ),
                    daemon=True,
                )
            else:
                on_error("No local model loaded. Load a checkpoint in Settings first.")
                return
            # Claiming a fresh slot clears any stop left over from the previous
            # turn. Workers must not reset this themselves: a stop pressed right
            # after send would be erased when the thread finally starts.
            self._is_generating = True
            self._stop_requested = False

        try:
            thread.start()
        except Exception:
            with self._backend_lock:
                self._is_generating = False
            raise

    def stop_generation(self) -> None:
        """Request early stop of the current generation."""
        self._stop_requested = True
        backend = self._current_backend()
        if backend:
            backend.stop()

        # API providers stream over HTTP: closing the response is what actually
        # unblocks iter_lines(). Without this the worker keeps waiting for the
        # provider's next chunk, the generation slot stays claimed, and the next
        # prompt is refused as "already being generated".
        provider = self._api_provider
        if self._provider_slug != "local" and provider is not None:
            try:
                provider.cancel()
            except Exception:
                pass
            # Let the worker run its cleanup before the stop call returns, so a
            # prompt sent immediately afterwards is accepted.
            import time

            deadline = time.monotonic() + 1.0
            while self._is_generating and time.monotonic() < deadline:
                time.sleep(0.02)

    # ── API provider generation ────────────────────────────────────────

    def _commit_reply(
        self,
        text: str,
        continuation: bool,
        thinking: str = "",
        thinking_ms: int = 0,
    ) -> None:
        """Record an assistant reply.

        A continuation is not a new turn: the model kept writing the same answer,
        so the text is appended to the message that was already there. That keeps
        the saved transcript matching what the client shows, and stops a reload
        from revealing the synthetic prompt.
        """
        if continuation and self.history and self.history[-1].get("role") == "assistant":
            previous = self.history[-1].get("content", "")
            entry = self.history[-1]
            entry["content"] = f"{previous.rstrip()}\n\n{text.strip()}"
            entry["at"] = int(time.time() * 1000)
        else:
            entry = {
                "role": "assistant",
                "content": text,
                "at": int(time.time() * 1000),
            }
            self.history.append(entry)
        # View metadata, like `display` on a user turn: `_api_messages` copies
        # role/content/images only, so the model never sees it again.
        if thinking:
            entry["thinking"] = thinking
            if thinking_ms:
                entry["thinking_ms"] = thinking_ms

    def _open_provider_stream(self, messages, kwargs, budget):
        """Start the provider stream, shrinking the budget if it is rejected.

        A model whose output ceiling is smaller than its window implies
        (gpt-4-turbo, claude-3-opus) answers 400 for a `max_tokens` it cannot
        honour. Halving once or twice is cheaper and more durable than a table
        of every model's limit.
        """
        from .providers import ProviderError

        attempt_budget = budget
        for attempt in range(3):
            stream = self._api_provider.stream_events(
                messages=messages,
                model=self._api_model,
                key=self._api_key,
                temperature=self.temperature,
                max_tokens=attempt_budget,
                **kwargs,
            )
            try:
                first = next(stream)
            except StopIteration:
                return iter(())
            except ProviderError as exc:
                if (
                    attempt < 2
                    and attempt_budget > 1024
                    and _mentions_output_limit(str(exc))
                ):
                    attempt_budget = max(1024, attempt_budget // 2)
                    print(
                        f"[budget] provider rejected {budget} output tokens; "
                        f"retrying at {attempt_budget}",
                        flush=True,
                    )
                    continue
                raise
            return itertools.chain([first], stream)
        return iter(())

    def _api_output_budget(self, messages: List[Dict[str, Any]]) -> int:
        """Reply budget for a provider call, sized to that model.

        `sampling.max_new_tokens` used to be the only source and its default was
        written for Dizel's 2k window, so every provider model stopped at the
        same number mid-reply. 0 now means "size it to the model"; a positive
        value is an explicit ceiling, still bounded by what the model can emit.
        """
        from .token_budget import adaptive_output_budget

        prompt_chars = 0
        for message in messages:
            content = message.get("content")
            if isinstance(content, str):
                prompt_chars += len(content)
        auto = adaptive_output_budget(
            int(self.effective_ctx_len or 0),
            self._provider_slug,
            max(0, prompt_chars // 4),
        )
        user = int(getattr(self, "max_new_tokens", 0) or 0)
        return max(64, min(user, auto) if user > 0 else auto)

    def _generate_via_api(
        self,
        user_text: str,
        attachments: List[str],
        on_token:  Callable[[str], None],
        on_done:   Callable[[str], None],
        on_error:  Callable[[str], None],
        on_thinking: Optional[Callable[[str], None]] = None,
        continuation: bool = False,
        display: Optional[Dict] = None,
    ) -> None:
        """Background thread: stream from an external API provider."""
        full_response: List[str] = []
        # Kept for the saved transcript, never for the provider: a reopened chat
        # should show the same thought blocks it showed live.
        thinking_parts: List[str] = []
        thinking_started = 0.0
        thinking_ms = 0
        stopped = False

        def finish_stopped() -> None:
            # A stop is user intent, not a failure: keep whatever was already
            # on screen and end the turn instead of reporting an API error.
            partial = "".join(full_response)
            if partial:
                self._commit_reply(partial, continuation)
            with self._backend_lock:
                self._is_generating = False
            on_done(partial)

        try:
            if self._stop_requested:
                finish_stopped()
                return
            images = [
                value
                for value in attachments
                if isinstance(value, str) and value.startswith("data:image/")
            ]
            # Record user message. Images ride with the turn so follow-ups in
            # the same conversation still give a vision model its context.
            if not continuation:
                self._record_user_turn(user_text, images=images, display=display)

            # Build messages for the API (OpenAI format)
            messages = self._api_messages()

            # Get provider-specific kwargs
            kwargs = {}
            api_cfg = self._cfg.get("api_router", {})
            if self._provider_slug == "ollama":
                kwargs["ollama_url"] = api_cfg.get("ollama_url", "http://localhost:11434")
                # Absent means "let the model decide": a reasoning model thinks
                # and the Thought UI shows it. Set ollama_think false to force
                # it off (useful when a small token budget starves the answer).
                think = api_cfg.get("ollama_think")
                if getattr(self, "_retry_no_think", False):
                    think = False
                    self._retry_no_think = False
                if think is not None:
                    kwargs["think"] = bool(think)
            elif self._provider_slug == "azure":
                kwargs["azure_resource"] = api_cfg.get("azure_resource", "")
                kwargs["azure_deployment"] = api_cfg.get("azure_deployment", "")

            token_count = 0
            max_tokens = self._api_output_budget(messages)
            print(
                f"[budget] provider={self._provider_slug} model={self._api_model} "
                f"window={self.effective_ctx_len} max_tokens={max_tokens}",
                flush=True,
            )
            # Only strip when the tool protocol is actually in play; a chat
            # about HTML should keep its literal `<tool>` examples.
            from . import tools as _tool_registry

            display = _ToolTextFilter() if _tool_registry.is_enabled() else None
            for kind, piece in self._open_provider_stream(messages, kwargs, max_tokens):
                if self._stop_requested:
                    stopped = True
                    break
                if kind == "thinking":
                    # Reasoning stays out of the reply text; it is stored beside
                    # it so a reopened session can rebuild the Thought block.
                    if not thinking_started:
                        thinking_started = time.monotonic()
                    thinking_parts.append(piece)
                    if on_thinking is not None:
                        on_thinking(piece)
                    continue
                if thinking_started and not thinking_ms:
                    thinking_ms = max(1, int((time.monotonic() - thinking_started) * 1000))
                full_response.append(piece)
                # The transcript gets prose only; the raw text still feeds the
                # tool parser through full_response.
                visible = display.feed(piece) if display else piece
                if visible:
                    on_token(visible)
                token_count += 1

            if display:
                tail = display.flush()
                if tail:
                    on_token(tail)
            if stopped:
                finish_stopped()
                return
            response_text = "".join(full_response)
            print(f"[ChatManager] API stream done: {token_count} tokens, total_len={len(response_text)}", flush=True)
            if token_count > 0 and len(response_text) < 500:
                print(f"[ChatManager]  full response={response_text!r}", flush=True)
            self._commit_reply(
                response_text,
                continuation,
                thinking="".join(thinking_parts),
                thinking_ms=thinking_ms,
            )
            # Release the generation slot before the callback. A tool round
            # chains its follow-up send from inside on_done, and the guard
            # would otherwise answer "Already generating" instead of continuing.
            with self._backend_lock:
                self._is_generating = False
            on_done(response_text)

        except (ConnectionError, RuntimeError, ImportError) as e:
            if self._stop_requested:
                finish_stopped()
            else:
                with self._backend_lock:
                    self._is_generating = False
                on_error(str(e))
        except Exception as e:
            if self._stop_requested:
                finish_stopped()
            else:
                with self._backend_lock:
                    self._is_generating = False
                on_error(f"API error: {e}")
        finally:
            with self._backend_lock:
                self._is_generating  = False
                self._stop_requested = False

    # ── Internal generation ────────────────────────────────────────────

    def _generate_worker(
        self,
        user_text:   str,
        attachments: List[str],
        on_token:    Callable[[str], None],
        on_done:     Callable[[str], None],
        on_error:    Callable[[str], None],
        verbosity:   Optional[str] = None,
        backend=None,
        continuation: bool = False,
        display: Optional[Dict] = None,
        eval_overrides: Optional[Dict] = None,
    ) -> None:
        """Background thread: runs generation and fires callbacks."""
        import time

        # The caller claimed the generation slot and handed over the exact
        # backend to use. Holding that reference keeps the weights alive even
        # if a future lifecycle change swaps the manager's backend.
        backend = backend or self._current_backend()
        if backend is None:
            on_error("No local model loaded. Load a checkpoint in Settings first.")
            with self._backend_lock:
                self._is_generating = False
            return

        self._is_generating = True

        try:
            from .token_budget import (
                classify_task, allocate_token_budget, get_task_sampling,
                log_budget_decision, TaskType, SamplingOverrides,
            )
            from .context_trimmer import trim_context_if_needed, estimate_history_tokens

            ctx = backend.context_length

            # An evaluation runs a fixed protocol: a neutral system prompt,
            # pinned sampling, no user history, and no writes to the chat
            # transcript. That keeps scorecards comparable across checkpoints
            # and app settings instead of scoring the active profile.
            evaluation = eval_overrides is not None
            system_text = (
                str(eval_overrides.get("system_prompt") or "")
                if evaluation
                else self.system_content()
            )

            # ── Step 1: Classify the task ────────────────────────────────
            has_tools = bool(attachments)
            task_type = classify_task(user_text, has_tools_active=has_tools)

            # ── Step 2: Add user turn to history ─────────────────────────
            if not continuation and not evaluation:
                self._record_user_turn(
                    user_text, attachments=attachments, display=display
                )
            print(f"[ChatManager] Generating response for: {user_text[:60]}...", flush=True)

            # ── Step 3: Smart context trimming ───────────────────────────
            budget_cfg = self._cfg.get("token_budget", {})
            # GUI context limit for local Dizel/Mila: 10k, but never
            # exceed the backend's real window (ctx from GGUF metadata).
            max_ctx_tokens = budget_cfg.get("max_context_tokens", 10000)
            if ctx and ctx > 0:
                max_ctx_tokens = min(int(max_ctx_tokens), max(int(ctx) - 100, 1))
            if evaluation:
                # Each case is a fresh turn: no transcript to trim or leak.
                trimmed_history = [{"role": "user", "content": user_text}]
                n_trimmed = 0
            else:
                trimmed_history, n_trimmed = trim_context_if_needed(
                    self.history, max_ctx_tokens,
                )
            # The drop is silent by nature — nothing in the reply says the model
            # never saw those turns. Publish the count so the UI can say it.
            self.last_trimmed = int(n_trimmed)

            # ── Step 4: Estimate token counts ────────────────────────────
            ctx_text = system_text + "".join([m["content"] for m in trimmed_history])
            context_tokens = backend.count_tokens(ctx_text)
            input_token_count = backend.count_tokens(user_text)
            
            print(f"[ChatManager] Context approx tokens: {context_tokens} (trimmed {n_trimmed} msgs)", flush=True)

            # ── Step 5: Allocate dynamic token budget ────────────────────
            # Try to get verbosity from the argument, fallback to config
            if verbosity is None:
                verbosity = budget_cfg.get("verbosity", "normal")
            
            hard_limit = budget_cfg.get("hard_output_limit", 0)
            custom_budgets = {
                "chat":       budget_cfg.get("chat_budget", 150),
                "coding":     budget_cfg.get("coding_budget", 350),
                "complex":    budget_cfg.get("complex_budget", 500),
                "factual":    budget_cfg.get("factual_budget", 100),
                "tool_based": budget_cfg.get("tool_budget", 300),
            }

            effective_max = allocate_token_budget(
                task_type=task_type,
                input_token_count=input_token_count,
                context_tokens=context_tokens,
                model_ctx_length=ctx,
                verbosity=verbosity,
                custom_budgets=custom_budgets,
                hard_output_limit=hard_limit,
            )

            # Apply model profile budget multiplier (Pro/Planning = more tokens)
            if self._active_profile:
                effective_max = int(effective_max * self._active_profile.budget_multiplier)
                # Leave 10% of remaining context as breathing room
                effective_max = max(30, min(effective_max, int((ctx - context_tokens) * 0.9)))

            self.last_budget = int(effective_max)
            self.last_task = getattr(task_type, "value", str(task_type))

            # ── Step 5b: Honor the user's explicit max-new-tokens setting ──
            # settings.json / Settings dialog stores sampling.max_new_tokens
            # into ChatManager.max_new_tokens. The dynamic task budget above
            # silently capped output at ~70-105 tokens (e.g. FACTUAL 100 ×
            # Fast profile 0.7) regardless of what the user configured, which
            # made the GUI appear to ignore Settings. The user's explicit
            # setting is authoritative for output length: it is scaled by the
            # active profile multiplier and bounded only by the remaining
            # context window (10% breathing room).
            user_max = int(getattr(self, "max_new_tokens", 0) or 0)
            ctx_safe = int((ctx - context_tokens) * 0.9)
            if user_max > 0:
                mult = self._active_profile.budget_multiplier if self._active_profile else 1.0
                effective_max = min(int(user_max * mult), ctx_safe)
            else:
                effective_max = min(effective_max, ctx_safe)
            effective_max = max(30, effective_max)
            if evaluation:
                # The fixed protocol pins the output ceiling; the provider
                # path uses the same 256 tokens.
                effective_max = max(1, int(eval_overrides.get("max_tokens") or 256))
                self.last_budget = int(effective_max)
            print(f"[budget] user_max={user_max} -> effective_max={effective_max}", flush=True)

            # ── Step 6: Apply sampling overrides ─────────────────────────
            # The user's manual Settings values are authoritative once they
            # have customized them. Otherwise (flag False), profile sampling
            # takes priority and task sampling is the fallback.
            # Captured unconditionally: the evaluation branch never edits
            # these, and the finally block restores them either way.
            saved_temp   = self.temperature
            saved_top_k  = self.top_k
            saved_top_p  = self.top_p
            saved_rep    = self.repetition_penalty
            if evaluation:
                override = dict(eval_overrides.get("sampling") or {})
                sampling_params = {
                    "temperature": float(override.get("temperature", 0.2)),
                    "top_k": int(override.get("top_k", 0)),
                    "top_p": float(override.get("top_p", 1.0)),
                    "repetition_penalty": float(
                        override.get("repetition_penalty", 1.0)
                    ),
                }
                print(f"[eval] fixed sampling {sampling_params}", flush=True)
            else:
                if self._sampling_customized:
                    sampling = SamplingOverrides(
                        temperature=self.temperature,
                        top_k=self.top_k,
                        top_p=self.top_p,
                        repetition_penalty=self.repetition_penalty,
                    )
                else:
                    if self._active_profile:
                        sampling = self._active_profile.sampling
                    else:
                        sampling = get_task_sampling(task_type)

                self.temperature        = sampling.temperature
                self.top_k              = sampling.top_k
                self.top_p              = sampling.top_p
                self.repetition_penalty = sampling.repetition_penalty

                print(f"[sampling] user_customized={self._sampling_customized} temp={self.temperature} top_k={self.top_k} top_p={self.top_p} rep={self.repetition_penalty}", flush=True)

                # ── Step 7: Log the decision ─────────────────────────────
                profile_label = self._active_profile.label if self._active_profile else "default"
                log_budget_decision(
                    task_type=task_type,
                    budget=effective_max,
                    context_tokens=context_tokens,
                    model_ctx_length=ctx,
                    verbosity=verbosity,
                    trimmed_msgs=n_trimmed,
                    sampling=sampling,
                )
                print(f"[budget] profile={profile_label}", flush=True)

                sampling_params = {
                    "temperature": self.temperature,
                    "top_k": self.top_k,
                    "top_p": self.top_p,
                    "repetition_penalty": self.repetition_penalty,
                }

            # ── Step 8: Delegate to ModelBackend ─────────────────────────
            full_response = backend.generate(
                messages=trimmed_history,
                system_prompt=system_text,
                sampling_params=sampling_params,
                max_tokens=effective_max,
                on_token=on_token
            )

            if full_response:
                print(f"[ChatManager] Response: {full_response[:100]}...", flush=True)
            else:
                print("[ChatManager] Response was EMPTY", flush=True)

            # Handle empty responses (model hit end token immediately). An
            # evaluation keeps the empty string so the stored case shows what
            # the model actually produced instead of a canned explanation.
            if not full_response and not evaluation:
                full_response = "(The model produced an empty response. Try rephrasing your question or adjusting sampling settings.)"

            # Append assistant turn to history
            if not evaluation:
                self._commit_reply(full_response, continuation)

            on_done(full_response)

        except Exception as exc:
            import traceback
            traceback.print_exc()
            on_error(f"Generation error: {exc}")
        finally:
            # Restore original sampling params (undo task-specific overrides)
            try:
                self.temperature        = saved_temp
                self.top_k              = saved_top_k
                self.top_p              = saved_top_p
                self.repetition_penalty = saved_rep
            except NameError:
                pass  # saved_* vars not yet assigned if error happened early
            with self._backend_lock:
                self._is_generating  = False
                self._stop_requested = False
            print("[ChatManager] Generation finished, _is_generating = False", flush=True)

    # ── Tool-augmented generation ──────────────────────────────────────

    def send_with_tools(
        self,
        user_text:   str,
        attachments: List[str],
        on_token:    Callable[[str], None],
        on_done:     Callable[[str], None],
        on_error:    Callable[[str], None],
        verbosity:   Optional[str] = None,
        max_rounds:  int = 3,
        on_tool:     Optional[Callable[[dict, str], None]] = None,
        on_tool_start: Optional[Callable[[dict], None]] = None,
        approve_tool: Optional[Callable[[object], bool]] = None,
        on_thinking: Optional[Callable[[str], None]] = None,
        continuation: bool = False,
        display: Optional[Dict] = None,
        tool_context: Optional[Dict] = None,
        delegate: Optional[Callable[[Dict], str]] = None,
        allow_command: bool = False,
        system_addendum: Optional[str] = None,
    ) -> None:
        """Answer a prompt, running any tools the model asks for on the way.

        `send_message` is threaded, so this chains on the callback instead of
        looping inline: done -> parse -> run -> send again -> done.

        Bounded by `max_rounds` so a model that keeps asking for tools cannot spin
        forever, and the system prompt is restored on every exit path.
        """
        from . import tools as tool_registry

        # Opt-in: the prompt block costs tokens on every request, which is real
        # money at a 2,048-token window.
        if not tool_registry.is_enabled():
            self.send_message(
                user_text,
                attachments,
                on_token,
                on_done,
                on_error,
                verbosity,
                on_thinking,
                continuation,
                display,
            )
            return

        execute = tool_registry.execute
        parse_calls = tool_registry.parse_calls

        original = getattr(self, "_base_system_prompt", self.system_prompt) or self.system_prompt
        self._base_system_prompt = original
        # An Agent run needs one or two sentences of context, not a second
        # scripted brief. Keep it out of the transcript, and restore the base
        # prompt on every exit path just like the tool block itself.
        addendum = (system_addendum or "").strip()
        composed = (original or "").strip()
        if addendum:
            composed = (composed + "\n\n" + addendum).strip()
        self.system_prompt = (
            composed
            + "\n\n"
            + tool_registry.prompt_block(
                allow_writes=approve_tool is not None,
                allow_delegate=delegate is not None,
                allow_command=allow_command,
            )
        )
        state = {
            "round": 0,
            "done": False,
            "plan_approved": False,
            "retry_used": False,
            "pending": None,
        }

        def restore() -> None:
            self.system_prompt = original

        def fail(message: str) -> None:
            if state["done"]:
                return
            # A small reasoning model can spend a whole round on thinking after
            # a tool returned an error, emitting no answer and no tool call.
            # That used to abort the task right where it needed to recover.
            # One retry without the reasoning channel is usually enough.
            if (
                not state["retry_used"]
                and self._provider_slug == "ollama"
                and "spent the whole reply on reasoning" in str(message)
                and state["pending"] is not None
            ):
                state["retry_used"] = True
                self._retry_no_think = True
                prompt, attachments, display_pending = state["pending"]
                try:
                    # The failed send recorded the user turn already; don't
                    # duplicate it in the saved transcript.
                    self.send_message(
                        prompt,
                        attachments,
                        on_token,
                        round_done,
                        fail,
                        verbosity,
                        on_thinking=on_thinking,
                        continuation=True,
                        display=display_pending,
                    )
                    return
                except Exception as error:
                    message = f"Tool round failed: {error}"
            state["done"] = True
            restore()
            on_error(message)

        def round_done(text: str) -> None:
            if state["done"]:
                return
            state["round"] += 1
            calls = parse_calls(text)

            if not calls:
                state["done"] = True
                restore()
                on_done(text)
                return

            limit = round_limit(max_rounds, state["plan_approved"])
            if state["round"] >= limit:
                state["done"] = True
                restore()
                on_done(
                    text
                    + f"\n\n_[stopped after {limit} tool rounds]_"
                )
                return

            results = []
            outcomes = []
            for call in calls:
                if on_tool_start is not None:
                    try:
                        on_tool_start(call)
                    except Exception:
                        pass
                outcome = execute(
                    call,
                    approve=approve_tool,
                    delegate=delegate,
                    context=tool_context,
                )
                outcomes.append(outcome)
                if on_tool is not None:
                    try:
                        on_tool(call, outcome)
                    except Exception:
                        pass
                results.append(
                    f'<tool_result name="{call.get("name", "")}">\n{outcome}\n</tool_result>'
                )

            if plan_approved(calls, outcomes):
                state["plan_approved"] = True

            try:
                state["pending"] = (
                    "Tool output://n//n"
                    + "\n\n".join(results)
                    + "\n\nContinue and answer the original question.",
                    [],
                    None,
                )
                self.send_message(
                    state["pending"][0],
                    [],
                    on_token,
                    round_done,
                    fail,
                    verbosity,
                    on_thinking=on_thinking,
                )
            except Exception as error:
                fail(f"Tool round failed: {error}")

        try:
            state["pending"] = (user_text, attachments, display)
            self.send_message(
                user_text,
                attachments,
                on_token,
                round_done,
                fail,
                verbosity,
                on_thinking=on_thinking,
                display=display,
            )
        except Exception as error:
            fail(str(error))

    def send_message_with_tools(
        self,
        augmented_text: str,
        deep_think:     bool,
        attachments:    List[str],
        on_token,
        on_done,
        on_error,
        verbosity:      Optional[str] = None,
    ) -> None:
        """
        Send a message with tool-augmented context.

        If Deep Think is active, temporarily overrides generation params
        (higher max_new_tokens, lower temperature). Params are restored
        after generation completes.
        """
        if not deep_think:
            self.send_message(augmented_text, attachments, on_token, on_done, on_error, verbosity)
            return

        # Save originals
        from core.generation_modes import get_deep_think_overrides
        overrides = get_deep_think_overrides()

        orig_max   = self.max_new_tokens
        orig_temp  = self.temperature
        orig_topk  = self.top_k
        orig_topp  = self.top_p
        orig_sys   = self.system_prompt

        # Apply overrides
        if overrides.max_new_tokens is not None:
            self.max_new_tokens = overrides.max_new_tokens
        if overrides.temperature is not None:
            self.temperature = overrides.temperature
        if overrides.top_k is not None:
            self.top_k = overrides.top_k
        if overrides.top_p is not None:
            self.top_p = overrides.top_p
        if overrides.system_addendum:
            self.system_prompt += overrides.system_addendum

        print(
            f"[ChatManager] Deep Think ON: max_tokens={self.max_new_tokens}, "
            f"temp={self.temperature}, top_k={self.top_k}",
            flush=True,
        )

        def _restore():
            self.max_new_tokens = orig_max
            self.temperature    = orig_temp
            self.top_k          = orig_topk
            self.top_p          = orig_topp
            self.system_prompt  = orig_sys
            print("[ChatManager] Deep Think params restored", flush=True)

        def on_done_wrapper(full_text):
            _restore()
            on_done(full_text)

        def on_error_wrapper(msg):
            _restore()
            on_error(msg)

        self.send_message(augmented_text, attachments, on_token, on_done_wrapper, on_error_wrapper, verbosity)


# ---------------------------------------------------------------------------
# __init__
# ---------------------------------------------------------------------------
__all__ = ["ChatManager", "SYSTEM_PROMPT"]

