"""Background evaluation of the model in use.

Runs the fixed core suite against whatever is answering — a local checkpoint or
a provider model — one case at a time, with the user's chat history set aside,
and stores the result as a scorecard. Only one run at a time; generation is
refused by the sidecar while it runs.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict

from dizel_core import scorecards
from evaluation import suite

# The measurement protocol is defined with the suite so the in-app job and the
# CLI score the same way. Re-exported here because tests and callers already
# import these names from this module.
EVAL_SYSTEM_PROMPT = suite.EVAL_SYSTEM_PROMPT
EVAL_SAMPLING = suite.EVAL_SAMPLING
EVAL_MAX_TOKENS = suite.EVAL_MAX_TOKENS
EVAL_SETTINGS = suite.EVAL_SETTINGS
EVAL_TIMEOUT_SECONDS = 300.0


class ScorecardService:
    _lock = threading.Lock()
    _state: Dict[str, Any] = {
        "running": False,
        "done": 0,
        "total": 0,
        "error": None,
        "scorecard": None,
        "path": "",
    }

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._state = {
                "running": False,
                "done": 0,
                "total": 0,
                "error": None,
                "scorecard": None,
                "path": "",
            }

    @classmethod
    def is_running(cls) -> bool:
        with cls._lock:
            return bool(cls._state["running"])

    @classmethod
    def state(cls) -> Dict[str, Any]:
        with cls._lock:
            return dict(cls._state)

    @classmethod
    def start(
        cls, provider: str = "", model: str = "", workers: int = 0, mode: str = ""
    ) -> Dict[str, Any]:
        """Evaluate the active model, or switch to `provider`/`model` first."""
        from api.services.chat_service import ChatService
        from dizel_core.config_manager import ConfigManager

        wanted = (provider or "").strip()
        wanted_model = (model or "").strip()
        mode = (mode or "").strip().lower()
        if mode and mode not in suite.MODE_PROFILES:
            return {
                "started": False,
                "error": f"Unknown evaluation mode: {mode or '(none)'}.",
            }
        manager = ChatService.get_manager()

        # Evaluate what was asked for, not whatever happened to be active.
        if wanted and wanted != str(getattr(manager, "active_provider_slug", "local")):
            from api.routes.providers import ProviderKeyRequest, set_key

            try:
                set_key(
                    ProviderKeyRequest(
                        provider=wanted, model=wanted_model, activate=True
                    )
                )
            except Exception as error:  # noqa: BLE001 — surfaced verbatim
                return {"started": False, "error": str(error)}
            manager = ChatService.get_manager()

        active = str(getattr(manager, "active_provider_slug", "local") or "local")
        active_model = str(getattr(manager, "active_api_model", "") or "")
        path = str(getattr(manager, "checkpoint_path", "") or "")

        with cls._lock:
            if cls._state["running"]:
                return {
                    "started": False,
                    "error": "A scorecard run is already in progress.",
                }
            if active == "local":
                if not path:
                    return {
                        "started": False,
                        "error": "Load a checkpoint first.",
                    }
                key = path
                label = os.path.basename(path)
            else:
                if not active_model:
                    return {
                        "started": False,
                        "error": "Pick a model for this provider first.",
                    }
                key = scorecards.provider_key(active, active_model)
                label = f"{active}/{active_model}"
            if mode:
                key = scorecards.variant_key(key, mode)
                label = f"{label} · {suite.MODE_PROFILES[mode]['label']}"
            if not getattr(manager, "is_ready", False):
                return {"started": False, "error": "The model is not ready yet."}
            if getattr(manager, "is_generating", False):
                return {
                    "started": False,
                    "error": "The model is generating — wait for the reply first.",
                }
            total = len(suite.EvalRunner().load_cases(mode=mode))
            cfg = ConfigManager.load()
            try:
                wanted_workers = int(
                    workers or cfg.get("evaluation", {}).get("scorecard_workers", 4)
                )
            except (TypeError, ValueError):
                wanted_workers = 4
            # One set of local weights cannot answer two prompts at once. API
            # providers are stateless and can use as many workers as asked for.
            lanes = 1 if active == "local" else max(1, min(16, wanted_workers))
            cls._state = {
                "running": True,
                "done": 0,
                "total": total,
                "error": None,
                "scorecard": None,
                "path": key,
                "label": label,
                "workers": lanes,
                "mode": mode,
            }

        threading.Thread(
            target=cls._run,
            args=(manager, key, label, lanes, active, active_model, mode),
            name="dizel-scorecard",
            daemon=True,
        ).start()
        return {"started": True, "total": total, "target": key, "workers": lanes}

    @classmethod
    def _generate(
        cls,
        manager,
        prompt: str,
        timeout: float = EVAL_TIMEOUT_SECONDS,
        overrides: Dict[str, Any] | None = None,
    ) -> str:
        done = threading.Event()
        box: Dict[str, Any] = {"text": "", "error": None}

        def on_token(token: str) -> None:
            pass

        def on_done(text: str) -> None:
            box["text"] = text
            done.set()

        def on_error(message: str) -> None:
            box["error"] = message
            done.set()

        # The manager keeps the single-generation slot, but everything else is
        # pinned: neutral system prompt, fixed sampling, fixed output ceiling,
        # and no writes to the chat transcript.
        manager.send_message(
            prompt,
            [],
            on_token,
            on_done,
            on_error,
            eval_overrides=overrides
            or {
                "system_prompt": EVAL_SYSTEM_PROMPT,
                "sampling": EVAL_SAMPLING,
                "max_tokens": EVAL_MAX_TOKENS,
            },
        )
        if not done.wait(timeout):
            raise TimeoutError("The model took too long to answer an evaluation case.")
        if box["error"]:
            raise RuntimeError(box["error"])
        return str(box["text"])

    @classmethod
    def _provider_handler(
        cls,
        slug: str,
        model: str,
        mode: str = "",
        overrides: Dict[str, Any] | None = None,
    ):
        """A thread-local API client per worker — no shared stream or session."""
        from dizel_core import providers
        from dizel_core.config_manager import ConfigManager, decrypt_key, provider_key

        config = ConfigManager.load()
        api_cfg = config.get("api_router", {})
        key = decrypt_key(provider_key(config, slug))
        local = threading.local()

        def client():
            instance = getattr(local, "provider", None)
            if instance is None:
                kwargs: Dict[str, Any] = {}
                if slug == "ollama":
                    kwargs["ollama_url"] = (
                        api_cfg.get("ollama_url") or "http://localhost:11434"
                    )
                elif slug == "custom":
                    kwargs["custom_url"] = api_cfg.get("custom_url", "")
                    kwargs["custom_name"] = api_cfg.get("custom_name") or "Custom Provider"
                instance = providers.get_provider(slug, **kwargs)
                local.provider = instance
            return instance

        # A mode run measures the profile, so the same overrides the local path
        # uses must reach the provider — otherwise the two surfaces disagree.
        applied = overrides or {
            "system_prompt": EVAL_SYSTEM_PROMPT,
            "sampling": EVAL_SAMPLING,
            "max_tokens": EVAL_MAX_TOKENS,
        }
        system_prompt = str(applied.get("system_prompt") or EVAL_SYSTEM_PROMPT)
        sampling = applied.get("sampling") or EVAL_SAMPLING
        max_tokens = int(applied.get("max_tokens") or EVAL_MAX_TOKENS)

        def handler(case_prompt: str) -> str:
            text = "".join(
                client().chat_stream(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": case_prompt},
                    ],
                    model=model,
                    key=key,
                    temperature=sampling["temperature"],
                    max_tokens=max_tokens,
                )
            )
            with cls._lock:
                cls._state["done"] += 1
            return text

        return handler

    @classmethod
    def _run(
        cls,
        manager,
        key: str,
        label: str,
        workers: int,
        provider_slug: str,
        provider_model: str,
        mode: str = "",
    ) -> None:
        use_manager = provider_slug in ("", "local")
        saved_profile = None
        # A mode run has to *measure* the mode: the clause, the profile sampling
        # and the profile's reply budget all go into the request. Recording the
        # mode while sending the neutral prompt made every mode identical.
        mode_overrides: Dict[str, Any] | None = None
        resolved = None
        if mode:
            # One helper builds the clause, sampling and reply budget so the CLI
            # and the in-app job cannot drift apart. The profile object itself is
            # still needed for the live manager's sampling and budget state.
            from dizel_core.token_budget import (
                get_model_profile,
                split_profile_prompt,
            )

            cfg = suite.MODE_PROFILES[mode]
            model_name = getattr(manager, "_active_model", "") or "Dizel"
            resolved = get_model_profile(
                model_name, cfg["mode"], cfg["effort"], cfg["speed"]
            )
            mode_overrides = suite.mode_overrides(mode, model_name)
        try:
            if use_manager:
                if mode and mode_overrides is not None:
                    saved_profile = {
                        "mode_prompt": getattr(manager, "mode_prompt", ""),
                        "profile": getattr(manager, "_active_profile", None),
                        "active_mode": getattr(manager, "_active_mode", ""),
                        "effort": getattr(manager, "_active_thinking_effort", ""),
                    }
                    manager._active_profile = resolved
                    manager._active_mode = cfg["mode"]
                    manager._active_thinking_effort = cfg["effort"]
                    manager.mode_prompt = split_profile_prompt(resolved.system_prompt)[1]

                def handler(case_prompt: str) -> str:
                    text = cls._generate(manager, case_prompt, overrides=mode_overrides)
                    with cls._lock:
                        cls._state["done"] += 1
                    return text
            else:
                handler = cls._provider_handler(
                    provider_slug, provider_model, mode, mode_overrides
                )

            if mode:
                card = suite.run_mode_suite(
                    mode, handler, checkpoint=label, workers=workers
                )
            else:
                card = suite.run_core_suite(
                    handler,
                    checkpoint=label,
                    workers=workers,
                    settings=EVAL_SETTINGS,
                )
            if mode_overrides is not None:
                card.setdefault("eval_settings", {}).update(
                    {
                        "system_prompt": mode_overrides["system_prompt"],
                        "sampling": mode_overrides["sampling"],
                        "max_tokens": mode_overrides["max_tokens"],
                    }
                )
            record = scorecards.save(key, card)
            with cls._lock:
                cls._state.update(running=False, scorecard=scorecards.summary(record))
        except Exception as error:  # a failed run must leave the app usable
            with cls._lock:
                cls._state.update(running=False, error=str(error))
        finally:
            if saved_profile is not None:
                for name, value in saved_profile.items():
                    setattr(manager, name, value)
