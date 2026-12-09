"""One-off comparison against another provider or model.

Builds a throwaway provider from the key stored for that slug. It never touches
the active provider, the ChatManager or session history — the answer is returned
to the caller and nothing is persisted.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List

from fastapi import HTTPException

from dizel_core.config_manager import ConfigManager, decrypt_key, provider_key
from dizel_core.providers import ProviderError, get_provider

MAX_TOKENS_CAP = 512
TIMEOUT_SECONDS = 45.0


class CompareService:
    @staticmethod
    def compare(
        user_text: str,
        slug: str,
        model: str,
        system_prompt: str = "",
        max_tokens: int = MAX_TOKENS_CAP,
    ) -> Dict[str, Any]:
        prompt = (user_text or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="Nothing to compare.")
        target = (model or "").strip()
        if not target:
            raise HTTPException(status_code=400, detail="Pick a model to compare against.")

        config = ConfigManager.load()
        api_cfg = config.get("api_router", {})
        key = decrypt_key(provider_key(config, slug))

        kwargs: Dict[str, Any] = {}
        if slug == "ollama":
            kwargs["ollama_url"] = api_cfg.get("ollama_url", "http://localhost:11434")
        elif slug == "custom":
            kwargs["custom_url"] = api_cfg.get("custom_url", "")
            kwargs["custom_name"] = api_cfg.get("custom_name", "Custom Provider")

        try:
            provider = get_provider(slug, **kwargs)
        except ProviderError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        messages: List[Dict[str, str]] = [{"role": "user", "content": prompt}]
        if system_prompt.strip():
            messages.insert(0, {"role": "system", "content": system_prompt.strip()})

        collected: List[str] = []
        failure: List[str] = []
        started = time.perf_counter()

        def work() -> None:
            try:
                for kind, chunk in provider.stream_events(
                    messages,
                    target,
                    key=key,
                    max_tokens=max(1, min(int(max_tokens), MAX_TOKENS_CAP)),
                ):
                    if kind == "content" and chunk:
                        collected.append(chunk)
            except Exception as exc:  # surfaced to the caller below
                failure.append(str(exc))

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        worker.join(TIMEOUT_SECONDS)
        if worker.is_alive():
            provider.cancel()
            raise HTTPException(
                status_code=504, detail="That model took too long to answer."
            )
        if failure:
            raise HTTPException(status_code=502, detail=failure[0])

        text = "".join(collected).strip()
        if not text:
            raise HTTPException(status_code=502, detail="That model returned an empty reply.")

        return {
            "text": text,
            "model": target,
            "provider": slug,
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
        }
