"""API providers for the model router.

Both `api/routes/providers.py` and `ChatManager` import `get_provider` from this
module. It did not exist, so every cloud provider failed at import time and the
manager quietly fell back to the local model — while the settings panel reported
"is Ollama running on localhost:11434?" for what was actually a ModuleNotFoundError.

Two shapes cover the catalogue:

* `OllamaProvider` speaks Ollama's own HTTP API (no key, local daemon).
* `OpenAICompatibleProvider` speaks ``/chat/completions`` with SSE, which is what
  OpenAI, Groq, Mistral, xAI, Google's compat endpoint and Cohere's compat
  endpoint all expose.
* `AnthropicProvider` is its own shape (``/v1/messages``, ``x-api-key``).

Anything not covered raises `ProviderError` with a reason, rather than pretending
to work.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional

import requests

DEFAULT_TIMEOUT = 20
STREAM_TIMEOUT = 300
# /api/show answers from a loaded daemon in milliseconds. It runs on the startup
# path, so it gets its own short budget rather than DEFAULT_TIMEOUT.
SHOW_TIMEOUT = 3

# Model IDs are the only capability signal most provider APIs expose. These
# families are multimodal; anything else stays text-only.
_VISION_MODEL = re.compile(
    r"(?:"
    r"gpt-4o|gpt-4\.1|gpt-4-turbo|gpt-4-vision|"
    r"claude-3|claude-(?:sonnet|opus|haiku)-4|"
    r"gemini|grok-.*vision|pixtral|mistral-small-3\.1|aya-vision|"
    r"llava|bakllava|moondream|qwen[^ ]*vl|minicpm-v|internvl|"
    r"llama-?3\.2[^ ]*vision|llama-?4|phi-.*vision|gemma-?3|"
    r"vision|multimodal|omni"
    r")",
    re.IGNORECASE,
)


def model_supports_vision(provider: str, model: str) -> bool:
    """Best-effort detection for provider models; local backends report their own."""
    if not model:
        return False
    name = model.lower()
    if provider == "ollama":
        return bool(
            re.search(
                r"(llava|bakllava|moondream|vision|qwen.*vl|minicpm-v|internvl|gemma3)",
                name,
            )
        )
    return bool(_VISION_MODEL.search(name))


def probe_model(provider: Any, model: str) -> Optional[dict]:
    """Capabilities, parameter count and window, in one provider round trip.

    Returns None when the provider cannot describe the model (no such endpoint,
    daemon down, an old Ollama without `capabilities`). None is not "no": the
    caller keeps its fallbacks rather than claiming the model is plain.
    """
    if provider is None or not model:
        return None
    from . import model_windows

    details = getattr(provider, "model_details", None)
    if details is None:
        return None
    try:
        payload = details(model)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None

    capabilities = payload.get("capabilities")
    caps = (
        [str(item).lower() for item in capabilities]
        if isinstance(capabilities, list)
        else []
    )
    info = payload.get("details") if isinstance(payload.get("details"), dict) else {}
    params = str(info.get("parameter_size") or "").strip()

    window = 0
    model_info = payload.get("model_info")
    if isinstance(model_info, dict):
        for key, value in model_info.items():
            if key.endswith(".context_length"):
                window = model_windows.sane(value) or 0
                break
    if not window:
        for line in str(payload.get("parameters") or "").splitlines():
            bits = line.split()
            if len(bits) >= 2 and bits[0] == "num_ctx":
                window = model_windows.sane(bits[1]) or 0

    return {
        "capabilities": caps,
        "params": params,
        "context": window,
        "vision": "vision" in caps if caps else None,
        "thinking": "thinking" in caps if caps else None,
    }


def probe_vision(provider: Any, model: str) -> Optional[bool]:
    """Ask a provider whether a model accepts images.

    Returns True or False when the provider answered, and None when it could not
    say (no such endpoint, daemon down, old Ollama without `capabilities`). None
    is not "no" — callers fall back to the name heuristic instead.
    """
    meta = probe_model(provider, model)
    if meta is None:
        return None
    return meta.get("vision")


VisionState = Literal["probing", "confirmed", "heuristic", "unsupported"]


def resolve_vision_state(
    provider_slug: str,
    model: str,
    cached: Optional[bool] = None,
    probing: bool = False,
) -> tuple[bool, VisionState]:
    heuristic = model_supports_vision(provider_slug, model)
    if cached is not None:
        return bool(cached), "confirmed"
    if probing:
        return heuristic, "probing"
    return heuristic, "heuristic"


def resolve_vision(
    provider_slug: str, model: str, cached: Optional[bool] = None
) -> bool:
    """The provider's answer when there is one, otherwise the name heuristic."""
    return resolve_vision_state(provider_slug, model, cached)[0]


def split_data_url(value: str) -> Optional[tuple[str, str]]:
    """(media_type, base64) for image data URLs, or None."""
    if not isinstance(value, str) or not value.startswith("data:") or "," not in value:
        return None
    header, data = value.split(",", 1)
    if ";base64" not in header:
        return None
    media = header[5:].split(";", 1)[0] or "image/png"
    return media, data


class ProviderError(RuntimeError):
    """Something the user can act on: unreachable host, bad key, wrong model."""


@dataclass
class ModelInfo:
    id: str
    name: str
    # What the provider says this model can hold. 0 means "not reported" and
    # the caller falls back to a known-model table or the provider default.
    context_length: int = 0


def _explain(exc: Exception, where: str) -> ProviderError:
    """Turn a requests exception into a sentence worth showing in the UI."""
    if isinstance(exc, requests.exceptions.ConnectTimeout):
        return ProviderError(f"Timed out connecting to {where}.")
    if isinstance(exc, requests.exceptions.ConnectionError):
        return ProviderError(
            f"Could not reach {where} — connection refused. Is the service running?"
        )
    if isinstance(exc, requests.exceptions.ReadTimeout):
        return ProviderError(f"{where} accepted the connection but did not answer in time.")
    return ProviderError(f"{where}: {exc}")


class BaseProvider:
    label = "Provider"

    def __init__(self) -> None:
        self._active_response = None
        self._stream_lock = threading.Lock()

    def cancel(self) -> None:
        """Close the active HTTP stream, if one is open.

        The stop button runs on a different thread from the one iterating the
        response. Closing the response here makes iter_lines() return at once
        instead of waiting for the provider's next chunk.
        """
        with self._stream_lock:
            response = self._active_response
        if response is not None:
            try:
                response.close()
            except Exception:
                pass

    def _track_response(self, response):
        with self._stream_lock:
            self._active_response = response
        return response

    def _release_response(self, response) -> None:
        with self._stream_lock:
            if self._active_response is response:
                self._active_response = None
        try:
            response.close()
        except Exception:
            pass

    def model_details(self, model: str) -> Optional[dict]:
        """The `/api/show` payload for a model, cached per instance.

        Everything the daemon knows about a model lives here: capabilities
        (vision, thinking, tools), `details.parameter_size`, and the trained
        context length. One request serves all three.
        """
        if not model:
            return None
        if model in self._show_cache:
            return self._show_cache[model]
        payload: Optional[dict] = None
        try:
            response = self._session.post(
                f"{self.base}/api/show",
                json={"model": model},
                timeout=SHOW_TIMEOUT,
            )
            if response.status_code == 200:
                data = response.json()
                # A proxy or a captive portal can answer 200 with a list or a
                # bare string.
                if isinstance(data, dict):
                    payload = data
        except Exception:
            payload = None
        self._show_cache[model] = payload
        return payload

    def show_model(self, model: str) -> Optional[List[str]]:
        """The model's `capabilities` from /api/show, or None if it cannot say.

        Ollama reports ["completion", "vision"] for multimodal models. This is the
        authoritative answer; the name regex is only a fallback.
        """
        data = self.model_details(model)
        if not data:
            return None
        capabilities = data.get("capabilities")
        return capabilities if isinstance(capabilities, list) else None

    def list_models(self, key: str = "") -> List[ModelInfo]:
        raise NotImplementedError

    def stream_events(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        key: str = "",
        temperature: float = 0.8,
        max_tokens: int = 512,
        **_: Any,
    ) -> Iterator[tuple[str, str]]:
        """Yield ``(kind, text)`` where kind is "thinking" or "content".

        Reasoning models produce thinking tokens before the answer. They are
        worth keeping — the GUI shows them in a collapsed block — but they must
        never be mixed into the reply text.
        """
        raise NotImplementedError

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        key: str = "",
        temperature: float = 0.8,
        max_tokens: int = 512,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Content only, for callers that do not care about thinking."""
        for kind, text in self.stream_events(
            messages=messages,
            model=model,
            key=key,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        ):
            if kind == "content":
                yield text


# ── Ollama ────────────────────────────────────────────────────────────────
class OllamaProvider(BaseProvider):
    label = "Ollama"

    def __init__(self, ollama_url: str = "http://localhost:11434") -> None:
        super().__init__()
        # Strip a trailing slash so joins never double up.
        self.base = (ollama_url or "http://localhost:11434").rstrip("/")

        # A daemon on loopback must never go through a proxy. With HTTP_PROXY set
        # in the environment — common in dev and corporate setups — requests
        # sends localhost:11434 to the proxy, which cannot reach it and answers
        # 502. That looked exactly like "Ollama is not running".
        self._session = requests.Session()
        self._session.trust_env = False
        # /api/show is one round trip per model and every surface asks for it
        # (window, capabilities, parameter count). Cache the answer.
        self._show_cache: Dict[str, Optional[dict]] = {}

    def list_models(self, key: str = "") -> List[ModelInfo]:
        try:
            response = self._session.get(f"{self.base}/api/tags", timeout=DEFAULT_TIMEOUT)
        except Exception as exc:
            raise _explain(exc, self.base) from exc

        if response.status_code != 200:
            raise ProviderError(
                f"{self.base} answered {response.status_code}. "
                f"{response.text[:160].strip()}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.base} did not return JSON.") from exc

        from . import model_windows

        models = []
        for entry in payload.get("models", []):
            name = entry.get("name") or entry.get("model") or ""
            if not name:
                continue
            models.append(
                ModelInfo(
                    id=name,
                    name=name,
                    context_length=self.model_context(name) or 0,
                )
            )
        return models

    def model_context(self, model: str) -> int:
        """The window this model was trained for, from `/api/show`.

        Ollama runs a model with whatever `num_ctx` the request asks for, so the
        trained length is the ceiling Dizel can request — not a guarantee the
        daemon is using it. `stream_events` sends it explicitly for that reason.
        """
        from . import model_windows

        cached = model_windows.get("ollama", model)
        if cached:
            return cached
        payload = self.model_details(model)
        if not payload:
            return 0
        info = payload.get("model_info") or {}
        window = 0
        for key, value in info.items():
            if key.endswith(".context_length"):
                window = model_windows.sane(value) or 0
                break
        if not window:
            # Some builds only report it in the parameter block.
            for line in str(payload.get("parameters") or "").splitlines():
                bits = line.split()
                if len(bits) >= 2 and bits[0] == "num_ctx":
                    window = model_windows.sane(bits[1]) or 0
        if window:
            model_windows.remember("ollama", model, window)
        return window

    def stream_events(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        key: str = "",
        temperature: float = 0.8,
        max_tokens: int = 512,
        think: Optional[bool] = None,
        **_: Any,
    ) -> Iterator[tuple[str, str]]:
        if not model:
            raise ProviderError("No Ollama model selected. Pick one in Settings → Chat.")

        chat_messages = []
        for message in messages:
            item = {
                "role": message["role"],
                "content": message.get("content", ""),
            }
            images = []
            for value in message.get("images") or []:
                parsed = split_data_url(value)
                images.append(parsed[1] if parsed else value)
            if images:
                item["images"] = images
            chat_messages.append(item)

        # Ollama defaults to a small num_ctx regardless of what the model was
        # trained for, so a 131k model silently truncates at ~4k. Ask for the
        # window Dizel is reporting, which keeps the meter and the daemon honest
        # with each other.
        from . import provider_limits

        window = provider_limits.resolve("ollama", model=model)
        body = {
            "model": model,
            "messages": chat_messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": int(window),
            },
        }
        # Reasoning models spend num_predict on thinking before writing a single
        # visible token, so a small budget returns an empty reply. Dizel discards
        # reasoning anyway, so the caller decides; None leaves the model default.
        if think is not None:
            body["think"] = bool(think)
        try:
            response = self._session.post(
                f"{self.base}/api/chat", json=body, stream=True, timeout=STREAM_TIMEOUT
            )
        except Exception as exc:
            raise _explain(exc, self.base) from exc

        if response.status_code == 404:
            raise ProviderError(f"Ollama has no model called '{model}'. Pull it first.")
        if response.status_code != 200:
            raise ProviderError(
                f"Ollama answered {response.status_code}. {response.text[:160].strip()}"
            )

        emitted = 0
        saw_thinking = False
        self._track_response(response)
        try:
            lines = response.iter_lines(decode_unicode=True)
            for line in lines:
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("error"):
                    raise ProviderError(str(event["error"]))

                message = event.get("message") or {}
                reasoning = message.get("thinking") or ""
                if reasoning:
                    saw_thinking = True
                    yield ("thinking", reasoning)
                chunk = message.get("content", "")
                if chunk:
                    emitted += 1
                    yield ("content", chunk)
                if event.get("done"):
                    break
        except requests.exceptions.RequestException as exc:
            raise ProviderError(f"Ollama stopped mid-reply: {exc}") from exc
        finally:
            self._release_response(response)

        # A reasoning model spends num_predict on thinking before it writes a
        # single visible token. Silence here looks like a broken provider.
        if emitted == 0 and saw_thinking:
            raise ProviderError(
                f"'{model}' spent the whole reply on reasoning and produced no answer. "
                "Raise max tokens, or turn off thinking for this model."
            )
        if emitted == 0:
            raise ProviderError(f"'{model}' returned nothing.")


# ── OpenAI-compatible ─────────────────────────────────────────────────────
def _context_from_entry(entry: Dict[str, Any]) -> int:
    """Read a context window out of a `/models` row, whatever it calls it.

    OpenRouter says `context_length`, vLLM says `max_model_len`, Gemini's compat
    layer says `input_token_limit`, and a few gateways nest it under `meta`.
    """
    from . import model_windows

    candidates: List[Any] = []
    for key in (
        "context_length",
        "context_window",
        "max_context_length",
        "max_model_len",
        "input_token_limit",
        "max_input_tokens",
    ):
        candidates.append(entry.get(key))
    for nested in ("meta", "top_provider", "limits"):
        block = entry.get(nested)
        if isinstance(block, dict):
            for key in ("context_length", "context_window", "max_input_tokens"):
                candidates.append(block.get(key))
    for value in candidates:
        number = model_windows.sane(value)
        if number:
            return number
    return 0


class OpenAICompatibleProvider(BaseProvider):
    """`/chat/completions` with SSE — the shape most vendors now ship."""

    def __init__(self, base_url: str, label: str = "Provider") -> None:
        super().__init__()
        self.base = base_url.rstrip("/")
        self.label = label

    def _headers(self, key: str) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def list_models(self, key: str = "") -> List[ModelInfo]:
        if not key:
            raise ProviderError(f"{self.label} needs an API key.")
        try:
            response = requests.get(
                f"{self.base}/models", headers=self._headers(key), timeout=DEFAULT_TIMEOUT
            )
        except Exception as exc:
            raise _explain(exc, self.base) from exc

        if response.status_code in (401, 403):
            raise ProviderError(f"{self.label} rejected the API key.")
        if response.status_code != 200:
            raise ProviderError(
                f"{self.label} answered {response.status_code}. "
                f"{response.text[:160].strip()}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.label} did not return JSON.") from exc

        models = []
        for entry in payload.get("data", payload.get("models", [])):
            identifier = entry.get("id") or entry.get("name") or ""
            if not identifier:
                continue
            models.append(
                ModelInfo(
                    id=identifier,
                    name=entry.get("name") or identifier,
                    context_length=_context_from_entry(entry),
                )
            )
        return models

    def stream_events(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        key: str = "",
        temperature: float = 0.8,
        max_tokens: int = 512,
        **_: Any,
    ) -> Iterator[tuple[str, str]]:
        if not key:
            raise ProviderError(f"{self.label} needs an API key.")
        if not model:
            raise ProviderError(f"No {self.label} model selected.")

        chat_messages = []
        for message in messages:
            images = message.get("images") or []
            if images:
                content: Any = [
                    {"type": "text", "text": message.get("content", "")},
                ]
                content.extend(
                    {"type": "image_url", "image_url": {"url": url}}
                    for url in images
                )
            else:
                content = message.get("content", "")
            chat_messages.append({"role": message["role"], "content": content})

        body = {
            "model": model,
            "messages": chat_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            response = requests.post(
                f"{self.base}/chat/completions",
                headers=self._headers(key),
                json=body,
                stream=True,
                timeout=STREAM_TIMEOUT,
            )
        except Exception as exc:
            raise _explain(exc, self.base) from exc

        if response.status_code in (401, 403):
            raise ProviderError(f"{self.label} rejected the API key.")
        if response.status_code == 404:
            raise ProviderError(f"{self.label} has no model called '{model}'.")
        if response.status_code != 200:
            raise ProviderError(
                f"{self.label} answered {response.status_code}. "
                f"{response.text[:160].strip()}"
            )

        self._track_response(response)
        try:
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    # Some vendors expose reasoning on the same delta.
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if reasoning:
                        yield ("thinking", reasoning)
                    chunk = delta.get("content") or ""
                    if chunk:
                        yield ("content", chunk)
        except requests.exceptions.RequestException as exc:
            raise ProviderError(f"{self.label} stopped mid-reply: {exc}") from exc
        finally:
            self._release_response(response)


# ── Anthropic ─────────────────────────────────────────────────────────────
class GeminiProvider(OpenAICompatibleProvider):
    """Gemini over its native catalogue, OpenAI shape for the chat call.

    The compat `/models` endpoint returns ids only, so the context window had
    to be guessed. `/v1beta/models` reports `inputTokenLimit` per model, which
    is what the meter should use.
    """

    NATIVE = "https://generativelanguage.googleapis.com/v1beta"

    def list_models(self, key: str = "") -> List[ModelInfo]:
        if not key:
            raise ProviderError("Google needs an API key.")
        try:
            response = requests.get(
                f"{self.NATIVE}/models",
                params={"key": key, "pageSize": 200},
                timeout=DEFAULT_TIMEOUT,
            )
        except Exception as exc:
            # A key that only works on the compat endpoint still lists models.
            return super().list_models(key=key)

        if response.status_code != 200:
            return super().list_models(key=key)

        try:
            payload = response.json()
        except ValueError:
            return super().list_models(key=key)

        models: List[ModelInfo] = []
        for entry in payload.get("models", []):
            name = str(entry.get("name") or "").split("/")[-1]
            if not name:
                continue
            methods = entry.get("supportedGenerationMethods") or []
            if methods and "generateContent" not in methods:
                continue
            models.append(
                ModelInfo(
                    id=name,
                    name=entry.get("displayName") or name,
                    context_length=_context_from_entry(entry)
                    or _context_from_entry({"input_token_limit": entry.get("inputTokenLimit")}),
                )
            )
        return models or super().list_models(key=key)


class AnthropicProvider(BaseProvider):
    label = "Anthropic"

    def __init__(self, base_url: str = "https://api.anthropic.com/v1") -> None:
        super().__init__()
        self.base = base_url.rstrip("/")

    def _headers(self, key: str) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }

    def list_models(self, key: str = "") -> List[ModelInfo]:
        if not key:
            raise ProviderError("Anthropic needs an API key.")
        try:
            response = requests.get(
                f"{self.base}/models", headers=self._headers(key), timeout=DEFAULT_TIMEOUT
            )
        except Exception as exc:
            raise _explain(exc, self.base) from exc

        if response.status_code in (401, 403):
            raise ProviderError("Anthropic rejected the API key.")
        if response.status_code != 200:
            raise ProviderError(f"Anthropic answered {response.status_code}.")

        payload = response.json()
        return [
            ModelInfo(id=entry["id"], name=entry.get("display_name") or entry["id"])
            for entry in payload.get("data", [])
            if entry.get("id")
        ]

    def stream_events(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        key: str = "",
        temperature: float = 0.8,
        max_tokens: int = 512,
        **_: Any,
    ) -> Iterator[tuple[str, str]]:
        if not key:
            raise ProviderError("Anthropic needs an API key.")

        # Anthropic takes the system prompt as a top-level field.
        system = "\n".join(
            str(m.get("content", "")) for m in messages if m["role"] == "system"
        )
        turns = []
        for message in messages:
            if message["role"] not in ("user", "assistant"):
                continue
            images = message.get("images") or []
            if images:
                blocks: List[Dict[str, Any]] = []
                for value in images:
                    parsed = split_data_url(value)
                    if not parsed:
                        continue
                    media, data = parsed
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media,
                                "data": data,
                            },
                        }
                    )
                text = message.get("content", "")
                if text:
                    blocks.append({"type": "text", "text": text})
                turns.append({"role": message["role"], "content": blocks})
            else:
                turns.append(
                    {"role": message["role"], "content": message.get("content", "")}
                )
        body: Dict[str, Any] = {
            "model": model,
            "messages": turns,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if system:
            body["system"] = system

        try:
            response = requests.post(
                f"{self.base}/messages",
                headers=self._headers(key),
                json=body,
                stream=True,
                timeout=STREAM_TIMEOUT,
            )
        except Exception as exc:
            raise _explain(exc, self.base) from exc

        if response.status_code in (401, 403):
            raise ProviderError("Anthropic rejected the API key.")
        if response.status_code != 200:
            raise ProviderError(
                f"Anthropic answered {response.status_code}. {response.text[:160].strip()}"
            )

        self._track_response(response)
        try:
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except ValueError:
                    continue
                if event.get("type") == "content_block_delta":
                    delta = event.get("delta") or {}
                    text = delta.get("text") or ""
                    if not text:
                        continue
                    # "thinking_delta" is extended reasoning, not the answer.
                    kind = "thinking" if delta.get("type") == "thinking_delta" else "content"
                    yield (kind, text)
                elif event.get("type") == "message_stop":
                    break
        except requests.exceptions.RequestException as exc:
            raise ProviderError(f"Anthropic stopped mid-reply: {exc}") from exc
        finally:
            self._release_response(response)


# ── Registry ──────────────────────────────────────────────────────────────
_OPENAI_COMPATIBLE = {
    "openai": ("https://api.openai.com/v1", "OpenAI"),
    "groq": ("https://api.groq.com/openai/v1", "Groq"),
    "mistral": ("https://api.mistral.ai/v1", "Mistral AI"),
    "xai": ("https://api.x.ai/v1", "xAI"),
    "google": ("https://generativelanguage.googleapis.com/v1beta/openai", "Google"),
    "cohere": ("https://api.cohere.ai/compatibility/v1", "Cohere"),
    "ai21": ("https://api.ai21.com/studio/v1", "AI21 Labs"),
    "azure": ("https://api.openai.com/v1", "Azure OpenAI"),
    "meta": ("https://api.together.xyz/v1", "Meta (Llama)"),
}


def get_provider(slug: str, **kwargs: Any) -> BaseProvider:
    """Build the provider for `slug`. Raises ProviderError for anything unknown."""
    slug = (slug or "").lower()

    if slug == "ollama":
        return OllamaProvider(kwargs.get("ollama_url") or "http://localhost:11434")

    if slug == "anthropic":
        return AnthropicProvider()

    if slug == "google":
        return GeminiProvider(*_OPENAI_COMPATIBLE["google"])

    if slug == "custom":
        url = (kwargs.get("custom_url") or "").strip()
        if not url:
            raise ProviderError("Set a base URL for the custom provider first.")
        return OpenAICompatibleProvider(url, kwargs.get("custom_name") or "Custom Provider")

    if slug in _OPENAI_COMPATIBLE:
        base, label = _OPENAI_COMPATIBLE[slug]
        return OpenAICompatibleProvider(base, label)

    if slug == "local":
        raise ProviderError("The local model is not an API provider.")

    raise ProviderError(f"No provider implementation for '{slug}'.")
