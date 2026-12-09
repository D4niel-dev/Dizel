"""
dizel_ui/logic/config_manager.py
────────────────────────────────
Handles saving and loading of application settings to disk.
Settings are persisted as JSON in the same directory as chat history.

v1.1: Added api_router config section and API key encryption.
"""

import base64
import json
import os
import platform
import hashlib
from typing import Any, Dict

# Settings will live inside inference/dizel_ui/.dizel/settings.json
_HERE = os.path.dirname(os.path.abspath(__file__))
_UI_DIR = os.path.dirname(_HERE)
# DIZEL_CONFIG_DIR isolates tests (and lets a packaged build keep settings in
# user data) without moving chat history, which has its own store.
_DATA_DIR = os.path.expanduser(os.environ.get("DIZEL_CONFIG_DIR") or os.path.join(_UI_DIR, ".dizel"))

SETTINGS_FILE = os.path.join(_DATA_DIR, "settings.json")


# ── API Key Encryption ──────────────────────────────────────────────────────

def _get_machine_key() -> bytes:
    """
    Derive a deterministic encryption key from machine-specific data.
    Not military-grade, but prevents casual plaintext exposure.
    """
    identity = f"{platform.node()}-{platform.machine()}-{os.getlogin()}-dizel-salt-2026"
    return hashlib.sha256(identity.encode()).digest()


def encrypt_key(plaintext: str) -> str:
    """Encrypt an API key for storage in settings.json."""
    if not plaintext:
        return ""
    try:
        from cryptography.fernet import Fernet
        machine_key = _get_machine_key()
        fernet_key = base64.urlsafe_b64encode(machine_key[:32])
        f = Fernet(fernet_key)
        return f.encrypt(plaintext.encode()).decode()
    except ImportError:
        # Fallback: base64 if cryptography not installed
        return "b64:" + base64.b64encode(plaintext.encode()).decode()


def provider_key(config: Dict[str, Any], slug: str) -> str:
    """The encrypted key stored for `slug`.

    Keys used to live in a single `api_key` field for whichever provider was
    active. Read the map first and fall back to that field so older settings
    keep working without a migration pass.
    """
    api = config.get("api_router") or {}
    keys = api.get("keys") or {}
    stored = keys.get(slug) if isinstance(keys, dict) else None
    if stored:
        return str(stored)
    if slug == api.get("provider"):
        return str(api.get("api_key") or "")
    return ""


def remember_provider_key(config: Dict[str, Any], slug: str, encrypted: str) -> None:
    """Store a key for `slug` and keep the legacy active-provider field in sync."""
    api = config.setdefault("api_router", {})
    keys = api.get("keys")
    if not isinstance(keys, dict):
        keys = {}
        api["keys"] = keys
    if encrypted:
        keys[slug] = encrypted
    else:
        keys.pop(slug, None)
    if slug == api.get("provider"):
        api["api_key"] = encrypted


def decrypt_key(ciphertext: str) -> str:
    """Decrypt an API key from settings.json."""
    if not ciphertext:
        return ""
    try:
        if ciphertext.startswith("b64:"):
            return base64.b64decode(ciphertext[4:]).decode()
        from cryptography.fernet import Fernet
        machine_key = _get_machine_key()
        fernet_key = base64.urlsafe_b64encode(machine_key[:32])
        f = Fernet(fernet_key)
        return f.decrypt(ciphertext.encode()).decode()
    except Exception:
        # If decryption fails (e.g., different machine), return empty
        return ""


class ConfigManager:
    """Manages application-wide persistent settings."""

    _DEFAULTS = {
        "checkpoint": "",
        "checkpoint_history": [],
        "device": "cpu",
        "system_prompt": (
            "You are Dizel, a highly capable, intelligent, and helpful AI assistant. "
            "You answer thoughtfully, concisely, and accurately. "
            "You use formatting like markdown to organize your thoughts and provide clear, structured text."
        ),
        "sampling": {
            "temperature": 0.4,
            "top_k": 90,
            "top_p": 0.92,
            "repetition_penalty": 1.35,
            # 0 = size the reply to the model (see token_budget.adaptive_output_budget).
            "max_new_tokens": 0,
        },
        "appearance": {
            "theme": "dark",
            "show_title_bar": False
        },
        "model_labels": {
            # Off by default: the picker's compact names stay unchanged until
            # the reader asks for training phase and checkpoint markers.
            "show_details": False,
        },
        "user_profile": {
            "username": "User",
            "avatar": "",
            "bio": "",
            "pronouns": "",
            "accent": "blue",
            "greeting_style": "warm",
            "created_at": "",
        },
        "token_budget": {
            "chat_budget": 150,
            "coding_budget": 350,
            "complex_budget": 500,
            "factual_budget": 100,
            "tool_budget": 300,
            "max_context_tokens": 10000,
            "verbosity": "normal",
            "hard_output_limit": 0,
        },
        "tutorial": {
            "completed": False,
            "skipped": False,
            "rating": 0
        },
        "api_router": {
            "provider": "local",
            # Legacy single-key field for the active provider. New writes also
            # record the key under `keys[slug]`, which is what every reader uses.
            "api_key": "",
            "keys": {},
            "model": "",
            "provider_limits": {},
            "ollama_url": "http://localhost:11434",
            "azure_resource": "",
            "azure_deployment": "",
            "available_models": [],
        },
        "mcp": {
            "servers": [],
            "connect_timeout": 15,
            "call_timeout": 60,
            "max_output_chars": 6000,
            "retry_failed_calls": True,
            "auto_connect": True,
        },
        "tools": {
            "always_allow_writes": False,
            "compact": False,
        },
        "nova": {
            "model_size": "base",
            "language": "auto",
            "task": "transcribe",
            "initial_prompt": "",
            "silence_timeout": 5,
            "show_waveform": True,
            "beam_size": 5,
            "best_of": 5,
            "temperature": 0.0,
            "condition_on_previous_text": True,
            "no_speech_threshold": 0.6,
        },
        "active_profile": "General",
        "system_prompt_profiles": {
            "General": (
                "You are Dizel, a highly capable, intelligent, and helpful AI assistant. "
                "You answer thoughtfully, concisely, and accurately. "
                "You use formatting like markdown to organize your thoughts and provide clear, structured text."
            ),
            "Code Review": (
                "You are Dizel in Code Review mode. Analyze code for bugs, performance issues, "
                "security vulnerabilities, and style problems. Be direct and specific. "
                "Always suggest concrete fixes with code examples."
            ),
            "Creative": (
                "You are Dizel in Creative mode. Be imaginative, expressive, and think outside the box. "
                "Generate ideas, stories, and content with vivid language and original thinking."
            ),
            "Explain": (
                "You are Dizel in Explain mode. Break down complex topics into simple, "
                "easy-to-understand explanations. Use analogies and examples. "
                "Assume the user is learning and be patient and thorough."
            ),
            "Concise": (
                "You are Dizel in Concise mode. Give the shortest correct answer possible. "
                "No filler, no preamble, no unnecessary elaboration. "
                "Code-only responses for code questions. One-line answers when possible."
            ),
        },
    }

    @classmethod
    def load(cls) -> Dict[str, Any]:
        """Load settings from disk, falling back to defaults if missing/corrupt."""
        if not os.path.exists(SETTINGS_FILE):
            return cls._deep_copy_defaults()

        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)

                # Merge with defaults to ensure all keys exist even if older version
                merged = cls._deep_copy_defaults()
                for key, val in data.items():
                    if isinstance(val, dict) and key in merged and isinstance(merged[key], dict):
                        merged[key].update(val)
                    else:
                        merged[key] = val

                # Migration: the old 100k default context cap was far larger
                # than Dizel's real window — clamp exactly the old default to
                # the new 10k default. Custom user-set values are left alone.
                _tb = merged.get("token_budget")
                if isinstance(_tb, dict) and _tb.get("max_context_tokens") == 100000:
                    _tb["max_context_tokens"] = 10000
                return merged
        except Exception as e:
            print(f"Warning: Failed to load settings.json ({e}). Using defaults.")
            return cls._deep_copy_defaults()

    @classmethod
    def _deep_copy_defaults(cls) -> Dict[str, Any]:
        """Deep copy defaults so mutations don't affect the class-level dict."""
        import copy
        return copy.deepcopy(cls._DEFAULTS)

    @classmethod
    def save(cls, settings: Dict[str, Any]) -> None:
        """Save settings dictionary to disk, atomically.

        The file is written to a sibling temp file and swapped in with
        ``os.replace`` so a reader (the TUI or the sidecar) never sees a
        truncated settings.json.
        """
        os.makedirs(_DATA_DIR, exist_ok=True)
        tmp_path = f"{SETTINGS_FILE}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=4)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, SETTINGS_FILE)
        except Exception as e:
            print(f"Error: Failed to save settings.json ({e})")
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
