"""The compare endpoint builds a throwaway provider and never stores anything."""

from __future__ import annotations

import copy
import time
import unittest
from unittest import mock

from fastapi import HTTPException

from api.services import compare_service
from dizel_core.config_manager import ConfigManager


class _FakeProvider:
    def __init__(self, chunks=("Hello", " there"), error=None, delay=0.0):
        self.chunks = chunks
        self.error = error
        self.delay = delay
        self.cancelled = False
        self.calls = []

    def stream_events(self, messages, model, key="", **kwargs):
        self.calls.append({"messages": messages, "model": model, "key": key, **kwargs})
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise RuntimeError(self.error)
        for chunk in self.chunks:
            yield ("content", chunk)

    def cancel(self):
        self.cancelled = True


def _patched(provider, timeout=45.0):
    return mock.patch.multiple(
        compare_service,
        get_provider=mock.Mock(return_value=provider),
        ConfigManager=mock.Mock(load=mock.Mock(return_value=copy.deepcopy(ConfigManager._DEFAULTS))),
        TIMEOUT_SECONDS=timeout,
    )


class CompareServiceTests(unittest.TestCase):
    def test_collects_streamed_content(self):
        provider = _FakeProvider()
        with _patched(provider):
            out = compare_service.CompareService.compare("hi", "ollama", "llama3")
        self.assertEqual(out["text"], "Hello there")
        self.assertEqual(out["model"], "llama3")
        self.assertEqual(out["provider"], "ollama")
        self.assertGreaterEqual(out["elapsed_ms"], 0)

    def test_caps_max_tokens(self):
        provider = _FakeProvider()
        with _patched(provider):
            compare_service.CompareService.compare("hi", "ollama", "m", max_tokens=9999)
        self.assertEqual(provider.calls[0]["max_tokens"], compare_service.MAX_TOKENS_CAP)

    def test_passes_a_system_prompt_when_given(self):
        provider = _FakeProvider()
        with _patched(provider):
            compare_service.CompareService.compare("hi", "ollama", "m", system_prompt="Be brief.")
        self.assertEqual(provider.calls[0]["messages"][0], {"role": "system", "content": "Be brief."})

    def test_empty_prompt_is_rejected(self):
        with _patched(_FakeProvider()):
            with self.assertRaises(HTTPException) as ctx:
                compare_service.CompareService.compare("   ", "ollama", "m")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_missing_model_is_rejected(self):
        with _patched(_FakeProvider()):
            with self.assertRaises(HTTPException) as ctx:
                compare_service.CompareService.compare("hi", "ollama", "  ")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_provider_failure_becomes_a_502(self):
        with _patched(_FakeProvider(error="upstream said no")):
            with self.assertRaises(HTTPException) as ctx:
                compare_service.CompareService.compare("hi", "ollama", "m")
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("upstream said no", str(ctx.exception.detail))

    def test_empty_reply_becomes_a_502(self):
        with _patched(_FakeProvider(chunks=())):
            with self.assertRaises(HTTPException) as ctx:
                compare_service.CompareService.compare("hi", "ollama", "m")
        self.assertEqual(ctx.exception.status_code, 502)

    def test_slow_provider_times_out_and_is_cancelled(self):
        provider = _FakeProvider(delay=1.0)
        with _patched(provider, timeout=0.05):
            with self.assertRaises(HTTPException) as ctx:
                compare_service.CompareService.compare("hi", "ollama", "m")
        self.assertEqual(ctx.exception.status_code, 504)
        self.assertTrue(provider.cancelled)

    def test_local_slug_is_refused(self):
        from dizel_core.providers import get_provider

        with mock.patch.multiple(
            compare_service,
            ConfigManager=mock.Mock(load=mock.Mock(return_value=copy.deepcopy(ConfigManager._DEFAULTS))),
        ):
            with self.assertRaises(HTTPException) as ctx:
                compare_service.CompareService.compare("hi", "local", "m")
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIs(get_provider, compare_service.get_provider)


if __name__ == "__main__":
    unittest.main()
