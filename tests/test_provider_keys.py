"""Provider keys are stored per slug, with the old single field as a fallback."""

from __future__ import annotations

import copy
import unittest

from api.services.config_service import redact_config
from dizel_core.config_manager import (
    ConfigManager,
    provider_key,
    remember_provider_key,
)


def _config(active="groq", legacy="LEGACY"):
    cfg = copy.deepcopy(ConfigManager._DEFAULTS)
    cfg["api_router"]["provider"] = active
    cfg["api_router"]["api_key"] = legacy
    return cfg


class ProviderKeyTests(unittest.TestCase):
    def test_defaults_carry_a_key_map(self):
        self.assertIsInstance(ConfigManager._DEFAULTS["api_router"]["keys"], dict)

    def test_legacy_field_still_answers_for_the_active_provider(self):
        cfg = _config()
        self.assertEqual(provider_key(cfg, "groq"), "LEGACY")

    def test_legacy_field_does_not_leak_to_other_providers(self):
        self.assertEqual(provider_key(_config(), "openai"), "")

    def test_each_provider_keeps_its_own_key(self):
        cfg = _config()
        remember_provider_key(cfg, "openai", "ENC_OPENAI")
        self.assertEqual(provider_key(cfg, "openai"), "ENC_OPENAI")
        self.assertEqual(provider_key(cfg, "groq"), "LEGACY")

    def test_writing_the_active_provider_mirrors_the_legacy_field(self):
        cfg = _config()
        remember_provider_key(cfg, "groq", "ENC_GROQ")
        self.assertEqual(cfg["api_router"]["api_key"], "ENC_GROQ")
        self.assertEqual(cfg["api_router"]["keys"]["groq"], "ENC_GROQ")

    def test_clearing_a_key_removes_it(self):
        cfg = _config()
        remember_provider_key(cfg, "openai", "ENC")
        remember_provider_key(cfg, "openai", "")
        self.assertEqual(provider_key(cfg, "openai"), "")

    def test_map_wins_over_the_legacy_field(self):
        cfg = _config()
        cfg["api_router"]["keys"]["groq"] = "ENC_NEW"
        self.assertEqual(provider_key(cfg, "groq"), "ENC_NEW")


class RedactionTests(unittest.TestCase):
    def test_http_config_never_carries_key_material(self):
        cfg = _config()
        remember_provider_key(cfg, "openai", "ENC_OPENAI")
        out = redact_config(cfg)
        self.assertEqual(out["api_router"]["api_key"], "")
        self.assertEqual(set(out["api_router"]["keys"]), {"openai"})
        self.assertTrue(all(value == "" for value in out["api_router"]["keys"].values()))


if __name__ == "__main__":
    unittest.main()
