"""The evaluation protocol the scorecard relies on.

A scorecard compares checkpoints, so every case must run under the same
conditions: a short neutral system turn, pinned sampling, a fixed output
ceiling, and no transcript. Those guarantees live in ``_generate_worker``
because that is where a local generation normally inherits the active
profile, the GUI sampling settings, and the chat history. This test pins
the contract at that boundary instead of trusting the caller.

No model and no network: a stub backend records what it was asked to do.
"""

from __future__ import annotations

import unittest

from api.services.scorecard_service import (
    EVAL_MAX_TOKENS,
    EVAL_SAMPLING,
    EVAL_SYSTEM_PROMPT,
)
from dizel_core.chat_manager import ChatManager


class StubBackend:
    context_length = 1024

    def __init__(self, reply: str = "Paris"):
        self.reply = reply
        self.calls = []

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        on_token = kwargs.get("on_token")
        if on_token:
            on_token(self.reply)
        return self.reply


class EvalProtocolTests(unittest.TestCase):
    def run_case(self, manager, backend, overrides):
        done, errors = [], []
        manager._generate_worker(
            "What is the capital of France?",
            [],
            lambda token: None,
            done.append,
            errors.append,
            backend=backend,
            eval_overrides=overrides,
        )
        return done, errors

    def test_evaluation_pins_prompt_sampling_and_ceiling(self):
        manager = ChatManager()
        manager.history = [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
        ]
        manager.system_prompt = "keep me"
        manager.profile_base = "active profile text"
        manager.temperature = 0.9
        manager.top_k = 80
        manager.top_p = 0.95
        manager.repetition_penalty = 1.2

        backend = StubBackend("Paris")
        done, errors = self.run_case(
            manager,
            backend,
            {
                "system_prompt": EVAL_SYSTEM_PROMPT,
                "sampling": EVAL_SAMPLING,
                "max_tokens": EVAL_MAX_TOKENS,
            },
        )

        self.assertEqual(errors, [])
        self.assertEqual(done, ["Paris"])
        self.assertEqual(len(backend.calls), 1)
        call = backend.calls[0]
        self.assertEqual(call["system_prompt"], EVAL_SYSTEM_PROMPT)
        self.assertEqual(call["sampling_params"], EVAL_SAMPLING)
        self.assertEqual(call["max_tokens"], EVAL_MAX_TOKENS)
        # Only the case prompt — no transcript from the open chat.
        self.assertEqual(
            call["messages"],
            [{"role": "user", "content": "What is the capital of France?"}],
        )

        # The scorecard never edits the session it runs inside.
        self.assertEqual(len(manager.history), 2)
        self.assertEqual(manager.history[0]["content"], "Earlier question")
        self.assertEqual(manager.system_prompt, "keep me")
        self.assertEqual(manager.temperature, 0.9)
        self.assertEqual(manager.top_k, 80)
        self.assertEqual(manager.top_p, 0.95)
        self.assertEqual(manager.repetition_penalty, 1.2)

    def test_an_empty_evaluation_answer_stays_empty(self):
        manager = ChatManager()
        backend = StubBackend("")
        done, errors = self.run_case(
            manager,
            backend,
            {
                "system_prompt": EVAL_SYSTEM_PROMPT,
                "sampling": EVAL_SAMPLING,
                "max_tokens": EVAL_MAX_TOKENS,
            },
        )

        self.assertEqual(errors, [])
        # A stored case must show what the model actually produced, not a
        # canned "the model returned nothing" explanation.
        self.assertEqual(done, [""])

    def test_an_ordinary_turn_still_uses_the_profile_and_history(self):
        manager = ChatManager()
        manager.history = [{"role": "user", "content": "Earlier question"}]
        manager.system_prompt = "keep me"
        manager.profile_base = ""

        backend = StubBackend("42")
        done, errors = self.run_case(manager, backend, None)

        self.assertEqual(errors, [])
        self.assertEqual(done, ["42"])
        call = backend.calls[0]
        self.assertIn("keep me", call["system_prompt"])
        self.assertEqual(len(call["messages"]), 2)
        self.assertEqual(len(manager.history), 3)
        self.assertEqual(manager.history[1]["role"], "user")
        self.assertEqual(
            manager.history[1]["content"], "What is the capital of France?"
        )
        self.assertEqual(manager.history[-1]["role"], "assistant")
        self.assertEqual(manager.history[-1]["content"], "42")


if __name__ == "__main__":
    unittest.main()
