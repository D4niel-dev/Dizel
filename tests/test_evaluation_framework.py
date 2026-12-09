"""Regression guards for the modernized evaluation framework.

The scorecard dict is consumed by the sidecar and both clients, so its key set is
part of the contract — this test asserts it rather than assuming it.
"""

from __future__ import annotations

import unittest

from evaluation import Scorer, ScoringMethod, suite
from evaluation.schema import EvalCase, EvalCategory, EvalResult, EvalRun


def _case(scoring=ScoringMethod.CONTAINS, expected="42", weight=1.0, **metadata):
    return EvalCase(
        prompt="p",
        expected=expected,
        category=EvalCategory.REASONING,
        scoring=scoring,
        weight=weight,
        metadata=metadata,
    )


class ScoringTests(unittest.TestCase):
    def test_existing_methods_keep_their_values(self):
        scorer = Scorer()
        self.assertEqual(scorer.score(_case(ScoringMethod.EXACT_MATCH, "42"), "42").score, 1.0)
        self.assertEqual(scorer.score(_case(ScoringMethod.CONTAINS, "42"), "is 42").score, 1.0)
        self.assertEqual(scorer.score(_case(ScoringMethod.SIMILARITY, "abc"), "abc").score, 1.0)
        self.assertAlmostEqual(scorer.score(_case(ScoringMethod.NUMERIC, "42"), "41.9").score, 0.9976, places=4)

    def test_registered_custom_scorer_is_used(self):
        Scorer.register_custom("double_check", lambda case, actual: 1.0 if "ok" in actual else 0.0)
        result = Scorer().score(
            _case(ScoringMethod.CUSTOM, expected="", custom_scorer="double_check"),
            "all ok",
        )
        self.assertEqual(result.score, 1.0)
        self.assertIsNone(result.error)

    def test_unregistered_custom_scorer_is_an_error_not_a_zero(self):
        result = Scorer().score(
            _case(ScoringMethod.CUSTOM, expected="", custom_scorer="missing"), "x"
        )
        self.assertEqual(result.score, 0.0)
        self.assertIn("unregistered", result.error or "")

    def test_manual_no_longer_counts_as_half_a_pass(self):
        result = Scorer().score(_case(ScoringMethod.MANUAL), "whatever")
        self.assertEqual(result.score, 0.0)
        self.assertIn("review", result.error or "")

    def test_multiple_choice_needs_an_announced_letter(self):
        scorer = Scorer()
        mc = lambda expected: _case(ScoringMethod.MULTIPLE_CHOICE, expected)
        self.assertEqual(scorer.score(mc("B"), "B").score, 1.0)
        self.assertEqual(scorer.score(mc("B"), "B. 4").score, 1.0)
        self.assertEqual(scorer.score(mc("B"), "(B) 4").score, 1.0)
        self.assertEqual(scorer.score(mc("B"), "The answer is B.").score, 1.0)
        self.assertEqual(scorer.score(mc("B"), "The answer is C.").score, 0.0)
        # The old `contains` check scored this as a pass because "correct"
        # contains the letter "c".
        self.assertEqual(
            scorer.score(mc("C"), "The correct answer is correct.").score, 0.0
        )

    def test_numeric_accepts_grouping_commas(self):
        result = Scorer().score(_case(ScoringMethod.NUMERIC, "57500"), "57,500")
        self.assertEqual(result.score, 1.0)

    def test_case_weight_is_carried_to_the_result(self):
        result = Scorer().score(_case(weight=2.5), "42")
        self.assertEqual(result.weight, 2.5)


class AggregationTests(unittest.TestCase):
    def test_avg_score_is_weighted_but_pass_rate_is_not(self):
        run = EvalRun(
            results=[
                EvalResult("a", True, 1.0, "", "", "dizel", EvalCategory.REASONING, weight=3.0),
                EvalResult("b", False, 0.0, "", "", "dizel", EvalCategory.REASONING, weight=1.0),
            ]
        )
        self.assertAlmostEqual(run.avg_score, 0.75)
        self.assertEqual(run.pass_rate, 0.5)

    def test_timestamps_are_timezone_aware(self):
        result = Scorer().score(_case(), "42")
        run = EvalRun(results=[result])
        self.assertIsNotNone(result.timestamp.tzinfo)
        self.assertIsNotNone(run.started_at.tzinfo)


class ContractTests(unittest.TestCase):
    def test_core_suite_dict_keys_are_unchanged(self):
        card = suite.run_core_suite(lambda prompt: "answer 42", checkpoint="test")
        self.assertEqual(
            set(card),
            {
                "version", "suite", "suite_version", "checkpoint", "evaluated_at",
                "eval_settings", "total", "passed", "pass_rate", "avg_score",
                "by_category", "tok_per_s", "cases",
            },
        )
        self.assertEqual(card["total"], len(suite.EvalRunner().load_cases()))

    def test_core_suite_ignores_unlisted_benchmark_files(self):
        import json
        import os
        import shutil
        import tempfile

        from evaluation.runner import CORE_BENCHMARK_FILES, EvalRunner

        self.assertEqual(
            CORE_BENCHMARK_FILES,
            (
                "core_benchmarks.json",
                "core_benchmarks_extra.json",
                "real_benchmarks.json",
                "public_benchmarks.json",
            ),
        )
        source = os.path.join(os.path.dirname(suite.__file__), "benchmarks")
        with tempfile.TemporaryDirectory() as tmp:
            for name in CORE_BENCHMARK_FILES:
                shutil.copy(os.path.join(source, name), tmp)
            with open(
                os.path.join(tmp, "experimental.json"), "w", encoding="utf-8"
            ) as handle:
                json.dump(
                    [
                        {
                            "id": "experimental001",
                            "prompt": "p",
                            "expected": "e",
                            "category": "reasoning",
                            "scoring": "contains",
                            "agent": "dizel",
                        }
                    ],
                    handle,
                )
            ids = {case.id for case in EvalRunner(tmp).load_cases()}
        self.assertNotIn("experimental001", ids)
        self.assertIn("mem104", ids)

    def test_core_suite_is_161_pinned_cases(self):
        cases = suite.EvalRunner().load_cases()
        self.assertEqual(len(cases), 161)
        self.assertEqual(len({case.id for case in cases}), 161)

    def test_case_outputs_are_stored_for_review(self):
        card = suite.run_core_suite(lambda prompt: "the answer is 42", checkpoint="t")
        self.assertTrue(card["cases"])
        for case in card["cases"]:
            self.assertEqual(case["actual"], "the answer is 42")
            self.assertIn("expected", case)
            self.assertIn("error", case)

    def test_parallel_run_preserves_case_order(self):
        from evaluation.runner import EvalRunner

        runner = EvalRunner()
        cases = runner.load_cases()
        answers = {case.prompt: case.expected for case in cases}
        run = runner.run(
            {"dizel": lambda prompt: answers.get(prompt, "")}, workers=8
        )
        self.assertEqual([r.case_id for r in run.results], [c.id for c in cases])
        self.assertEqual(run.passed, run.total)

    def test_parallel_run_is_actually_concurrent(self):
        import time

        from evaluation.runner import EvalRunner

        runner = EvalRunner()
        cases = runner.load_cases()
        answers = {case.prompt: case.expected for case in cases}

        def slow(prompt):
            time.sleep(0.02)
            return answers.get(prompt, "")

        started = time.perf_counter()
        serial = runner.run({"dizel": slow}, workers=1)
        serial_elapsed = time.perf_counter() - started

        started = time.perf_counter()
        parallel = runner.run({"dizel": slow}, workers=8)
        parallel_elapsed = time.perf_counter() - started

        self.assertEqual(serial.total, parallel.total)
        self.assertLess(parallel_elapsed, serial_elapsed * 0.6)

    def test_mode_filter_and_mode_suite(self):
        from evaluation import suite
        from evaluation.runner import EvalRunner

        deep = EvalRunner().load_cases(mode="thinking-deep")
        self.assertTrue(deep)
        self.assertTrue(all(c.metadata.get("mode") == "thinking-deep" for c in deep))
        card = suite.run_mode_suite("coding", lambda prompt: "def reverse_string")
        self.assertEqual(card["suite"], "mode-coding")
        self.assertEqual(card["eval_settings"]["mode"], "Coding")
        self.assertEqual(card["total"], len(EvalRunner().load_cases(mode="coding")))

    def test_runner_no_longer_has_the_second_store(self):
        from evaluation.runner import EvalRunner

        self.assertFalse(hasattr(EvalRunner, "save_run"))


if __name__ == "__main__":
    unittest.main()
