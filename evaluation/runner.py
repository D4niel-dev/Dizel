"""
evaluation/runner.py — Run benchmarks against checkpoints.

Loads eval cases, executes them against agent handlers,
and produces scored EvalRun results.
"""

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from .schema import EvalCase, EvalCategory, EvalRun
from .scorer import Scorer


# Agent handler: takes prompt string, returns response string
EvalHandler = Callable[[str], str]

# The pinned core suite is exactly these files, in this order. A benchmark
# dropped into the directory for local experiments must not silently change
# what a suite-versioned card means; add a file here only as part of a
# deliberate suite-version bump.
#
# core_benchmarks*.json are curated; real_benchmarks.json holds the MMLU /
# GSM8K / ARC / HumanEval picks and the mode-tagged cases; public_benchmarks.json
# holds additional pinned test rows from those datasets plus bAbI story-recall
# cases (provenance in each case's metadata.source).
CORE_BENCHMARK_FILES = (
    "core_benchmarks.json",
    "core_benchmarks_extra.json",
    "real_benchmarks.json",
    "public_benchmarks.json",
)


class EvalRunner:
    """Loads and runs evaluation benchmarks."""

    def __init__(self, benchmarks_dir: Optional[str] = None):
        self._benchmarks_dir = benchmarks_dir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "benchmarks"
        )
        self._scorer = Scorer()

    def load_cases(
        self,
        category: Optional[EvalCategory] = None,
        mode: str = "",
    ) -> List[EvalCase]:
        """Load eval cases from the benchmarks directory."""
        cases = []
        if not os.path.isdir(self._benchmarks_dir):
            return cases

        # The core suite is the pinned file set; mode suites are deliberately
        # separate and may draw their tagged cases from any benchmark file.
        filenames = (
            [name for name in os.listdir(self._benchmarks_dir) if name.endswith(".json")]
            if mode
            else CORE_BENCHMARK_FILES
        )
        for fname in filenames:
            path = os.path.join(self._benchmarks_dir, fname)
            if not os.path.isfile(path):
                continue
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for item in data:
                    case = EvalCase.from_dict(item)
                    if category is not None and case.category != category:
                        continue
                    if mode and str(case.metadata.get("mode", "")) != mode:
                        continue
                    cases.append(case)
            except (json.JSONDecodeError, KeyError):
                continue
        return cases

    def run(self, handlers: Dict[str, EvalHandler],
            checkpoint: str = "",
            category: Optional[EvalCategory] = None,
            workers: int = 1,
            mode: str = "") -> EvalRun:
        """
        Execute all matching eval cases and return a scored EvalRun.

        `workers` > 1 runs cases concurrently for stateless API providers. Local
        models stay at 1: one set of weights cannot answer two prompts at once.
        Results are collected in case order regardless of completion order.
        """
        cases = self.load_cases(category, mode=mode)
        run = EvalRun(checkpoint=checkpoint)
        pending = [(case, handlers.get(case.agent)) for case in cases]
        pending = [(case, handler) for case, handler in pending if handler]

        def execute(pair):
            case, handler = pair
            start = time.perf_counter()
            try:
                actual = handler(case.prompt)
            except Exception as e:
                actual = f"ERROR: {e}"
            elapsed_ms = (time.perf_counter() - start) * 1000
            return self._scorer.score(case, actual, duration_ms=elapsed_ms)

        if workers > 1 and len(pending) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(workers, len(pending))) as pool:
                for result in pool.map(execute, pending):
                    run.results.append(result)
        else:
            for pair in pending:
                run.results.append(execute(pair))

        run.completed_at = datetime.now(timezone.utc)
        return run

    def run_single(self, case: EvalCase, handler: EvalHandler) -> dict:
        """Run a single case for quick testing."""
        start = time.perf_counter()
        try:
            actual = handler(case.prompt)
        except Exception as e:
            actual = f"ERROR: {e}"
        elapsed_ms = (time.perf_counter() - start) * 1000

        result = self._scorer.score(case, actual, duration_ms=elapsed_ms)
        return result.to_dict()
