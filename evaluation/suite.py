"""Run the fixed core benchmark suite into a stored scorecard record."""

from __future__ import annotations

from datetime import datetime

from .runner import EvalRunner

CORE_SUITE = "core"
# 4: the core set grew from 65 curated cases to 161 cases that include pinned
# MMLU, ARC-Easy, GSM8K and bAbI test rows, and letter/number cases were
# rescored (announced-choice matching instead of a bare substring; numeric
# answers instead of "contains"). Cards from v3 measure a different suite, so
# the version keeps the two from being read as comparable results.
CORE_SUITE_VERSION = 4

# The measurement protocol itself. Every entry point (in-app job, CLI) uses
# these exact values so a v4 card means the same thing no matter what produced
# it. A chat profile, GUI sampling setting, or prior transcript must not leak
# into a comparison between checkpoints.
EVAL_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's request directly."
)
EVAL_SAMPLING = {
    "temperature": 0.2,
    "top_k": 0,
    "top_p": 1.0,
    "repetition_penalty": 1.0,
}
EVAL_MAX_TOKENS = 256
EVAL_SETTINGS = {
    "protocol": "core-v4",
    "system_prompt": EVAL_SYSTEM_PROMPT,
    **EVAL_SAMPLING,
    "max_tokens": EVAL_MAX_TOKENS,
}

# Outputs are stored so a failed case can be inspected instead of guessed at.
_MAX_STORED_OUTPUT = 2000


# Mode runs use the same scoring protocol but a different case set and a
# deliberate profile (speed, planning, coding or max reasoning effort). They are
# stored under their own suite name so they are never read as core-v4 results.
MODE_PROFILES = {
    "fast": {"mode": "Fast", "speed": "fast", "effort": "medium", "label": "Fast"},
    "turbo": {"mode": "Fast", "speed": "turbo", "effort": "medium", "label": "Turbo"},
    "ultrafast": {
        "mode": "Fast", "speed": "ultrafast", "effort": "medium", "label": "Ultrafast",
    },
    "coding": {"mode": "Coding", "speed": "fast", "effort": "medium", "label": "Coding"},
    "planning": {
        "mode": "Planning", "speed": "fast", "effort": "medium", "label": "Planning",
    },
    "thinking-deep": {
        "mode": "Thinking", "speed": "fast", "effort": "deep", "label": "Deep thinking",
    },
}


def mode_overrides(mode: str, model_name: str = "Dizel") -> dict:
    """The request a mode run must send: clause, sampling and reply budget.

    Shared by the in-app job and the CLI so a "planning" card means the same
    thing whichever surface produced it.
    """
    from dataclasses import asdict

    from dizel_core.token_budget import get_model_profile, split_profile_prompt

    profile = MODE_PROFILES[mode]
    resolved = get_model_profile(
        model_name, profile["mode"], profile["effort"], profile["speed"]
    )
    clause = split_profile_prompt(resolved.system_prompt)[1]
    try:
        sampling = asdict(resolved.sampling)
    except TypeError:
        sampling = {}
    return {
        "system_prompt": (
            f"{EVAL_SYSTEM_PROMPT}\n{clause}" if clause else EVAL_SYSTEM_PROMPT
        ),
        "sampling": {**EVAL_SAMPLING, **sampling},
        "max_tokens": max(
            64, int(EVAL_MAX_TOKENS * float(resolved.budget_multiplier or 1.0))
        ),
    }


def _card_from_run(run, checkpoint, settings, suite_name, suite_version):
    tokens = sum(max(1, len(result.actual_output or "") // 4) for result in run.results)
    seconds = sum(result.duration_ms for result in run.results) / 1000.0
    return {
        "version": 1,
        "suite": suite_name,
        "suite_version": suite_version,
        "checkpoint": checkpoint,
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "eval_settings": dict(settings or {}),
        "total": run.total,
        "passed": run.passed,
        "pass_rate": round(run.pass_rate, 4),
        "avg_score": round(run.avg_score, 4),
        "by_category": {
            name: round(score, 4) for name, score in run.scores_by_category().items()
        },
        "tok_per_s": round(tokens / seconds, 1) if seconds else 0.0,
        "cases": [
            {
                "id": result.case_id,
                "category": result.category.value,
                "passed": result.passed,
                "score": result.score,
                "duration_ms": round(result.duration_ms),
                "expected": result.expected_output,
                "actual": (result.actual_output or "")[:_MAX_STORED_OUTPUT],
                "error": result.error,
            }
            for result in run.results
        ],
    }


def run_core_suite(handler, checkpoint: str = "", workers: int = 1, settings=None) -> dict:
    """Score `handler(prompt) -> text` over the core suite under the pinned protocol."""
    runner = EvalRunner()
    run = runner.run({"dizel": handler}, checkpoint=checkpoint, workers=workers)
    return _card_from_run(
        run,
        checkpoint,
        EVAL_SETTINGS if settings is None else settings,
        CORE_SUITE,
        CORE_SUITE_VERSION,
    )


def run_mode_suite(
    mode: str,
    handler,
    checkpoint: str = "",
    workers: int = 1,
) -> dict:
    """Score the cases tagged for `mode`, under that mode's explicit profile."""
    profile = MODE_PROFILES.get(mode)
    if profile is None:
        raise ValueError(f"Unknown evaluation mode: {mode}")
    runner = EvalRunner()
    run = runner.run(
        {"dizel": handler}, checkpoint=checkpoint, workers=workers, mode=mode
    )
    settings = {
        **EVAL_SETTINGS,
        "protocol": f"mode-{mode}-v1",
        "suite": f"mode-{mode}",
        **profile,
    }
    return _card_from_run(run, checkpoint, settings, f"mode-{mode}", 1)
