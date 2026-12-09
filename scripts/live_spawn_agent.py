"""Drive a real sub-agent against the local Ollama daemon.

Not part of the default suite: it needs a running Ollama and a capable model,
so it is run by hand when someone asks "does spawn_agent actually work?".
Usage:

    python scripts/live_spawn_agent.py [--model qwen2.5-coder:7b]
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

WORKSPACE = Path(tempfile.mkdtemp(prefix="spawn-ws-")).resolve()
CONFIG = Path(tempfile.mkdtemp(prefix="spawn-cfg-")).resolve()
DATA = Path(tempfile.mkdtemp(prefix="spawn-data-")).resolve()
os.environ["DIZEL_CONFIG_DIR"] = str(CONFIG)
os.environ["DIZEL_DATA_DIR"] = str(DATA)

from dizel_core import tools  # noqa: E402  (after the env is set)
from dizel_core.chat_manager import ChatManager  # noqa: E402
from api.services.subagent_service import SubagentService  # noqa: E402


def configure(model: str) -> None:
    (CONFIG / "settings.json").write_text(
        json.dumps(
            {
                "api_router": {
                    "provider": "ollama",
                    "model": model,
                    "ollama_url": "http://127.0.0.1:11434",
                },
                "tools": {"compact": True},
                "token_budget": {"hard_output_limit": 0},
            }
        ),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--goal", default="")
    parser.add_argument("--expect", default="hello.txt")
    args = parser.parse_args()

    configure(args.model)
    # The app flips this at boot from settings; a bare ChatManager does not.
    # Without it the child gets no tool prompt and answers with prose claiming
    # the work is done.
    tools.set_enabled(True)
    tools.set_project_root(WORKSPACE)

    manager = ChatManager()
    manager.reload_provider()
    print(f"provider: {manager.active_provider_slug} · model: {manager.active_api_model}")
    print(f"ready: {getattr(manager, 'is_ready', None)}")
    print(f"workspace: {WORKSPACE}\n")

    events: list[str] = []

    def emit(payload: dict) -> None:
        kind = payload.get("type") or payload.get("status") or "?"
        events.append(str(kind))

    def approve(*_args, **_kwargs) -> bool:
        return True

    goal = args.goal or (
        "Create a file named hello.txt in the workspace containing exactly the word "
        "hello. Then report the file you created and its contents."
    )
    started = time.time()
    outcome = SubagentService.spawn(
        {"goal": goal, "title": (args.expect or "Sub-agent task").replace(".txt", "")},
        parent_manager=manager,
        parent_task_id="",
        workspace=str(WORKSPACE),
        autonomy="auto",
        emit=emit,
        approve=approve,
    )

    print("spawn returned:", outcome.splitlines()[0][:160])

    target = WORKSPACE / args.expect
    deadline = time.time() + args.timeout
    while time.time() < deadline and not target.exists():
        time.sleep(1.0)

    elapsed = time.time() - started
    print(f"\nelapsed: {elapsed:.1f}s · events: {len(events)}")
    if target.exists():
        print("FILE WRITTEN:", repr(target.read_text(encoding="utf-8")[:120]))
        return 0
    print("NO FILE. spawn outcome:\n", outcome[:1200])
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
