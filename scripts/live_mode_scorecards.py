"""Run every scorecard mode through the real HTTP API and compare the cards.

    python scripts/live_mode_scorecards.py --model lfm3-omni:latest
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

CFG = Path(tempfile.mkdtemp(prefix="mode-cfg-"))
DATA = Path(tempfile.mkdtemp(prefix="mode-data-"))
os.environ["DIZEL_CONFIG_DIR"] = str(CFG)
os.environ["DIZEL_DATA_DIR"] = str(DATA)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="lfm3-omni:latest")
    parser.add_argument("--modes", default=",fast,turbo,ultrafast,coding,planning,thinking-deep")
    args = parser.parse_args()

    (CFG / "settings.json").write_text(
        json.dumps(
            {
                "api_router": {
                    "provider": "ollama",
                    "model": args.model,
                    "ollama_url": "http://127.0.0.1:11434",
                }
            }
        ),
        encoding="utf-8",
    )

    from fastapi.testclient import TestClient

    from api.main import app

    client = TestClient(app)
    rows = []

    for mode in [part.strip() for part in args.modes.split(",") if part.strip() or part == ""]:
        started = time.time()
        response = client.post(
            "/api/models/scorecard/run",
            json={"provider": "ollama", "model": args.model, "mode": mode},
        )
        if response.status_code != 200:
            print(f"{mode or 'core':14} HTTP {response.status_code} {response.text[:120]}")
            continue
        body = response.json()
        if not body.get("started"):
            print(f"{mode or 'core':14} not started: {body.get('error')}")
            continue

        state = {}
        for _ in range(1200):
            state = client.get("/api/models/scorecard/run").json()
            if not state.get("running"):
                break
            time.sleep(0.25)

        card = state.get("scorecard") or {}
        key = state.get("path", "")
        full = client.get("/api/models/scorecard", params={"path": key}).json() or {}
        settings = full.get("eval_settings") or {}
        cases = full.get("cases") or []
        avg_chars = round(
            sum(len(str(c.get("actual") or "")) for c in cases) / max(1, len(cases))
        )
        rows.append(
            {
                "mode": mode or "core",
                "total": card.get("total"),
                "passed": card.get("passed"),
                "max_tokens": settings.get("max_tokens"),
                "temp": (settings.get("sampling") or {}).get("temperature"),
                "suite": full.get("suite"),
                "avg_chars": avg_chars,
                "prompt_head": (settings.get("system_prompt") or "")[-90:],
                "seconds": round(time.time() - started, 1),
                "error": state.get("error"),
            }
        )
        print(
            f"{mode or 'core':14} {card.get('passed')}/{card.get('total')} "
            f"max_tokens={settings.get('max_tokens')} temp={rows[-1]['temp']} "
            f"avg_chars={avg_chars} "
            f"{rows[-1]['seconds']}s"
        )
        if rows[-1]["error"]:
            print("   error:", str(rows[-1]["error"])[:160])

    print("\n--- prompts actually sent ---")
    for row in rows:
        print(f"{row['mode']:14} …{row['prompt_head']}")
    (Path("logs") / "mode-scorecards.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
