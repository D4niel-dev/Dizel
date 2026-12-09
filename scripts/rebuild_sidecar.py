"""
scripts/rebuild_sidecar.py — regenerate ``<checkpoint>.json`` from the weights.

The sidecar is convenience metadata.  ``--resume`` reads the ``.pt`` and never
opens the JSON, so a lost sidecar never blocks training; it only leaves a
checkpoint whose public metadata is missing or stale.  This rebuilds it from
the metadata already stored inside the checkpoint, without loading the model.

Usage:
    python scripts/rebuild_sidecar.py path/to/checkpoint.pt [more.pt ...]

It is safe to run on a checkpoint that still has its sidecar: the file is
replaced atomically with the values recorded in the checkpoint.
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from training.posttrain_checkpoint_v16 import rebuild_sidecar


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild v1.6 checkpoint JSON sidecars from the weights."
    )
    parser.add_argument(
        "checkpoints",
        nargs="+",
        help="checkpoint .pt files to rebuild sidecars for",
    )
    args = parser.parse_args()

    failed = 0
    for path in args.checkpoints:
        try:
            rebuild_sidecar(path)
        except Exception as exc:  # noqa: BLE001 - report every path, keep going
            print(f"  failed -> {path}: {exc}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
