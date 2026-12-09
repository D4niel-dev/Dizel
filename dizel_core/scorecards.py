"""Local scorecards for checkpoint evaluations.

A card is only shown while the file it describes is unchanged: the size and
mtime it was measured at are stored beside it, and a modified checkpoint
invalidates the badge instead of advertising a stale result.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_DATA_ROOT = os.path.expanduser(
    os.environ.get("DIZEL_DATA_DIR") or os.path.join(_ROOT, "data")
)
SCORECARDS_DIR = os.path.join(_DATA_ROOT, "scorecards")


# A provider model has no file to fingerprint. Its card is keyed by
# "provider:<slug>/<model>" instead, and freshness is not a question — there is
# nothing on disk that can change behind the card.
PROVIDER_PREFIX = "provider:"


def provider_key(slug: str, model: str) -> str:
    return f"{PROVIDER_PREFIX}{slug}/{model}"


def is_provider_key(path: str) -> bool:
    return str(path).startswith(PROVIDER_PREFIX)


def variant_key(path: str, mode: str) -> str:
    """A separate card for each mode, without pretending it is a new file."""
    return f"{path}#mode:{mode}" if mode else path


def split_variant(path: str) -> tuple:
    """Return (real target, mode suffix) for a possibly mode-keyed card."""
    raw = str(path)
    if "#mode:" in raw:
        base, mode = raw.split("#mode:", 1)
        return base, mode
    return raw, ""


def fingerprint(path: str) -> str:
    normalized = os.path.normcase(os.path.abspath(path))
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def _card_path(path: str) -> str:
    return os.path.join(SCORECARDS_DIR, f"{fingerprint(path)}.json")


def save(path: str, card: dict) -> dict:
    """Store a card for `path`, stamping it with the file it measured."""
    base, mode = split_variant(path)
    if is_provider_key(base):
        record = dict(card)
        record.update(
            {
                "path": path,
                "name": path[len(PROVIDER_PREFIX):],
                "size": 0,
                "mtime": 0,
                "fingerprint": fingerprint(path),
            }
        )
        os.makedirs(SCORECARDS_DIR, exist_ok=True)
        with open(_card_path(path), "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False)
        return record

    # A mode variant describes the same file; its freshness is the file's.
    resolved = os.path.abspath(base)
    stat = os.stat(resolved)
    record = dict(card)
    record.update(
        {
            # Keep the full variant key: the file is stored under its hash and
            # `all_scorecards` uses this field to name the card in the UI.
            "path": path,
            "name": os.path.basename(resolved),
            "size": int(stat.st_size),
            "mtime": int(stat.st_mtime),
            "fingerprint": fingerprint(path),
        }
    )
    os.makedirs(SCORECARDS_DIR, exist_ok=True)
    with open(_card_path(path), "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    return record


def load(path: str, fresh: bool = True) -> Optional[dict]:
    """The card for `path`, or None when missing, unreadable, or stale."""
    resolved = os.path.abspath(path)
    try:
        with open(_card_path(path), encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    base, _mode = split_variant(path)
    if fresh and not is_provider_key(base):
        try:
            stat = os.stat(os.path.abspath(base))
        except OSError:
            return None
        if int(stat.st_size) != record.get("size") or int(stat.st_mtime) != record.get(
            "mtime"
        ):
            return None
    return record


def summary(card: dict) -> dict:
    """The subset the model switcher and compact reports need."""
    keys = (
        "passed",
        "total",
        "pass_rate",
        "avg_score",
        "tok_per_s",
        "evaluated_at",
        "by_category",
        # The badge is only meaningful within one protocol; the version lets
        # the client label a card instead of comparing v2 with v3.
        "suite_version",
    )
    return {key: card.get(key) for key in keys}


def report(card: dict) -> str:
    """A plain-text report for panels and the CLI."""
    name = card.get("name") or card.get("checkpoint") or "checkpoint"
    passed = card.get("passed", 0)
    total = card.get("total", 0)
    avg = float(card.get("avg_score") or 0)
    speed = float(card.get("tok_per_s") or 0)
    lines = [
        f"Scorecard — {name}",
        "",
        f"{passed} / {total} cases passed · avg {avg:.2f}",
        f"speed ~{speed:.1f} tok/s · evaluated {card.get('evaluated_at', 'unknown')}",
        "",
        "By category:",
    ]
    for category, score in sorted((card.get("by_category") or {}).items()):
        lines.append(f"  {category:<20} {float(score):.2f}")
    return "\n".join(lines)
