"""Snapshots of the file a preview is showing.

Canvas and Artifacts keep versions of what you are looking at. A local dev
preview has no document model, so the honest equivalent is the source file:
each time a preview starts, the page it opens is saved as a revision. The Code
tab can then step back through them without a git history.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PREVIEWS_DIR = Path(__file__).resolve().parent.parent / "data" / "previews"
MAX_VERSIONS = 20


def _key(root: str, path: str) -> str:
    raw = f"{Path(root).resolve()}|{path}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _dir(root: str, path: str) -> Path:
    directory = PREVIEWS_DIR / _key(root, path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _files(root: str, path: str) -> List[Path]:
    directory = _dir(root, path)
    return sorted(directory.glob("*.json"), reverse=True)


def snapshot(root: str, path: str, text: str) -> Optional[Dict[str, Any]]:
    """Save one revision, skipping an identical tail."""
    if not text:
        return None
    existing = _files(root, path)
    if existing:
        try:
            last = json.loads(existing[0].read_text(encoding="utf-8"))
            if last.get("text") == text:
                return None
        except Exception:
            pass
    stamp = int(time.time() * 1000)
    ident = f"{stamp}"
    record = {"id": ident, "path": path, "saved": stamp, "text": text}
    _dir(root, path).joinpath(f"{ident}.json").write_text(
        json.dumps(record, ensure_ascii=False), encoding="utf-8"
    )
    for stale in _files(root, path)[MAX_VERSIONS:]:
        try:
            stale.unlink()
        except OSError:
            pass
    return {"id": ident, "saved": stamp, "bytes": len(text)}


def list_versions(root: str, path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for file in _files(root, path):
        try:
            record = json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            continue
        items.append(
            {
                "id": str(record.get("id") or file.stem),
                "saved": int(record.get("saved") or 0),
                "bytes": len(str(record.get("text") or "")),
            }
        )
    return items[:MAX_VERSIONS]


def read_version(root: str, path: str, ident: str) -> Optional[Dict[str, Any]]:
    for file in _files(root, path):
        if file.stem != ident:
            continue
        try:
            record = json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            return None
        return {
            "id": ident,
            "path": str(record.get("path") or path),
            "saved": int(record.get("saved") or 0),
            "text": str(record.get("text") or ""),
        }
    return None
