import json
from unittest import mock

import pytest

import dizel_core.history_manager as history


def test_summary_uses_first_assistant_preview_and_last_nonempty_reply():
    data = {
        "id": "session-1",
        "title": "A useful custom title",
        "title_auto": False,
        "created": "2026-11-24T10:00:00",
        "pinned": True,
        "archived": False,
        "tags": ["work"],
        "messages": [
            {"role": "user", "content": "Explain caching"},
            {"role": "assistant", "content": "First\nreply"},
            {"role": "assistant", "content": "  Final\n answer  "},
            {"role": "assistant", "content": "   "},
        ],
    }

    summary = history.summarize_session(data)

    assert summary == {
        "id": "session-1",
        "title": "A useful custom title",
        "created": "2026-11-24T10:00:00",
        "preview": "First reply",
        "recent_summary": "Final answer",
        "pinned": True,
        "archived": False,
        "tags": ["work"],
    }


def test_recent_summary_uses_gui_whitespace_and_truncation_contract():
    long_reply = "word  " * 30
    data = {
        "id": "session-2",
        "title": "Long reply",
        "title_auto": False,
        "created": "2026-11-24T10:00:00",
        "messages": [{"role": "assistant", "content": long_reply}],
    }
    flat = " ".join(long_reply.split())
    expected = flat[:87].rstrip() + "…" if len(flat) > 90 else flat

    assert history.summarize_session(data)["recent_summary"] == expected


def test_thin_auto_title_is_repaired_without_changing_custom_titles():
    messages = [
        {"role": "user", "content": "Hi!"},
        {"role": "user", "content": "Explain how cache invalidation works"},
        {"role": "assistant", "content": "A cache is invalidated when its source changes."},
    ]
    data = {
        "id": "session-3",
        "title": "Hi!",
        "title_auto": True,
        "created": "2026-11-24T10:00:00",
        "messages": messages,
    }

    assert history.summarize_session(data)["title"] == "Explain how cache invalidation works"
    data["title_auto"] = False
    assert history.summarize_session(data)["title"] == "Hi!"


def test_list_sessions_parses_once_and_sorts_pinned_before_newest(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "HISTORY_DIR", str(tmp_path))
    rows = [
        {
            "id": "newer",
            "title": "Newer",
            "title_auto": False,
            "created": "2026-11-24T12:00:00",
            "messages": [{"role": "assistant", "content": "new"}],
        },
        {
            "id": "pinned",
            "title": "Pinned",
            "title_auto": False,
            "created": "2026-11-20T12:00:00",
            "pinned": True,
            "messages": [{"role": "assistant", "content": "old"}],
        },
    ]
    for index, row in enumerate(rows):
        (tmp_path / f"{index}.json").write_text(json.dumps(row), encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("not history", encoding="utf-8")

    with mock.patch.object(history.json, "load", wraps=history.json.load) as load:
        with mock.patch.object(
            history, "title_from_messages", side_effect=AssertionError("extra message pass")
        ):
            sessions = history.list_sessions()

    assert load.call_count == 2
    assert [row["id"] for row in sessions] == ["pinned", "newer"]
    assert sessions[0]["recent_summary"] == "old"
