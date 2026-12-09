import json

from dizel_core import history_manager
from api.services.memory_service import MemoryService


def _write_session(monkeypatch, tmp_path, session_id, messages, **extra):
    history_dir = tmp_path / "history"
    history_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(history_manager, "HISTORY_DIR", str(history_dir))
    data = {
        "id": session_id,
        "title": f"Session {session_id}",
        "title_auto": False,
        "created": "2026-11-24T12:00:00",
        "messages": messages,
        **extra,
    }
    (history_dir / f"{session_id}.json").write_text(
        json.dumps(data), encoding="utf-8"
    )
    return data


def test_list_sessions_adds_last_assistant_summary(monkeypatch, tmp_path):
    _write_session(
        monkeypatch,
        tmp_path,
        "one",
        [
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Next question"},
            {"role": "assistant", "content": "  Final\n answer   here  "},
        ],
    )
    entry = history_manager.list_sessions()[0]
    assert entry["recent_summary"] == "Final answer here"


def test_recent_summary_uses_exact_ninety_character_contract(monkeypatch, tmp_path):
    text = "x" * 95
    _write_session(
        monkeypatch,
        tmp_path,
        "long",
        [{"role": "assistant", "content": text}],
    )
    entry = history_manager.list_sessions()[0]
    assert entry["recent_summary"] == "x" * 87 + "…"


def test_recent_summary_falls_back_to_preview_without_assistant(monkeypatch, tmp_path):
    _write_session(
        monkeypatch,
        tmp_path,
        "fallback",
        [{"role": "user", "content": "Only a user turn"}],
    )
    entry = history_manager.list_sessions()[0]
    assert entry["recent_summary"] == ""


def test_memory_recent_does_not_reopen_sessions(monkeypatch, tmp_path):
    _write_session(
        monkeypatch,
        tmp_path,
        "one",
        [{"role": "assistant", "content": "The final answer"}],
    )

    def fail_load(_session_id):
        raise AssertionError("recent() must not reopen session JSON")

    monkeypatch.setattr(history_manager, "load_session", fail_load)
    assert MemoryService.recent() == [
        {
            "id": "one",
            "title": "Session one",
            "summary": "The final answer",
            "created": "2026-11-24T12:00:00",
        }
    ]
