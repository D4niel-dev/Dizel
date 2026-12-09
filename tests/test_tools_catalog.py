from dizel_core import tools


def _external(name: str):
    return tools.Tool(name, "read a file", {"path": "string"}, lambda path: f"read {path}")


def test_catalog_includes_external_and_executes(monkeypatch):
    # Compact mode is a user setting; a unit test must not depend on it.
    monkeypatch.setattr(tools, "compact_enabled", lambda: False)
    tools.set_external({"fs__read": _external("fs__read")})
    try:
        assert "fs__read" in tools.catalog()
        assert tools.execute({"name": "fs__read", "args": {"path": "x"}}) == "read x"
        assert "fs__read" in tools.prompt_block()
    finally:
        tools.set_external({})


def test_builtin_wins_name_collision():
    tools.set_external({"read_file": _external("read_file")})
    try:
        assert tools.catalog()["read_file"].description != "read a file"
    finally:
        tools.set_external({})


def test_cleared_external_disappears():
    tools.set_external({"x__y": _external("x__y")})
    tools.set_external({})
    assert "x__y" not in tools.catalog()

def test_spawn_is_only_advertised_when_a_delegate_exists():
    assert "spawn_agent" not in tools.prompt_block(allow_writes=True)
    assert "spawn_agent" in tools.prompt_block(allow_writes=True, allow_delegate=True)

def test_run_command_failures_are_marked_failed_but_output_is_not():
    assert not tools.outcome_failed(
        "run_command", "[run_command] powershell · exit 0\nhello"
    )
    assert tools.outcome_failed("run_command", "[run_command] Run cancelled.")
    assert tools.outcome_failed(
        "run_command", "[run_command] The Agent terminal is busy with another command."
    )
    assert tools.outcome_failed("run_command", "[run_command] Timed out after 30s.")

def test_command_is_only_advertised_to_a_surface_that_can_approve_it():
    assert "run_command" not in tools.prompt_block(allow_writes=True)
    assert "run_command" in tools.prompt_block(allow_writes=True, allow_command=True)


def test_preview_is_described_as_a_live_app_surface(monkeypatch):
    monkeypatch.setattr(tools, "compact_enabled", lambda: False)
    no_command = tools.prompt_block(allow_writes=True)
    # Match the tool tag, not the word: the two read-only preview-version tools
    # carry "preview" in their names and are advertised on every surface.
    assert 'name="preview"' not in no_command
    assert "live app surface" not in no_command

    prompt = tools.prompt_block(allow_writes=True, allow_command=True)
    assert 'name="preview"' in prompt
    assert "live app surface, not a screenshot" in prompt
    assert "game, notebook, documentation site, or internal tool" in prompt
