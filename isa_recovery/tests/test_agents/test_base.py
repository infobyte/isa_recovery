"""Tests for agents.base — shared agent invocation utilities."""

from agents.base import load_prompt, make_log_entry, parse_json_from_response


class TestLoadPrompt:
    def test_loads_supervisor(self):
        prompt = load_prompt("supervisor")
        assert "Supervisor" in prompt
        assert "continue" in prompt

    def test_loads_all_prompts(self):
        for name in ["supervisor", "text_interpreter", "bit_interpreter",
                      "knowledge_manager"]:
            prompt = load_prompt(name)
            assert len(prompt) > 100, f"{name} prompt too short"

    def test_substitution(self):
        prompt = load_prompt("supervisor", CUSTOM_KEY="TEST_VALUE")
        # Substitution works (even if key doesn't exist in template, no error)
        assert isinstance(prompt, str)


class TestParseJsonFromResponse:
    def test_fenced_json(self):
        text = 'Some reasoning.\n```json\n{"key": "value"}\n```\nMore text.'
        result = parse_json_from_response(text)
        assert result == {"key": "value"}

    def test_bare_json(self):
        text = '{"decision": "continue", "target": null}'
        result = parse_json_from_response(text)
        assert result == {"decision": "continue", "target": None}

    def test_no_json(self):
        text = "Just some plain text with no JSON."
        result = parse_json_from_response(text)
        assert result is None

    def test_invalid_json(self):
        text = '```json\n{invalid json}\n```'
        result = parse_json_from_response(text)
        assert result is None

    def test_nested_json(self):
        text = '```json\n{"entries": [{"id": "r0", "val": 0}]}\n```'
        result = parse_json_from_response(text)
        assert result["entries"][0]["id"] == "r0"


class TestMakeLogEntry:
    def test_creates_entry(self):
        entry = make_log_entry(
            agent="test_agent",
            iteration=1,
            tools_called=[{"tool": "t1", "args": {}}],
            reasoning="test reasoning",
            knowledge_changes=["[NEW] register:r0"],
            output_summary="1 entry",
        )
        assert entry.agent == "test_agent"
        assert entry.iteration == 1
        assert len(entry.tools_called) == 1
        assert entry.timestamp  # non-empty
