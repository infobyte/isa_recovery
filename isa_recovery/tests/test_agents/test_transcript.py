"""Tests for agents.transcript — TranscriptWriter event handler."""

from pathlib import Path

from agents.events import (
    AgentEndEvent,
    AgentStartEvent,
    LLMRequestEvent,
    LLMResponseEvent,
    RateLimitEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from agents.transcript import TranscriptWriter


class TestTranscriptWriter:
    def test_creates_conversations_dir(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        assert (tmp_path / "conversations").is_dir()

    def test_full_lifecycle_writes_file(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        tw(AgentStartEvent(agent="text_interpreter", iteration=1))
        tw(LLMRequestEvent(step=0, message_count=2, context_preview="some context"))
        tw(LLMResponseEvent(text_preview="response", tool_call_count=1, is_final=False))
        tw(ToolCallEvent(tool_name="get_samples", args_preview='{"n": 5}'))
        tw(ToolResultEvent(tool_name="get_samples", result_preview="[...]", is_error=False))
        tw(LLMResponseEvent(text_preview="final answer", tool_call_count=0, is_final=True))
        tw(AgentEndEvent(agent="text_interpreter", iteration=1))

        out = tmp_path / "conversations" / "text_interpreter_iter1.md"
        assert out.is_file()
        content = out.read_text()
        assert "# text_interpreter" in content
        assert "LLM Request" in content
        assert "some context" in content
        assert "LLM Response (1 tool calls)" in content
        assert "LLM Response (FINAL)" in content
        assert "Tool Call: `get_samples`" in content
        assert "Tool Result: `get_samples` [OK]" in content

    def test_tool_result_error_marker(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        tw(AgentStartEvent(agent="bit_interpreter", iteration=2))
        tw(ToolResultEvent(tool_name="diff_bits", result_preview="error msg", is_error=True))
        tw(AgentEndEvent(agent="bit_interpreter", iteration=2))

        content = (tmp_path / "conversations" / "bit_interpreter_iter2.md").read_text()
        assert "[ERROR]" in content

    def test_rate_limit_event(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        tw(AgentStartEvent(agent="supervisor", iteration=3))
        tw(RateLimitEvent(wait_seconds=65, attempt=1, max_attempts=4))
        tw(AgentEndEvent(agent="supervisor", iteration=3))

        content = (tmp_path / "conversations" / "supervisor_iter3.md").read_text()
        assert "Rate limited" in content
        assert "65s" in content
        assert "1/4" in content

    def test_no_context_preview_omits_block(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        tw(AgentStartEvent(agent="test", iteration=0))
        tw(LLMRequestEvent(step=0, message_count=1, context_preview=""))
        tw(AgentEndEvent(agent="test", iteration=0))

        content = (tmp_path / "conversations" / "test_iter0.md").read_text()
        assert "```" not in content

    def test_no_text_preview_omits_block(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        tw(AgentStartEvent(agent="test", iteration=0))
        tw(LLMResponseEvent(text_preview="", tool_call_count=0, is_final=True))
        tw(AgentEndEvent(agent="test", iteration=0))

        content = (tmp_path / "conversations" / "test_iter0.md").read_text()
        assert "```" not in content

    def test_no_args_preview_omits_block(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        tw(AgentStartEvent(agent="test", iteration=0))
        tw(ToolCallEvent(tool_name="search_kb", args_preview=""))
        tw(AgentEndEvent(agent="test", iteration=0))

        content = (tmp_path / "conversations" / "test_iter0.md").read_text()
        assert "```json" not in content

    def test_no_result_preview_omits_block(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        tw(AgentStartEvent(agent="test", iteration=0))
        tw(ToolResultEvent(tool_name="search_kb", result_preview="", is_error=False))
        tw(AgentEndEvent(agent="test", iteration=0))

        content = (tmp_path / "conversations" / "test_iter0.md").read_text()
        # Should have OK marker but no code block
        assert "[OK]" in content
        assert "```\n\n```" not in content

    def test_flush_empty_is_noop(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        tw._flush()
        # No files created
        assert list((tmp_path / "conversations").iterdir()) == []

    def test_multiple_agents(self, tmp_path):
        tw = TranscriptWriter(tmp_path)
        # First agent
        tw(AgentStartEvent(agent="a", iteration=1))
        tw(AgentEndEvent(agent="a", iteration=1))
        # Second agent
        tw(AgentStartEvent(agent="b", iteration=1))
        tw(AgentEndEvent(agent="b", iteration=1))

        assert (tmp_path / "conversations" / "a_iter1.md").is_file()
        assert (tmp_path / "conversations" / "b_iter1.md").is_file()
