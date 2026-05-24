"""Tests for agents.base — invoke_agent_loop, _truncate_messages, invoke_with_retries."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agents.base import (
    _is_token_limit_error,
    _truncate_messages,
    invoke_agent_loop,
    invoke_with_retries,
)
from agents.config import ModelConfig, PipelineConfig, ProjectConfig


# ── _is_token_limit_error ──


class TestIsTokenLimitError:
    def test_detects_input_token_rate_limit(self):
        exc = Exception("rate_limit error: input token limit exceeded")
        assert _is_token_limit_error(exc) is True

    def test_rejects_normal_rate_limit(self):
        exc = Exception("rate_limit: too many requests")
        assert _is_token_limit_error(exc) is False

    def test_rejects_other_errors(self):
        exc = Exception("connection refused")
        assert _is_token_limit_error(exc) is False


# ── _truncate_messages ──


class TestTruncateMessages:
    def test_single_tool_message_no_truncation(self):
        msgs = [
            SystemMessage(content="sys"),
            HumanMessage(content="ctx"),
            ToolMessage(content="x" * 1000, tool_call_id="1"),
        ]
        result = _truncate_messages(msgs, max_chars=50)
        assert result is msgs  # returned unchanged

    def test_truncates_older_tool_messages(self):
        msgs = [
            SystemMessage(content="sys"),
            HumanMessage(content="ctx"),
            ToolMessage(content="A" * 1000, tool_call_id="1"),
            ToolMessage(content="B" * 1000, tool_call_id="2"),
        ]
        result = _truncate_messages(msgs, max_chars=50)
        # First tool message truncated, last kept intact
        assert len(result[2].content) < 200
        assert "truncated" in result[2].content
        assert result[3].content == "B" * 1000

    def test_short_messages_not_truncated(self):
        msgs = [
            SystemMessage(content="sys"),
            ToolMessage(content="short", tool_call_id="1"),
            ToolMessage(content="also short", tool_call_id="2"),
        ]
        result = _truncate_messages(msgs, max_chars=500)
        assert result[1].content == "short"


# ── invoke_agent_loop (mocked LLM) ──


class TestInvokeAgentLoop:
    @pytest.fixture
    def config(self, tmp_path):
        return PipelineConfig(
            project=ProjectConfig(
                name="test",
                assembly_path=str(tmp_path / "asm"),
            ),
        )

    def test_no_tool_calls_returns_text(self, config):
        mock_response = AIMessage(content="Final answer")
        mock_response.tool_calls = []

        with patch("agents.base.ChatAnthropic") as MockChat:
            mock_model = MagicMock()
            MockChat.return_value = mock_model
            mock_model.invoke.return_value = mock_response

            text, log = invoke_agent_loop("system", "context", [], config)
            assert text == "Final answer"
            assert log == []

    def test_tool_call_then_final(self, config):
        tool_response = AIMessage(content="")
        tool_response.tool_calls = [{"name": "my_tool", "args": {"x": 1}, "id": "tc1"}]

        final_response = AIMessage(content="Done")
        final_response.tool_calls = []

        mock_tool = MagicMock()
        mock_tool.name = "my_tool"
        mock_tool.invoke.return_value = "tool result"

        with patch("agents.base.ChatAnthropic") as MockChat:
            mock_model = MagicMock()
            MockChat.return_value = mock_model
            mock_model.bind_tools.return_value = mock_model
            mock_model.invoke.side_effect = [tool_response, final_response]

            text, log = invoke_agent_loop("system", "context", [mock_tool], config)
            assert text == "Done"
            assert len(log) == 1
            assert log[0]["tool"] == "my_tool"

    def test_unknown_tool_returns_error(self, config):
        tool_response = AIMessage(content="")
        tool_response.tool_calls = [{"name": "unknown_tool", "args": {}, "id": "tc1"}]

        final_response = AIMessage(content="ok")
        final_response.tool_calls = []

        with patch("agents.base.ChatAnthropic") as MockChat:
            mock_model = MagicMock()
            MockChat.return_value = mock_model
            mock_model.invoke.side_effect = [tool_response, final_response]

            text, log = invoke_agent_loop("system", "context", [], config)
            assert len(log) == 1
            assert "Unknown tool" in log[0]["result_preview"]

    def test_tool_exception_logged(self, config):
        tool_response = AIMessage(content="")
        tool_response.tool_calls = [{"name": "bad", "args": {}, "id": "tc1"}]

        final_response = AIMessage(content="recovered")
        final_response.tool_calls = []

        mock_tool = MagicMock()
        mock_tool.name = "bad"
        mock_tool.invoke.side_effect = RuntimeError("boom")

        with patch("agents.base.ChatAnthropic") as MockChat:
            mock_model = MagicMock()
            MockChat.return_value = mock_model
            mock_model.bind_tools.return_value = mock_model
            mock_model.invoke.side_effect = [tool_response, final_response]

            text, log = invoke_agent_loop("system", "context", [mock_tool], config)
            assert text == "recovered"
            assert "boom" in log[0]["result_preview"]


# ── invoke_with_retries ──


class TestInvokeWithRetries:
    @pytest.fixture
    def config(self, tmp_path):
        return PipelineConfig(
            project=ProjectConfig(
                name="test",
                assembly_path=str(tmp_path / "asm"),
            ),
        )

    def test_calls_agent_loop_and_emits_events(self, config):
        events = []

        from agents.events import agent_event_callback
        token = agent_event_callback.set(lambda e: events.append(e))

        try:
            with patch("agents.base.invoke_agent_loop", return_value=("result", [])):
                text, log = invoke_with_retries(
                    "sys", "ctx", [], config,
                    agent="test_agent", iteration=1,
                )
                assert text == "result"
        finally:
            agent_event_callback.reset(token)

        # Should have AgentStartEvent and AgentEndEvent
        event_types = [type(e).__name__ for e in events]
        assert "AgentStartEvent" in event_types
        assert "AgentEndEvent" in event_types

    def test_emits_end_event_even_on_failure(self, config):
        events = []

        from agents.events import agent_event_callback
        token = agent_event_callback.set(lambda e: events.append(e))

        try:
            with patch("agents.base.invoke_agent_loop", side_effect=RuntimeError("fail")):
                with pytest.raises(RuntimeError):
                    invoke_with_retries(
                        "sys", "ctx", [], config,
                        agent="test_agent", iteration=1,
                    )
        finally:
            agent_event_callback.reset(token)

        event_types = [type(e).__name__ for e in events]
        assert "AgentEndEvent" in event_types
