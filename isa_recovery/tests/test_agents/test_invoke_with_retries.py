"""Tests for invoke_with_retries in agents/base.py."""

from unittest.mock import MagicMock, patch

import pytest

from agents.base import invoke_with_retries
from agents.config import ModelConfig, PipelineConfig, ProjectConfig


def _make_config(temperature=0.0):
    return PipelineConfig(
        project=ProjectConfig(name="t", assembly_path="a"),
        model=ModelConfig(temperature=temperature),
    )


class TestInvokeWithRetries:
    @patch("agents.base.invoke_agent_loop")
    def test_success_first_try(self, mock_loop):
        mock_loop.return_value = ("ok", [])
        result = invoke_with_retries("sys", "ctx", [], _make_config(), "agent", 0)
        assert result == ("ok", [])
        mock_loop.assert_called_once()

    @patch("agents.base.invoke_agent_loop")
    def test_retries_on_failure(self, mock_loop):
        mock_loop.side_effect = [RuntimeError("boom"), ("recovered", [{"t": 1}])]
        result = invoke_with_retries(
            "sys", "ctx", [], _make_config(), "agent", 0,
            error_type="tool_exception",  # budget = 1 retry
        )
        assert result == ("recovered", [{"t": 1}])
        assert mock_loop.call_count == 2

    @patch("agents.base.invoke_agent_loop")
    def test_temperature_increases_on_retry(self, mock_loop):
        config = _make_config(temperature=0.2)
        mock_loop.side_effect = [RuntimeError("fail"), ("ok", [])]
        invoke_with_retries("sys", "ctx", [], config, "agent", 0, error_type="tool_exception")
        # Second call should use varied config with higher temperature
        _, kwargs = mock_loop.call_args_list[1]
        # The vary_fn passes config as a keyword arg; invoke_agent_loop receives it positionally
        # Check that the second call's config has bumped temperature
        second_call_config = mock_loop.call_args_list[1][0][3]  # 4th positional arg
        assert second_call_config.model.temperature == pytest.approx(0.3)

    @patch("agents.base.invoke_agent_loop")
    def test_temperature_capped_at_1(self, mock_loop):
        config = _make_config(temperature=0.95)
        # malformed_tool_call has budget=2 → 3 attempts
        mock_loop.side_effect = [RuntimeError("1"), RuntimeError("2"), ("ok", [])]
        invoke_with_retries(
            "sys", "ctx", [], config, "agent", 0,
            error_type="malformed_tool_call",
        )
        last_config = mock_loop.call_args_list[2][0][3]
        assert last_config.model.temperature <= 1.0

    @patch("agents.base.invoke_agent_loop")
    def test_exhausted_retries_raises(self, mock_loop):
        mock_loop.side_effect = RuntimeError("permanent")
        with pytest.raises(RuntimeError, match="permanent"):
            invoke_with_retries(
                "sys", "ctx", [], _make_config(), "agent", 0,
                error_type="no_correlation_found",  # budget = 0, no retries
            )

    @patch("agents.base.invoke_agent_loop")
    def test_zero_budget_no_retry(self, mock_loop):
        mock_loop.side_effect = RuntimeError("fail")
        with pytest.raises(RuntimeError):
            invoke_with_retries(
                "sys", "ctx", [], _make_config(), "agent", 0,
                error_type="coverage_regression",  # budget = 0
            )
        assert mock_loop.call_count == 1
