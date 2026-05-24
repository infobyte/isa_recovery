"""Tests for agents.error_handler — retry logic and error report creation."""

import pytest

from agents.error_handler import (
    RETRY_BUDGETS,
    create_error_log_entry,
    create_error_report,
    get_max_retries,
    try_with_retries,
)
from agents.state import AgentErrorReport, ErrorLogEntry


class TestRetryBudgets:
    def test_known_types(self):
        assert get_max_retries("malformed_tool_call") == 2
        assert get_max_retries("no_correlation_found") == 0
        assert get_max_retries("coverage_regression") == 0
        assert get_max_retries("sleigh_compilation_error") == 2
        assert get_max_retries("tool_exception") == 1

    def test_unknown_type_uses_default(self):
        assert get_max_retries("some_new_error", config_max=3) == 3

    def test_all_budgets_are_non_negative(self):
        for error_type, budget in RETRY_BUDGETS.items():
            assert budget >= 0, f"{error_type} has negative budget"


class TestCreateErrorReport:
    def test_creates_report(self):
        report = create_error_report(
            agent="pattern_finder",
            iteration=3,
            error_type="insufficient_data",
            error_message="No instructions match target",
            context={"target": "byte_pattern:xx3c"},
            attempts=[{"action": "broadened search", "result": "still empty", "reasoning": "..."}],
            impact="Cannot analyze target group",
            suggested_actions=["Change target"],
        )
        assert isinstance(report, AgentErrorReport)
        assert report.agent == "pattern_finder"
        assert report.iteration == 3
        assert len(report.self_resolution_attempts) == 1


class TestCreateErrorLogEntry:
    def test_creates_entry(self):
        entry = create_error_log_entry(
            agent="disassembler",
            iteration=5,
            error_type="coverage_regression",
            error_message="Coverage dropped from 50% to 45%",
            context={"prev": 0.5, "new": 0.45},
        )
        assert isinstance(entry, ErrorLogEntry)
        assert entry.agent == "disassembler"
        assert entry.timestamp  # should be non-empty
        assert entry.escalated_to_supervisor is False  # default


class TestTryWithRetries:
    def test_success_first_try(self):
        result, attempts = try_with_retries(
            fn=lambda: 42,
            error_type="tool_exception",
            agent="test",
            iteration=1,
            context={},
        )
        assert result == 42
        assert len(attempts) == 0

    def test_success_after_retry(self):
        call_count = 0

        def flaky(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise ValueError("transient error")
            return "ok"

        result, attempts = try_with_retries(
            fn=flaky,
            error_type="tool_exception",  # budget = 1
            agent="test",
            iteration=1,
            context={},
        )
        assert result == "ok"
        assert len(attempts) == 1  # 1 failed attempt before success

    def test_exhausted_retries(self):
        def always_fail(**kwargs):
            raise ValueError("permanent error")

        with pytest.raises(ValueError, match="permanent"):
            try_with_retries(
                fn=always_fail,
                error_type="tool_exception",  # budget = 1
                agent="test",
                iteration=1,
                context={},
            )

    def test_zero_retry_budget(self):
        """Error types with 0 retries should fail immediately."""
        with pytest.raises(ValueError):
            try_with_retries(
                fn=lambda: (_ for _ in ()).throw(ValueError("no retry")),
                error_type="no_correlation_found",  # budget = 0
                agent="test",
                iteration=1,
                context={},
            )

    def test_vary_fn_called_on_retry(self):
        calls = []

        def fn(**kwargs):
            calls.append(kwargs)
            if len(calls) < 3:
                raise ValueError("fail")
            return "ok"

        result, attempts = try_with_retries(
            fn=fn,
            error_type="malformed_tool_call",  # budget = 2
            agent="test",
            iteration=1,
            context={},
            vary_fn=lambda attempt_num: {"variation": attempt_num},
        )
        assert result == "ok"
        assert len(attempts) == 2
        # First call has no kwargs, retries get vary_fn kwargs
        assert calls[1] == {"variation": 1}
        assert calls[2] == {"variation": 2}
