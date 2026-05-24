"""Tests for v4 PipelineState and supporting types."""

from agents.state import (
    AgentErrorReport,
    ErrorLogEntry,
    PipelineState,
    append_logs,
    merge_dicts,
)


class TestMergeDicts:
    def test_merges_new_keys(self):
        assert merge_dicts({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}

    def test_overwrites_existing_keys(self):
        assert merge_dicts({"a": 1}, {"a": 2}) == {"a": 2}

    def test_empty_new(self):
        assert merge_dicts({"a": 1}, {}) == {"a": 1}

    def test_empty_current(self):
        assert merge_dicts({}, {"a": 1}) == {"a": 1}


class TestAppendLogs:
    def test_appends(self):
        assert append_logs([1, 2], [3, 4]) == [1, 2, 3, 4]

    def test_empty_new(self):
        assert append_logs([1], []) == [1]

    def test_empty_current(self):
        assert append_logs([], [1]) == [1]


class TestPipelineState:
    def test_is_typed_dict(self):
        assert hasattr(PipelineState, "__annotations__")
        assert hasattr(PipelineState, "__optional_keys__")

    def test_total_false(self):
        assert len(PipelineState.__required_keys__) == 0
        assert len(PipelineState.__optional_keys__) > 0

    def test_partial_update(self):
        state = PipelineState(iteration=0, coverage=0.0)
        assert state["iteration"] == 0

    def test_expected_fields(self):
        hints = PipelineState.__annotations__
        expected = {
            "instructions", "endianness",
            "clusters", "text_analyses", "bit_mappings", "knowledge",
            "iteration", "current_cluster",
            "supervisor_decision", "correction_target", "correction_feedback",
            "coverage",
            "agent_logs", "iteration_summaries",
            "error_log",
            "error_resolution", "retry_target", "active_error",
        }
        assert expected.issubset(set(hints.keys()))


class TestAgentErrorReport:
    def test_construction(self):
        r = AgentErrorReport(
            agent="text_interpreter",
            iteration=1,
            error_type="parse_failure",
            error_message="Could not parse",
            context={"cluster": "c_2b_000"},
            self_resolution_attempts=[{"attempt": "retry"}],
            impact="cluster skipped",
            suggested_actions=["retry with simpler prompt"],
        )
        assert r.agent == "text_interpreter"
        assert r.error_type == "parse_failure"


class TestErrorLogEntry:
    def test_defaults(self):
        e = ErrorLogEntry(
            timestamp="2024-01-01",
            iteration=0,
            agent="bootstrap",
            error_type="test",
            error_message="test",
            context={},
        )
        assert e.escalated_to_supervisor is False
        assert e.resolution == ""
        assert e.self_resolution_attempts == []

    def test_full_lifecycle(self):
        e = ErrorLogEntry(
            timestamp="2024-01-01",
            iteration=1,
            agent="bit_interpreter",
            error_type="correlation_error",
            error_message="No correlation",
            context={},
            escalated_to_supervisor=True,
            supervisor_analysis="retry",
            resolution="Fixed",
            resolution_successful=True,
            time_to_resolve_seconds=5.0,
        )
        assert e.escalated_to_supervisor is True
        assert e.resolution_successful is True
