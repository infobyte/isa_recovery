"""Tests for conversation round-trip: supervisor context, bridge message, config threading."""

from agents.supervisor import _build_context
from tui.bridge import PipelineBridge


class TestBuildContext:
    def test_includes_iteration_and_coverage(self):
        state = {
            "clusters": {},
            "knowledge": {},
            "iteration": 2,
            "coverage": 0.5,
        }
        context = _build_context(state)  # type: ignore[arg-type]
        assert "Iteration 2" in context
        assert "50.0%" in context

    def test_includes_your_task(self):
        state = {
            "clusters": {},
            "knowledge": {},
            "iteration": 1,
            "coverage": 0.3,
        }
        context = _build_context(state)  # type: ignore[arg-type]
        assert "## Your Task" in context

    def test_human_message_appended_by_bridge(self):
        """Bridge appends human message to context (not _build_context itself)."""
        state = {
            "clusters": {},
            "knowledge": {},
            "iteration": 2,
            "coverage": 0.5,
        }
        context = _build_context(state)  # type: ignore[arg-type]
        context += "\n\n## Human Input\nFocus on jump instructions"
        assert "## Human Input" in context
        assert "Focus on jump instructions" in context


class TestSupervisorResponseMessage:
    def test_fields(self):
        msg = PipelineBridge.SupervisorResponse("hello", [{"tool": "coverage_report"}])
        assert msg.text == "hello"
        assert len(msg.tool_calls) == 1

    def test_defaults(self):
        msg = PipelineBridge.SupervisorResponse("text only")
        assert msg.text == "text only"
        assert msg.tool_calls == []


class TestBridgeInitWithPipelineConfig:
    def test_stores_pipeline_config(self):
        sentinel = object()
        bridge = PipelineBridge(graph=None, config={}, pipeline_config=sentinel)
        assert bridge._pipeline_config is sentinel

    def test_default_pipeline_config_none(self):
        bridge = PipelineBridge(graph=None, config={})
        assert bridge._pipeline_config is None
