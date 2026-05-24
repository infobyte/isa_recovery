"""Tests for agents.logging_config — structured logging setup and domain loggers."""

import logging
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
from agents.logging_config import (
    AgentConversationLogger,
    _ErrorFilter,
    _json_compact,
    log_isa_change,
    log_kb_change,
    log_unknown_rebuild,
    setup_pipeline_logging,
)


class TestErrorFilter:
    def test_passes_error(self):
        f = _ErrorFilter()
        record = logging.LogRecord("test", logging.ERROR, "", 0, "msg", (), None)
        assert f.filter(record) is True

    def test_blocks_warning(self):
        f = _ErrorFilter()
        record = logging.LogRecord("test", logging.WARNING, "", 0, "msg", (), None)
        assert f.filter(record) is False


class TestSetupPipelineLogging:
    def test_creates_log_files(self, tmp_path):
        setup_pipeline_logging(tmp_path, level=logging.DEBUG)
        # Emit something through root logger to flush
        root = logging.getLogger()
        root.info("test message")
        for handler in root.handlers:
            handler.flush()

        assert (tmp_path / "pipeline.log").is_file()
        # errors.log is created (handler exists) even if empty
        assert (tmp_path / "errors.log").is_file()
        assert (tmp_path / "knowledge_base.log").is_file()
        assert (tmp_path / "isa_database.log").is_file()
        assert (tmp_path / "unknown.log").is_file()

    def test_headless_adds_stderr_handler(self, tmp_path):
        setup_pipeline_logging(tmp_path, headless=True)
        root = logging.getLogger()
        handler_types = [type(h).__name__ for h in root.handlers]
        assert "StreamHandler" in handler_types

    def test_domain_loggers_no_propagate(self, tmp_path):
        setup_pipeline_logging(tmp_path)
        for name in ("kb", "isadb", "unknown"):
            lg = logging.getLogger(name)
            assert lg.propagate is False


class TestAgentConversationLogger:
    def test_creates_agents_dir(self, tmp_path):
        acl = AgentConversationLogger(tmp_path)
        assert (tmp_path / "agents").is_dir()

    def test_full_lifecycle(self, tmp_path):
        acl = AgentConversationLogger(tmp_path)
        acl(AgentStartEvent(agent="text_interpreter", iteration=1))
        acl(LLMRequestEvent(step=0, message_count=2, context_preview="ctx"))
        acl(LLMResponseEvent(text_preview="resp", tool_call_count=1, is_final=False))
        acl(ToolCallEvent(tool_name="get_samples", args_preview='{"n": 5}'))
        acl(ToolResultEvent(tool_name="get_samples", result_preview="[...]", is_error=False))
        acl(RateLimitEvent(wait_seconds=30, attempt=1, max_attempts=4))
        acl(LLMResponseEvent(text_preview="final", tool_call_count=0, is_final=True))
        acl(AgentEndEvent(agent="text_interpreter", iteration=1))

        log_file = tmp_path / "agents" / "text_interpreter.log"
        assert log_file.is_file()
        content = log_file.read_text()
        assert "text_interpreter iter=1 started" in content
        assert "LLM_REQUEST" in content
        assert "LLM_RESPONSE" in content
        assert "TOOL_CALL get_samples" in content
        assert "TOOL_RESULT get_samples OK" in content
        assert "RATE_LIMITED" in content
        assert "text_interpreter iter=1 done" in content

    def test_tool_result_error(self, tmp_path):
        acl = AgentConversationLogger(tmp_path)
        acl(AgentStartEvent(agent="test", iteration=0))
        acl(ToolResultEvent(tool_name="compile", result_preview="error!", is_error=True))

        log_file = tmp_path / "agents" / "test.log"
        content = log_file.read_text()
        assert "ERROR" in content

    def test_no_context_preview(self, tmp_path):
        acl = AgentConversationLogger(tmp_path)
        acl(AgentStartEvent(agent="test", iteration=0))
        acl(LLMRequestEvent(step=0, message_count=1, context_preview=""))
        acl(AgentEndEvent(agent="test", iteration=0))

        content = (tmp_path / "agents" / "test.log").read_text()
        assert "LLM_REQUEST" in content
        assert "context:" not in content


class TestJsonCompact:
    def test_simple(self):
        assert _json_compact({"a": 1}) == '{"a":1}'

    def test_non_serializable(self):
        from pathlib import Path
        result = _json_compact({"p": Path("/tmp")})
        assert "/tmp" in result


class TestDomainLogHelpers:
    def test_log_kb_change(self, tmp_path):
        setup_pipeline_logging(tmp_path)
        log_kb_change(
            action="CREATE", entry_id="register:r0", agent="km",
            iteration=1, category="register", confidence=0.95,
            reasoning="found in patterns", value={"encoding": 0},
        )
        kb_lg = logging.getLogger("kb")
        for h in kb_lg.handlers:
            h.flush()
        content = (tmp_path / "knowledge_base.log").read_text()
        assert "CREATE" in content
        assert "register:r0" in content

    def test_log_isa_change(self, tmp_path):
        setup_pipeline_logging(tmp_path)
        log_isa_change(
            action="ADD", entry_id="instruction:c_2b_000", agent="km",
            iteration=1, reasoning="auto-populated", entry_details={"size": 2},
        )
        isadb_lg = logging.getLogger("isadb")
        for h in isadb_lg.handlers:
            h.flush()
        content = (tmp_path / "isa_database.log").read_text()
        assert "ADD" in content
        assert "instruction:c_2b_000" in content

    def test_log_unknown_rebuild(self, tmp_path):
        setup_pipeline_logging(tmp_path)
        log_unknown_rebuild(
            iteration=2, agent="km",
            groups=[{"pattern": "NOP", "size": 2, "count": 10}],
        )
        unk_lg = logging.getLogger("unknown")
        for h in unk_lg.handlers:
            h.flush()
        content = (tmp_path / "unknown.log").read_text()
        assert "REBUILT" in content
        assert "NOP" in content

    def test_log_kb_change_minimal(self, tmp_path):
        """No category/value/reasoning → just the header line."""
        setup_pipeline_logging(tmp_path)
        log_kb_change(action="DELETE", entry_id="trait:x", agent="km", iteration=1)
        kb_lg = logging.getLogger("kb")
        for h in kb_lg.handlers:
            h.flush()
        content = (tmp_path / "knowledge_base.log").read_text()
        assert "DELETE" in content

    def test_log_isa_change_minimal(self, tmp_path):
        setup_pipeline_logging(tmp_path)
        log_isa_change(action="MERGE", entry_id="instruction:x", agent="km", iteration=1)
        isadb_lg = logging.getLogger("isadb")
        for h in isadb_lg.handlers:
            h.flush()
        content = (tmp_path / "isa_database.log").read_text()
        assert "MERGE" in content
