"""Tests for agents.events — event types, emit_event, and EventMultiplexer."""

from agents.events import (
    AgentEndEvent,
    AgentStartEvent,
    LLMRequestEvent,
    LLMResponseEvent,
    RateLimitEvent,
    ToolCallEvent,
    ToolResultEvent,
    EventMultiplexer,
    agent_event_callback,
    current_agent_iteration,
    current_agent_name,
    emit_event,
)


class TestEventDataclasses:
    def test_agent_start(self):
        e = AgentStartEvent(agent="text_interpreter", iteration=1)
        assert e.agent == "text_interpreter"
        assert e.iteration == 1

    def test_agent_end(self):
        e = AgentEndEvent(agent="supervisor", iteration=2)
        assert e.agent == "supervisor"

    def test_llm_request_defaults(self):
        e = LLMRequestEvent(step=0, message_count=3)
        assert e.context_preview == ""

    def test_llm_response_defaults(self):
        e = LLMResponseEvent()
        assert e.text_preview == ""
        assert e.tool_call_count == 0
        assert e.is_final is False

    def test_tool_call(self):
        e = ToolCallEvent(tool_name="get_samples", args_preview='{"n": 5}')
        assert e.tool_name == "get_samples"

    def test_tool_result_error(self):
        e = ToolResultEvent(tool_name="diff_bits", is_error=True)
        assert e.is_error is True

    def test_rate_limit(self):
        e = RateLimitEvent(wait_seconds=65, attempt=1, max_attempts=4)
        assert e.wait_seconds == 65


class TestEmitEvent:
    def test_no_callback_does_not_raise(self):
        token = agent_event_callback.set(None)
        try:
            emit_event(AgentStartEvent(agent="test", iteration=0))
        finally:
            agent_event_callback.reset(token)

    def test_callback_receives_event(self):
        received = []
        token = agent_event_callback.set(lambda e: received.append(e))
        try:
            emit_event(AgentStartEvent(agent="test", iteration=1))
        finally:
            agent_event_callback.reset(token)
        assert len(received) == 1
        assert received[0].agent == "test"

    def test_callback_exception_swallowed(self):
        def bad_cb(event):
            raise RuntimeError("boom")

        token = agent_event_callback.set(bad_cb)
        try:
            # Should not raise
            emit_event(AgentStartEvent(agent="test", iteration=0))
        finally:
            agent_event_callback.reset(token)


class TestContextVars:
    def test_current_agent_name(self):
        token = current_agent_name.set("bit_interpreter")
        try:
            assert current_agent_name.get() == "bit_interpreter"
        finally:
            current_agent_name.reset(token)

    def test_current_agent_iteration(self):
        token = current_agent_iteration.set(5)
        try:
            assert current_agent_iteration.get() == 5
        finally:
            current_agent_iteration.reset(token)


class TestEventMultiplexer:
    def test_forwards_to_all(self):
        received_a = []
        received_b = []
        mux = EventMultiplexer(
            lambda e: received_a.append(e),
            lambda e: received_b.append(e),
        )
        event = AgentStartEvent(agent="test", iteration=0)
        mux(event)
        assert len(received_a) == 1
        assert len(received_b) == 1

    def test_one_failure_does_not_block_others(self):
        received = []

        def bad_cb(event):
            raise RuntimeError("boom")

        mux = EventMultiplexer(bad_cb, lambda e: received.append(e))
        mux(AgentEndEvent(agent="test", iteration=0))
        assert len(received) == 1
