"""Agent event types and contextvar-based callback for real-time monitoring."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, Protocol

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentStartEvent:
    agent: str
    iteration: int

@dataclass(frozen=True)
class AgentEndEvent:
    agent: str
    iteration: int

@dataclass(frozen=True)
class LLMRequestEvent:
    step: int
    message_count: int
    context_preview: str = ""

@dataclass(frozen=True)
class LLMResponseEvent:
    text_preview: str = ""
    tool_call_count: int = 0
    is_final: bool = False

@dataclass(frozen=True)
class ToolCallEvent:
    tool_name: str
    args_preview: str = ""

@dataclass(frozen=True)
class ToolResultEvent:
    tool_name: str
    result_preview: str = ""
    is_error: bool = False

@dataclass(frozen=True)
class RateLimitEvent:
    wait_seconds: int
    attempt: int
    max_attempts: int

@dataclass(frozen=True)
class LLMCallCompletedEvent:
    """Emitted after an LLM invocation completes (including retries+tool loop).

    Carries the FULL inputs and outputs for post-run auditing.
    Written to llm_calls.jsonl by LLMCallLogger.
    """
    agent: str
    iteration: int
    model: str
    system_prompt: str
    context: str
    response: str
    tool_calls: list[dict] = field(default_factory=list)
    # Each tool_calls entry: {tool, args, result, is_error}
    latency_s: float = 0.0
    step_count: int = 0
    # Token usage — summed across all sub-invocations inside the agent loop.
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0


AgentEvent = (
    AgentStartEvent | AgentEndEvent
    | LLMRequestEvent | LLMResponseEvent
    | ToolCallEvent | ToolResultEvent
    | RateLimitEvent
    | LLMCallCompletedEvent
)


# ---------------------------------------------------------------------------
# Callback protocol + contextvar
# ---------------------------------------------------------------------------

class EventCallback(Protocol):
    def __call__(self, event: AgentEvent) -> None: ...


agent_event_callback: ContextVar[EventCallback | None] = ContextVar(
    "agent_event_callback", default=None,
)
current_agent_name: ContextVar[str] = ContextVar("current_agent_name", default="")
current_agent_iteration: ContextVar[int] = ContextVar("current_agent_iteration", default=0)
# Identifies which cluster is being processed. Set by invoke_with_retries
# so the TokenLedger can attribute LLM costs to the cluster. Empty string
# means "no cluster context" (e.g. SLEIGH generation).
current_cluster_id: ContextVar[str] = ContextVar("current_cluster_id", default="")


def emit_event(event: AgentEvent) -> None:
    """Fire the callback if set. Swallows exceptions to avoid disrupting the pipeline."""
    cb = agent_event_callback.get()
    if cb is None:
        return
    try:
        cb(event)
    except Exception:
        logger.debug("Event callback error", exc_info=True)


# ---------------------------------------------------------------------------
# Multiplexer — fan out to multiple callbacks
# ---------------------------------------------------------------------------

class EventMultiplexer:
    """Forwards events to multiple callbacks."""

    def __init__(self, *callbacks: EventCallback) -> None:
        self._callbacks = list(callbacks)

    def __call__(self, event: AgentEvent) -> None:
        for cb in self._callbacks:
            try:
                cb(event)
            except Exception:
                logger.debug("Multiplexer callback error", exc_info=True)
