# Event System

The pipeline uses a lightweight event system for conversation logging, TUI updates, and observability. Events are emitted during agent execution and dispatched to registered callbacks.

## Event Types

All events are frozen dataclasses defined in `agents/events.py`:

| Event               | Fields                                        | When Emitted                   |
| ------------------- | --------------------------------------------- | ------------------------------ |
| `AgentStartEvent`   | `agent`, `iteration`                          | Agent begins execution         |
| `AgentEndEvent`     | `agent`, `iteration`                          | Agent finishes execution       |
| `LLMRequestEvent`   | `step`, `message_count`, `context_preview`    | LLM API call is made           |
| `LLMResponseEvent`  | `text_preview`, `tool_call_count`, `is_final` | LLM returns a response         |
| `ToolCallEvent`     | `tool_name`, `args_preview`                   | Tool is invoked                |
| `ToolResultEvent`   | `tool_name`, `result_preview`, `is_error`     | Tool returns result            |
| `RateLimitEvent`    | `wait_seconds`, `attempt`, `max_attempts`     | Rate limit hit, waiting        |

## Emission

Events are fired with `emit_event(event)`:

```python
from agents.events import emit_event, AgentStartEvent

emit_event(AgentStartEvent(agent="text_interpreter", iteration=3))
```

`emit_event` reads the current callback from a `ContextVar` (`agent_event_callback`). If no callback is set, the event is silently dropped. Exceptions in callbacks are caught and swallowed to prevent disrupting agent execution.

## Context Variables

| Variable                  | Type                         | Purpose                        |
| ------------------------- | ---------------------------- | ------------------------------ |
| `agent_event_callback`    | `ContextVar[EventCallback]`  | Current event handler          |
| `current_agent_name`      | `ContextVar[str]`            | Active agent name              |
| `current_agent_iteration` | `ContextVar[int]`            | Active iteration number        |

These are set per-thread, supporting concurrent agent execution if needed.

## EventMultiplexer

Forwards events to multiple callbacks:

```python
from agents.events import EventMultiplexer

mux = EventMultiplexer(
    conversation_logger,
    transcript_writer,
    tui_handler,
)
# Set as the active callback
agent_event_callback.set(mux)
```

Each callback receives every event. Failures in one callback don't affect others.

## Built-In Consumers

### AgentConversationLogger

Defined in `agents/logging_config.py`. Creates per-agent log files in `output_dir/agents/{agent}.log` and writes structured entries for each event type:

- `AgentStartEvent` → separator + header
- `LLMRequestEvent` → request metadata
- `LLMResponseEvent` → response preview, tool call count
- `ToolCallEvent` → tool name + args
- `ToolResultEvent` → result preview, error flag
- `RateLimitEvent` → wait time + attempt count
- `AgentEndEvent` → footer

### TranscriptWriter

Defined in `agents/transcript.py`. Accumulates markdown during agent execution and flushes to `output_dir/conversations/{agent}_iter{iteration}.md` on `AgentEndEvent`.

Output format:

```markdown
# text_interpreter — Iteration 3

## LLM Request (step 1)
Messages: 4 | Preview: ...

## LLM Response
...

## Tool Call: get_samples
Args: {"count": 20}

## Tool Result: get_samples
...
```

## Adding Custom Event Handlers

Implement the `EventCallback` protocol:

```python
from agents.events import EventCallback, AgentEvent

class MyHandler:
    def __call__(self, event: AgentEvent) -> None:
        if isinstance(event, AgentEndEvent):
            print(f"Agent {event.agent} finished iteration {event.iteration}")
```

Then add it to the multiplexer during pipeline setup.
