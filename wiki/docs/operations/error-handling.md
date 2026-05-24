# Error Handling

`agents/error_handler.py` provides retry logic, rate limit handling, and error escalation for agent execution.

## Retry Budgets

Each error type has a predefined retry budget:

| Error Type                 | Budget | Behavior                        |
| -------------------------- | ------ | ------------------------------- |
| `malformed_tool_call`      | 2      | Retry with temperature bump     |
| `unexpected_tool_result`   | 1      | Retry once                      |
| `tool_exception`           | 1      | Retry once                      |
| `insufficient_data`        | 1      | Retry once                      |
| `sleigh_compilation_error` | 2      | Retry with temperature bump     |
| `no_correlation_found`     | 0      | Escalate immediately            |
| `coverage_regression`      | 0      | Escalate immediately            |

Budgets are defined in the `RETRY_BUDGETS` dict. The config's `agent_max_retries` serves as the default for error types not in the dict.

### `get_max_retries(error_type, config_max)`

Returns the budget for a given error type, falling back to the config default.

## Rate Limit Handling

Rate limits (HTTP 429) are handled separately from error retries:

| Constant                  | Value | Purpose                                |
| ------------------------- | ----- | -------------------------------------- |
| `MAX_RATE_LIMIT_WAITS`    | 4     | Maximum consecutive rate limit waits   |
| `DEFAULT_RATE_LIMIT_WAIT` | 65    | Wait seconds (slightly over 1 minute)  |

**Key behavior:** Rate limit waits do **not** consume the retry budget. The pipeline waits and retries without counting it as a failure.

### Detection

- `_is_rate_limit_error(exc)`: checks for HTTP 429 status or `"rate_limit"` in the error message
- `_parse_retry_after(exc)`: extracts the wait duration from the error response (falls back to `DEFAULT_RATE_LIMIT_WAIT`)

## Retry Execution

### `try_with_retries(fn, error_type, agent, iteration, context, max_retries, vary_fn)`

The main retry wrapper:

```python
result, attempts = try_with_retries(
    fn=lambda **kwargs: invoke_agent_loop(..., **kwargs),
    error_type="malformed_tool_call",
    agent="text_interpreter",
    iteration=3,
    context="Processing cluster c_4b_033",
    max_retries=2,
    vary_fn=lambda attempt: {"temperature": base_temp + 0.1 * attempt}
)
```

**Flow:**

1. Call `fn()` with base parameters
2. On rate limit: wait, retry (doesn't consume budget)
3. On error: consume retry budget, call `fn(**vary_fn(attempt))`
4. On budget exhaustion: raise the last error

**Temperature variation:** The `vary_fn` callback is used to bump temperature by 0.1 per retry attempt (capped at 1.0). This encourages the LLM to explore different approaches.

**Returns:** `(result, attempts_list)` — the successful result and a list of all attempt outcomes.

## Error Escalation

When retries are exhausted, errors are escalated:

### `create_error_report(agent, iteration, error_type, error, context, attempts)`

Creates an `AgentErrorReport` for the supervisor to review:

```python
@dataclass
class AgentErrorReport:
    agent: str
    iteration: int
    error_type: str
    error_message: str
    context: str
    attempts: list
    recommendation: str
```

### `create_error_log_entry(agent, iteration, error_type, error, resolution)`

Creates an `ErrorLogEntry` for the pipeline error log:

```python
@dataclass
class ErrorLogEntry:
    agent: str
    iteration: int
    error_type: str
    error_message: str
    resolution: str
    timestamp: str
```

## Error Flow

```
Agent execution fails
        │
        ├── Rate limit? → Wait → Retry (no budget cost)
        │
        ├── Budget remaining? → Vary temperature → Retry
        │
        └── Budget exhausted? → Create error report → Escalate to supervisor
                                                           │
                                     ┌─────────────────────┤
                                     │                     │
                                Supervisor handles    Pipeline pauses
                                (correct/escalate)    (critical error + TUI)
```
