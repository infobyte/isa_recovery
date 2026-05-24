# Logging

`agents/logging_config.py` sets up structured, multi-file logging for the pipeline. `agents/transcript.py` handles per-agent markdown transcripts.

## Setup

### `setup_pipeline_logging(output_dir, level, headless)`

Called during startup. Creates log handlers for all output files.

- `output_dir`: base directory for all log files
- `level`: root log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`)
- `headless`: if `True`, also logs to stdout

## Log Files

| File                 | Content                          | Logger           |
| -------------------- | -------------------------------- | ---------------- |
| `pipeline.log`       | All pipeline messages            | Root logger      |
| `errors.log`         | ERROR and above from any logger  | Root (filtered)  |
| `knowledge_base.log` | KB add/update/confirm/deprecate  | `kb_logger`      |
| `isa_database.log`   | ISA database changes             | `isadb_logger`   |
| `unknown.log`        | Unknown queue rebuilds           | `unknown_logger` |

## Domain Loggers

Named loggers for structured domain events:

### `kb_logger`

Knowledge base changes. Use via helper:

```python
log_kb_change(
    action="added",
    entry_id="register:r0",
    agent="knowledge_manager",
    iteration=3,
    category="register",
    confidence=0.95,
    reasoning="Consistent encoding across 15 clusters",
    value={"name": "r0", "encoding": 0}
)
```

### `isadb_logger`

ISA database changes. Use via:

```python
log_isa_change(
    action="updated",
    entry_id="instr:c_4b_033",
    agent="knowledge_manager",
    iteration=5,
    reasoning="Added split variants",
    entry_details={...}
)
```

### `unknown_logger`

Unknown queue rebuild events:

```python
log_unknown_rebuild(
    iteration=5,
    agent="knowledge_manager",
    groups={"unmapped": 12, "low_confidence": 3}
)
```

## Per-Agent Conversation Logs

### AgentConversationLogger

An event callback (see [Event System](../architecture/event-system.md)) that creates per-agent log files in `output_dir/agents/`:

```
agents/
├── text_interpreter.log
├── bit_interpreter.log
├── knowledge_manager.log
└── supervisor.log
```

Each log captures:

- Agent start/end markers with iteration numbers
- LLM request metadata (step number, message count)
- LLM response previews and tool call counts
- Tool call names and argument previews
- Tool result previews and error flags
- Rate limit events with wait times

## Markdown Transcripts

### TranscriptWriter

Defined in `agents/transcript.py`. Generates readable markdown files per agent per iteration:

```
conversations/
├── text_interpreter_iter1.md
├── bit_interpreter_iter1.md
├── knowledge_manager_iter1.md
├── supervisor_iter1.md
├── text_interpreter_iter2.md
└── ...
```

Each file contains the full LLM conversation for that agent's execution in that iteration, formatted as markdown with headers for each request/response/tool interaction.

The writer accumulates content in memory during agent execution and flushes to disk on `AgentEndEvent`.
