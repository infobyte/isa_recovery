# TUI User Guide

The pipeline includes an interactive terminal UI built with [Textual](https://textual.textualize.io/). Launch it by running without the `--headless` flag:

```bash
python -m main --config config.yaml
```

## Screens

The TUI provides multiple screens accessible via keyboard navigation:

### Dashboard

The main screen showing pipeline progress:

- **Cluster queue**: list of pending, in-progress, and completed clusters
- **Coverage meter**: percentage of instructions covered
- **Iteration counter**: current pipeline iteration
- **Agent status**: which agent is currently running

### Conversation

Live view of agent-LLM interactions:

- System prompts and context messages
- LLM responses with tool calls
- Tool results
- Useful for debugging agent behavior in real time

### Knowledge

Browse the accumulated knowledge base:

- Entries organized by category (registers, instructions, addressing modes, traits)
- Status indicators (hypothesis vs confirmed)
- Confidence scores
- Drill into individual entries for full detail

### Unknowns

View clusters and fields that haven't been resolved:

- Unmapped placeholders
- Low-confidence fields
- Clusters stuck in correction loops

### ISA DB / SLEIGH Generation

Interactive SLEIGH specification generation with a live LLM conversation view. Access with `i` from the dashboard.

**Layout:**

- **Metrics bar** (top): horizontal status line showing Status, LLM calls, Tool calls, and Compile status — all color-coded
- **Chat log** (center): scrollable view of the LLM conversation — model responses, tool calls, compiler output — rendered with proper terminal colors (using `Rich.Text` objects, not markup strings)
- **Step info** (bottom): shows approval prompt when in step-by-step mode

**Key bindings:**

| Key     | Action |
|---------|--------|
| `g`     | Start SLEIGH generation |
| `Space` | Approve the next LLM call (step-by-step mode) |
| `m`     | Toggle step-by-step mode on/off |
| `Esc`   | Back to dashboard |

**Step-by-step mode** (on by default): The agent pauses before each LLM call and shows you:

- The current step number and context size
- The last tool results the model will see (compiler output, file reads)
- A prompt to press Space to continue

This lets you monitor the model's approach and catch problems early. Press `m` to disable and let the agent run continuously.

**Chat display:** Events are rendered as a conversation:

- `▶ LLM call #N` — model is being called
- `◀ Response (N tool calls)` — model responded with tool calls
- `→ write_spec` / `→ compile` / `→ read_file` — tool being called
- `← compile: SUCCESS` (green) / `← compile: ERRORS...` (red) — tool results

## Navigation

| Key          | Action                              |
| ------------ | ----------------------------------- |
| `Tab`        | Switch between screens              |
| Arrow keys   | Navigate within lists               |
| `Enter`      | Select / drill into item            |
| `q`          | Quit the application                |

## Priority Queue

The TUI allows you to override the cluster processing order:

1. Navigate to the Dashboard screen
2. Select a cluster from the queue
3. Mark it as priority

Priority clusters are processed before the default order (largest clusters first). This is useful when you want to focus on a specific instruction group.

The priority set is communicated to the pipeline via `set_priority_source()` (see [Pipeline Graph](../architecture/graph.md)).

## Escalation Handling

When the supervisor escalates, the TUI pauses and prompts you to:

1. Review the issue (displayed with context)
2. Provide resolution text
3. Resume the pipeline

The pipeline continues from `select_cluster` after you respond.
