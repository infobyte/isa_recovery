# Pipeline Bridge

`tui/bridge.py` connects the Textual TUI to the LangGraph pipeline, handling threading, state synchronization, and message passing.

## Architecture

```
┌──────────────────────┐     ┌──────────────────────┐
│     TUI (Main Thread)│     │  Pipeline (Worker)    │
│                      │     │                       │
│  PipelineBridge      │◄───►│  LangGraph execution  │
│    - state sync      │     │    - graph.stream()    │
│    - priority queue  │     │    - node callbacks    │
│    - event display   │     │                       │
└──────────────────────┘     └──────────────────────┘
```

## PipelineBridge

The bridge runs the LangGraph pipeline in a **worker thread** so the TUI remains responsive.

### State Synchronization

The bridge periodically copies relevant state fields from the pipeline to the TUI:

- `clusters` — cluster statuses and metadata
- `coverage` — current coverage percentage
- `iteration` — iteration counter
- `current_cluster` — which cluster is being processed
- `knowledge` — KB snapshot for the knowledge browser

State is copied (not shared) to avoid threading issues.

### Priority Clusters

The bridge maintains a `priority_clusters` set that the TUI can modify:

```python
bridge.priority_clusters.add("c_4b_033")
```

The pipeline reads this via the `set_priority_source()` callback registered during graph construction.

### Message Passing

Communication between the TUI and pipeline:

| Direction         | Mechanism              | Purpose                     |
| ----------------- | ---------------------- | --------------------------- |
| Pipeline → TUI    | State snapshot copies  | Progress updates            |
| Pipeline → TUI    | Event callbacks        | Live conversation display   |
| TUI → Pipeline    | `priority_clusters`    | Queue ordering override     |
| TUI → Pipeline    | `error_resolution`     | Human input on escalation   |

### Event Forwarding

The bridge registers as an event callback (via `EventMultiplexer`) to forward agent events to the TUI for live display in the Conversation screen.

### Worker Thread

The worker thread:

1. Constructs the graph via `build_graph(config, resume_data)`
2. Registers the priority source callback
3. Streams graph execution via `graph.stream()`
4. On each node completion, copies state to the bridge's snapshot
5. On pipeline completion, signals the TUI

If the pipeline hits an `interrupt_before` (escalation), the worker thread blocks until the TUI provides resolution via `error_resolution`.
