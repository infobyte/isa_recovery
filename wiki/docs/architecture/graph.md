# Pipeline Graph

The pipeline graph is constructed in `agents/graph.py` via `build_graph()`. It produces a LangGraph `StateGraph` with conditional routing controlled by the supervisor.

## Graph Construction

```python
def build_graph(config, resume_data=None):
    graph = StateGraph(PipelineState)

    # Nodes
    graph.add_node("bootstrap", bootstrap_node)
    graph.add_node("select_cluster", select_cluster_node)
    graph.add_node("text_interpreter", text_interpreter_node)
    graph.add_node("bit_interpreter", bit_interpreter_node)
    graph.add_node("knowledge_manager", knowledge_manager_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("escalate_gate", escalate_gate_node)

    # Linear edges
    graph.set_entry_point("bootstrap")
    graph.add_edge("bootstrap", "select_cluster")
    graph.add_edge("text_interpreter", "bit_interpreter")
    graph.add_edge("bit_interpreter", "knowledge_manager")
    graph.add_edge("knowledge_manager", "supervisor")
    graph.add_edge("escalate_gate", "select_cluster")

    # Conditional edges
    graph.add_conditional_edges("select_cluster", route_after_select, ...)
    graph.add_conditional_edges("supervisor", route_supervisor, ...)
```

## Routing Functions

### `route_after_select(state)`

Decides what happens after a cluster is selected from the queue.

| Return Value   | Condition             | Next Node          |
| -------------- | --------------------- | ------------------- |
| `"has_cluster"` | `current_cluster` set | `text_interpreter`  |
| `"queue_empty"` | No pending clusters   | `END`               |

### `route_supervisor(state)`

Routes based on the supervisor's decision after reviewing a completed cluster.

| Return Value   | Condition                        | Next Node           |
| -------------- | -------------------------------- | -------------------- |
| `"continue"`   | Work accepted, move to next      | `select_cluster`     |
| `"correct"`    | Re-run a specific agent          | Target agent node    |
| `"escalate"`   | Needs human input                | `escalate_gate`      |
| `"terminate"`  | Pipeline complete or stalled     | `END`                |

When `"correct"` is chosen, the supervisor also sets `correction_target` (agent name) and `correction_feedback` (text guidance). The graph routes directly to the target agent.

### `escalate_gate_node(state)`

A no-op node used as an interrupt point. When the supervisor escalates, LangGraph pauses execution via `interrupt_before` on this node. In TUI mode, the user can review the issue and provide resolution before the pipeline resumes from `select_cluster`.

## `select_cluster_node(state)`

Calls `next_cluster()` to pick the next pending cluster:

1. If `priority_clusters` is non-empty and contains pending clusters, narrow to that subset
2. Sort candidates by `member_count` (descending), then `fixed_bits` count (descending)
3. Return the top candidate's ID, or `None` if queue is empty

## `set_priority_source(source)`

Registers a callable that returns the current set of priority cluster IDs. Used by the TUI bridge to dynamically override cluster processing order.

```python
# In TUI bridge setup:
set_priority_source(lambda: bridge.priority_clusters)
```

## Checkpointing

The graph uses LangGraph's `MemorySaver` for in-memory checkpointing. This enables interrupt/resume during escalation without losing state. For persistent checkpointing across runs, see [Checkpoints](../operations/checkpoints.md).
