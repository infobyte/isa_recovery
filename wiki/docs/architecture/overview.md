# Architecture Overview

## Agentic Workflow, Not a Multi-Agent System

ISA Recovery is an **agentic workflow**: LLMs are orchestrated through predefined code paths. It is *not* a multi-agent system in the classical sense — agents do not negotiate, do not address each other, and do not decide who runs next. The graph's edges are written in Python before any LLM runs; the only control-flow influence an LLM has is the supervisor's four-way decision (`continue` / `correct:<target>` / `escalate` / `terminate`).

Within each node, there is a bounded ReAct tool-use loop — that's agentic behavior at the leaf, inside a workflow scaffold.

## Shared State

All steps read from and write to a shared `PipelineState` — a LangGraph `TypedDict` with merge reducers. No step communicates directly with another: each one reads the current state, does its work, and returns a partial update that LangGraph merges back.

This is a shared-state / working-memory pattern (sometimes called a blackboard in the loose sense), not a classical blackboard architecture. The benefits in practice:

- Steps are stateless — they receive state, return updates
- The supervisor can re-route to any step without special wiring
- Checkpointing is trivial (serialize the state dict)
- New steps can be added without modifying existing ones

## LangGraph StateGraph

The pipeline is built as a LangGraph `StateGraph` with `PipelineState` as its state type. State fields use `Annotated` types with reducer functions (`merge_dicts`, `append_logs`) that control how partial updates merge into the full state.

```python
# Simplified graph construction
graph = StateGraph(PipelineState)
graph.add_node("bootstrap", bootstrap_node)
graph.add_node("select_cluster", select_cluster_node)
graph.add_node("text_interpreter", text_interpreter_node)
graph.add_node("bit_interpreter", bit_interpreter_node)
graph.add_node("knowledge_manager", knowledge_manager_node)
graph.add_node("supervisor", supervisor_node)
graph.add_node("escalate_gate", escalate_gate_node)
```

See [Pipeline Graph](graph.md) for the full routing logic.

## Processing Levels

Data flows through four levels of increasing abstraction:

| Level | Data Type        | Source Agent        | Description                          |
| ----- | ---------------- | ------------------- | ------------------------------------ |
| 0     | `Cluster`        | Bootstrap           | Instructions grouped by structure    |
| 1     | `TextAnalysis`   | Text Interpreter    | Structural pattern with placeholders |
| 2     | `BitMapping`     | Bit Interpreter     | Bit-field to placeholder mapping     |
| 3     | `KnowledgeEntryV4` | Knowledge Manager | Typed ISA knowledge entries          |

Each level builds on the previous. A cluster must have a `TextAnalysis` before the Bit Interpreter runs, and a `BitMapping` before the Knowledge Manager runs.

## Pipeline Flow

```mermaid
flowchart TD
    A["Bootstrap"] --> B["Select Cluster"]
    B -->|queue empty| END["End"]
    B --> C["Text Interpreter"]
    C --> D["Bit Interpreter"]
    D -->|split detected| B
    D --> E["Knowledge Manager"]
    E --> F["Supervisor"]
    F -->|continue| B
    F -->|correct| G{Target Agent}
    G -->|text_interpreter| C
    G -->|bit_interpreter| D
    G -->|knowledge_manager| E
    F -->|escalate| H["Escalate Gate"]
    H --> B
    F -->|terminate| END
```

## Cluster Status Lifecycle

```mermaid
stateDiagram-v2
    [*] --> PENDING: Bootstrap / Split
    PENDING --> TEXT_DONE: Text Interpreter
    TEXT_DONE --> BITS_DONE: Bit Interpreter
    BITS_DONE --> DONE: Knowledge Manager
    TEXT_DONE --> SPLIT: Bit Interpreter (format selector)
    SPLIT --> [*]: sub-clusters created as PENDING
```

| Status      | Set By              | Meaning                              |
| ----------- | ------------------- | ------------------------------------ |
| `PENDING`   | Bootstrap / Split   | Awaiting processing                  |
| `TEXT_DONE` | Text Interpreter    | Pattern extracted                    |
| `BITS_DONE` | Bit Interpreter     | Fields mapped to bits                |
| `DONE`      | Knowledge Manager   | Knowledge integrated                 |
| `SPLIT`     | Bit Interpreter     | Replaced by sub-clusters (terminal)  |

The supervisor can reset a cluster's status to re-run an agent (correction flow). When a cluster is SPLIT, it is not processed further — its sub-clusters re-enter the pipeline as PENDING.

## Key Design Decisions

- **Deterministic first, LLM second.** Clustering, bit-mask computation, and the supervisor's quality checks are all deterministic. The bit interpreter runs a deterministic pass (resolved-bit intersection + IMM binary search) before invoking the LLM, and the knowledge manager auto-builds the instruction entry deterministically before calling the LLM. LLMs are reserved for the steps that actually require judgment.
- **Verifier-guided output.** The final SLEIGH spec is never trusted as written. Every constructor is compiled with Ghidra's `sleigh` binary; failures are fed back to the LLM for up to three repair attempts, then fall back to `unimpl`.
- **Rule-based supervision.** The supervisor is primarily deterministic — structural checks (match rates, unmapped placeholders, opcode overlap) gate routing. The LLM is only invoked on check failure, which is cheap and keeps control flow predictable.
- **Human in the loop.** The supervisor's `escalate` decision uses LangGraph `interrupt_before` to pause the graph, handing control to an analyst via the TUI.
- **String bit positions.** All bit ranges use 0=MSB, left-to-right indexing (string positions, not hardware bit numbering).
- **Merge reducers.** State updates use `merge_dicts` (shallow merge of dict updates) and `append_logs` (list concatenation) to safely combine partial updates.
- **MemorySaver.** LangGraph's `MemorySaver` provides in-memory checkpointing for interrupt/resume support during escalation.
