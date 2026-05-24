# Agent Overview

The ISA Recovery pipeline is an **agentic workflow**: a fixed graph whose nodes are LLM-driven steps (plus a deterministic bootstrap and a rule-based supervisor). Each step is prompted for a narrow job and given a bounded set of tools it can call; control flow between steps is hand-authored in Python, not decided by the LLMs.

Every step reads from and writes to a shared `PipelineState` — no step addresses another directly.

## Pipeline Graph

```mermaid
flowchart TD
    A["<b>Bootstrap</b><br/><i>deterministic</i>"]:::det --> B["<b>Select Cluster</b>"]
    B -->|queue empty| END["<b>End</b>"]:::term
    B --> C["<b>Text Interpreter</b><br/><i>LLM</i>"]:::llm
    C --> D["<b>Bit Interpreter</b><br/><i>deterministic + LLM</i>"]:::hybrid
    D -->|split detected| B
    D --> E["<b>Knowledge Manager</b><br/><i>deterministic + LLM</i>"]:::hybrid
    E --> F["<b>Supervisor</b><br/><i>rule-based + LLM fallback</i>"]:::hybrid
    F -->|continue| B
    F -->|correct text| C
    F -->|correct bits| D
    F -->|correct knowledge| E
    F -->|escalate| G["<b>Escalate Gate</b><br/><i>human review</i>"]:::esc
    G --> B
    F -->|terminate| END

    classDef det fill:#2d4a3e,stroke:#4a7a62,color:#fff
    classDef llm fill:#3d3058,stroke:#6a5a8e,color:#fff
    classDef hybrid fill:#3a3a5c,stroke:#6666aa,color:#fff
    classDef term fill:#4a2a2a,stroke:#8a4444,color:#fff
    classDef esc fill:#4a3a1a,stroke:#8a7a3a,color:#fff
```

## Agent Summary

| Agent | Type | Input | Output | Status Transition |
|-------|------|-------|--------|-------------------|
| [Bootstrap](bootstrap.md) | Deterministic | Objdump + binary | Clusters + traits | → `PENDING` |
| [Text Interpreter](text-interpreter.md) | LLM | Cluster | `TextAnalysis` | `PENDING` → `TEXT_DONE` |
| [Bit Interpreter](bit-interpreter.md) | Deterministic + LLM | Cluster + TextAnalysis | `BitMapping` | `TEXT_DONE` → `BITS_DONE` or `SPLIT` |
| [Knowledge Manager](knowledge-manager.md) | Deterministic + LLM | Cluster + TextAnalysis + BitMapping | KB entries | `BITS_DONE` → `DONE` |
| [Supervisor](supervisor.md) | Rule-based + LLM fallback | Full state | Routing decision | (controls flow) |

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

## Tools by Agent

| Tool | TI | BI | KM | SV | Description |
|------|:--:|:--:|:--:|:--:|-------------|
| `get_samples` | x | x | | x | Fetch instruction texts and/or bits |
| `get_column_values` | | x | | x | Unique token values per column with bit masks |
| `diff_bits` | | x | | | Bit differences between specific members |
| `extract_bits` | | x | | | Extract bit range → decimal/hex/binary |
| `get_entry` | | | x | x | Get specific KB entry by ID |
| `get_instructions` | | | x | x | List instruction entries (for opcode overlap checks) |
| `get_cluster_kb_changes` | | | | x | All KB entries touched by the current cluster |
| `search_kb` | | | | x | Search knowledge base by category/keyword |
| `add_entry` | | | x | | Create new KB entry |
| `update_entry` | | | x | | Update existing KB entry — validated |
| `merge_instructions` | | | x | | Merge two overlapping instruction entries |
| `split_instruction` | | | x* | | Split instruction into per-variant entries |

TI = Text Interpreter, BI = Bit Interpreter, KM = Knowledge Manager, SV = Supervisor.

\* `split_instruction` is only available when ambiguous fields (value-mapped but not recognized as registers) exist.

Column value statistics are precomputed in the context for the Text Interpreter, so it has no `get_column_values` tool.

## Shared Infrastructure

All LLM agents use `invoke_with_retries()` from `agents/base.py`:

1. System prompt + context → LLM
2. LLM responds with text and/or tool calls
3. If tool calls: execute them, feed results back → go to 2
4. If final text response: return
5. On failure: retry with temperature +0.1 per attempt (capped at 1.0)
6. Safety limit: max 20 tool call iterations per invocation
