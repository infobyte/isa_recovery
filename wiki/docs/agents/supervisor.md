# Supervisor

`agents/supervisor.py` is the **quality gatekeeper**. After the constructive chain (text interpreter → bit interpreter → knowledge manager) processes a cluster, the supervisor reviews the combined output and decides if it's ready to commit or needs correction.

## Pipeline Position

```mermaid
flowchart LR
    A["Bootstrap"] --> B["Text Interpreter"]
    B --> C["Bit Interpreter"]
    C --> D["Knowledge Manager"]
    D --> E["<b>Supervisor</b>"]:::active

    classDef active fill:#3d3058,stroke:#6a5a8e,color:#fff,stroke-width:3px
```

## Input → Process → Output

```mermaid
flowchart TD
    subgraph Input
        I1["Pipeline state<br/><i>iteration, coverage, clusters</i>"]
        I2["Current cluster + its analysis<br/><i>TextAnalysis + BitMapping</i>"]
        I3["KM output for this cluster<br/><i>instruction, registers, roles,<br/>addressing modes, flag model</i>"]
        I4["Correction history<br/><i>attempts on current cluster</i>"]
    end

    subgraph Process
        P1["Build context<br/><i>show everything the<br/>agents produced</i>"]
        P2["LLM reviews + tools<br/><i>verify, spot-check</i>"]
        P3{"Decision"}
        P4["Circuit breaker check"]
    end

    subgraph Output
        O1["continue<br/><i>accept, next cluster</i>"]
        O2["correct<br/><i>re-run agent with feedback</i>"]
        O3["escalate<br/><i>pause for human review</i>"]
        O4["terminate<br/><i>end pipeline</i>"]
    end

    I1 --> P1
    I2 --> P1
    I3 --> P1
    I4 --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> O1
    P4 --> O2
    P4 --> O3
    P4 --> O4
```

## Input

The supervisor receives the full `PipelineState`. `_build_context()` assembles a focused view:

1. **Pipeline state** — iteration, coverage, cluster counts (done/pending/split), corrections-on-current-cluster counter
2. **KB summary** — entry counts by category
3. **Current cluster** — id, member count, byte size, bit mask
4. **Text Analysis** — pattern, placeholders, description, notes from the text interpreter
5. **Bit Mapping** — fields with positions, match rates, value mappings, encoding type (e.g., `shift_right_1`), unmapped placeholders/bits
6. **Knowledge Manager Output** — detailed view of what the KM produced *for this cluster*:
    - Instruction entry with mnemonic, category, semantic, affects_flags, branch_info
    - Registers touched (new vs corroborated, with roles)
    - Register file summary
    - Addressing modes referencing this cluster's instructions
    - Flag model (only if this cluster produced/consumed flags)
7. **Prior correction attempts** on the current cluster (last 3)

## Process

### Phase 1: Build context

`_build_context()` + `_build_km_output_section()` produce a markdown context. Crucially, the supervisor sees **what the KM actually wrote** (not just "added entry X") — the full semantic enrichment is visible: mnemonic, category, semantic hint, branch_info, affects_flags, role assignments.

### Phase 2: LLM review

The LLM reviews the context and checks:

| What | How |
|------|-----|
| **Text Analysis** | Pattern plausibility, placeholder coverage, description matches pattern |
| **Bit Mapping** | Match rates ≥ 0.7, all placeholders mapped, unassigned bits explained |
| **KM Output** | mnemonic/category set, semantic matches pattern, branch_info for branches, register roles plausible, no unresolved conflicts |

**Tools** (used sparingly — the context already has the most relevant data):

| Tool | Purpose |
|------|---------|
| `get_samples(n, offset)` | Read cluster instruction texts + bits |
| `get_column_values(col_index)` | Check token distribution in a column |
| `get_cluster_kb_changes()` | All KB entries touched by the current cluster (full content) |
| `get_instructions(category, status)` | List instruction entries for opcode overlap checks |
| `get_entry(entry_id)` | Full details of a specific entry |
| `search_kb(category, query)` | Search KB by category/keyword |

### Phase 3: Decision + validation

The LLM returns a JSON decision. The node validates:

1. Decision must be one of `continue`, `correct`, `escalate`, `terminate` — invalid → `escalate`
2. For `correct`: target must be `text_interpreter`, `bit_interpreter`, or `knowledge_manager` — invalid → `escalate`

### Phase 4: Circuit breaker

```python
MAX_CORRECTIONS_PER_CLUSTER = 3
```

The supervisor counts **consecutive** correction decisions on the current cluster (looking back through iteration summaries). If ≥ 3 consecutive corrections, the decision is forced to `continue` with the existing results.

This prevents infinite correction loops when the LLM can't converge on a good answer.

## Output

The supervisor returns a state update:

| Field | Value |
|-------|-------|
| `supervisor_decision` | `"continue"` \| `"correct"` \| `"escalate"` \| `"terminate"` |
| `correction_target` | Agent to re-run (only when decision is `correct`) |
| `correction_feedback` | Guidance for the targeted agent |
| `iteration` | Incremented only on `continue` |
| `agent_logs` | New log entry with reasoning + tool calls |
| `iteration_summaries` | Appended with an `IterationSummary` object |

### Graph routing

The pipeline graph uses `route_supervisor` to map the decision to a next node:

| Decision | Next node |
|----------|-----------|
| `continue` | `select_cluster` |
| `correct` → `text_interpreter` | Re-run text interpreter |
| `correct` → `bit_interpreter` | Re-run bit interpreter |
| `correct` → `knowledge_manager` | Re-run knowledge manager |
| `escalate` | `escalate_gate` (TUI interrupt) |
| `terminate` | `END` |

## Worked Example: LEGv8 `cbz` (continue)

**Cluster:** `c_4b_010`, 29 members, pattern `cbz {REG1}, #{IMM1}`

**Bit Mapping:**
- REG1 at [3:7] width=5, match=100%, mapping=20 values
- IMM1 at [0:2] width=3, match=80%

**KM Output:**
- mnemonic=cbz, category=branch
- semantic=`if (REG1 == 0) goto target`
- affects_flags=false
- branch_info=`{"field": "IMM1", "relative_to": "inst_start", "scale": 4, "signed": true}`

**Supervisor decision** (after 4 tool calls):

```json
{
  "decision": "continue",
  "reasoning": "Text pattern correctly identifies CBZ conditional branch instruction.
                REG1 field mapped perfectly at [3:7] with 100% confidence. IMM1 at
                [0:2] shows 80% match rate, which is acceptable given the noted split
                immediate encoding. Knowledge Manager properly set mnemonic=cbz,
                category=branch, semantic='if (REG1 == 0) goto target', and
                branch_info with scale=4."
}
```

## Worked Example: LEGv8 `addi` (correct)

**Cluster:** `c_4b_015`, 85 members, pattern `addi {REG1}, {REG2}, #{IMM1}`

**Bit Mapping:**
- REG1 at [3:7] match=100%
- REG2 at [15:19] match=80%
- **IMM1 unmapped** — bit interpreter couldn't locate the immediate field

**Supervisor decision** (after 2 `get_samples` calls to verify):

```json
{
  "decision": "correct",
  "reasoning": "The immediate field IMM1 is completely unmapped, making this
                instruction entry unusable. The bit interpreter tried standard
                positions [0:11] but found no correlation. For an add immediate
                instruction, the immediate operand is essential.",
  "correction_target": "bit_interpreter",
  "correction_feedback": "IMM1 is critical for addi instruction but remains unmapped.
                          Expand search beyond standard positions [0:11]. Check if
                          immediate uses non-contiguous bit ranges or encoding
                          transformations. Examine samples like #0x3 (sample 12) and
                          #0x1e0 (sample 7) to find the correlation."
}
```

The supervisor referenced actual sample values it saw via `get_samples` — the feedback is specific and actionable.

## Worked Example: LEGv8 `add` (correct — caught bit interpreter error)

**Cluster:** `c_4b_024`, 76 members, pattern `add {REG1}, {REG2}, {REG3}`

**Bit Mapping** (problematic):
- REG1 at [3:7] match=100% — correct
- REG3 at [19:23] match=100% — correct
- REG2 at [0:2] match=80% AND REG2_upper at [14:18] match=80% — **suspicious split encoding**

The bit interpreter's LLM invented a "split encoding" explanation for REG2 that doesn't actually work for LEGv8 R-type (where REG2 is at [16:20]).

**Supervisor decision:**

```json
{
  "decision": "correct",
  "reasoning": "REG2 has split encoding with only 80% match rate and no value mapping
                to verify the split encoding logic. REG1 and REG3 have perfect 100%
                match rates, so the issue is specifically with REG2's split encoding.",
  "correction_target": "bit_interpreter",
  "correction_feedback": "REG2 split encoding at [0:2] and [14:18] has 80% match rate
                          but no value mapping. The split encoding formula in notes
                          doesn't work correctly. Consider if REG2 might be at a
                          different position or have a different encoding scheme."
}
```

The supervisor caught an error that would have produced wrong instruction decoding downstream.

## Testing

### Standalone script

```bash
python scripts/supervise.py <clusters_json> <text_analyses_json> <bit_mappings_json> \
    <knowledge_json> <cluster_id> [--model MODEL] [--show-context]
```

| Argument | Description |
|----------|-------------|
| `clusters_json` | Clusters from `cluster.py` |
| `text_analyses_json` | Text analyses from `text_interpret.py` |
| `bit_mappings_json` | Bit mappings from `bit_interpret.py` |
| `knowledge_json` | KB from `knowledge_manage.py` |
| `cluster_id` | Cluster to review |
| `--show-context` | Print the full context sent to the LLM |

Example:

```bash
python scripts/supervise.py clusters.json text_analyses.json bit_mappings.json \
    knowledge.json c_4b_024 --show-context
```

The script runs the supervisor on a single cluster in isolation — useful for debugging decisions and verifying the review logic. It doesn't save any state.

### Unit tests

```bash
pytest tests/test_agents/test_supervisor_v4.py -v
```

| Test Class | Coverage |
|-----------|----------|
| `TestBuildContext` | Context includes cluster results and pipeline stats |
| `TestSupervisorContinue` | Iteration increment, correction clearing |
| `TestSupervisorCorrect` | Correction targeting, iteration preserved |
| `TestSupervisorEscalate` | Escalation behavior |
| `TestSupervisorTerminate` | Termination behavior |
| `TestSupervisorParseFailure` | Invalid JSON handling |
| `TestCorrectionCircuitBreaker` | 3-correction limit enforcement |
| `TestIterationSummary` | Summary creation |
