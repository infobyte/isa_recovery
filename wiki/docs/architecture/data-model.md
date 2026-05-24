# Data Model

All pipeline state lives in `PipelineState`, a `TypedDict` defined in `agents/state.py`. Agents return partial dicts that LangGraph merges via annotated reducer functions.

## PipelineState

### Input Fields (Immutable)

| Field          | Type                 | Description                           |
| -------------- | -------------------- | ------------------------------------- |
| `instructions` | `list[RawInstruction]` | Parsed objdump instructions         |
| `endianness`   | `str`                | `"little"` or `"big"`                |

### Level 0: Clusters

| Field      | Type | Reducer | Description |
| ---------- | ---- | ------- | ----------- |
| `clusters` | `dict[str, Cluster]` | `merge_dicts` | Grouped instructions keyed by cluster ID |

### Level 1: Text Analyses

| Field            | Type | Reducer | Description |
| ---------------- | ---- | ------- | ----------- |
| `text_analyses`  | `dict[str, TextAnalysis]` | `merge_dicts` | Structural pattern per cluster |

### Level 2: Bit Mappings

| Field          | Type | Reducer | Description |
| -------------- | ---- | ------- | ----------- |
| `bit_mappings` | `dict[str, BitMapping]` | `merge_dicts` | Bit-field mappings per cluster |

### Level 3: Knowledge

| Field       | Type | Reducer | Description |
| ----------- | ---- | ------- | ----------- |
| `knowledge` | `dict[str, KnowledgeEntryV4]` | `merge_dicts` | Accumulated ISA knowledge |

### Control Flow

| Field                  | Type           | Description                                  |
| ---------------------- | -------------- | -------------------------------------------- |
| `iteration`            | `int`          | Current pipeline iteration                   |
| `current_cluster`      | `str \| None`  | Cluster ID being processed                   |
| `supervisor_decision`  | `str`          | `"continue"`, `"correct"`, `"escalate"`, `"terminate"` |
| `correction_target`    | `str \| None`  | Agent name to re-run on correction           |
| `correction_feedback`  | `str \| None`  | Supervisor feedback for the targeted agent   |
| `coverage`             | `float`        | Ratio of instructions in DONE clusters       |

### Logging

| Field                 | Type | Reducer | Description |
| --------------------- | ---- | ------- | ----------- |
| `agent_logs`          | `list[AgentLogEntry]` | `append_logs` | Per-iteration agent logs |
| `iteration_summaries` | `list[IterationSummary]` | — | Summary per iteration |
| `error_log`           | `list[ErrorLogEntry]` | `append_logs` | Error lifecycle records |

### Error Handling

| Field              | Type                    | Description                        |
| ------------------ | ----------------------- | ---------------------------------- |
| `error_resolution` | `str \| None`           | Directive from TUI                 |
| `retry_target`     | `str \| None`           | Agent to retry                     |
| `active_error`     | `AgentErrorReport \| None` | Current error being handled     |

### User Control

| Field               | Type        | Description                         |
| ------------------- | ----------- | ----------------------------------- |
| `priority_clusters` | `set[str]`  | User-set priority overrides from TUI |

## Reducers

```python
def merge_dicts(current: dict, new: dict) -> dict:
    """Shallow-merges new keys into current dict."""
    return {**current, **new}

def append_logs(current: list, new: list) -> list:
    """Appends new entries to the log list."""
    return current + new
```

## Enums

### ClusterStatus

```python
class ClusterStatus(Enum):
    PENDING = "pending"
    TEXT_DONE = "text_done"
    BITS_DONE = "bits_done"
    DONE = "done"
    SPLIT = "split"       # replaced by sub-clusters
```

### KnowledgeCategory

```python
class KnowledgeCategory(Enum):
    REGISTER = "register"
    INSTRUCTION = "instruction"
    ADDRESSING_MODE = "addressing_mode"
    TRAIT = "trait"
```

## Dataclass Hierarchy

### Level 0

```python
@dataclass
class ClusterMember:
    address: int           # Integer address
    raw_bytes: bytes       # Raw instruction bytes
    text: str              # Instruction text
    bits: str              # Binary string (MSB-first)
    tokens: list[str]      # Tokenized text

@dataclass
class Cluster:
    id: str                       # e.g. "c_4b_033"
    size: int                     # Instruction byte size
    type_pattern: tuple[str, ...] # Token type pattern
    bit_mask: str                 # Fixed bit mask ('0'/'1'/'x')
    member_count: int
    members: list[ClusterMember]
    status: ClusterStatus         # Default: PENDING
```

### Level 1

```python
@dataclass
class TextAnalysis:
    id: str
    cluster_id: str
    iteration: int
    pattern: str                # e.g. "{REG1} = [{REG2} + {IMM1}]"
    placeholders: dict[str, int]  # e.g. {"REG1": 0, "REG2": 1, "IMM1": 3}
    description: str
    notes: list[str]            # Observations for downstream agents
```

`placeholders` maps placeholder names to column indices in the tokenized instruction text.

### Level 2

```python
@dataclass
class FieldMapping:
    name: str              # Placeholder name (e.g. "REG1")
    pos_start: int         # String position, 0 = MSB; for multi-piece == pieces[0][0]
    pos_end: int           # Inclusive end position; for multi-piece == pieces[0][1]
    width: int             # Number of bits (sum of piece widths for multi-piece)
    match_rate: float      # Confidence 0.0–1.0
    value_mapping: dict | None  # {"r0": 0, "r1": 1, ...} or None for IMM
    encoding_type: str = "direct"
    bank: str | None = None
    pieces: list[tuple[int, int]] | None = None
    # Multi-piece IMM: list of (MSB pos_start, MSB pos_end) per
    # architectural piece, ordered LSB-first in the OPERAND VALUE.
    # Discovered by the bit interpreter when an operand's bits straddle
    # an opcode-fixed gap (e.g. a 22-bit immediate split as 16-low at
    # MSB [0:15] + 6-high at MSB [26:31]). None means single-piece —
    # use pos_start/pos_end as the canonical contiguous range.
    # See [Bit Interpreter](../agents/bit-interpreter.md#multi-piece-imm-discovery).
    composite_fields: list[tuple[int, int]] | None = None
    # Family D auxiliary fields (mantissa + embedded shift count) —
    # legacy: superseded by `solution` when imm_recovery resolves the field.
    solution: dict | None = None
    # Recovered equation from imm_recovery.recover(), serialized via
    # imm_recovery.serialization.solution_to_dict. Round-trip via
    # solution_from_dict(field.solution). When present, this is the
    # canonical encoding description for the KM (verification) and
    # SLEIGH gen (fragment splicing). The legacy encoding_type /
    # composite_fields fields are kept for back-compat with entries
    # produced before imm_recovery integration.
    poc_coverage: float | None = None
    # Cached coverage_ratio from the Solution — the fraction of cluster
    # samples whose recovered equation matches the decoded immediate.
    # The KM downgrades the parent InstructionEntry when this is < 0.95.
    poc_held_out_coverage: float | None = None
    # Coverage on samples held out during recovery (D2 overfit check).
    # None when no held-out evaluation was performed.

@dataclass
class BitMapping:
    id: str
    cluster_id: str
    iteration: int
    fields: list[FieldMapping]
    unmapped_placeholders: list[str]
    unmapped_bit_ranges: list[tuple[int, int]]
    notes: list[str]
    split_request: dict | None    # {"bit_position": int, "reason": str} or None
```

### Level 3: Knowledge Entries

```python
@dataclass
class KnowledgeEntryV4:
    """Base class for all knowledge entries."""
    id: str
    category: KnowledgeCategory
    status: str               # "hypothesis" or "confirmed"
    confidence: float
    evidence: list[str]
    created_iteration: int
    last_updated: int

@dataclass
class RegisterEntry(KnowledgeEntryV4):
    name: str                 # e.g. "r0"
    encoding: int             # e.g. 0

@dataclass
class InstructionEntry(KnowledgeEntryV4):
    cluster_id: str
    size: int                 # Byte size
    opcode_mask: str          # e.g. "1010xxxx0011xxxx"
    opcode_value: str         # e.g. "1010____0011____"
    fields: list[FieldMapping]
    text_pattern: str
    description: str
    sample_count: int
    # Semantic enrichment (populated by KM LLM)
    mnemonic: str | None = None
    instr_category: str | None = None  # alu | load | store | branch | call | …
    affects_flags: bool | None = None
    branch_info: dict | None = None
    # {"field": "IMM1", "relative_to": "inst_start"|"inst_next"|"absolute",
    #  "scale": 4, "signed": true, "isa_switch_bit": bool}
    # Auto-populated from encoding_type tags by _infer_branch_info_from_fields,
    # then refined by the KM LLM. Verified after the LLM call against
    # objdump labels — either via the legacy (relative_to, scale, signed)
    # formula or via Solution.reconstruct() when the field has a Solution.
    semantic: str | None = None  # "REG1 = REG2 + REG3"
    sleigh_fragment: dict | None = None
    # Serialized imm_recovery SleighFragment (display + pattern +
    # disassembly_action + warnings). Populated when any IMM field has a
    # recovered Solution. Consumed by isatools/sleigh.py to splice a
    # disassembly action into the constructor's [ ... ] block when the
    # Solution shape is supported (currently MantissaShift_K), or to
    # surface the fragment as a comment block otherwise.

@dataclass
class AddressingModeEntry(KnowledgeEntryV4):
    pattern: str              # e.g. "[{REG} + {IMM}]"
    components: list[str]
    seen_in_instructions: list[str]

@dataclass
class TraitEntry(KnowledgeEntryV4):
    trait_type: str           # e.g. "instruction_sizes"
    value: dict               # e.g. {"sizes": [2, 4], "total_instructions": 5280}
```

## Supervisor Output

```python
@dataclass
class SupervisorOutput:
    decision: str             # "continue", "correct", "escalate", "terminate"
    reasoning: str
    correction_target: str | None
    correction_feedback: str | None
```
