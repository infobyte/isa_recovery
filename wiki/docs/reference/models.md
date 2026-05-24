# Data Models Reference

Complete reference for all dataclasses and enums across `isatools/models.py` and `agents/models.py`.

## ISA Tools Models (`isatools/models.py`)

### Enums

#### FieldType

```python
class FieldType(Enum):
    REGISTER = "register"
    IMMEDIATE = "immediate"
    LABEL = "label"
    FLAG = "flag"
    SUB_OPCODE = "sub_opcode"
    UNKNOWN = "unknown"
```

#### TokenType

```python
class TokenType(Enum):
    REGISTER = "register"
    IMMEDIATE = "immediate"
    LABEL = "label"
    OPERATOR = "operator"
    BRACKET = "bracket"
    PUNCTUATION = "punctuation"
    KEYWORD = "keyword"
    UNKNOWN = "unknown"
```

#### KnowledgeStatus

```python
class KnowledgeStatus(Enum):
    HYPOTHESIS = "hypothesis"
    CONFIRMED = "confirmed"
    REVISED = "revised"
    DEPRECATED = "deprecated"
```

#### ManagerAction

```python
class ManagerAction(Enum):
    ADDED = "added"
    MERGED = "merged"
    REJECTED = "rejected"
    CONFLICT = "conflict"
    UPDATED = "updated"
```

#### SupervisorDecision

```python
class SupervisorDecision(Enum):
    CONTINUE = "continue"
    TERMINATE = "terminate"
    PAUSE = "pause"
```

### Dataclasses

#### RawInstruction

From objdump parsing.

| Field       | Type   | Description               |
| ----------- | ------ | ------------------------- |
| `address`   | `str`  | Hex address               |
| `raw_bytes` | `str`  | Hex byte string           |
| `text`      | `str`  | Instruction text          |
| `size`      | `int`  | Byte count                |

#### AgentLogEntry

Per-agent execution log.

| Field               | Type         | Description                    |
| ------------------- | ------------ | ------------------------------ |
| `agent`             | `str`        | Agent name                     |
| `iteration`         | `int`        | Pipeline iteration             |
| `timestamp`         | `str`        | ISO timestamp                  |
| `tools_called`      | `list[str]`  | Tool names invoked             |
| `reasoning`         | `str`        | Agent's reasoning summary      |
| `knowledge_changes` | `list[str]`  | KB changes made                |
| `output_summary`    | `str`        | Summary of output              |

#### IterationSummary

Per-iteration pipeline summary.

| Field                  | Type    | Description                    |
| ---------------------- | ------- | ------------------------------ |
| `iteration`            | `int`   | Iteration number               |
| `coverage_before`      | `float` | Coverage at start              |
| `coverage_after`       | `float` | Coverage at end                |
| `coverage_delta`       | `float` | Change                         |
| `instructions_learned` | `int`   | New instructions mapped        |
| `knowledge_entries_*`  | `int`   | Various entry count metrics    |
| `conflicts_resolved`   | `int`   | Conflicts resolved             |
| `target_description`   | `str`   | What was processed             |
| `supervisor_decision`  | `str`   | Decision made                  |
| `supervisor_reasoning` | `str`   | Reasoning                      |
| `duration_seconds`     | `float` | Wall-clock duration            |
| `agent_logs`           | `list`  | Agent log entries              |

---

## Agent Models (`agents/models.py`)

### Enums

#### ClusterStatus

```python
class ClusterStatus(Enum):
    PENDING = "pending"
    TEXT_DONE = "text_done"
    BITS_DONE = "bits_done"
    DONE = "done"
    SPLIT = "split"       # replaced by sub-clusters
```

#### KnowledgeCategory

```python
class KnowledgeCategory(Enum):
    REGISTER = "register"
    INSTRUCTION = "instruction"
    ADDRESSING_MODE = "addressing_mode"
    TRAIT = "trait"
```

### Level 0: Clusters

#### ClusterMember

| Field       | Type         | Description                     |
| ----------- | ------------ | ------------------------------- |
| `address`   | `int`        | Integer address                 |
| `raw_bytes` | `bytes`      | Raw instruction bytes           |
| `text`      | `str`        | Instruction text                |
| `bits`      | `str`        | Binary string (MSB-first)       |
| `tokens`    | `list[str]`  | Tokenized text                  |

#### Cluster

| Field          | Type                   | Description                |
| -------------- | ---------------------- | -------------------------- |
| `id`           | `str`                  | e.g. `"c_4b_033"`         |
| `size`         | `int`                  | Byte size                  |
| `type_pattern` | `tuple[str, ...]`      | Token type pattern         |
| `bit_mask`     | `str`                  | Fixed bit mask             |
| `member_count` | `int`                  | Number of members          |
| `members`      | `list[ClusterMember]`  | Member instructions        |
| `status`       | `ClusterStatus`        | Processing status          |

### Level 1: Text Analysis

#### TextAnalysis

| Field          | Type              | Description                              |
| -------------- | ----------------- | ---------------------------------------- |
| `id`           | `str`             | Analysis ID (e.g. `"ta_c_4b_024"`)       |
| `cluster_id`   | `str`             | Parent cluster                           |
| `iteration`    | `int`             | When created                             |
| `pattern`      | `str`             | e.g. `"{REG1} = [{REG2} + {IMM1}]"`     |
| `placeholders` | `dict[str, int]`  | `{"REG1": 0, "REG2": 1, "IMM1": 3}`     |
| `description`  | `str`             | Human-readable description               |
| `notes`        | `list[str]`       | Observations for downstream agents       |

### Level 2: Bit Mapping

#### FieldMapping

| Field           | Type              | Description                         |
| --------------- | ----------------- | ----------------------------------- |
| `name`          | `str`             | Placeholder name                    |
| `pos_start`     | `int`             | Start bit (0=MSB)                   |
| `pos_end`       | `int`             | End bit (inclusive)                  |
| `width`         | `int`             | Number of bits                      |
| `match_rate`    | `float`           | Confidence 0.0–1.0                  |
| `value_mapping` | `dict \| None`    | `{"r0": 0, ...}` or None for IMM   |

#### BitMapping

| Field                   | Type                     | Description             |
| ----------------------- | ------------------------ | ----------------------- |
| `id`                    | `str`                    | Mapping ID (e.g. `"bm_c_4b_024"`) |
| `cluster_id`            | `str`                    | Parent cluster          |
| `iteration`             | `int`                    | When created            |
| `fields`                | `list[FieldMapping]`     | Mapped fields           |
| `unmapped_placeholders` | `list[str]`              | Unresolved placeholders |
| `unmapped_bit_ranges`   | `list[tuple[int, int]]`  | Unassigned bit ranges   |
| `notes`                 | `list[str]`              | Analysis notes          |
| `split_request`         | `dict \| None`           | `{"bit_position": int, "reason": str}` or None |

### Level 3: Knowledge Entries

#### KnowledgeEntryV4 (Base)

| Field              | Type                 | Description              |
| ------------------ | -------------------- | ------------------------ |
| `id`               | `str`                | Entry ID                 |
| `category`         | `KnowledgeCategory`  | Entry type               |
| `status`           | `str`                | `"hypothesis"` / `"confirmed"` |
| `confidence`       | `float`              | 0.0–1.0                  |
| `evidence`         | `list[str]`          | Supporting evidence      |
| `created_iteration`| `int`                | When created             |
| `last_updated`     | `int`                | Last modification        |

#### RegisterEntry (extends KnowledgeEntryV4)

| Field      | Type  | Description              |
| ---------- | ----- | ------------------------ |
| `name`     | `str` | Register name (e.g. `"r0"`) |
| `encoding` | `int` | Encoding value (e.g. `0`) |

#### InstructionEntry (extends KnowledgeEntryV4)

| Field          | Type                 | Description                   |
| -------------- | -------------------- | ----------------------------- |
| `cluster_id`   | `str`                | Source cluster                 |
| `size`         | `int`                | Byte size                      |
| `opcode_mask`  | `str`                | e.g. `"1010xxxx0011xxxx"`     |
| `opcode_value` | `str`                | Fixed opcode bits              |
| `fields`       | `list[FieldMapping]` | Operand field mappings         |
| `text_pattern` | `str`                | Display pattern                |
| `description`  | `str`                | Instruction description        |
| `sample_count` | `int`                | Number of cluster members      |

#### AddressingModeEntry (extends KnowledgeEntryV4)

| Field                  | Type         | Description               |
| ---------------------- | ------------ | ------------------------- |
| `pattern`              | `str`        | e.g. `"[{REG} + {IMM}]"` |
| `components`           | `list[str]`  | Component names           |
| `seen_in_instructions` | `list[str]`  | Instruction IDs using it  |

#### TraitEntry (extends KnowledgeEntryV4)

| Field        | Type   | Description                      |
| ------------ | ------ | -------------------------------- |
| `trait_type` | `str`  | e.g. `"instruction_sizes"`       |
| `value`      | `dict` | e.g. `{"sizes": [2, 4], "total_instructions": 5280}` |

### Supervisor Output

#### SupervisorOutput

| Field                 | Type           | Description              |
| --------------------- | -------------- | ------------------------ |
| `decision`            | `str`          | Decision type            |
| `reasoning`           | `str`          | Explanation              |
| `correction_target`   | `str \| None`  | Agent to re-run          |
| `correction_feedback` | `str \| None`  | Guidance for agent       |
