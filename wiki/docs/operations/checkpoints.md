# Checkpoints

`agents/checkpoint.py` handles saving and loading pipeline state for resume support.

## File Location

Checkpoints are saved as `checkpoint.json` in the configured `logging.output_dir`:

```python
CHECKPOINT_FILENAME = "checkpoint.json"
```

## What's Saved

| Field              | Type                              | Description                    |
| ------------------ | --------------------------------- | ------------------------------ |
| `iteration`        | `int`                             | Current iteration number       |
| `coverage`         | `float`                           | Coverage percentage            |
| `supervisor_decision` | `str`                          | Last supervisor decision       |
| `endianness`       | `str`                             | Byte order                     |
| `knowledge`        | `dict[str, KnowledgeEntryV4]`     | Full knowledge base            |
| `text_analyses`    | `dict[str, TextAnalysis]`         | All text analyses              |
| `bit_mappings`     | `dict[str, BitMapping]`           | All bit mappings               |
| `cluster_statuses` | `dict[str, str]`                  | Cluster ID → status string     |
| `priority_clusters`| `set[str]`                        | User priority overrides        |

## What's NOT Saved

| Field          | Reason                                         |
| -------------- | ---------------------------------------------- |
| `instructions` | Re-parsed from `config.assembly_path` on resume |

This keeps checkpoints small.

## Serialization

### `save_checkpoint(state, output_dir)`

Serializes state to JSON using `_default_serializer` which handles:

- `Enum` → `.value` string
- `bytes` → excluded (not saved)
- `dataclass` → `asdict()` conversion
- `tuple` → `list` conversion

### `load_checkpoint(output_dir)`

Returns the raw parsed dict from `checkpoint.json`, or `None` if no checkpoint exists.

## Reconstruction

When resuming, raw checkpoint dicts must be reconstructed into proper Python objects:

### `reconstruct_text_analyses(raw)`

Rebuilds `TextAnalysis` dataclass instances from plain dicts.

### `reconstruct_bit_mappings(raw)`

Rebuilds `BitMapping` objects, including nested `FieldMapping` instances. Handles `value_mapping` dict reconstruction.

### `reconstruct_v4_knowledge(raw)`

Rebuilds typed `KnowledgeEntryV4` subclasses based on the `category` field:

| Category           | Reconstructed As      |
| ------------------ | --------------------- |
| `"register"`       | `RegisterEntry`       |
| `"instruction"`    | `InstructionEntry`    |
| `"addressing_mode"`| `AddressingModeEntry` |
| `"trait"`          | `TraitEntry`          |

`InstructionEntry` objects also have their nested `FieldMapping` lists reconstructed.

## Resume Flow

1. `load_checkpoint()` reads `checkpoint.json`
2. Raw data passed to `bootstrap_node()` as `resume_data`
3. Bootstrap skips clustering, calls reconstruction functions
4. Pipeline continues from the restored iteration count
5. `select_cluster()` picks the next pending cluster based on restored statuses

## When Checkpoints Are Saved

Checkpoints are saved after each **supervisor node** completion in the main execution loop. This means:

- Every completed cluster iteration is checkpointed
- If the pipeline crashes mid-agent, it resumes from the last completed iteration
- The worst case is re-processing a single cluster
