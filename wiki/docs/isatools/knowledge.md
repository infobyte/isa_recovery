# Knowledge Base

The knowledge base (KB) is a `dict[str, KnowledgeEntryV4]` mapping entry IDs to typed dataclass instances. It lives in `PipelineState.knowledge` and is managed by the **Knowledge Manager** agent — there is no standalone KB module.

## Entry Types

Defined in `agents/models.py`:

| Class                  | Category           | Key Fields                                      |
| ---------------------- | ------------------ | ----------------------------------------------- |
| `RegisterEntry`        | `register`         | `name`, `encoding`                              |
| `InstructionEntry`     | `instruction`      | `cluster_id`, `opcode_mask`, `fields`, `size`   |
| `AddressingModeEntry`  | `addressing_mode`  | `pattern`, `components`, `seen_in_instructions` |
| `TraitEntry`           | `trait`            | `trait_type`, `value`                           |

All entries share a common base (`KnowledgeEntryV4`) with:

- `id`, `category`, `status`, `confidence`
- `evidence`, `created_iteration`, `last_updated`

## Entry Lifecycle

Entries progress through statuses managed by the Knowledge Manager agent:

| Status       | Meaning                            |
| ------------ | ---------------------------------- |
| `hypothesis` | Initial — needs more evidence      |
| `confirmed`  | High confidence, locked in         |
| `tentative`  | Some evidence but below threshold  |
| `rejected`   | Disproven or superseded            |

Auto-confirmation happens when **both** conditions are met:

- `confidence >= confirmation_threshold` (default: 0.85)
- `sample_count >= min_samples_to_confirm` (default: 20)

These thresholds are set in the `knowledge` section of `config.yaml`.

## Serialization

Checkpoint save/load is handled by `agents/checkpoint.py`:

- `save_checkpoint()` — serializes KB entries via `dataclasses.asdict()`
- `reconstruct_v4_knowledge()` — rebuilds typed entry objects from raw JSON
- `reconstruct_text_analyses()` / `reconstruct_bit_mappings()` — same for analysis results

## Querying

The Knowledge Manager agent uses LangChain tools (`agents/tools.py`) to search and inspect the KB:

- `search_kb(category, query)` — filter by category and/or substring match on ID
- `get_entry(entry_id)` — retrieve a single entry
- `add_entry(...)` / `update_entry(...)` — propose changes (appended to an action queue, applied by the node)
