# Bootstrap Agent

`agents/bootstrap.py` performs deterministic pipeline initialization. It parses an objdump file, clusters instructions by structure, computes bit masks, and produces the initial `PipelineState`. No LLM is involved.

## Pipeline Position

```mermaid
flowchart LR
    A["<b>Bootstrap</b>"]:::active --> B["Text Interpreter"]
    B --> C["Bit Interpreter"]
    C --> D["Knowledge Manager"]
    D --> E["Supervisor"]

    classDef active fill:#2d4a3e,stroke:#4a7a62,color:#fff,stroke-width:3px
```

## Input → Process → Output

```mermaid
flowchart TD
    subgraph Input
        I1["Objdump file<br/><i>disassembled instructions</i>"]
        I2["Firmware binary<br/><i>raw bytes</i>"]
        I3["Config<br/><i>endianness, paths</i>"]
    end

    subgraph Process["Clustering Algorithm"]
        P1["Group by byte size"] --> P2["Deduplicate by raw bytes"]
        P2 --> P3["Convert to bit strings"]
        P3 --> P4["Tokenize instruction texts"]
        P4 --> P5["Build type patterns"]
        P5 --> P6["Build global token→column map"]
        P6 --> P7["Find discriminating columns"]
        P7 --> P8["Group by discriminating values"]
    end

    subgraph Output
        O1["Clusters<br/><i>dict of Cluster objects</i>"]
        O2["Traits<br/><i>instruction_sizes, cluster_summary</i>"]
        O3["PipelineState<br/><i>fully initialized</i>"]
    end

    I1 --> P1
    I2 --> P3
    I3 --> P3
    P8 --> O1
    O1 --> O3
    O2 --> O3
```

## Input

- **Objdump file**: disassembled output with addresses, hex bytes, and instruction text
- **Firmware binary**: raw bytes for bit string extraction
- **Config**: endianness (`little`/`big`), file paths

## Process: Clustering Algorithm

Zero-hyperparameter, fully deterministic. Reproducible across runs.

### Step 1: Group by Byte Size

```python
by_size: dict[int, list[RawInstruction]] = defaultdict(list)
for inst in instructions:
    by_size[inst.size].append(inst)
```

2-byte instructions never mix with 4-byte ones. Different byte sizes mean different encoding widths.

### Step 2: Deduplicate by Raw Bytes

```python
seen: dict[bytes, RawInstruction] = {}
for inst in by_size[size]:
    if inst.raw_bytes not in seen:
        seen[inst.raw_bytes] = inst
```

Identical encodings at different addresses are the same instruction. Keeping duplicates would inflate column statistics.

### Step 3: Convert to Bit Strings

Each instruction's `raw_bytes` → binary string via `bytes_to_bits()`.

For **little-endian**, bytes are reversed before conversion (LSB-first in memory → MSB-first in the integer). For **big-endian**, byte order is preserved.

```
b'\x08\x40' little → reverse → b'\x40\x08' → "0100000000001000"
b'\x08\x40' big    → keep    → b'\x08\x40' → "0000100001000000"
```

### Step 4: Tokenize

`tokenize_minimal(text)` converts instruction text into normalized tokens via three passes:

**Pass 1 — Character-level split**: splits on digraphs (`++`, `--`, `>>`, `<<`, `!=`, `+=`, `-=`, `==`) and brackets (`{}()[]`). Everything else accumulates as chunks.

```
"[r1,#4]" → ["[", "r1,#4", "]"]
```

**Pass 2 — Alphanumeric split**: tokens containing alphanumeric characters are split on non-alphanumeric characters (keeping separators). Pure symbols pass through.

```
"r1,#4" → ["r1", ",", "#", "4"]
```

**Pass 3 — Number normalization + sign merging**: decimal/hex literals become `"NUM"`. Adjacent `"-"` + number merge into a single `"NUM"` (verified against original text to avoid false merges).

```
"add r0, r1, r2"    → ["add", "r0", ",", "r1", ",", "r2"]
"ldr r0, [r1, #4]"  → ["ldr", "r0", ",", "[", "r1", ",", "#", "NUM", "]"]
"b -25356"          → ["b", "NUM"]    (sign merged)
```

### Step 5: Build Type Patterns

Each token is classified:

| Input | Classification | Rule |
|-------|---------------|------|
| `"NUM"` | `"NUM"` | Numeric placeholder |
| `","`, `"["`, `"#"` | literal | No alphanumeric characters |
| `"add"`, `"r0"` | `"WORD"` | Contains alphanumeric |

The type pattern is the tuple of classifications:

```
["add", "r0", ",", "r1", ",", "r2"]  → ("WORD", "WORD", ",", "WORD", ",", "WORD")
["ldr", "r0", ",", "[", "r1", ",", "#", "NUM", "]"]
                                      → ("WORD", "WORD", ",", "[", "WORD", ",", "#", "NUM", "]")
```

Instructions with different patterns can't be the same family.

### Step 6: Build Global Token→Column Map

Before analyzing discriminating columns, scan **all** tokenized instructions within the byte-size group and record which column positions each token appears at:

```
"add" → {0}          (only ever at column 0)
"r0"  → {1, 4}       (column 1 in one pattern, column 4 in another)
"r1"  → {1, 3, 4}    (floats across patterns)
```

The **column span** tells you if a token is positionally stable. A mnemonic like `"add"` always sits at column 0 (span=1). A register like `"r0"` floats (span=2+).

!!! warning "Why global, not per-pattern?"
    Using per-pattern span would miss registers that look positionally stable within one pattern but float globally. This was a previous bug that was fixed.

### Step 7: Find Discriminating Columns

`find_discriminating_columns()` examines each column. A column is **discriminating** only if **all four** conditions hold:

| # | Condition | Why |
|---|-----------|-----|
| 1 | `n_unique > 1` | Not fixed (every row the same = no information) |
| 2 | `n_unique < n_rows` | Not all-unique (operand variation, not mnemonic) |
| 3 | `avg_span ≤ 1.5` | Positionally stable (mnemonic, not floating register) |
| 4 | `n_unique ≤ 50% of group` | Few categories (mnemonics have few values) |

### Step 8: Group by Discriminating Column Values

Within each type-pattern group, form the final cluster key by extracting values at discriminating columns:

```python
key = tuple(toks[c] for c in disc_cols) if disc_cols else ("*",)
```

If no discriminating columns are found, all instructions in the pattern group stay in one cluster.

### Post-Clustering: Building Cluster Objects

`_build_clusters()` converts raw cluster dicts into typed `Cluster` objects:

1. **Assigns IDs**: `c_{size}b_{index:03d}` (e.g., `c_4b_033`)
2. **Re-tokenizes** each member → `ClusterMember` with `address`, `raw_bytes`, `text`, `bits`, `tokens`
3. **Computes bit mask** via `identify_fixed_bits()` — each bit position is `'0'` (fixed zero), `'1'` (fixed one), or `'x'` (varies)
4. **Derives type pattern** from first member's tokens

## Output

The bootstrap returns a fully populated `PipelineState`:

| Field | Value |
|-------|-------|
| `clusters` | Dict of `Cluster` objects, all with status `PENDING` |
| `knowledge` | Two `TraitEntry` objects (see below) |
| `iteration` | `0` |
| `coverage` | `0.0` |

### Architecture Traits

| Trait | Content | Example |
|-------|---------|---------|
| `trait:instruction_sizes` | Size distribution + total count | `{"sizes": {"4": 5280, "2": 120}, "total_instructions": 5400}` |
| `trait:cluster_summary` | Cluster counts per size (final, post-subsplit) | `{"total_clusters": 87, "by_size": {"4": 75, "2": 12}}` |
| `trait:endianness` | Byte order | `{"endianness": "little"}` |
| `trait:length_encoding` | Discovered size-decode rule (see [Length Encoding](../isatools/length-encoding.md)) | `{"word_size": 2, "rules": [...], "confidence": 1.0}` |
| `trait:cluster_subsplit` | Sub-split decisions (see [Cluster Sub-Split](../isatools/cluster-subsplit.md)) | `{"config": {...}, "splits_by_approach1": 32, "gated_by_max_leaves": 28, ...}` |

### Cluster Sub-Splitting

After clustering and length-encoding discovery, an additional pass runs to pre-emptively split clusters that mix multiple instruction encodings. The two analyses are:

1. **Approach 1** uses the discovered length-encoding rules to find bits whose value is free under the cluster's size rule. Variability there guarantees a mixture.
2. **Approach 2** computes per-bit fixedness across all clusters of the same size; bits fixed in ≥80% of clusters form a statistical opcode region.

A `max_leaves=4` gate prevents catch-all clusters from exploding into many leaves. A pre-split mask-dedup pass merges bootstrap clusters that share an identical mask but differ only in token-shape.

The pass is opt-out via `config.subsplit.enabled = false`. See [Cluster Sub-Split](../isatools/cluster-subsplit.md) for the full algorithm and rationale.

## Worked Example: LEGv8

**Input:** 8 instructions from an objdump file (all 4-byte):

```
0x100: add r0, r1, r2
0x104: add r3, r4, r5
0x108: sub r0, r1, r2
0x10c: ldr r0, [r1, #4]
0x110: ldr r2, [r3, #8]
0x114: str r0, [r1, #4]
0x118: mov r0, r1
0x11c: add r0, r1, r2    ← duplicate bytes of 0x100
```

**Step 1 — Group by size:** All 8 are 4-byte → one group.

**Step 2 — Dedup:** `0x11c` has identical bytes to `0x100` → dropped. 7 unique.

**Step 3 — Bit strings:** Each instruction's bytes converted to 32-bit binary string.

**Step 4 — Tokenize:**

| Address | Tokens |
|---------|--------|
| 0x100 | `["add", "r0", ",", "r1", ",", "r2"]` |
| 0x108 | `["sub", "r0", ",", "r1", ",", "r2"]` |
| 0x10c | `["ldr", "r0", ",", "[", "r1", ",", "#", "NUM", "]"]` |
| 0x118 | `["mov", "r0", ",", "r1"]` |

**Step 5 — Type patterns → 3 groups:**

| Group | Pattern | Members |
|-------|---------|---------|
| A | `(WORD, WORD, ",", WORD, ",", WORD)` | add, add, sub |
| B | `(WORD, WORD, ",", "[", WORD, ",", "#", NUM, "]")` | ldr, ldr, str |
| C | `(WORD, WORD, ",", WORD)` | mov |

**Step 7 — Discriminating columns for Group A:**

| Col | Values | Unique | All-unique? | Avg span | ≤50%? | Discriminating? |
|-----|--------|--------|-------------|----------|-------|-----------------|
| 0 | add, add, sub | 2 | No | 1.0 | Yes | **YES** |
| 1 | r0, r3, r0 | 2 | No | 2.0 | — | No (span) |

**Step 8 — Final clusters:**

- Group A, col 0 = `"add"` → cluster `c_4b_000`: `{add r0,r1,r2; add r3,r4,r5}`
- Group A, col 0 = `"sub"` → cluster `c_4b_001`: `{sub r0,r1,r2}`
- Group B, col 0 = `"ldr"` → cluster `c_4b_002`: `{ldr r0,[r1,#4]; ldr r2,[r3,#8]}`
- Group B, col 0 = `"str"` → cluster `c_4b_003`: `{str r0,[r1,#4]}`
- Group C → cluster `c_4b_004`: `{mov r0,r1}`

## Cluster Selection

`next_cluster()` picks the next pending cluster:

1. If `priority_clusters` is set and has pending members, narrow to that subset
2. Sort by `member_count` descending — larger clusters first (more evidence, higher coverage gain)
3. Break ties by count of fixed bits in `bit_mask` descending — more constrained first
4. Return top candidate's ID, or `None` if queue empty

## Resume Support

When `resume_data` is provided (from `--resume` flag):

1. Skip re-parsing and re-clustering
2. Restore `text_analyses`, `bit_mappings`, `knowledge` from checkpoint
3. Restore cluster statuses (ignoring IDs that no longer exist)
4. Restore `iteration`, `coverage`, and `priority_clusters`

Binary data and instructions are always re-derived from config paths (not stored in checkpoints).

### Synthetic-Subset Mode

For focused integration testing, the bootstrap recognizes a `_synthetic_subset: true` sentinel in `resume_data`. When set, the bootstrap **drops every cluster that isn't listed in the checkpoint's `cluster_statuses`** after re-clustering completes:

```python
if resume_data.get("_synthetic_subset"):
    listed = set(resume_data.get("cluster_statuses", {}).keys())
    clusters = {cid: c for cid, c in clusters.items() if cid in listed}
```

This lets a snapshot pin down a hand-picked set of clusters (e.g. one canary per bit-interpreter phase) while preserving each cluster's full membership and bit mask exactly as the deterministic clustering pass produced them. The checkpoint is built by `scripts/build_synthetic_snapshot.py`, which:

1. Bootstraps from the real firmware so every retained cluster is byte-for-byte identical to a normal run.
2. Filters to a user-supplied target list (default targets cover one Phase 1, Phase 2-single, Phase 2.5, Phase 2.7, Phase 3, and post-subsplit cluster for pi32v2).
3. Writes a checkpoint with only those clusters as `PENDING` and the `_synthetic_subset: true` flag set.

The checkpoint loader persists the sentinel through save/load (`agents/checkpoint.py`), so a `--resume` cycle on a synthetic snapshot stays in subset mode for every iteration. Removing the clusters (rather than marking the non-targets `DONE`) keeps log noise minimal and makes coverage numbers meaningful on a synthetic run.

The mode is invisible to non-synthetic runs — the sentinel defaults to absent, and the filter is a no-op when it's not set.

## Testing

Standalone clustering script:

```bash
python scripts/cluster.py <objdump_path> <output_json> [--endianness little|big] [--html report.html]
```

Example:

```bash
python scripts/cluster.py integration_tests/legv8/legv8.asm output/clusters.json --html output/report.html
```

The HTML report provides an interactive view with expandable clusters, sortable table, and bit mask visualization.

Unit tests:

```bash
pytest tests/test_agents/test_bootstrap.py -v
```
