# Clustering Algorithm

`isatools/bootstrap.py` implements a zero-hyperparameter, fully deterministic clustering algorithm that groups disassembled instructions into families sharing the same opcode/encoding. No LLM, no tunable parameters. Reproducible across runs.

## Pipeline Overview

```
Raw instructions (from objdump)
    │
    ▼
┌─────────────────────────────────┐
│  0. Filter <unknown instruction>│  Disassembler failures: same tokenized
│     samples (case-insensitive)  │  text spans every architectural opcode,
└────────────┬────────────────────┘  so they pollute opcode masks.
             │
             ▼
┌─────────────────────────────────┐
│  3a. Group by byte size         │  [2-byte], [4-byte], ...
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│  3b. Deduplicate by raw bytes   │  Identical encodings → keep first
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│  3c. Convert to bit strings     │  Endianness-aware byte→bit conversion
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│  3d. Tokenize                   │  "add r0, r1, r2" → ["add", "r0", ",", "r1", ",", "r2"]
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│  3e. Build type patterns        │  Each token → WORD / NUM / literal symbol
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│  3f. Build global token→column  │  Track which columns each token appears at
│      map                        │  across ALL patterns in this size group
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│  3g. Find discriminating        │  Identify mnemonic/sub-opcode columns
│      columns                    │  (4 conditions must hold)
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│  3h. Group by discriminating    │  Final clusters: same size + pattern +
│      column values              │  discriminating values
└─────────────────────────────────┘
```

## Running Example

Throughout this page we trace these 8 instructions (all 4-byte):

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

---

## 3a. Group by Byte Size

```python
by_size: dict[int, list[RawInstruction]] = defaultdict(list)
for inst in instructions:
    by_size[inst.size].append(inst)
```

Trivial partition. 2-byte instructions never mix with 4-byte ones. Different byte sizes mean different encoding widths — physically impossible to be the same instruction family.

In our example all 8 are 4-byte → one group.

## 3b. Deduplicate by Raw Bytes

```python
seen: dict[bytes, RawInstruction] = {}
for inst in by_size[size]:
    if inst.raw_bytes not in seen:
        seen[inst.raw_bytes] = inst
unique = list(seen.values())
```

`0x11c` has identical bytes to `0x100` → dropped. We keep 7 unique instructions.

Duplicate encodings are the same instruction at different addresses. They add no discriminating information and would inflate cluster column statistics.

## 3c. Convert to Bit Strings

```python
items = [(inst, bytes_to_bits(inst.raw_bytes, endianness)) for inst in unique]
```

Each instruction's `raw_bytes` → binary string via `bytes_to_bits()`.

For **little-endian**, bytes are reversed before conversion (LSB-first in memory → MSB-first in the integer). For **big-endian**, byte order is preserved.

```
b'\x08\x40' little → reverse → b'\x40\x08' → "0100000000001000"
b'\x08\x40' big    → keep    → b'\x08\x40' → "0000100001000000"
```

The bit string must represent the instruction as the CPU sees it (a single integer), not as memory stores it.

## 3d. Tokenize

`tokenize_minimal(text)` converts instruction text into a list of normalized tokens. It runs three passes:

### Pass 1 — Character-level split

Iterates each whitespace-separated chunk character by character:

- If the next 2 chars form a **digraph** (`++`, `--`, `>>`, `<<`, `!=`, `+=`, `-=`, `==`) → emit as one token, advance 2
- If current char is a **bracket** (`{}()[]`) → emit as one token, advance 1
- Otherwise → accumulate chars until hitting a bracket or digraph, emit the accumulated chunk

This handles structural delimiters but leaves everything else as blobs:

```
"[r1,#4]" → ["[", "r1,#4", "]"]
```

### Pass 2 — Alphanumeric split

For each token from pass 1:

- If it contains **any** alphanumeric character → split on every non-alphanumeric character using `re.split(r"([^a-zA-Z0-9])", tok)`. The capturing group keeps separators as tokens too. Empty strings are filtered.
- If it's pure symbols (no alphanumeric) → keep as-is

```
"r1,#4" → ["r1", ",", "#", "4"]
"+="    → "+="  (pure symbols, already emitted by pass 1)
```

### Pass 3 — Number normalization + sign merging

Two sub-steps:

1. **Identify merge candidates:** Scan for positions where token `i` is `"-"` and token `i+1` is a number (decimal or hex literal). An extra guard checks that the concatenation (e.g. `"-25356"`) appears as a substring in the **original text**. This ensures we only merge signs that were actually adjacent in the input, not signs that ended up next to numbers coincidentally after splitting.

2. **Normalize and merge:** Every token goes through `_normalize_number()` — decimal/hex literals become `"NUM"`. At merge positions, `"-"` + `"NUM"` collapse into a single `"NUM"`, skipping both tokens. Everything else passes through.

### Full example

```
"add r0, r1, r2"    → ["add", "r0", ",", "r1", ",", "r2"]
"ldr r0, [r1, #4]"  → ["ldr", "r0", ",", "[", "r1", ",", "#", "NUM", "]"]
"b -25356"          → ["b", "NUM"]          (sign merged with number)
"b 21776"           → ["b", "NUM"]          (same pattern — no cluster split on sign)
```

## 3e. Build Type Patterns

Each token is classified by `_token_type()`:

| Input              | Classification | Rule                       |
|--------------------|----------------|----------------------------|
| `"NUM"`            | `"NUM"`        | Numeric placeholder        |
| `","`, `"["`, `"#"` | literal      | No alphanumeric characters |
| `"add"`, `"r0"`   | `"WORD"`       | Contains alphanumeric      |

The type pattern is the tuple of classifications for all tokens:

```
["add", "r0", ",", "r1", ",", "r2"]  → ("WORD", "WORD", ",", "WORD", ",", "WORD")
["sub", "r0", ",", "r1", ",", "r2"]  → ("WORD", "WORD", ",", "WORD", ",", "WORD")  ← same!
["ldr", "r0", ",", "[", "r1", ",", "#", "NUM", "]"]
                                      → ("WORD", "WORD", ",", "[", "WORD", ",", "#", "NUM", "]")
["str", "r0", ",", "[", "r1", ",", "#", "NUM", "]"]
                                      → ("WORD", "WORD", ",", "[", "WORD", ",", "#", "NUM", "]")  ← same!
["mov", "r0", ",", "r1"]             → ("WORD", "WORD", ",", "WORD")
```

This produces 3 pattern groups:

| Group | Pattern | Members |
|-------|---------|---------|
| A | `(WORD, WORD, ",", WORD, ",", WORD)` | `add r0,r1,r2` / `add r3,r4,r5` / `sub r0,r1,r2` |
| B | `(WORD, WORD, ",", "[", WORD, ",", "#", NUM, "]")` | `ldr r0,[r1,#4]` / `ldr r2,[r3,#8]` / `str r0,[r1,#4]` |
| C | `(WORD, WORD, ",", WORD)` | `mov r0,r1` |

Instructions with different structural shapes can't be the same family. `add r0, r1, r2` and `ldr r0, [r1, #4]` have fundamentally different operand structures.

## 3f. Build Global Token→Column Map

Before analyzing discriminating columns, we scan **all** tokenized instructions within this byte-size group (across all patterns) and record which column positions each token string has appeared at:

```python
global_token_columns: dict[str, set[int]] = defaultdict(set)
for _, _, toks in tokenized:
    for col, tok in enumerate(toks):
        global_token_columns[tok].add(col)
```

```
"add" → {0}          (only ever at column 0)
"sub" → {0}          (only ever at column 0)
"ldr" → {0}
"r0"  → {1, 4}       (column 1 in group A/C, column 4 in group B)
"r1"  → {1, 3, 4}    (floats around across patterns)
","   → {2, 4, 5}    (structural, everywhere)
```

The **column span** of a token tells you whether it's positionally stable. A mnemonic like `"add"` always sits at column 0 (span=1). A register like `"r0"` floats across columns (span=2+).

!!! warning "Why global, not per-pattern?"
    The discriminating column filter uses this **global** span, not per-pattern span. Without global context, a register like `"x0"` might look positionally stable within one pattern (only appears at column 1) but actually floats across many patterns. Using per-pattern span would over-split clusters. This was a previous bug that was fixed.

## 3g. Find Discriminating Columns

`find_discriminating_columns()` examines each column position within a type-pattern group. A column is **discriminating** only if **all four** conditions hold:

| # | Condition | What it means | Why it matters |
|---|-----------|---------------|----------------|
| 1 | `n_unique > 1` | Not fixed | A column where every row says `","` tells us nothing |
| 2 | `n_unique < n_rows` | Not all-unique | All-unique values means operand variation, not mnemonic identity |
| 3 | `avg_span ≤ 1.5` | Positionally stable | Tokens appearing at 1–2 columns are mnemonics/opcodes; floating tokens are operands |
| 4 | `n_unique ≤ 50% of group` | Few categories | Mnemonics have few distinct values; operands have many |

### Worked example — Group A

Group A has pattern `(WORD, WORD, ",", WORD, ",", WORD)` with 3 members:

| | Col 0 | Col 1 | Col 2 | Col 3 | Col 4 | Col 5 |
|---|-------|-------|-------|-------|-------|-------|
| **Inst 1** | add | r0 | , | r1 | , | r2 |
| **Inst 2** | add | r3 | , | r4 | , | r5 |
| **Inst 3** | sub | r0 | , | r1 | , | r2 |

Analysis per column:

| Col | Values | Unique | All-unique? | Avg global span | ≤50% of 3? | Discriminating? |
|-----|--------|--------|-------------|-----------------|-------------|-----------------|
| 0 | `add, add, sub` | 2 | No | `add`→{0}, `sub`→{0} → avg **1.0** | 2 ≤ 1.5 | **YES** |
| 1 | `r0, r3, r0` | 2 | No | `r0`→{1,4}, `r3`→{1,4} → avg **2.0** | — | No (span > 1.5) |
| 2 | `",", ",", ","` | 1 | — | — | — | No (fixed) |
| 3 | `r1, r4, r1` | 2 | No | `r1`→{1,3,4}, `r4`→{3} → avg **2.5** | — | No (span > 1.5) |
| 4 | `",", ",", ","` | 1 | — | — | — | No (fixed) |
| 5 | `r2, r5, r2` | 2 | No | `r2`→{1,5}, `r5`→{5} → avg **1.5** | 2 ≤ 1.5 | **YES** |

!!! note
    Column 5 passes all four conditions in this example. In real data with more instructions, register tokens would have higher span and more unique values, preventing them from being discriminating. The algorithm is designed for populations larger than this toy example.

**Result:** Column 0 (and 5) are discriminating. The key insight: **column 0 is the mnemonic**, which is exactly what we want to split on.

## 3h. Group by Discriminating Column Values

Within each type-pattern group, form the final key by extracting values at each discriminating column:

```python
key = tuple(toks[c] for c in disc_cols) if disc_cols else ("*",)
```

**Group A**, discriminating columns = [0, 5]:

- `key = ("add", "r2")` → cluster: `{add r0,r1,r2}`
- `key = ("add", "r5")` → cluster: `{add r3,r4,r5}`
- `key = ("sub", "r2")` → cluster: `{sub r0,r1,r2}`

!!! note
    In this toy example, column 5 causes over-splitting (the two `add` instructions end up in separate clusters). With real data containing hundreds of instructions, column 5 wouldn't pass condition 4 (too many unique register values). The algorithm works correctly at scale.

**Group B**, discriminating columns = [0] (assuming `ldr` vs `str`):

- `key = ("ldr",)` → cluster: `{ldr r0,[r1,#4]; ldr r2,[r3,#8]}`
- `key = ("str",)` → cluster: `{str r0,[r1,#4]}`

**Group C** — only 1 member (`mov`). No column can be discriminating (n_unique is always either 1 or equal to n_rows=1). Every instruction stays in a single cluster with key `("*",)`.

If **no** discriminating columns are found, all instructions in the pattern group stay in one cluster.

## Output Format

`cluster_instructions()` returns `list[list[dict]]` — a list of clusters, each containing:

```python
[
    {"address": 0x100, "bytes": "...", "text": "add r0, r1, r2", "bits": "0011..."},
    {"address": 0x104, "bytes": "...", "text": "add r3, r4, r5", "bits": "0011..."},
]
```

## Post-Clustering: Building Cluster Objects

After `cluster_instructions()` returns, `agents/bootstrap.py:_build_clusters()` converts the raw dicts into typed `Cluster` objects:

1. **Assigns IDs** in format `c_{size}b_{index:03d}` — e.g., `c_4b_033` (the 34th cluster of 4-byte instructions, 0-indexed)
2. **Re-tokenizes** each member → `ClusterMember` objects with `address`, `raw_bytes`, `text`, `bits`, `tokens`
3. **Computes bit mask** via `identify_fixed_bits()` — classifies each bit position as `'0'` (fixed zero), `'1'` (fixed one), or `'x'` (varies across members)
4. **Derives type pattern** from first member's tokens

### Cluster data model

| Field          | Type                  | Description                                    |
|----------------|-----------------------|------------------------------------------------|
| `id`           | `str`                 | Unique cluster ID (e.g., `c_4b_033`)           |
| `size`         | `int`                 | Byte size of all instructions in cluster       |
| `type_pattern` | `tuple[str, ...]`     | Structural shape from token classification     |
| `bit_mask`     | `str`                 | Fixed bit mask (`0`/`1`/`x` per bit position)  |
| `member_count` | `int`                 | Number of instructions in cluster              |
| `members`      | `list[ClusterMember]` | The actual instructions                        |
| `status`       | `ClusterStatus`       | Initial: `PENDING`                             |

## Post-Clustering: Architecture Traits

The bootstrap node writes two `TraitEntry` objects to the knowledge base:

- **`trait:instruction_sizes`** — size distribution, e.g., `{2: 10567, 4: 5280}`, total instruction count
- **`trait:cluster_summary`** — total clusters and per-size cluster counts

## Token Statistics

`compute_token_stats(clusters)` provides additional analysis after clustering:

**Global stats** — for each token across all clusters:

- `clusters`: how many clusters contain this token
- `column_span`: how many distinct column positions it occupies
- `column_occurrences`: `{col_index: count}` across all clusters

**Per-cluster stats** — for each token within a single cluster:

- `column_occurrences`: `{col_index: count}` within this cluster
- `instruction_count`: how many instructions in the cluster contain this token

## Design Decisions

1. **No ML/hyperparameters** — entirely token-frequency heuristics. Reproducible across runs.
2. **Global token span** — prevents over-splitting when a register name happens to look positionally stable within one pattern group but floats globally.
3. **Sign merging** — `-25356` and `21776` produce the same token pattern (`NUM`), so they cluster together instead of splitting on immediate sign.
4. **Dedup before clustering** — avoids letting frequent instructions (like `nop`) dominate column statistics.
5. **Sorted iteration** — pattern groups and sub-groups are iterated in sorted order, making cluster ID assignment deterministic even across Python versions.
