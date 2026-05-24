# Text Interpreter

`agents/text_interpreter.py` is the first LLM agent in the pipeline. It takes a cluster of instructions and produces a **TextAnalysis** with two equally important components: a **structural pattern** (fixed tokens stay literal, varying tokens become named placeholders) and a **semantic description** (instruction category, data flow, side effects). This is purely text-based; no bit analysis happens here.

## Pipeline Position

```mermaid
flowchart LR
    A["Bootstrap"] --> B["<b>Text Interpreter</b>"]:::active
    B --> C["Bit Interpreter"]
    C --> D["Knowledge Manager"]
    D --> E["Supervisor"]

    classDef active fill:#3d3058,stroke:#6a5a8e,color:#fff,stroke-width:3px
```

## Input → Process → Output

```mermaid
flowchart TD
    subgraph Input
        I1["Cluster<br/><i>members with tokens</i>"]
        I2["Column stats<br/><i>precomputed frequencies</i>"]
    end

    subgraph Process
        P1["LLM analyzes<br/>fixed vs varying columns"]
        P2["Classify each varying<br/>column as REG/IMM/OP/MOD"]
        P3["Build pattern string<br/>+ semantic description"]
    end

    subgraph Output
        O1["TextAnalysis<br/><i>pattern + placeholders<br/>+ description + notes</i>"]
    end

    I1 --> P1
    I2 --> P1
    P1 --> P2
    P2 --> P3
    P3 --> O1
```

## Input

The text interpreter receives a single cluster selected by the supervisor. The context sent to the LLM contains:

1. **Cluster metadata** — ID, byte size, member count, type pattern
2. **Sample instructions** — first 20 members with text and token lists
3. **Column value statistics** — precomputed unique value counts and frequencies for every token column (computed by `compute_column_stats()` from `agents/tools.py`)
4. **Correction feedback** — optionally, supervisor feedback if this is a re-run

### Example context (LEGv8 `add` cluster)

```
## Cluster: c_4b_024
- Byte size: 4
- Members: 76
- Token columns: 6
- Type pattern: WORD WORD , WORD , WORD

## Sample Instruction Texts (first 20)

  0. add x19, x16, x6
     tokens: ['add', 'x19', ',', 'x16', ',', 'x6']
  1. add x14, x7, x6
     tokens: ['add', 'x14', ',', 'x7', ',', 'x6']
  2. add x2, x8, x10
     tokens: ['add', 'x2', ',', 'x8', ',', 'x10']
  ...

## Column Value Statistics

Column 0 — 1 unique values, 76 total
  {'add': 76}

Column 1 — 24 unique values, 76 total
  {'x8': 10, 'x14': 6, 'x2': 5, 'x19': 5, ...}

Column 2 — 1 unique values, 76 total
  {',': 76}

Column 3 — 22 unique values, 76 total
  {'x29': 7, 'x8': 6, 'x16': 5, ...}

Column 4 — 1 unique values, 76 total
  {',': 76}

Column 5 — 22 unique values, 76 total
  {'x6': 8, 'x10': 7, 'x12': 5, ...}
```

The column stats are precomputed over **all** cluster members (not just the 20 samples), so the LLM has full population statistics without needing tool calls.

## Output

A `TextAnalysis` dataclass:

```python
@dataclass
class TextAnalysis:
    id: str              # "ta_{cluster_id}"
    cluster_id: str
    iteration: int
    pattern: str         # "{REG1} = [{REG2} + {IMM1}]"
    placeholders: dict   # name → column index
    description: str     # category, data flow, side effects
    notes: list[str]     # observations for the bit interpreter
```

The cluster status moves from `PENDING` → `TEXT_DONE`.

## Placeholder Types

| Prefix | Meaning | Examples | Typical encoding |
|--------|---------|----------|-----------------|
| `REG`  | Register operand | r0, sp, x5, $f0 | 3–5 bit register field |
| `IMM`  | Numeric value | hex/decimal numbers, addresses, offsets | Variable-width immediate field |
| `OP`   | Opcode/mnemonic that varies within the cluster | add/sub, call/goto, ldr/str | Opcode bits |
| `MOD`  | Instruction modifier | h/l (register half), u/s (signed/unsigned), usat/ssat (saturation mode) | 1–3 flag bits |

Placeholders are numbered by column position (leftmost first): `REG1`, `REG2`, `IMM1`, etc.

## Worked Examples (LEGv8)

### Example 1: R-type addition (`c_4b_024`)

**Input cluster:** 76 instructions, all `add Xd, Xn, Xm`

**Column analysis:**

| Column | Values | Classification |
|--------|--------|----------------|
| 0 | `{'add': 76}` — 1 unique | Fixed literal |
| 1 | `{'x8': 10, 'x14': 6, ...}` — 24 unique | `{REG1}` |
| 2 | `{',': 76}` — 1 unique | Fixed literal |
| 3 | `{'x29': 7, 'x8': 6, ...}` — 22 unique | `{REG2}` |
| 4 | `{',': 76}` — 1 unique | Fixed literal |
| 5 | `{'x6': 8, 'x10': 7, ...}` — 22 unique | `{REG3}` |

**Output:**
```json
{
  "pattern": "add {REG1}, {REG2}, {REG3}",
  "placeholders": {"REG1": 1, "REG2": 3, "REG3": 5},
  "description": "Arithmetic addition (3-operand register). Adds the values in REG2 and REG3 and stores the result in REG1. REG1 is the destination, REG2 and REG3 are sources. May affect processor flags.",
  "notes": ["all operands are x-registers (x0-x30)"]
}
```

### Example 2: Conditional branch (`c_4b_004`)

**Input cluster:** 3 instructions, all `b.gt #address`

The tokenizer splits `b.gt` into `['b', '.', 'gt']` and `#0x400078` into `['#', 'NUM']`.

**Column analysis:**

| Column | Values | Classification |
|--------|--------|----------------|
| 0 | `{'b': 3}` | Fixed literal |
| 1 | `{'.': 3}` | Fixed literal |
| 2 | `{'gt': 3}` | Fixed literal |
| 3 | `{'#': 3}` | Fixed literal |
| 4 | `{'NUM': 3}` | `{IMM1}` — all NUM tokens become placeholders |

**Output:**
```json
{
  "pattern": "b . gt # {IMM1}",
  "placeholders": {"IMM1": 4},
  "description": "Branch (conditional). Jumps to the target address IMM1 if the greater-than condition flag is set. IMM1 is the branch target (source). Modifies the program counter.",
  "notes": ["IMM1 represents branch target addresses in the 0x400000 range"]
}
```

!!! note
    `b`, `.`, and `gt` are all fixed because this cluster only contains `b.gt` instructions — the clustering algorithm already split `b.gt`, `b.eq`, `b.le` into separate clusters. In a cluster where the condition code varies (under-split), the LLM would use `{MOD1}` for column 2.

### Example 3: Load with offset (`c_4b_032`)

**Input cluster:** 52 instructions, all `ldur Xt, [Xn, #offset]`

**Column analysis:**

| Column | Values | Classification |
|--------|--------|----------------|
| 0 | `{'ldur': 52}` | Fixed literal |
| 1 | `{'x8': 7, 'x27': 4, ...}` — 20 unique | `{REG1}` |
| 2 | `{',': 52}` | Fixed literal |
| 3 | `{'[': 52}` | Fixed literal |
| 4 | `{'x23': 5, 'x2': 4, ...}` — 18 unique | `{REG2}` |
| 5 | `{',': 52}` | Fixed literal |
| 6 | `{'#': 52}` | Fixed literal |
| 7 | `{'NUM': 52}` | `{IMM1}` |
| 8 | `{']': 52}` | Fixed literal |

**Output:**
```json
{
  "pattern": "ldur {REG1}, [{REG2}, #{IMM1}]",
  "placeholders": {"REG1": 1, "REG2": 4, "IMM1": 7},
  "description": "Load (memory read). Reads a value from memory at address REG2 + IMM1 and stores it into REG1. REG1 is the destination, REG2 is the base address source, IMM1 is the offset. Accesses memory.",
  "notes": ["IMM1 values range from small positive numbers to larger offsets"]
}
```

## LLM Interaction

### System prompt

The prompt (`agents/prompts/text_interpreter.md`) instructs the LLM to perform two equally important tasks:

**Structural analysis:**

1. Identify which token columns are fixed (same in every instruction) vs varying
2. Classify each varying column as REG, IMM, OP, or MOD
3. Build a pattern string with `{PLACEHOLDER}` syntax

**Semantic analysis:**

4. Describe the instruction's behavior: category (load/store/ALU/branch/etc.), data flow (which operands are sources vs destinations), and side effects (memory access, flag changes, PC modification)
5. Note observations useful for the bit interpreter (alignment, signedness, value relationships)

### Tools

| Tool | Purpose |
|------|---------|
| `get_samples(n, offset)` | Fetch more instruction texts beyond the initial 20 samples |

Column value statistics are provided directly in the context (precomputed), so there is no `get_column_values` tool — the LLM has the full picture from the start.

### ReAct loop

The text interpreter uses the standard agent loop from `agents/base.py`:

1. System prompt + context → LLM
2. LLM may call `get_samples` to see more examples
3. Repeat until the LLM responds with no tool calls (max 20 steps)
4. Parse JSON from the final response

In practice, the LLM almost never calls tools — the initial 20 samples plus column stats are sufficient for pattern recognition.

### Error handling

- On retry, temperature increases by +0.1 per attempt to vary LLM behavior
- If context exceeds token limits, older tool results are truncated
- If JSON parsing fails, falls back to the raw type pattern with empty placeholders

## Correction Flow

When the supervisor determines the text analysis was wrong:

1. Sets `correction_target = "text_interpreter"` with feedback text
2. The text interpreter re-runs with the feedback appended to the context
3. The LLM produces a revised `TextAnalysis`
4. Cluster status returns to `TEXT_DONE`, triggering re-processing downstream

## What Flows Downstream

The `pattern` and `placeholders` feed into the **Bit Interpreter**, which:

- Extracts actual operand values from each member using the column indices
- Correlates those values against bit positions to find encoding fields
- Uses placeholder types (REG vs IMM vs MOD) to guide the correlation strategy

## Model Recommendation

Benchmarking across 14 clusters from 4 architectures (pi32v2, MIPS, LEGv8, x86) showed that **all three Claude models produce identical quality output** for this task:

| Model | Accuracy | Avg Latency | Tool Calls |
|-------|----------|-------------|------------|
| Haiku 4.5 | Same | **4.0s** | 1 |
| Sonnet 4 | Same | 7.5s | 0 |
| Opus 4 | Same | 12.7s | 2 |

**Recommendation: use Haiku.** The text interpreter task is structured pattern recognition — identify fixed vs varying columns and classify the type. All the data is in the context. Haiku handles this at 3x the speed and significantly lower cost than Sonnet, with no quality loss.

To configure this in `config.yaml`:

```yaml
agent_models:
  text_interpreter:
    name: claude-haiku-4-5-20251001
```

## Testing

Use the standalone script to test individual clusters:

```bash
python scripts/text_interpret.py <clusters_json> <cluster_id> <output_json> [--model MODEL]
```

Example:
```bash
python scripts/text_interpret.py integration_tests/legv8/clusters.json c_4b_024 output/text_analyses.json
```

To benchmark across models:
```bash
python scripts/bench_text_interpret.py output/bench --models haiku sonnet opus
```
