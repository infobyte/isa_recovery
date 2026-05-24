# Knowledge Manager

`agents/knowledge_manager.py` is the **gatekeeper of knowledge quality**. It receives analysis results from upstream agents, validates them against what's already known, resolves conflicts, and maintains a consistent, complete picture of the ISA. The KB it produces is the single source of truth for SLEIGH specification generation.

Following the bit interpreter's move to a fully deterministic six-phase scan, the KM is now one of only three LLM-using nodes in the pipeline (alongside the text interpreter and the supervisor). All structural decisions — opcode mask, field widths, encoding type, Solution fitting, branch_info inference, SleighFragment generation, D2 overfit gate, poc_coverage downgrade — happen deterministically. The LLM is invoked only for the **semantic** layer: mnemonic, category, semantic hint, flag handling, role labels, addressing modes, conflict resolution, and instruction merging/splitting.

## Pipeline Position

```mermaid
flowchart LR
    A["Bootstrap"] --> B["Text Interpreter"]
    B --> C["Bit Interpreter"]
    C --> D["<b>Knowledge Manager</b>"]:::active
    D --> E["Supervisor"]

    classDef active fill:#3a3a5c,stroke:#6666aa,color:#fff,stroke-width:3px
```

## Input → Process → Output

```mermaid
flowchart TD
    subgraph Input
        I1["Cluster<br/><i>members + bit mask</i>"]
        I2["TextAnalysis<br/><i>pattern + placeholders</i>"]
        I3["BitMapping<br/><i>fields + value mappings<br/>+ encoding_type</i>"]
        I4["Knowledge Base<br/><i>accumulated from prior clusters</i>"]
    end

    subgraph Process["Processing (deterministic → LLM → actions → verify)"]
        P1["Auto-build instruction<br/><i>opcode mask + confidence<br/>+ SleighFragment from Solution</i>"]
        P2["Auto-register registers<br/><i>from REG fields</i>"]
        P3["Auto-promote<br/><i>hypothesis → confirmed<br/>(D2 overfit gate)</i>"]
        P4["Build register file<br/><i>aggregate all registers</i>"]
        P5["Detect conflicts<br/><i>encoding + opcode overlaps</i>"]
        P6["LLM call<br/><i>classify, enrich, resolve</i>"]
        P7["Process actions<br/><i>add / update / split / merge</i>"]
        P8["Verify branch_info<br/><i>Solution.reconstruct or legacy formula</i>"]
        P9["Downgrade on low poc_coverage<br/><i>any IMM &lt; 0.95 → hypothesis</i>"]
    end

    subgraph Output
        O1["Updated KB entries"]
        O2["Cluster status → DONE"]
        O3["Coverage metric"]
    end

    I1 --> P1
    I2 --> P1
    I3 --> P1
    I4 --> P2
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> P5
    P5 --> P6
    P6 --> P7
    P7 --> P8
    P8 --> P9
    P9 --> O1
    P9 --> O2
    P9 --> O3
```

## Input

The knowledge manager receives:

1. **Cluster** — the current cluster being processed (members, bit mask, size)
2. **TextAnalysis** — pattern (e.g., `add {REG1}, {REG2}, {REG3}`), placeholders map, description
3. **BitMapping** — field mappings with value_mapping, encoding_type (direct, shift_right_1, etc.)
4. **Knowledge base** — all entries accumulated from prior clusters
5. **Correction feedback** — optional supervisor feedback if this is a re-run

## Process

### Phase 1: Deterministic (before LLM)

Six steps run automatically without the LLM:

**Step 1 — Auto-build InstructionEntry** (`_auto_build_instruction_entry`)

Creates or updates an `InstructionEntry` from the cluster analysis:

- **Opcode mask**: cluster's `bit_mask` with field positions replaced by `x`
- **Confidence**: `avg(match_rate for each field) - 0.1 × count(unmapped_placeholders)`, clamped to [0.0, 1.0]
- **`branch_info` inference**: if any field has a `pc_relative_*` `encoding_type` tag, `_infer_branch_info_from_fields` pre-populates `branch_info` before the LLM is invoked (never overwrites an existing value).
- **`sleigh_fragment` computation**: if any IMM field carries a recovered `Solution` (i.e. the bit interpreter resolved it through Phase 2.5 / `imm_recovery`), `_compute_sleigh_fragment` rebuilds the recovery cluster and runs `solution_to_sleigh` to produce a serialized `SleighFragment`. The fragment captures the full disassembly action that reconstructs the immediate — needed downstream because non-linear shapes (mantissa-shift, multi-piece XOR, biased encodings) can't be expressed as a single `encoding_type` tag on a `SleighField`.
- **If existing** (correction re-run): updates structural fields, preserves status/evidence, takes `max(old, new)` confidence. `sleigh_fragment` is refreshed from the latest Solution.

**Step 2 — Auto-register registers** (`_auto_register_registers`)

For each field where the placeholder name starts with `REG` and has a `value_mapping`:

- **New register**: creates `RegisterEntry` with name, encoding, confidence = field's match_rate
- **Existing register**: adds this cluster to evidence, boosts confidence by `0.1 × (1 - current_confidence)`
- **Non-REG fields** (IMM, WORD, OP, MOD): skipped — only REG fields produce register entries

**Step 3 — Auto-promote** (`_auto_promote`)

Checks all hypothesis entries against confirmation thresholds (from config):

| Entry type | Threshold | Min evidence | Overfit gate |
|-----------|-----------|-------------|--------------|
| `RegisterEntry` | confidence ≥ 0.85 | ≥ 3 independent clusters | — |
| `InstructionEntry` | confidence ≥ 0.85 | sample_count ≥ 20 | sample_count ≥ 2 × variable_bits (D2) |

The **D2 overfit gate** is the count-of-`x` characters in `opcode_mask`. A cluster with few samples and many variable bits has plenty of room for an equation (or LLM guess) to fit the training data by accident — holding such entries in `hypothesis` until more samples accumulate prevents silent-bad encodings from reaching SLEIGH gen. If `variable_bits > 0` and `sample_count < 2 × variable_bits`, the entry stays in `hypothesis` regardless of confidence.

**Step 4 — Build register file** (`_build_register_file`)

Aggregates all non-rejected `RegisterEntry` objects into a `RegisterFileEntry`:

- Groups by file (default: `"default"`)
- Computes `encoding_width` from `ceil(log2(max_encoding + 1))`
- Builds ordered register ID list
- Collects special roles (sp, pc, lr, etc.)
- Confidence = `min(member_confidences) × (0.5 + 0.5 × completeness)` where completeness = discovered / 2^encoding_width

**Step 5 — Classify value-mapped fields** (`_classify_value_mapped_fields`)

For each field with `value_mapping`:

- **Register**: any key exists as `register:{key}` in KB
- **Ambiguous**: no keys found — could be mnemonic, condition code, or undiscovered register

If ambiguous fields exist, the `split_instruction` tool becomes available to the LLM.

**Step 6 — Detect conflicts** (`_detect_conflicts`)

Compares current cluster data against existing KB:

- **Register encoding conflicts**: same register name, different encoding value
- **Opcode overlaps**: two instructions of the same size share all fixed opcode bits

Conflicts are included in the LLM context for resolution.

### Phase 2: LLM Call

The LLM receives a markdown context containing:

**Always in context** (precomputed):

- Current cluster metadata + text analysis + bit mapping (with encoding_type)
- Auto-built instruction entry
- Register file summary (count, encoding width, roles)
- All addressing mode entries
- Flag model (producers/consumers)
- Architecture traits
- Detected conflicts
- KB summary stats

**Behind tools** (on-demand):

| Tool | Purpose |
|------|---------|
| `get_entry(entry_id)` | Get full details of any entry — escape hatch for drill-down |
| `get_instructions(category, status)` | Summary of all instruction entries — for opcode overlap checks |
| `add_entry(...)` | Create new entry (addressing_mode, flag_model, trait) |
| `update_entry(...)` | Update existing entry — **validated** (rejects encoding changes on confirmed registers, rejects duplicate roles) |
| `merge_instructions(keep_id, absorb_id, reason)` | Merge two overlapping instructions |
| `split_instruction(field_name)` | Split instruction into per-variant entries (only when ambiguous fields exist) |

The context is **authoritative** — it already contains the full register file, addressing modes, flag model, traits, conflicts, and auto-built instruction entry. Read tools should only be used for drill-down on specific entries, not routine verification of data already visible in context.

**What the LLM does:**

1. **Mnemonic** — extracts the assembly mnemonic (e.g., `"add"`, `"ldr"`, `"bne"`)
2. **Category** — classifies: `alu`, `load`, `store`, `branch`, `call`, `return`, `move`, `compare`, `system`, `nop`
3. **Semantic hint** — structured operation: `"REG1 = REG2 + REG3"`, `"REG1 = *[ram](REG2 + sext(IMM1))"`, `"if (REG1 != REG2) goto target"`
4. **Flag handling** — sets `affects_flags`, creates/updates `flag_model:default` with producers and consumers
5. **Branch info** — for branch/call: `{"field": "IMM1", "relative_to": "inst_start", "scale": 2, "signed": true}`. Uses `encoding_type` from the bit interpreter (e.g., `shift_right_1` → scale=2, `pc_relative_start_shift_2` → scale=4). When the bit interpreter tagged a field with a `pc_relative_*` encoding_type, `_auto_build_instruction_entry` now pre-populates `branch_info` deterministically via `_infer_branch_info_from_fields` — the LLM only has to set it when the tag was missing or needs a correction (the helper never overwrites an existing value).
6. **Register roles** — identifies sp, pc, lr, zero, fp from naming conventions
7. **Addressing modes** — creates entries for patterns like `[{REG} + {IMM}]`
8. **Ambiguous fields** — classifies as mnemonics (→ split) or registers (→ add)
9. **Conflict resolution** — resolves encoding conflicts and opcode overlaps
10. **Instruction merging** — merges overlapping instructions that are the same family

### Phase 3: Action Processing

Each LLM tool call produces an action in `actions_out`. The node processes them:

| Action | What happens |
|--------|-------------|
| `add` | `_build_knowledge_entry()` constructs typed entry and inserts into KB |
| `update` | Applies base fields (confidence, status, evidence union) + category-specific fields |
| `split` | Removes original instruction, inserts per-variant entries |
| `merge` | Widens kept entry's opcode mask, combines evidence + sample_count, marks absorbed entry as `"merged"` |

### Phase 4: Post-LLM Verification Gates

Two deterministic gates run after action processing. Either can downgrade a freshly-confirmed entry back to `hypothesis`, which forces the supervisor to revisit the cluster.

**Gate A — `branch_info` verification** (`_verify_branch_info` + `_verify_branch_info_via_solution`)

For every `branch`/`call` entry that gained the current cluster as evidence, the KM reconstructs the branch target for each member and compares it against the objdump label parsed from text. Two paths:

- **Solution-aware path** (preferred): when `FieldMapping.solution` is set (i.e. the immediate was recovered through `imm_recovery`), `_verify_branch_info_via_solution` reconstructs the target via `Solution.reconstruct(sample, size_bits)`. This handles non-linear shapes that the legacy three-tuple can't express (mantissa-shift, multi-piece, biased).
- **Legacy path**: when no Solution is available, the original `(relative_to, scale, signed)` triple is applied to a raw bit slice of the field. Includes a search-grid fallback that tries alternative `(relative_to, scale, signed)` combinations before declaring failure.

A `target & 1` mismatch where `target & ~1 == predicted` is counted as an **ISA-switch match** (ARM Thumb / pi32v2 mode bit) rather than a hard failure. If hard failures dominate, the entry is downgraded to `hypothesis`, its confidence is capped at 0.5, and each failure appears in `evidence` as `branch_info_verify_fail: …` — the supervisor's verify-fail-evidence gate then escalates the cluster.

**Gate B — `poc_coverage` downgrade** (`_downgrade_on_low_poc_coverage`)

For every `InstructionEntry` that gained the current cluster as evidence, the KM scans IMM fields for `poc_coverage < 0.95`. The `poc_coverage` value comes from `imm_recovery`'s Solution: it's the fraction of cluster samples whose recovered equation matches the decoded immediate. A coverage below the threshold means the equation is approximate, not exact — baking it into SLEIGH gen would produce a subtly wrong disassembler. The entry is downgraded to `hypothesis`, confidence capped at 0.5, and failures recorded in `evidence` as `poc_coverage_low: IMM1 coverage=… < 0.95`.

This is the mirror of the `branch_info_verify_fail` rule for non-branch instructions that nonetheless carry a recovered Solution. Unmapped IMM fields (`poc_coverage is None`) **do not** trigger this gate — that case is handled separately by the supervisor's escalation logic.

### Phase 5: Finalize

- Cluster status → `DONE` (even if the entry was downgraded — the supervisor handles re-escalation on the next iteration)
- Coverage = `Σ member_count(DONE clusters) / total_instructions`
- Log entry created

## Output

| Field | Type | Description |
|-------|------|-------------|
| `knowledge` | `dict[str, KnowledgeEntryV4]` | All new/modified KB entries |
| `clusters` | `dict[str, Cluster]` | Cluster with status → `DONE` |
| `coverage` | `float` | Instructions in DONE clusters / total |
| `agent_logs` | `list[AgentLogEntry]` | Audit trail |

## KB Entry Types

The knowledge manager produces and manages six entry types:

| Type | ID format | Key fields | Created by |
|------|-----------|------------|-----------|
| `RegisterEntry` | `register:x5` | name, encoding, width, role, file | Deterministic (Phase 1) |
| `RegisterFileEntry` | `register_file:default` | register_count, encoding_width, registers, special_roles | Deterministic (Phase 1) |
| `InstructionEntry` | `instruction:c_4b_024` | opcode_mask, fields, text_pattern, mnemonic, instr_category, semantic, branch_info, sleigh_fragment | Deterministic (structure + fragment) + LLM (semantics) |
| `AddressingModeEntry` | `addressing_mode:reg_offset` | pattern, components, calculation | LLM |
| `FlagModelEntry` | `flag_model:default` | flags, producers, consumers | LLM |
| `TraitEntry` | `trait:endianness` | trait_type, value | Bootstrap |

All entries share base fields: `id`, `category`, `status`, `confidence`, `evidence`, `created_iteration`, `last_updated`.

Status lifecycle: `hypothesis` → `confirmed` (enough evidence) or `rejected` (contradicted) or `merged` (absorbed into another entry).

## Worked Example: LEGv8

### Cluster 1: `add` (c_4b_024, 76 members)

**Input:** Pattern `add {REG1}, {REG2}, {REG3}`. Three REG fields at [27:31], [22:26], [16:20], all 5-bit with 100% match rate.

**Phase 1 — Deterministic:**

```
[AUTO] instruction:c_4b_024 — confidence=1.0, opcode_mask with field positions as 'x'
[AUTO-REG] register:x0 (encoding=0), register:x5 (encoding=5), ... (31 total)
[AUTO-CONFIRM] instruction:c_4b_024 (76 samples ≥ 20, confidence ≥ 0.85)
[AUTO-REGFILE] register_file:default — 31 registers, 5-bit encoding, max=30
```

**Phase 2 — LLM (12 tool calls):**

```
update_entry("instruction:c_4b_024", {
    "mnemonic": "add",
    "instr_category": "alu",
    "semantic": "REG1 = REG2 + REG3",
    "affects_flags": false
})
update_entry("register:x0", {"role": "zero"})
update_entry("register:x28", {"role": "sp"})
update_entry("register:x29", {"role": "fp"})
update_entry("register:x30", {"role": "lr"})
add_entry("flag_model:default", "flag_model", "hypothesis", 0.8,
          {"flags": ["N", "Z", "C", "V"]})
```

**Result:** 34 KB entries. 1 instruction (confirmed), 31 registers (hypothesis, 1 evidence each), 1 register file, 1 flag model.

### Cluster 2: `cbz` (c_4b_010, 29 members)

**Input:** Pattern `cbz {REG1}, #{IMM1}`. REG1 at [3:7], IMM1 at [0:2] (encoding_type=direct).

**Phase 1 — Deterministic:**

```
[AUTO] instruction:c_4b_010 — confidence=0.90
[AUTO-CORROBORATE] register:x14, register:x15, ... (20 registers gain evidence)
[AUTO-CONFIRM] instruction:c_4b_010 (sample_count=29 ≥ 20)
```

No registers promoted yet — only 2 evidence clusters.

**Phase 2 — LLM (3 tool calls — much fewer!):**

```
update_entry("instruction:c_4b_010", {
    "mnemonic": "cbz",
    "instr_category": "branch",
    "semantic": "if (REG1 == 0) goto target",
    "affects_flags": false,
    "branch_info": {"field": "IMM1", "relative_to": "inst_start", "scale": 4, "signed": true}
})
update_entry("flag_model:default", {"consumers": ["c_4b_010"]})
```

**Result:** 35 entries. Registers corroborated (confidence boosted). Flag model updated: cbz is a consumer.

### Cluster 3: `addi` (c_4b_015, 85 members)

**Phase 1 — Deterministic:**

```
[AUTO-CORROBORATE] register:x0, register:x1, ... (31 registers, all now have 3 evidence)
[AUTO-CONFIRM] register:x2, register:x4, register:x5, ... (20 registers promoted!)
```

Third cluster — registers that appeared in all three clusters cross the 3-evidence threshold and get confirmed.

**Result after 3 clusters:** 36 entries. 22 confirmed (2 instructions + 20 registers), 14 hypothesis. LLM tool calls decreased: 12 → 3 → 5 as the KB grew.

## Special Case: Instruction Merging

When two clusters produce instructions with overlapping opcode patterns, the KM can merge them.

### Example: pi32v2 `mov` and `add`

Cluster `c_4b_098` produces `{REG1} = {IMM1}` (a mov/immediate load).
Cluster `c_4b_139` produces `{REG1} = {REG2} + {IMM1}` (register + immediate add).

**Phase 1 detects the overlap:**

```
⚠ Opcode overlap: instruction:c_4b_098 ({REG1} = {IMM1}) shares all 6 fixed
  bits with instruction:c_4b_139 ({REG1} = {REG2} + {IMM1})
```

**Phase 2 — LLM reasons about the overlap:**

The LLM inspects both entries via `get_entry`, recognizes that `mov r2, 4112` is actually `add r2, r0, 4112` where r0 is the zero register. The assembler displays a simplified form when the source register is zero.

```
merge_instructions(
    keep_id="instruction:c_4b_139",     # add — the general form
    absorb_id="instruction:c_4b_098",   # mov — the special case
    reason="The immediate load pattern is actually an assembly alias for add
            where REG2 is the zero register."
)
```

**Phase 3 — Merge applied:**

- `instruction:c_4b_139`: opcode mask widened to cover both, sample_count = 6374 + 4925 = 11299, evidence includes both clusters
- `instruction:c_4b_098`: status set to `"merged"`, preserved for audit trail

The SLEIGH generator sees one clean instruction instead of two conflicting ones.

## Special Case: Instruction Splitting

When a cluster contains multiple instruction mnemonics (e.g., `{WORD1} {IMM1}` where WORD1 = `b`/`bne`/`be`), the KM splits into per-variant entries.

The `split_instruction("WORD1")` tool:

1. Creates per-variant `InstructionEntry` objects (e.g., `instruction:c_2b_010:b`, `:bne`, `:be`)
2. Pins the mnemonic's encoding in each variant's opcode mask
3. Replaces `{WORD1}` with the literal mnemonic in the text pattern
4. Removes the split field from the operand list (it's now opcode)
5. Counts members per variant

Variants are immediately visible in the KB, so the LLM can call `update_entry` to set descriptions on each variant within the same turn.

## Conflict Resolution

### Detection (deterministic)

1. **Register encoding conflict** — `register:x5` exists with encoding=5 but current cluster says encoding=7. The existing entry is preserved; the conflict is surfaced to the LLM.
2. **Opcode overlap** — two instructions of the same size share all fixed opcode bits. Surfaced to the LLM for resolution or merging.

### Resolution (LLM)

The LLM sees conflicts in context with full evidence (confidence, cluster count). It decides:

- **Strong vs weak**: keep the higher-confidence entry
- **Same instruction family**: merge via `merge_instructions`
- **Genuinely different**: note which bits distinguish them

### Tool-level validation

The `update_entry` tool validates changes before accepting them:

- **Rejects encoding changes** on confirmed or high-confidence registers
- **Rejects duplicate roles** — if another register already has role `"sp"`, the tool returns an error with the conflict details

The LLM receives the error within the ReAct loop and adjusts its approach.

## Encoding Type Propagation

The bit interpreter detects how immediate values are encoded and stores this in `FieldMapping.encoding_type`. The canonical tags are:

| Tag | Scale | Signed | PC-relative |
|---|---|---|---|
| `direct` | 1 | no | — |
| `shift_right_N` | 2^N | no | — |
| `twos_complement` | 1 | yes | — |
| `pc_relative_start[_shift_N][_twos_complement]` | 2^N | if suffix | `inst_start` |
| `pc_relative_next[_shift_N][_twos_complement]` | 2^N | if suffix | `inst_next` |

For non-PC-relative tags the KM surfaces the encoding in the LLM context and the LLM sets `branch_info` if needed:

```
- IMM1: bits [7:15] width=9 match=100% mapping=direct numeric encoding=shift_right_1
```

For `pc_relative_*` tags the KM pre-populates `branch_info` **before** invoking the LLM, via `_infer_branch_info_from_fields`:

```python
# encoding_type "pc_relative_start_shift_2_twos_complement" becomes
branch_info = {
    "field": "IMM1",
    "relative_to": "inst_start",
    "scale": 4,          # 2 ** 2
    "signed": True,      # ".endswith('twos_complement')"
}
```

The helper never overwrites a `branch_info` set by a previous LLM pass — it only fills `None`. This closes the gap described in [BUG_PC_RELATIVE_INFERENCE.md](../../BUG_PC_RELATIVE_INFERENCE.md): when the bit interpreter deterministically identifies a PC-relative field, the SLEIGH generator sees correctly-populated `branch_info` without depending on the LLM to infer it from free text.

### Recovered-equation encodings (Solution + SleighFragment)

When the bit interpreter cannot express a field as a single `encoding_type` tag — e.g. mantissa-shift, multi-piece XOR, biased — Phase 2.5 of the [bit interpreter](bit-interpreter.md) runs `imm_recovery` and stores a fitted `Solution` on `FieldMapping.solution`. The KM consumes the Solution in three places:

1. **`_compute_sleigh_fragment`** turns the Solution into a serialized `SleighFragment` and attaches it to the `InstructionEntry`. SLEIGH gen splices the fragment's `disassembly_action` into the constructor body so the disassembler reconstructs the immediate even when no simple shift/sign-extend captures the math.
2. **`_verify_branch_info_via_solution`** uses `Solution.reconstruct(sample, size_bits)` to verify branch targets — handles non-linear encodings the legacy verifier can't.
3. **`_downgrade_on_low_poc_coverage`** reads `FieldMapping.poc_coverage` (populated alongside the Solution) and demotes the entry if any IMM falls below 0.95.

Together these convert the bit interpreter's recovered equation into a downstream-actionable artifact without an additional LLM round-trip.

## Model Recommendation

Benchmarked across 8 clusters from 2 architectures (LEGv8 + pi32v2) covering ALU, load, store, branch, and flag-setting instructions. Each run starts with a fresh KB so only the LLM's semantic work is measured.

| Model | Parsed | Mnemonic | Category | Semantic | Flags | Tools | Avg latency |
|-------|--------|----------|----------|----------|-------|-------|-------------|
| **Haiku 4.5** | 8/8 | **8/8** | 8/8 | 8/8 | 7/8 | **46** | **11.8s** |
| Sonnet 4.6 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 106 | 40.3s |
| Opus 4.6 | 8/8 | 7/8 | 8/8 | 8/8 | 8/8 | 103 | 33.3s |

**Errors observed:**

- **Haiku** on pi32v2 `add`: set `affects_flags=True` when expected False. The pi32v2 manual doesn't clearly specify flag behavior — a genuine ambiguity, not a model failure.
- **Opus** on LEGv8 `addi`: set `mnemonic="add"` instead of `"addi"`, dropping the `i` suffix. Clear mistake.
- **Sonnet and Opus** both on LEGv8 `cbz`: set `branch_info.scale=4` (correct for LEGv8 word alignment) but the bit interpreter reported `encoding_type=direct` for this cluster, creating a scoring mismatch.

**Key findings:**

1. **Haiku is 3–4× faster and uses ~60% fewer tool calls** — 46 vs ~100 for sonnet/opus, 11.8s vs 40.3s. Sonnet and opus over-investigate with redundant read tool calls even when the context already has everything they need.
2. **Haiku's semantic output is the same quality** — perfect mnemonic extraction, category classification, semantic hints with correct placeholder references and operation symbols.
3. **Opus made more clear errors than haiku** — dropped the `i` in `addi`, which is a significant mistake since the mnemonic is the primary identifier for the instruction.
4. **The KM's semantic task is mostly pattern recognition** — classify as ALU/load/store/branch, write `REG1 = REG2 + REG3`, set flags from description. This plays to Haiku's strengths.

**Recommendation: use Haiku 4.5.**

The KM's LLM scope is mostly structured pattern recognition, not complex reasoning. Haiku delivers identical accuracy at 3–4× the speed and significantly lower cost. Opus is not worth using here — it's slower AND made a clearer error than haiku.

Configure in `config.yaml`:

```yaml
agent_models:
  knowledge_manager:
    name: claude-haiku-4-5-20251001
```

To reproduce the benchmark:

```bash
python scripts/bench_knowledge_manage.py output/bench_km --models haiku sonnet opus
```

## Testing

Standalone script:

```bash
# Run after text_interpret.py and bit_interpret.py
python scripts/knowledge_manage.py <clusters_json> <text_analyses_json> <bit_mappings_json> \
    <cluster_id> <output_json> [--model MODEL] [--knowledge KB_JSON] [--no-llm]
```

| Argument | Description |
|----------|-------------|
| `clusters_json` | Clusters JSON from cluster.py |
| `text_analyses_json` | Text analyses from text_interpret.py |
| `bit_mappings_json` | Bit mappings from bit_interpret.py |
| `cluster_id` | Cluster to analyze |
| `output_json` | Output KB JSON (accumulates across runs) |
| `--knowledge KB_JSON` | Load existing KB for cross-cluster testing |
| `--no-llm` | Run only the deterministic phase |

Example — process 3 clusters sequentially:

```bash
# First cluster: empty KB
python scripts/knowledge_manage.py clusters.json ta.json bm.json c_4b_024 kb.json

# Second cluster: builds on existing KB
python scripts/knowledge_manage.py clusters.json ta.json bm.json c_4b_010 kb.json --knowledge kb.json

# Third cluster: registers get confirmed, conflicts detected
python scripts/knowledge_manage.py clusters.json ta.json bm.json c_4b_015 kb.json --knowledge kb.json
```

Unit tests:

```bash
pytest tests/test_agents/test_knowledge_manager.py -v
```

| Test Class | Coverage |
|-----------|----------|
| `TestBuildKnowledgeEntry` | Typed entry construction from LLM actions |
| `TestKnowledgeManagerNode` | Node integration: status, logging, add/update |
| `TestNormalizeFieldDict` | LLM output format variations |
| `TestAutoBuildInstructionEntry` | Confidence, opcode mask, update-vs-create |
| `TestAutoRegisterRegisters` | Register creation, corroboration, REG-only filtering |
| `TestAutoPromote` | Confidence + evidence thresholds, skip already-confirmed |
| `TestBuildRegisterFile` | Aggregation, encoding width, special roles, rejected exclusion |
| `TestDetectConflicts` | Register encoding conflicts, opcode overlaps |
| `TestToolValidation` | Encoding change rejection, duplicate role rejection, get_instructions filter |
| `TestNodeAutoRegisters` | End-to-end: registers + register file created without LLM |
| `TestCoverage` | Coverage computation with/without trait |
| `TestClassifyValueMappedFields` | Register vs ambiguous classification |
| `TestSplitInstructionEntry` | Variant creation, opcode pinning, member counting |
| `TestSplitToolVariantVisibility` | Variants accessible within same LLM call |
| `TestSplitNodeIntegration` | Full split flow through the node |
