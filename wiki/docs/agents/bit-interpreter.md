# Bit Interpreter

`agents/bit_interpreter.py` maps text-level placeholders (from the Text Interpreter) onto specific bit ranges in the instruction encoding. The bit interpreter is **fully deterministic** — it produces its output without any LLM call. Anything it cannot resolve surfaces as `unmapped_placeholders` for the supervisor.

The deterministic pipeline runs six phases in increasing cost order, stopping as soon as every placeholder has been resolved.

## Pipeline Position

```mermaid
flowchart LR
    A["Bootstrap (+subsplit)"] --> B["Text Interpreter"]
    B --> C["<b>Bit Interpreter (no LLM)</b>"]:::active
    C --> D["Knowledge Manager"]
    D --> E["Supervisor"]

    classDef active fill:#3a3a5c,stroke:#6666aa,color:#fff,stroke-width:3px
```

## Six-phase escalation

The BI's `_resolve_fields_deterministic` runs phases in this fixed order, returning early when nothing is left unresolved.

```
                        cheap, broad coverage ───────────────────────────► expensive, narrow coverage

Phase 1   ─►  Phase 2-single ─►  Phase 2.5    ─►  Phase 2.7         ─►  Phase 3       ─►  Phase 3.5
mask           linear scan        imm_recovery     field-discriminator   bit-split        selector-hint
correlation    over transforms    GF(2) solver     split scan            scan             from solver
```

| Phase | What it catches (uniquely) | Approx. time per cluster |
|---|---|---|
| **1** placeholder masks | REG fields with `value_mapping`; trivially-direct IMMs | ms |
| **2-single** linear scan | `direct`, `sign-ext`, `shift_right_N`, `pc_relative_*` IMMs | tens of ms |
| **2.5** imm_recovery | GF(2)-expressible IMMs: non-contiguous E, `MantissaShift_K`, other f-library shapes | ~1 s |
| **2.7** field-discriminator split | Conditional encoding where a resolved REG/MOD field selects another field's encoding | seconds |
| **3** bit-split scan | Structural pollution: distinct instructions clustered together by token shape | seconds–tens of seconds |
| **3.5** imm_recovery selector hint | Multi-format selector identified by the GF(2) solver's stage-5 residual analysis | re-uses cached recover() result |

The legacy Phase 2 multi-piece scanner (`_scan_for_multi_piece_match`) is **gated off by default** (`_USE_MULTI_PIECE_SCAN = False`). Empirically, every Family E pattern in pi32v2 (7/7 clusters) is recovered by Phase 2.5's GF(2) solver at lower cost. The function remains in the file behind the flag for re-enablement on ISAs the GF(2) solver doesn't cover.

## Input

1. **Cluster** — all members with bit strings and tokens
2. **TextAnalysis** — pattern (e.g. `add {REG1}, {REG2}, {IMM1}`) and placeholders map (name → column index)

## Phase 1 — Placeholder masks

`_resolve_fields_from_masks()`

For each placeholder, the BI groups cluster members by their token value at that column, computes `identify_fixed_bits()` per group, and intersects the resolved-bit sets. Bits that become fixed within every group but were variable in the parent cluster are the placeholder's bit positions.

The widest contiguous candidate passing every soundness check wins:

- No `'x'` in the slice within any token group
- Distinct token values map to distinct slice integers (1:1)
- **For IMM-like placeholders**: the slice integer equals the parsed token integer for ≥90% of multi-sample groups (rejects pathological merges that engulf opcode bits)

Phase 1's `split_candidates` mechanism also fires here: a narrow placeholder (≤2 bits) with more values than the width can hold (width check fails) is flagged as a format-selector bit — emitted as a `split_request` so the cluster is divided before Phase 2 even runs.

## Phase 2-single — Linear IMM correlator

`_try_imm_correlation()`

For each IMM placeholder still unresolved, `_scan_for_match()` explores three value transforms in parallel:

| Transform | `field_value` formula | Typical ISAs |
|---|---|---|
| `direct` | `operand` | ALU immediates, shift amounts |
| `pc_relative_start` | `operand − inst_pc` | AArch64, RISC-V branches |
| `pc_relative_next` | `operand − (inst_pc + instr_size)` | MIPS, x86 branches |

Each transform is scanned over shift amounts, bit ranges, and signedness. The winner is tagged with a canonical `encoding_type` string capturing all three dimensions (transform, shift, signedness), e.g. `pc_relative_next_shift_2_twos_complement`. Downstream consumers (`imm_decoding.py`, `sleigh.py`) parse the tag to reconstruct branch_info and SLEIGH signedness attributes.

## Phase 2.5 — Imm recovery (GF(2) solver)

`_try_imm_recovery()`

When Phase 2-single's linear scanner can't fit an IMM at ≥0.95 match rate, the cluster is handed to `imm_recovery.recover()` (see [Imm Recovery](../isatools/imm-recovery.md)). The GF(2) solver fits an equation of the shape

```
imm = f( E · raw_bits  XOR  k ) + c + r · pc_next
```

handling non-contiguous extraction matrices, XOR mixing, sign-magnitude, biases, scaled PC-relative offsets, and (via the f-library) `MantissaShift_K` and other non-linear post-processors. When the recovered `Solution.coverage_ratio ≥ 0.95`, the resulting `FieldMapping` carries the serialized Solution in `field.solution` and the coverage in `field.poc_coverage`.

Results are memoized per-cluster — Phase 3.5 reuses the same `RecoveryResult` without a second solver call.

The `_inner_eval=True` flag (used when this function is called from inside Phase 3's recursive sub-cluster scoring) skips Phase 2.5 entirely. Sub-cluster scoring only needs Phase 1 + Phase 2-single to detect structural splits; running the full solver per candidate sub-cluster would burn 60–100× more compute for no signal.

## Phase 2.7 — Field-discriminator split

`_try_field_discriminator_split()`

When Phases 1+2+2.5 leave an IMM unresolved AND Phase 1 resolved a REG/MOD-style field with a `value_mapping` (≥2 distinct token values, ≤8 for tractability), Phase 2.7 tries splitting the cluster by that field's value. For each `(token_value, encoded_bits)` entry:

1. Filter members where `m.bits[pos_start:pos_end+1]` matches `encoded_bits`
2. Run Phase 1 + Phase 2-single on the sub-cluster (skip 2.5 / 2.7 / 3.5 via `_inner_eval=True`)
3. Check whether every previously-unresolved IMM resolves cleanly

If every non-empty sub-cluster resolves, Phase 2.7 emits:

```python
{
    "field": "MOD1",
    "reason": "deterministic Phase-2.7 split: each MOD1 value yields a sub-cluster where ['IMM1'] resolves cleanly",
    "split_bits": [pos_start, pos_end],
}
```

This catches the c_2b_032 / c_2b_059 family of MOD-discriminator splits that used to require an LLM round-trip.

## Phase 3 — Bit-split scan

`_scan_for_bit_split()`

For each variable bit in the cluster mask, the BI partitions the cluster on that bit's value, runs Phase 1+2-single on each sub-cluster (`_inner_eval=True`), and scores the candidate by the sum of sub-cluster sizes where a previously-unresolved placeholder newly resolves. The bit with the highest score wins, provided the score covers ≥30% of the parent.

```
Trigger: Phases 1+2+2.5+2.7 left at least one placeholder unresolved
         AND no split_request emitted by an earlier phase

For each variable bit b in cluster.bit_mask:
    c0, c1 = split_cluster_by_bit(cluster, b)
    Skip if min(|c0|, |c1|) < _BIT_SPLIT_MIN_SUB
    det0 = Phase 1+2-single on c0   (_inner_eval=True)
    det1 = Phase 1+2-single on c1   (_inner_eval=True)
    score(b) = (|c0| if newly_in_0 else 0) + (|c1| if newly_in_1 else 0)

Pick highest-scoring b. Accept if score >= 0.3 × |parent|.
```

Phase 3 catches **structural pollution**: clusters that group multiple distinct instructions because the bootstrap clustering matched on token shape but not encoding. The discriminator is a single bit (usually an opcode bit the bootstrap subsplit didn't catch).

**Caps:** parent size ≥ 16 members, each sub ≥ 8 members, benefit ratio ≥ 0.3 of parent.

**`_inner_eval=True` is crucial.** Without it, Phase 3 would invoke `recover()` per candidate sub-cluster — on a 6374-member cluster with 16 variable bits, that's ~60+ solver runs per parent (10+ minutes). With it, sub-cluster evaluation is Phase 1 + linear scan only (~100ms per candidate). The trade-off: clusters whose split-success depends on imm_recovery to verify the sub-clusters are not detected by Phase 3 (they fall through to Phase 3.5 or supervisor escalation).

## Phase 3.5 — Imm-recovery selector hint

`_try_imm_recovery_split_hint()`

When the GF(2) solver returns `primary.coverage_ratio < 0.95` but its stage-5 residual analysis identifies a `selector_hypothesis` (one or more bits whose values partition samples into sub-format clusters), Phase 3.5 emits a `split_request` pointing at the most-promising selector bit (translated MSB-first):

```python
{
    "bit_position": int,   # MSB-first
    "reason": "imm_recovery selector_hypothesis on IMM2: bit (LSB-first=N, MSB-first=M) partitions samples...",
}
```

Phase 3.5 reuses the `RecoveryResult` cached by Phase 2.5 — no second solver call. It catches multi-format clusters where the selector emerges from the solver's residual pattern rather than from bit-by-bit Phase 3 sub-cluster evaluation.

## Cluster splitting

Two split forms, dispatched by which key the `split_request` carries:

**Form A — `split_cluster_by_bit(cluster, bit_position)`**

Used by Phase 1's `split_candidates`, Phase 3's deterministic bit-split scan, and Phase 3.5's selector hint. Splits members by the value at one bit position, producing sub-clusters with IDs `{parent_id}_b{bit}v{value}`.

**Form B — `_split_cluster_by_field(cluster, field_name, pos_start, pos_end, value_mapping)`**

Used by Phase 2.7's field-discriminator split. For each `(token_value, encoded_bits)` entry in the discriminator's `value_mapping`, filters members whose bits at the discriminator's positions equal `encoded_bits`. Each variant becomes a sub-cluster with ID `{parent_id}_{FIELD}v{encoded_value}` and a tightened bit_mask (discriminator bits become fixed in the variant).

Both forms re-enter the full pipeline (text interpreter → bit interpreter → knowledge manager) for each sub-cluster. The parent is marked `SPLIT`.

## Decision gate (in `bit_interpreter_node`)

| Condition | Action |
|---|---|
| Phases 1–3.5 fully resolved every placeholder | Emit `BitMapping` with all fields, no split |
| Any phase emitted a `split_request` | Emit `BitMapping`, perform the split via Form A or Form B, sub-clusters re-enter the pipeline |
| Phases 1–3.5 left placeholders unresolved AND no split was emitted | Surface unresolved placeholders as `BitMapping.unmapped_placeholders`; the supervisor decides whether to escalate or continue |

There is no LLM call from the bit interpreter — the agent emits whatever deterministic analysis produces and the supervisor handles the rest.

## Output

A `BitMapping` dataclass:

```python
@dataclass
class BitMapping:
    id: str                    # "bm_{cluster_id}"
    cluster_id: str
    iteration: int
    fields: list[FieldMapping]
    unmapped_placeholders: list[str]
    unmapped_bit_ranges: list[tuple[int, int]]
    notes: list[str]
    split_request: dict | None
```

Each `FieldMapping`:

| Field | Type | Description |
|---|---|---|
| `name` | `str` | Placeholder name (REG1, IMM1, etc.) |
| `pos_start` | `int` | Start bit position (0 = MSB) |
| `pos_end` | `int` | End bit position (inclusive) |
| `width` | `int` | `pos_end - pos_start + 1` |
| `match_rate` | `float` | Correlation strength (0.0–1.0) |
| `value_mapping` | `dict[str,int] \| None` | REGs: token→encoding. IMMs: None |
| `encoding_type` | `str` | Canonical tag (`direct`, `twos_complement`, `pc_relative_*_shift_N_twos_complement`, `mantissa_shift_K`, …) |
| `pieces` | `list[tuple[int,int]] \| None` | Multi-piece encoding ranges (LSB-first in operand value) |
| `value_offsets` | `tuple[int,…] \| None` | Per-piece value-bit offsets (Family E gapped reconstruction) |
| `solution` | `dict \| None` | Serialized `imm_recovery.Solution` — present when Phase 2.5 resolved the field |
| `poc_coverage` | `float \| None` | Cached `Solution.coverage_ratio` for fast supervisor / KM lookups |
| `poc_held_out_coverage` | `float \| None` | Coverage on held-out samples (overfit detection) |

Cluster status moves from `TEXT_DONE` → `BITS_DONE` (or `SPLIT` if a split fired).

## Worked example: pi32v2 `c_2b_032` MOD-discriminator (Phase 2.7)

`{REG1} = {MOD1}[{REG2} + {IMM1}] (u)` where `MOD1='b'` (byte) or `MOD1='h'` (halfword).

- **Phase 1**: resolves REG1, REG2, MOD1 (1-bit field, `value_mapping={'b': 0, 'h': 1}`). IMM1 left unresolved — its encoding varies by MOD1.
- **Phase 2-single, 2.5**: can't fit IMM1 across both MOD variants — no single equation works.
- **Phase 2.7**: tries splitting on MOD1.
  - `MOD1=b` sub: Phase 1+2-single resolves IMM1 as `direct` at 100%.
  - `MOD1=h` sub: Phase 1+2-single resolves IMM1 as `shift_right_1` at 100%.
- Emits `split_request = {"field": "MOD1", "reason": "..."}`. Form B splits into `c_2b_032_MOD1v0` and `c_2b_032_MOD1v1`. Each sub re-enters and resolves cleanly without further drama.

## Worked example: pi32v2 mantissa-shift (Phase 2.5)

A cluster of `[REG + IMM] &= 0xFFFFFFFD`-style instructions where IMM is encoded via the pi32v2 `packedimm12` mantissa-shift form:

- **Phase 1**: resolves REG, IMM1 offset. IMM2 (the AND-mask) left unresolved — non-linear encoding.
- **Phase 2-single**: no linear transform fits — `direct` at ~80% best case.
- **Phase 2.5**: `recover()` returns a Solution with `f_name=MantissaShift_8`, `E` covering the mantissa bits, `E_extra={"shr": ...}` covering the shift bits, `k=0xffffffff` (the XOR-with-NOT), and coverage 1.0. FieldMapping carries the full Solution; the SLEIGH gen later emits the action `imm = ((0x80|mantissa) << 8) >> shr` (or the legacy IMM field bit-extracted equivalent — see Phase 6 v2 in [SLEIGH Generation](../isatools/sleigh.md)).

## Bit numbering convention

All positions use **string positions** (left-to-right indexing):

- Position 0 = leftmost character = MSB
- Position N-1 = rightmost character = LSB

```
Bit string:  0 1 0 0 1 0 1 1 0 1 1 0 0 0 0 1
Position:    0 1 2 3 4 5 6 7 8 9 ...       15
```

The integration adapter at `isa_recovery/imm_recovery/integration/pipeline_adapter.py` translates between this MSB-first convention and `imm_recovery`'s LSB-first convention transparently.

## Testing

```bash
# Run the BI's unit tests
pytest isa_recovery/tests/test_agents/test_bit_interpreter.py -v

# Run the BI on a single cluster (deterministic — no LLM key required)
python scripts/verify_bi_per_cluster.py \
    integration_tests/pi32v2/output/checkpoint.json \
    integration_tests/pi32v2/firmware.asm \
    --cluster c_4b_106
```
