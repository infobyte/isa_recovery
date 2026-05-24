# Immediate-Encoding Recovery

`isa_recovery/imm_recovery/` is a self-contained GF(2) equation solver that recovers an immediate's encoding from paired `(instruction_bytes, decoded_immediate)` samples. It is the engine behind the bit interpreter's [Phase 2.5](../agents/bit-interpreter.md#phase-25-imm_recovery-gf2-solver) and the source of the `Solution` and `SleighFragment` objects that downstream agents consume.

The module is deliberately isolated — no circular imports back into the rest of `isa_recovery`, its own test suite, and a stable public surface defined in `imm_recovery/__init__.py`.

## The Unifying Equation

Every immediate encoding the solver can recover fits the same shape:

$$
\mathrm{imm} = f(E \cdot i \oplus k) + c + r \cdot pc_\text{next}
$$

| Symbol | Meaning |
|---|---|
| `i` | The instruction word (bits, MSB-first) |
| `E` | Extraction matrix — one row per output bit, each row is a bitmask over `i` |
| `k` | XOR mask applied before `f` (used to flip / force / sign-extend bits) |
| `f` | Post-processor: `identity`, `MantissaShift_K`, … |
| `c` | Integer bias |
| `r` | PC-relative flag (multiplies by `pc_next`) |
| `E_extra` | Extra extraction matrices keyed by `f`'s additional inputs (e.g. `MantissaShift` needs both mantissa and shr bits) |

A `Solution` is just the tuple `(f_name, E, k, c, r, E_extra)` plus coverage diagnostics. The shape is general enough to cover every Family A–E pi32v2 encoding and the standard LEGv8 / ARM / MIPS forms; the f-library is the extension point for shapes that aren't pure linear-over-GF(2).

## Public Surface

```python
from imm_recovery import (
    # Inputs
    Sample, Cluster, BitSource, to_msb_first,
    # Outputs
    Solution, RecoveryResult, SleighFragment,
    # Solver
    recover,
    # SLEIGH translation
    solution_to_sleigh,
    # Serialization for checkpointing
    solution_to_dict, solution_from_dict,
    sleigh_fragment_to_dict, sleigh_fragment_from_dict,
    solutions_equal_equation,
)
```

The entry point is `recover(cluster, stage=N)` → `RecoveryResult`, which contains the primary solution (best-fit `Solution`) and a ranked list of partials for clusters that host multiple encoding variants.

## Inputs: Sample and Cluster

```python
@dataclass(frozen=True)
class Sample:
    raw_int: int          # the instruction word, as an integer
    decoded_imm: int      # ground-truth immediate from objdump
    pc: int = 0           # instruction address (only used when r=True)
```

```python
@dataclass(frozen=True)
class Cluster:
    size_bits: int                          # 16, 32, 48
    fixed_mask: int                         # bits constant across the cluster (opcode)
    fixed_value: int                        # the constant values at those bits
    reg_field_masks: tuple[int, ...] = ()   # known register-encoding bits — excluded from imm search
    samples: tuple[Sample, ...] = ()
    mnemonic_hint: Optional[str] = None
```

The `candidate_imm_mask` is computed deterministically as `variable_mask & ~union(reg_field_masks)`. That's the search space the solver searches over — every other bit is either pinned by the opcode or already accounted for by a register field.

Clusters are built from the pipeline's data model by `imm_recovery/integration/build_recovery_cluster`, which takes a `Cluster` + `TextAnalysis` + resolved `FieldMapping`s and produces an `imm_recovery.Cluster` ready to feed into `recover()`.

## Stage Progression

The solver is incremental. Each stage adds capability without modifying earlier stages' fitting logic.

| Stage | Adds | Pi32v2 coverage |
|---|---|---|
| 1 | Linear: identity, sign-ext, scaling, XOR mask, forced-MSB, multi-piece, replication | ~50% |
| 2 | Integer bias `c` | +10% |
| 3 | PC-relative (length-aware `pc_next`) | +10% |
| 4 | Non-identity `f` (`MantissaShift_K` for pi32v2 packedimm12 D/E/F) | +10% |
| 5 | Selector discovery (auto-partition mixed-encoding clusters) | +5% |

`stage=4` is the default and what the bit interpreter calls in Phase 2.5. Stage 5 is opt-in because the selector hypothesis adds complexity without changing the primary solution — Phase 3.5 in the bit interpreter uses it for cluster-splitting hints.

### Coverage at the edges

- **Identity over `E = (1<<bit) for bit in candidate_imm_bits` with `k=0`, `c=0`, `r=False`**: the trivial "raw bits ARE the immediate" case.
- **Stage 4 `MantissaShift_K`** is the pi32v2 modified-immediate encoding `imm = ((0x80 | mantissa) << K) >> shr`. The K ∈ {8, 16, 24} variants cover the three packedimm12 D/E/F families.
- **Stage 5 selector** finds an instruction bit that splits the cluster into two sub-clusters where each sub-cluster has its own primary Solution. Returns a `selector_hypothesis = (bit, sub_solutions)` rather than a single primary.

What's **not** covered by the current f-library: modified-immediate-with-NOT (e.g. `imm = packedimm12 XOR 0xFFFFFFFF`) — observed on pi32v2 clusters c_4b_106 / c_4b_361 and currently treated as a known limitation. The bit interpreter detects the failure via `recover()` returning `primary=None` on both sides of the bit-split and falls through to lower-confidence emission.

## Outputs: Solution and RecoveryResult

```python
@dataclass
class Solution:
    f_name: str                              # "identity" or "MantissaShift_K"
    E: tuple[BitSource, ...]                 # extraction matrix
    k: int
    c: int = 0
    r: bool = False
    E_extra: dict[str, tuple[BitSource, ...]] = field(default_factory=dict)
    # Coverage
    covered: frozenset[int]
    coverage: int
    coverage_ratio: float
    # MDL-style scoring
    description_length: int
    confidence: float
    composite_score: float
    # Diagnostics
    residuals: dict[int, int]

    def reconstruct(self, sample: Sample, size_bits: int) -> int:
        """Apply this solution to a sample and return the predicted imm."""
```

`reconstruct()` is the runtime accessor: feed it a `Sample` and it returns the predicted immediate. This is what the [knowledge manager's `_verify_branch_info_via_solution`](../agents/knowledge-manager.md#phase-4-post-llm-verification-gates) uses to verify branch targets without needing to express the equation as `(relative_to, scale, signed)`.

Scoring is **composite-ranked**, not pure-coverage-ranked:

$$
\text{composite\_score} = \text{coverage\_ratio} - 0.001 \cdot \text{DL} - 0.01 \cdot [f \ne \text{identity}]
$$

This prefers parsimonious solutions when two fit equally well — a smaller `E` with `f=identity` always wins a tie against a larger `E` with `f=MantissaShift_16`.

`RecoveryResult.primary` is the best Solution, `partials` is the ranked list of others, `selector_hypothesis` is set when stage 5 found a splitting bit.

## SleighFragment

```python
@dataclass
class SleighFragment:
    display: str            # the constructor's display string
    pattern: str            # the SLEIGH constraint pattern
    disassembly_action: str # the [ ... ] block reconstructing the operand
    warnings: list[str]     # solver caveats surfaced to spec inspection
```

`solution_to_sleigh(sol, rec_cluster, mnemonic)` translates a `Solution` into a `SleighFragment`. The fragment is what gets attached to `InstructionEntry.sleigh_fragment` (after `sleigh_fragment_to_dict`); the [SLEIGH library](sleigh.md#recovered-equation-action-splicing) then either splices the disassembly action into the constructor body (for supported shapes like `MantissaShift_K`) or surfaces the fragment as a comment block.

## Serialization

Solutions are not Python-pickled — they're explicitly serialized to plain `dict` via `solution_to_dict` so they round-trip cleanly through JSON checkpoints. The same applies to SleighFragments. The serialization layer also deliberately excludes cluster-scoped diagnostics (e.g. `covered`, `residuals` keyed on sample indices) because those indices don't survive across pipeline runs.

`solutions_equal_equation(a, b)` compares two Solutions by their **equation** (f_name, E, k, c, r, E_extra) only — useful for KM-side dedup where two recovery runs on the same cluster should yield "the same Solution" even when sample indices differ.

## Integration Path

The bit interpreter's call sequence in Phase 2.5:

```python
from imm_recovery import recover, solution_to_sleigh, solution_to_dict
from imm_recovery.integration import build_recovery_cluster

rec_cluster = build_recovery_cluster(
    cluster, text_analysis, target_imm="IMM1",
    resolved_fields=[REG1, REG2],  # exclude their bits from imm search
)
result = recover(rec_cluster, stage=4)
if result.primary and result.primary.coverage_ratio >= 0.95:
    field.solution = solution_to_dict(result.primary)
    field.poc_coverage = result.primary.coverage_ratio
```

The KM then picks up `field.solution` in `_compute_sleigh_fragment` and `_verify_branch_info_via_solution`, and `_downgrade_on_low_poc_coverage` reads `field.poc_coverage` to gate confirmation.

## Testing

The module has its own test directory (`isa_recovery/imm_recovery/tests/`) with per-stage tests and a synthetic fixture generator. Run from the repo root:

```bash
PYTHONPATH=isa_recovery python -m pytest isa_recovery/imm_recovery/tests/ -v
```

Tests use the same synthetic cluster generators (`tests/fixtures/synthetic.py`) that produce ground-truth equations the solver must rediscover. The pipeline-vocabulary test (`test_pipeline_vocabulary.py`) exercises the integration adapter against real pi32v2 cluster shapes.

## See also

- [Bit Interpreter — Phase 2.5](../agents/bit-interpreter.md#phase-25-imm_recovery-gf2-solver) — where this engine is invoked in the pipeline.
- [Knowledge Manager — Recovered-equation encodings](../agents/knowledge-manager.md#recovered-equation-encodings-solution--sleighfragment) — how the KM consumes Solution / SleighFragment.
- [SLEIGH Library — Recovered-Equation Action Splicing](sleigh.md#recovered-equation-action-splicing) — how SLEIGH gen splices the fragment into the constructor.
- `imm_recovery/docs/framework.md` (in-tree) — the original framework design that motivated the PoC.
- `imm_recovery/docs/algorithm.md` (in-tree) — end-to-end walkthrough of how `recover()` works.
