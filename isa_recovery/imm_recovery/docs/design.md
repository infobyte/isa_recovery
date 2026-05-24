# Design

## The equation

    imm = f( E . i  XOR  k )  +  c  +  r * pc_next

| Symbol | Meaning |
| ------ | ------- |
| `i` | instruction bits (Python int, `Sample.raw_int`) |
| `E` | extraction matrix — one row per output bit |
| `k` | XOR mask (per-output-bit) — handles inversion and forced-1 bits |
| `f` | post-processor — `identity` for ~95% of cases, `MantissaShift_K` for pi32v2 packedimm12 D/E/F |
| `c` | integer additive constant — handles `+K` biases with possible carry |
| `r` | PC-relative flag |
| `pc_next` | `pc + size_bytes` — next-instruction address |

Matrix-vector products and XORs operate over GF(2). The integer
constant and PC term operate over ordinary integers.

## Type schemas

### `Sample` (input element)

    @dataclass(frozen=True)
    class Sample:
        raw_int: int                      # instruction bits packed LE
        decoded_imm: int                  # ground-truth imm (signed Python int)
        pc: int | None = None             # known address (or None if not PC-relative)
        decoded_regs: tuple[int, ...] = () # optional, for cross-checks

Bits are MSB ↔ LSB indexed via the raw int. We treat the instruction
as a flat bit vector across all chained words for multi-word forms;
this matches the SLEIGH naming for pi32v2 (`imm0406s` = w0[4..6],
`imm1627` = w1[0..11], etc.) once you read `raw_int` as the full
chain.

### `Cluster` (input container)

    @dataclass(frozen=True)
    class Cluster:
        size_bits: int                       # 16 / 32 / 48
        fixed_mask: int                      # opcode-bit mask
        fixed_value: int                     # values pinned by opcode
        reg_field_masks: tuple[int, ...]     # register-encoding bits (excluded from imm search)
        samples: tuple[Sample, ...]
        mnemonic_hint: str | None = None

The constructor validates that every sample's fixed bits match the
declared `fixed_value`. The search space for the immediate is
`variable_mask & ~union(reg_field_masks)`.

### `Solution` (output element)

    @dataclass
    class Solution:
        f_name: str
        E: tuple[BitSource, ...]             # bitmask ints, one per imm output bit
        k: int                               # packed XOR mask
        c: int = 0
        r: bool = False
        E_extra: dict[str, tuple[BitSource, ...]]  # extra inputs for multi-arg f

        covered: frozenset[int]              # sample indices this fits exactly
        coverage: int
        coverage_ratio: float
        description_length: int              # MDL bit-count
        confidence: float                    # 1 - P(fit by chance)
        composite_score: float               # used for ranking
        residuals: dict[int, int]            # sample_idx -> mismatch (for diagnostics)

`reconstruct(sample, size_bits)` evaluates the equation against one
sample. `format_equation()` returns a human-readable string.

### `RecoveryResult` (output container)

    @dataclass
    class RecoveryResult:
        cluster: Cluster
        primary: Solution | None
        partials: list[Solution]             # sorted by composite_score desc
        unexplained_samples: list[int]
        selector_hypothesis: tuple[int, ...] | None
        diagnostics: dict

The primary is the highest-scoring solution. Partials are reported
above a coverage threshold (default: max(5 samples, 5%)). Partials
that are structurally identical to the primary are suppressed.

## BitSource as bitmask int

A row of `E` is a single Python int:
- `row == 0` ⇒ all-zero row (constant; the `k` bit determines 0/1)
- `popcount(row) == 1` ⇒ direct copy from one instruction bit
- `popcount(row) == 2` ⇒ XOR of two instruction bits

The solver enumerates rows by weight (0 → 1 → 2) and stops at the
first match.

Compact format helpers in `types.py`:
- `bit_source_weight(row)` — popcount
- `bit_source_bits(row)` — sorted list of selected bit indices
- `bit_source_format(row, k_bit)` — `i[12]`, `!i[12]`, `i[5]^i[12]`, etc.

## f-library

`f_library.py` registers each post-processor by name:

    @dataclass(frozen=True)
    class FFunction:
        name: str
        arity: int                  # 1 for identity; 2+ for MantissaShift etc.
        extra_input_names: tuple[str, ...]
        priority: int               # lower = tried first
        compute: Callable[..., int]
        inverse: Callable[..., int] | None

The solver invokes `compute` to produce predictions and `inverse` (when
available) to derive a fitting target. `MantissaShift_K` has no
closed-form inverse, so the solver handles it via slice enumeration
rather than direct GF(2) fitting.

To add a new `f`: write a function, build an `FFunction`, call
`register(...)`. The solver's stage-4 loop picks it up automatically.

## Composite ranking

The score is intentionally simple:

    score = coverage_ratio - 0.001 * description_length - 0.01 * [f != identity]

- **Coverage** dominates. A solution that explains more samples wins.
- **Parsimony** (`description_length`) breaks ties. Simpler ⇒ better.
- **f complexity** is a tiny penalty so identity beats MantissaShift
  on equivalent coverage (which only matters when both happen to fit).

Two equivalent solutions can score identically. The `_solution_signature`
key (in `solver.py`) deduplicates them.

## Why the solver is structured by stage

Each stage's logic is gated on the `stage` parameter. Earlier stages
remain reachable from later stages — Stage 4 still tries `f=identity`
first because it's first in the priority order. The regression tests
verify this: a cluster solvable at Stage 1 is still solved correctly
(and with `f=identity`) when invoked at Stage 5.

This keeps the test suite trustworthy as the framework grows. Adding
a new `f` only needs new Stage-4 tests; the existing Stage-1..3 tests
detect accidental regressions.
