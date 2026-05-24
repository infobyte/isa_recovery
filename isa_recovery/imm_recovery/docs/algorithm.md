# How the algorithm works

End-to-end walkthrough of the PoC's recovery procedure as it stands.
For the high-level framework idea, see `framework.md`.
For per-stage capability notes (what each stage *adds*), see `stages.md`.
This document covers *what actually happens when you call `recover()`*.

## 1. Inputs

The unit of work is a `Cluster`:

```
@dataclass(frozen=True)
class Cluster:
    size_bits: int                       # 16 / 32 / 48
    fixed_mask: int                      # bits constant across the cluster
    fixed_value: int                     # values of those constant bits
    reg_field_masks: tuple[int, ...]     # known register-encoding bit positions
    samples: tuple[Sample, ...]
    mnemonic_hint: str | None
```

The cluster carries a contract:

1. Every sample has the same instruction width (`size_bits`).
2. Every sample's bytes ANDed with `fixed_mask` equal `fixed_value` (the
   constructor validates this).
3. Bits in `reg_field_masks` encode register operands. They're known and
   *excluded* from the immediate search space.
4. Everything else — `variable_mask & ~union(reg_field_masks)` — is the
   space the algorithm searches over for the immediate encoding.

Each `Sample` carries `raw_int` (the instruction bytes packed
little-endian as a Python int), `decoded_imm` (the ground-truth
immediate value from the disassembler), and optionally `pc` (the
instruction's address, needed for PC-relative encodings).

## 2. The unifying equation

What the algorithm fits:

```
imm = f( E . i  XOR  k )  +  c  +  r * pc_next
```

where:
- `i` is the sample's `raw_int` viewed as a bit vector of width `size_bits`
- `E` is a tuple of bitmask integers, one row per output bit of the immediate
- `k` is a packed XOR mask (one bit per output bit)
- `c` is an integer additive constant
- `r ∈ {0, 1}` is the PC-relative flag
- `pc_next = pc + size_bytes` (length-aware)
- `f` is one of the registered functions (default `identity`)

Matrix-vector products are over GF(2): each row of `E` AND-masks the
instruction bits, then the parity of the result XORed with the
corresponding `k` bit produces one output bit. The integer constant `c`
and PC term are normal integer arithmetic on top.

## 3. The top-level loop

`recover(cluster, stage=N)` executes a fixed search ordered by cost:

```
for f_name in [identity, MantissaShift_8, MantissaShift_16, MantissaShift_24]:
    for r in [False, True]:
        for c_seed in [0, ±1..±16, min(imm), max(imm), ±2^N, ...]:
            sol = _try_fit(cluster, f=f_name, r=r, c=c_seed)
            if sol is not None:
                absorb_residual_constant(sol)    # Stage 2+
                populate_coverage(sol)
                score(sol)
                candidates.append(sol)

if stage >= 5 and no candidate hit ≥99% coverage:
    candidates += _probe_selectors(cluster)   # Stage 5

return _build_result(candidates, ...)
```

The trial space is pruned by `stage`:

- Stage 1: `f=identity`, `r=False`, `c=0`. Single trial.
- Stage 2: adds the c-seed loop.
- Stage 3: adds `r=True`.
- Stage 4: adds the f-library.
- Stage 5: adds selector probing for the no-full-cover case.

Each trial is independent. They all contribute to the candidate pool,
and the best one (by composite score) wins.

## 4. `_try_fit` — one trial

Given `(f, r, c_seed)`, the fitter:

1. **Computes the target column for each sample.** Starting from
   `decoded_imm`, subtracts `c_seed` and (if `r=True`) `pc_next`. The
   result is the value the GF(2) part of the equation must produce.

2. **Inverts f if possible.** For `f=identity`, the target is the value
   itself. For `MantissaShift_K`, the inverse is not closed-form, so the
   fitter takes a special multi-arity path described below.

3. **Determines the output bit width K.** Looks at the maximum absolute
   value across targets (signed-aware) and uses that as a width estimate.

4. **Solves each output bit independently.** For each `k_out` in `0..K-1`:
   - Build `target_col`: a single int packing bit `k_out` of every sample's
     target into one Python int (sample 0 → bit 0 of the column, …).
   - Call `fit_row_for_target(target_col, instr_columns, candidate_bits)`.
   - If no fit found, abandon this trial (return `None`).

5. **Assemble the result.** Collect rows and `k` bits into a `Solution`
   carrying `(f_name, E, k, c_seed, r, E_extra)`.

## 5. `fit_row_for_target` — the per-output-bit search

This is the core GF(2) operation. Given a target column and a precomputed
column for each candidate instruction bit, it tries successively higher
weights:

```
# Weight 0 — constant
if target == all-zero:    return row=0, k=0
if target == all-ones:    return row=0, k=1

# Weight 1 — single instruction bit, possibly inverted
for b in candidate_bits:
    if target == col[b]:          return row=(1<<b), k=0
    if target == NOT(col[b]):     return row=(1<<b), k=1

# Weight 2 — XOR of two bits
for b1, b2 in combinations(candidate_bits, 2):
    combined = col[b1] XOR col[b2]
    if target == combined:        return row=(1<<b1)|(1<<b2), k=0
    if target == NOT(combined):   return row=(1<<b1)|(1<<b2), k=1

return None
```

The "columns" are the secret sauce. For S samples, each "column" is a
single Python int whose bit `s` is the value at sample `s`. All column
operations are word-level: `target == col[b]` is one int comparison,
`col[b] XOR col[b2]` is one XOR, NOT is one XOR with all-ones. The
runtime is dominated by the loop, not the bitwise work, which is why
weight-2 with W=30 candidate bits and S=1000 samples is fast.

The columns are precomputed once per `_try_fit` and reused across all
output bit searches.

## 6. The function library

`f_library.py` registers post-processors by name. Each entry is:

```
FFunction(
    name: str,                  # "identity", "MantissaShift_16", ...
    arity: int,                 # 1 = takes one primary input
    extra_input_names: tuple,   # names of additional inputs (e.g., "shr")
    priority: int,              # search order (identity = 0, mantissa = 10)
    compute: callable,          # forward function: input -> output
    inverse: callable | None,   # reverse function (when closed-form exists)
)
```

`identity` is the trivial case used by ≥95% of clusters. The
`MantissaShift_K` family (K ∈ {8, 16, 24}) implements the pi32v2
packedimm12 D/E/F variants:

```
MantissaShift_K(mantissa, shr) = ((0x80 | mantissa) << K) >> shr
```

There's no closed-form inverse (the right-shift loses information), so
the solver doesn't compute a target and run the standard GF(2) fitter
on it. Instead, `_fit_mantissa_shift` does:

```
for each contiguous 7-bit slice in candidate_imm_bits as mantissa:
    for each contiguous 3-bit slice (disjoint from mantissa) as shr:
        for each sample:
            extract mantissa, extract shr, compute predicted imm
            count matches; abort early when misses exceed budget
        if matches >= 50% of samples:
            record as candidate solution
```

This is more expensive than the GF(2) path, which is why Stage 4 is the
last cheap-stage in the search order.

## 7. Stage 2 — integer bias `c`

The equation includes `c` as a free integer parameter. We seed it from a
combination of:

- 0
- Small integers ±1 through ±16 (covers G21/G23/G69 +K-style biases)
- `min(decoded_imm)` and `max(decoded_imm)` (data-driven — if the imm
  range is shifted, these tell us by how much)
- Powers of 2: ±2^8, ±2^10, ±2^12, ±2^14, ±2^16, ±2^24, ±2^32 (covers
  signed-via-XOR-mask reductions like G30 → c = -16384)

For each `c_seed`, the GF(2) fit runs against the residual
`decoded_imm - c_seed`. If a fit succeeds, `_absorb_residual_constant`
recomputes the predicted-minus-actual difference across samples. If
that difference is constant (which it should be when the fit is correct),
it's absorbed into the final `c`.

This means a fit with `c_seed=0` that "succeeds" but predicts every
sample with a constant offset of `+1` will have its offset absorbed,
producing a final solution with `c=1`. The seeds don't need to be exact;
they just need to be close enough that GF(2) can find the rest.

## 8. Stage 3 — PC-relative

When `r=True`, the fitter pre-subtracts `pc_next` from each sample's
target. `pc_next = sample.pc + (size_bits // 8)`, which is:

- 2 bytes for 16-bit instructions
- 4 bytes for 32-bit
- 6 bytes for 48-bit

This matches the pi32v2 SLEIGH convention (`inst_next`). Samples
without a `pc` field cause the trial to skip cleanly (the fitter
returns `None` for that trial).

## 9. Stage 5 — selector probing

When no candidate hits ≥99% coverage and `stage >= 5`,
`_probe_selectors` walks each variable bit and treats it as a candidate
selector:

```
for b in candidate_imm_bits:
    samples_0 = samples where bit b is 0
    samples_1 = samples where bit b is 1
    if both halves have ≥ 10% of total samples:
        sub_cluster_0 = cluster with bit b pinned to 0
        sub_cluster_1 = cluster with bit b pinned to 1
        r0 = recover(sub_cluster_0, stage=4)    # recurse capped at stage 4
        r1 = recover(sub_cluster_1, stage=4)
        if both halves recover with ≥ 95% coverage:
            map their coverage sets back to the parent cluster
            return (b, [r0.primary, r1.primary])
```

The recursive call is capped at Stage 4 to prevent runaway depth. The
returned solutions become *partials* in the parent `RecoveryResult`,
each carrying its coverage as a subset of the parent's samples. The
selector hypothesis is recorded in **MSB-first (pipeline)** numbering.

This handles 2-variant clusters where a single instruction bit
distinguishes the two encodings — exactly the design case in the
framework doc. Multi-bit selectors and ≥3-variant clusters need the
multi-variant set-cover design described in
`multivariant_future.md`.

## 10. Scoring and ranking

Each candidate solution is scored by `_score`:

- **Description length (MDL).** Per-row cost: weight-0 rows cost ~1 bit,
  weight-1 rows cost `1 + log2(W)` bits, weight-2 rows cost
  `1 + 2*log2(W)` bits. Plus 2 bits per set `k` bit, `log2(|c|+2)` bits
  for the integer constant, and 2 bits for the PC-rel flag.
- **Confidence.** A rough estimate of `1 - P(this many samples fit by
  chance)`. With S samples and K output bits, the chance of a random
  affine map fitting is `2^(-S*K)`. For S≥5 and K≥8 this is essentially
  1.
- **Composite score** (used for ranking):

```
score = coverage_ratio
      - 0.001 * description_length
      - 0.01  * (0 if f_name == "identity" else 1)
```

Coverage dominates. Parsimony breaks ties. `identity` gets a tiny
tiebreaker bonus so it beats `MantissaShift_K` at equal coverage and
DL.

## 11. Output assembly

`_build_result` sorts candidates by `(composite_score, coverage, -dl)`
descending and picks the highest as `primary`. Partials are the next
candidates with **disjoint coverage sets** from the primary and each
other (semantic dedup — two solutions with the same exact covered set
are functionally equivalent; only the lowest-DL representative is
kept). Stage-5 probed partials are appended after the standard
partials, again with dedup.

The `unexplained_samples` field lists sample indices not covered by
the primary. The `selector_hypothesis` is a tuple of MSB-first bit
positions when Stage 5 fired and found a clean partition.

## 12. Output rendering

A `Solution` can be rendered two ways:

- `format_equation()` — human-readable, e.g.
  `imm = {i[16], i[17], ..., i[23]} +12`. With `total_bits=N`, bit
  indices are emitted in MSB-first numbering to match the pipeline's
  `bit_mappings` vocabulary.
- `pipeline_summary(size_bits)` — dict shaped like a pipeline
  `FieldMapping`: `pos_start`, `pos_end`, `width`, `encoding_type`
  (e.g. `direct`, `twos_complement`, `shift_right_2_twos_complement`,
  `pc_relative_next_direct_biased_4`), `pieces` (for non-contiguous
  fields), `bias`, `pc_relative`, `scale`, `signed`, `xor_inv32`,
  `f_name`.

The pipeline_summary translation is best-effort. It inspects the `(E,
k, c, r, f)` tuple, counts leading zero rows (scale), detects
sign-extension (high rows replicating the last distinct source), and
splits non-contiguous field bits into `pieces`.

## 13. The MSB-first vs LSB-first convention

The PoC's internal representation is LSB-first: `(raw_int >> b) & 1`
extracts bit `b`. This matches Python's natural int semantics and is
the most efficient for bitwise work.

The pipeline (and pi32v2 SLEIGH spec) uses MSB-first numbering across
the full instruction: bit 0 = the most significant bit of the entire
instruction, bit `total_bits - 1` = the least significant. They're
related by `msb_b = total_bits - 1 - lsb_b`.

The PoC keeps LSB-first internally and converts at the boundary —
`bit_source_format` and `Solution.pipeline_summary` accept a
`total_bits` argument and emit MSB-first when given.

`to_msb_first(lsb_bit, total_bits)` is exposed at the top-level for
external callers who need to map between the two.

## 14. Sample size requirements

The GF(2) fit needs the sample-bit matrix to have rank ≥ W (instruction
width) over GF(2) for a unique solution. Practically:

- With random samples, S ≈ W + 10 gives rank ≥ W with high probability.
- With real samples (where bits are correlated through opcode and
  register fields), more samples are needed — typically 100-1000.
- If samples are too few, fits succeed but are "coincidental": the
  inferred E rows happen to match the data but may not generalize.

The PoC doesn't check rank before fitting. A possible enhancement is
to compute `entropy(instr_column[b])` per candidate bit and flag
low-entropy bits as untrustworthy.

## 15. Endpoint behavior

If the search produces no candidates that cover ≥ some threshold of
samples, the result has `primary=None` and `unexplained_samples`
populated. The runner script flags these as failures. The framework
doc's planned extension is to fall through to multi-variant set-cover
(see `multivariant_future.md`).

## File map

- `poc/types.py` — `Sample`, `Cluster`, `Solution`, `RecoveryResult`,
  bit-source helpers, the MSB-first conversion
- `poc/gf2.py` — column packing, weight-bounded `fit_row_for_target`,
  Gaussian elimination (fallback, currently unused)
- `poc/f_library.py` — function registry, identity, MantissaShift_K
- `poc/priors.py` — ordered candidate generation for the per-bit
  search (not currently used; the brute-force loop in
  `fit_row_for_target` is simple enough)
- `poc/solver.py` — `recover()`, `_try_fit`, stage gating, scoring,
  result assembly, selector probing
