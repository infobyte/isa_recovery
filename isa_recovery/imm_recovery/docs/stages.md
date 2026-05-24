# Stages

The solver is incremental. `recover(cluster, stage=N)` enables features
up to stage N. Tests are structured per stage with regression checks
to ensure later stages don't break earlier behavior.

## Stage 1 — Linear (GF(2) affine)

**Adds:** the base case `imm = E . i XOR k` with `f=identity, c=0, r=0`.

A single per-output-bit fitting pass with weight-bounded search (0 →
1 → 2). Captures:

- **Identity** — single contiguous field
- **Sign extension** — duplicate rows of `E` pointing at the sign bit
- **Scaling (pre-shift)** — leading all-zero rows of `E`
- **Zero extension** — trailing all-zero rows of `E`
- **Inversion / XOR-with-mask** — `k` bits set where the input is complemented
- **Forced-MSB / set-bit** — `k` bits set where the output is forced 1
- **Multi-piece** — `E` rows pointing at non-contiguous instruction bits
- **Bit replication (splat)** — multiple rows of `E` pointing at the same instruction bit
- **XOR mixing** (weight-2) — single rows of `E` that XOR two instruction bits

**Pi32v2 groups covered:** G08, G14-G19 (notpackedimm12), G20, G26,
G29, G35, G36, G40, G42, G45, G47-G50, G58, G60-G75 (mostly).
Roughly 50% of pi32v2 groups in raw count.

## Stage 2 — Integer bias `c`

**Adds:** the `+ c` term as an integer additive constant (with carry,
distinct from the bit-level XOR mask `k`).

Implementation:
1. Seed `c_seed ∈ {0, ±1..±16, min(imm), max(imm), ±2^N}`.
2. Subtract `c_seed` from every sample's `decoded_imm`, then run the
   Stage 1 GF(2) fit on the residual.
3. After a tentative fit, recompute the residual and absorb any
   remaining constant offset into `c`.

This captures cases where the linear part is fit-able but the output
is shifted by an integer constant whose bits don't cleanly map to
XOR — e.g. `+3` on a 4-bit field, where carries propagate.

**Pi32v2 groups added:** G21 (`+2` after `<<1`), G23 (`+1`), G31
(`+4096`), G69 (`+1`), plus the algebraic reductions of G30/G43/G53
(signed-via-XOR-mask → `c = -2^N`).

**Note on equivalent representations:** for small biases like `+4096`
on a 12-bit field, the result is identical to setting `k = 4096`
(bit-12 XOR). The MDL scoring picks whichever has shorter description.
Tests verify round-trip correctness, not specific representation.

## Stage 3 — PC-relative

**Adds:** the `+ r * pc_next` term, where `pc_next = sample.pc + size_bytes`.

Implementation:
1. For each `(f, c_seed)` trial, also try `r=True`.
2. When `r=True`, subtract `pc_next` from `decoded_imm` before fitting.
3. Skips `r=True` gracefully when `sample.pc is None`.

`pc_next` is length-aware: 2 bytes for a 16-bit instruction, 4 for
32-bit, 6 for 48-bit. This matches pi32v2's `inst_next` convention.

**Pi32v2 groups added:** G01-G07 (jaddr*), G41 (signed sp offset),
plus any PC-relative offsets in G64/G65/etc.

## Stage 4 — Non-identity `f`

**Adds:** the f-library is enabled. The solver tries every registered
`f_name` in priority order.

For multi-arity `f` (like `MantissaShift_K`), the inverse is not in
closed form, so the solver enumerates contiguous candidate slices for
each input field (`mantissa`, `shr`) and checks predictions
sample-by-sample. This is the slowest path — a few seconds per cluster
in the worst case — but only invoked when `f=identity` failed to
explain the cluster.

**Pi32v2 groups added:** G11-G13, G17-G19 (packedimm12 D/E/F, with and
without complement).

## Stage 5 — Selector discovery

**Adds:** when one cluster hosts multiple encoding variants
(distinguished by a 1-2 bit selector field), Stage 5 surfaces:

- Partial solutions for each variant (already done by earlier stages
  — Stage 5 just lifts the partial-coverage cap).
- A `selector_hypothesis` field: the instruction bits that perfectly
  partition the variants' coverage sets.

**Pi32v2 groups added:** the `packedimm12` family overall, where
`imm2627` selects among four variants. A downstream caller can act on
the selector hypothesis by re-clustering and re-running `recover` on
each sub-cluster.

## What still isn't covered

- **Discovering an unknown `f`** — the library is fixed at startup.
  If a new ISA hides a different non-linear encoding, Stage 4 falls
  through to "no solution" and the residual must be inspected by hand.
- **Length discrimination** — assumed solved upstream.
- **Variable-bit / register-field identification** — assumed solved
  upstream.
- **Sub-opcode-disguised-as-immediate** — the solver will happily fit
  these as `identity` encodings; downstream tooling should detect the
  low-entropy signature and refactor them into the mnemonic.
