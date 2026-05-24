# Immediate-Encoding Recovery — Unifying Framework

Captured idea: a single algebraic form that subsumes every immediate
encoding observed across mainstream ISAs and (crucially) all pi32v2
encoding groups, together with the recovery algorithm that fits it
from paired `(instruction_bytes, decoded_immediate)` samples.

## Preconditions (assumed already solved upstream)

The framework treats these as **given inputs**, not things to recover:

1. **Length discrimination** — instruction width per sample (16/32/48
   bits for pi32v2) is already known. Word/halfword boundaries are
   aligned before the equation is applied.
2. **Instruction size** — concrete byte width per sample is known.
3. **Variable bits** — which bit positions are non-opcode (i.e.
   participate in operand/register/immediate encoding) is already
   determined. The framework only fits the immediate within the
   variable-bit subset; register-encoding bits are separately
   identified and excluded.

With those three things established, the immediate-recovery problem
reduces to: **find the function that maps instruction bits to the
immediate value printed by the disassembler.**

---

## The unifying equation

For a given mnemonic (with its length and variable-bit layout fixed):

```
imm  =  f(  E_1 · i  ⊕  k_1 ,  ... ,  E_n · i  ⊕  k_n  )
      +  c
      +  r · pc_next
```

| Symbol | Type | Role |
| --- | --- | --- |
| `i` | bit vector ∈ {0,1}^W | instruction bits (across all words for this length) |
| `E_j` | matrix ∈ {0,1}^(K_j × W) | extraction matrix — row k = which instruction bits feed output bit k of input j |
| `k_j` | bit vector ∈ {0,1}^K_j | per-bit XOR mask (inversion / forced-1 bits) |
| `·` and `⊕` | matrix product / sum **over GF(2)** | XOR for sum, AND for product |
| `f` | function | post-processor — identity for most cases, `MantissaShift_K` for pi32v2 packedimm12 D/E/F |
| `c` | integer | constant additive bias (with carry — distinct from `k`) |
| `r` | {0, 1} | PC-relative flag |
| `pc_next` | integer | address of the byte after the current instruction (length-aware) |

Special case for the common form (`f = identity`, `n = 1`):

```
imm  =  E · i  ⊕  k  +  c  +  r · pc_next
```

This is an **affine map over GF(2)** plus an integer bias plus optional
PC reference. ~95% of all immediates across all mainstream ISAs collapse
to this case.

---

## What each parameter absorbs

| Encoding feature | Captured by |
| --- | --- |
| Direct bit copy | `E` row of weight 1 |
| Bit inversion | weight-1 `E` row + corresponding `k` bit set |
| Scrambled / non-contiguous field | `E` with rows pointing to non-adjacent instruction bits |
| Scaling (implicit zero LSBs) | low rows of `E` are all-zero, low `k` bits are 0 |
| Zero extension | high rows of `E` are all-zero |
| Sign extension | high rows of `E` all replicate the same row (point at the sign bit) |
| XOR with full mask (`notpackedimm12`) | `k` set to all-ones over the field |
| Forced-MSB / set-bit (`0x80 \| mantissa`) | `k` bit set at the forced position |
| Constant integer bias (`+K`, `+1`, `+4096`) | `c` |
| Signed-via-XOR-mask (G30/G43/G53) | reduces algebraically to `c = -2^N`, no special case |
| Byte/halfword replication (splat) | `E` with multiple rows pointing to the same instruction bit |
| Multi-piece reconstruction | `E` rows naturally point wherever needed; no contiguity requirement |
| XOR mixing (e.g. AArch64 BL I1/I2) | `E` rows with weight > 1 |
| Endianness | bit-numbering convention on `i` |
| PC-relative branch | `r = 1`; `pc_next = pc + size` is length-aware |
| Page-relative (ADRP-style) | `r = 1` and `c` absorbs the page mask |
| Mantissa + embedded shift (pi32v2 packedimm12 D/E/F) | `f = MantissaShift_K(mantissa, shift)` with three E inputs |
| Complemented mantissa+shift (pi32v2 G17–G19) | `f` post-composed with `k = all-ones` |
| Selector-dependent encoding (packedimm12 selector field) | sample grouping — fit one (E, k, c, f) per selector value |
| Sub-opcode disguised as imm (pi32v2 G68/G76–G78) | outside scope — fold the field into the mnemonic |

---

## The function library `f`

Small, fixed list. New ISAs may add entries.

| Name | Definition | Used by |
| --- | --- | --- |
| `identity(x)` | `x` | Everything except the cases below |
| `MantissaShift_K(mant, shr)` | `((0x80 \| mant) << K) >> shr`, K ∈ {8, 16, 24} | pi32v2 G11–G13, G17–G19 (with k=ones) |
| `ROR(v, c)` | rotate-right (32-bit) | ARM A32 data-processing immediate (not pi32v2) |
| `DecodeBitMasks(N, imms, immr)` | AArch64 logical bitmask algorithm | AArch64 logical-imm (not pi32v2) |
| `ThumbExpandImm(v)` | ARM Thumb-2 modified-immediate algorithm | Thumb-2 (not pi32v2) |

For pi32v2 in practice, only `identity` and `MantissaShift_K` are needed.

---

## Recovery algorithm

Inputs: per (mnemonic, length, selector?) group, a set of samples
`(i_s, imm_s, pc_s)` where the variable bits of `i_s` and the decoded
immediate `imm_s` are known.

```
for f in [identity, MantissaShift_8, MantissaShift_16, MantissaShift_24]:
    for r in [0, 1]:
        for c_seed in candidate_constants:      # 0, ±small_pow2, ±2^field_widths
            target_s  = f^{-1}( imm_s − r·pc_next_s − c_seed )   for each s
            (E, k)    = solve_GF2_with_priors(i_s, target_s)
            if validates on holdout:
                # absorb any residual constant into c
                c = c_seed + median(imm_s − reconstruct(...))
                return (f, r, c, E, k)
```

`solve_GF2_with_priors` performs an ordered search per output bit of
the target (see priors below). Falls back to general Gaussian
elimination over GF(2) for unexplained bits, then weight-bounded XOR
search (weight 2, then 3) before giving up on the current `(f, r, c)`.

### Ordered priors for `solve_GF2_with_priors`

Ranked by strength of signal — try cheap, high-prior candidates first:

**P1. Sparsity.** Weight-0 first, then weight-1, then weight-2. Most
rows of `E` are weight 0 or 1.

**P2. Contiguity.** If output bit `k−1` sourced from instruction bit
`b`, try `b+1` first for bit `k`. Decays with distance.

**P3. Scaling at LSB.** Low output bits are far more likely to be
all-zero than high bits. Walk LSB→MSB, try constant-0 first until the
first non-zero output bit appears.

**P4. Sign-ext template.** Once a field of width N ending at bit
`b_sign` is identified, batch-assign all higher output bits to
`b_sign` if they match.

**P5. Inversion rare.** Try non-inverted before inverted.

**P6. Cross-mnemonic field reuse.** Once one mnemonic's `E` is known,
prior over field positions sharpens across subsequent mnemonics.
Critical for pi32v2 where many mnemonics share field layouts.

**P7. Byte/halfword alignment.** Field boundaries cluster on
multiples of 4 or 8. Weak prior, useful as tiebreaker.

**P9. Replication.** After a contiguous field of width `w` ends, try
"same source as `w` positions earlier" before global search.
Detects byte/halfword splat (pi32v2 G09, G10, G15, G16).

**P10. Forced-MSB.** When the field width is identified but the top
1–3 bits of the output are constant-1, mark those as `k` rather than
extending `E`.

### Integer bias detection (`c`)

After tentative `(E, k)` is found, compute residual:

```
residual_s  =  imm_s  −  (E · i_s ⊕ k)  −  r · pc_next_s
```

- If `residual_s` is constant across all `s`: that constant is `c`. Done.
- If it varies: the current `(f, r, E, k)` is wrong. Backtrack.

Seed candidate `c_seed` values from: 0, ±1, ±2, ±2^N for N ∈ {field
widths in this ISA}, ±median(imm_s).

### Selector discovery (when one mnemonic has multiple encodings)

If `solve_GF2_with_priors` succeeds on a strict subset of samples and
fails on the rest, look for a small (≤ 4-bit) instruction field that
partitions the samples cleanly. That field is the selector. Re-group
and fit per selector value.

For pi32v2 this manifests as `imm2627` selecting between packedimm12
variants A/B/C/D.

---

## Complexity

For one (mnemonic, length, selector) group with W ≤ 48 bits, K ≤ 32
bits, S ≈ 100–1000 samples, w = 64-bit word size:

- **Per (f, r, c_seed) trial:** O(K · S · W² / w) word ops, weight-2
  bounded. ~500K word ops for typical pi32v2 sizes. Microseconds.
- **Full search over f × r × c_seed:** small constant factor on top.
- **Per-mnemonic with active priors:** drops to O((K + W) · S / w)
  expected, because the first candidate is usually correct.
- **Full ISA (200 mnemonics):** seconds total. Dominated by corpus
  parsing, not solving.

Sample lower bound: need at least `W` linearly independent
instruction-bit vectors for unique solution. Practically use 100–1000
per group for robustness.

---

## pi32v2 coverage scorecard

Cross-check against `PI32V2_IMMEDIATES_RESUME.md`'s 78 encoding groups:

| Pattern (from spec) | # groups | Mechanism in framework | Status |
| --- | --- | --- | --- |
| 1. Identity | 24 | linear `E` | covered |
| 2. Sign-ext | 6 | duplicate sign rows in `E` | covered |
| 3. Pre-shifted ×2/×4 | 9 | zero LSB rows in `E` | covered |
| 4. Biased `bits + K` | 4 | `c` term | covered (needs `c`) |
| 5a. XOR-mask `notpackedimm12` | 6 | `k = ones` | covered |
| 5b. XOR-mask G30/G43/G53 | 3 | `c` term (algebraically reduces) | covered (needs `c`) |
| 6. Byte/halfword replication | 4 | replicated rows in `E` + P9 prior | covered |
| 7. Forced-MSB / set-bit | (within G43) | `k` + P10 prior | covered |
| 8. Mantissa + embedded shift | 6 | new `f = MantissaShift_K` | covered (needs new f) |
| 9. Multi-piece reconstruction | 16 (overlap) | native to `E` | covered |
| 10. Subtable indirection | — | naming only | n/a |
| Sub-opcode disguised as imm | 4 | outside scope | punt |

**Effective coverage: 74 of 78 groups** with two extensions to the
base equation (`c` and `MantissaShift_K`) and two extra priors (P9
replication, P10 forced-MSB). The 4 sub-opcode-disguised groups are
not really immediates and are deliberately punted per the spec.

---

## What the framework does NOT cover

Honest limits:

- **Length discrimination** — must be solved upstream (precondition).
- **Variable-bit identification** — must be solved upstream
  (precondition). The framework only fits within already-identified
  variable bits.
- **Sub-opcode-disguised-as-imm** — semantic, not encoding-level.
  Detect via low entropy in the decoded immediate (only a handful of
  distinct values across the corpus), then refactor into the mnemonic.
- **Discovering an unknown `f`** — the library is fixed. If pi32v2
  hides another non-linear encoding I haven't seen, the fitting will
  fail and the residual must be inspected manually. The MantissaShift
  family is the only known pi32v2 case.
- **Adversarial / cryptographically-mangled encodings** — none exist
  in practice for embedded ISAs.

---

## Open items

- Decide whether to express byte/halfword replication via repeated
  `E` rows (cleaner equation, breaks the contiguity prior) or as a
  named `f` (more explicit, but adds library entries).
- Confirm empirically that G30/G43/G53 really do collapse to
  `extract + integer offset` on real samples — the algebra suggests
  yes, but worth a sanity check.
- Implement the selector-discovery loop as a generic step, not a
  pi32v2-specific hack. It will help on any ISA that overloads
  mnemonics across multiple encodings.
- Consider whether `pc_next` should be exposed as `pc + size(member)`
  generically, since pi32v2 always uses `inst_next` (per the spec).
  Other ISAs use `inst_start` or `pc + bias` — keep `r · pc_next` as
  the most common form and treat ARM A32's PC+8 etc. as `c`-absorbed
  edge cases.

---

## References

- `PI32V2_IMMEDIATES_RESUME.md` — source spec (Quarkslab ghidra-jieli
  SLEIGH condensed to 78 groups).
- The pi32v2 spec marks signed pieces with trailing `s` in field
  names; sign is applied per-piece before assembly. The framework
  handles this via per-piece sign-extension rows in `E`.
- PC base for pi32v2 is always `inst_next = member.address +
  member.size`. No pi32v2 form uses `inst_start`.
