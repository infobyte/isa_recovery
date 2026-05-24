# Cluster Sub-Splitting

`isatools/cluster_subsplit.py` is a bootstrap-time pass that pre-emptively splits clusters which mix multiple instruction encodings, before the LangGraph pipeline sees them. It is deterministic, requires no LLM, and runs once during bootstrap. The result is exposed as a `trait:cluster_subsplit` metadata entry for traceability.

## Why It's Needed

The bootstrap clusters instructions by `(size, type_pattern, fixed_bits)`. Two cases force genuine instruction families into a single cluster:

- **Catch-all clusters.** Anything the disassembler labels as unknown lands in a cluster whose only commonality is byte size — the entire mask is variable. In pi32v2 this is `c_2b_000` with 3351 members.
- **Sub-opcode hiding.** Two distinct encodings can share their fixed-bit prefix while differing in bits the bootstrap reads as variable. In pi32v2, `c_4b_242` mixes `stb` and `sth` because their byte/halfword discriminator lives in three bits that the bootstrap mask shows as `xxx`.

The LangGraph pipeline eventually discovers these mixtures through TI → BI → KM conflict-resolution loops, but each discovery costs LLM calls and iterations. The sub-split pass catches the same mixtures up front with pure bit-pattern analysis.

## The Two Approaches

### Approach 1 — Length-rule free bits (architectural)

The length-encoding rules (`isatools/length_encoding.py`) examine specific bits of halfword 0 to decide instruction size. Some bits in that set are **pinned** by the rule for size `S` (must take a specific value); others are **free** (can legally take either value while still classifying as size `S`).

A single instruction belongs to one group/variant, so its halfword-0 rule bits take one specific value. If a cluster of size `S` shows variability in the rule-free bits, the cluster is a mixture of different groups/variants by construction.

For pi32v2:

| Size | Pinned rule bits | Free rule bits (split candidates) |
|------|------------------|-----------------------------------|
| 2B   | none (default fallback) | bits 0-7 |
| 4B   | bits 0-2 = `111` | bits 3-7 |
| 6B   | bits 0-7 = `11111111` | none |

(With `contiguous_only` filtering, bit 11 — the only isolated rule-bit in pi32v2 — is dropped from both 2B and 4B free sets.)

### Approach 2 — Statistical opcode region (empirical)

For each size class, count how often each bit position is fixed across all clusters of that size. Positions fixed in ≥ `statistical_threshold` (default 0.8) fraction of clusters are likely architectural opcode bits even when the length rules don't reference them — variant sub-opcodes, secondary operation selectors, etc.

A cluster with variability in any such position is likely a mixture.

For pi32v2 size 4: bits 16-26 of the full mask are fixed in ≥80% of clusters. That's the word-1 opcode region for 32-bit instructions, which is invisible to Approach 1 (the length rules only constrain halfword 0).

For MIPS size 4: bits 0-5 only — the canonical 6-bit primary opcode field. Approach 2 recovers this with zero MIPS-specific knowledge.

## The Contiguous-Only Filter

Both opcode regions can include positions that look opcode-bearing in aggregate but are actually operand bits in specific encodings:

- **Approach 1:** an isolated rule bit (one position separated from the contiguous rule region by non-rule positions) tends to be a length-decoder hint that only fires under specific conditions. In pi32v2, bit 11 is examined only when byte1 = 0xFF (the size-6 rule); for any other byte1, bit 11 is free to encode register operands. Treating it as opcode triggers false splits on `c_2b_004` (`rN &= rN`), `c_2b_005` (`if (rN != IMM) goto IMM`), and similar.
- **Approach 2:** an isolated statistically-fixed bit can be coincidence — operand bits that happened to take the same value in a sub-population of clusters.

The filter requires every opcode-region bit to be part of a contiguous run of length ≥ 2. Empirically this eliminates the dominant FP class.

## The Max-Leaves Gate

If the predicted split would produce more than `max_leaves` (default 4) sub-clusters, the original cluster is preserved unchanged. The architectural intuition: a real instruction family — defined by sharing a textual structure — rarely has more than a handful of variants. A wide predicted split is evidence of either:

- A noise/catch-all cluster (e.g. MIPS's `.word` cluster with 5236 unknowns and varying primary opcodes).
- Operand-as-opcode confusion — what looked like opcode bits across clusters is operand bits in this particular encoding (e.g. pi32v2's `c_2b_060` which has 451 "distinct mnemonics" that are all the same instruction with different `b[rN+IMM]` operands).

Empirically, `max_leaves=4` catches every catch-all in pi32v2 (28 of them) and the `.word` catch-all in MIPS while preserving all genuine splits. See the evaluation section below.

## Pre-Split Dedup

Some bootstrap clusters share the exact same `(size, bit_mask)` but were created as separate entries because of text-token shape differences:

- `c_2b_050` and `c_2b_051` both have mask `100xxxxxxxxx0000`. Members are `rep N M` and `rep N M {` — the same instruction; the `{` is a context marker.
- `c_2b_083`/`c_2b_085` and `c_2b_095`/`c_2b_097`: identical push/pop masks where the bootstrap clusters by register-list-length textual variation.

The pre-split dedup pass merges these before the split logic runs. The merge is safe — they describe the same encoding skeleton.

## Post-Split Dedup (Disabled by Default — Unsafe)

After splitting, more clusters can converge to identical masks. This is the bootstrap's catch-all leaking back into its siblings: when we split `c_2b_000` (everything variable) on bits 0-7, sub-clusters can land on the same mask as `c_2b_001` (which had byte1 = 0x00 fixed natively).

This is **not** the same operation as pre-split dedup. The reason: the bootstrap's catch-all is itself a mixture, and `c_2b_001` is also a mixture (it contains 22 distinct 2-byte instructions all with byte1 = 0x00: `nop`, `rts`, `csync`, `btbclr`, etc.). Merging them by mask would conflate fundamentally different instructions whose discriminators live in the variable byte0 region — bits our predictor doesn't see as opcode.

Of 98 post-split dedup candidates measured on pi32v2, 34 mix multiple distinct known mnemonics. Post-split dedup is off by default; it's exposed as a configuration option for research only.

## Configuration

```yaml
subsplit:
  enabled: true                    # opt-out by setting to false
  enable_approach1: true
  enable_approach2: true
  statistical_threshold: 0.8
  contiguous_only: true
  max_leaves: 4                    # 0 disables the gate
  enable_pre_split_dedup: true
  enable_post_split_dedup: false
```

## Evaluation Numbers

### pi32v2 (variable-length, the worst-case ISA)

With defaults applied to a fresh bootstrap output:

| Metric | Value |
|--------|-------|
| Input clusters | 549 |
| Output clusters | 672 (1.2× expansion) |
| Splits by Approach 1 | 32 |
| Splits by Approach 2 (beyond A1) | 59 |
| Clusters gated by `max_leaves=4` | 28 |
| Pre-split dedup merges | 4 |
| Recall vs known pipeline splits | 54.5% (12 of 22) |
| Precision among already-processed clusters | 92.3% |

The 28 gated clusters are exactly the catch-alls and operand-variation clusters that would otherwise explode. The 4 dedup merges recover bootstrap's token-shape fragmentation.

The 10 "missed" pipeline splits are mostly cases where the pipeline split clusters whose members are all the same instruction (text disambiguation through operand encoding, not opcode-level distinction) — our gate correctly preserves them as single clusters.

### MIPS (fixed-width, the trivial case)

With defaults:

| Metric | Value |
|--------|-------|
| Input clusters | 223 |
| Output clusters | 224 (1 over-split escapes the gate at 2 leaves; the catch-all is preserved) |
| Splits by Approach 1 | 0 (no length rules) |
| Splits by Approach 2 | 1 |
| Clusters gated | 1 (the 5236-member `.word` catch-all that would have split into 26 leaves) |

The over-split cost on MIPS is one extra cluster — effectively zero compromise.

## Known Limitations

**Hierarchical opcodes** are not handled. MIPS has a 6-bit primary opcode plus secondary opcodes that live in different bit ranges per primary (COP1 format at bits 6-10, R-type funct at bits 26-31, MSA df at bits 22-25). The statistical-fixedness measurement is global across all clusters of a size, so a position that's opcode for one primary group but operand for all others won't cross the threshold.

Of MIPS's 14 multi-mnemonic bootstrap clusters (`bz.b/h/w/d/v`, `st.b/h/w/d`, `add.s/d`, `madd.s/d/ps`, etc.), Approach 2 catches none at the default threshold. Lowering the threshold to 0.6 catches 11 of 14 but explodes the cluster count to 3747.

A hierarchical-opcode extension to Approach 2 — grouping clusters by primary opcode and computing per-group statistical regions — would address this. Not currently implemented; see the script `scripts/predict_splits.py` for offline exploration.

## Used By

- **`agents/bootstrap.py`** invokes `subsplit_clusters` after `discover_length_encoding`, before the cluster set is handed to the rest of the pipeline.
- **`scripts/predict_splits.py`** is an offline harness for parameter exploration and evaluation against pipeline ground truth.
