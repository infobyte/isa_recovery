# Bank Partition

`isa_recovery/isatools/bank_partition.py` is a pre-SLEIGH pass that derives register banks structurally from the Knowledge Base before the SLEIGH library consumes it. It is the fix for the MIPS multi-bank contamination originally specified in [Future Work → Register-bank partition](../future-work.md#register-bank-partition-via-co-occurrence-graph-done).

There are **no LLM calls, no name-prefix rules, and no mnemonic hints** in this module. The partition is derived from the hardware invariant that a single operand slot in a single instruction cannot be filled from two banks.

## Problem Restated

Without bank awareness two cascading bugs surface the moment an ISA has more than one register bank:

- **`knowledge_manager`** inserts every register observed at a given encoding-field width into one shared `register_file` keyed on width alone. The MIPS run produced a `default` file with **73 entries for 32 encoding slots** — 32 GPRs, 11 FPRs, 20 MSA names. Slot 8 simultaneously carries `t0`, `f8`, and `w8`.
- **`sleigh_generator`** keys `SleighField` on `(low, high)` and flattens every `value_mapping` at a given bit range with first-write-wins semantics. When FPR and GPR mappings land at the same bits, the generator emits:
  ```
  attach variables [ rd ] [ f0 f1 f2 f3 f4 a1 a2 a3 ... ]
  ```
  referencing names never declared as varnodes. MIPS-busybox failed to compile at `test.slaspec:38 - ERROR f0: is not a varnode symbol`.

Both are symptoms of the same missing concept: a partition of register observations into banks. This module provides it.

## Algorithm

### Co-occurrence graph

For every non-empty `FieldMapping.value_mapping` across every non-rejected instruction, treat the set of names in that dict as a **co-occurrence set**. A single instruction's operand slot is physically wired to one bank — so any two names that co-occur in the same set belong to the same bank.

- **Nodes** — every register name observed in any `value_mapping`.
- **Edges** — undirected clique edges between every pair of names that co-occurred. (The PoC at `scripts/bank_graph_poc.py` also tracks edge weights for analysis; the production pass only needs connectivity.)
- **Components** — connected components of the graph. Each component is a candidate bank.

The pass runs a standard union-find (path compression + union by rank) over the sets, producing `name → component-label` where the label is the lexicographically smallest name in the component. Lex-smallest is stable, deterministic, and survives re-runs with a subset of instructions.

### Why this is correct

Hardware guarantees that a single operand position in a single instruction is physically connected to one bank. The `value_mapping` built by the text interpreter records which register names the disassembler emitted at that position — so every name in one `value_mapping` dict is, by construction, from one bank. Union-find transitively closes that relation across the whole instruction set.

The only way this partition is wrong is a *disassembler* that prints the same encoding under multiple names across different instruction contexts (e.g. `zero`@0 in a GPR instruction and `$0`@0 in a numeric instruction). In that case the names end up in different components — **over-splitting**, which is safe: each sub-bank becomes its own `define register` block with no cross-contamination. See [Over-splitting policy](#over-splitting-policy) below.

### Validation on MIPS

`scripts/bank_graph_poc.py` was run against `integration_tests/mips/output/checkpoint.json` before the pass was productionized. Results:

| Component | Size | Encodings | Top names |
|---|---|---|---|
| `a0` (GPR) | 32 | 0..31 complete | `zero at v0 v1 a0 a1 a2 a3 t0 t1 ...` |
| `f0` (FPR) | 32 | 0..31 complete | `f0 f1 f2 f3 ... f30 f31` |
| `w0` (MSA) | 20 | sparse (w0..w5, w8..w9, w12..w15, w18..w22, w24, w29, w31) | `w0 w1 w2 ...` |

Edge-weight distribution is strongly bimodal — within-bank weights cluster at 32–115, zero cross-component edges. Every cross-component encoding overlap is a contradiction (same encoding, different names), so no bridging candidates exist. Zero merges required, zero heuristics applied.

## Public Surface

```python
from isatools.bank_partition import apply_bank_partition

kb = load_kb_from_knowledge(raw_kb)
kb = apply_bank_partition(kb)            # single call; idempotent
spec_text, constructors, meta = generate_enhanced_skeleton(kb)
```

`apply_bank_partition(kb: dict) -> dict` mutates and returns the KB in place. It is safe to call on any KB — ISAs with no observed `value_mapping`s, or single-bank ISAs, collapse to a no-op that preserves byte-identical SLEIGH output.

## KB Mutations

| Key | Before | After |
|---|---|---|
| `kb["register_file"]` | `RegisterFile` (contaminated on multi-bank ISAs) | `RegisterFile` of the **primary** bank |
| `kb["register_files"]` | — | `dict[label, RegisterFile]`, one entry per bank |
| `kb["register_file_primary"]` | — | label of the primary bank |
| `fm.bank` for each `FieldMapping` | — | bank label (str), or `None` for pure IMMs / opcode fields / single-bank ISAs |
| `r.file` for each `RegisterEntry` | `"default"` | bank label (or `"default"` for single-bank) |

The primary bank is the component with the most RegisterEntry members; ties break lex-smallest. For MIPS it is the GPR component (label `a0`, 32 members).

### Why `FieldMapping.bank` is persisted

The SLEIGH library needs to key on `(low, high, bank)` rather than `(low, high)`, because the same bit range can belong to multiple banks at once (MIPS `rd` at bits 11..15 for both GPR and FPR). Threading the bank label through `FieldMapping` is the minimum-invasive way to make every downstream consumer bank-aware without passing an extra parameter through every call site. The attribute is declared as a proper dataclass field (`bank: str | None = None`) in `agents/models.py`, so it round-trips through `asdict`.

## Encoding Width Derivation

The KM-computed `register_file.encoding_width` is **not trusted** — on a contaminated KB it reflects whatever the `default` file's last write happened to be (e.g. `encoding_width=2` on MIPS, which would produce a 4-slot register block instead of 32).

`_build_bank_register_file` derives encoding_width from the data:

```python
enc_width_from_max    = max_enc.bit_length()                 # 31 → 5
enc_width_from_fields = max(width for fm.bank == this_bank)  # observed FM width
encoding_width        = max(enc_width_from_max,
                            enc_width_from_fields,
                            1)
```

The `enc_width_from_fields` signal covers the case where a bank's highest observed encoding is low (e.g. only `w0..w5` seen) but the field itself is 5 bits wide — the register block should still be 32 slots so unused encodings are represented.

## Synthetic Padding and Name Collisions

Each bank's `define register` block is padded to `2**encoding_width` entries; unused slots get synthetic placeholder names. A single bank uses `_r{i}`, matching the pre-partition behavior. When there are two or more banks, every bank's padding is prefixed with the bank label:

```
define register offset=0x00  size=4 [zero at v0 v1 ... sp s8 ra];        # primary: `_r{i}` pad
define register offset=0x80  size=4 [f0 f1 f2 ... f30 f31];
define register offset=0x100 size=4 [w0 w1 ... _w0_r6 _w0_r7 w8 w9 ...]; # `_w0_r{i}` pad
```

Without the prefix, two banks each declaring a `_r6` varnode would collide — SLEIGH rejects duplicate varnode declarations. The prefix is only applied when `len(register_files) > 1`, so single-bank ISAs stay byte-identical.

The same prefix is used inside `build_attaches` for the pad fill of `attach variables`. The check that converts pads to the `_` marker in `attach names` was rewritten to track pad positions directly rather than relying on the `_r` string prefix, so bank-prefixed pads are handled consistently.

## Downstream Consumers in `sleigh.py`

Five edits make the SLEIGH library bank-aware. Each is scope-limited: single-bank ISAs take the exact same code path as before.

### `SleighField.bank`

A new optional field on the `SleighField` dataclass, populated from `FieldMapping.bank` during field analysis.

### `analyze_fields_per_word` — key `(low, high, bank, piece_role)`

Field grouping keys on `(low, high, bank, piece_role)` per architectural word. The same bit range in two different banks produces two `SleighField`s; the same range in two different pieces of a cross-word operand likewise.

Name collision handling: if a given `(low, high)` range within a word is shared by two or more banks, non-`None` banks suffix the chosen name with `_{bank_label}`. If the suffixed name still collides, the positional suffix (`{lo}{hi}`) is appended. On the MIPS run (single 4-byte word) this produces:

```
define token instr_w0(32)
    rd_a0   = (11,15)
    rs_f0   = (11,15)
    rd      = (16,20)       # bank=None: FM without value_mapping
    rd_a01620 = (16,20)
    rd_f0   = (16,20)
    ...
```

The naming is deterministic and traceable — `rd_a0` is "the `rd` field in the bank whose lex-smallest name is `a0`".

### `build_attaches` — group by `(width, bank)`

Each `attach variables` is scoped to one bank. The pad prefix is `_{bank}_r` when `bank is not None` else `_r`. First-write-wins is kept *within* a bank (a single bank's value_mappings should agree — if they don't, one observation wins), but the cross-bank flattening that caused `attach variables [ rd ] [ zero at v0 ... f4 a1 a2 ... ]` is gone.

### `_build_field_map` — prefer exact bank match

When mapping a `FieldMapping` to a `SleighField`, the matcher prefers `(low, high, bank)` exact match. If no bank-exact match exists (e.g. the FieldMapping is for an opcode range whose `SleighField` has `bank=None`), it falls back to range-only match.

### `_generate_spec` — multi-bank register block emission

One `define register offset=0x{N}` block per bank, emitted in primary-first / lex-sorted-rest order. Each block's offset is the cumulative sum of previous blocks' `pad_to * reg_size`. Hex widths are 2-padded (`0x00`, `0x80`, `0x100`) to keep single-bank output byte-identical to pre-patch.

PC placement and flag offsets:

- PC sits in the primary bank if it is a concrete `RegisterEntry` whose encoding falls within the bank. Otherwise, a synthetic `define register offset=0x{next} size={reg_size} [pc]` block is appended after all banks.
- Flag register offset: `(primary_pad_to + 2) * reg_size + 0x100` for single-bank (preserving the original formula exactly), or `running_offset + 0x100` for multi-bank.

## Single-Bank Collapse Path

When the co-occurrence graph produces exactly one component, `apply_bank_partition` resets every `fm.bank = None` and every `r.file = "default"`, re-wraps the original `kb["register_file"]` as `{"default": register_file}`, and returns. The SLEIGH library then sees `multi_bank = False` and follows the original code path.

The LegV8 checkpoint generates a 70-line skeleton prefix (header + tokens + attaches + flag macros + branch subtables) that is **byte-identical** to the pre-patch output — verified with `diff` against the stored `integration_tests/legv8/output/sleigh/legv8.slaspec`.

## Over-Splitting Policy

The algorithm is a **lower bound** on bank membership. Three situations can legitimately over-split a real bank:

1. **Sparse sampling** — a bank that was only half-observed splits into the observed half and the unobserved half. The unobserved half never appears in a `value_mapping` so it doesn't produce nodes at all — this degenerates to "some encodings simply missing from the bank", which is handled by the `_r{i}` padding.
2. **Disjoint sub-clusters** — a corpus where cluster A only uses GPR registers 0–15 and cluster B only uses 16–31. The graph has no edge between the two halves, so they split.
3. **Alias divergence** — a disassembler that emits `zero` and `$0` as distinct names at encoding 0, never together.

All three are harmless: each sub-bank gets its own `define register` block, its own `attach variables`, and decompiler output is still correct. Bridging is handled by the optional cross-component merge pass documented in [Future Work → Possible refinements](../future-work.md#possible-refinements).

Over-splitting is strictly safer than any merge heuristic. A merge heuristic that is wrong produces cross-contamination — the very bug this module exists to prevent.

## Edge Cases

**Condition codes and other non-register components.** If a `value_mapping` carries alphabetic symbols like `{eq: 0, ne: 1, ...}`, those names form their own component. But no `RegisterEntry` has matching names, so `by_bank[<label>]` is empty, no `RegisterFile` is built for that bank, and no `define register` block is emitted. The attach still runs through `build_attaches` and produces `attach names [ field ] [ "eq" "ne" ... ]`, which does not require prior varnode declaration. Correct by default.

**Unobserved registers.** `PC`, `SP`, `LR` typically never appear inside any `value_mapping` — they are named directly in instruction mnemonics (e.g. `jr ra`) but not in operand-slot encodings. Such `RegisterEntry`s have no match in `name_to_label`; they are parked on the primary bank (`r.file = primary_label`) so `special_roles` resolution and downstream filters stay consistent.

**FieldMappings with no `value_mapping`.** Pure immediates, pc-relative offsets, and any field whose cluster never observed a register name all have `fm.bank = None`. They share the original single-bank code path inside the SLEIGH library.

**Idempotence.** The pass keys `fm.bank` off `name_to_label` which is a pure function of the KB; repeat calls produce the same labels. `kb["register_files"]` is overwritten, not extended. Safe to call from resume paths.

## Complexity

For a KB with `N` sets of average size `k` and `V` unique names:

- Graph build: `O(N * k²)` — the clique-edge construction dominates.
- Union-find: effectively `O(V * α(V))` over all union operations.
- RegisterFile construction: `O(R)` over `RegisterEntry` count.

On the MIPS checkpoint (~500 sets, ~32 names each, ~84 registers), end-to-end runtime is negligible — the SLEIGH compile step that follows costs orders of magnitude more.

## Verification Script

`scripts/verify_bank_partition.py` regenerates the skeleton from a checkpoint and invokes the SLEIGH compiler, without touching the pipeline. Usage:

```bash
python scripts/verify_bank_partition.py \
    --checkpoint integration_tests/mips/output/checkpoint.json \
    --sleigh-bin /path/to/ghidra/.../sleigh \
    --out /tmp/regen.slaspec
```

Output includes the detected banks, primary, constructor count, and `COMPILE: ok` / `FAILED` verdict with the first 20 compiler error lines on failure.

## Known Limitations

- The KM still writes the contaminated `register_file:default` entry to `checkpoint.json`. The pre-SLEIGH pass overrides it at read time, but on-disk KBs remain unchanged. Migration of the co-occurrence logic into the knowledge manager's ingestion path is the proper long-term home — see [Future Work → Possible refinements](../future-work.md#possible-refinements).
- Bank labels are lex-smallest names (`a0`, `f0`, `w0`), not semantic (`gpr`, `fpr`, `msa`). A cosmetic relabeler using `{letter}{digits}` prefix patterns is listed in Possible refinements but not implemented — a wrong label is harmless.
- Bridging disjoint components that should be one bank is not implemented. Not required for any currently-onboarded ISA.

## See Also

- [SLEIGH Library — `isatools.sleigh`](sleigh.md) — the deterministic spec generator that consumes the partitioned KB.
- [SLEIGH Generator Agent](../agents/sleigh-generator.md) — Phase 1 pipeline host; wires `apply_bank_partition` between KB load and skeleton generation.
- [Future Work](../future-work.md) — remaining refinements (KM-side migration, semantic bank labels, cross-component bridging).
