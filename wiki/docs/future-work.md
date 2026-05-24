# Future Work

Three directions beyond the current pipeline scope. All run *after* the core pipeline completes: they consume the recovered instruction set as input, so they cannot run any earlier.

## Register Role Identification

The pipeline recovers register *names* and *banks* but not their *roles*. Ghidra's decompiler needs specific role annotations to produce readable output — without them, correctly-recovered p-code still decompiles to polluted, unreadable C (observed in `integration_tests/mips/correctness_test/REPORT.md`: `in_zero` in every expression, `jr ra` rendered as `UNRECOVERED_JUMPTABLE`, no frame analysis).

The roles to recover and where each one surfaces in the emitted spec:

| Role | Example | Consumer | Symptom if missing |
|------|---------|----------|--------------------|
| Constant-zero | MIPS `zero`, RISC-V `x0` | SLEIGH p-code | `in_zero` terms in every expression that reads the register |
| Stack pointer | MIPS `sp`, x86 `rsp` | cspec `<stackpointer>` | NullPointerException in decompiler; no frame layout |
| Link register | MIPS `ra`, AArch64 `lr` | p-code return annotation | `jr ra` becomes `UNRECOVERED_JUMPTABLE` instead of `return` |
| Global/PIC pointer | MIPS `gp` | cspec register_data / reserved | Appears as spurious argument register |
| Program counter | universal | pspec `<programcounter>` | Already handled |

Each role has a distinct, checkable signal in the recovered corpus:

- **Constant-zero** — register is read as operand across many clusters but is never a write target, or writes to it have no observable effect on any read downstream.
- **Stack pointer** — same register appears as base in 90%+ of `sw r, off(rX) / lw r, off(rX)` pairs that sandwich a function body, and is adjusted by a large constant at prologue / epilogue (`addiu sp,sp,-N`).
- **Link register** — register is the target of the indirect jump that ends a function, and is written early (prologue store) then re-read late (epilogue load).
- **Global pointer** — register is constructed from a fixed address via `lui+addiu` at function entry and used as base for a large fraction of in-function memory accesses.

These signals come from the same call-graph / prologue-epilogue analysis that Calling Convention Inference needs, so the two should share infrastructure. Role identification runs first — without knowing `zero` is constant, "read before write" produces false positives; without knowing `sp` and `ra`, frame-layout and return-edge analysis can't even start.

Bug refs: `BUG_CSPEC_MISSING_STACKPOINTER.md` covers the placeholder-cspec side of this. That bug is a surface-level emitter fix (emit `<stackpointer>` when KB has an `sp` role); the full inference described here is what *populates* that role in the first place.

## Calling Convention Inference

The pipeline recovers instruction encodings and a register file, but stops short of inferring **calling conventions** — which registers carry arguments, which holds the return value, which are caller- vs callee-saved, how the stack frame is laid out. That information is what makes decompiler output actually useful, rather than merely correct.

This would run as a post-pipeline analysis over the recovered SLEIGH spec applied to the original binary. Once every instruction decodes correctly, a second pass can mine the call graph:

- Registers read before write on function entry → **arguments**
- Registers written before return → **return values**
- Registers saved-and-restored across calls → **callee-saved**
- Stack-pointer adjustments around calls → **frame layout**

The output would extend the knowledge base with a calling-convention record and feed back into the SLEIGH spec, producing Ghidra-ready function signatures rather than raw register-level decompilation.

## Greedy Opcode–IMM Boundary Refinement

The bit interpreter sometimes classifies a bit as part of the opcode when it is actually an immediate-field bit that simply happened to be zero (or one) across every observed sample. The strict opcode mask is a lossless summary of *observed* variability — it cannot distinguish "architecturally fixed" from "incidentally fixed in this binary." Per-cluster evidence produced the ambiguity, so per-cluster evidence cannot resolve it.

A post-pipeline pass can resolve it using a different signal: **cross-cluster opcode uniqueness.** Once the full instruction set is known, any candidate shrinkage of an opcode can be accepted or rejected based on whether the reduced opcode still decodes unambiguously against the others.

The pass runs in two phases, applied **in this order**. Interior fixed-bit runs must be handled first: absorbing an interior run can widen the variable region that edge extension then walks outward from, so the two phases are not commutative.

### Phase 1 — Interior fixed bits

A mask like `10101xxxx00xxxx` has two fixed bits (`00`) sandwiched between variable regions. A fixed-bit run bordered by varying bits on *both* sides is a strong "incidentally fixed" suspect — architectures rarely interleave an opcode fragment inside a field, while unexercised portions of an immediate commonly look fixed in a limited corpus.

For each such interior fixed-bit run:

1. Tentatively relabel the run as variable.
2. Check whether the shortened opcode collides with any other cluster's opcode.
3. No collision → absorb the run into the surrounding variable region.
4. Collision → leave it as opcode.

### Phase 2 — Edge extension

Sort clusters by opcode length, longest first. For each cluster with an IMM field adjacent to the opcode, walk outward from the IMM edge one bit at a time:

1. If the adjacent opcode bit is fixed (all 0s or all 1s),
2. tentatively move it into the IMM field,
3. check whether the shortened opcode collides with any other cluster's opcode,
4. no collision → commit the extension, advance one more bit;
5. collision → stop.

The stopping condition in both phases is principled: the opcode cannot shrink past the point where it would alias another instruction. The oracle is the full opcode table, which only exists once the whole pipeline has finished — hence post-pipeline.

Deterministic, token-free, and falsifiable: every change is justified by a concrete non-collision check against the recovered instruction set.

## Fixes

Known defects surfaced during integration runs that were out of scope for the run itself but are worth addressing before the next ISA is onboarded.

### Register-bank partition via co-occurrence graph — **Done**

Implemented as a pre-SLEIGH pass in `isa_recovery/isatools/bank_partition.py`, with three edits to `sleigh.py` (`analyze_fields`, `build_attaches`, `_build_field_map`), one edit each to `SleighField` and `_generate_spec`, a `bank` field on `FieldMapping`, and a one-line call in `sleigh_generator.py` between `load_kb_from_knowledge` and `generate_enhanced_skeleton`. MIPS-busybox skeleton now compiles; LegV8 (single-bank) is byte-identical to pre-patch.

See [**Bank Partition**](isatools/bank-partition.md) for the full algorithm, KB mutations, edge cases, and verification procedure.

The only parts of the original design still open are the three **Possible refinements** below.

### Possible refinements

None of these change partition correctness — they add cosmetic quality, edge-case coverage, or architectural cleanness. All are optional.

**Bank labeling via name-prefix patterns.** After partition, components carry lex-smallest-name labels (`a0`, `f0`, `w0` for MIPS). Cosmetic relabeling to `gpr` / `fpu` / `msa` / `cop2` would produce more readable SLEIGH. The `{letter}{digits}` pattern is a useful signal when the disassembler is consistent:

- Component dominated by `f*` → fpu
- `w*` → msa (MIPS) or GPR-32-bit-view (AArch64) — ISA-specific
- `x*` → GPR (RISC-V, AArch64)
- `v*` → vector (NEON, RISC-V V)
- Irregular ABI bag (`zero, at, v0, a0, t0, s0, k0, gp, sp, ra`) or `$`-prefixed names → GPR (MIPS)
- `xmm*` / `ymm*` / `zmm*` → SSE/AVX (x86)

The rules are ISA-specific — the same prefix means different banks in different ISAs. Keep this as an ISA-gated labeler, never as a partitioning primitive. Falls back to `bank_0`, `bank_1`, … when no pattern matches. A wrong label is cosmetic; the partition stays correct either way.

**Cross-component encoding-set merge (bridging pass).** Sparse-sampling edge case: two disjoint GPR components that should really be one bank. Structurally detectable:

- Components A and B have disjoint encoding sets.
- |A ∪ B| ≤ 2^encoding_width (plausibly fits one bank).
- Both components exceed a size floor (e.g. ≥ 3 names each) — singletons are too weak to bridge.
- Optional: a narrow LLM call with structural context (encoding sets + sample mnemonics that touched each component) to confirm.

Not implemented and not observed on the MIPS run — every cross-component pair contradicted at every shared encoding, so zero bridging candidates. Add only if sparse-corpus runs start showing under-connected banks in practice. Without implementation, the over-split policy keeps the two sub-banks as two sub-banks.

**Migrate co-occurrence into the knowledge_manager's ingestion path.** The proper long-term home. Instead of fixing contamination at read-time inside the SLEIGH stage, prevent it at source:

- The KM maintains an incremental union-find over register names.
- On every register observation, the incoming name is unioned with every other name in the same instruction's `value_mapping` set.
- `(slot, name)` deposits check the current occupant of `(component, slot)`; a different component triggers a new `register_file` rather than a write into the default.
- The partition is persisted as KB state (a `bank_partition` trait) so every downstream consumer (SLEIGH generator, future calling-convention inference, debug tooling) reads it directly instead of re-deriving it.

After this migration, `apply_bank_partition` degrades into a no-op read-through — the KB arrives already partitioned and the pre-SLEIGH pass becomes pure validation.


## Token per cluster samples ##
We can see how the amount of samples on the cluster can infere in the token usage of the cluster


## Deterministic Conditional-Encoding Split Detection in BI

When a cluster contains samples whose immediate encoding depends on the value of *another* field — e.g., `c_2b_032` where IMM1 is stored directly when MOD1='b' but as `value/2` when MOD1='h' — neither Phase 1 nor Phase 2 of `_resolve_fields_deterministic` can resolve the IMM cleanly. The current solution (added separately) lets the BI LLM detect this and request a cluster split. That works but pays an LLM call per affected cluster.

A deterministic detector could catch the same cases at zero LLM cost. Sketch:

After Phase 2, if any IMM-like placeholder remains unresolved (or is below the match-rate threshold), run a single **discriminator-hypothesis loop**:

```
weak_imms = [unresolved IMM-like placeholders]
candidates = [resolved fields with value_mapping where 2 ≤ |value_mapping| ≤ 4]

for disc in candidates:
    for each (token_value, encoding) in disc.value_mapping:
        sub_cluster = filter cluster.members where disc bits == encoding
        sub_result = _resolve_fields_deterministic(sub_cluster, text_analysis)
        if any weak_imm still unresolved in sub_result: break
    if all sub-clusters resolved: return split_request_on_field(disc.name)
```

For c_2b_032 this produces `split_request={"field": "MOD1"}` without invoking the LLM at all — :b sub-cluster resolves IMM1 as `direct`, :h sub-cluster as `shift_right_1` via Phase 2's existing shift detection.

**Caps that keep search bounded.**

- `2 ≤ |value_mapping| ≤ 4` on candidate discriminators. Real ISAs use small discriminators (byte/half, signed/unsigned, ALU-flags-on/off); register fields with 8+ values would explode the search and almost never act as encoding discriminators.
- Per-cluster cost is a few extra deterministic resolutions (sub-millisecond each).

**Why this isn't done now.**

The LLM-driven version is structurally simpler and the LLM already verbalizes the conditional encoding correctly with no prompting changes needed (see the `c_2b_032` log). The LLM call was going to happen anyway, so making it act on its observation is "free." The deterministic detector saves that LLM call but adds ~150 lines of detection logic.

Worth implementing once the volume of c_2b_032-style clusters across the recovered architectures is large enough that the saved LLM cost outweighs the maintenance cost. As of now, only a handful of clusters per architecture trigger this path.

**Composes cleanly with the LLM path.** Run deterministic first; if it finds a split, use it (free). If it doesn't, BI proceeds to the LLM, which may still find a split via a more complex pattern. The two are complementary: deterministic handles the common case cheaply, LLM handles the long tail.


## Expression-Based Field Decoding DSL

The current `FieldMapping` carries `encoding_type: str` from a fixed taxonomy: `direct`, `shift_right_1`, `shift_right_2`, `pc_relative_start`, `pc_relative_next`, plus a handful of compositions. The taxonomy is a leaky abstraction. Every new ISA reveals an encoding the enum can't express: biased immediates (`bits - 32`), partial absolute targets (MIPS J-type `(pc & 0xF0000000) | (bits * 4)`), rotated ARM immediates, sign-magnitude with format selectors. The current escape valve is `notes` — a free-text field where the LLM correctly describes the encoding in prose that no downstream consumer reads.

Observed cases of this:

- **c_4b_010** (`if (r1 != imm) goto target`): IMM1 is multi-piece `[0:6] + [25:27]` as signed two's complement. BI LLM described it correctly in `notes`; never landed in `fields`. Silent bug, cluster marked DONE.
- **c_2b_015_b2v1** (`mov` mixed with `moves`): one sub-cluster needs `(bits[10:12] << 5) | bits[3:7]`, the other needs `bits[3:7] - 32`. Neither expressible in the current enum. BI emitted a wrong contiguous mapping and dumped the real formula in `notes`. Three supervisor correction loops, no convergence.

Replace `encoding_type` with `decode_expr: str` carrying a small expression language:

```
expr     := primary ( binop expr )?
primary  := literal | name | "(" expr ")" | unop primary | call
name     := "bits" | "pc" | "size" | "p0" | "p1" | ...
binop    := "+" | "-" | "*" | "/" | "%" | "<<" | ">>" | "&" | "|" | "^"
unop     := "-" | "~"
call     := "sext" "(" expr "," literal ")"
literal  := decimal | "0x" hex
```

Built-in operands: `bits` (the integer extracted at `pos_start..pos_end`), `pc` (instruction address), `size` (instruction byte size), `p0..pN` (the integers extracted at each entry of `pieces`, in declared order).

Examples by current enum value:

| current | as expression |
|---|---|
| `direct` | `bits` |
| `shift_right_1` | `bits * 2` |
| `shift_right_2` | `bits * 4` |
| `pc_relative_start` | `pc + bits` |
| `pc_relative_next` | `pc + size + bits` |

Examples no current enum can express:

| ISA pattern | as expression |
|---|---|
| Biased 5-bit (the moves case) | `bits - 32` |
| Multi-piece concat | `(p1 << 7) \| p0` |
| Signed N-bit | `sext(bits, 10)` |
| MIPS J-type | `(pc & 0xF0000000) \| (bits * 4)` |
| ARM rotated imm | `ror(bits & 0xFF, ((bits >> 8) & 0xF) * 2)` |

**What this subsumes.**

- The `pieces` field already exists in `FieldMapping` (added during the multi-piece work) but isn't documented in the BI prompt output schema. Expressions reference pieces by `p0, p1, ...` names, so adding `decode_expr` lets the BI LLM finally emit non-contiguous fields structurally rather than via `notes` (fixes the c_4b_010 silent-bug class).
- "Constant offset" transforms (the moves case) become one expression among many. No new enum value needed.
- SLEIGH generation simplifies: `reloc = <decode_expr>` is a direct one-to-one translation. The current generator's special-casing of `relative_to`, `scale`, and `signed` flags collapses to expression emission.

**The caveat — the deterministic scanner stays enum-based.**

The deterministic scanner enumerates a finite transform set against samples; you can't enumerate "all expressions in a grammar." So the scanner gets a **parameterized expression library** (a fixed list of patterns with parameters: `bits`, `bits * S` for S∈{2,4,8}, `bits + C` for C∈{-32,-16,...,32}, `pc + bits * S`, `(p1 << W) | p0` with W derived from p0's width, etc.). The scanner emits a concrete `decode_expr` string when one of these patterns matches. The LLM is the escape valve for anything outside the library.

This means the change has three discrete parts:

1. **Grammar + parser + evaluator** (~120 lines). Use `ast` with a whitelist of node types, or hand-roll. The evaluator takes `{bits, pc, size, p0, ..., pN}` and returns int.
2. **Schema migration.** Add `decode_expr: str | None` to `FieldMapping`. Keep `encoding_type` for back-compat; derive it from `decode_expr` when the expression normalizes to a known enum form.
3. **Consumer migration.** Update SLEIGH generation (`sleigh.py::generate_branch_subtables` and field emission) to consume `decode_expr` directly. Update verification (the `match_rate` re-measure if Fix C lands) to evaluate `decode_expr` against samples.

**Why this isn't done now.**

It's the right structural move but it touches every layer (data model, scanner, prompt, generator, verifier). Doing it well is a focused 1–2 day refactor that should not be bundled with point fixes. The immediate point fixes (auto bit-split pre-pass, sub-range multi-piece scan) ship as small targeted changes against the current schema and unblock the cluster families that triggered this analysis. The DSL is the cleanup pass that obsoletes the "stuff it in notes" pattern once and for all.

**Composes cleanly with the deterministic scanner.** The scanner emits expressions from a finite pattern library; the LLM emits expressions from the full grammar. Both produce the same `decode_expr` string format. Downstream consumers handle them uniformly. Adding a new pattern to the scanner becomes one library entry, not a new enum value plus emitter plus consumer changes.
