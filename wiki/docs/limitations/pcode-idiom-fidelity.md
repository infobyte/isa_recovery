# P-code Idiom Fidelity

A recovered instruction can be **fully correct at the bit-pattern and
semantic level** and still produce unreadable decompiler output. Ghidra's
decompiler pattern-matches specific p-code idioms to recognise
control-transfer shapes — function calls, returns, conditional branches.
If the recovered p-code expresses the *same behaviour* in a different
idiom, the decompiler falls back to a conservative rendering
(indirect-jump-treated-as-call, `UNRECOVERED_JUMPTABLE`,
`halt_baddata()` after unreachable returns) even though the spec is
arithmetically correct.

This weak point is orthogonal to [data dependency](data-dependency.md):
the instruction was observed in the training corpus, clustered, given
p-code — and the p-code compiles. It just describes the control
transfer in a form the decompiler doesn't recognise as that kind of
transfer.

## Mechanism

Ghidra's SLEIGH exposes specialised p-code operators for control flow:

| Operator | Meaning to the decompiler |
|----------|--------------------------|
| `goto [reg]` | Indirect jump. Triggers jumptable recovery. |
| `call [reg]` | Indirect function call. Treated as a call edge in the CFG. |
| `return [reg]` | Function return. Terminates the function body. |
| `goto label;` | Intraprocedural branch. |

The operators are not interchangeable despite overlapping low-level
semantics. `call [reg]` and `goto [reg]` both transfer control to a
register-held target; the decompiler uses the choice to decide whether
to build a call-graph edge (reconstructing caller/callee variable
lifetimes) or a jumptable (attempting address-constant recovery).
Choosing wrong produces correct-behaviour but unreadable output.

The recovery pipeline generates p-code from a narrow prompt per cluster.
The LLM sees the bit pattern, the text mnemonic, and the sample
instructions, and emits SLEIGH p-code that describes the runtime
effect. It does not know which high-level operator best matches the
instruction's *role* for decompiler consumption. Getting the arithmetic
right is enough to pass the compile-verify step, but not enough to
satisfy the decompiler's downstream pattern matching.

## Observed cases

### `jalr` → `goto [t9]` instead of `call [t9]`

From `integration_tests/mips/output/sleigh/mips32-busybox.slaspec`:
```
:jalr is imm0031=0x320f809 {
    ra = inst_next;
    goto [t9];
}
```

This is semantically correct: save the next-instruction address in
`ra`, jump to `t9`. But `goto [t9]` tells the decompiler "this is an
indirect jump that may be a jumptable lookup," not "this is a function
call." Observed symptom at every `jalr` call site in the
`correctness_test` cpic run:

```
/* WARNING: Could not recover jumptable at 0x004001a0. Too many branches */
/* WARNING: Treating indirect jump as call */
(**(code **)(in_t9 + 0x101a8))(...);
```

Stock MIPS's `jalr` uses `call [t9]`:
```
:jalr RSsrc is ... { ra = inst_next; call [RSsrc]; }
```

Same runtime behaviour. Different decompiler consequence.

### `jr ra` → `goto [ra]` instead of `return [ra]`

```
:jr rd2123 is op2631=0x0 & op0020=0x8 & rd2123 {
    goto [rd2123];
}
```

`jr` is used as both "indirect jump" (tail call, computed goto) and
"return from function." In the specific case `jr $ra` — the ABI return
idiom — stock MIPS emits `return [ra]` so the decompiler recognises the
function boundary. The recovered spec emits `goto [ra]` for every `jr`,
including returns. Symptom: every function return is rendered as
`UNRECOVERED_JUMPTABLE` or treated as unreachable, even when the block
cleanly loads `ra` from the saved location and jumps.

## Why compile-verify doesn't catch this

The compile step accepts any p-code the SLEIGH compiler accepts. Both
`goto [reg]` and `call [reg]` are valid p-code; the spec compiles
identically. The signal that something is wrong only appears when the
compiled `.sla` is handed to the *decompiler*, which is downstream of
the verification loop.

A hypothetical decompile-verify step — compile a sample function
through the spec, check that the output doesn't contain
`UNRECOVERED_JUMPTABLE` or `halt_baddata()` at obvious return / call
sites — would catch these. Not currently implemented.

## Mitigations

Three directions, roughly in increasing effort:

- **Idiom-hint catalogue.** Hand-author a small table of `(mnemonic
  role, recommended p-code idiom)` pairs for the common control-transfer
  instructions (`call`, `ret`, `syscall`, `tail-call-jump`,
  `computed-branch`). Feed it to the p-code LLM as explicit guidance
  during generation. Cheap; biased toward known ISAs where we can write
  the catalogue; won't help on genuinely unknown control-transfer ops.
- **Decompile sanity check in the verify loop.** Extend compile-verify
  with a lightweight decompile pass: for each call- or return-like
  cluster, decompile a sample site through the new spec and reject the
  p-code if the output contains specific anti-patterns
  (`UNRECOVERED_JUMPTABLE` at a known-call site, `halt_baddata()` after
  a known-return site). Requires knowing which clusters correspond to
  control transfers — feasible from the text mnemonic and branch
  info already in the KB.
- **Role-first p-code generation.** Upstream of the LLM, classify each
  cluster as `arithmetic / memory / branch / call / return / syscall /
  trap` using deterministic signals (presence of `ra = inst_next`-like
  writes, operand patterns, call-graph context). Gate the p-code
  generation prompt on the classification, so "call" clusters are asked
  to produce `call [...]` and "return" clusters `return [...]`.

## Scope

This weak point is specifically about **p-code idioms for
control-transfer instructions**. It is not:

- The **calling-convention inference** problem (which registers carry
  args/returns) — see `future-work.md`.
- The **register-role identification** problem (`zero` not treated as
  constant, `sp` not marked as stack pointer) — see
  `future-work.md` and `BUG_CSPEC_MISSING_STACKPOINTER.md`.
- The **dataset coverage** problem — see
  [data-dependency.md](data-dependency.md).

All four weak points compound in observed output: a single decompiled
function can simultaneously carry `in_zero` terms (register-role
identification), a `UNRECOVERED_JUMPTABLE` at its call site
(p-code idiom fidelity, this doc), a `void` return type (calling
convention inference), and a `halt_baddata()` inside an unrelated
function (dataset coverage on an unrelated instruction).
