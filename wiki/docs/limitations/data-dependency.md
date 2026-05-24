# Data Dependency

The pipeline is an **observation-bound learner**. Every constructor in the output spec corresponds to a cluster built from real instruction instances in the input binary. The pipeline cannot invent, interpolate, or infer instructions it has never seen. Consequently, the recovered SLEIGH spec is only as complete as the encoding coverage of the training binary.

## The theoretical best case

A maximally informative corpus would contain at least one instance of every valid encoding in the target ISA: every opcode, every valid operand combination per opcode, every addressing mode, every condition code. Under that corpus, every instruction the architecture defines appears in some cluster, and the pipeline has the chance to characterise each one.

In practice, such a corpus is not naturally occurring. It has to be either:

- **Synthesised** — hand-written assembly that exercises every opcode, or a test-bench generator that enumerates instruction encodings.
- **Aggregated** — a union of many binaries compiled with different tools, flags, and workloads, such that the combined code covers more of the encoding space than any single one.

Real-world firmware sits somewhere below both of these: a single binary produced by a single compiler with a single set of flags, targeting one application. Whatever code sequences that specific compiler never emits are invisible to the pipeline.

## What reduces coverage, in practice

Several independent factors narrow the encoding space a real binary exercises:

| Factor | Effect on encoding coverage |
|--------|----------------------------|
| **Compiler family** | GCC, Clang, and proprietary vendor compilers emit different idioms for the same source-level operation. GCC's `-O2` loop lowering differs from Clang's. |
| **Optimisation level** | `-O0` uses verbose canonical sequences; `-O2` / `-Os` substitute macro-ops (e.g. `madd`, conditional moves, compound addressing). Fewer optimisations = fewer instruction variants. |
| **ABI / link mode** | `cpic` / `-fPIC` forces calls through `jalr` (GOT indirection); non-PIC static code can use PC-relative branch-and-link. See §Example below. |
| **Language features exercised** | A C-only workload with no floating point produces no FP instructions; a workload with no 64-bit arithmetic produces no paired-register ops. |
| **Sample count per cluster** | Even when an opcode *is* exercised, each operand field needs enough variability to reveal its width and encoding. A field seen with only two distinct values looks like a 1-bit field. |
| **Calling convention in the workload** | Functions that never take 5+ arguments may never spill to the stack in the observed way; registers used only as return values may never appear as reads. |

All of these compose. A `-O2`-compiled `cpic` busybox built with GCC exercises a *specific* slice of MIPS, not all of it.

## Symptoms

Data gaps manifest in predictable ways:

- **Missing constructor.** The most visible: an instruction exists in the ISA but the spec has no line for it. Disassembly fails at every occurrence in new code.
- **Over-narrow pattern.** The instruction *is* present in the spec, but its mask was inferred from samples that all shared some bit value the pipeline locked as opcode. Other encodings of the same instruction fail to match. (Mechanism handled for interior bits by `Greedy Opcode–IMM Boundary Refinement` in future-work, but only for *observed* clusters.)
- **Mismatched operand encoding.** A field seen with values `{0, 4, 8}` looks like a 4-byte-scaled offset; the real encoding is byte-scaled. New code with value `1` decodes as `4`.
- **Missing register in value mapping.** A register exists in the ISA but was never used as an operand in the training corpus. It never enters the `attach variables` list and new code referencing it disassembles as a placeholder.

None of these are detectable from inside the pipeline: from the pipeline's perspective, clusters are consistent and the spec compiles. The gaps only surface when the spec is applied to code outside the training distribution.

## Concrete example: `bgezal` in the MIPS run

The MIPS pipeline was trained on a single busybox binary. Its ELF header reports `cpic, o32, mips32r2`: compiled with call-PIC, meaning every function call routes through `jalr $t9` with the target loaded from the GOT via `$gp`.

Under that ABI, the compiler **never emits** `bal` (the PC-relative branch-and-link pseudo-op, encoded as `bgezal $zero, offset`). Consequently:

- The pipeline's MIPS `REGIMM` bucket (`op=0x01`, dispatched by the `rt` field) produced only two clusters: `bltz` (rt=0x00, 157 samples) and `bgez` (rt=0x01, 88 samples). `bgezal` (rt=0x11) and `bltzal` (rt=0x10) have zero samples.
- Zero samples means zero clusters. Zero clusters means zero constructors in the spec.
- When the recovered spec is applied to a binary that *does* use `bal` (e.g. `-O1 -nostdlib` single-TU code where the compiler chose short-range PC-relative calls), every `bal` instruction fails to decode. Basic-block recovery collapses at the first `bal` site in every function that uses one.

This is neither a bug in the clustering algorithm nor a failure of the LLM. The pipeline did what it was asked: learn from the instructions present. The missing instruction was an artefact of a single ABI choice in a single binary.

Full analysis: [`integration_tests/mips/correctness_test/REPORT.md`](https://github.com/faradaysec/isa-recovery/blob/main/integration_tests/mips/correctness_test/REPORT.md).

## Mitigations (open work)

Nothing in the current pipeline closes this gap. Directions that would:

- **Multi-binary corpus.** Feed the pipeline several binaries from different build configurations (GCC and Clang, multiple optimisation levels, PIC and non-PIC) and merge their evidence. Requires the knowledge base to reconcile the same cluster observed across inputs — a sound union is straightforward when clusters agree, adversarial when they disagree.
- **Synthetic seed instructions.** If a specification document is available (a processor manual, an ISA cheatsheet), generate a one-shot assembly file that emits one instance of each documented encoding and include it in the corpus. Decouples coverage from what any single compiler happens to emit.
- **Documented coverage report.** Emit a per-opcode coverage summary as a pipeline output: mnemonics seen, sample counts per cluster, suspicious-looking narrow value mappings. Lets the analyst decide whether the corpus is too thin *before* running the recovered spec on unknown code.

The weakness itself cannot be *removed* — a statistical learner cannot be made to learn from absent data. What is achievable is making the scope of coverage legible, so a user knows which parts of the recovered spec are reliable and which are untested.

## Scope note

This weak point is specifically about the *input binary* as a limiting factor. It is distinct from:

- **LLM capability gaps** — the 6 `unimpl` constructors in MIPS (`madd`, `teq`, `tge`, `movn`, `movz`, one MIPS16 cluster) are cases where samples *were* observed but the LLM could not produce compiling p-code. More data would not help.
- **Emitter placeholders** — the cspec and pspec emit structurally-incomplete documents (see `BUG_CSPEC_MISSING_STACKPOINTER.md`). Independent of input.
- **Annotation gaps** — `jr ra` emits `goto [ra]` rather than an annotated return edge. A spec-output shape issue, not an input issue.

Data dependency is the foundational weak point; the others stack on top of it.
