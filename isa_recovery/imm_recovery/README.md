# Immediate-Encoding Recovery — Proof of Concept

A self-contained Python PoC that fits the unifying equation from
`docs/framework.md` against clusters of paired
`(instruction_bytes, decoded_immediate)` samples.

## What this is

Given a *cluster* — a group of instructions with the same size and the
same fixed-bit opcode pattern, plus the ground-truth decoded immediate
for each — recover the encoding function

    imm = f( E . i  XOR  k )  +  c  +  r * pc_next

as defined in the framework doc. Output is the primary recovered
equation, plus a ranked list of partial solutions for clusters that
host multiple encoding variants.

## What this is NOT

- Not a clusterer. Clustering (grouping instructions by mnemonic /
  size / opcode mask) is upstream; this PoC takes clusters as input.
- Not a length discriminator. Instruction size is a precondition.
- Not a register-field identifier. Register-encoding bits are passed
  in as `reg_field_masks` and excluded from the imm search space.
- Integrated into the `isa_recovery` project as a subpackage. The
  module is self-contained — its own tests, no circular imports back
  into the rest of the project.

## Layout

    isa_recovery/imm_recovery/
      README.md               # this file
      __init__.py             # public API re-exports
      types.py                # Sample, Cluster, Solution, RecoveryResult
      gf2.py                  # GF(2) bit-vector utilities & solver primitives
      f_library.py            # post-processor registry (identity, MantissaShift_K)
      priors.py               # ordered candidate generation for the per-bit search
      solver.py               # main `recover(cluster, stage=N)` entry point
      sleigh_gen.py           # Solution → SleighFragment translator
      tests/
        conftest.py           # shared assertions
        fixtures/synthetic.py # synthetic cluster generators
        test_stage{1..5}_*.py # stage-by-stage tests
        test_sleigh_gen.py
        test_pipeline_vocabulary.py
      docs/                   # design, stages, usage, sleigh_generation
      examples/demo.py        # end-to-end demo on synthetic clusters
      integration/run_pipeline_clusters.py  # runner for pipeline-exported clusters

## Running

The module depends only on the Python standard library plus `pytest`
for tests. The surrounding `isa_recovery` venv already has `pytest`.

    # Run the test suite (from repo root)
    PYTHONPATH=isa_recovery python -m pytest isa_recovery/imm_recovery/tests/ -v

    # Run the demo
    PYTHONPATH=isa_recovery python -m imm_recovery.examples.demo

## Stages

The solver is incremental. Each stage adds capability without modifying
earlier stages' fitting logic. Pass `stage=N` to `recover()`.

| Stage | Adds | Pi32v2 coverage |
| ----- | ---- | ---------------- |
| 1 | linear: identity, sign-ext, scaling, XOR mask, forced-MSB, multi-piece, replication | ~50% of groups |
| 2 | integer bias `c` | +10% |
| 3 | PC-relative (length-aware `pc_next`) | +10% |
| 4 | non-identity `f` (`MantissaShift_K` for pi32v2 packedimm12 D/E/F) | +10% |
| 5 | selector discovery (auto-partition mixed-encoding clusters) | +5% |

Default is `stage=4`. Stage 5 is opt-in because the selector hypothesis
adds complexity without changing the primary solution.

## Design choices (recap)

- **BitSource as bitmask int** (per Q1). Each row of `E` is a single
  Python int. Bit `b` set ⇒ instruction bit `b` participates in this
  output bit's XOR.
- **f-library as named registry** (per Q2). `f_library.py` exports
  `register(FFunction)`. Solutions reference functions by string name.
- **Output is composite-ranked**, not pure-coverage-ranked. The
  scoring is `coverage_ratio - 0.001*DL - 0.01*[f != identity]`. This
  prefers parsimonious solutions when two fit equally well.

## See also

### Inside this PoC

- `docs/framework.md` — the unifying-equation idea this PoC
  implements (the design that motivated the PoC)
- `docs/algorithm.md` — end-to-end walkthrough of how `recover()`
  actually works (the place to start if you're reading the code)
- `docs/design.md` — type schemas and decisions
- `docs/stages.md` — what each stage adds (capability progression)
- `docs/usage.md` — calling the API from your own code
- `docs/sleigh_generation.md` — translation of `Solution` into a
  SLEIGH constructor fragment (`solution_to_sleigh()`), compatible
  with `isa_recovery/isatools/sleigh.py`
- `docs/multivariant_future.md` — future-work memo for the
  multi-variant / set-cover successor design that would handle
  clusters with multiple encoding variants natively

### External

- `/Users/tantrum/Research/yooz/tmp/pi32v2-analysis/PI32V2_IMMEDIATES_RESUME.md`
  — the pi32v2 spec the framework is calibrated against
