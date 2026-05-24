# SLEIGH Generator Agent

`agents/sleigh_generator.py` turns the Knowledge Base into a Ghidra-compatible `.slaspec` using a two-phase approach:

1. **Phase 1 — Deterministic skeleton.** A pure-Python function builds a fully-compiling spec in which every constructor ends in `unimpl`. No LLM calls.
2. **Phase 2 — Per-instruction p-code semantics.** For each constructor, an LLM is asked for just the p-code body. The result is spliced into the spec and compiled; failures are retried with the compiler error included, and after retries are exhausted the constructor is kept as `unimpl`.

The agent is **not** a single long LLM session editing a file with tools. Each LLM call sees only one constructor's worth of context and produces only that constructor's semantics.

## Why Two Phases

A single monolithic LLM session tends to:

- Do MSB→LSB bit math wrong, producing invalid tokens or constraints.
- Break the spec while editing, then spend retries fixing structural damage rather than adding semantics.
- Mix up field names across instructions.
- Delete working constructors when stuck.

The two-phase approach removes all of that from the model's responsibility. The structural part (endianness, tokens, attaches, register file, patterns, flag macros, branch subtables) is computed from the KB. The model only writes p-code bodies, one at a time, against a spec that already compiles.

## Pipeline

```
┌────────────────────────────────────────────────────────┐
│ Phase 1 — Deterministic (isatools.sleigh)              │
│                                                        │
│  knowledge  ──► load_kb_from_knowledge                 │
│                       │                                │
│                       ▼                                │
│               apply_bank_partition                     │
│                       │                                │
│                       ▼                                │
│              generate_enhanced_skeleton                │
│                  (spec_text,                           │
│                   [(instr, constructor_line), ...],    │
│                   meta)                                │
│                       │                                │
│                       ▼                                │
│              compile_spec  ──►  skeleton_ok?           │
│                                      │                 │
│                             no ──┐   │ yes             │
│                                  ▼   ▼                 │
│                              FAIL    Phase 2           │
└────────────────────────────────────────────────────────┘
┌────────────────────────────────────────────────────────┐
│ Phase 2 — LLM semantics (per instruction)              │
│                                                        │
│  for (instr, line) in sorted(constructors, by cat):    │
│                                                        │
│      prompt = _build_prompt(instr, line, meta)         │
│                                                        │
│      for attempt in 1..max_retries+1:                  │
│          pcode = LLM(prompt)                           │
│          test  = replace_unimpl(spec, line, pcode)     │
│          ok, err = compile_spec(test)                  │
│          if ok: spec = test; break                     │
│          prompt += "\n\nPrevious attempt:\n"           │
│                    + pcode                             │
│                    + _enrich_errors(err)               │
│                                                        │
│      else:                                             │
│          # keep unimpl                                 │
│          failed += 1                                   │
└────────────────────────────────────────────────────────┘
```

## Phase 1: Deterministic Skeleton

Phase 1 is three calls into the library — KB load, bank partition, then skeleton generation:

```python
from isatools.sleigh import load_kb_from_knowledge, generate_enhanced_skeleton
from isatools.bank_partition import apply_bank_partition

kb = load_kb_from_knowledge(raw_kb)
kb = apply_bank_partition(kb)                  # pre-SLEIGH pass
spec_text, constructors, meta = generate_enhanced_skeleton(kb)
```

`apply_bank_partition` is a deterministic, LLM-free pass that derives register banks from the co-occurrence structure of `FieldMapping.value_mapping` dicts and rewrites `kb` so every downstream consumer is bank-aware. Single-bank ISAs collapse to a no-op that preserves byte-identical SLEIGH output; multi-bank ISAs (MIPS with GPR/FPU/MSA, x86 with GPR/XMM/YMM, …) get one `define register` / `attach variables` per bank, fixing the pre-partition contamination that left the MIPS-busybox skeleton uncompilable. See [Bank Partition](../isatools/bank-partition.md) for the full algorithm, KB mutations, and edge-case handling.

The returned `spec_text` is a complete `.slaspec` with:

- endianness, alignment, address spaces, register file, flag register
- token and field definitions (MSB→LSB conversion done deterministically)
- `attach variables` / `attach names` / `attach values` statements
- **flag macros** (`resultflags`, `addflags`, `subflags`) if a flag model exists
- **branch subtables** (`Rel_*`) for PC-relative branch targets
- one constructor per `InstructionEntry` of the form:
  ```
  :mnem rd, rs, rt  is op8=0xb3 & rd & rs & rt unimpl  # instruction:c_4b_012 | alu: adds
  ```

Before Phase 2 begins, the skeleton is compiled with `compile_spec`. If it fails, the agent stops immediately and reports `skeleton_ok=False` — Phase 2 is never attempted, because filling p-code into a broken spec is pointless. See [SLEIGH Library — `isatools.sleigh`](../isatools/sleigh.md) for the deterministic layer internals.

The `meta` dict carries everything Phase 2 needs to build prompts:

| Key | Type | Purpose |
|---|---|---|
| `addr_size` | int | Address space size in bytes |
| `reg_size` | int | Register/default data size in bytes |
| `flag_names` | list[str] | Flags present in the flag model |
| `lr_name` | str \| None | Link register name (for call/return semantics) |
| `pc_name` | str | Program counter register name |
| `special_roles` | dict | `{role_name: register_id}` from register file |
| `subtable_map` | dict | `{instr_id: {sleigh_field_name: subtable_name}}` |
| `all_fields_by_word` | dict | `{word_offset: [SleighField, ...]}` — one entry per architectural word |
| `word_size_bits` | int | Architectural word size in bits (from `trait:length_encoding` or weighted-GCD fallback) |

## Phase 2: Per-Instruction LLM

Phase 2 iterates the constructor list returned by Phase 1. For each instruction, a single-turn LLM call is made and its output is spliced into the spec.

### Constructor Ordering

Constructors are processed in a fixed category order so that simpler semantics come first (and so partial runs produce a consistent slice of the ISA):

```python
_CATEGORY_ORDER = {
    "nop": 0, "move": 1, "alu": 2, "load": 5, "store": 6,
    "compare": 7, "branch": 8, "call": 9, "return": 10, "system": 11,
}
```

Two refinements on top of the category:

- `alu` + `affects_flags=True` is promoted to priority 4 (between plain `alu` and `load`), so ALU-with-flags is handled after its flag-free cousins.
- `branch` instructions whose `semantic` hint contains `"if"` are demoted to 8.5, so unconditional branches go first.

Within a bucket, the tie-break is the mnemonic.

### Prompt Assembly

The system prompt (`_SYSTEM_PROMPT`) is a compact SLEIGH p-code reference: arithmetic and bitwise operators, `*[ram]:SIZE`, `local`, `sext`/`zext`, `carry`/`scarry`/`sborrow`, branch forms, `inst_start`/`inst_next`, and eight critical rules (exact field names, `Rel_*` for branch targets, `goto [reg]` for register-indirect, flag macros, zext/sext on small loads, truncation on small stores, no fall-through gotos, p-code only).

The user prompt is built by `_build_prompt(instr, constructor_line, meta)`:

```
Constructor: :adds rd, rs, rt is op8=0xb3 & rd & rs & rt
Mnemonic: adds
Category: alu
Semantic hint: rd = rs + rt (affects flags)
Affects flags: yes
  rd: register, 4 bits
  rs: register, 4 bits
  rt: register, 4 bits
Register size: 4 bytes
Flag registers: N Z C V
Available macros: resultflags(result), addflags(a,b), subflags(a,b)
Link register: lr

Reference examples:
# adds:
local result:4 = rs + rt;
addflags(rs, rt);
resultflags(result);
rd = result;

# subs:
local result:4 = rs - rt;
subflags(rs, rt);
resultflags(result);
rd = result;

Return ONLY the p-code statements.
```

Field types are derived from the `FieldMapping`: `register` if `value_mapping` is set, `branch target (subtable)` if the field is in `meta["subtable_map"][instr.id]`, otherwise `immediate` (with `(signed)` appended whenever `encoding_type` is `signed` or ends in `twos_complement` — this covers the plain `twos_complement` tag and every composed PC-relative variant such as `pc_relative_start_shift_2_twos_complement`). `branch_info` adds a `field=...,  relative_to=..., scale=...` line. The category example is looked up in `_EXAMPLES` with `RSIZE` replaced by `meta["reg_size"]`.

### LLM Call

```python
llm = ChatAnthropic(
    model=model_config.name,
    temperature=model_config.temperature,
    max_tokens=500,
)
response = llm.invoke(user_msg, system=_SYSTEM_PROMPT)
pcode = _extract_pcode(response.content)
```

`max_tokens=500` is small on purpose — a p-code body is rarely more than a dozen lines. `_extract_pcode` strips fenced code blocks, comment lines, constructor lines that start with `:`, and bare `{`/`}`.

### Splice and Verify

```python
test_spec = replace_unimpl(spec_text, constructor_line, pcode, comment)
ok, error_output = compile_spec(test_spec, sleigh_bin, work_dir)
```

`replace_unimpl` finds the exact `:...unimpl` line in the current spec, converts it to a braced body, and emits the p-code lines indented inside. Only if the compile succeeds does the agent promote `test_spec` into `spec_text`.

### Retry Loop

On compile failure, the next attempt receives the same prompt plus:

```
Previous attempt:
<the pcode that failed>

SLEIGH compiler error:
<enriched compiler output>

Fix the p-code. Return ONLY the corrected statements.
```

`_enrich_errors` appends hints for known failure patterns in the raw compiler output:

| Pattern in output | Hint appended |
|---|---|
| `!=` | `SLEIGH does NOT support '!=' in constraints. Use '=' only.` |
| `[ ... sext(` / `[ ... zext(` | `sext()/zext() cannot appear inside [ ] constraint brackets.` |
| `Redefining operand` | `An operand name appears more than once in the constructor.` |
| `Impossible` / `table conflict` | `Two constructors match the same bit pattern. Add constraints.` |

The loop runs up to `max_retries + 1 = 4` attempts total. If none compile, the constructor is **left as `unimpl` in the original spec** — the broken p-code is never persisted.

## State

```python
@dataclass
class SleighGenerationState:
    status: str = "running"          # running | success | failed | cancelled
    spec_text: str = ""              # latest compiling spec
    compiles: bool = False           # last compile result (always True on success path)
    compile_errors: list[str] = []
    files_written: dict[str, str] = {}
    tool_calls: int = 0              # compile invocations
    llm_calls: int = 0               # LLM round-trips
    agent_summary: str = ""
    skeleton_ok: bool = False        # Phase 1 result
    filled: int = 0                  # Phase 2 — p-code successfully spliced
    failed: int = 0                  # Phase 2 — left as unimpl
    total: int = 0                   # total constructors from Phase 1
```

`progress_callback(state)` fires after Phase 1 and after every instruction in Phase 2. `cancel_check()` is polled once per instruction and flips status to `cancelled`.

## Output Files

On completion the agent writes to `output_dir`:

| File | Source |
|---|---|
| `{name}.slaspec` | `state.spec_text` |
| `{name}.pspec` | `generate_pspec(kb, name)` |
| `{name}.cspec` | `generate_cspec(kb, name)` |
| `{name}.ldefs` | `generate_ldefs(kb, name)` |
| `generation_report.txt` | status, compile result, fill/fail counts, LLM calls |
| `sleigh_transcript.jsonl` | full event log (see below) |

A checkpoint is also saved via `save_sleigh_checkpoint(state, output_dir)`.

## Transcript

`sleigh_transcript.jsonl` contains one JSON object per event with an ISO-8601 `timestamp`:

| Event | Fields |
|---|---|
| `phase1_start` | `kb_entries` |
| `phase1_done` | `constructors`, `compiles` |
| `phase2_start` | `model` |
| `llm_call` | `instruction`, `mnemonic`, `attempt` |
| `filled` | `instruction`, `mnemonic`, `attempts` |
| `unimpl` | `instruction`, `mnemonic`, `last_error` (first 200 chars) |
| `cancelled` | — |
| `done` | `filled`, `failed`, `total`, `llm_calls` |

The transcript is append-only and captures every LLM round-trip and every retry.

## Entry Point

```python
from agents.sleigh_generator import run_sleigh_generation

spec_text, state = run_sleigh_generation(
    knowledge=knowledge,           # KB dict (typed entries or serialized dicts)
    config=pipeline_config,        # PipelineConfig
    output_dir="output/sleigh",
    progress_callback=on_progress, # called after Phase 1 and each instruction
    cancel_check=should_cancel,    # returns True to abort between instructions
    step_gate=wait_for_approval,   # reserved; not used in per-instruction mode
)
```

`knowledge` may contain either typed KB dataclasses (as the pipeline passes them) or already-serialized dicts — `run_sleigh_generation` normalizes both before calling `load_kb_from_knowledge`.

The SLEIGH compiler binary is located via `config.ghidra.install_path` (or `PATH`). If it is missing the agent fails fast with a `FileNotFoundError`.

## See Also

- [SLEIGH Library](../isatools/sleigh.md) — Phase 1 internals: bit conversion, field analysis, flag macros, branch subtables, conflict resolution, spec emission.
- [SLEIGH Output Reference](../reference/sleigh-output.md) — the actual output format and how to import into Ghidra.
- [ISA DB Screen (TUI)](../tui/guide.md#isa-db--sleigh-generation) — interactive UI for running the generator.
