# SLEIGH Output Reference

The pipeline generates Ghidra-compatible `.slaspec` files from the Knowledge Base using a two-phase process: a deterministic skeleton, followed by LLM-generated p-code semantics per instruction. This page shows the output format and how to import it.

## Output Files

A successful run writes these files to `output_dir`:

| File | Contents |
|---|---|
| `{name}.slaspec` | Main SLEIGH specification |
| `{name}.pspec` | Processor spec XML |
| `{name}.cspec` | Compiler spec XML |
| `{name}.ldefs` | Language definition XML |
| `generation_report.txt` | Status, compile flag, filled/total, LLM calls |
| `sleigh_transcript.jsonl` | One JSON event per Phase 1/Phase 2 step |

The `.sla` binary is produced by Ghidra's own `sleigh` compiler when you import the language (see below).

## Example `.slaspec`

```sleigh
define endian=little;
define alignment=2;

define space ram type=ram_space size=4 default;
define space register type=register_space size=4;

define register offset=0x00 size=4 [r0 r1 r2 r3 r4 r5 r6 r7
                                     r8 r9 r10 r11 r12 sp lr pc];
define register offset=0x144 size=1 [N Z C V];

define token instr_w0(16)
    op8       = (8,15)
    rd        = (4,7)
    rs        = (0,3)
    imm12_p0  = (0,11)
;

define token instr_w1(16)
    op4       = (4,7)
    rd_w1     = (0,3)
;

attach variables [ rd rs rd_w1 ]
    [ r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 sp lr pc ];

# ── Flag Macros ──

macro resultflags(result) {
    Z = (result == 0);
    N = (result s< 0);
}

macro addflags(a, b) {
    C = carry(a, b);
    V = scarry(a, b);
}

macro subflags(a, b) {
    C = (b <= a);
    V = sborrow(a, b);
}

# ── Branch Target Subtables ──

Rel_imm12_p0: reloc is imm12_p0
    [ reloc = inst_start + imm12_p0 * 2; ]
    { export *:4 reloc; }

# ── Instruction Constructors ──

:mov rd, rs  is op8=0xa0 & rd & rs {  # instruction:c_2b_001 | move: mov
    rd = rs;
}

:adds rd_w1, rs, rt  is op8=0xb3 & rs & rt ; op4=0x0 & rd_w1 {  # instruction:c_4b_012 | alu: adds
    local result:4 = rs + rt;
    addflags(rs, rt);
    resultflags(result);
    rd_w1 = result;
}

:b Rel_imm12_p0  is op8=0xca & Rel_imm12_p0 ; op4=0x0 & rd_w1 {  # instruction:c_4b_050 | branch: b
    goto Rel_imm12_p0;
}

:udf  is op8=0xde & op0_7=0x00 unimpl  # instruction:c_2b_099 | system: udf
```

The 2-byte `mov` constructor binds a single token (`instr_w0`); the 4-byte `adds` chains two with `;`, fetching `instr_w0` then `instr_w1`. A logical operand split across both words would add a disassembly action, e.g. `[ imm22 = (imm22_p1 << 16) | imm22_p0; ]`, after the pattern.

Note the last line: `udf` was not successfully synthesized by the LLM, so it was **left as `unimpl`**. The `.slaspec` still compiles — SLEIGH accepts `unimpl` as a valid constructor body meaning "decode only, no semantics".

## Section Breakdown

### 1. Processor Definition

- `endian` — from the `endianness` trait in the KB, default `little`
- `alignment` — the GCD of all instruction sizes (e.g. 2 if the ISA has both 2- and 4-byte instructions; 4 if all are 4-byte)
- `ram` space — main memory, size inferred from `register_file.data_width` or instruction/register widths
- `register` space — register file, same size as `ram`

### 2. Register Definitions

- Main register list padded to `2 ** encoding_width` (or at least 16) slots, with unmapped encodings filled by `_r{i}` placeholders so any instruction using them is rejected.
- PC register appended separately if absent from the main list.
- Flag register: one byte per flag (`N`, `Z`, `C`, `V`, ...) from the KB's `FlagModel`.

### 3. Token Definitions

One token per **architectural word** (the decoder's fundamental fetch unit), named `instr_w0`, `instr_w1`, etc. The word size comes from `trait:length_encoding` (see [Length Encoding](../isatools/length-encoding.md)), with a sample-weighted GCD of observed instruction sizes as a fallback. Fixed-width ISAs have one word per instruction (`instr_w0` only); variable-length ISAs have one token per word the largest instruction occupies, and each constructor consumes exactly the words its size requires.

Field ranges are in SLEIGH's **LSB-first** convention (already converted from the KB's MSB-first storage). Cross-word logical operands appear as multiple SleighFields, one per word, named `<base>_p<idx>` — the constructor's disassembly action recombines them into the logical operand. Fields carry the `signed` keyword when the KB's `encoding_type` ends in `twos_complement` (covers both the plain tag and composed PC-relative variants like `pc_relative_start_shift_2_twos_complement`), or when they originate from a `SIMM*` placeholder.

### 4. Attach Variables

Binds register-typed fields to the register list. Fields with non-register value mappings use `attach values` (integers) or `attach names` (strings like condition codes).

### 5. Flag Macros *(enhanced mode)*

`resultflags`, `addflags`, `subflags` — emitted only when the KB has a flag model. The p-code body of flag-setting ALU instructions calls these macros rather than duplicating flag logic in every constructor.

### 6. Branch Target Subtables *(enhanced mode)*

One `Rel_*` subtable per distinct combination of branch field + relative-to anchor + scale. The subtable computes `inst_start + field * scale` and exports the result as an address. Branch constructors reference the subtable name instead of the raw field.

Register-indirect branches do **not** get subtables — they use `goto [reg];` directly in the p-code.

### 7. Constructors

One constructor per surviving `InstructionEntry` (after conflict resolution removes strict subsets). Each has:

- **Display:** mnemonic plus operand list derived from `text_pattern` placeholder order.
- **Pattern:** for single-word instructions, fixed-bit constraints (`op8=0xb3`) ANDed with bound fields. For multi-word instructions, per-word patterns chained with `;` — one segment per architectural word the instruction consumes. Branch targets are bound via their `Rel_*` subtable name (currently single-word branches only).
- **Disassembly action** *(multi-piece logical operands only):* a `[ <name> = (<name>_p1 << w0) | <name>_p0; ]` block between the pattern and the body, reconstructing operands whose bits straddle word boundaries.
- **Semantic body:** either a `{ ... }` block with p-code statements filled in by the LLM, or `unimpl` if no attempt compiled.
- **Trailing comment:** `# instruction:id | category: mnemonic` — used by the generator to locate the constructor during Phase 2.

### Unimpl vs Filled

The generation report shows the split:

```
Constructors: 87/94 filled, 7 unimpl
```

`unimpl` constructors still **decode** correctly — Ghidra will disassemble them and show the mnemonic and operands — but the decompiler has no p-code to work with, so the instruction becomes an opaque operation in the decompilation.

## Importing into Ghidra

1. Copy the four generated files into a Ghidra processor module:
   ```
   $GHIDRA_HOME/Ghidra/Processors/MyISA/data/languages/
     ├── recovered.slaspec
     ├── recovered.pspec
     ├── recovered.cspec
     └── recovered.ldefs
   ```

2. Compile the SLEIGH spec with Ghidra's `sleigh`:
   ```bash
   $GHIDRA_HOME/support/sleigh Ghidra/Processors/MyISA/data/languages/recovered.slaspec
   ```
   This produces `recovered.sla` next to the `.slaspec`.

3. Restart Ghidra. The new processor appears in the language selection dialog using the id from the `.ldefs` (e.g. `recovered:LE:32:default`).

The `.pspec` declares the program counter; the `.cspec` provides a minimal `__cdecl`-style default prototype using the first eight registers as parameters and the first register as return. Both are intentionally minimal — tune them after initial import if the ISA has a real calling convention.

## Compile Verification

Every spec the pipeline writes has already passed `sleigh` compilation:

- Phase 1 verifies the skeleton compiles before starting Phase 2. If not, the run fails immediately with `skeleton_ok=False` in the state.
- Phase 2 only promotes a new spec when the post-splice compilation succeeds. Failures are retried; permanent failures fall back to `unimpl`.

The invariant: any `.slaspec` written by the pipeline compiles cleanly with the SLEIGH compiler at `config.ghidra.install_path`.

## See Also

- [SLEIGH Library](../isatools/sleigh.md) — how the skeleton, flag macros, and branch subtables are built.
- [SLEIGH Generator Agent](../agents/sleigh-generator.md) — how p-code semantics are synthesized and verified per instruction.
