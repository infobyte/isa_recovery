# SLEIGH Library

`isa_recovery/isatools/sleigh.py` is the deterministic half of SLEIGH generation. It takes a Knowledge Base and produces:

- a `.slaspec` skeleton (all constructors end in `unimpl`)
- the associated `.pspec`, `.cspec`, and `.ldefs`
- metadata that the [SLEIGH Generator Agent](../agents/sleigh-generator.md) uses to drive per-instruction p-code synthesis

There are **no LLM calls in this module**. Every output is a pure function of the KB. The agent layer compiles these outputs and optionally fills in p-code; everything structural (endianness, spaces, tokens, attaches, patterns, flag macros, branch subtables, constructor displays) comes from here.

## Public Surface

```python
# Loading
load_kb(checkpoint_path)                     -> kb
load_kb_from_knowledge(raw_kb)               -> kb

# Generation
generate_skeleton(kb)                        -> spec_text
generate_enhanced_skeleton(kb)               -> (spec_text, constructors, meta)

# Support files
generate_pspec(kb, proc_name)                -> xml
generate_cspec(kb, proc_name)                -> xml
generate_ldefs(kb, proc_name)                -> xml

# Spec manipulation and verification
replace_unimpl(spec, constructor_line, pcode_body, comment="") -> new_spec
compile_spec(spec_text, sleigh_bin, work_dir) -> (ok, output)

# Building blocks (also used by the agent)
build_flag_macros(flag_names)                -> str
build_branch_subtables(instrs, fields, addr) -> (defs, map)
detect_and_resolve_conflicts(constructors)   -> filtered
```

`generate_skeleton` is the minimal mode used by the standalone CLI (`scripts/sleigh_skeleton.py`). `generate_enhanced_skeleton` is what the pipeline agent uses — same spec, plus flag macros, branch subtables, and the metadata needed for p-code synthesis.

## KB Shape

`load_kb_from_knowledge(raw_kb)` returns a dict keyed on the inputs the rest of the module expects:

| Key | Type | Source |
|---|---|---|
| `instructions` | `list[InstructionEntry]` | non-rejected KB entries of category `instruction`, sorted by id |
| `registers` | `list[RegisterEntry]` | non-rejected `register` entries, sorted by encoding |
| `register_file` | `RegisterFile \| None` | `register_file` entry (size, roles, names) |
| `flag_model` | `FlagModel \| None` | `flag_model` entry (flags, producers, consumers) |
| `traits` | `dict` | all `trait` entries keyed by `trait_type` |
| `addressing_modes` | `list[AddressingModeEntry]` | all `addressing_mode` entries |
| `endianness` | `str` | from `traits["endianness"]`, default `"little"` |

`load_kb` is a thin wrapper over `load_kb_from_knowledge` that reads `checkpoint.json` first.

## Bit Position Conversion

The KB stores opcode masks and field positions in **MSB-first** order (position 0 is the most significant bit of the instruction). SLEIGH uses **LSB-first** bit numbering inside tokens.

```python
def _msb_to_lsb(pos_start, pos_end, total_bits):
    sleigh_low  = (total_bits - 1) - pos_end
    sleigh_high = (total_bits - 1) - pos_start
    return sleigh_low, sleigh_high
```

Every field range and constraint range goes through this function exactly once, at analysis time. Downstream code works in LSB-first SLEIGH coordinates only, so the rest of the module — and the LLM prompts — never touch MSB positions.

## Field Analysis (`analyze_fields_per_word`)

The architecturally-correct unit for SLEIGH tokens is the **architectural word** — the size of a single decoder fetch — not the full instruction. Variable-length ISAs decode one word at a time, evaluating discriminator bits before fetching the next word; the SLEIGH spec mirrors that with one token per word and constructor patterns chained by `;`.

`analyze_fields_per_word(instructions, word_offset, word_size_bits)` produces the SleighFields for the token at `word_offset`. The architectural word size comes from `trait:length_encoding` (see [Length Encoding](length-encoding.md)) when present, with a sample-weighted GCD of observed instruction sizes as a fallback (singleton-count sizes — typical parser artifacts — are dropped from the GCD so a single 5-byte parse error in a fixed-4-byte ISA doesn't collapse word_size to 1 byte).

For each instruction whose size reaches this word, the function walks every `FieldMapping` and uses `_flatten_to_per_word_pieces` to determine which word(s) the field's bits live in. That helper handles two cases uniformly:

- **Single-piece FieldMappings** (`pieces is None`): the contiguous `(pos_start, pos_end)` range goes through `_msb_to_word_pieces` directly. This is the common case.
- **Multi-piece FieldMappings** (`pieces=[(s0, e0), (s1, e1), ...]`, set by the bit interpreter's [multi-piece IMM discovery](../agents/bit-interpreter.md#phase-25-multi-piece-imm-discovery) when an operand straddles an opcode-fixed gap): each architectural piece is split per-word individually, and the per-word pieces are concatenated in `pieces`'s LSB-first order. This preserves the operand-value bit ordering so the constructor's reconstruction action shifts correctly.

1. Any two FieldMappings whose piece in this word lands at the same `(low, high, bank, piece_role)` are merged into one `SleighField`. The first three components are the same as the legacy single-token analyzer; `piece_role = (piece_idx, total_pieces)` is `None` for fields that fit entirely within a single word, and `(idx, total)` for cross-word fields — distinguishing pieces of the same logical operand from coincidentally-coinciding single-piece fields.
2. The field's name is picked from the most frequent placeholder name. Single-piece (in-word) fields use `_pick_field_name`'s positional naming (`rd`, `imm{lo}{hi}`, etc.). Cross-word pieces use `_pick_stable_base` — a position-independent name (`imm1`, `simm1`, etc.) — so all pieces of the same logical operand share a base, then get a `_p<idx>` suffix (`imm1_p0`, `imm1_p1`, ...). Stable bases are critical: the constructor's disassembly action reconstructs the operand by name (`imm1 = (imm1_p1 << 16) | imm1_p0`), and that only works if every piece's base matches.
3. Signedness, value mappings, and synthetic `op{lo}{hi}` opcode fields work as before, but per-word.

When a field name appears in more than one word's token (e.g. a multi-piece `imm1_p0` that lands in word 0 of a 4-byte instruction *and* word 1 of a 6-byte instruction), `_deduplicate_field_names` suffixes each occurrence with `_w<wo>` (e.g. `imm1_p0_w0` / `imm1_p0_w1`) so SLEIGH treats them as distinct. The constructor builder pairs pieces back together via `piece_role` rather than name shape, so the dedup suffix doesn't break reconstruction.

## Register File Emission

`_build_register_list` produces the list of register names for the main `define register` statement:

- Registers are keyed by encoding; collisions pick the higher-confidence entry.
- The list is padded to `2**register_file.encoding_width` (or to at least 16) so that every representable encoding has a slot.
- Unmapped slots are filled with `_r{i}` rather than `_`. This matters: `_` in SLEIGH means "skip this encoding and reject any instruction that uses it", which is the correct behavior for holes in the register file.
- PC register: taken from `register_file.special_roles["pc"]` (strips the `register:` prefix) or from any `RegisterEntry.role == "pc"`; defaulted to `pc` and appended separately if absent from the main list.
- Flag register: emitted as a separate 1-byte-per-flag `define register` line using `flag_model.flags`, placed at a non-colliding offset.

When the KB has been through [`apply_bank_partition`](bank-partition.md) and contains multiple banks, `_generate_spec` emits one `define register offset=0x{N}` block per bank in primary-first / lex-sorted-rest order, with offsets computed as the cumulative sum of prior banks' `pad_to * reg_size`. Synthetic padding names in non-primary banks are prefixed with `_{bank}_r` to avoid varnode name collisions. Single-bank KBs take the exact same code path as pre-partition and produce byte-identical output.

## Attach Statements (`build_attaches`)

Fields with value mappings become `attach` statements, grouped by `(field width, bank)`:

- All numeric mappings → `attach values [ fields... ] [ 0 1 2 ... ];`
- Names that contain digits → `attach variables [ fields... ] [ r0 r1 r2 ... ];` (register attach)
- Purely alphabetic names (condition codes, etc.) → `attach names [ fields... ] [ "eq" "ne" ... ];` (quoted strings)

Unmapped slots in the attach list are emitted as `_r{i}` (for registers) or `_` (for names), preserving the "reject invalid encoding" guarantee. Multi-bank KBs pad with `_{bank}_r{i}` in the `attach variables` list and emit one attach per bank, so cross-bank aliases never share varnode names. See [Bank Partition](bank-partition.md) for how the `bank` attribute on each `SleighField` is populated.

## Constructor Building (`build_constructor`)

Each `InstructionEntry` becomes one SLEIGH constructor. Single-word instructions look like the classic form:

```
:adds rd, rs, rt  is op8=0xb3 & rd & rs & rt unimpl
```

Multi-word instructions chain per-word patterns with `;`, one segment per architectural word the instruction consumes:

```
:add rd, rs, #imm1
    is rd & imm1_p0_w0 ; rs & imm1_p1_w1
    [ imm1 = (imm1_p1_w1 << 12) | imm1_p0_w0; ]
    unimpl
```

Each `;` segment matches against the next decoded token. Cross-word logical operands get a **disassembly action** in `[ ... ]` that reconstructs the operand by shifting and OR-ing pieces; the display string then uses the reconstructed name (`#imm1`).

Steps:

1. `_build_field_map_per_word` maps every placeholder name to its SLEIGH name. For single-piece fields, that's the SleighField in the field's word; for multi-piece, it's the operand's logical name (used in the action block) and a per-piece record `[(word, piece_name, piece_width), ...]` ordered LSB-first across the operand value.
2. `_build_constraints_per_word` walks the opcode mask, finds contiguous fixed-bit regions that don't overlap any field, splits each region per word via `_msb_to_word_pieces`, and emits `(sleigh_name, hex_value)` per word.
3. `_build_display` uses the placeholder order from `text_pattern` to build the display section; register fields become bare names, immediates get `#` prefix.
4. Per-word pattern parts are joined with ` & ` within a word and ` ; ` between words. Single-word instructions never produce a `;` (structurally identical output for fixed-width ISAs).
5. Multi-piece reconstruction actions are emitted in `[ ... ]` between the pattern and `unimpl`. Convention: pieces are ordered LSB-first in the operand value, so the action shifts each subsequent piece up by the cumulative width of preceding pieces.
6. The body is `unimpl` — the agent fills it in later.

When called with a `subtable_repl` map (Phase 2 / enhanced mode), the placeholder → field-name map is rewritten so that branch-target fields reference the `Rel_*` subtable instead of the raw immediate field, and the raw field is dropped from the pattern. Branch fields must fit in a single word — multi-word branch targets are not currently handled and the corresponding subtable is silently skipped (see [SLEIGH Followups](../../../SLEIGH_FOLLOWUPS.md) for the cross-word field discovery problem).

### Recovered-Equation Action Splicing

When an `InstructionEntry` carries a `sleigh_fragment` (populated by the [Knowledge Manager](../agents/knowledge-manager.md#recovered-equation-encodings-solution--sleighfragment) from an `imm_recovery` Solution), `_action_from_fragment` translates the Solution into a SLEIGH disassembly-action expression and `_splice_action_into_constructor` inserts it immediately before the trailing `unimpl`. The action reconstructs the immediate from the **legacy `IMM*` field name** rather than introducing new fields — that keeps the token table unchanged and lets the action compose with any existing multi-piece `[ ... ]` block.

**Currently supported shape: `MantissaShift_K`.** This is the pi32v2 modified-immediate encoding where the operand is reconstructed as `((0x80 | mantissa) << K) >> shr`, with `mantissa` and `shr` being contiguous sub-ranges of the IMM field's bits. The helper:

1. Reads the f-function name from `solution.f_name` and parses out `K`.
2. Locates the mantissa bits via single-set-bit rows in `solution.E`, and the shr bits via `solution.E_extra["shr"]`.
3. Translates the instruction-LSB bit positions into byte-aligned offsets within the legacy IMM field (`lsb_lo = instr_size_bits - 1 - imm_field.pos_end`).
4. Verifies contiguity (non-contiguous splits return `None`, leaving the constructor unmodified).
5. Emits `imm_val = ((0x80 | ((IMM1 >> m_lo) & m_mask)) << K) >> ((IMM1 >> s_lo) & s_mask);`.

The splicer handles both shapes — a bare `… is pat unimpl` becomes `… is pat [ action ] unimpl`, and an existing `… is pat [ existing ] unimpl` becomes `… is pat [ existing; action ] unimpl`. Constructors that don't end in `unimpl` are returned unchanged.

**Other Solution shapes** (identity, multi-piece XOR without mantissa-shift, biased) currently return `None` from `_action_from_fragment` — they're surfaced as a comment block above the constructor:

```
  # ── imm_recovery fragment for instruction:c_4b_106 ──
  #    display: …
  #    pattern: …
  #    action:  …
```

This preserves the fragment's full equation for inspection while leaving the legacy constructor body untouched, so the generated spec compiles even when the helper hasn't been extended to that shape yet.

### Conflict Resolution

`detect_and_resolve_conflicts` runs after constructors are built. Two constructors conflict if, at every bit position that is fixed in one, the other has the same fixed value — i.e. one is a strict superset of the other, or they are identical. In that case:

- If the masks and values are identical, keep whichever has the higher `sample_count`.
- Otherwise, keep the one with **more** FieldMappings (more structure is better), breaking ties by fewer fixed bits (the more general one).

Removed constructors are printed to stdout for visibility. This step is essential because SLEIGH rejects ambiguous patterns outright.

## Flag Macros (`build_flag_macros`)

If the KB has a `FlagModel`, three macros are emitted, mapped onto whatever names the flag model actually uses (case-insensitive match against common synonyms):

| Macro | Emits when | Body |
|---|---|---|
| `resultflags(result)` | Z or N flag present | `Z = (result == 0);` / `N = (result s< 0);` |
| `addflags(a, b)` | C or V flag present | `C = carry(a, b);` / `V = scarry(a, b);` |
| `subflags(a, b)` | C or V flag present | `C = (b <= a);` / `V = sborrow(a, b);` |

Matches cover `Z|ZF|ZR`, `N|NF|NG`, `C|CF|CY`, `V|VF|OV`. The macro set is intentionally minimal — the LLM uses them from the p-code body to avoid re-deriving flag semantics per-instruction.

## Branch Subtables (`build_branch_subtables`)

For every instruction whose `branch_info` names an **immediate** field (register-indirect branches are skipped — they use `goto [reg]` directly), the module emits a SLEIGH subtable that converts the raw immediate into a real address:

```
Rel_addr11_16: reloc is addr11_16
    [ reloc = inst_start + addr11_16 * 2; ]
    { export *:4 reloc; }
```

The calculation uses `branch_info.relative_to` (mapped to `inst_start` for pc/inst_addr/inst_current; `inst_next` is accepted as-is) and `branch_info.scale`. The subtable name is `Rel_{field_name}`, disambiguated with `_s`/`_n` if multiple relocation modes exist for the same field.

`branch_info` is populated by two paths that both land in the same shape:

- Deterministic — when the bit interpreter tags a field with a `pc_relative_*` encoding_type, `knowledge_manager._infer_branch_info_from_fields` parses the tag back into `{relative_to, scale, signed}`. This is the path that closes [BUG_PC_RELATIVE_INFERENCE](../../BUG_PC_RELATIVE_INFERENCE.md): the solver can now falsify PC-relative hypotheses using each sample's instruction PC, rather than letting the LLM fabricate a non-architectural story.
- LLM — the knowledge manager LLM can still set `branch_info` from the disassembly text when the deterministic path didn't run. The deterministic helper never overwrites a value the LLM already set.

The returned `subtable_map` maps `instr.id → {sleigh_field_name: subtable_name}`. `build_constructor` uses this map (via `subtable_repl`) to swap the raw field reference out of the constructor's display and pattern, so the constructor looks like:

```
:b Rel_addr11_16  is op4=0x8 & Rel_addr11_16 unimpl
```

The effect: the LLM writes `goto Rel_addr11_16;` and SLEIGH computes the actual target address.

## Spec Assembly (`_generate_spec`)

Both `generate_skeleton` and `generate_enhanced_skeleton` delegate to `_generate_spec(kb, enhanced)`. The output is assembled in this order:

1. `define endian=...;` + `define alignment=...;` (gcd of all instruction sizes)
2. `define space ram` and `define space register` at the inferred address size
3. Main register list (one `define register` block per bank on multi-bank KBs — see [Bank Partition](bank-partition.md)), optional PC register, optional flag register
4. `define token instr_w{K}({word_size_bits})` + fields for each architectural word, with `K` ranging from `0` (first-fetched) to `(max_instr_size_bytes / word_size_bytes) - 1`
5. `attach` statements (one per `(width, bank)` on multi-bank KBs)
6. (enhanced only) flag macros
7. (enhanced only) branch subtable definitions
8. Instruction constructors, each annotated with a trailing `# instruction:id | category: mnemonic` comment so the agent can locate them later

Address size is inferred by `_infer_addr_size` from `register_file.data_width` if known, otherwise from register encoding width and maximum instruction size.

For fixed-width ISAs (one word per instruction), the per-word emission collapses to a single token (`instr_w0`) and constructors emit no `;` — output is structurally equivalent to per-instruction-size tokens, just renamed. For variable-length ISAs, each instruction's constructor consumes exactly the number of tokens its size requires, which mirrors how the architecture's hardware decoder actually walks the instruction stream.

Instructions whose size isn't a multiple of `word_size_bytes` are filtered out before token analysis (a parser artifact that escaped the GCD outlier filter would otherwise blow up `_instr_word_count`); a warning is logged listing the dropped sizes.

## Spec Manipulation (`replace_unimpl`)

```python
new_spec = replace_unimpl(spec_text, constructor_line, pcode_body, comment="")
```

Finds the `:...unimpl` line whose prefix (everything before `unimpl`) matches `constructor_line`, rewrites it into a braced body, and indents each p-code statement. The trailing `# instruction:id | ...` comment on the original line is preserved so later calls can still locate the constructor.

This is a **string-level** operation — it never re-parses SLEIGH. The agent relies on the exact constructor line returned by `generate_enhanced_skeleton` to be unique, which it is because every constructor carries a unique pattern.

## Compilation (`compile_spec`)

```python
ok, output = compile_spec(spec_text, sleigh_bin, work_dir)
```

Writes the spec to `work_dir/test.slaspec`, invokes the SLEIGH compiler with a 30-second timeout, and returns `(success, combined_stdout_stderr)`. `success` requires a zero return code **and** the absence of the word `ERROR` in the output (the compiler occasionally prints error messages with a zero exit status).

## CLI

Two thin wrappers let you use the library standalone:

- `scripts/sleigh_skeleton.py <checkpoint> <output_dir> [--compile SLEIGH]` — Phase 1 only. Emits a fully-`unimpl` spec plus support files, optionally compiles to verify.
- `scripts/sleigh_semantics.py <checkpoint> <output_dir> --sleigh SLEIGH [--model ...]` — both phases, standalone. Uses the `anthropic` SDK directly rather than the pipeline's `ChatAnthropic` integration.

Both wrappers import the same public functions the pipeline agent uses, so behavior is identical modulo progress callbacks and checkpointing.

## See Also

- [SLEIGH Generator Agent](../agents/sleigh-generator.md) — how the pipeline drives this library and fills semantics.
- [Bank Partition](bank-partition.md) — the pre-SLEIGH pass that derives per-bank `RegisterFile`s and threads `bank` labels through `FieldMapping` so multi-bank ISAs emit one `define register` / `attach variables` per bank.
- [SLEIGH Output Reference](../reference/sleigh-output.md) — the shape of the generated `.slaspec` and how to import it into Ghidra.
