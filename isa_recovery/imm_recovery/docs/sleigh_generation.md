# SLEIGH Generation from `Solution`

How to translate a recovered `Solution` into a SLEIGH constructor
fragment compatible with `isa_recovery/isatools/sleigh.py`.

Companion to `algorithm.md` (how recovery works) and `multivariant_future.md`
(future directions).

## Scope

**In scope:**
- Single-cluster → single SLEIGH constructor fragment
- Token field declarations for the immediate's bit ranges
- Constructor `is` pattern with opcode constraints + field references
- Disassembly action (`[...]`) that reconstructs the immediate value
- Body terminator: `unimpl` (matches existing `build_constructor()` convention)

**Out of scope (this iteration):**
- Whole-ISA generation (multiple constructors, subtables, shared
  attaches). Single-cluster only.
- Semantic action body (the `{rt = rs + imm}` part). The body will be
  filled in by a downstream tool; we emit `unimpl` as the placeholder.
- Normalization of equivalent forms (sign-magnitude vs full-sign-ext).
  Deferred — the addiu mislabeling we saw on MIPS is a known issue.
  First pass: emit faithful, possibly verbose, output.
- Register attaches (cluster's `reg_field_masks` carries the bits but
  not the register file). Stub the attach with a TODO comment.

## Compatibility contract

The future plan: `isa_recovery/isatools/sleigh.py` (or a successor of
it) becomes the single place that emits SLEIGH text. The PoC produces
*data*, not text, in a shape that wraps trivially into the existing
`SleighField` dataclass.

Existing schema from `sleigh.py:58`:

```python
@dataclass
class SleighField:
    name: str
    low: int                # LSB-first
    high: int               # LSB-first
    width: int
    signed: bool
    is_opcode: bool
    is_register: bool
    placeholders: list[str]
    value_mappings: list[dict]
    bank: str | None = None
    pieces: list[tuple[int, int]] | None = None
    piece_role: tuple[int, int] | None = None
```

We emit dicts with these exact keys, so the consumer can do:

```python
from isa_recovery.isatools.sleigh import SleighField
fields = [SleighField(**f) for f in fragment.fields]
```

Bit numbering: **LSB-first throughout** (matches `SleighField`,
matches Python's native `(raw >> b) & 1`, matches what the PoC stores
internally). Conversion to SLEIGH text — which is also LSB-first by
default — is then trivial.

## The translation, by Solution feature

### Solution.E (extraction matrix)

Walk E, collect the set of instruction bits used (LSB-first indices).
Group into maximal contiguous runs; each run is one piece of a field
(or one single-piece field).

```
E = (1<<16, 1<<17, 1<<18, 1<<19, 1<<20, 1<<21, 1<<22, 1<<23)
  → 8 distinct bits, one contiguous run [16..23]
  → SleighField(name="imm", low=16, high=23, width=8, ...)
```

For non-contiguous:

```
E mentions bits {0..3, 18..19, 24..27}
  → three runs: [0..3], [18..19], [24..27]
  → SleighField(name="imm", low=0, high=3, width=10,
                pieces=[(0,3), (18,19), (24,27)])
```

(`low`/`high` mirror `pieces[0]` per the existing convention.)

### Output-bit assignment (which input bit goes where in the value)

This is the information `pipeline_summary` loses but the Solution
keeps. The disassembly action expresses it:

```
For each output bit k in 0..K-1:
    row = Solution.E[k]
    k_bit = (Solution.k >> k) & 1
    if row == 0:
        # constant 0 or 1 at this output position
        if k_bit == 0: contribute nothing
        else:          contribute "(1 << k)"
    elif weight(row) == 1:
        b = single set bit in row
        # Find which named field/piece contains LSB-first bit b,
        # and what the bit's offset within that field is.
        if k_bit == 0:
            contribute "(<field>[bit_offset] << k)"   # SLEIGH 1-bit access
        else:
            contribute "((<field>[bit_offset] ^ 1) << k)"
    else: weight >= 2
        # XOR of multiple input bits at this output position
        contribute "((<bit_a> ^ <bit_b>) << k)"

Combine contributions with bitwise OR.
```

In practice, the GF(2) fit prefers contiguous fields with weight-1
rows, so the common case is "imm bits map 1:1 to instruction bits" —
the disassembly action collapses to `imm_value = imm` (when the field
is contiguous and aligned to output bit 0).

### Solution.k (XOR mask)

If `k` has all bits set across the output range → `imm ^ <mask>` in
the action (xor-with-mask form).

If `k` has the top bit set and `c = -2^(width-1)` → the
sign-magnitude form. Normalization should rewrite this as
`signed=True` on the SleighField. Deferred for now; emit the literal
form first.

If `k` has arbitrary partial bits set → XOR with literal constant:
`(field ^ 0x82)`.

### Solution.c (integer bias)

```
c != 0 → "+ <c>" in the action.
c = -1024 → "+ (-1024)"  or  "- 1024"
```

### Solution.r (PC-relative)

```
r = True → "+ inst_next" in the action.
```

For scaled PC-relative (combined with leading-zero rows in E):

```
inst_next + offset * 4
```

### Solution.f_name + E_extra (function library)

Multi-input `f` brings additional fields via `E_extra`:

```
f_name = "MantissaShift_16"
E      = mantissa bits   → SleighField(name="mantissa", ...)
E_extra["shr"] = shr bits → SleighField(name="shr", ...)
action: imm = ((0x80 | mantissa) << 16) >> shr;
```

Both fields must appear in the constructor's `is` pattern (the
constructor binds them) and in the disassembly action (the action
computes the immediate from them).

Other functions: `identity` adds nothing to the action. New entries in
the f library get a corresponding RTL fragment specified next to the
f registration.

### Cluster.fixed_mask + fixed_value (opcode pattern)

The cluster carries the opcode bits. We need a SLEIGH field for each
contiguous run of fixed bits (an "opcode field"), with a fixed value
constraint:

```
fixed_mask  = 0xfc000000 (top 6 bits)
fixed_value = 0x24000000
→ SleighField(name="op6", low=26, high=31, width=6, is_opcode=True)
→ pattern constraint: "op6=0x09"
```

### Cluster.reg_field_masks (register operands)

Each entry in `reg_field_masks` is a bitmask. Translate each to a
SleighField with `is_register=True`. Naming convention:
`reg0`, `reg1`, ... or `REG1`, `REG2`, ... matching the cluster's
`mnemonic_hint` placeholders if available.

The `attach variables [...] [...]` clause is OUT OF SCOPE for this
iteration (we don't know the register file from the Solution alone).
Emit a comment placeholder:

```
attach variables [REG1 REG2] [TODO: register file];
```

## Output schema

A new dataclass, lightweight and self-contained:

```python
@dataclass
class SleighFragment:
    """Translation of one Solution into SLEIGH constructor fragments.

    Designed to plug into isa_recovery/isatools/sleigh.py:
      - `fields` matches SleighField's __init__ signature (use **f).
      - `pattern` is the contents of the `is` clause.
      - `disassembly_action` is the `[...]` block (or None if empty).
      - `display` is the mnemonic + operand list.
      - The constructor's full text comes from render().
    """
    # SLEIGH token fields used by this constructor (matching SleighField schema)
    fields: list[dict]                # one dict per field; **f → SleighField

    # The pattern half of the `is` clause: "op6=0x09 & rs & rt & imm"
    pattern: str

    # The disassembly action (RTL between square brackets), or None
    disassembly_action: str | None    # e.g. "imm = (p0 << 4) | p1;"

    # The display half (what appears between `:` and `is`): "addiu rt, rs, imm"
    display: str

    # Optional warnings / TODOs surfaced for the human
    warnings: list[str]               # e.g. ["register file unknown — attach is a TODO"]

    def render(self) -> str:
        """Full constructor text. Body = `unimpl` until semantic tool fills in."""
        ...

    def render_token_defs(self, token_size: int) -> str:
        """`define token instr(N) <field defs>;` block."""
        ...
```

## API

```python
from imm_recovery.types import Solution, Cluster

def solution_to_sleigh(
    solution: Solution,
    cluster: Cluster,
    *,
    mnemonic: str,                         # SLEIGH constructor name
    operand_names: list[str] | None = None,  # names like ["rt", "rs", "imm"]
    field_prefix: str = "imm",             # base name for immediate field(s)
    register_field_names: list[str] | None = None,  # one per reg_field_masks entry
) -> SleighFragment:
    """Translate a recovered Solution into SLEIGH constructor data.

    The returned SleighFragment can be rendered with .render() to get
    full constructor text, or its fields can be consumed by the
    existing isa_recovery/isatools/sleigh.py builders.
    """
    ...
```

## Worked examples

### MIPS `addiu` (Solution: identity 16b at LSB 0..15, sign-magnitude form)

```python
SleighFragment(
    fields=[
        {"name": "op6",   "low": 26, "high": 31, "width": 6,
         "signed": False, "is_opcode": True, "is_register": False,
         "placeholders": [], "value_mappings": [], "pieces": [(26, 31)]},
        {"name": "rs",    "low": 21, "high": 25, "width": 5,
         "signed": False, "is_opcode": False, "is_register": True,
         "placeholders": ["REG1"], "value_mappings": [], "pieces": [(21, 25)]},
        {"name": "rt",    "low": 16, "high": 20, "width": 5,
         "signed": False, "is_opcode": False, "is_register": True,
         "placeholders": ["REG2"], "value_mappings": [], "pieces": [(16, 20)]},
        {"name": "imm",   "low": 0,  "high": 15, "width": 16,
         "signed": True, "is_opcode": False, "is_register": False,
         "placeholders": ["IMM1"], "value_mappings": [], "pieces": [(0, 15)]},
    ],
    pattern="op6=0x09 & rs & rt & imm",
    disassembly_action=None,    # signed=True → SLEIGH handles sign-ext on the field
    display="addiu rt, rs, imm",
    warnings=["register file unknown — attach is a TODO"],
)
```

Rendered as:
```
define token instr(32)
    op6 = (26, 31)
    rs  = (21, 25)
    rt  = (16, 20)
    imm = (0, 15) signed
;

# attach variables [rs rt] [TODO: register file];

:addiu rt, rs, imm is op6=0x09 & rs & rt & imm unimpl
```

### Multi-piece MIPS branch `bnez` (Solution: pieces=[bit 0]+[bits 2..15], pc-rel scaled ×4 biased)

```python
SleighFragment(
    fields=[
        # opcode + register fields...
        {"name": "target", "low": 0, "high": 0, "width": 15,
         "signed": False, "is_opcode": False, "is_register": False,
         "placeholders": ["IMM1"], "value_mappings": [],
         "pieces": [(0, 0), (2, 15)]},
    ],
    pattern="op6=0x05 & rs & target",
    disassembly_action="addr = inst_next + (target * 4) - 16384;",
    display="bnez rs, addr",
    warnings=[...],
)
```

Rendered:
```
:bnez rs, addr is op6=0x05 & rs & target [
    addr = inst_next + (target * 4) - 16384;
] unimpl
```

### Pi32v2 `MantissaShift_16` (Solution: mantissa + shr → expanded value)

```python
SleighFragment(
    fields=[
        {"name": "mantissa", "low": 16, "high": 22, ...},
        {"name": "shr",      "low": 23, "high": 25, ...},
        # other fields...
    ],
    pattern="op=... & mantissa & shr",
    disassembly_action="imm = ((0x80 | mantissa) << 16) >> shr;",
    display="<mnemonic> ..., imm",
    warnings=[...],
)
```

## Round-trip validation

Ghidra ships a SLEIGH compiler at
`/Applications/Ghidra.app/Contents/Resources/ghidra_12.0.2_PUBLIC/Ghidra/Features/Decompiler/os/mac_arm_64/sleigh`.

It compiles a `.slaspec` file into a `.sla` binary. Failure indicates
a syntax error in the generated text.

Validation flow:

```
1. Generate a minimal .slaspec wrapping the SleighFragment.
2. Invoke the sleigh compiler.
3. Check exit code == 0 and no errors on stderr.
4. (Optional) Disassemble known sample bytes via Ghidra headless
   and verify the produced disassembly matches the cluster's
   decoded_imm values.
```

For the prototype, just check the compiler accepts the output. Full
disassembly validation is a stretch goal.

## Implementation plan

1. **`poc/sleigh_gen.py`** with `SleighFragment` dataclass and
   `solution_to_sleigh()` function.
2. **`tests/test_sleigh_gen.py`** with:
   - Identity field → expected SLEIGH text (string match)
   - Multi-piece → expected text
   - PC-relative + scale → expected text
   - MantissaShift → expected text
   - Equivalence: SleighFragment.render() output → matches manually-written reference
3. **(Optional)** integration test that invokes the Ghidra `sleigh`
   binary to verify compilation succeeds.

## Open items

- **Normalization** (sign-magnitude → signed flag) deferred. First
  cut emits literal forms; readability is acceptable, correctness is
  preserved.
- **Register file detection** — depends on cluster context not in the
  Solution. Comes from downstream (e.g. the future combined
  sleigh.py).
- **Subtable factoring** for shared encodings (pi32v2 `packedimm12`
  is used by many constructors). Whole-ISA concern, not single-cluster.
- **Two-token-chain instructions** (32-bit pi32v2 as `instr(16)` +
  `instr2(16)`). The framework supports the bit ranges; the field
  emitter must know to split across token boundaries. First cut:
  assume single token per cluster `size_bits`. Add multi-token support
  when needed.
- **Conflict with existing constructors** when the same mnemonic
  pattern appears multiple times. `sleigh.py:detect_and_resolve_conflicts`
  already handles this for whole-ISA generation; single-cluster is
  out of its scope.
