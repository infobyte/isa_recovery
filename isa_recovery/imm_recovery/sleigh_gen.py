"""Translate a recovered Solution into a SLEIGH constructor fragment.

The output is shaped to be consumed by `isa_recovery/isatools/sleigh.py`
(see docs/sleigh_generation.md for the compatibility contract). The
`fields` entries in SleighFragment match the `SleighField` __init__
signature so a downstream caller can do
`SleighField(**f) for f in fragment.fields`.

The PoC stays self-contained — no imports from the surrounding
isa_recovery package. We just emit dicts in the shape that package's
dataclass expects.

This module covers the **disassembly half** of a SLEIGH constructor:
token field declarations, the `is` pattern, and the disassembly action
that reconstructs the immediate. The semantic action (the `{...}` body
that says what the instruction *does*) is intentionally NOT generated;
the constructor ends with `unimpl` as a placeholder.
"""

from __future__ import annotations

from dataclasses import dataclass, field as _field
from typing import Optional

from imm_recovery.types import (
    BitSource,
    Cluster,
    Solution,
    bit_source_bits,
    bit_source_weight,
)
from imm_recovery.f_library import get as get_f


# ---------------------------------------------------------------------------
# Output type


@dataclass
class SleighFragment:
    """Translation of one Solution into SLEIGH constructor data.

    Designed to plug into isa_recovery/isatools/sleigh.py:
      - `fields` is a list of dicts matching SleighField's __init__ kwargs.
      - `pattern`, `disassembly_action`, `display` are SLEIGH text snippets.
      - The full constructor text comes from render().
    """
    # SLEIGH token fields used by this constructor (matches SleighField schema).
    # Each dict can be unpacked with **f into SleighField(...).
    fields: list[dict]

    # The `is` clause contents: e.g. "op6=0x09 & rs & rt & imm"
    pattern: str

    # The disassembly action (between `[` and `]`), or None if not needed.
    disassembly_action: Optional[str]

    # The display half: "addiu rt, rs, imm"
    display: str

    # Warnings or TODOs to surface to the human.
    warnings: list[str] = _field(default_factory=list)

    # The cluster's instruction size, in bits. Needed for the token def.
    instr_size_bits: int = 32

    def render(self) -> str:
        """Render the full constructor block as a SLEIGH text fragment.

        Output shape (multi-line):

            define token instr(SIZE)
                field1 = (low, high)
                field2 = (low, high) signed
                ...
            ;

            # warnings as # comments

            :display is pattern [ action ] unimpl
        """
        out: list[str] = []
        out.append(self.render_token_defs())
        out.append("")
        for w in self.warnings:
            out.append(f"# {w}")
        if self.warnings:
            out.append("")
        out.append(self.render_constructor())
        return "\n".join(out)

    def render_token_defs(self, token_name: str = "instr") -> str:
        """Emit a `define token <name>(N) ... ;` block for the fields.

        Multi-piece fields are flattened: each piece becomes its own
        field declaration named `<base>_p<idx>`. The disassembly action
        then reassembles them. This matches `_msb_to_word_pieces` /
        `build_constructor` conventions in the existing sleigh.py.
        """
        lines = [f"define token {token_name}({self.instr_size_bits})"]
        for f in self.fields:
            pieces = f.get("pieces") or [(f["low"], f["high"])]
            if len(pieces) == 1:
                lo, hi = pieces[0]
                signed_suffix = " signed" if f.get("signed") else ""
                lines.append(f"    {f['name']:<14s} = ({lo:>2d}, {hi:>2d}){signed_suffix}")
            else:
                # Multi-piece — emit each piece as <name>_p<idx>
                for idx, (lo, hi) in enumerate(pieces):
                    piece_name = f"{f['name']}_p{idx}"
                    lines.append(f"    {piece_name:<14s} = ({lo:>2d}, {hi:>2d})")
        lines.append(";")
        return "\n".join(lines)

    def render_constructor(self) -> str:
        """Emit the `:display is pattern [action] unimpl` line."""
        if self.disassembly_action:
            return f":{self.display} is {self.pattern} [ {self.disassembly_action} ] unimpl"
        return f":{self.display} is {self.pattern} unimpl"


# ---------------------------------------------------------------------------
# Translation


def solution_to_sleigh(
    solution: Solution,
    cluster: Cluster,
    *,
    mnemonic: str,
    operand_names: Optional[list[str]] = None,
    field_prefix: str = "imm",
    register_field_names: Optional[list[str]] = None,
) -> SleighFragment:
    """Build a SleighFragment from a recovered Solution + its Cluster.

    Args:
      solution: the recovered equation.
      cluster: the input cluster (carries opcode mask + register fields).
      mnemonic: name to use for the constructor (e.g. "addiu").
      operand_names: optional explicit operand list for the display.
        If None, defaults to register names + the immediate operand name.
      field_prefix: base name for the immediate. Used both as the operand
        name in the display and as the prefix for token fields (with
        suffixes like ``_p0``/``_b`` to keep names disjoint).
      register_field_names: explicit per-register-mask names. If None,
        registers are auto-named "REG1", "REG2", ...
    """
    warnings: list[str] = []
    size_bits = cluster.size_bits

    # 1. Opcode fields — one SleighField per contiguous run of fixed bits.
    opcode_fields = _opcode_fields(cluster)

    # 2. Register fields — one per entry in reg_field_masks.
    reg_fields = _register_fields(cluster, register_field_names)

    # 3. Immediate field(s).
    imm_fields, imm_warnings, imm_operand_name = _immediate_fields(
        solution, cluster, field_prefix=field_prefix,
    )
    warnings.extend(imm_warnings)

    # 4. Build the disassembly action FIRST (it may decide that we need
    #    a separate token-field name for the primary immediate field).
    disassembly_action, imm_fields_final = _build_disassembly_action(
        solution, cluster, imm_fields,
        operand_name=imm_operand_name,
    )

    # 5. Compose the constructor pattern. Each token-field name (or each
    #    piece, for multi-piece fields) becomes a pattern term.
    pattern_parts: list[str] = []
    for f in opcode_fields:
        value = (cluster.fixed_value >> f["low"]) & ((1 << f["width"]) - 1)
        pattern_parts.append(f"{f['name']}=0x{value:x}")
    for f in reg_fields:
        pattern_parts.append(f["name"])
    for f in imm_fields_final:
        # Multi-piece fields contribute one pattern term per piece (named <name>_p<idx>);
        # single-piece fields contribute one term using <name>.
        pieces = f.get("pieces") or [(f["low"], f["high"])]
        if len(pieces) == 1:
            pattern_parts.append(f["name"])
        else:
            for idx in range(len(pieces)):
                pattern_parts.append(f"{f['name']}_p{idx}")
    pattern = " & ".join(pattern_parts)

    # 6. Compose the display (mnemonic + operands). The display uses
    #    OPERAND names — the logical name the user sees, which is the
    #    same as the field name for trivial cases and the action-declared
    #    operand name when an action exists.
    if operand_names is None:
        operand_names = [f["name"] for f in reg_fields] + [imm_operand_name]
    display = f"{mnemonic} " + ", ".join(operand_names) if operand_names else mnemonic

    # 7. Surface any open TODOs.
    if reg_fields:
        warnings.append(
            f"register file unknown — attach is a TODO "
            f"(fields: {', '.join(f['name'] for f in reg_fields)})"
        )

    all_fields = opcode_fields + reg_fields + imm_fields_final
    return SleighFragment(
        fields=all_fields,
        pattern=pattern,
        disassembly_action=disassembly_action,
        display=display,
        warnings=warnings,
        instr_size_bits=size_bits,
    )


# ---------------------------------------------------------------------------
# Helpers — opcode fields


def _opcode_fields(cluster: Cluster) -> list[dict]:
    """Collect contiguous runs of bits in cluster.fixed_mask as opcode fields."""
    bits = bit_source_bits(cluster.fixed_mask)
    runs = _contiguous_runs(bits)
    fields = []
    for idx, (lo, hi) in enumerate(runs):
        width = hi - lo + 1
        name = f"op{width}" if len(runs) == 1 else f"op{idx}_w{width}"
        fields.append({
            "name": name,
            "low": lo, "high": hi, "width": width,
            "signed": False, "is_opcode": True, "is_register": False,
            "placeholders": [], "value_mappings": [],
            "bank": None,
            "pieces": [(lo, hi)],
            "piece_role": None,
        })
    return fields


# ---------------------------------------------------------------------------
# Helpers — register fields


def _register_fields(
    cluster: Cluster,
    register_field_names: Optional[list[str]],
) -> list[dict]:
    """One SleighField per entry in cluster.reg_field_masks."""
    fields = []
    for idx, mask in enumerate(cluster.reg_field_masks):
        bits = bit_source_bits(mask)
        runs = _contiguous_runs(bits)
        if len(runs) != 1:
            # Multi-piece register fields are rare but possible.
            lo = runs[0][0]
            hi = runs[-1][1]
            width = sum(h - l + 1 for l, h in runs)
            name = (
                register_field_names[idx] if register_field_names and idx < len(register_field_names)
                else f"REG{idx + 1}"
            )
            fields.append({
                "name": name,
                "low": runs[0][0], "high": runs[0][1],
                "width": width,
                "signed": False, "is_opcode": False, "is_register": True,
                "placeholders": [name], "value_mappings": [],
                "bank": None,
                "pieces": runs,
                "piece_role": None,
            })
        else:
            lo, hi = runs[0]
            name = (
                register_field_names[idx] if register_field_names and idx < len(register_field_names)
                else f"REG{idx + 1}"
            )
            fields.append({
                "name": name,
                "low": lo, "high": hi, "width": hi - lo + 1,
                "signed": False, "is_opcode": False, "is_register": True,
                "placeholders": [name], "value_mappings": [],
                "bank": None,
                "pieces": [(lo, hi)],
                "piece_role": None,
            })
    return fields


# ---------------------------------------------------------------------------
# Helpers — immediate fields


def _immediate_fields(
    solution: Solution,
    cluster: Cluster,
    *,
    field_prefix: str,
) -> tuple[list[dict], list[str], str]:
    """Build SleighField entries for the immediate (primary E + E_extra).

    Returns ``(fields, warnings, operand_name)`` where ``operand_name`` is
    the logical name to use in the display for the recovered immediate.
    For now this is always ``field_prefix`` (the renaming for action-LHS
    happens in ``_build_disassembly_action``).
    """
    warnings: list[str] = []
    fields: list[dict] = []

    # Primary E — collect the unique instruction bits it touches.
    primary_bits = set()
    for row in solution.E:
        primary_bits.update(bit_source_bits(row))
    primary_signed = _detect_signed(solution)

    if primary_bits:
        runs = _contiguous_runs(sorted(primary_bits))
        total_width = sum(h - l + 1 for l, h in runs)
        primary_field = {
            "name": field_prefix,
            "low": runs[0][0], "high": runs[0][1],
            "width": total_width,
            "signed": primary_signed,
            "is_opcode": False, "is_register": False,
            "placeholders": ["IMM1"], "value_mappings": [],
            "bank": None,
            "pieces": runs,
            "piece_role": None,
        }
        fields.append(primary_field)

    # E_extra — additional inputs to multi-arity f.
    for extra_name, extra_rows in solution.E_extra.items():
        extra_bits = set()
        for row in extra_rows:
            extra_bits.update(bit_source_bits(row))
        if not extra_bits:
            continue
        runs = _contiguous_runs(sorted(extra_bits))
        width = sum(h - l + 1 for l, h in runs)
        fields.append({
            "name": extra_name,
            "low": runs[0][0], "high": runs[0][1],
            "width": width,
            "signed": False,
            "is_opcode": False, "is_register": False,
            "placeholders": [extra_name.upper()], "value_mappings": [],
            "bank": None,
            "pieces": runs,
            "piece_role": None,
        })

    # Warn about weight-2 rows — XOR mixing won't be captured in field names.
    has_xor_mixing = any(bit_source_weight(row) >= 2 for row in solution.E)
    if has_xor_mixing:
        warnings.append(
            "Solution.E contains weight-2+ rows (XOR mixing). "
            "Disassembly action expresses the XOR explicitly; field "
            "declarations cover the union of input bits."
        )

    return fields, warnings, field_prefix


def _detect_signed(solution: Solution) -> bool:
    """Detect whether the immediate is canonically signed.

    Three patterns we recognise (all mathematically equivalent to
    sign extension):

      (1) Full sign-extension: the top-most distinct source row is
          replicated through all higher output bit positions.

      (2) Sign-magnitude / sign-via-inverted-bit: there is some output
          position P where:
            - solution.E[P] is a weight-1 row pointing at instruction
              bit B,
            - the k_bit at position P is 1 (inverted),
            - solution.c == -(1 << P),
            - instruction bit B is also used elsewhere in E
              (i.e. B is the field's high bit, which carries the sign).
          This catches both the simple sign-magnitude form
          (k bit at width-1, c=-2^(width-1)) AND the hybrid form
          (k bit slightly above the field's top bit).
    """
    if not solution.E:
        return False

    # Pattern (1): full sign-extension.
    sources_seen: list[int] = []
    first_idx: dict[int, int] = {}
    for idx, row in enumerate(solution.E):
        if row == 0:
            continue
        if row not in first_idx:
            sources_seen.append(row)
            first_idx[row] = idx
    if sources_seen:
        last_source = sources_seen[-1]
        run_start = first_idx[last_source]
        tail = solution.E[run_start:]
        if len(tail) > 1 and all(r == last_source for r in tail):
            return True

    # Pattern (2): sign-magnitude / sign-via-inverted-bit (generalised).
    # Walk all set k bits and look for the canonical sign-mag signature.
    width = len(solution.E)
    for p in range(width):
        if not ((solution.k >> p) & 1):
            continue
        row = solution.E[p]
        if bit_source_weight(row) != 1:
            continue
        # The instruction bit this row points at.
        input_bit = bit_source_bits(row)[0]
        # c must equal -(1 << p).
        if solution.c != -(1 << p):
            continue
        # The same instruction bit must be used elsewhere in E (it's the
        # field's high bit; the inverted/biased pair is the sign mechanism).
        bit_mask = 1 << input_bit
        used_elsewhere = any(
            (other_row & bit_mask) and i != p
            for i, other_row in enumerate(solution.E)
        )
        if used_elsewhere:
            return True

    return False


# ---------------------------------------------------------------------------
# Helpers — disassembly action


def _build_disassembly_action(
    solution: Solution,
    cluster: Cluster,
    imm_fields: list[dict],
    *,
    operand_name: str,
) -> tuple[Optional[str], list[dict]]:
    """Build the [...] action and (if needed) rename the primary field
    so its name is disjoint from the operand on the LHS.

    SLEIGH disallows redefining a field operand in a disassembly action,
    so when we need an action the primary field gets a ``_b`` suffix
    (single-piece) or ``_p<idx>`` per-piece names. The action declares
    the logical operand from those token-field names.

    Returns ``(action_text, updated_imm_fields)``.
    """
    if not imm_fields:
        return None, imm_fields

    f_lib_entry = get_f(solution.f_name)
    is_identity = solution.f_name == "identity"

    primary_field = imm_fields[0]
    primary_bits = sorted(bit_source_bits(_primary_E_mask(solution)))
    if not primary_bits:
        # No real immediate (all-constant solution); skip action.
        return None, imm_fields

    # Where do the leading zero rows put the field?
    scale_bits = 0
    for row in solution.E:
        if row == 0:
            scale_bits += 1
        else:
            break

    pieces = primary_field.get("pieces") or [(primary_field["low"], primary_field["high"])]
    is_contiguous = len(pieces) == 1
    has_xor_mixing = any(bit_source_weight(row) >= 2 for row in solution.E)

    # Identify what we still need to express in the action.
    needs_action = (
        not is_identity
        or solution.c != 0 and not _c_handled_by_signed(solution, primary_field)
        or solution.r
        or scale_bits > 0
        or solution.k != 0 and not _k_handled_by_signed(solution, primary_field)
        or not is_contiguous
        or has_xor_mixing
    )

    if not needs_action:
        return None, imm_fields

    # Need an action. Rename the primary field so its name is disjoint
    # from the LHS operand. For single-piece, suffix with `_b`; for
    # multi-piece, the renderer already emits `_p<idx>` names per piece
    # so we just use the base name as-is in RHS references.
    updated_fields = [dict(f) for f in imm_fields]
    primary = updated_fields[0]
    if is_contiguous:
        primary["name"] = operand_name + "_b"
    # else: multi-piece — primary["name"] stays as the logical base;
    # the renderer emits `<base>_p<idx>` for each piece. RHS references
    # use those piece names.
    field_name_for_rhs = primary["name"] if is_contiguous else operand_name

    # Build the imm-from-fields expression.
    base_expr = _build_value_expr(
        solution, primary, has_xor_mixing,
        rhs_name_override=field_name_for_rhs if is_contiguous else None,
    )

    # Apply f-specific transformation.
    if not is_identity:
        if f_lib_entry.name.startswith("MantissaShift_"):
            k_const = int(f_lib_entry.name.split("_", 1)[1])
            shr_field = _find_field(updated_fields, "shr")
            shr_ref = shr_field["name"] if shr_field else "shr"
            base_expr = f"((0x80 | {base_expr}) << {k_const}) >> {shr_ref}"
        else:
            base_expr = f"{f_lib_entry.name}({base_expr})"

    # Apply k (XOR mask) if not already absorbed into signed.
    if solution.k != 0 and not _k_handled_by_signed(solution, primary_field):
        base_expr = f"({base_expr} ^ 0x{solution.k:x})"

    # Apply scaling (leading zero rows).
    if scale_bits > 0 and is_identity:
        base_expr = f"({base_expr} << {scale_bits})"

    # Apply integer bias.
    if solution.c != 0 and not _c_handled_by_signed(solution, primary_field):
        if solution.c > 0:
            base_expr = f"{base_expr} + {solution.c}"
        else:
            base_expr = f"{base_expr} - {abs(solution.c)}"

    # Apply PC-relative.
    if solution.r:
        base_expr = f"inst_next + {base_expr}"

    return f"{operand_name} = {base_expr};", updated_fields


def _primary_E_mask(solution: Solution) -> int:
    """OR of all primary E rows — the bitmask of all instruction bits used."""
    out = 0
    for row in solution.E:
        out |= row
    return out


def _find_field(fields: list[dict], name: str) -> Optional[dict]:
    for f in fields:
        if f["name"] == name:
            return f
    return None


def _build_value_expr(
    solution: Solution,
    primary_field: dict,
    has_xor_mixing: bool,
    rhs_name_override: Optional[str] = None,
) -> str:
    """Build the expression for the GF(2) value before applying c/r/scale/k.

    For the contiguous-aligned-no-mixing common case this is just the
    field name. Multi-piece needs concatenation. XOR-mixing rows need
    explicit bit-level reconstruction.

    ``rhs_name_override`` is the name to use on the RHS when the primary
    field has been renamed (e.g. to ``imm_b``) for action-LHS disjointness.
    """
    pieces = primary_field.get("pieces") or [(primary_field["low"], primary_field["high"])]
    primary_rhs = rhs_name_override if rhs_name_override is not None else primary_field["name"]

    # Common case: single piece, no XOR mixing. The field name *is* the value.
    if len(pieces) == 1 and not has_xor_mixing:
        return primary_rhs

    # Multi-piece, no XOR mixing: reconstruct by shifting and OR-ing the
    # pieces back together. Pieces are sorted ascending by low; the
    # piece at the *lowest* output position gets the lowest shift.
    if not has_xor_mixing:
        # For multi-piece fields, render as concatenation of named pieces.
        # The pieces are named <field>_p<idx> by the token def renderer.
        terms: list[str] = []
        shift = 0
        for idx, (lo, hi) in enumerate(pieces):
            pname = f"{primary_field['name']}_p{idx}"
            width = hi - lo + 1
            term = pname if shift == 0 else f"({pname} << {shift})"
            terms.append(term)
            shift += width
        return "(" + " | ".join(reversed(terms)) + ")"

    # XOR-mixing case: build expression bit-by-bit from solution.E.
    # This is verbose but faithful.
    contributions = []
    for k_out, row in enumerate(solution.E):
        bits = bit_source_bits(row)
        k_bit = (solution.k >> k_out) & 1
        if not bits:
            if k_bit:
                contributions.append(f"(1 << {k_out})")
            continue
        if len(bits) == 1:
            b = bits[0]
            bit_expr = _bit_ref(primary_field, b)
            if k_bit:
                bit_expr = f"(({bit_expr}) ^ 1)"
            contributions.append(f"({bit_expr} << {k_out})")
        else:
            # Weight >= 2 → XOR mixing.
            terms = [_bit_ref(primary_field, b) for b in bits]
            mix = " ^ ".join(terms)
            if k_bit:
                mix = f"({mix}) ^ 1"
            contributions.append(f"(({mix}) << {k_out})")
    return "(" + " | ".join(contributions) + ")"


def _bit_ref(field: dict, lsb_bit: int) -> str:
    """Render a single-bit reference within a SLEIGH field.

    SLEIGH supports bit-indexing into fields via field[bit] but only
    for fields declared with `bitrange`. For generic fields, we extract
    the bit via shift+mask in the disassembly action.
    """
    # For multi-piece fields we'd need to figure out which piece holds the bit.
    # Common case: single-piece field; offset within field = lsb_bit - field.low.
    pieces = field.get("pieces") or [(field["low"], field["high"])]
    for idx, (lo, hi) in enumerate(pieces):
        if lo <= lsb_bit <= hi:
            offset = lsb_bit - lo
            # Use shift+mask form for portability.
            pname = field["name"] if len(pieces) == 1 else f"{field['name']}_p{idx}"
            if offset == 0:
                return f"({pname} & 1)"
            return f"(({pname} >> {offset}) & 1)"
    return f"<UNKNOWN_BIT_{lsb_bit}>"


def _k_handled_by_signed(solution: Solution, primary_field: dict) -> bool:
    """If the field is declared `signed` and k matches the sign-magnitude
    pattern (top bit set), the k bit is absorbed into the signed attribute.
    """
    if not primary_field.get("signed"):
        return False
    width = primary_field.get("width", 0)
    if width < 1:
        return False
    # If only the top bit is set in k, that matches sign-magnitude form.
    expected_k = 1 << (width - 1)
    return solution.k == expected_k


def _c_handled_by_signed(solution: Solution, primary_field: dict) -> bool:
    """If the field is `signed` via sign-magnitude form, c == -2^(width-1)
    is the bias that converts magnitude to two's complement.
    """
    if not primary_field.get("signed"):
        return False
    width = primary_field.get("width", 0)
    if width < 1:
        return False
    return solution.c == -(1 << (width - 1))


# ---------------------------------------------------------------------------
# Utility — contiguous-run grouping


def _contiguous_runs(sorted_bits: list[int]) -> list[tuple[int, int]]:
    """Group a sorted bit-index list into (low, high) inclusive runs."""
    if not sorted_bits:
        return []
    runs: list[tuple[int, int]] = []
    run_start = sorted_bits[0]
    prev = sorted_bits[0]
    for b in sorted_bits[1:]:
        if b == prev + 1:
            prev = b
        else:
            runs.append((run_start, prev))
            run_start = b
            prev = b
    runs.append((run_start, prev))
    return runs
