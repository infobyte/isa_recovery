#!/usr/bin/env python3
"""Fill p-code semantics into a SLEIGH skeleton using LLM.

CLI wrapper for standalone use. Imports skeleton logic from the library,
adds LLM-powered p-code generation with compile-verify-retry loop.

Usage:
    python scripts/sleigh_semantics.py <checkpoint.json> <output_dir> \
        --sleigh /path/to/sleigh [--model claude-sonnet-4-6] [--max-retries 3]
"""

import argparse
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "isa_recovery"))

from isatools.sleigh import (
    _build_constraints,
    _build_field_map,
    compile_spec,
    generate_cspec,
    generate_enhanced_skeleton,
    generate_ldefs,
    generate_pspec,
    load_kb,
    replace_unimpl,
)

try:
    import anthropic
except ImportError:
    print("ERROR: anthropic SDK not installed. Run: pip install anthropic")
    sys.exit(1)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a SLEIGH p-code expert generating semantic blocks for Ghidra processor specifications.

Given a SLEIGH constructor and metadata, return ONLY the p-code statements, one per line.
Do NOT include curly braces, constructor lines, comments, or explanations.

## P-Code Syntax

Arithmetic: +, -, *, s/ (signed div), s% (signed mod)
Bitwise: &, |, ^, ~, <<, >> (logical right), s>> (arithmetic right)
Comparison: ==, !=, <, >, <=, >=, s< (signed less), s> (signed greater)
Boolean: &&, ||, ^^, !
Memory load: result = *[ram]:SIZE addr;     (SIZE in bytes: 1, 2, 4, 8)
Memory store: *[ram]:SIZE addr = value;
Local variable: local tmp:SIZE = expr;      (SIZE in bytes)
Sign extend: sext(value)
Zero extend: zext(value)
Truncate: value:SIZE                        (low SIZE bytes, e.g. reg:1)
Carry (unsigned add overflow): carry(a, b)
Signed overflow (add): scarry(a, b)
Signed borrow (sub): sborrow(a, b)
Branch: goto target;                        (target = subtable or label)
Conditional: if (cond) goto target;
Indirect branch: goto [register];
Call: call target;
Return: return [register];
inst_start = address of current instruction
inst_next = address of next instruction

## Critical Rules

1. Use the EXACT field names from the constructor line.
2. For branch targets named Rel_*, use: goto Rel_name; or if (cond) goto Rel_name;
3. For register indirect branches: goto [reg];
4. When affects_flags=true, use the provided flag macros (resultflags, addflags, subflags).
5. Loads smaller than register size: zext() for unsigned, sext() for signed.
6. Stores smaller than register size: truncate with :SIZE (e.g. *[ram]:1 addr = reg:1;).
7. Do NOT add fall-through gotos for non-branch instructions.
8. Output ONLY p-code statements. Nothing else."""


# ---------------------------------------------------------------------------
# Reference examples by category
# ---------------------------------------------------------------------------

EXAMPLES = {
    "alu": """\
# add (register-register):
rd = rs + rt;

# addi (register-immediate):
rd = rs + imm;

# bitwise AND:
rd = rs & rt;

# shift left:
rd = rs << imm;

# logical shift right:
rd = rs >> imm;

# arithmetic shift right:
rd = rs s>> imm;""",

    "alu_flags": """\
# adds (add + set flags):
local result:RSIZE = rs + rt;
addflags(rs, rt);
resultflags(result);
rd = result;

# subs (sub + set flags):
local result:RSIZE = rs - rt;
subflags(rs, rt);
resultflags(result);
rd = result;

# andi with flags (logical, no C/V):
rd = rs & imm;
resultflags(rd);""",

    "load": """\
# Load word (register-sized):
local addr:RSIZE = base + offset;
rd = *[ram]:RSIZE addr;

# Load byte zero-extended:
local addr:RSIZE = base + offset;
rd = zext(*[ram]:1 addr);

# Load halfword zero-extended:
local addr:RSIZE = base + offset;
rd = zext(*[ram]:2 addr);

# Load signed byte:
local addr:RSIZE = base + offset;
rd = sext(*[ram]:1 addr);

# Load signed word (sign-extend to 8 bytes):
local addr:RSIZE = base + offset;
rd = sext(*[ram]:4 addr);""",

    "store": """\
# Store word (register-sized):
local addr:RSIZE = base + offset;
*[ram]:RSIZE addr = rs;

# Store byte:
local addr:RSIZE = base + offset;
*[ram]:1 addr = rs:1;

# Store halfword:
local addr:RSIZE = base + offset;
*[ram]:2 addr = rs:2;""",

    "branch": """\
# Unconditional branch:
goto Rel_target;

# Conditional on flag set:
if (Z) goto Rel_target;

# Conditional on flag clear:
if (Z == 0) goto Rel_target;

# Compare-and-branch-if-zero:
if (rs == 0) goto Rel_target;

# Signed greater-equal (N == V):
local cond:1 = (N == V);
if (cond) goto Rel_target;

# Signed less-than (N != V):
local cond:1 = (N != V);
if (cond) goto Rel_target;

# Signed greater-than (Z==0 && N==V):
local cond:1 = (Z == 0) && (N == V);
if (cond) goto Rel_target;

# Signed less-equal (Z==1 || N!=V):
local cond:1 = Z || (N != V);
if (cond) goto Rel_target;""",

    "call": """\
# Call with link:
LR = inst_next;
call Rel_target;""",

    "return": """\
# Return via link register:
return [LR];""",

    "move": """\
# Register move:
rd = rs;

# Move immediate:
rd = imm;

# Move zero-extended immediate with shift:
local shift_amount:RSIZE = shift * 16;
rd = zext(imm) << shift_amount;""",

    "compare": """\
# Compare (sets flags, no writeback):
local result:RSIZE = rs - rt;
subflags(rs, rt);
resultflags(result);""",
}

CATEGORY_ORDER = {
    "nop": 0, "move": 1, "alu": 2, "load": 5, "store": 6,
    "compare": 7, "branch": 8, "call": 9, "return": 10, "system": 11,
}


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def _sort_key(instr):
    cat = instr.instr_category or "unknown"
    p = CATEGORY_ORDER.get(cat, 50)
    if cat == "alu" and instr.affects_flags:
        p = 4
    if cat == "branch" and instr.semantic and "if" in str(instr.semantic):
        p = 8.5
    return (p, instr.mnemonic or "")


def _get_example(instr, reg_size):
    cat = instr.instr_category or ""
    key = "alu_flags" if (cat == "alu" and instr.affects_flags) else cat
    if key not in EXAMPLES:
        key = "alu"
    return EXAMPLES.get(key, "").replace("RSIZE", str(reg_size))


def build_prompt(instr, constructor_line, meta):
    """Build LLM user prompt for one instruction."""
    reg_size = meta["reg_size"]
    flag_names = meta["flag_names"]
    lr_name = meta["lr_name"]
    subtables = meta["subtable_map"].get(instr.id, {})

    parts = []
    clean_line = constructor_line.split("  #")[0].strip()
    parts.append(f"Constructor: {clean_line}")
    parts.append(f"Mnemonic: {instr.mnemonic or '?'}")
    parts.append(f"Category: {instr.instr_category or '?'}")

    if instr.semantic:
        parts.append(f"Semantic hint: {instr.semantic}")
    parts.append(f"Affects flags: {'yes' if instr.affects_flags else 'no'}")

    tw = instr.size * 8
    fields = meta["all_fields_by_width"].get(tw, [])
    field_map = _build_field_map(instr, fields, tw)

    field_details = []
    for fm in instr.fields:
        sleigh_name = field_map.get(fm.name, fm.name.lower())
        if sleigh_name in subtables:
            sleigh_name = subtables[sleigh_name]
            ftype = "branch target (subtable)"
        elif fm.value_mapping:
            ftype = "register"
        else:
            ftype = "immediate"
            if fm.encoding_type in ("twos_complement", "signed"):
                ftype += " (signed)"
            elif fm.encoding_type == "shift_right_1":
                ftype += " (stored >> 1, actual = field << 1)"
            elif fm.encoding_type == "shift_right_2":
                ftype += " (stored >> 2, actual = field << 2)"
        field_details.append(f"  {sleigh_name}: {ftype}, {fm.width} bits")

    if field_details:
        parts.append("Fields:")
        parts.extend(field_details)

    parts.append(f"Register size: {reg_size} bytes")

    if flag_names:
        parts.append(f"Flag registers: {' '.join(flag_names)}")
        if instr.affects_flags:
            parts.append("Available macros: resultflags(result), addflags(a,b), subflags(a,b)")

    if lr_name:
        parts.append(f"Link register: {lr_name}")

    if instr.branch_info:
        bi = instr.branch_info
        parts.append(f"Branch info: field={bi.get('field')}, "
                      f"relative_to={bi.get('relative_to')}, "
                      f"scale={bi.get('scale', 1)}, signed={bi.get('signed', False)}")

    example = _get_example(instr, reg_size)
    if example:
        parts.append("")
        parts.append("Reference examples:")
        parts.append(example)

    parts.append("")
    parts.append("Return ONLY the p-code statements for this instruction.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------


def extract_pcode(response_text):
    """Extract p-code from LLM response, stripping markdown fences."""
    text = response_text.strip()
    text = re.sub(r"```\w*\n?", "", text)
    text = text.strip("`").strip()
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("//") or stripped.startswith("#"):
            continue
        if stripped.startswith(":") and " is " in stripped:
            continue
        if stripped in ("{", "}"):
            continue
        lines.append(line)
    return "\n".join(lines)


def call_llm(client, model, prompt, system=SYSTEM_PROMPT):
    """Call Claude API, return extracted p-code."""
    response = client.messages.create(
        model=model,
        max_tokens=500,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return extract_pcode(response.content[0].text)


def process_one(
    client, model, instr, constructor_line, comment,
    spec_text, sleigh_bin, work_dir, meta, max_retries,
):
    """Process one instruction: generate p-code, compile, retry.

    Returns (pcode | None, status, attempts, new_spec_text).
    """
    prompt = build_prompt(instr, constructor_line, meta)
    last_error = ""

    for attempt in range(1, max_retries + 2):
        if attempt == 1:
            user_msg = prompt
        else:
            user_msg = (
                f"{prompt}\n\nPrevious attempt:\n{pcode}\n\n"
                f"SLEIGH compiler error:\n{last_error}\n\n"
                f"Fix the p-code to resolve this error. Return ONLY the corrected statements."
            )

        pcode = call_llm(client, model, user_msg)

        if not pcode.strip():
            last_error = "Empty response from LLM"
            continue

        test_spec = replace_unimpl(spec_text, constructor_line, pcode, comment)
        success, error_output = compile_spec(test_spec, sleigh_bin, work_dir)

        if success:
            return pcode, "ok", attempt, test_spec

        last_error = error_output

    return None, "failed", max_retries + 1, spec_text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Fill p-code semantics into SLEIGH skeleton using LLM",
    )
    parser.add_argument("checkpoint", help="Path to checkpoint.json")
    parser.add_argument("output_dir", help="Output directory")
    parser.add_argument("--sleigh", required=True, help="Path to sleigh compiler binary")
    parser.add_argument("--model", default="claude-sonnet-4-6",
                        help="Claude model (default: claude-sonnet-4-6)")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Max retry attempts per instruction (default: 3)")
    parser.add_argument("--name", default="recovered",
                        help="Processor name (default: recovered)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoint: {args.checkpoint}")
    kb = load_kb(args.checkpoint)
    print(f"  Instructions: {len(kb['instructions'])}")
    print(f"  Registers: {len(kb['registers'])}")
    fm = kb["flag_model"]
    print(f"  Flag model: {', '.join(fm.flags) if fm else 'none'}")
    print(f"  Endianness: {kb['endianness']}")

    print("\nGenerating enhanced skeleton...")
    spec_text, constructors, meta = generate_enhanced_skeleton(kb)
    print(f"  Constructors: {len(constructors)}")
    print(f"  Subtables: {len(meta['subtable_map'])}")
    print(f"  Flag macros: {'yes' if fm and fm.flags else 'no'}")

    with tempfile.TemporaryDirectory() as work_dir:
        success, error = compile_spec(spec_text, args.sleigh, work_dir)
        if not success:
            print(f"\n  ERROR: Base skeleton doesn't compile:")
            for line in error.splitlines()[:10]:
                print(f"    {line}")
            (output_dir / f"{args.name}.slaspec").write_text(spec_text)
            sys.exit(1)
        print("  Base skeleton compiles OK")

    sorted_constructors = sorted(constructors, key=lambda pair: _sort_key(pair[0]))

    client = anthropic.Anthropic()
    print(f"\nProcessing {len(sorted_constructors)} constructors (model: {args.model})...")

    results = {"ok": 0, "failed": 0}
    total_calls = 0

    with tempfile.TemporaryDirectory() as work_dir:
        for instr, constructor_line in sorted_constructors:
            mnem = instr.mnemonic or "?"
            cat = instr.instr_category or "?"

            comment = ""
            for spec_line in spec_text.splitlines():
                if constructor_line in spec_line and "#" in spec_line:
                    comment = "#" + spec_line.split("#", 1)[1]
                    break

            pcode, status, attempts, spec_text = process_one(
                client, args.model, instr, constructor_line, comment,
                spec_text, args.sleigh, work_dir, meta, args.max_retries,
            )

            total_calls += attempts
            results[status] += 1

            if status == "ok":
                suffix = f", {attempts} attempts" if attempts > 1 else ""
                print(f"  OK  {mnem:<12s} ({cat}{suffix})")
            else:
                print(f"  FAIL {mnem:<12s} ({cat}, {attempts} attempts -> unimpl)")

    print(f"\nWriting output to {output_dir}/")

    slaspec_path = output_dir / f"{args.name}.slaspec"
    slaspec_path.write_text(spec_text)
    print(f"  {slaspec_path.name} ({len(spec_text)} bytes)")

    for name, gen in [("pspec", generate_pspec), ("cspec", generate_cspec), ("ldefs", generate_ldefs)]:
        (output_dir / f"{args.name}.{name}").write_text(gen(kb, args.name))

    with tempfile.TemporaryDirectory() as work_dir:
        success, _ = compile_spec(spec_text, args.sleigh, work_dir)

    filled = results["ok"]
    failed = results["failed"]
    total = filled + failed
    print(f"\n-- Summary --")
    print(f"  Filled:     {filled}/{total}")
    print(f"  Unimpl:     {failed}/{total}")
    print(f"  LLM calls:  {total_calls}")
    print(f"  Final spec: {'OK' if success else 'FAILED'}")


if __name__ == "__main__":
    main()
