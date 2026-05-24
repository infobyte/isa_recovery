#!/usr/bin/env python3
"""Generate a deterministic SLEIGH skeleton from a pipeline checkpoint.

CLI wrapper around isa_recovery.isatools.sleigh. All logic lives in the library.

Usage:
    python scripts/sleigh_skeleton.py <checkpoint_json> <output_dir> [--compile SLEIGH_BIN]
"""

import argparse
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "isa_recovery"))

from isatools.bank_partition import apply_bank_partition
from isatools.imm_decoding import apply_imm_decoding
from isatools.role_inference import apply_role_inference
from isatools.sleigh import (
    generate_cspec,
    generate_enhanced_skeleton,
    generate_ldefs,
    generate_pspec,
    load_kb,
)


def main():
    parser = argparse.ArgumentParser(
        description="Generate deterministic SLEIGH skeleton from checkpoint",
    )
    parser.add_argument("checkpoint", help="Path to checkpoint.json")
    parser.add_argument("output_dir", help="Output directory")
    parser.add_argument("--compile", metavar="SLEIGH_BIN",
                        help="Path to sleigh compiler binary")
    parser.add_argument("--name", default="recovered",
                        help="Processor name (default: recovered)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    proc_name = args.name

    print(f"Loading checkpoint: {args.checkpoint}")
    kb = load_kb(args.checkpoint)

    print(f"  Instructions: {len(kb['instructions'])}")
    print(f"  Registers: {len(kb['registers'])}")
    print(f"  Register file: {'yes' if kb['register_file'] else 'no'}")

    # Pre-SLEIGH passes — match what sleigh_generator.run_sleigh_generation
    # does so the standalone script produces the same output.
    kb = apply_imm_decoding(kb)
    corrections = kb.get("imm_decoding_corrections", [])
    print(f"  Imm decoding corrections: {len(corrections)}")
    for c in corrections[:5]:
        old = c["old"]
        new = c["new"]
        print(f"    {c['mnemonic']:8s} ({c['instruction_id']}) field={c['field']} "
              f"tag={c['encoding_type']}: "
              f"relative_to {old['relative_to']!r}→{new['relative_to']!r}, "
              f"scale {old['scale']!r}→{new['scale']!r}, "
              f"signed {old['signed']!r}→{new['signed']!r}")
    if len(corrections) > 5:
        print(f"    ... and {len(corrections) - 5} more")

    kb = apply_role_inference(kb)
    print(f"  Role inferences: {len(kb.get('role_inferences', []))} added "
          f"(fields, names, roles): {kb.get('role_inferences', [])[:5]}")
    print(f"  Role conflicts:  {len(kb.get('role_conflicts', []))}")
    print(f"  special_roles:   {dict(kb['register_file'].special_roles) if kb['register_file'] else '(no rf)'}")

    kb = apply_bank_partition(kb)
    print(f"  Banks: {list(kb.get('register_files', {}).keys())} "
          f"(primary: {kb.get('register_file_primary')})")

    fm = kb["flag_model"]
    print(f"  Flag model: {'yes (' + ', '.join(fm.flags) + ')' if fm else 'no'}")
    print(f"  Endianness: {kb['endianness']}")

    print("\nGenerating SLEIGH skeleton...")
    # Use the enhanced skeleton — it matches what the pipeline agent
    # emits (includes flag macros + branch subtables), so the .slaspec
    # this script writes is byte-comparable with the pipeline's output.
    # We ignore the extra (constructors, meta) tuple entries.
    spec, _constructors, _meta = generate_enhanced_skeleton(kb)

    slaspec_path = output_dir / f"{proc_name}.slaspec"
    slaspec_path.write_text(spec)
    constructor_count = sum(1 for line in spec.splitlines() if line.startswith(":"))
    print(f"  Written: {slaspec_path} ({len(spec)} bytes)")
    print(f"  Constructors: {constructor_count}")

    for name, gen in [("pspec", generate_pspec), ("cspec", generate_cspec), ("ldefs", generate_ldefs)]:
        path = output_dir / f"{proc_name}.{name}"
        path.write_text(gen(kb, proc_name))
        print(f"  Written: {path}")

    if args.compile:
        print(f"\nCompiling with: {args.compile}")
        sla_path = slaspec_path.with_suffix(".sla")
        # Remove any stale .sla so the existence check below is meaningful.
        if sla_path.exists():
            sla_path.unlink()
        result = subprocess.run(
            [args.compile, str(slaspec_path)],
            capture_output=True, text=True, timeout=60,
        )
        output = (result.stdout + "\n" + result.stderr).strip()
        # Success signal: SLEIGH wrote the .sla artefact. Don't grep for
        # "ERROR" — Ghidra plugins emit benign "Module manifest file
        # error" warnings on startup that pollute stderr.
        if result.returncode == 0 and sla_path.exists():
            print(f"  SUCCESS — compiled to {sla_path}")
            print(f"  .sla size: {sla_path.stat().st_size} bytes")
        else:
            print("  FAILED:")
            for line in output.splitlines():
                print(f"    {line}")
            sys.exit(1)
    else:
        print("\n  (use --compile to verify with SLEIGH compiler)")

    instructions = kb["instructions"]
    categories = defaultdict(int)
    for i in instructions:
        categories[i.instr_category or "unknown"] += 1

    print(f"\n── Summary ──")
    print(f"  All {constructor_count} constructors use 'unimpl' (no semantics)")
    print(f"  Categories: {dict(categories)}")
    print(f"  Semantics available: {sum(1 for i in instructions if i.semantic)}/{len(instructions)}")
    print(f"  Branch info available: {sum(1 for i in instructions if i.branch_info)}/{len(instructions)}")
    print(f"  Affects flags: {sum(1 for i in instructions if i.affects_flags)}/{len(instructions)}")


if __name__ == "__main__":
    main()
