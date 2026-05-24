#!/usr/bin/env python3
"""Verify the bank-partition fix against an existing checkpoint.

Regenerates the SLEIGH skeleton from a pipeline checkpoint — running
apply_bank_partition before generate_enhanced_skeleton — and invokes
the Ghidra SLEIGH compiler to confirm the skeleton compiles cleanly.

No LLM calls. Pure deterministic verification.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

# Make isa_recovery importable when run from repo root.
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "isa_recovery"))

from isatools.bank_partition import apply_bank_partition  # noqa: E402
from isatools.sleigh import (  # noqa: E402
    compile_spec,
    generate_enhanced_skeleton,
    load_kb_from_knowledge,
)


DEFAULT_CHECKPOINT = (
    REPO / "integration_tests" / "mips" / "output" / "checkpoint.json"
)
DEFAULT_SLEIGH_BIN = Path(
    "/Applications/Ghidra.app/Contents/Resources/ghidra_12.0.2_PUBLIC/"
    "Ghidra/Features/Decompiler/os/mac_arm_64/sleigh"
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--sleigh-bin", type=Path, default=DEFAULT_SLEIGH_BIN)
    p.add_argument("--out", type=Path, default=None,
                   help="Where to write the generated .slaspec for inspection")
    args = p.parse_args()

    if not args.checkpoint.is_file():
        print(f"checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 2
    if not args.sleigh_bin.is_file():
        print(f"sleigh binary not found: {args.sleigh_bin}", file=sys.stderr)
        return 2

    with args.checkpoint.open() as fh:
        cp = json.load(fh)
    kb = load_kb_from_knowledge(cp.get("knowledge", {}))

    # Pre-SLEIGH bank partition — the fix under test.
    kb = apply_bank_partition(kb)

    # Report what the partition decided.
    files = kb.get("register_files") or {}
    primary = kb.get("register_file_primary")
    print(f"Banks: {len(files)}  primary={primary}")
    for label, rf in sorted(files.items(), key=lambda kv: (-kv[1].register_count, kv[0])):
        flag = " (primary)" if label == primary else ""
        present = [n for n in rf.registers if not n.startswith("_")]
        print(f"  <{label}>{flag}  register_count={rf.register_count}  "
              f"names={present[:8]}{'…' if len(present) > 8 else ''}")

    # Generate skeleton.
    spec_text, constructors, _meta = generate_enhanced_skeleton(kb)
    print(f"\nSkeleton: {len(constructors)} constructors, {len(spec_text)} bytes")

    if args.out is not None:
        args.out.write_text(spec_text)
        print(f"  wrote {args.out}")

    # Compile.
    with tempfile.TemporaryDirectory() as work_dir:
        ok, errors = compile_spec(spec_text, str(args.sleigh_bin), work_dir)
    if ok:
        print("\nCOMPILE: ok")
        return 0
    print("\nCOMPILE: FAILED")
    # Show only the first few error lines to keep the output short.
    for line in errors.splitlines()[:20]:
        print(f"  {line}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
