#!/usr/bin/env python3
"""Remove one or more clusters' analysis state from an existing checkpoint, in place.

Unlike `isolate_cluster.py` (which marks every other cluster DONE so the
pipeline ONLY processes the targets), this script just deletes the target
clusters' intermediate state — text_analyses, bit_mappings, derived
knowledge entries, and their cluster_statuses entry. Every other cluster
keeps its existing status. When you `--resume`, the pipeline picks up the
existing snapshot with the targets now PENDING and re-analyzes them from
zero, while previously-DONE clusters stay DONE.

This is the workflow when you want to re-test pipeline changes against
specific clusters without losing the rest of the run's results.

By default, modifies the checkpoint IN PLACE. Pass `--backup` to also
write a `.bak` copy before modifying.

Usage:
    python scripts/reset_cluster.py <output_dir> <cluster_id> [<cluster_id> ...] [--backup]

Examples:
    python scripts/reset_cluster.py integration_tests/pi32v2/output c_2b_032
    python scripts/reset_cluster.py integration_tests/pi32v2/output c_4b_106 c_4b_223 c_4b_001
"""
import argparse
import json
import shutil
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", help="output dir containing checkpoint.json")
    parser.add_argument(
        "cluster_id", nargs="+",
        help="cluster(s) to reset (e.g. c_2b_032 c_4b_106 c_4b_223)",
    )
    parser.add_argument(
        "--backup", action="store_true",
        help="write checkpoint.json.bak before modifying",
    )
    args = parser.parse_args()

    out = Path(args.output_dir)
    targets: list[str] = list(args.cluster_id)
    ckpt_path = out / "checkpoint.json"
    if not ckpt_path.exists():
        print(f"error: {ckpt_path} not found", file=sys.stderr)
        sys.exit(1)

    if args.backup:
        bak = ckpt_path.with_suffix(".json.bak")
        shutil.copy(ckpt_path, bak)
        print(f"  backup → {bak}")

    with open(ckpt_path) as f:
        ckpt = json.load(f)

    # Match patterns per target cluster: target itself, sub-cluster
    # bit-splits (`<cid>_b<bit>v<val>`), sub-cluster field-splits
    # (`<cid>_<FIELD>v<val>`), and KM instruction-splits
    # (`instruction:<cid>:<variant>`). A key matches if any target
    # prefixes it.
    def matches_any(key: str) -> bool:
        return any(
            key == cid or key.startswith(f"{cid}_") or key.startswith(f"{cid}:")
            for cid in targets
        )

    # 1. cluster_statuses — remove the targets and all their descendants
    #    so bootstrap leaves them at default PENDING.
    cs = ckpt.get("cluster_statuses", {})
    removed_statuses = []
    for k in list(cs.keys()):
        if matches_any(k):
            cs.pop(k)
            removed_statuses.append(k)
    if removed_statuses:
        print(f"  removed {len(removed_statuses)} cluster_statuses: {removed_statuses}")

    # 2. text_analyses — keyed by `ta_<cluster_id>`.
    tas = ckpt.get("text_analyses", {})
    removed_tas = []
    for k in list(tas.keys()):
        if k.startswith("ta_") and matches_any(k[3:]):
            tas.pop(k)
            removed_tas.append(k)
    if removed_tas:
        print(f"  removed {len(removed_tas)} text_analyses: {removed_tas}")

    # 3. bit_mappings — keyed by `bm_<cluster_id>`.
    bms = ckpt.get("bit_mappings", {})
    removed_bms = []
    for k in list(bms.keys()):
        if k.startswith("bm_") and matches_any(k[3:]):
            bms.pop(k)
            removed_bms.append(k)
    if removed_bms:
        print(f"  removed {len(removed_bms)} bit_mappings: {removed_bms}")

    # 4. knowledge entries — remove instruction:<cluster_id> + all
    #    variants/children. Don't touch other knowledge (registers,
    #    register_files, traits, addressing_modes — these are
    #    cross-cluster and shouldn't be invalidated by resetting one
    #    cluster).
    kn = ckpt.get("knowledge", {})
    removed_kn = []
    for k in list(kn.keys()):
        if not k.startswith("instruction:"):
            continue
        rest = k.split("instruction:", 1)[1]
        if matches_any(rest):
            kn.pop(k)
            removed_kn.append(k)
    if removed_kn:
        print(f"  removed {len(removed_kn)} knowledge entries:")
        for k in removed_kn:
            print(f"    {k}")

    # 5. iteration_summaries — leave alone (historical record of past
    #    iterations isn't invalidated by resetting clusters).
    # 6. coverage / iteration / supervisor_decision — leave alone so the
    #    pipeline keeps its progress context.

    if not (removed_statuses or removed_tas or removed_bms or removed_kn):
        print(f"  nothing to remove — none of {targets!r} have analysis state in this checkpoint")
        return

    # Write back in place.
    with open(ckpt_path, "w") as f:
        json.dump(ckpt, f, indent=2, default=str)
    print(f"\nwrote {ckpt_path} (in place)")
    print(f"now run with --resume to re-analyze {len(targets)} cluster(s): {targets}")


if __name__ == "__main__":
    main()
