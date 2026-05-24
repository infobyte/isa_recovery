#!/usr/bin/env python3
"""Set the priority_clusters list in an existing checkpoint, in place.

The pipeline's `bootstrap.next_cluster()` reads `priority_clusters`
from the resumed state; when non-empty AND any of its members are
still PENDING, the scheduler picks ONLY from that subset. Once every
priority cluster has been processed (DONE / hypothesis / SPLIT), it
falls back to the normal pick-by-member-count selection over the
remaining PENDING clusters.

Use this script before `--resume` to focus the pipeline on a curated
list (e.g. function-detection-critical clusters after a fix that's
expected to unlock them) without losing the ability to process the
rest of the queue afterwards.

Usage:
    python scripts/set_priority.py <output_dir> <cluster_id> [<cluster_id> ...]
                                   [--backup]
    python scripts/set_priority.py <output_dir> --clear [--backup]

Examples:
    # Focus on function-detection clusters first
    python scripts/set_priority.py integration_tests/pi32v2/output \
        c_4b_235_b25v0_b26v0 c_2b_046 c_2b_053 \
        c_2b_094 c_2b_095 c_2b_038

    # Clear priority queue (resume reverts to normal scheduling)
    python scripts/set_priority.py integration_tests/pi32v2/output --clear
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
        "cluster_id", nargs="*",
        help="cluster(s) to set as priority (one or more IDs)",
    )
    parser.add_argument(
        "--clear", action="store_true",
        help="clear priority_clusters from the checkpoint",
    )
    parser.add_argument(
        "--backup", action="store_true",
        help="write checkpoint.json.bak before modifying",
    )
    args = parser.parse_args()

    if not args.clear and not args.cluster_id:
        parser.error("must specify --clear or at least one cluster_id")
    if args.clear and args.cluster_id:
        parser.error("--clear cannot be combined with cluster IDs")

    out = Path(args.output_dir)
    ckpt_path = out / "checkpoint.json"
    if not ckpt_path.exists():
        print(f"error: {ckpt_path} not found", file=sys.stderr)
        sys.exit(1)

    if args.backup:
        bak = ckpt_path.with_suffix(".json.bak")
        shutil.copy(ckpt_path, bak)
        print(f"  backup → {bak}")

    with open(ckpt_path) as f:
        ck = json.load(f)

    cs = ck.get("cluster_statuses", {})

    if args.clear:
        if "priority_clusters" in ck:
            old = ck.pop("priority_clusters")
            print(f"cleared priority_clusters (was {len(old)} entries)")
        else:
            print("priority_clusters already empty — nothing to clear")
    else:
        priority = sorted(set(args.cluster_id))
        ck["priority_clusters"] = priority
        # Warn about anything that looks structurally suspicious so the
        # user catches typos / stale IDs before resuming.
        unknown = [c for c in priority if c not in cs]
        already_done = [c for c in priority if cs.get(c) == "done"]
        print(f"set priority_clusters to {len(priority)} cluster(s):")
        for cid in priority:
            tag = ""
            if cid in already_done:
                tag = "  ← already DONE; will be skipped unless reset"
            elif cid in unknown:
                tag = "  ← not in cluster_statuses (will fall back to PENDING after bootstrap)"
            print(f"  {cid}{tag}")
        if already_done:
            print()
            print(f"NOTE: {len(already_done)} cluster(s) are already DONE. They won't be")
            print("      re-analyzed unless you also run `reset_cluster.py` on them first.")

    with open(ckpt_path, "w") as f:
        json.dump(ck, f, indent=2, default=str)
    print(f"\nwrote {ckpt_path}")
    if not args.clear:
        print("now run with --resume to process priority clusters first")


if __name__ == "__main__":
    main()
