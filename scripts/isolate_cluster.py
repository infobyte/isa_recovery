#!/usr/bin/env python3
"""Create a filtered checkpoint that re-runs the pipeline on selected clusters.

Bootstrap re-builds all clusters from objdump on every run; the checkpoint
only carries per-cluster STATE (status, text_analyses, bit_mappings, knowledge).
By marking every cluster DONE except the targets — and clearing each target's
intermediate state — `--resume` will run the pipeline on just those clusters
end-to-end, useful for testing a new behavior on real clusters without paying
for a full pipeline run.

Usage:
    python scripts/isolate_cluster.py <input_output_dir> <output_dir> <cluster_id> [<cluster_id> ...]

Examples:
    # single target
    python scripts/isolate_cluster.py \\
        integration_tests/pi32v2/output \\
        integration_tests/pi32v2/output_test_c2b032 \\
        c_2b_032

    # multiple targets
    python scripts/isolate_cluster.py \\
        integration_tests/pi32v2/output \\
        integration_tests/pi32v2/output_test_movs_bne \\
        c_2b_015 c_4b_010

After running, edit your config to point output_dir at the new dir, then:
    python main.py --config <config.yaml> --resume
"""
import argparse
import json
import shutil
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", help="source output dir with checkpoint.json")
    parser.add_argument("output_dir", help="destination dir (will be overwritten)")
    parser.add_argument(
        "cluster_id", nargs="+",
        help="cluster(s) to isolate (e.g. c_2b_032 c_4b_010)",
    )
    args = parser.parse_args()

    src = Path(args.input_dir)
    dst = Path(args.output_dir)
    targets: set[str] = set(args.cluster_id)

    src_ckpt = src / "checkpoint.json"
    if not src_ckpt.exists():
        print(f"error: {src_ckpt} not found", file=sys.stderr)
        sys.exit(1)

    if dst.exists():
        print(f"clearing existing {dst}")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    with open(src_ckpt) as f:
        ckpt = json.load(f)

    def belongs_to_target(other_cid: str) -> bool:
        """True iff `other_cid` is one of the targets or a sub-cluster of one
        (sub-cluster IDs use `<parent>_b<bit>v<val>` / `<parent>_<FIELD>v<val>`
        patterns, so we match by the same separator prefix)."""
        if other_cid in targets:
            return True
        for cid in targets:
            if other_cid.startswith(f"{cid}_"):
                return True
        return False

    # 1. Mark every non-target cluster's status as DONE. Drop target
    #    entries (and sub-clusters of targets) so bootstrap leaves them
    #    PENDING.
    cluster_statuses = ckpt.get("cluster_statuses", {})
    new_statuses = {}
    for other_cid in cluster_statuses:
        if belongs_to_target(other_cid):
            continue
        new_statuses[other_cid] = "done"
    ckpt["cluster_statuses"] = new_statuses
    print(
        f"  marked {len(new_statuses)} non-target clusters as DONE; "
        f"{len(targets)} target(s) left PENDING: {sorted(targets)}"
    )

    # 2. Clear each target's intermediate artifacts so it re-runs fresh.
    def matches_target_key(key: str, prefix: str) -> bool:
        for cid in targets:
            if key == f"{prefix}{cid}" or key.startswith(f"{prefix}{cid}_"):
                return True
        return False

    tas = ckpt.get("text_analyses", {})
    if isinstance(tas, dict):
        cleared = [k for k in tas if matches_target_key(k, "ta_")]
        for k in cleared:
            tas.pop(k)
        if cleared:
            print(f"  cleared text_analyses: {sorted(cleared)}")

    bms = ckpt.get("bit_mappings", {})
    if isinstance(bms, dict):
        cleared = [k for k in bms if matches_target_key(k, "bm_")]
        for k in cleared:
            bms.pop(k)
        if cleared:
            print(f"  cleared bit_mappings: {sorted(cleared)}")

    # 3. Clear knowledge entries derived from any target cluster.
    #    Per-instruction entries are id'd `instruction:<cluster_id>` and
    #    `instruction:<cluster_id>:<variant>`. Don't touch other knowledge
    #    (registers, register_files, traits, addressing_modes).
    knowledge = ckpt.get("knowledge", {})
    if isinstance(knowledge, dict):
        cleared = []
        for k in list(knowledge.keys()):
            for cid in targets:
                if (k == f"instruction:{cid}"
                        or k.startswith(f"instruction:{cid}:")
                        or k.startswith(f"instruction:{cid}_")):
                    cleared.append(k)
                    break
        for k in cleared:
            knowledge.pop(k)
        if cleared:
            print(f"  cleared knowledge entries:")
            for k in sorted(cleared):
                print(f"    {k}")

    # 4. Reset coverage and iteration counters so the supervisor doesn't
    #    immediately terminate on the resume.
    ckpt["coverage"] = 0.0
    ckpt["supervisor_decision"] = "continue"

    # 5. Reset token usage so this run's LLM cost is measured cleanly.
    ckpt["token_usage"] = {}

    # 6. Clear iteration summaries (they belonged to the prior run).
    ckpt["iteration_summaries"] = []

    # Save.
    dst_ckpt = dst / "checkpoint.json"
    with open(dst_ckpt, "w") as f:
        json.dump(ckpt, f, indent=2, default=str)
    print(f"\nwrote {dst_ckpt}")
    print(f"now run:")
    print(f"  python main.py --config <config> --resume   # with output_dir → {dst}")


if __name__ == "__main__":
    main()
