#!/usr/bin/env python3
"""Build a synthetic resumable snapshot for end-to-end BI testing.

Runs the standard bootstrap (including cluster_subsplit) on the real
firmware, then marks every cluster as ``done`` except a curated set that
exercises distinct BI phases. The user resumes the pipeline against the
resulting checkpoint with ``--resume`` and the supervisor will hand only
the curated clusters through TI / BI / KM / SLEIGH.

No firmware mutation, no sample trimming — each curated cluster keeps
its full membership so the BI sees production-scale data.

Usage:
    python scripts/build_synthetic_snapshot.py \\
        --config integration_tests/pi32v2/config.yaml \\
        --assembly integration_tests/pi32v2/firmware.asm \\
        --output-dir integration_tests/pi32v2/output_synthetic \\
        [--targets <comma-sep-cluster-ids>]
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

# Make `agents.*` importable when run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "isa_recovery"))


# Default curated targets for pi32v2 — one per BI phase.
DEFAULT_PI32V2_TARGETS = [
    # Phase 1 + simple Phase 2: branch with linear signed offset, 4B.
    "c_4b_012",
    # Phase 2 single: tiny signed branch in 2B.
    "c_2b_004",
    # Phase 2.5 (imm_recovery, mantissa-shift): 32-bit AND-mask in
    # one instruction. Parent cluster preserved by subsplit.
    "c_4b_106",
    # Phase 2.5 post-subsplit variant of mantissa-shift family.
    "c_4b_361_b25v1_b26v0",
    # Phase 2.7 (MOD discriminator): ldrb / ldrh share a token shape
    # with 'b' or 'h' selecting IMM1's scale.
    "c_2b_032",
    # Phase 3 (structural pollution NOT caught by subsplit):
    # `r1 += imm` mixes with `r1 += r2`.
    "c_2b_008",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True,
                    help="path to pi32v2 config.yaml")
    ap.add_argument("--assembly", required=True,
                    help="path to firmware.asm (overrides config's assembly_path)")
    ap.add_argument("--output-dir", required=True,
                    help="destination output dir for the snapshot")
    ap.add_argument("--targets", default=None,
                    help="comma-separated cluster IDs to keep pending; "
                         "defaults to the curated pi32v2 set")
    args = ap.parse_args()

    from agents.config import load_config
    from agents.bootstrap import bootstrap_node
    from agents.checkpoint import save_checkpoint
    from agents.models import ClusterStatus

    cfg = copy.deepcopy(load_config(args.config))
    cfg.project.assembly_path = args.assembly
    cfg.logging.output_dir = args.output_dir

    targets = (
        args.targets.split(",") if args.targets
        else list(DEFAULT_PI32V2_TARGETS)
    )
    targets_set = set(t.strip() for t in targets)

    print(f"running bootstrap (with subsplit) on {args.assembly} …")
    state = bootstrap_node(cfg, resume_data=None)
    print(f"  bootstrap produced {len(state['clusters'])} clusters")

    # Validate every target exists.
    missing = [t for t in targets_set if t not in state["clusters"]]
    if missing:
        print(f"  ERROR: target clusters missing from bootstrap: {missing}")
        sys.exit(1)

    # Drop every cluster NOT in the curated targets. The synthetic
    # snapshot uses `_synthetic_subset: true` to tell resume to keep
    # only the listed clusters — no "done" markers needed for the rest.
    state["clusters"] = {
        cid: cluster for cid, cluster in state["clusters"].items()
        if cid in targets_set
    }
    n_pending = 0
    for cid, cluster in state["clusters"].items():
        cluster.status = ClusterStatus.PENDING
        n_pending += 1
    print(f"  dropped non-target clusters; kept {n_pending} PENDING")
    print(f"  curated targets: {sorted(targets_set)}")
    print(f"  total samples kept under pending: "
          f"{sum(state['clusters'][t].member_count for t in targets_set)}")

    # Reset pipeline scalars so the supervisor doesn't immediately
    # terminate on a stale "all-done" verdict.
    state["iteration"] = 0
    state["coverage"] = 0.0
    state["supervisor_decision"] = "continue"
    state["iteration_summaries"] = []
    state["text_analyses"] = {}
    state["bit_mappings"] = {}
    # Strip any pre-existing instruction:* entries — bootstrap can seed
    # `trait:` and `register:` entries; those stay. Curated clusters
    # produce their own InstructionEntry on the first pipeline iteration.
    kept_knowledge = {}
    for k, v in state.get("knowledge", {}).items():
        if isinstance(v, dict):
            category = v.get("category")
        else:
            category = getattr(v, "category", None)
            if hasattr(category, "value"):
                category = category.value
        if category != "instruction":
            kept_knowledge[k] = v
    state["knowledge"] = kept_knowledge
    state["token_usage"] = {}

    # Drop priority overrides so the supervisor picks freely from
    # whichever pending cluster the queue surfaces first.
    state.pop("priority_clusters", None)

    # Sentinel: tells `agents/bootstrap.py:bootstrap_node` (resume path)
    # to keep only clusters listed in `cluster_statuses` and drop
    # everything else. Without this, missing IDs default to PENDING and
    # the snapshot's purpose is defeated.
    state["_synthetic_subset"] = True

    save_checkpoint(state, args.output_dir)
    print(f"\nwrote snapshot to {args.output_dir}/checkpoint.json")
    print()
    print(f"To resume:")
    print(f"  python isa_recovery/main.py --config {args.config} "
          f"--resume --headless")
    print(f"(or update the config's output_dir to point at "
          f"{args.output_dir})")


if __name__ == "__main__":
    main()
