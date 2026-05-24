#!/usr/bin/env python3
"""Offline harness for cluster sub-splitting.

Runs the production ``isatools.cluster_subsplit`` pass on a bootstrap
clusters JSON file and reports what it would do, optionally evaluating
against pipeline ground truth (the ``status='split'`` entries in a
checkpoint).

This script is for research and validation. The same logic runs in the
pipeline automatically (see ``agents/bootstrap.py``).

Usage:
    python scripts/predict_splits.py <clusters.json> --checkpoint <ckpt.json>
        [--threshold 0.8] [--max-leaves 4] [--no-approach1] [--no-approach2]
        [--include-singletons] [--show-residuals] [--output OUT.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the project's isa_recovery package is importable when run from
# anywhere.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "isa_recovery"))

from agents.models import Cluster, ClusterMember, ClusterStatus
from isatools.cluster_subsplit import SubSplitConfig, subsplit_clusters
from isatools.length_encoding import LengthEncoding, SizeRule, WordConstraint


# ────────────────────────────────────────────────────────────────────────
# JSON loaders
# ────────────────────────────────────────────────────────────────────────


def _load_clusters(path: str) -> tuple[list[Cluster], dict]:
    """Load a bootstrap clusters JSON file (the format produced by
    ``scripts/cluster.py``) and convert to ``Cluster`` objects.
    """
    with open(path) as f:
        doc = json.load(f)
    clusters: list[Cluster] = []
    for raw in doc["clusters"]:
        members = [
            ClusterMember(
                address=int(m["address"], 16) if isinstance(m["address"], str) else m["address"],
                raw_bytes=bytes.fromhex(m["bytes"]),
                text=m["text"],
                bits=m["bits"],
                tokens=m.get("tokens", []),
            )
            for m in raw["members"]
        ]
        clusters.append(
            Cluster(
                id=raw["id"],
                size=raw["size"],
                type_pattern=tuple(raw["type_pattern"]),
                bit_mask=raw["bit_mask"],
                member_count=raw["member_count"],
                members=members,
                status=ClusterStatus.PENDING,
            )
        )
    return clusters, doc


def _load_length_encoding(checkpoint_path: str) -> LengthEncoding:
    """Pull the discovered length-encoding rules out of a checkpoint."""
    with open(checkpoint_path) as f:
        cp = json.load(f)
    trait = cp["knowledge"]["trait:length_encoding"]["value"]
    rules = tuple(
        SizeRule(
            constraints=tuple(
                WordConstraint(c["word_offset"], c["mask"], c["value"])
                for c in r["constraints"]
            ),
            size=r["size"],
        )
        for r in trait["rules"]
    )
    return LengthEncoding(
        word_size=trait["word_size"],
        endianness=trait["endianness"],
        observed_sizes=tuple(trait["observed_sizes"]),
        rules=rules,
        confidence=1.0,
        n_examined=trait.get("n_examined", 0),
    )


# ────────────────────────────────────────────────────────────────────────
# Evaluation
# ────────────────────────────────────────────────────────────────────────


def _evaluate(
    original_clusters: list[Cluster],
    output_clusters: list[Cluster],
    checkpoint_path: str,
) -> dict:
    """Compare predicted splits to pipeline ground truth (cluster status)."""
    from collections import defaultdict

    with open(checkpoint_path) as f:
        cp = json.load(f)
    status = cp.get("cluster_statuses", {})

    addr_to_orig: dict[int, str] = {}
    for c in original_clusters:
        for m in c.members:
            addr_to_orig[m.address] = c.id

    orig_to_outputs: dict[str, set[str]] = defaultdict(set)
    for c in output_clusters:
        for m in c.members:
            orig = addr_to_orig.get(m.address)
            if orig is not None:
                orig_to_outputs[orig].add(c.id)

    predicted_split_ids = {
        oid for oid, outs in orig_to_outputs.items() if len(outs) > 1
    }

    actual_splits = {cid for cid, st in status.items() if st == "split"}
    actual_done = {cid for cid, st in status.items() if st == "done"}
    actual_pending = {cid for cid, st in status.items() if st == "pending"}
    input_ids = {c.id for c in original_clusters}

    bootstrap_splits = actual_splits & input_ids
    bootstrap_done = actual_done & input_ids
    bootstrap_pending = actual_pending & input_ids

    tp = predicted_split_ids & bootstrap_splits
    fn = bootstrap_splits - predicted_split_ids
    fp_done = predicted_split_ids & bootstrap_done
    tn = bootstrap_done - predicted_split_ids
    fp_pending = predicted_split_ids & bootstrap_pending

    return {
        "bootstrap_clusters_total": len(input_ids),
        "ground_truth": {
            "split": len(bootstrap_splits),
            "done": len(bootstrap_done),
            "pending": len(bootstrap_pending),
        },
        "predicted_split_count": len(predicted_split_ids),
        "tp": sorted(tp),
        "fn": sorted(fn),
        "fp_done": sorted(fp_done),
        "tn": sorted(tn),
        "fp_pending_count": len(fp_pending),
        "recall_vs_splits": (
            len(tp) / (len(tp) + len(fn)) if (len(tp) + len(fn)) else None
        ),
        "precision_among_processed": (
            len(tp) / (len(tp) + len(fp_done))
            if (len(tp) + len(fp_done))
            else None
        ),
    }


# ────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("clusters", help="bootstrap clusters JSON (e.g. clusters_le.json)")
    p.add_argument(
        "--checkpoint",
        required=True,
        help="pipeline checkpoint JSON (for length-encoding rules and ground truth)",
    )
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--max-leaves", type=int, default=4, help="0 to disable")
    p.add_argument("--no-approach1", action="store_true")
    p.add_argument("--no-approach2", action="store_true")
    p.add_argument("--include-singletons", action="store_true")
    p.add_argument(
        "--no-pre-dedup",
        action="store_true",
        help="disable pre-split mask dedup (default: enabled)",
    )
    p.add_argument(
        "--enable-post-dedup",
        action="store_true",
        help="enable post-split mask dedup (default: disabled — unsafe)",
    )
    p.add_argument("--show-residuals", action="store_true")
    p.add_argument("--output", help="write resulting clusters JSON here")
    p.add_argument("--report", help="write full diagnostic report JSON here")
    args = p.parse_args()

    clusters, source_doc = _load_clusters(args.clusters)
    encoding = _load_length_encoding(args.checkpoint)

    print(f"Loaded {len(clusters)} bootstrap clusters from {args.clusters}")
    print(
        f"Length encoding: word_size={encoding.word_size}B, "
        f"endianness={encoding.endianness}, {len(encoding.rules)} rules"
    )

    config = SubSplitConfig(
        enabled=True,
        enable_approach1=not args.no_approach1,
        enable_approach2=not args.no_approach2,
        statistical_threshold=args.threshold,
        contiguous_only=not args.include_singletons,
        max_leaves=args.max_leaves if args.max_leaves > 0 else None,
        enable_pre_split_dedup=not args.no_pre_dedup,
        enable_post_split_dedup=args.enable_post_dedup,
    )
    new_clusters, report = subsplit_clusters(clusters, encoding, config)

    print("\n=== Free rule bits per size (Approach 1) ===")
    for s, bits in sorted(report.free_rule_bits_per_size.items()):
        print(f"  size={s}B: {bits}")

    print(
        f"\n=== Statistical opcode region "
        f"(Approach 2, threshold={args.threshold}) ==="
    )
    for s, bits in sorted(report.statistical_opcode_regions.items()):
        print(f"  size={s}B ({len(bits)} bits): {bits}")

    splits_a1 = sum(
        1 for d in report.decisions if d.n_leaves > 1 and d.approach1_hw0_bits
    )
    splits_a2 = sum(
        1
        for d in report.decisions
        if d.n_leaves > 1 and d.approach2_full_bits and not d.approach1_hw0_bits
    )
    gated = sum(1 for d in report.decisions if d.gated_by_max_leaves)
    unchanged = sum(1 for d in report.decisions if d.n_leaves == 1 and not d.gated_by_max_leaves)

    print("\n=== Splitting summary ===")
    print(f"  input clusters       : {report.input_cluster_count}")
    print(f"  output clusters      : {report.output_cluster_count}")
    print(f"  split by approach 1  : {splits_a1}")
    print(f"  split by approach 2  : {splits_a2} (additional, beyond approach 1)")
    print(f"  unchanged            : {unchanged}")
    print(f"  gated by max_leaves={config.max_leaves}: {gated}")
    print(f"  pre-split dedup groups : {len(report.pre_split_dedup)}")
    print(f"  post-split dedup groups: {len(report.post_split_dedup)}")

    eval_res = _evaluate(clusters, new_clusters, args.checkpoint)
    print("\n=== Evaluation vs pipeline ground truth ===")
    print(f"  bootstrap clusters       : {eval_res['bootstrap_clusters_total']}")
    print(f"  actually split (truth)   : {eval_res['ground_truth']['split']}")
    print(f"  actually done (truth)    : {eval_res['ground_truth']['done']}")
    print(f"  actually pending         : {eval_res['ground_truth']['pending']}")
    print(f"  predicted split          : {eval_res['predicted_split_count']}")
    print(f"  TP                       : {len(eval_res['tp'])}")
    print(f"  FN  (missed splits)      : {len(eval_res['fn'])}")
    print(f"  FP among done            : {len(eval_res['fp_done'])}")
    print(f"  FP among pending         : {eval_res['fp_pending_count']} (not counted)")
    r = eval_res["recall_vs_splits"]
    pr = eval_res["precision_among_processed"]
    if r is not None:
        print(f"  recall vs known splits   : {r:.1%}")
    if pr is not None:
        print(f"  precision among processed: {pr:.1%}")

    if args.show_residuals:
        print("\n=== False negatives (real splits we missed) ===")
        for cid in eval_res["fn"]:
            print(f"  {cid}")
        print("\n=== False positives among done ===")
        for cid in eval_res["fp_done"]:
            print(f"  {cid}")

    if args.output:
        out_doc = dict(source_doc)
        out_doc["clusters"] = [
            {
                "id": c.id,
                "size": c.size,
                "type_pattern": list(c.type_pattern),
                "bit_mask": c.bit_mask,
                "member_count": c.member_count,
                "members": [
                    {
                        "address": hex(m.address) if isinstance(m.address, int) else m.address,
                        "bytes": m.raw_bytes.hex(),
                        "text": m.text,
                        "bits": m.bits,
                        "tokens": m.tokens,
                    }
                    for m in c.members
                ],
            }
            for c in new_clusters
        ]
        out_doc["total_clusters"] = len(new_clusters)
        with open(args.output, "w") as f:
            json.dump(out_doc, f, indent=2)
        print(f"\nWrote {len(new_clusters)} clusters → {args.output}")

    if args.report:
        with open(args.report, "w") as f:
            json.dump(
                {"report": report.to_dict(), "evaluation": eval_res}, f, indent=2
            )
        print(f"Wrote full report → {args.report}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
