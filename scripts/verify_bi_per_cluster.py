#!/usr/bin/env python3
"""Re-run the deterministic Bit Interpreter on every analyzed cluster
in a checkpoint and report what changed vs. the stored BitMapping.

The BI is fully deterministic post-imm_recovery integration, so this
runs no LLM calls (no API key required). For each non-pending cluster:

  1. Reconstruct the cluster's members from the firmware assembly.
  2. Load the stored TextAnalysis from the checkpoint.
  3. Run `_resolve_fields_deterministic` (Phase 1 + 2 + 2.5 + 3 + 3.5).
  4. Diff the new fields/encodings against the stored BitMapping.

Output: a per-cluster table of differences + an aggregate summary
classifying clusters as IDENTICAL / IMM_RECOVERY_WIN / SHAPE_CHANGED /
SPLIT_HINT_ADDED / etc.

Usage:
    python scripts/verify_bi_per_cluster.py <checkpoint.json> <firmware.asm>
                                            [--endianness little|big]
                                            [--cluster <cluster_id>]
                                            [--show-equal]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Make `agents` etc. importable when run from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "isa_recovery"))


def reconstruct_clusters(firmware_path: str, endianness: str) -> dict:
    """Bootstrap clusters from firmware.asm. Returns {cluster_id: Cluster}."""
    from isatools.binary_utils import parse_objdump  # noqa
    from isatools.bootstrap import cluster_instructions, tokenize_minimal
    from agents.models import Cluster as PipelineCluster, ClusterMember

    instrs = parse_objdump(firmware_path)
    raw_clusters = cluster_instructions(instrs, endianness)

    size_counters: dict[int, int] = {}
    clusters: dict = {}
    for raw in raw_clusters:
        if not raw:
            continue
        size = len(bytes.fromhex(raw[0]["bytes"]))
        idx = size_counters.get(size, 0)
        size_counters[size] = idx + 1
        cid = f"c_{size}b_{idx:03d}"
        members = [
            ClusterMember(
                address=int(m["address"], 16) if isinstance(m["address"], str)
                        else m["address"],
                raw_bytes=bytes.fromhex(m["bytes"]),
                text=m["text"],
                bits=m["bits"],
                tokens=tokenize_minimal(m["text"]),
            )
            for m in raw
        ]
        clusters[cid] = PipelineCluster(
            id=cid,
            size=size,
            type_pattern=tuple(members[0].tokens),
            bit_mask="x" * (size * 8),  # will recompute below
            member_count=len(members),
            members=members,
        )
    # Recompute bit_mask via identify_fixed_bits.
    from isatools.bit_analysis import identify_fixed_bits
    fixed_clusters = {}
    for cid, c in clusters.items():
        c.bit_mask = identify_fixed_bits([m.bits for m in c.members])
        fixed_clusters[cid] = c
    return fixed_clusters


def summarize_field(f) -> dict:
    """Hashable summary of a FieldMapping for diffing."""
    return {
        "name": f.name,
        "pos_start": f.pos_start,
        "pos_end": f.pos_end,
        "width": f.width,
        "match_rate": round(f.match_rate, 3),
        "encoding_type": f.encoding_type,
        "has_solution": f.solution is not None,
        "poc_coverage": (
            round(f.poc_coverage, 3) if f.poc_coverage is not None else None
        ),
    }


def diff_field_sets(old: list[dict], new: list[dict]) -> dict:
    """Compute differences between two summarized field lists."""
    old_by_name = {f["name"]: f for f in old}
    new_by_name = {f["name"]: f for f in new}
    added = [f for f in new if f["name"] not in old_by_name]
    removed = [f for f in old if f["name"] not in new_by_name]
    changed = []
    for name, nf in new_by_name.items():
        if name not in old_by_name:
            continue
        of = old_by_name[name]
        keys_changed = {
            k for k in nf
            if of.get(k) != nf.get(k)
            and not (of.get(k) is None and nf.get(k) is None)
        }
        if keys_changed:
            changed.append({
                "name": name,
                "changes": {k: (of.get(k), nf.get(k)) for k in keys_changed},
            })
    return {"added": added, "removed": removed, "changed": changed}


def classify(old_fields, new_fields, old_split, new_split) -> str:
    """One-word classification of a per-cluster outcome."""
    diff = diff_field_sets(old_fields, new_fields)
    new_solution_count = sum(
        1 for f in new_fields if f.get("has_solution")
    )
    old_solution_count = sum(
        1 for f in old_fields if f.get("has_solution")
    )

    if new_split and not old_split:
        return "SPLIT_HINT_ADDED"
    if new_solution_count > old_solution_count:
        return "IMM_RECOVERY_WIN"
    if diff["added"] or diff["removed"]:
        return "SHAPE_CHANGED"
    if diff["changed"]:
        return "ENCODING_CHANGED"
    return "IDENTICAL"


def _install_phase_timers() -> dict:
    """Monkey-patch the inner BI helpers to record per-phase wall time.

    Returns the timings dict, keyed by phase name; values are floats
    (seconds), reset by `_reset_phase_timers` before each cluster.
    """
    import time as _time
    from agents import bit_interpreter as bi

    phases = {
        "P1_mask":     "_resolve_fields_from_masks",
        "P2_imm_corr": "_try_imm_correlation",
        "P2.5_recov":  "_try_imm_recovery",
        "P3_split":    "_scan_for_bit_split",
        "P3.5_hint":   "_try_imm_recovery_split_hint",
    }
    timings: dict[str, float] = {k: 0.0 for k in phases}

    def make_wrapper(orig, key):
        def wrapper(*args, **kwargs):
            t0 = _time.monotonic()
            try:
                return orig(*args, **kwargs)
            finally:
                timings[key] += _time.monotonic() - t0
        wrapper.__name__ = getattr(orig, "__name__", "wrapped")
        return wrapper

    for label, attr in phases.items():
        orig = getattr(bi, attr)
        setattr(bi, attr, make_wrapper(orig, label))
    return timings


def _reset_phase_timers(timings: dict):
    for k in timings:
        timings[k] = 0.0


def run_cluster(cluster, text_analysis):
    """Run the deterministic BI on one cluster."""
    from agents.bit_interpreter import _resolve_fields_deterministic
    return _resolve_fields_deterministic(cluster, text_analysis)


def reconstruct_text_analysis(ta_dict: dict, cluster_id: str):
    from agents.models import TextAnalysis
    return TextAnalysis(
        id=ta_dict.get("id", f"ta_{cluster_id}"),
        cluster_id=cluster_id,
        iteration=ta_dict.get("iteration", 0),
        pattern=ta_dict.get("pattern", ""),
        placeholders=ta_dict.get("placeholders", {}),
        description=ta_dict.get("description", ""),
        notes=ta_dict.get("notes", []),
    )


def reconstruct_bit_mapping_fields(bm_dict: dict) -> list:
    from agents.models import FieldMapping
    out = []
    for fd in bm_dict.get("fields", []):
        # Drop unknown keys to be robust against schema drift.
        valid_keys = {f.name for f in FieldMapping.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in fd.items() if k in valid_keys}
        out.append(FieldMapping(**kwargs))
    return out


def main():
    import time as _time
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", help="Path to checkpoint.json")
    ap.add_argument("firmware", help="Path to firmware.asm (objdump output)")
    ap.add_argument("--endianness", default=None,
                    help="Endianness override (defaults to checkpoint's value)")
    ap.add_argument("--cluster", default=None,
                    help="Only verify this cluster id")
    ap.add_argument("--show-equal", action="store_true",
                    help="Print per-cluster output even for IDENTICAL matches")
    ap.add_argument("--limit", type=int, default=None,
                    help="Stop after N clusters (default: all)")
    args = ap.parse_args()

    ckpt = json.load(open(args.checkpoint))
    endianness = args.endianness or ckpt.get("endianness") or "little"
    print(f"checkpoint: {args.checkpoint}")
    print(f"firmware:   {args.firmware} (endianness={endianness})")

    print("re-bootstrapping clusters from firmware…")
    clusters = reconstruct_clusters(args.firmware, endianness)
    print(f"  {len(clusters)} clusters bootstrapped")

    statuses = ckpt["cluster_statuses"]
    text_analyses = ckpt.get("text_analyses", {})
    bit_mappings = ckpt.get("bit_mappings", {})

    targets = [args.cluster] if args.cluster else [
        cid for cid, st in statuses.items() if st != "pending"
    ]
    if args.limit:
        targets = targets[: args.limit]
    print(f"verifying {len(targets)} clusters\n", flush=True)

    # Install phase timers (monkey-patches BI helpers).
    timings = _install_phase_timers()

    categories = Counter()
    diffs: list[dict] = []
    total_runtime = 0.0
    aggregate_phase_time: dict[str, float] = {k: 0.0 for k in timings}

    for i, cid in enumerate(targets, 1):
        if cid not in clusters:
            categories["MISSING_FROM_BOOTSTRAP"] += 1
            print(f"  [{i:>3}/{len(targets)}] {cid:30} MISSING_FROM_BOOTSTRAP",
                  flush=True)
            continue
        ta_dict = text_analyses.get(f"ta_{cid}")
        bm_dict = bit_mappings.get(f"bm_{cid}")
        if not ta_dict or not bm_dict:
            categories["MISSING_TEXT_OR_BM"] += 1
            print(f"  [{i:>3}/{len(targets)}] {cid:30} MISSING_TEXT_OR_BM",
                  flush=True)
            continue

        cluster = clusters[cid]
        ta = reconstruct_text_analysis(ta_dict, cid)
        old_fields = [summarize_field(f) for f in reconstruct_bit_mapping_fields(bm_dict)]
        old_split = bm_dict.get("split_request")

        _reset_phase_timers(timings)
        t0 = _time.monotonic()
        try:
            det = run_cluster(cluster, ta)
        except Exception as e:
            categories["ERROR"] += 1
            elapsed = _time.monotonic() - t0
            print(f"  [{i:>3}/{len(targets)}] {cid:30} ERROR ({elapsed:.2f}s): {e}",
                  flush=True)
            continue
        elapsed = _time.monotonic() - t0
        total_runtime += elapsed
        for k, v in timings.items():
            aggregate_phase_time[k] += v

        new_fields = [summarize_field(f) for f in det["fields"]]
        new_split = det.get("split_request")
        verdict = classify(old_fields, new_fields, old_split, new_split)
        categories[verdict] += 1

        phase_summary = " ".join(
            f"{k}={timings[k]:.2f}s" for k in timings if timings[k] > 0.05
        )
        print(
            f"  [{i:>3}/{len(targets)}] {cid:30} {verdict:18} "
            f"members={cluster.member_count:>5}  total={elapsed:.2f}s"
            + (f"  ({phase_summary})" if phase_summary else ""),
            flush=True,
        )

        diff = diff_field_sets(old_fields, new_fields)
        if verdict != "IDENTICAL" or args.show_equal:
            diffs.append({
                "cluster": cid,
                "verdict": verdict,
                "diff": diff,
                "old_split": old_split,
                "new_split": new_split,
                "imm_details": det.get("imm_details"),
            })

    # ── Summary ─────────────────────────────────────────────────────────
    print()
    print("─" * 70)
    print("SUMMARY")
    print("─" * 70)
    total = sum(categories.values())
    for cat, n in categories.most_common():
        pct = 100 * n / total if total else 0
        bar = "▇" * max(1, int(pct / 2))
        print(f"  {cat:24} {n:>4} ({pct:5.1f}%)  {bar}")

    print()
    print(f"Total wall time over {total} clusters: {total_runtime:.2f}s")
    print("Aggregate phase time:")
    for k, v in sorted(aggregate_phase_time.items(),
                       key=lambda kv: -kv[1]):
        pct = 100 * v / total_runtime if total_runtime > 0 else 0
        bar = "▇" * max(1, int(pct / 2))
        print(f"  {k:14} {v:>7.2f}s ({pct:5.1f}%)  {bar}")

    # ── Per-cluster details ─────────────────────────────────────────────
    if diffs:
        print()
        print("─" * 70)
        print("CLUSTERS WITH CHANGES")
        print("─" * 70)
        for d in diffs:
            print(f"\n  {d['cluster']:24} [{d['verdict']}]")
            diff = d["diff"]
            if diff["added"]:
                for f in diff["added"]:
                    print(f"    + {f['name']} {f['encoding_type']} "
                          f"sol={f['has_solution']} cov={f['poc_coverage']}")
            if diff["removed"]:
                for f in diff["removed"]:
                    print(f"    - {f['name']} {f['encoding_type']}")
            if diff["changed"]:
                for c in diff["changed"]:
                    print(f"    ~ {c['name']}:")
                    for k, (old, new) in c["changes"].items():
                        print(f"        {k}: {old!r} → {new!r}")
            if d["old_split"] != d["new_split"]:
                print(f"    split: {d['old_split']} → {d['new_split']}")


if __name__ == "__main__":
    main()
