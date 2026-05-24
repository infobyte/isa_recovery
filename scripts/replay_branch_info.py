#!/usr/bin/env python3
"""Replay the deterministic branch_info inference on a checkpoint.

Pulls the persisted bit_mappings + text_analyses for chosen clusters, runs
``_infer_branch_info_from_fields`` (today's code) against them, and compares
the result with whatever the persisted knowledge entry has.

If the deterministic path produces the SAME wrong value that's persisted, the
bug is in today's code — not just stale data. If it produces something
different, the persisted KB is stale (LLM picked something the code-path
wouldn't pick today).

Optionally re-clusters from a source asm file to recover Cluster members,
then runs ``_verify_branch_info`` to confirm the formula on real samples.

Usage:
    python scripts/replay_branch_info.py <checkpoint.json> [<asm_file>] \\
        [--cluster c_4b_073 c_4b_072 ...]

No API calls. No tokens spent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "isa_recovery"))

from agents.knowledge_manager import (  # noqa: E402
    _infer_branch_info_from_fields,
    _verify_branch_info,
)
from agents.models import (  # noqa: E402
    BitMapping,
    Cluster,
    ClusterMember,
    ClusterStatus,
    FieldMapping,
    TextAnalysis,
)


def _load_field_mappings(bm_dict: dict) -> list[FieldMapping]:
    """Reconstruct FieldMapping list from a persisted bit_mapping dict."""
    fields = []
    for f in bm_dict.get("fields", []):
        fields.append(FieldMapping(
            name=f["name"],
            width=f["width"],
            pos_start=f["pos_start"],
            pos_end=f["pos_end"],
            match_rate=f.get("match_rate", 0.0),
            encoding_type=f.get("encoding_type"),
        ))
    return fields


def _load_text_analysis(ta_dict: dict) -> TextAnalysis:
    return TextAnalysis(
        id=ta_dict["id"],
        cluster_id=ta_dict["cluster_id"],
        iteration=ta_dict.get("iteration", 0),
        pattern=ta_dict["pattern"],
        placeholders=ta_dict.get("placeholders", {}),
        description=ta_dict.get("description", ""),
    )


def _load_bit_mapping(bm_dict: dict) -> BitMapping:
    return BitMapping(
        id=bm_dict["id"],
        cluster_id=bm_dict["cluster_id"],
        iteration=bm_dict.get("iteration", 0),
        fields=_load_field_mappings(bm_dict),
    )


_CACHED_CLUSTERS: dict[str, Cluster] | None = None


def _build_cluster_from_asm(asm_path: Path, cluster_id: str) -> Cluster | None:
    """Re-cluster the source asm and pull out the requested cluster (with members).

    Uses the same _build_clusters wrapper the bootstrap pipeline uses, so the
    cluster IDs match the persisted ones (c_4b_073, etc.).
    """
    global _CACHED_CLUSTERS
    if _CACHED_CLUSTERS is None:
        from isatools.binary_utils import parse_objdump
        from isatools.bootstrap import cluster_instructions
        from agents.bootstrap import _build_clusters

        instructions = parse_objdump(str(asm_path))
        raw_clusters = cluster_instructions(instructions, endianness="big")
        _CACHED_CLUSTERS = _build_clusters(raw_clusters)
    return _CACHED_CLUSTERS.get(cluster_id)


def _phase_a(ckpt: dict, cluster_ids: list[str]) -> None:
    print("=" * 76)
    print("PHASE A — deterministic replay (no LLM, no cluster members needed)")
    print("=" * 76)

    kb = ckpt["knowledge"]
    bms = ckpt["bit_mappings"]
    tas = ckpt["text_analyses"]

    for cid in cluster_ids:
        instr_id = f"instruction:{cid}"
        bm_id = f"bm_{cid}"
        ta_id = f"ta_{cid}"

        kb_entry = kb.get(instr_id)
        bm = bms.get(bm_id)
        ta = tas.get(ta_id)

        if not (kb_entry and bm and ta):
            print(f"\n[{cid}] missing data — kb={bool(kb_entry)} bm={bool(bm)} ta={bool(ta)}")
            continue

        mn = kb_entry.get("mnemonic", "?")
        print(f"\n── {cid} → mnemonic '{mn}' ──")
        print(f"  text pattern : {ta['pattern']!r}")
        print(f"  description  : {ta['description'][:80]}...")

        print(f"  bit_mapping fields ({len(bm.get('fields', []))}):")
        for f in bm.get("fields", []):
            print(f"    {f['name']:8s} bits[{f['pos_start']}:{f['pos_end']}] "
                  f"width={f['width']} rate={f['match_rate']:.2f} "
                  f"encoding_type={f.get('encoding_type')!r}")

        # What does today's deterministic auto-inference produce?
        fields = _load_field_mappings(bm)
        inferred = _infer_branch_info_from_fields(fields)
        persisted = kb_entry.get("branch_info")

        print(f"  auto-infer (today's code) : {inferred}")
        print(f"  persisted in checkpoint   : {persisted}")

        if inferred is None and persisted is None:
            verdict = "NEUTRAL — neither side proposed branch_info"
        elif inferred is None and persisted is not None:
            verdict = ("LLM-SET — checkpoint has branch_info but auto-infer "
                       "would not produce one today")
        elif inferred is not None and persisted is None:
            verdict = "DROPPED — auto-infer would produce branch_info but checkpoint has none"
        elif (inferred.get("relative_to") == persisted.get("relative_to")
              and inferred.get("scale") == persisted.get("scale")):
            verdict = ("CODE-PATH MATCH — today's auto-infer would produce "
                       "the SAME value that's in the checkpoint")
        else:
            verdict = ("DIVERGED — today's auto-infer differs from checkpoint "
                       "(LLM overrode auto-infer, or code changed since)")
        print(f"  → {verdict}")


def _phase_b(ckpt: dict, asm_path: Path, cluster_ids: list[str]) -> None:
    print()
    print("=" * 76)
    print(f"PHASE B — re-cluster from {asm_path} and run verifier on real samples")
    print("=" * 76)
    print("(this re-runs clustering — slow first call, no LLM)")

    bms = ckpt["bit_mappings"]
    tas = ckpt["text_analyses"]
    kb = ckpt["knowledge"]

    for cid in cluster_ids:
        cluster = _build_cluster_from_asm(asm_path, cid)
        if cluster is None:
            print(f"\n[{cid}] not found in re-clustered objdump")
            continue

        ta = _load_text_analysis(tas[f"ta_{cid}"])
        bm = _load_bit_mapping(bms[f"bm_{cid}"])
        kb_entry = kb.get(f"instruction:{cid}", {})
        mn = kb_entry.get("mnemonic", "?")
        persisted = kb_entry.get("branch_info")

        print(f"\n── {cid} → '{mn}' ({cluster.member_count} samples) ──")
        if not persisted:
            print("  no branch_info in checkpoint — nothing to verify")
            continue

        # Verify the PERSISTED formula
        m, t, fails, isa = _verify_branch_info(cluster, ta, bm, persisted)
        print(f"  persisted formula  : {persisted}")
        print(f"    verification     : {m}/{t} samples match  isa_switch={isa}")
        for fail in fails[:3]:
            print(f"    sample failure   : {fail}")

        # Now try the obvious alternative: relative_to=absolute (for j/jal/jalx).
        if persisted.get("relative_to") in ("inst_start",):
            alt = dict(persisted)
            alt["relative_to"] = "absolute"
            ma, ta_, fa, isa_a = _verify_branch_info(cluster, ta, bm, alt)
            print(f"  alt  (absolute)    : {alt}")
            print(f"    verification     : {ma}/{ta_} samples match  isa_switch={isa_a}")
            for fail in fa[:3]:
                print(f"    sample failure   : {fail}")


def main():
    ap = argparse.ArgumentParser(description="Replay branch_info inference")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("asm", type=Path, nargs="?",
                    help="Optional: re-cluster from this objdump asm file "
                         "to enable Phase B (verifier on real samples)")
    ap.add_argument("--cluster", nargs="+",
                    default=["c_4b_072", "c_4b_073", "c_4b_074",
                             "c_4b_157", "c_4b_159"],
                    help="Cluster IDs to inspect")
    args = ap.parse_args()

    ckpt = json.load(args.checkpoint.open())
    _phase_a(ckpt, args.cluster)
    if args.asm and args.asm.exists():
        _phase_b(ckpt, args.asm, args.cluster)


if __name__ == "__main__":
    main()
