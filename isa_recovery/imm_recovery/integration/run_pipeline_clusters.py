"""Run imm_recovery against the pipeline's exported cluster set.

Input: a JSON file in `imm_recovery Cluster/Sample input` format
(see imm_recovery_input.json from integration_tests/pi32v2/).

Usage:
    PYTHONPATH=isa_recovery python -m imm_recovery.integration.run_pipeline_clusters <input.json>
                                                     [--stage N]
                                                     [--show-equation]
                                                     [--only c_2b_004__IMM1]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from imm_recovery import Cluster, Sample, recover, RecoveryResult


def load_input(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def to_poc_cluster(cluster_id: str, raw: dict[str, Any]) -> Cluster:
    """Convert one JSON cluster entry into a PoC Cluster."""
    samples = tuple(
        Sample(
            raw_int=s["raw_int"],
            decoded_imm=s["decoded_imm"],
            pc=s.get("pc"),
        )
        for s in raw["samples"]
    )
    return Cluster(
        size_bits=raw["size_bits"],
        fixed_mask=raw["fixed_mask"],
        fixed_value=raw["fixed_value"],
        reg_field_masks=tuple(raw.get("reg_field_masks", ())),
        samples=samples,
        mnemonic_hint=f"{cluster_id} | {raw.get('mnemonic_hint', '?')}",
    )


def format_short_equation(result: RecoveryResult, total_bits: int | None = None) -> str:
    if result.primary is None:
        return "<no solution>"
    eq = result.primary.format_equation(total_bits=total_bits)
    if len(eq) > 120:
        eq = eq[:117] + "..."
    return eq


def format_pipeline_summary(result: RecoveryResult, size_bits: int) -> str:
    """One-line pipeline-vocabulary description of the primary solution."""
    if result.primary is None:
        return "<no solution>"
    s = result.primary.pipeline_summary(size_bits)
    parts = []
    if s["pos_start"] is not None:
        if s["pieces"]:
            pieces_str = "+".join(f"[{lo}..{hi}]" for lo, hi in s["pieces"])
            parts.append(f"pieces={pieces_str}")
        else:
            parts.append(f"pos={s['pos_start']}..{s['pos_end']}")
        parts.append(f"w={s['width']}")
    parts.append(f"enc={s['encoding_type']}")
    if s["scale"] != 1:
        parts.append(f"scale={s['scale']}")
    return "  ".join(parts)


def compare_to_pipeline_bm(result: RecoveryResult, pipeline_bm: dict,
                           imm_name: str, size_bits: int) -> str | None:
    """If a pipeline bit_mapping for the same cluster is available, compare
    field positions and return a brief agreement note (or disagreement)."""
    if result.primary is None or pipeline_bm is None:
        return None
    pipe_field = next(
        (f for f in pipeline_bm.get("fields", []) if f["name"] == imm_name),
        None,
    )
    if pipe_field is None:
        return None
    poc = result.primary.pipeline_summary(size_bits)

    # Compare positions
    pipe_pos = (pipe_field["pos_start"], pipe_field["pos_end"])
    pipe_pieces = pipe_field.get("pieces")
    poc_pieces = poc["pieces"]
    if pipe_pieces:
        pipe_set = set()
        for lo, hi in pipe_pieces:
            pipe_set.update(range(lo, hi + 1))
    else:
        pipe_set = set(range(pipe_pos[0], pipe_pos[1] + 1))
    if poc_pieces:
        poc_set = set()
        for lo, hi in poc_pieces:
            poc_set.update(range(lo, hi + 1))
    else:
        if poc["pos_start"] is None:
            poc_set = set()
        else:
            poc_set = set(range(poc["pos_start"], poc["pos_end"] + 1))

    same = poc_set == pipe_set
    if same:
        return f"vs pipeline: ✓ bits agree ({len(pipe_set)}b)"
    extra_poc = sorted(poc_set - pipe_set)
    extra_pipe = sorted(pipe_set - poc_set)
    return (f"vs pipeline: ✗ bits differ"
            f"  poc-only={extra_poc[:6]}{'...' if len(extra_poc) > 6 else ''}"
            f"  pipe-only={extra_pipe[:6]}{'...' if len(extra_pipe) > 6 else ''}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("input_json", type=Path)
    p.add_argument("--stage", type=int, default=4,
                   help="PoC stage to run (1-5, default 4)")
    p.add_argument("--show-equation", action="store_true",
                   help="Print the full equation for each cluster")
    p.add_argument("--only", type=str, default=None,
                   help="Run only this cluster id (substring match)")
    p.add_argument("--max-clusters", type=int, default=None)
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Pipeline checkpoint.json — if given, compare PoC's "
                        "field positions against pipeline bit_mappings")
    args = p.parse_args()

    pipeline_bms: dict = {}
    if args.checkpoint and args.checkpoint.exists():
        with args.checkpoint.open() as f:
            cp = json.load(f)
        pipeline_bms = cp.get("bit_mappings", {})
        print(f"Loaded pipeline bit_mappings from {args.checkpoint} "
              f"({len(pipeline_bms)} entries)")

    data = load_input(args.input_json)
    clusters = data["clusters"]

    print(f"Loaded {len(clusters)} clusters from {args.input_json}")
    print(f"Source: {data.get('_source_firmware', '?')} "
          f"@ iteration {data.get('_source_iteration', '?')}")
    print(f"Stage: {args.stage}")
    print("=" * 80)

    n_full = 0
    n_partial = 0
    n_failed = 0
    n_total = 0
    elapsed_per_cluster: list[tuple[str, float]] = []
    failures: list[tuple[str, RecoveryResult]] = []
    partials: list[tuple[str, RecoveryResult]] = []

    items = list(clusters.items())
    if args.only:
        items = [(cid, c) for cid, c in items if args.only in cid]
    if args.max_clusters:
        items = items[: args.max_clusters]

    for cid, raw in items:
        n_total += 1
        n_samples = len(raw["samples"])
        cluster = to_poc_cluster(cid, raw)

        t0 = time.perf_counter()
        try:
            result = recover(cluster, stage=args.stage)
        except Exception as e:
            print(f"[{cid}] EXCEPTION during recovery: {type(e).__name__}: {e}")
            n_failed += 1
            continue
        dt = time.perf_counter() - t0
        elapsed_per_cluster.append((cid, dt))

        if result.primary is None:
            print(f"[{cid}] FAIL  (no solution found)"
                  f"  samples={n_samples}  size={raw['size_bits']}b"
                  f"  mnem={raw.get('mnemonic_hint', '?')}")
            n_failed += 1
            failures.append((cid, result))
            continue

        cov = result.primary.coverage
        ratio = result.primary.coverage_ratio
        eq = format_short_equation(result, total_bits=raw["size_bits"])
        pipe_speak = format_pipeline_summary(result, raw["size_bits"])

        if ratio >= 1.0:
            n_full += 1
            tag = "OK  "
        elif ratio >= 0.5:
            n_partial += 1
            tag = "PART"
            partials.append((cid, result))
        else:
            n_failed += 1
            tag = "WEAK"
            failures.append((cid, result))

        line = (
            f"[{cid}] {tag}  cov={cov}/{n_samples} ({100*ratio:5.1f}%)"
            f"  dl={result.primary.description_length:4d}"
            f"  f={result.primary.f_name:<18s}"
            f"  t={dt:5.2f}s"
        )
        if args.show_equation:
            line += f"\n        eq:        {eq}"
            line += f"\n        pipeline:  {pipe_speak}"
        else:
            line += f"  | {pipe_speak}  | {raw.get('mnemonic_hint', '?')}"

        # Comparison against pipeline bit_mapping (if available)
        if pipeline_bms:
            bm_key = "bm_" + cid.split("__")[0]
            imm_name = cid.split("__")[1] if "__" in cid else "IMM1"
            pipe_bm = pipeline_bms.get(bm_key)
            cmp = compare_to_pipeline_bm(result, pipe_bm, imm_name, raw["size_bits"])
            if cmp:
                line += f"\n        {cmp}"
        print(line)

    # Summary
    print("=" * 80)
    print(f"Total: {n_total}    Full: {n_full}    Partial: {n_partial}    Failed: {n_failed}")
    total_time = sum(t for _, t in elapsed_per_cluster)
    print(f"Time:  {total_time:.2f}s total, mean {total_time / max(1, n_total):.2f}s/cluster")
    if elapsed_per_cluster:
        slowest = sorted(elapsed_per_cluster, key=lambda x: -x[1])[:3]
        print(f"Slowest: {', '.join(f'{c}={t:.2f}s' for c, t in slowest)}")

    if partials:
        print()
        print("Partial-coverage clusters:")
        for cid, r in partials:
            print(f"  {cid}: cov={r.primary.coverage_ratio:.1%}"
                  f"  unexplained={len(r.unexplained_samples)} samples"
                  f"  partials={len(r.partials)}"
                  f"  selector?={r.selector_hypothesis}")

    if failures:
        print()
        print("Failed clusters:")
        for cid, r in failures[:10]:
            n = len(r.cluster.samples)
            sb = r.cluster.size_bits
            mnem = r.cluster.mnemonic_hint or "?"
            print(f"  {cid}: {n} samples, {sb}b, mnem={mnem}")

    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
