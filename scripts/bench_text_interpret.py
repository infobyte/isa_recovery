#!/usr/bin/env python3
"""Benchmark text interpreter across models.

Runs the same set of clusters through multiple models, auto-scores the results,
and produces a comparison report.

Usage:
    python scripts/bench_text_interpret.py <output_dir>
    python scripts/bench_text_interpret.py <output_dir> --models sonnet haiku
    python scripts/bench_text_interpret.py <output_dir> --clusters-file custom_set.json

The output directory will contain:
    - per-model JSON results
    - comparison_report.txt
    - comparison_report.json (machine-readable)
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Load .env from project root if API key not already set
_env_file = Path(__file__).parent.parent / ".env"
if not os.environ.get("ANTHROPIC_API_KEY") and _env_file.exists():
    for line in _env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

from agents.base import invoke_agent_loop, load_prompt, parse_json_from_response
from agents.config import ModelConfig, PipelineConfig, ProjectConfig
from agents.models import Cluster, ClusterMember
from agents.text_interpreter import _build_context
from agents.tools import compute_column_stats, make_text_interpreter_tools


# ── Model registry ──

MODELS = {
    "haiku": "claude-haiku-4-5-20251001",
    "sonnet": "claude-sonnet-4-20250514",
    "opus": "claude-opus-4-20250514",
}

# ── Default test set ──

DEFAULT_CLUSTERS = [
    # (clusters_json, cluster_id, arch_label, description)
    ("integration_tests/pi32v2/clusters.json", "c_4b_229", "pi32v2", "load [reg+imm]"),
    ("integration_tests/pi32v2/clusters.json", "c_4b_098", "pi32v2", "mov reg=imm"),
    ("integration_tests/pi32v2/clusters.json", "c_4b_258", "pi32v2", "SIMD *|* with MOD"),
    ("integration_tests/pi32v2/clusters.json", "c_4b_002", "pi32v2", "conditional bitmask"),
    ("integration_tests/pi32v2/clusters.json", "c_2b_051", "pi32v2", "rep loop"),
    ("integration_tests/pi32v2/clusters.json", "c_4b_370", "pi32v2", "store [reg+imm]=reg"),
    ("/tmp/mips_clusters.json", "c_4b_155", "mips", "addiu 3-operand"),
    ("/tmp/mips_clusters.json", "c_4b_118", "mips", "load base+offset"),
    ("/tmp/mips_clusters.json", "c_4b_025", "mips", "FPU add.d with MOD"),
    ("/tmp/legv8_clusters.json", "c_4b_024", "legv8", "R-type add"),
    ("/tmp/legv8_clusters.json", "c_4b_004", "legv8", "cond branch b.gt"),
    ("/tmp/legv8_clusters.json", "c_4b_032", "legv8", "ldur [reg, #imm]"),
    ("/tmp/mac_clusters.json", "c_4b_015", "x86", "mixed mnemonic (OP)"),
    ("/tmp/mac_clusters.json", "c_2b_033", "x86", "je short jump"),
]


def _load_cluster(clusters_json: str, cluster_id: str) -> Cluster | None:
    """Load a single cluster from the clusters JSON file."""
    try:
        with open(clusters_json) as f:
            data = json.load(f)
    except FileNotFoundError:
        return None

    for c in data["clusters"]:
        if c["id"] == cluster_id:
            members = [
                ClusterMember(
                    address=int(m["address"], 16),
                    raw_bytes=bytes.fromhex(m["bytes"]),
                    text=m["text"],
                    bits=m["bits"],
                    tokens=m["tokens"],
                )
                for m in c["members"]
            ]
            return Cluster(
                id=c["id"],
                size=c["size"],
                type_pattern=tuple(c["type_pattern"]),
                bit_mask=c["bit_mask"],
                member_count=c["member_count"],
                members=members,
            )
    return None


# ── Scoring ──


def _compute_ground_truth(cluster: Cluster) -> dict:
    """Derive expected classification for each column from column stats."""
    col_stats = compute_column_stats(cluster)
    truth = {}
    for cs in col_stats:
        col = cs["column"]
        unique = cs["unique_count"]
        values = list(cs["values"].keys())

        if unique == 1:
            truth[col] = "fixed"
        elif all(v == "NUM" for v in values):
            truth[col] = "IMM"
        else:
            # Heuristic: register-like if many values with digits
            has_digits = sum(1 for v in values if any(c.isdigit() for c in v))
            if unique > 6 and has_digits / unique > 0.5:
                truth[col] = "REG"
            elif unique <= 6 and all(len(v) <= 6 for v in values):
                # Small set of short strings — could be OP or MOD
                # OP if at position 0 or looks like mnemonics
                truth[col] = "MOD_OR_OP"
            else:
                truth[col] = "REG"  # fallback

    return truth


@dataclass
class Score:
    """Scoring result for a single (model, cluster) pair."""
    cluster_id: str
    arch: str
    description: str
    model: str
    parsed_ok: bool
    # Fixed/variable classification
    total_columns: int
    correct_fixed: int
    total_fixed: int
    correct_variable: int
    total_variable: int
    # Placeholder type accuracy
    correct_type: int
    total_typed: int
    # Column index accuracy
    correct_index: int
    total_indexed: int
    # Extras
    tool_calls: int
    latency_s: float
    pattern: str
    notes_count: int
    errors: list[str]


def _score_result(
    cluster: Cluster,
    parsed: dict | None,
    model: str,
    arch: str,
    description: str,
    tool_calls: int,
    latency: float,
) -> Score:
    """Score a text interpreter result against ground truth."""
    truth = _compute_ground_truth(cluster)
    n_cols = len(cluster.type_pattern)

    if parsed is None:
        return Score(
            cluster_id=cluster.id, arch=arch, description=description, model=model,
            parsed_ok=False, total_columns=n_cols,
            correct_fixed=0, total_fixed=0, correct_variable=0, total_variable=0,
            correct_type=0, total_typed=0, correct_index=0, total_indexed=0,
            tool_calls=tool_calls, latency_s=latency, pattern="PARSE_FAILED",
            notes_count=0, errors=["Failed to parse JSON"],
        )

    placeholders = parsed.get("placeholders", {})
    pattern = parsed.get("pattern", "")
    notes = parsed.get("notes", [])
    errors = []

    # Invert: column → placeholder name
    col_to_placeholder = {}
    for name, col in placeholders.items():
        col_to_placeholder[col] = name

    # Score fixed vs variable
    total_fixed = sum(1 for v in truth.values() if v == "fixed")
    total_variable = sum(1 for v in truth.values() if v != "fixed")
    correct_fixed = 0
    correct_variable = 0

    for col in range(n_cols):
        expected = truth.get(col, "fixed")
        got_placeholder = col in col_to_placeholder

        if expected == "fixed":
            if not got_placeholder:
                correct_fixed += 1
            else:
                errors.append(f"col {col}: should be fixed, got {col_to_placeholder[col]}")
        else:
            if got_placeholder:
                correct_variable += 1
            else:
                errors.append(f"col {col}: should be variable ({expected}), got fixed")

    # Score placeholder types
    correct_type = 0
    total_typed = len(placeholders)
    for name, col in placeholders.items():
        expected = truth.get(col, "fixed")
        if expected == "fixed":
            continue  # already scored as error above

        prefix = name.rstrip("0123456789")
        if expected == "IMM" and prefix == "IMM":
            correct_type += 1
        elif expected == "REG" and prefix == "REG":
            correct_type += 1
        elif expected == "MOD_OR_OP" and prefix in ("MOD", "OP"):
            correct_type += 1
        elif expected == "REG" and prefix in ("REG", "OP", "MOD"):
            # Borderline cases — register-like but could be other
            correct_type += 1
        else:
            errors.append(f"{name} (col {col}): expected {expected}, got {prefix}")

    # Score column indices — check all placeholders point to valid columns
    correct_index = 0
    total_indexed = len(placeholders)
    for name, col in placeholders.items():
        if 0 <= col < n_cols:
            correct_index += 1
        else:
            errors.append(f"{name}: column {col} out of range (0-{n_cols-1})")

    return Score(
        cluster_id=cluster.id, arch=arch, description=description, model=model,
        parsed_ok=True, total_columns=n_cols,
        correct_fixed=correct_fixed, total_fixed=total_fixed,
        correct_variable=correct_variable, total_variable=total_variable,
        correct_type=correct_type, total_typed=total_typed,
        correct_index=correct_index, total_indexed=total_indexed,
        tool_calls=tool_calls, latency_s=latency,
        pattern=pattern, notes_count=len(notes), errors=errors,
    )


# ── Run ──


def _run_one(cluster: Cluster, model_name: str) -> tuple[dict | None, int, float]:
    """Run text interpreter on one cluster with one model. Returns (parsed, tool_calls, latency)."""
    config = PipelineConfig(
        project=ProjectConfig(name="bench", assembly_path=""),
        model=ModelConfig(name=model_name, temperature=0.0),
    )
    context = _build_context(cluster)
    tools = make_text_interpreter_tools(cluster)
    prompt = load_prompt("text_interpreter")

    t0 = time.time()
    try:
        response_text, tool_log = invoke_agent_loop(
            system_prompt=prompt,
            context_message=context,
            tools=tools,
            config=config,
        )
    except Exception as e:
        return None, 0, time.time() - t0
    latency = time.time() - t0

    parsed = parse_json_from_response(response_text)
    return parsed, len(tool_log), latency


def main():
    parser = argparse.ArgumentParser(description="Benchmark text interpreter across models.")
    parser.add_argument("output_dir", help="Directory for results")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=["haiku", "sonnet"],
        help="Models to test (default: haiku sonnet)",
    )
    parser.add_argument(
        "--clusters-file",
        help="JSON file with custom cluster list (overrides defaults)",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load cluster definitions
    if args.clusters_file:
        with open(args.clusters_file) as f:
            cluster_defs = json.load(f)
    else:
        cluster_defs = DEFAULT_CLUSTERS

    # Load all clusters upfront
    print("Loading clusters...")
    test_cases = []
    for clusters_json, cluster_id, arch, desc in cluster_defs:
        cluster = _load_cluster(clusters_json, cluster_id)
        if cluster is None:
            print(f"  SKIP: {cluster_id} from {clusters_json} (not found)")
            continue
        test_cases.append((cluster, arch, desc))
        print(f"  {arch:>8} {cluster_id:<15} {desc}")

    print(f"\n{len(test_cases)} clusters × {len(args.models)} models = {len(test_cases) * len(args.models)} runs\n")

    # Run benchmark
    all_scores: list[Score] = []
    all_results: dict[str, dict] = {}  # model → {cluster_id → parsed}

    for model_key in args.models:
        model_name = MODELS[model_key]
        print(f"{'='*60}")
        print(f"Model: {model_key} ({model_name})")
        print(f"{'='*60}")

        model_results = {}

        for cluster, arch, desc in test_cases:
            sys.stdout.write(f"  {arch:>8} {cluster.id:<15} ")
            sys.stdout.flush()

            parsed, tool_calls, latency = _run_one(cluster, model_name)
            score = _score_result(cluster, parsed, model_key, arch, desc, tool_calls, latency)
            all_scores.append(score)

            model_results[cluster.id] = {
                "parsed": parsed,
                "tool_calls": tool_calls,
                "latency_s": round(latency, 1),
            }

            # Status line
            if score.parsed_ok:
                fixed_pct = score.correct_fixed / score.total_fixed * 100 if score.total_fixed else 100
                var_pct = score.correct_variable / score.total_variable * 100 if score.total_variable else 100
                type_pct = score.correct_type / score.total_typed * 100 if score.total_typed else 100
                err_str = f"  errors: {len(score.errors)}" if score.errors else ""
                print(
                    f"fixed={fixed_pct:3.0f}% var={var_pct:3.0f}% type={type_pct:3.0f}% "
                    f"tools={tool_calls} {latency:.1f}s{err_str}"
                )
            else:
                print(f"PARSE FAILED ({latency:.1f}s)")

        all_results[model_key] = model_results

        # Save per-model results
        with open(out_dir / f"{model_key}_results.json", "w") as f:
            json.dump(model_results, f, indent=2)

    # ── Generate report ──
    print(f"\n{'='*60}")
    print("COMPARISON REPORT")
    print(f"{'='*60}\n")

    # Aggregate per model
    report_lines = []
    model_summaries = {}

    for model_key in args.models:
        scores = [s for s in all_scores if s.model == model_key]
        n = len(scores)
        parsed_ok = sum(1 for s in scores if s.parsed_ok)
        total_fixed = sum(s.correct_fixed for s in scores)
        total_fixed_expected = sum(s.total_fixed for s in scores)
        total_var = sum(s.correct_variable for s in scores)
        total_var_expected = sum(s.total_variable for s in scores)
        total_type = sum(s.correct_type for s in scores)
        total_type_expected = sum(s.total_typed for s in scores)
        total_idx = sum(s.correct_index for s in scores)
        total_idx_expected = sum(s.total_indexed for s in scores)
        total_tools = sum(s.tool_calls for s in scores)
        total_errors = sum(len(s.errors) for s in scores)
        avg_latency = sum(s.latency_s for s in scores) / n if n else 0

        fixed_pct = total_fixed / total_fixed_expected * 100 if total_fixed_expected else 100
        var_pct = total_var / total_var_expected * 100 if total_var_expected else 100
        type_pct = total_type / total_type_expected * 100 if total_type_expected else 100
        idx_pct = total_idx / total_idx_expected * 100 if total_idx_expected else 100

        summary = {
            "parsed_ok": f"{parsed_ok}/{n}",
            "fixed_accuracy": f"{fixed_pct:.0f}%",
            "variable_accuracy": f"{var_pct:.0f}%",
            "type_accuracy": f"{type_pct:.0f}%",
            "index_accuracy": f"{idx_pct:.0f}%",
            "total_tool_calls": total_tools,
            "total_errors": total_errors,
            "avg_latency_s": round(avg_latency, 1),
        }
        model_summaries[model_key] = summary

        line = (
            f"{model_key:>8}: parsed={parsed_ok}/{n}  "
            f"fixed={fixed_pct:5.1f}%  var={var_pct:5.1f}%  "
            f"type={type_pct:5.1f}%  idx={idx_pct:5.1f}%  "
            f"tools={total_tools}  errors={total_errors}  "
            f"avg_latency={avg_latency:.1f}s"
        )
        report_lines.append(line)
        print(line)

    # Per-cluster comparison
    print(f"\n{'─'*90}")
    print(f"{'Cluster':<20} {'Arch':<8} ", end="")
    for m in args.models:
        print(f"{'│ ' + m:<20}", end="")
    print()
    print(f"{'─'*90}")

    cluster_ids_in_order = [c.id for c, _, _ in test_cases]
    for cluster_id in cluster_ids_in_order:
        scores_for = [s for s in all_scores if s.cluster_id == cluster_id]
        if not scores_for:
            continue
        arch = scores_for[0].arch
        print(f"{cluster_id:<20} {arch:<8} ", end="")
        for model_key in args.models:
            s = next((s for s in scores_for if s.model == model_key), None)
            if s is None:
                print(f"│ {'—':<18}", end="")
            elif not s.parsed_ok:
                print(f"│ {'FAIL':<18}", end="")
            else:
                errs = len(s.errors)
                cell = f"{s.pattern[:14]}" if not errs else f"{s.pattern[:10]}  E{errs}"
                print(f"│ {cell:<18}", end="")
        print()

    # Error details
    errors_found = [s for s in all_scores if s.errors]
    if errors_found:
        print(f"\n{'─'*90}")
        print("ERROR DETAILS")
        print(f"{'─'*90}")
        for s in errors_found:
            print(f"\n  {s.model} / {s.cluster_id} ({s.arch}):")
            for e in s.errors:
                print(f"    - {e}")

    # Save reports
    report_data = {
        "models": args.models,
        "model_ids": {k: MODELS[k] for k in args.models},
        "clusters": [
            {"file": f, "id": cid, "arch": a, "desc": d}
            for f, cid, a, d in cluster_defs
        ],
        "summaries": model_summaries,
        "scores": [
            {
                "cluster_id": s.cluster_id, "arch": s.arch, "model": s.model,
                "parsed_ok": s.parsed_ok, "pattern": s.pattern,
                "correct_fixed": s.correct_fixed, "total_fixed": s.total_fixed,
                "correct_variable": s.correct_variable, "total_variable": s.total_variable,
                "correct_type": s.correct_type, "total_typed": s.total_typed,
                "tool_calls": s.tool_calls, "latency_s": round(s.latency_s, 1),
                "notes_count": s.notes_count, "errors": s.errors,
            }
            for s in all_scores
        ],
    }

    with open(out_dir / "comparison_report.json", "w") as f:
        json.dump(report_data, f, indent=2)

    with open(out_dir / "comparison_report.txt", "w") as f:
        f.write("TEXT INTERPRETER MODEL BENCHMARK\n")
        f.write(f"{'='*60}\n\n")
        for line in report_lines:
            f.write(line + "\n")

    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
