#!/usr/bin/env python3
"""Benchmark bit interpreter across models.

Runs the same set of clusters through multiple models and compares results.
Ground truth is the deterministic analysis — fields that the deterministic phase
resolves are never wrong, so we use them as baseline. For fields that the LLM
must resolve, we compare consistency across models.

Usage:
    python scripts/bench_bit_interpret.py <output_dir>
    python scripts/bench_bit_interpret.py <output_dir> --models sonnet haiku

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
from dataclasses import dataclass, field
from pathlib import Path

# Load .env from project root if API key not already set
_env_file = Path(__file__).parent.parent / ".env"
if not os.environ.get("ANTHROPIC_API_KEY") and _env_file.exists():
    for line in _env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

sys.path.insert(0, str(Path(__file__).parent.parent / "isa_recovery"))

from agents.base import invoke_agent_loop, load_prompt, parse_json_from_response
from agents.bit_interpreter import (
    _format_deterministic_context,
    _resolve_fields_deterministic,
)
from agents.config import ModelConfig, PipelineConfig, ProjectConfig
from agents.models import Cluster, ClusterMember, TextAnalysis
from agents.tools import make_bit_interpreter_tools


# ── Model registry ──

MODELS = {
    "haiku": "claude-haiku-4-5-20251001",
    "sonnet": "claude-sonnet-4-6",
    "opus": "claude-opus-4-6",
}

# ── Default test set ──
# Mix of easy (deterministic resolves most), medium (some LLM work), hard (pure LLM)

DEFAULT_CLUSTERS = [
    # (clusters_json, text_analyses_json, cluster_id, arch, difficulty, description)
    ("integration_tests/legv8/legv8_clusters.json",
     "/tmp/bench_bi_ta.json", "c_4b_024", "legv8", "medium", "add (R-type, 3 REG)"),
    ("integration_tests/legv8/legv8_clusters.json",
     "/tmp/bench_bi_ta.json", "c_4b_032", "legv8", "medium", "ldur (2 REG + IMM)"),
    ("integration_tests/legv8/legv8_clusters.json",
     "/tmp/bench_bi_ta.json", "c_4b_010", "legv8", "medium", "cbz (REG + branch target)"),
    ("integration_tests/legv8/legv8_clusters.json",
     "/tmp/bench_bi_ta.json", "c_4b_015", "legv8", "hard", "addi (REG + REG + IMM)"),
    ("integration_tests/pi32v2/clusters_le.json",
     "/tmp/bench_bi_ta.json", "c_4b_141", "pi32v2", "easy", "add (3 REG)"),
    ("integration_tests/pi32v2/clusters_le.json",
     "/tmp/bench_bi_ta.json", "c_4b_012", "pi32v2", "easy", "bne (REG-REG branch, shifted imm)"),
    ("integration_tests/pi32v2/clusters_le.json",
     "/tmp/bench_bi_ta.json", "c_4b_229", "pi32v2", "hard", "load [reg+imm] (format split)"),
]


def _load_cluster(clusters_json: str, cluster_id: str) -> Cluster | None:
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


def _load_text_analysis(ta_json: str, cluster_id: str) -> TextAnalysis | None:
    try:
        with open(ta_json) as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    entry = data.get("analyses", {}).get(cluster_id)
    if entry is None:
        return None
    return TextAnalysis(
        id=entry.get("id", f"ta_{cluster_id}"),
        cluster_id=cluster_id,
        iteration=0,
        pattern=entry["pattern"],
        placeholders=entry["placeholders"],
        description=entry.get("description", ""),
        notes=entry.get("notes", []),
    )


# ── Scoring ──


@dataclass
class Score:
    cluster_id: str
    arch: str
    difficulty: str
    description: str
    model: str
    parsed_ok: bool
    expected_placeholders: int  # from TextAnalysis
    fields_returned: int         # in the LLM's output
    deterministic_fields: int    # fields the det phase resolved
    det_preserved: int           # det fields preserved in final result
    det_overwritten_wrong: int   # det fields overwritten with different values
    llm_only_fields: int         # fields only the LLM found
    avg_match_rate: float
    unmapped_placeholders: int
    unmapped_bits: int           # count of unassigned variable bits
    tool_calls: int
    latency_s: float
    errors: list[str] = field(default_factory=list)


def _score_result(
    cluster: Cluster,
    ta: TextAnalysis,
    det: dict,
    parsed: dict | None,
    model: str,
    arch: str,
    difficulty: str,
    description: str,
    tool_calls: int,
    latency: float,
) -> Score:
    expected = len(ta.placeholders)
    det_fields_by_name = {f.name: f for f in det["fields"]}

    if parsed is None:
        return Score(
            cluster_id=cluster.id, arch=arch, difficulty=difficulty,
            description=description, model=model, parsed_ok=False,
            expected_placeholders=expected, fields_returned=0,
            deterministic_fields=len(det_fields_by_name),
            det_preserved=0, det_overwritten_wrong=0, llm_only_fields=0,
            avg_match_rate=0.0, unmapped_placeholders=expected,
            unmapped_bits=len(det["unassigned_bits"]),
            tool_calls=tool_calls, latency_s=latency,
            errors=["Failed to parse JSON"],
        )

    llm_fields = parsed.get("fields", [])
    llm_fields_by_name = {f.get("name"): f for f in llm_fields if isinstance(f, dict) and f.get("name")}

    # Count det fields preserved vs overwritten wrong
    det_preserved = 0
    det_overwritten_wrong = 0
    errors = []
    for name, df in det_fields_by_name.items():
        if name in llm_fields_by_name:
            lf = llm_fields_by_name[name]
            # Check if LLM's position matches deterministic
            if (lf.get("pos_start") == df.pos_start and
                    lf.get("pos_end") == df.pos_end):
                det_preserved += 1
            else:
                det_overwritten_wrong += 1
                errors.append(
                    f"{name}: det=[{df.pos_start}:{df.pos_end}] "
                    f"llm=[{lf.get('pos_start')}:{lf.get('pos_end')}]"
                )

    # LLM-only fields (not in det results)
    llm_only = sum(1 for name in llm_fields_by_name if name not in det_fields_by_name)

    # Average match rate
    match_rates = [f.get("match_rate", 0.0) for f in llm_fields if isinstance(f, dict)]
    avg_match = sum(match_rates) / len(match_rates) if match_rates else 0.0

    unmapped_placeholders = len(parsed.get("unmapped_placeholders", []))
    unmapped_ranges = parsed.get("unmapped_bit_ranges", [])
    unmapped_bits = sum((r[1] - r[0] + 1) for r in unmapped_ranges if len(r) == 2)

    return Score(
        cluster_id=cluster.id, arch=arch, difficulty=difficulty,
        description=description, model=model, parsed_ok=True,
        expected_placeholders=expected,
        fields_returned=len(llm_fields),
        deterministic_fields=len(det_fields_by_name),
        det_preserved=det_preserved,
        det_overwritten_wrong=det_overwritten_wrong,
        llm_only_fields=llm_only,
        avg_match_rate=round(avg_match, 3),
        unmapped_placeholders=unmapped_placeholders,
        unmapped_bits=unmapped_bits,
        tool_calls=tool_calls, latency_s=latency,
        errors=errors,
    )


# ── Run ──


def _run_one(
    cluster: Cluster,
    ta: TextAnalysis,
    det: dict,
    model_name: str,
) -> tuple[dict | None, int, float]:
    """Run bit interpreter LLM path on one cluster. Returns (parsed, tool_calls, latency)."""
    config = PipelineConfig(
        project=ProjectConfig(name="bench", assembly_path=""),
        model=ModelConfig(name=model_name, temperature=0.0),
    )
    context = _format_deterministic_context(cluster, ta, det)
    tools = make_bit_interpreter_tools(cluster)
    prompt = load_prompt("bit_interpreter")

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


def _ensure_text_analyses(test_cases, ta_path: str):
    """Run text interpreter for clusters that don't have analyses yet."""
    # Load existing
    existing = {}
    if Path(ta_path).exists():
        with open(ta_path) as f:
            existing = json.load(f).get("analyses", {})

    # Find missing
    missing = []
    for clusters_json, _, cluster_id, arch, _, _ in test_cases:
        if cluster_id not in existing:
            missing.append((clusters_json, cluster_id, arch))

    if not missing:
        return

    print(f"Generating text analyses for {len(missing)} clusters...")
    from agents.text_interpreter import _build_context as ti_context
    from agents.tools import make_text_interpreter_tools

    config = PipelineConfig(
        project=ProjectConfig(name="bench", assembly_path=""),
        model=ModelConfig(name="claude-haiku-4-5-20251001", temperature=0.0),
    )
    prompt = load_prompt("text_interpreter")

    for clusters_json, cluster_id, arch in missing:
        cluster = _load_cluster(clusters_json, cluster_id)
        if cluster is None:
            print(f"  SKIP: {cluster_id} (cluster not found)")
            continue
        print(f"  {arch:>8} {cluster_id}...", end=" ", flush=True)
        context = ti_context(cluster)
        tools = make_text_interpreter_tools(cluster)
        try:
            response_text, _ = invoke_agent_loop(
                system_prompt=prompt,
                context_message=context,
                tools=tools,
                config=config,
            )
            parsed = parse_json_from_response(response_text)
            if parsed:
                existing[cluster_id] = {
                    "id": f"ta_{cluster_id}",
                    "pattern": parsed.get("pattern", ""),
                    "placeholders": parsed.get("placeholders", {}),
                    "description": parsed.get("description", ""),
                    "notes": parsed.get("notes", []),
                }
                print("ok")
            else:
                print("PARSE FAILED")
        except Exception as e:
            print(f"ERROR: {e}")

    # Save
    Path(ta_path).parent.mkdir(parents=True, exist_ok=True)
    with open(ta_path, "w") as f:
        json.dump({"analyses": existing}, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Benchmark bit interpreter across models.")
    parser.add_argument("output_dir", help="Directory for results")
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS.keys()),
        default=["haiku", "sonnet", "opus"],
        help="Models to test (default: haiku sonnet opus)",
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

    # Make sure text analyses exist (shared across test runs)
    ta_path = "/tmp/bench_bi_ta.json"
    _ensure_text_analyses(cluster_defs, ta_path)

    # Load all clusters + analyses + run deterministic phase upfront
    print("\nLoading clusters and running deterministic analysis...")
    test_cases = []
    for clusters_json, _, cluster_id, arch, difficulty, desc in cluster_defs:
        cluster = _load_cluster(clusters_json, cluster_id)
        ta = _load_text_analysis(ta_path, cluster_id)
        if cluster is None or ta is None:
            print(f"  SKIP: {cluster_id} (missing cluster or text analysis)")
            continue
        det = _resolve_fields_deterministic(cluster, ta)
        test_cases.append((cluster, ta, det, arch, difficulty, desc))
        det_fields = len(det["fields"])
        unresolved = len(det.get("unresolved", []))
        print(f"  {arch:>8} {cluster.id:<15} [{difficulty}] "
              f"det_resolved={det_fields} unresolved={unresolved}  {desc}")

    print(f"\n{len(test_cases)} clusters × {len(args.models)} models = "
          f"{len(test_cases) * len(args.models)} runs\n")

    # Run benchmark
    all_scores: list[Score] = []
    all_results: dict[str, dict] = {}

    for model_key in args.models:
        model_name = MODELS[model_key]
        print(f"{'='*70}")
        print(f"Model: {model_key} ({model_name})")
        print(f"{'='*70}")

        model_results = {}

        for cluster, ta, det, arch, difficulty, desc in test_cases:
            sys.stdout.write(f"  {arch:>8} {cluster.id:<15} [{difficulty:>6}] ")
            sys.stdout.flush()

            parsed, tool_calls, latency = _run_one(cluster, ta, det, model_name)
            score = _score_result(cluster, ta, det, parsed, model_key, arch,
                                   difficulty, desc, tool_calls, latency)
            all_scores.append(score)

            model_results[cluster.id] = {
                "parsed": parsed,
                "tool_calls": tool_calls,
                "latency_s": round(latency, 1),
            }

            # Status line
            if score.parsed_ok:
                status = []
                if score.det_overwritten_wrong > 0:
                    status.append(f"BROKE_DET={score.det_overwritten_wrong}")
                if score.unmapped_placeholders > 0:
                    status.append(f"unmapped={score.unmapped_placeholders}")
                if not status:
                    status.append("ok")
                status_str = " ".join(status)
                print(
                    f"fields={score.fields_returned}/{score.expected_placeholders} "
                    f"avg_match={score.avg_match_rate:.2f} "
                    f"tools={tool_calls} {latency:>5.1f}s  {status_str}"
                )
            else:
                print(f"PARSE FAILED ({latency:.1f}s)")

        all_results[model_key] = model_results

        with open(out_dir / f"{model_key}_results.json", "w") as f:
            json.dump(model_results, f, indent=2)

    # ── Generate report ──
    print(f"\n{'='*70}")
    print("COMPARISON REPORT")
    print(f"{'='*70}\n")

    report_lines = []
    model_summaries = {}

    for model_key in args.models:
        scores = [s for s in all_scores if s.model == model_key]
        n = len(scores)
        parsed_ok = sum(1 for s in scores if s.parsed_ok)
        total_expected = sum(s.expected_placeholders for s in scores)
        total_fields_returned = sum(s.fields_returned for s in scores)
        total_det = sum(s.deterministic_fields for s in scores)
        total_det_preserved = sum(s.det_preserved for s in scores)
        total_det_broken = sum(s.det_overwritten_wrong for s in scores)
        total_unmapped_placeholders = sum(s.unmapped_placeholders for s in scores)
        total_unmapped_bits = sum(s.unmapped_bits for s in scores)
        avg_match = (sum(s.avg_match_rate for s in scores if s.parsed_ok) /
                     max(parsed_ok, 1))
        total_tools = sum(s.tool_calls for s in scores)
        avg_latency = sum(s.latency_s for s in scores) / n if n else 0

        coverage_pct = total_fields_returned / total_expected * 100 if total_expected else 0
        det_preservation_pct = (total_det_preserved / total_det * 100
                                 if total_det else 100)

        summary = {
            "parsed_ok": f"{parsed_ok}/{n}",
            "field_coverage": f"{coverage_pct:.0f}%",
            "det_preservation": f"{det_preservation_pct:.0f}%",
            "det_broken": total_det_broken,
            "unmapped_placeholders": total_unmapped_placeholders,
            "unmapped_bits": total_unmapped_bits,
            "avg_match_rate": round(avg_match, 3),
            "total_tool_calls": total_tools,
            "avg_latency_s": round(avg_latency, 1),
        }
        model_summaries[model_key] = summary

        line = (
            f"{model_key:>8}: parsed={parsed_ok}/{n}  "
            f"coverage={coverage_pct:5.1f}%  "
            f"det_preserved={det_preservation_pct:5.1f}%  "
            f"det_broken={total_det_broken}  "
            f"unmapped_ph={total_unmapped_placeholders}  "
            f"avg_match={avg_match:.2f}  "
            f"tools={total_tools}  "
            f"avg_latency={avg_latency:.1f}s"
        )
        report_lines.append(line)
        print(line)

    # Per-cluster comparison
    print(f"\n{'─'*100}")
    header = f"{'Cluster':<16} {'Arch':<8} {'Diff':<8}"
    for m in args.models:
        header += f" │ {m:<18}"
    print(header)
    print(f"{'─'*100}")

    cluster_order = [(c.id, a, d) for c, _, _, a, d, _ in test_cases]
    for cluster_id, arch, difficulty in cluster_order:
        scores_for = [s for s in all_scores if s.cluster_id == cluster_id]
        if not scores_for:
            continue
        row = f"{cluster_id:<16} {arch:<8} {difficulty:<8}"
        for model_key in args.models:
            s = next((s for s in scores_for if s.model == model_key), None)
            if s is None:
                row += f" │ {'—':<18}"
            elif not s.parsed_ok:
                row += f" │ {'PARSE FAIL':<18}"
            else:
                cell = (f"{s.fields_returned}/{s.expected_placeholders}f "
                        f"m={s.avg_match_rate:.2f}")
                if s.det_overwritten_wrong > 0:
                    cell = f"BROKE {s.det_overwritten_wrong}!"
                elif s.unmapped_placeholders > 0:
                    cell += f" !{s.unmapped_placeholders}"
                row += f" │ {cell:<18}"
        print(row)

    # Error details
    errors_found = [s for s in all_scores if s.errors]
    if errors_found:
        print(f"\n{'─'*100}")
        print("ERROR DETAILS (deterministic fields overwritten wrong)")
        print(f"{'─'*100}")
        for s in errors_found:
            print(f"\n  {s.model} / {s.cluster_id} ({s.arch}):")
            for e in s.errors:
                print(f"    - {e}")

    # Save reports
    report_data = {
        "models": args.models,
        "model_ids": {k: MODELS[k] for k in args.models},
        "clusters": [
            {"file": f, "ta": t, "id": cid, "arch": a,
             "difficulty": diff, "desc": d}
            for f, t, cid, a, diff, d in cluster_defs
        ],
        "summaries": model_summaries,
        "scores": [
            {
                "cluster_id": s.cluster_id, "arch": s.arch,
                "difficulty": s.difficulty, "model": s.model,
                "parsed_ok": s.parsed_ok,
                "fields_returned": s.fields_returned,
                "expected_placeholders": s.expected_placeholders,
                "deterministic_fields": s.deterministic_fields,
                "det_preserved": s.det_preserved,
                "det_overwritten_wrong": s.det_overwritten_wrong,
                "llm_only_fields": s.llm_only_fields,
                "avg_match_rate": s.avg_match_rate,
                "unmapped_placeholders": s.unmapped_placeholders,
                "unmapped_bits": s.unmapped_bits,
                "tool_calls": s.tool_calls,
                "latency_s": round(s.latency_s, 1),
                "errors": s.errors,
            }
            for s in all_scores
        ],
    }

    with open(out_dir / "comparison_report.json", "w") as f:
        json.dump(report_data, f, indent=2)

    with open(out_dir / "comparison_report.txt", "w") as f:
        f.write("BIT INTERPRETER MODEL BENCHMARK\n")
        f.write(f"{'='*70}\n\n")
        for line in report_lines:
            f.write(line + "\n")

    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
