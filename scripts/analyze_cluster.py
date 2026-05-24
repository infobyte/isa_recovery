#!/usr/bin/env python3
"""Full analysis pipeline for a single cluster: text interpret → bit interpret → split → repeat.

Usage:
    python scripts/analyze_cluster.py <clusters_json> <cluster_id> <output_dir> [--model MODEL]

Example:
    python scripts/analyze_cluster.py integration_tests/pi32v2/clusters.json c_4b_229 output/analysis
    python scripts/analyze_cluster.py /tmp/legv8_clusters.json c_4b_032 output/analysis --model claude-haiku-4-5-20251001

Output directory will contain:
    - text_analyses.json   (accumulated text analyses)
    - bit_mappings.json    (accumulated bit mappings)
    - summary.txt          (human-readable summary)
"""

import argparse
import json
import os
import sys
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
from agents.bit_interpreter import (
    _find_contiguous_ranges,
    _format_deterministic_context,
    _resolve_fields_deterministic,
    split_cluster_by_bit,
)
from agents.config import ModelConfig, PipelineConfig, ProjectConfig
from agents.models import Cluster, ClusterMember, FieldMapping, TextAnalysis
from agents.text_interpreter import _build_context as _build_text_context
from agents.tools import make_bit_interpreter_tools, make_text_interpreter_tools


MAX_SPLIT_DEPTH = 3


def _load_cluster(clusters_json: str, cluster_id: str) -> Cluster:
    """Load a single cluster from the clusters JSON file."""
    with open(clusters_json) as f:
        data = json.load(f)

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

    available = [c["id"] for c in data["clusters"]]
    print(f"Cluster '{cluster_id}' not found.", file=sys.stderr)
    print(f"Available: {', '.join(available[:20])}", file=sys.stderr)
    sys.exit(1)


def _run_text_interpreter(cluster: Cluster, config: PipelineConfig) -> TextAnalysis | None:
    """Run text interpreter on a cluster, return TextAnalysis or None on failure."""
    context = _build_text_context(cluster)
    tools = make_text_interpreter_tools(cluster)
    prompt = load_prompt("text_interpreter")

    response_text, tool_log = invoke_agent_loop(
        system_prompt=prompt,
        context_message=context,
        tools=tools,
        config=config,
    )

    parsed = parse_json_from_response(response_text)
    if parsed is None:
        return None

    return TextAnalysis(
        id=f"ta_{cluster.id}",
        cluster_id=cluster.id,
        iteration=0,
        pattern=parsed.get("pattern", ""),
        placeholders=parsed.get("placeholders", {}),
        description=parsed.get("description", ""),
        notes=parsed.get("notes", []),
    )


def _run_bit_interpreter_llm(
    cluster: Cluster,
    ta: TextAnalysis,
    det_results: dict,
    config: PipelineConfig,
) -> dict:
    """Run LLM bit interpreter, merge with deterministic results."""
    context = _format_deterministic_context(cluster, ta, det_results)
    tools = make_bit_interpreter_tools(cluster)
    prompt = load_prompt("bit_interpreter")

    response_text, tool_log = invoke_agent_loop(
        system_prompt=prompt,
        context_message=context,
        tools=tools,
        config=config,
    )

    parsed = parse_json_from_response(response_text)
    if parsed is None:
        return {
            "fields": det_results["fields"],
            "unmapped_placeholders": det_results["unresolved"],
            "unmapped_bit_ranges": [],
            "notes": ["ERROR: Could not parse LLM response"],
            "split_request": None,
            "tool_calls": len(tool_log),
        }

    # Merge: deterministic results take precedence
    det_by_name = {f.name: f for f in det_results["fields"]}
    fields = []
    seen = set()
    for f_data in parsed.get("fields", []):
        ps = f_data.get("pos_start", f_data.get("bit_high"))
        pe = f_data.get("pos_end", f_data.get("bit_low"))
        if ps is None or pe is None:
            continue
        try:
            ps, pe = int(ps), int(pe)
        except (ValueError, TypeError):
            continue  # skip malformed field
        if ps > pe:
            ps, pe = pe, ps
        name = f_data["name"]
        if name in det_by_name:
            fields.append(det_by_name[name])
        else:
            fields.append(FieldMapping(
                name=name,
                pos_start=ps,
                pos_end=pe,
                width=f_data.get("width", pe - ps + 1),
                match_rate=min(f_data.get("match_rate", 0.0), 0.8),
                value_mapping=f_data.get("value_mapping"),
            ))
        seen.add(name)

    for df in det_results["fields"]:
        if df.name not in seen:
            fields.append(df)

    return {
        "fields": fields,
        "unmapped_placeholders": parsed.get("unmapped_placeholders", []),
        "unmapped_bit_ranges": [tuple(r) for r in parsed.get("unmapped_bit_ranges", [])],
        "notes": parsed.get("notes", []),
        "split_request": parsed.get("split_request"),
        "tool_calls": len(tool_log),
    }


def _field_to_dict(f: FieldMapping) -> dict:
    return {
        "name": f.name,
        "pos_start": f.pos_start,
        "pos_end": f.pos_end,
        "width": f.width,
        "match_rate": f.match_rate,
        "value_mapping": f.value_mapping,
    }


def _analyze_cluster(
    cluster: Cluster,
    config: PipelineConfig,
    results: dict,
    depth: int = 0,
) -> None:
    """Analyze a single cluster through the full pipeline. Recurses on splits."""
    indent = "  " * depth
    print(f"\n{indent}{'='*60}")
    print(f"{indent}Analyzing: {cluster.id} ({cluster.member_count} members, {cluster.size}-byte)")
    print(f"{indent}Mask: {cluster.bit_mask}")
    print(f"{indent}{'='*60}")

    # Step 1: Text interpreter
    print(f"{indent}Running text interpreter...")
    ta = _run_text_interpreter(cluster, config)
    if ta is None:
        print(f"{indent}ERROR: Text interpreter failed")
        return

    print(f"{indent}  Pattern: {ta.pattern}")
    print(f"{indent}  Description: {ta.description}")

    results["text_analyses"][cluster.id] = {
        "id": ta.id,
        "cluster_id": ta.cluster_id,
        "pattern": ta.pattern,
        "placeholders": ta.placeholders,
        "description": ta.description,
        "notes": ta.notes,
    }

    # Step 2: Deterministic bit analysis
    print(f"{indent}Running deterministic bit analysis...")
    det = _resolve_fields_deterministic(cluster, ta)

    for f in det["fields"]:
        vm_str = f"{len(f.value_mapping)} vals" if f.value_mapping else "IMM"
        print(f"{indent}  {f.name}: [{f.pos_start}:{f.pos_end}] w={f.width} {vm_str}")
    if det["unresolved"]:
        print(f"{indent}  Unresolved: {det['unresolved']}")
    if det["unassigned_bits"]:
        print(f"{indent}  Unassigned: {len(det['unassigned_bits'])} bits")

    # Step 3: Check for split
    det_split = det.get("split_request")
    split_request = None

    if det_split:
        split_request = det_split
        print(f"{indent}  SPLIT DETECTED: {det_split['reason']}")
    elif det["all_resolved"]:
        print(f"{indent}  All resolved deterministically!")
    else:
        # Need LLM
        print(f"{indent}Running LLM bit interpreter...")
        llm_result = _run_bit_interpreter_llm(cluster, ta, det, config)
        print(f"{indent}  Tool calls: {llm_result['tool_calls']}")

        for f in llm_result["fields"]:
            if f.name not in {df.name for df in det["fields"]}:
                vm_str = f"{len(f.value_mapping)} vals" if f.value_mapping else "IMM"
                print(f"{indent}  LLM → {f.name}: [{f.pos_start}:{f.pos_end}] w={f.width} {vm_str}")

        if llm_result.get("split_request"):
            split_request = llm_result["split_request"]
            print(f"{indent}  LLM SPLIT REQUEST: {split_request['reason']}")

        det["fields"] = llm_result["fields"]
        det["unresolved"] = llm_result.get("unmapped_placeholders", [])

    # Save bit mapping
    results["bit_mappings"][cluster.id] = {
        "cluster_id": cluster.id,
        "fields": [_field_to_dict(f) for f in det["fields"]],
        "unmapped_placeholders": det.get("unresolved", []),
        "unassigned_bits": det["unassigned_bits"],
        "split_request": split_request,
        "all_resolved": det["all_resolved"],
    }

    # Step 4: Handle split
    if split_request and depth < MAX_SPLIT_DEPTH:
        bit_pos = split_request["bit_position"]
        print(f"\n{indent}Splitting {cluster.id} at bit {bit_pos}...")

        c0, c1 = split_cluster_by_bit(cluster, bit_pos)

        if c0.member_count == 0 or c1.member_count == 0:
            print(f"{indent}  Split produced empty sub-cluster, skipping")
            return

        print(f"{indent}  → {c0.id} ({c0.member_count} members)")
        print(f"{indent}  → {c1.id} ({c1.member_count} members)")

        results["splits"].append({
            "original": cluster.id,
            "bit_position": bit_pos,
            "reason": split_request.get("reason", ""),
            "sub_clusters": [c0.id, c1.id],
        })

        # Recurse on sub-clusters
        _analyze_cluster(c0, config, results, depth + 1)
        _analyze_cluster(c1, config, results, depth + 1)

    elif split_request and depth >= MAX_SPLIT_DEPTH:
        print(f"{indent}  Max split depth ({MAX_SPLIT_DEPTH}) reached, not splitting further")


def main():
    parser = argparse.ArgumentParser(
        description="Full analysis pipeline for a single cluster with automatic splitting."
    )
    parser.add_argument("clusters_json", help="Path to clusters JSON from cluster.py")
    parser.add_argument("cluster_id", help="Cluster ID to analyze (e.g., c_4b_229)")
    parser.add_argument("output_dir", help="Directory for output files")
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-20250514",
        help="Model to use (default: claude-sonnet-4-20250514)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature (default: 0.0)",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cluster = _load_cluster(args.clusters_json, args.cluster_id)

    config = PipelineConfig(
        project=ProjectConfig(name="script", assembly_path=""),
        model=ModelConfig(name=args.model, temperature=args.temperature),
    )

    results = {
        "source_cluster": args.cluster_id,
        "model": args.model,
        "text_analyses": {},
        "bit_mappings": {},
        "splits": [],
    }

    _analyze_cluster(cluster, config, results, depth=0)

    # Save results
    with open(out_dir / "text_analyses.json", "w") as f:
        json.dump({"analyses": results["text_analyses"]}, f, indent=2)

    with open(out_dir / "bit_mappings.json", "w") as f:
        json.dump({"mappings": results["bit_mappings"]}, f, indent=2)

    # Write summary
    summary_lines = [
        f"Analysis of {args.cluster_id}",
        f"Model: {args.model}",
        f"",
    ]

    if results["splits"]:
        summary_lines.append("Splits:")
        for s in results["splits"]:
            summary_lines.append(f"  {s['original']} → {s['sub_clusters']} (bit {s['bit_position']}: {s['reason']})")
        summary_lines.append("")

    summary_lines.append("Results:")
    for cid, bm in results["bit_mappings"].items():
        sr = " [SPLIT]" if bm.get("split_request") else ""
        ar = " [ALL RESOLVED]" if bm.get("all_resolved") else ""
        summary_lines.append(f"  {cid}{sr}{ar}:")
        for f in bm["fields"]:
            vm = f"{len(f['value_mapping'])} vals" if f["value_mapping"] else "IMM"
            summary_lines.append(f"    {f['name']:>6}: [{f['pos_start']}:{f['pos_end']}] w={f['width']} rate={f['match_rate']:.3f} {vm}")
        if bm["unmapped_placeholders"]:
            summary_lines.append(f"    Unmapped: {bm['unmapped_placeholders']}")
        if bm["unassigned_bits"]:
            summary_lines.append(f"    Unassigned: {len(bm['unassigned_bits'])} bits")

    summary = "\n".join(summary_lines)

    with open(out_dir / "summary.txt", "w") as f:
        f.write(summary + "\n")

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(summary)
    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
