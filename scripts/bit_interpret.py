#!/usr/bin/env python3
"""Run the bit interpreter on a single cluster and accumulate results.

Usage:
    python scripts/bit_interpret.py <clusters_json> <text_analyses_json> <cluster_id> <output_json> [--model MODEL]

Example:
    python scripts/bit_interpret.py output/clusters.json output/text_analyses.json c_4b_033 output/bit_mappings.json
    python scripts/bit_interpret.py output/clusters.json output/text_analyses.json c_4b_033 output/bit_mappings.json --model claude-haiku-4-5-20251001

The output file accumulates results across runs. If the cluster already has
an entry, it will be replaced.

Requires a text analysis for the cluster (run text_interpret.py first).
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

from agents.base import (
    invoke_agent_loop,
    load_prompt,
    parse_json_from_response,
)
from agents.bit_interpreter import (
    _find_contiguous_ranges,
    _format_deterministic_context,
    _resolve_fields_deterministic,
)
from agents.config import (
    ModelConfig,
    PipelineConfig,
    ProjectConfig,
)
from agents.models import Cluster, ClusterMember, FieldMapping, TextAnalysis
from agents.tools import make_bit_interpreter_tools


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
    if len(available) > 20:
        print(f"  ... and {len(available) - 20} more", file=sys.stderr)
    sys.exit(1)


def _load_text_analysis(ta_json: str, cluster_id: str) -> TextAnalysis:
    """Load a TextAnalysis for a cluster from the text analyses JSON."""
    with open(ta_json) as f:
        data = json.load(f)

    entry = data.get("analyses", {}).get(cluster_id)
    if entry is None:
        available = list(data.get("analyses", {}).keys())
        print(f"No text analysis for '{cluster_id}'.", file=sys.stderr)
        print(f"Available: {', '.join(available[:20])}", file=sys.stderr)
        print(f"\nRun text_interpret.py first to generate it.", file=sys.stderr)
        sys.exit(1)

    return TextAnalysis(
        id=entry.get("id", f"ta_{cluster_id}"),
        cluster_id=cluster_id,
        iteration=0,
        pattern=entry["pattern"],
        placeholders=entry["placeholders"],
        description=entry.get("description", ""),
        notes=entry.get("notes", []),
    )


def _load_output(path: str) -> dict:
    """Load existing output file, or return empty structure."""
    p = Path(path)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"mappings": {}}


def _save_output(path: str, data: dict):
    """Write output file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _field_to_dict(f: FieldMapping) -> dict:
    """Convert FieldMapping to JSON-serializable dict."""
    d = {
        "name": f.name,
        "pos_start": f.pos_start,
        "pos_end": f.pos_end,
        "width": f.width,
        "match_rate": f.match_rate,
        "value_mapping": f.value_mapping,
    }
    if f.encoding_type != "direct":
        d["encoding_type"] = f.encoding_type
    return d


def main():
    parser = argparse.ArgumentParser(
        description="Run bit interpreter on a single cluster."
    )
    parser.add_argument("clusters_json", help="Path to clusters JSON from cluster.py")
    parser.add_argument("text_analyses_json", help="Path to text analyses JSON from text_interpret.py")
    parser.add_argument("cluster_id", help="Cluster ID to analyze (e.g., c_4b_033)")
    parser.add_argument("output", help="Path to output JSON (accumulates results)")
    parser.add_argument(
        "--model",
        default="claude-sonnet-4-20250514",
        help="Model to use for LLM fallback (default: claude-sonnet-4-20250514)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature (default: 0.0)",
    )
    parser.add_argument(
        "--force-llm",
        action="store_true",
        help="Force LLM call even if deterministic analysis resolves everything",
    )
    args = parser.parse_args()

    # Load inputs
    cluster = _load_cluster(args.clusters_json, args.cluster_id)
    ta = _load_text_analysis(args.text_analyses_json, args.cluster_id)

    print(f"Cluster: {cluster.id} ({cluster.member_count} members, {cluster.size}-byte)")
    print(f"Bit mask: {cluster.bit_mask}")
    print(f"Pattern: {ta.pattern}")
    print(f"Placeholders: {ta.placeholders}")
    print()

    # Phase 1+2: Deterministic analysis
    print("Running deterministic analysis...")
    det = _resolve_fields_deterministic(cluster, ta)

    # Print results
    print()
    print(f"{'='*70}")
    print("DETERMINISTIC RESULTS")
    print(f"{'='*70}")

    if det["fields"]:
        print()
        print(f"  {'Field':<8} {'Range':<12} {'Width':>5} {'Rate':>6} {'Mode':<18} {'Info'}")
        print(f"  {'-'*8} {'-'*12} {'-'*5} {'-'*6} {'-'*18} {'-'*20}")
        for f in det["fields"]:
            imm = det["imm_details"].get(f.name, {})
            mode = imm.get("mode", "resolved")
            shift = imm.get("shift", 0)
            if f.value_mapping:
                info = f"{len(f.value_mapping)} values"
            elif shift:
                info = f"IMM (÷{1 << shift})"
            else:
                info = "IMM"
            print(f"  {f.name:<8} [{f.pos_start}:{f.pos_end}]{'':<5} {f.width:>5} {f.match_rate:>6.3f} {mode:<18} {info}")

    if det["unresolved"]:
        print(f"\n  Unresolved placeholders: {det['unresolved']}")

    if det["unassigned_bits"]:
        ua_ranges = _find_contiguous_ranges(det["unassigned_bits"])
        ranges_str = ", ".join(f"[{s}:{e}] w={e-s+1}" for s, e in ua_ranges)
        print(f"\n  Unassigned variable bits: {ranges_str} ({len(det['unassigned_bits'])} total)")

    print(f"\n  all_resolved: {det['all_resolved']}")
    print(f"{'='*70}")

    # Decide: skip LLM or call it
    det_split = det.get("split_request")
    skip_llm = det["all_resolved"] and not args.force_llm

    if det_split and not args.force_llm:
        print(f"\nFormat selector detected — split requested (no LLM needed)")
        print(f"  {det_split['reason']}")
        fields = det["fields"]
        unmapped_placeholders = det["unresolved"]
        unmapped_bit_ranges = []
        notes = [f"Format selector detected: {det_split['reason']}"]
        llm_called = False
        split_request = det_split
    elif skip_llm:
        print("\nAll fields resolved deterministically — LLM not needed.")
        fields = det["fields"]
        unmapped_placeholders = []
        unmapped_bit_ranges = []
        notes = ["All fields resolved deterministically"]
        llm_called = False
        split_request = None
    else:
        if det["all_resolved"] and args.force_llm:
            print("\nAll resolved but --force-llm specified — calling LLM anyway.")
        else:
            unresolved_str = ", ".join(det["unresolved"]) if det["unresolved"] else "none"
            print(f"\nLLM needed (unresolved: {unresolved_str}, "
                  f"unassigned: {len(det['unassigned_bits'])} bits)")

        config = PipelineConfig(
            project=ProjectConfig(name="script", assembly_path=""),
            model=ModelConfig(name=args.model, temperature=args.temperature),
        )

        context = _format_deterministic_context(cluster, ta, det)
        tools = make_bit_interpreter_tools(cluster)
        prompt = load_prompt("bit_interpreter")

        # Show context preview
        print(f"\n--- Context sent to LLM (first 30 lines) ---")
        context_lines = context.split("\n")
        for line in context_lines[:30]:
            print(f"  {line}")
        if len(context_lines) > 30:
            print(f"  ... ({len(context_lines) - 30} more lines)")
        print("---")

        print(f"\nCalling {args.model}...")
        response_text, tool_log = invoke_agent_loop(
            system_prompt=prompt,
            context_message=context,
            tools=tools,
            config=config,
        )

        if tool_log:
            print(f"\nTool calls: {len(tool_log)}")
            for tc in tool_log:
                print(f"  {tc['tool']}({tc['args']})")

        parsed = parse_json_from_response(response_text)
        if parsed is None:
            print("\nERROR: Could not parse JSON from LLM response.", file=sys.stderr)
            print("Raw response:", file=sys.stderr)
            print(response_text, file=sys.stderr)
            sys.exit(1)

        # Merge: deterministic results take precedence
        det_by_name = {f.name: f for f in det["fields"]}
        fields = []
        seen = set()
        for f_data in parsed.get("fields", []):
            ps = f_data.get("pos_start", f_data.get("bit_high"))
            pe = f_data.get("pos_end", f_data.get("bit_low"))
            if ps is None or pe is None:
                continue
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

        for df in det["fields"]:
            if df.name not in seen:
                fields.append(df)

        unmapped_placeholders = parsed.get("unmapped_placeholders", [])
        unmapped_bit_ranges = [tuple(r) for r in parsed.get("unmapped_bit_ranges", [])]
        notes = parsed.get("notes", [])
        llm_called = True
        split_request = parsed.get("split_request")

    # Print final result
    print(f"\n{'='*70}")
    label = "(deterministic)"
    if split_request:
        label = "(SPLIT REQUESTED)"
    elif llm_called:
        label = "(deterministic + LLM)"
    print(f"FINAL BIT MAPPING {label}")
    print(f"{'='*70}")
    for f in fields:
        vm_str = f"mapping: {len(f.value_mapping)} values" if f.value_mapping else "IMM"
        source = "det" if f.match_rate >= 0.9 else "LLM"
        print(f"  {f.name:<8} [{f.pos_start}:{f.pos_end}] w={f.width:>2} rate={f.match_rate:.3f} [{source}] {vm_str}")
    if unmapped_placeholders:
        print(f"  Unmapped: {unmapped_placeholders}")
    if unmapped_bit_ranges:
        print(f"  Unmapped bit ranges: {unmapped_bit_ranges}")
    if notes:
        print(f"  Notes:")
        for note in notes:
            print(f"    - {note}")
    print(f"{'='*70}")

    # Save to output file
    output_data = _load_output(args.output)
    output_data["mappings"][cluster.id] = {
        "cluster_id": cluster.id,
        "llm_called": llm_called,
        "all_resolved": det["all_resolved"],
        "fields": [_field_to_dict(f) for f in fields],
        "unmapped_placeholders": unmapped_placeholders,
        "unmapped_bit_ranges": [list(r) for r in unmapped_bit_ranges],
        "notes": notes,
        "unassigned_bits": det["unassigned_bits"],
        "split_request": split_request,
    }
    _save_output(args.output, output_data)
    print(f"\nSaved to {args.output} ({len(output_data['mappings'])} total mappings)")


if __name__ == "__main__":
    main()
