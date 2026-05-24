#!/usr/bin/env python3
"""Run the text interpreter on a single cluster and accumulate results.

Usage:
    python scripts/text_interpret.py <clusters_json> <cluster_id> <output_json> [--model MODEL]

Example:
    python scripts/text_interpret.py output/clusters.json c_4b_033 output/text_analyses.json
    python scripts/text_interpret.py output/clusters.json c_2b_000 output/text_analyses.json --model claude-haiku-4-5-20251001

The output file accumulates results across runs. If the cluster already has
an entry, it will be replaced.
"""

import argparse
import json
import os
import sys
from dataclasses import asdict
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
from agents.config import (
    ModelConfig,
    PipelineConfig,
    ProjectConfig,
)
from agents.models import Cluster, ClusterMember, TextAnalysis
from agents.text_interpreter import _build_context
from agents.tools import make_text_interpreter_tools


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


def _load_output(path: str) -> dict:
    """Load existing output file, or return empty structure."""
    p = Path(path)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {"analyses": {}}


def _save_output(path: str, data: dict):
    """Write output file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Run text interpreter on a single cluster."
    )
    parser.add_argument("clusters_json", help="Path to clusters JSON from cluster.py")
    parser.add_argument("cluster_id", help="Cluster ID to analyze (e.g., c_4b_033)")
    parser.add_argument("output", help="Path to output JSON (accumulates results)")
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

    # Load cluster
    cluster = _load_cluster(args.clusters_json, args.cluster_id)
    print(f"Cluster: {cluster.id} ({cluster.member_count} members, {cluster.size}-byte)")
    print(f"Pattern: {' '.join(cluster.type_pattern)}")
    print()

    # Build minimal config for the LLM call
    config = PipelineConfig(
        project=ProjectConfig(name="script", assembly_path=""),
        model=ModelConfig(name=args.model, temperature=args.temperature),
    )

    # Build context and tools
    context = _build_context(cluster)
    tools = make_text_interpreter_tools(cluster)
    prompt = load_prompt("text_interpreter")

    # Show what the LLM will see
    print("--- Context sent to LLM ---")
    # Print first part of context (metadata + samples)
    context_lines = context.split("\n")
    for line in context_lines[:30]:
        print(f"  {line}")
    if len(context_lines) > 30:
        print(f"  ... ({len(context_lines) - 30} more lines)")
    print("---")
    print()

    # Call the LLM
    print(f"Calling {args.model}...")
    response_text, tool_log = invoke_agent_loop(
        system_prompt=prompt,
        context_message=context,
        tools=tools,
        config=config,
    )

    # Show tool calls if any
    if tool_log:
        print(f"\nTool calls: {len(tool_log)}")
        for tc in tool_log:
            print(f"  {tc['tool']}({tc['args']})")

    # Parse response
    parsed = parse_json_from_response(response_text)
    if parsed is None:
        print("\nERROR: Could not parse JSON from LLM response.", file=sys.stderr)
        print("Raw response:", file=sys.stderr)
        print(response_text, file=sys.stderr)
        sys.exit(1)

    # Build TextAnalysis
    ta = TextAnalysis(
        id=f"ta_{cluster.id}",
        cluster_id=cluster.id,
        iteration=0,
        pattern=parsed.get("pattern", ""),
        placeholders=parsed.get("placeholders", {}),
        description=parsed.get("description", ""),
        notes=parsed.get("notes", []),
    )

    # Print result
    print(f"\n{'='*60}")
    print(f"Pattern:     {ta.pattern}")
    print(f"Description: {ta.description}")
    print(f"Placeholders:")
    for name, col in sorted(ta.placeholders.items(), key=lambda x: x[1]):
        print(f"  {name}: column {col}")
    if ta.notes:
        print(f"Notes:")
        for note in ta.notes:
            print(f"  - {note}")
    print(f"{'='*60}")

    # Save to output file
    output_data = _load_output(args.output)
    output_data["analyses"][cluster.id] = {
        "id": ta.id,
        "cluster_id": ta.cluster_id,
        "pattern": ta.pattern,
        "placeholders": ta.placeholders,
        "description": ta.description,
        "notes": ta.notes,
    }
    _save_output(args.output, output_data)
    print(f"\nSaved to {args.output} ({len(output_data['analyses'])} total analyses)")


if __name__ == "__main__":
    main()
