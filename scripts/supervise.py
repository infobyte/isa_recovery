#!/usr/bin/env python3
"""Run the supervisor on a cluster's analysis results.

Usage:
    python scripts/supervise.py <clusters_json> <text_analyses_json> <bit_mappings_json> \
        <knowledge_json> <cluster_id> [--model MODEL] [--show-context]

Example:
    python scripts/supervise.py output/clusters.json output/text_analyses.json \
        output/bit_mappings.json output/knowledge.json c_4b_024

Shows the context sent to the LLM, the tool calls made, and the decision.
Unlike the other scripts, this one doesn't save state — it's purely for
inspecting the supervisor's behavior on specific cases.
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

sys.path.insert(0, str(Path(__file__).parent.parent / "isa_recovery"))

from agents.config import ModelConfig, PipelineConfig, ProjectConfig
from agents.models import (
    AddressingModeEntry,
    BitMapping,
    Cluster,
    ClusterMember,
    ClusterStatus,
    FieldMapping,
    FlagModelEntry,
    InstructionEntry,
    KnowledgeCategory,
    KnowledgeEntryV4,
    RegisterEntry,
    RegisterFileEntry,
    TextAnalysis,
    TraitEntry,
)
from agents.supervisor import _build_context, supervisor_node


# ── Loaders ──


def _load_cluster(clusters_json: str, cluster_id: str) -> Cluster:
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


def _load_text_analysis(ta_json: str, cluster_id: str) -> TextAnalysis:
    with open(ta_json) as f:
        data = json.load(f)

    entry = data.get("analyses", {}).get(cluster_id)
    if entry is None:
        print(f"No text analysis for '{cluster_id}'.", file=sys.stderr)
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


def _load_bit_mapping(bm_json: str, cluster_id: str) -> BitMapping:
    with open(bm_json) as f:
        data = json.load(f)

    entry = data.get("mappings", {}).get(cluster_id)
    if entry is None:
        print(f"No bit mapping for '{cluster_id}'.", file=sys.stderr)
        sys.exit(1)

    fields = []
    for f_dict in entry.get("fields", []):
        fields.append(FieldMapping(
            name=f_dict["name"],
            pos_start=f_dict["pos_start"],
            pos_end=f_dict["pos_end"],
            width=f_dict["width"],
            match_rate=f_dict.get("match_rate", 0.0),
            value_mapping=f_dict.get("value_mapping"),
            encoding_type=f_dict.get("encoding_type", "direct"),
        ))

    return BitMapping(
        id=entry.get("id", f"bm_{cluster_id}"),
        cluster_id=cluster_id,
        iteration=0,
        fields=fields,
        unmapped_placeholders=entry.get("unmapped_placeholders", []),
        unmapped_bit_ranges=[tuple(r) for r in entry.get("unmapped_bit_ranges", [])],
        notes=entry.get("notes", []),
        split_request=entry.get("split_request"),
    )


def _load_knowledge(kb_json: str) -> dict[str, KnowledgeEntryV4]:
    """Load knowledge base from JSON (shared loader format with knowledge_manage.py)."""
    if not Path(kb_json).exists():
        return {}
    with open(kb_json) as f:
        data = json.load(f)

    knowledge: dict[str, KnowledgeEntryV4] = {}
    for entry_id, entry_data in data.get("entries", {}).items():
        cat_str = entry_data.get("category", "")
        try:
            cat = KnowledgeCategory(cat_str)
        except ValueError:
            continue

        base = dict(
            id=entry_id,
            category=cat,
            status=entry_data.get("status", "hypothesis"),
            confidence=entry_data.get("confidence", 0.5),
            evidence=entry_data.get("evidence", []),
            created_iteration=entry_data.get("created_iteration", 0),
            last_updated=entry_data.get("last_updated", 0),
        )

        if cat == KnowledgeCategory.REGISTER:
            knowledge[entry_id] = RegisterEntry(
                **base,
                name=entry_data.get("name", ""),
                encoding=entry_data.get("encoding", 0),
                width=entry_data.get("width"),
                role=entry_data.get("role"),
                file=entry_data.get("file", "default"),
            )
        elif cat == KnowledgeCategory.INSTRUCTION:
            fields = []
            for fd in entry_data.get("fields", []):
                fields.append(FieldMapping(
                    name=fd["name"],
                    pos_start=fd["pos_start"],
                    pos_end=fd["pos_end"],
                    width=fd["width"],
                    match_rate=fd.get("match_rate", 0.0),
                    value_mapping=fd.get("value_mapping"),
                    encoding_type=fd.get("encoding_type", "direct"),
                ))
            knowledge[entry_id] = InstructionEntry(
                **base,
                cluster_id=entry_data.get("cluster_id", ""),
                size=entry_data.get("size", 0),
                opcode_mask=entry_data.get("opcode_mask", ""),
                opcode_value=entry_data.get("opcode_value", ""),
                fields=fields,
                text_pattern=entry_data.get("text_pattern", ""),
                description=entry_data.get("description", ""),
                sample_count=entry_data.get("sample_count", 0),
                mnemonic=entry_data.get("mnemonic"),
                instr_category=entry_data.get("instr_category"),
                affects_flags=entry_data.get("affects_flags"),
                branch_info=entry_data.get("branch_info"),
                semantic=entry_data.get("semantic"),
            )
        elif cat == KnowledgeCategory.REGISTER_FILE:
            knowledge[entry_id] = RegisterFileEntry(
                **base,
                file_name=entry_data.get("file_name", "default"),
                register_count=entry_data.get("register_count", 0),
                encoding_width=entry_data.get("encoding_width", 0),
                data_width=entry_data.get("data_width"),
                registers=entry_data.get("registers", []),
                max_encoding=entry_data.get("max_encoding", 0),
                special_roles=entry_data.get("special_roles", {}),
            )
        elif cat == KnowledgeCategory.ADDRESSING_MODE:
            knowledge[entry_id] = AddressingModeEntry(
                **base,
                pattern=entry_data.get("pattern", ""),
                components=entry_data.get("components", []),
                seen_in_instructions=entry_data.get("seen_in_instructions", []),
                calculation=entry_data.get("calculation"),
                access_size=entry_data.get("access_size"),
            )
        elif cat == KnowledgeCategory.FLAG_MODEL:
            knowledge[entry_id] = FlagModelEntry(
                **base,
                flags=entry_data.get("flags", []),
                producers=entry_data.get("producers", []),
                consumers=entry_data.get("consumers", []),
            )
        elif cat == KnowledgeCategory.TRAIT:
            knowledge[entry_id] = TraitEntry(
                **base,
                trait_type=entry_data.get("trait_type", ""),
                value=entry_data.get("value", {}),
            )

    return knowledge


def main():
    parser = argparse.ArgumentParser(
        description="Run supervisor on a cluster's analysis results."
    )
    parser.add_argument("clusters_json", help="Path to clusters JSON from cluster.py")
    parser.add_argument("text_analyses_json", help="Text analyses JSON from text_interpret.py")
    parser.add_argument("bit_mappings_json", help="Bit mappings JSON from bit_interpret.py")
    parser.add_argument("knowledge_json", help="Knowledge base JSON from knowledge_manage.py")
    parser.add_argument("cluster_id", help="Cluster ID to review")
    parser.add_argument(
        "--model", default="claude-sonnet-4-20250514",
        help="Model to use (default: claude-sonnet-4-20250514)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Temperature (default: 0.0)",
    )
    parser.add_argument(
        "--show-context", action="store_true",
        help="Print the full context sent to the LLM",
    )
    args = parser.parse_args()

    # Load everything
    cluster = _load_cluster(args.clusters_json, args.cluster_id)
    ta = _load_text_analysis(args.text_analyses_json, args.cluster_id)
    bm = _load_bit_mapping(args.bit_mappings_json, args.cluster_id)
    knowledge = _load_knowledge(args.knowledge_json)

    print(f"Cluster:     {cluster.id} ({cluster.member_count} members)")
    print(f"Pattern:     {ta.pattern}")
    print(f"KB entries:  {len(knowledge)}")
    print()

    # Build a minimal PipelineState
    state = {
        "current_cluster": cluster.id,
        "clusters": {cluster.id: cluster},
        "knowledge": knowledge,
        "iteration": 0,
        "coverage": 0.0,
        "text_analyses": {f"ta_{cluster.id}": ta},
        "bit_mappings": {f"bm_{cluster.id}": bm},
        "agent_logs": [],
        "iteration_summaries": [],
        "supervisor_decision": "continue",
        "correction_target": None,
        "correction_feedback": None,
    }

    # Optionally show the full context
    if args.show_context:
        print("=" * 70)
        print("CONTEXT SENT TO LLM")
        print("=" * 70)
        print(_build_context(state))
        print()

    # Config
    config = PipelineConfig(
        project=ProjectConfig(name="script", assembly_path=""),
        model=ModelConfig(name=args.model, temperature=args.temperature),
    )

    # Run the supervisor
    print("=" * 70)
    print("SUPERVISOR")
    print("=" * 70)
    result = supervisor_node(state, config)

    # Show tool calls from the log entry
    log_entry = result["agent_logs"][0]
    if log_entry.tools_called:
        print(f"\nTool calls: {len(log_entry.tools_called)}")
        for tc in log_entry.tools_called:
            name = tc.get("tool", tc.get("name", "?"))
            print(f"  → {name}")

    # Show the decision
    print()
    print("-" * 70)
    print("DECISION")
    print("-" * 70)
    decision = result.get("supervisor_decision", "?")
    print(f"  decision:       {decision}")
    print(f"  reasoning:      {log_entry.reasoning[:500]}")
    if decision == "correct":
        print(f"  target:         {result.get('correction_target')}")
        print(f"  feedback:       {result.get('correction_feedback', '')[:500]}")
    print()


if __name__ == "__main__":
    main()
