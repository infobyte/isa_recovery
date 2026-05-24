#!/usr/bin/env python3
"""Run the knowledge manager on a single cluster and accumulate results.

Usage:
    python scripts/knowledge_manage.py <clusters_json> <text_analyses_json> <bit_mappings_json> <cluster_id> <output_json> [--model MODEL] [--knowledge KB_JSON]

Example:
    python scripts/knowledge_manage.py output/clusters.json output/text_analyses.json output/bit_mappings.json c_4b_024 output/knowledge.json
    python scripts/knowledge_manage.py output/clusters.json output/text_analyses.json output/bit_mappings.json c_4b_024 output/knowledge.json --knowledge output/knowledge.json

The output file accumulates results across runs. Pass --knowledge to load
existing KB entries (for testing cross-cluster reasoning, conflict detection, etc.).

Requires text analysis and bit mapping for the cluster (run text_interpret.py and bit_interpret.py first).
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

from agents.base import invoke_with_retries, load_prompt
from agents.config import ModelConfig, PipelineConfig, ProjectConfig
from agents.knowledge_manager import (
    _auto_build_instruction_entry,
    _auto_register_registers,
    _auto_promote,
    _build_register_file,
    _classify_value_mapped_fields,
    _compute_opcode_mask,
    _detect_conflicts,
    _build_context,
    _build_knowledge_entry,
    _split_instruction_entry,
    _normalize_field_dict,
    _verify_branch_info,
)
from agents.models import (
    BitMapping,
    Cluster,
    ClusterMember,
    FieldMapping,
    FlagModelEntry,
    InstructionEntry,
    KnowledgeCategory,
    KnowledgeEntryV4,
    RegisterEntry,
    RegisterFileEntry,
    TextAnalysis,
    TraitEntry,
    AddressingModeEntry,
)
from agents.tools import make_knowledge_manager_tools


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


def _load_text_analysis(ta_json: str, cluster_id: str) -> TextAnalysis:
    """Load a TextAnalysis for a cluster."""
    with open(ta_json) as f:
        data = json.load(f)

    entry = data.get("analyses", {}).get(cluster_id)
    if entry is None:
        available = list(data.get("analyses", {}).keys())
        print(f"No text analysis for '{cluster_id}'.", file=sys.stderr)
        print(f"Available: {', '.join(available[:20])}", file=sys.stderr)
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
    """Load a BitMapping for a cluster."""
    with open(bm_json) as f:
        data = json.load(f)

    entry = data.get("mappings", {}).get(cluster_id)
    if entry is None:
        available = list(data.get("mappings", {}).keys())
        print(f"No bit mapping for '{cluster_id}'.", file=sys.stderr)
        print(f"Available: {', '.join(available[:20])}", file=sys.stderr)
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
    """Load existing knowledge base from JSON."""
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


def _serialize_entry(entry: KnowledgeEntryV4) -> dict:
    """Serialize a KB entry to JSON-compatible dict."""
    d = asdict(entry)
    # Convert enums
    d["category"] = entry.category.value
    # Convert FieldMapping lists for InstructionEntry
    if isinstance(entry, InstructionEntry):
        d["fields"] = [
            {
                "name": f.name,
                "pos_start": f.pos_start,
                "pos_end": f.pos_end,
                "width": f.width,
                "match_rate": f.match_rate,
                "value_mapping": f.value_mapping,
            }
            for f in entry.fields
        ]
    return d


def _save_knowledge(path: str, knowledge: dict[str, KnowledgeEntryV4]):
    """Save knowledge base to JSON."""
    entries = {}
    for entry_id, entry in sorted(knowledge.items()):
        entries[entry_id] = _serialize_entry(entry)
    with open(path, "w") as f:
        json.dump({"entries": entries}, f, indent=2, default=str)


def main():
    parser = argparse.ArgumentParser(
        description="Run knowledge manager on a single cluster."
    )
    parser.add_argument("clusters_json", help="Path to clusters JSON from cluster.py")
    parser.add_argument("text_analyses_json", help="Path to text analyses JSON from text_interpret.py")
    parser.add_argument("bit_mappings_json", help="Path to bit mappings JSON from bit_interpret.py")
    parser.add_argument("cluster_id", help="Cluster ID to analyze (e.g., c_4b_024)")
    parser.add_argument("output", help="Path to output knowledge JSON (accumulates results)")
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
    parser.add_argument(
        "--knowledge",
        metavar="KB_JSON",
        help="Load existing knowledge base (for cross-cluster testing)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run only the deterministic phase, skip the LLM call",
    )
    args = parser.parse_args()

    # Load inputs
    cluster = _load_cluster(args.clusters_json, args.cluster_id)
    ta = _load_text_analysis(args.text_analyses_json, args.cluster_id)
    bm = _load_bit_mapping(args.bit_mappings_json, args.cluster_id)

    print(f"Cluster: {cluster.id} ({cluster.member_count} members, {cluster.size}-byte)")
    print(f"Pattern: {ta.pattern}")
    print(f"Description: {ta.description}")
    print(f"Fields: {len(bm.fields)}")
    for f in bm.fields:
        vm = f"mapping={len(f.value_mapping)} values" if f.value_mapping else "numeric"
        print(f"  {f.name}: [{f.pos_start}:{f.pos_end}] w={f.width} match={f.match_rate:.0%} {vm}")
    print()

    # Load existing KB or start empty
    if args.knowledge:
        knowledge = _load_knowledge(args.knowledge)
        print(f"Loaded existing KB: {len(knowledge)} entries")
    else:
        knowledge = {}

    config = PipelineConfig(
        project=ProjectConfig(name="script", assembly_path=""),
        model=ModelConfig(name=args.model, temperature=args.temperature),
    )

    # ── Phase 1: Deterministic ──
    print("=" * 60)
    print("PHASE 1: Deterministic")
    print("=" * 60)

    # Auto-build instruction entry
    instr_id = f"instruction:{cluster.id}"
    existing_instr = knowledge.get(instr_id)
    if isinstance(existing_instr, InstructionEntry):
        auto_entry = _auto_build_instruction_entry(
            cluster, ta, bm, 0, existing=existing_instr,
        )
    else:
        auto_entry = _auto_build_instruction_entry(cluster, ta, bm, 0)
    knowledge[instr_id] = auto_entry
    print(f"\n[AUTO] {instr_id}")
    print(f"  opcode_mask: {auto_entry.opcode_mask}")
    print(f"  confidence: {auto_entry.confidence:.2f}")

    # Auto-register registers
    reg_changes = _auto_register_registers(bm, cluster.id, 0, knowledge)
    if reg_changes:
        print(f"\nRegisters:")
        for c in reg_changes:
            print(f"  {c}")
    else:
        print(f"\nRegisters: no new registers")

    # Auto-promote
    promote_changes = _auto_promote(knowledge, config)
    if promote_changes:
        print(f"\nPromotions:")
        for c in promote_changes:
            print(f"  {c}")

    # Build register file
    rf_changes = _build_register_file(knowledge, 0)
    if rf_changes:
        rf = next(
            (e for e in knowledge.values() if isinstance(e, RegisterFileEntry)),
            None,
        )
        if rf:
            print(f"\nRegister file: {rf.register_count} registers, "
                  f"{rf.encoding_width}-bit encoding, max={rf.max_encoding}")
            if rf.special_roles:
                print(f"  Roles: {rf.special_roles}")

    # Classify fields
    reg_fields, ambiguous_fields = _classify_value_mapped_fields(bm, knowledge)
    if reg_fields:
        print(f"\nRegister fields: {[f.name for f in reg_fields]}")
    if ambiguous_fields:
        print(f"\nAmbiguous fields: {[f.name for f in ambiguous_fields]}")

    # Detect conflicts
    conflicts = _detect_conflicts(cluster, bm, knowledge)
    if conflicts:
        print(f"\nConflicts detected:")
        for c in conflicts:
            print(f"  ⚠ {c}")

    if args.no_llm:
        print("\n" + "=" * 60)
        print("SKIPPING LLM (--no-llm)")
        print("=" * 60)
        _save_knowledge(args.output, knowledge)
        print(f"\nSaved {len(knowledge)} entries to {args.output}")
        return

    # ── Phase 2: LLM ──
    print("\n" + "=" * 60)
    print("PHASE 2: LLM Call")
    print("=" * 60)

    prompt = load_prompt("knowledge_manager")
    context = _build_context(
        cluster, ta, bm, knowledge,
        ambiguous_fields=ambiguous_fields or None,
        conflicts=conflicts or None,
    )

    actions_out: list[dict] = []
    split_context = None
    if ambiguous_fields:
        split_context = {
            "auto_entry": auto_entry,
            "cluster": cluster,
            "text_analysis": ta,
            "bit_mapping": bm,
            "iteration": 0,
            "split_fn": _split_instruction_entry,
        }
    tools = make_knowledge_manager_tools(
        knowledge, actions_out, split_context=split_context,
    )

    response_text, tool_log = invoke_with_retries(
        system_prompt=prompt,
        context_message=context,
        tools=tools,
        config=config,
        agent="knowledge_manager",
        iteration=0,
    )

    # Show tool calls
    if tool_log:
        print(f"\nTool calls: {len(tool_log)}")
        for tc in tool_log:
            name = tc.get("tool", tc.get("name", "?"))
            print(f"  → {name}")

    # ── Phase 3: Process actions ──
    print("\n" + "=" * 60)
    print("PHASE 3: Process Actions")
    print("=" * 60)

    for action in actions_out:
        act_type = action.get("action", "?")
        if act_type == "add":
            entry = _build_knowledge_entry(action, cluster.id, 0)
            if entry:
                knowledge[entry.id] = entry
                print(f"  [ADD] {entry.id} ({entry.category.value})")
        elif act_type == "update":
            entry_id = action.get("entry_id", "")
            updates = action.get("updates", {})
            if entry_id in knowledge:
                existing = knowledge[entry_id]
                for key, val in updates.items():
                    if key == "evidence" and isinstance(val, list):
                        existing.evidence = list(set(existing.evidence + val))
                    elif hasattr(existing, key):
                        setattr(existing, key, val)
                print(f"  [UPDATE] {entry_id}: {list(updates.keys())}")
        elif act_type == "split":
            variants = action.get("variants", [])
            orig_id = f"instruction:{cluster.id}"
            knowledge.pop(orig_id, None)
            for v in variants:
                knowledge[v.id] = v
                print(f"  [SPLIT] {v.id}")
        elif act_type == "merge":
            keep_id = action["keep_id"]
            absorb_id = action["absorb_id"]
            keep = knowledge.get(keep_id)
            absorb = knowledge.get(absorb_id)
            if isinstance(keep, InstructionEntry) and isinstance(absorb, InstructionEntry):
                # Widen opcode mask
                if len(keep.opcode_mask) == len(absorb.opcode_mask):
                    merged_mask = []
                    merged_value = []
                    for i in range(len(keep.opcode_mask)):
                        km, am = keep.opcode_mask[i], absorb.opcode_mask[i]
                        kv, av = keep.opcode_value[i], absorb.opcode_value[i]
                        if km == "x" or am == "x" or kv != av:
                            merged_mask.append("x")
                            merged_value.append("0")
                        else:
                            merged_mask.append(km)
                            merged_value.append(kv)
                    keep.opcode_mask = "".join(merged_mask)
                    keep.opcode_value = "".join(merged_value)
                keep.evidence = list(set(keep.evidence + absorb.evidence))
                keep.sample_count += absorb.sample_count
                absorb.status = "merged"
                print(f"  [MERGE] {absorb_id} → {keep_id}: {action.get('reason', '')}")

    if not actions_out:
        print("  (no actions from LLM)")

    # ── Phase 4: Verify branch_info on current cluster ──
    # Mirrors the post-LLM verification pass in knowledge_manager_node so
    # this script exercises the full end-to-end behavior.
    print("\n" + "=" * 60)
    print("PHASE 4: Verify branch_info")
    print("=" * 60)
    verified_any = False
    for entry_id, entry in list(knowledge.items()):
        if not isinstance(entry, InstructionEntry):
            continue
        if not entry.branch_info:
            continue
        if cluster.id not in entry.evidence:
            continue
        matches, total, failures, isa_switch = _verify_branch_info(
            cluster, ta, bm, entry.branch_info,
        )
        verified_any = True
        if total == 0:
            print(f"  {entry_id}: unverifiable (total=0)")
            continue
        bi = entry.branch_info
        rate = matches / total
        print(
            f"  {entry_id}: formula "
            f"relative_to={bi.get('relative_to')} scale={bi.get('scale')} "
            f"signed={bi.get('signed')} → {matches}/{total} samples "
            f"({rate:.0%})"
        )
        if isa_switch:
            entry.branch_info["isa_switch_bit"] = True
            off_by_one = total - matches
            print(
                f"    ⓘ ISA-SWITCH bit detected: {off_by_one}/{total} samples "
                f"have LSB=1 (MIPS jalx / ARM bx/blx style). Formula is "
                f"correct; annotated isa_switch_bit=true."
            )
        elif rate < 0.95:
            if entry.status == "confirmed":
                entry.status = "hypothesis"
            entry.confidence = min(entry.confidence, 0.5)
            entry.evidence.extend(
                f"branch_info_verify_fail: {msg}" for msg in failures
            )
            print(f"    ⚠ DOWNGRADED to hypothesis (confidence→{entry.confidence})")
            for msg in failures:
                print(f"    ↳ {msg}")
    if not verified_any:
        print("  (no entries with branch_info tied to this cluster)")

    # ── Summary ──
    print("\n" + "=" * 60)
    print("RESULT SUMMARY")
    print("=" * 60)

    # Show the instruction entry
    instr = knowledge.get(instr_id)
    if isinstance(instr, InstructionEntry):
        print(f"\nInstruction: {instr.id}")
        print(f"  Mnemonic: {instr.mnemonic}")
        print(f"  Category: {instr.instr_category}")
        print(f"  Semantic: {instr.semantic}")
        print(f"  Affects flags: {instr.affects_flags}")
        if instr.branch_info:
            print(f"  Branch info: {json.dumps(instr.branch_info)}")
        print(f"  Confidence: {instr.confidence:.2f} ({instr.status})")
    else:
        # Check for split variants
        prefix = f"instruction:{cluster.id}:"
        variants = [
            (eid, e) for eid, e in knowledge.items()
            if eid.startswith(prefix) and isinstance(e, InstructionEntry)
        ]
        if variants:
            print(f"\nInstruction split into {len(variants)} variants:")
            for eid, v in variants:
                print(f"  {eid}: mnemonic={v.mnemonic}, category={v.instr_category}")

    # KB stats
    by_cat: dict[str, int] = {}
    by_status: dict[str, int] = {}
    for e in knowledge.values():
        cat = e.category.value
        by_cat[cat] = by_cat.get(cat, 0) + 1
        by_status[e.status] = by_status.get(e.status, 0) + 1

    print(f"\nKB totals: {len(knowledge)} entries")
    for cat, count in sorted(by_cat.items()):
        print(f"  {cat}: {count}")
    status_str = ", ".join(f"{s}={c}" for s, c in sorted(by_status.items()))
    print(f"  status: {status_str}")

    # Save
    _save_knowledge(args.output, knowledge)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent / "isa_recovery"))
    main()
