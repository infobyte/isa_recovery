"""V4 tool factories for blackboard pipeline agents.

Each factory takes pre-bound state data and returns LangChain tools.
The LLM provides only query parameters.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from langchain_core.tools import tool

from agents.models import (
    BitMapping,
    Cluster,
    ClusterMember,
    InstructionEntry,
    KnowledgeCategory,
    KnowledgeEntryV4,
    RegisterEntry,
    TextAnalysis,
)
from isatools.bit_analysis import identify_fixed_bits
from isatools.bootstrap import tokenize_minimal


def _serialize(obj: Any) -> str:
    """Best-effort JSON serialization for tool return values."""
    try:
        return json.dumps(obj, default=str, indent=2)
    except (TypeError, ValueError):
        return str(obj)


def _member_to_dict(m: ClusterMember) -> dict:
    """Compact member representation for tool output."""
    return {
        "address": hex(m.address),
        "text": m.text,
        "bits": m.bits,
        "tokens": m.tokens,
    }


# ── Text Interpreter Tools ──


def compute_column_stats(cluster: Cluster) -> list[dict]:
    """Compute value frequencies for each token column across all cluster members.

    Returns a list (one per column) of:
        {"column": int, "unique_count": int, "total": int, "values": {tok: count}}
    """
    n_cols = len(cluster.type_pattern)
    col_values: list[dict[str, int]] = [{} for _ in range(n_cols)]
    for m in cluster.members:
        for col, tok in enumerate(m.tokens):
            if col < n_cols:
                col_values[col][tok] = col_values[col].get(tok, 0) + 1
    stats = []
    for col in range(n_cols):
        values = col_values[col]
        stats.append({
            "column": col,
            "unique_count": len(values),
            "total": sum(values.values()),
            "values": dict(sorted(values.items(), key=lambda x: -x[1])),
        })
    return stats


def make_text_interpreter_tools(cluster: Cluster) -> list:
    """Tools for the text interpreter agent."""

    @tool
    def get_samples(n: int = 20, offset: int = 0) -> str:
        """Fetch cluster instruction texts.

        Args:
            n: number of samples to return (default 20)
            offset: starting index (default 0)
        """
        members = cluster.members[offset:offset + n]
        return _serialize([
            {"index": offset + i, "text": m.text, "tokens": m.tokens}
            for i, m in enumerate(members)
        ])

    return [get_samples]


# ── Bit Interpreter Tools ──


def make_bit_interpreter_tools(cluster: Cluster) -> list:
    """Tools for the bit interpreter agent."""

    @tool
    def get_samples(n: int = 20, offset: int = 0) -> str:
        """Fetch cluster instruction texts and bit strings.

        Args:
            n: number of samples to return (default 20)
            offset: starting index (default 0)
        """
        members = cluster.members[offset:offset + n]
        return _serialize([
            {"index": offset + i, "text": m.text, "bits": m.bits, "tokens": m.tokens}
            for i, m in enumerate(members)
        ])

    @tool
    def get_column_values(col_index: int) -> str:
        """Get unique token values in a column with bit string grouping.

        Args:
            col_index: the token column index to inspect
        """
        groups: dict[str, list[str]] = {}
        for m in cluster.members:
            if col_index < len(m.tokens):
                tok = m.tokens[col_index]
                groups.setdefault(tok, []).append(m.bits)
        result = {}
        for tok, bits_list in sorted(groups.items()):
            mask = identify_fixed_bits(bits_list) if len(bits_list) >= 2 else bits_list[0]
            result[tok] = {"count": len(bits_list), "mask": mask}
        return _serialize({
            "column": col_index,
            "groups": result,
        })

    @tool
    def diff_bits(sample_indices: list[int]) -> str:
        """Show bit differences between specific instructions.

        Args:
            sample_indices: list of member indices to compare
        """
        selected = []
        for idx in sample_indices:
            if 0 <= idx < len(cluster.members):
                m = cluster.members[idx]
                selected.append({"index": idx, "text": m.text, "bits": m.bits})
        if len(selected) < 2:
            return _serialize({"error": "Need at least 2 valid indices"})

        # Find differing bit positions (string positions, 0=MSB)
        bits_list = [s["bits"] for s in selected]
        width = len(bits_list[0])
        diff_positions = []
        for pos in range(width):
            vals = {b[pos] for b in bits_list}
            if len(vals) > 1:
                diff_positions.append(pos)

        return _serialize({
            "samples": selected,
            "differing_positions": diff_positions,
            "total_bits": width,
            "fixed_bits": width - len(diff_positions),
        })

    @tool
    def extract_bits(pos_start: int, pos_end: int, n: int = 30, offset: int = 0) -> str:
        """Extract a bit range from cluster members and return the values.

        For each member, extracts bits [pos_start:pos_end] and returns the
        instruction text alongside the decimal, hexadecimal, and binary
        representation of those bits.

        Args:
            pos_start: start bit position (string indexing, 0=MSB)
            pos_end: end bit position (inclusive)
            n: number of samples to return (default 30)
            offset: starting index (default 0)
        """
        if pos_start > pos_end:
            pos_start, pos_end = pos_end, pos_start
        width = pos_end - pos_start + 1
        members = cluster.members[offset:offset + n]
        result = []
        for i, m in enumerate(members):
            field_bits = m.bits[pos_start:pos_end + 1]
            val = int(field_bits, 2)
            result.append({
                "index": offset + i,
                "text": m.text,
                "decimal": val,
                "hex": hex(val),
                "bits": field_bits,
            })
        return _serialize(result)

    return [get_samples, get_column_values, diff_bits, extract_bits]


# ── Knowledge Manager Tools ──


def make_knowledge_manager_tools(
    knowledge: dict[str, KnowledgeEntryV4],
    actions_out: list[dict] | None = None,
    *,
    split_context: dict | None = None,
) -> list:
    """Tools for the knowledge manager agent.

    Note: add_entry and update_entry don't mutate `knowledge` directly.
    They append action dicts to `actions_out` for the node to process.

    Args:
        knowledge: current KB snapshot (read-only for search/get)
        actions_out: mutable list that add/update actions are appended to
        split_context: if provided, enables split_instruction tool.
            Keys: auto_entry, cluster, text_analysis, bit_mapping, iteration,
                  split_fn (the _split_instruction_entry callable)
    """
    if actions_out is None:
        actions_out = []

    @tool
    def get_entry(entry_id: str) -> str:
        """Get a specific knowledge base entry by ID.

        Args:
            entry_id: the entry ID to look up
        """
        entry = knowledge.get(entry_id)
        if entry is None:
            return _serialize({"error": f"Entry not found: {entry_id}"})
        return _serialize(asdict(entry))

    @tool
    def get_instructions(category: str = "", status: str = "") -> str:
        """Get a summary of all instruction entries in the KB.

        Returns id, mnemonic, category, opcode_mask, confidence, status for each.
        Use this to check for opcode overlaps or compare with similar instructions.

        Args:
            category: filter by instruction category (alu, load, store, branch, etc.)
            status: filter by status (hypothesis, confirmed, rejected)
        """
        results = []
        for entry_id, entry in knowledge.items():
            if not isinstance(entry, InstructionEntry):
                continue
            if entry.status == "rejected":
                continue
            if status and entry.status != status:
                continue
            if category and entry.instr_category != category:
                continue
            results.append({
                "id": entry.id,
                "mnemonic": entry.mnemonic,
                "category": entry.instr_category,
                "text_pattern": entry.text_pattern,
                "opcode_mask": entry.opcode_mask,
                "confidence": entry.confidence,
                "status": entry.status,
                "size": entry.size,
            })
        return _serialize(results)

    @tool
    def add_entry(
        entry_id: str,
        category: str,
        status: str,
        confidence: float,
        content: dict,
    ) -> str:
        """Add a new knowledge entry. Returns the entry for state update.

        NOTE: instruction, register, and register_file entries are auto-populated
        from analysis results. Do NOT add these manually — they will already exist.
        Use this for: addressing_mode, flag_model, trait entries.

        Args:
            entry_id: unique ID (e.g., "addressing_mode:reg_offset", "flag_model:default")
            category: addressing_mode, flag_model, or trait
            status: hypothesis, confirmed, or rejected
            confidence: 0.0 to 1.0
            content: category-specific fields:
                addressing_mode: {"pattern": "[{REG}+{IMM}]", "components": ["REG1","IMM1"], "seen_in_instructions": ["c_2b_001"], "calculation": "base + offset"}
                flag_model: {"flags": ["Z","N","C","V"], "producers": [], "consumers": []}
                trait: {"trait_type": "endianness", "value": {"endianness": "little"}}
        """
        if category == "register_file" or entry_id.startswith("register_file:"):
            return _serialize({
                "error": "register_file entries are auto-managed by the pipeline "
                "from individual register entries — do not create them manually. "
                "Update the underlying register entries instead."
            })
        if entry_id in knowledge:
            return _serialize({"error": f"Entry already exists: {entry_id}. Use update_entry."})
        action = {
            "action": "add",
            "entry_id": entry_id,
            "category": category,
            "status": status,
            "confidence": confidence,
            "content": content,
        }
        actions_out.append(action)
        return _serialize(action)

    @tool
    def update_entry(
        entry_id: str,
        updates: dict,
    ) -> str:
        """Update an existing knowledge entry. Returns the update for state application.

        Validates changes to prevent conflicts. Some changes may be rejected
        with an error message — adjust your approach if that happens.

        Args:
            entry_id: the entry ID to update
            updates: fields to change. Common fields: status, confidence, evidence (list).
                instruction: mnemonic, instr_category, affects_flags, branch_info, semantic, description
                register: role, width, file (encoding is auto-populated — avoid changing)
                addressing_mode: pattern, components, seen_in_instructions, calculation, access_size
                flag_model: flags, producers, consumers

        NOTE: register_file entries are auto-derived from individual register
        entries every iteration — updates to them are silently clobbered and
        will be rejected here. Change the underlying register entries instead.
        """
        if entry_id not in knowledge:
            return _serialize({"error": f"Entry not found: {entry_id}"})

        existing = knowledge[entry_id]

        if entry_id.startswith("register_file:"):
            return _serialize({
                "error": f"{entry_id} is auto-managed — fields are rebuilt from "
                "individual register entries each iteration. Update those instead."
            })

        # Validate register encoding changes
        if isinstance(existing, RegisterEntry) and "encoding" in updates:
            if existing.status == "confirmed" or existing.confidence >= 0.9:
                return _serialize({
                    "error": f"Cannot change encoding on {entry_id}: "
                    f"current encoding={existing.encoding} is {existing.status} "
                    f"(confidence={existing.confidence:.2f}, "
                    f"{len(existing.evidence)} clusters). "
                    f"Encoding is auto-populated from bit analysis."
                })

        # Validate duplicate register roles
        if isinstance(existing, RegisterEntry) and "role" in updates:
            new_role = updates["role"]
            if new_role and new_role not in ("gpr",):
                for eid, e in knowledge.items():
                    if (isinstance(e, RegisterEntry) and eid != entry_id
                            and e.role == new_role and e.status != "rejected"):
                        return _serialize({
                            "error": f"Role '{new_role}' already assigned to "
                            f"{eid} (encoding={e.encoding}, "
                            f"confidence={e.confidence:.2f}). "
                            f"Remove the existing role first or choose "
                            f"a different register."
                        })

        action = {
            "action": "update",
            "entry_id": entry_id,
            "updates": updates,
        }
        actions_out.append(action)
        return _serialize(action)

    @tool
    def merge_instructions(keep_id: str, absorb_id: str, reason: str) -> str:
        """Merge two instruction entries that share the same opcode space.

        Use this when two instructions have overlapping opcode patterns and are
        actually the same instruction family (e.g., one is a special case of the other,
        or the assembler displays them differently depending on operand values).

        The kept entry is preserved and widened. The absorbed entry is marked as merged.
        Original entries are preserved (status="merged") for audit trail.

        Args:
            keep_id: instruction entry to keep (the more general form)
            absorb_id: instruction entry to absorb into the kept one
            reason: explanation of why these should be merged
        """
        keep = knowledge.get(keep_id)
        absorb = knowledge.get(absorb_id)

        if not isinstance(keep, InstructionEntry):
            return _serialize({"error": f"Not an instruction entry: {keep_id}"})
        if not isinstance(absorb, InstructionEntry):
            return _serialize({"error": f"Not an instruction entry: {absorb_id}"})
        if keep.size != absorb.size:
            return _serialize({
                "error": f"Cannot merge: different sizes "
                f"({keep.size} vs {absorb.size})"
            })
        if keep.status == "merged" or absorb.status == "merged":
            return _serialize({"error": "Cannot merge an already-merged entry"})

        actions_out.append({
            "action": "merge",
            "keep_id": keep_id,
            "absorb_id": absorb_id,
            "reason": reason,
        })
        return _serialize({
            "merged": True,
            "kept": keep_id,
            "absorbed": absorb_id,
            "reason": reason,
        })

    tools = [get_entry, get_instructions, add_entry, update_entry,
             merge_instructions]

    if split_context is not None:
        @tool
        def split_instruction(field_name: str) -> str:
            """Split the auto-built instruction entry into per-variant entries based on a mnemonic/variant field.

            Use this when a field with value_mapping represents instruction variants (different mnemonics
            or condition codes), NOT register operands.

            Args:
                field_name: the placeholder name to split on (e.g., "WORD1", "COND")
            """
            split_fn = split_context["split_fn"]
            variants = split_fn(
                split_context["auto_entry"],
                split_context["cluster"],
                split_context["text_analysis"],
                split_context["bit_mapping"],
                field_name,
                split_context["iteration"],
            )
            if not variants:
                return _serialize({"error": f"Cannot split on '{field_name}': field not found or has no value_mapping"})

            # Insert variants into knowledge immediately so get_entry/update_entry
            # can find them within the same LLM invocation
            orig_id = split_context["auto_entry"].id
            knowledge.pop(orig_id, None)
            for v in variants:
                knowledge[v.id] = v

            actions_out.append({
                "action": "split",
                "field_name": field_name,
                "variants": variants,
            })
            return _serialize({
                "split_field": field_name,
                "variants_created": [v.id for v in variants],
            })

        tools.append(split_instruction)

    return tools


# ── Supervisor Tools ──


def make_supervisor_tools(
    cluster: Cluster,
    knowledge: dict[str, KnowledgeEntryV4],
    bit_mapping: BitMapping | None = None,
) -> list:
    """Tools for the supervisor agent."""
    from agents.models import (
        AddressingModeEntry,
        FlagModelEntry,
        RegisterEntry,
        RegisterFileEntry,
    )

    @tool
    def get_samples(n: int = 20, offset: int = 0) -> str:
        """Fetch cluster instruction texts and bits for verification.

        Args:
            n: number of samples to return (default 20)
            offset: starting index (default 0)
        """
        members = cluster.members[offset:offset + n]
        return _serialize([
            {"index": offset + i, "text": m.text, "bits": m.bits}
            for i, m in enumerate(members)
        ])

    @tool
    def get_column_values(col_index: int) -> str:
        """Get unique token values in a column.

        Args:
            col_index: the token column index to inspect
        """
        values: dict[str, int] = {}
        for m in cluster.members:
            if col_index < len(m.tokens):
                tok = m.tokens[col_index]
                values[tok] = values.get(tok, 0) + 1
        return _serialize({
            "column": col_index,
            "unique_count": len(values),
            "values": dict(sorted(values.items(), key=lambda x: -x[1])),
        })

    @tool
    def search_kb(category: str = "", query: str = "") -> str:
        """Search knowledge base entries.

        Args:
            category: filter by category (register, instruction, addressing_mode, trait)
            query: substring match against entry ID
        """
        results = []
        for entry_id, entry in knowledge.items():
            if category and entry.category.value != category:
                continue
            if query and query.lower() not in entry_id.lower():
                continue
            results.append({
                "id": entry.id,
                "category": entry.category.value,
                "status": entry.status,
                "confidence": entry.confidence,
            })
        return _serialize(results[:50])

    @tool
    def get_entry(entry_id: str) -> str:
        """Get a specific knowledge base entry.

        Args:
            entry_id: the entry ID to look up
        """
        entry = knowledge.get(entry_id)
        if entry is None:
            return _serialize({"error": f"Entry not found: {entry_id}"})
        return _serialize(asdict(entry))

    @tool
    def get_instructions(category: str = "", status: str = "") -> str:
        """List instruction entries with summary info.

        Returns id, mnemonic, category, text_pattern, opcode_mask, confidence, status.
        Use this to check for opcode overlaps or compare with similar instructions.

        Args:
            category: filter by instruction category (alu, load, store, branch, etc.)
            status: filter by status (hypothesis, confirmed, rejected, merged)
        """
        results = []
        for entry_id, entry in knowledge.items():
            if not isinstance(entry, InstructionEntry):
                continue
            if entry.status == "rejected":
                continue
            if status and entry.status != status:
                continue
            if category and entry.instr_category != category:
                continue
            results.append({
                "id": entry.id,
                "mnemonic": entry.mnemonic,
                "category": entry.instr_category,
                "text_pattern": entry.text_pattern,
                "opcode_mask": entry.opcode_mask,
                "confidence": entry.confidence,
                "status": entry.status,
                "size": entry.size,
            })
        return _serialize(results)

    @tool
    def get_cluster_kb_changes() -> str:
        """Return all KB entries touched by the current cluster.

        Includes:
        - Instruction entry for this cluster (or split variants)
        - Registers whose evidence includes this cluster
        - Register file (always included — updated every cluster)
        - Addressing modes and flag model entries referencing this cluster's instructions
        """
        cluster_id = cluster.id
        instr_prefix = f"instruction:{cluster_id}"

        # Find instruction entries (including split variants)
        instructions = [
            entry for eid, entry in knowledge.items()
            if isinstance(entry, InstructionEntry)
            and (eid == instr_prefix or eid.startswith(f"{instr_prefix}:"))
        ]
        instruction_ids = {i.id for i in instructions}

        # Find registers whose evidence includes this cluster
        registers = [
            entry for entry in knowledge.values()
            if isinstance(entry, RegisterEntry)
            and cluster_id in entry.evidence
            and entry.status != "rejected"
        ]

        # Register file (always include)
        register_files = [
            entry for entry in knowledge.values()
            if isinstance(entry, RegisterFileEntry)
        ]

        # Addressing modes referencing this cluster's instructions
        addr_modes = [
            entry for entry in knowledge.values()
            if isinstance(entry, AddressingModeEntry)
            and any(iid in instruction_ids for iid in entry.seen_in_instructions)
        ]

        # Flag model (always include — producers/consumers are instruction IDs)
        flag_models = [
            entry for entry in knowledge.values()
            if isinstance(entry, FlagModelEntry)
        ]

        return _serialize({
            "cluster_id": cluster_id,
            "instructions": [asdict(i) for i in instructions],
            "registers": [
                {
                    "id": r.id,
                    "name": r.name,
                    "encoding": r.encoding,
                    "role": r.role,
                    "status": r.status,
                    "confidence": r.confidence,
                    "evidence_count": len(r.evidence),
                }
                for r in sorted(registers, key=lambda x: x.encoding)
            ],
            "register_files": [asdict(rf) for rf in register_files],
            "addressing_modes": [asdict(am) for am in addr_modes],
            "flag_models": [asdict(fm) for fm in flag_models],
        })

    @tool
    def verify_field(field_name: str, sample_index: int = 0) -> str:
        """Verify a bit mapping field against actual cluster data.

        Extracts the field value from the sample's bit string using the
        mapped bit positions, and compares with the expected text value.
        Use this instead of doing binary math manually.

        Args:
            field_name: the field to verify (e.g. "REG1", "IMM1")
            sample_index: which cluster member to check (default 0)
        """
        if bit_mapping is None:
            return _serialize({"error": "No bit mapping available for this cluster"})

        # Find the field in the bit mapping
        field_info = None
        for f in bit_mapping.fields:
            if f.name == field_name:
                field_info = f
                break

        if field_info is None:
            available = [f.name for f in bit_mapping.fields]
            return _serialize({
                "error": f"Field '{field_name}' not found in bit mapping",
                "available_fields": available,
            })

        if sample_index >= len(cluster.members):
            return _serialize({
                "error": f"Sample index {sample_index} out of range (0-{len(cluster.members)-1})",
            })

        member = cluster.members[sample_index]
        bits = member.bits
        text = member.text
        tokens = member.tokens

        # Extract field value from bits (MSB string positions)
        field_bits = bits[field_info.pos_start:field_info.pos_end + 1]
        raw_value = int(field_bits, 2) if field_bits else 0

        # Apply encoding
        # Check if the field is signed (from notes or encoding_type)
        is_signed = field_info.encoding_type == "twos_complement"
        if not is_signed and bit_mapping and bit_mapping.notes:
            # Check notes for signed indicators
            for note in bit_mapping.notes:
                if "signed" in note.lower() and field_info.name in note:
                    is_signed = True
                    break

        decoded_value = raw_value
        # Sign-extend first (before any shift)
        if is_signed and raw_value >= (1 << (field_info.width - 1)):
            decoded_value = raw_value - (1 << field_info.width)

        # Then apply shift
        if field_info.encoding_type == "shift_right_1":
            decoded_value = decoded_value * 2

        # Find expected value from text tokens
        expected_text = None
        if field_info.value_mapping:
            # Register field: find which token matches a mapped register name
            for tok in tokens:
                if tok in field_info.value_mapping:
                    expected_encoding = field_info.value_mapping[tok]
                    expected_text = f"{tok} (encoding={expected_encoding})"
                    break
        else:
            # Immediate field: find numeric tokens
            import re
            nums = re.findall(r'-?\d+', text)
            if nums:
                expected_text = ", ".join(nums)

        result = {
            "field": field_name,
            "sample_index": sample_index,
            "text": text,
            "bit_positions": f"[{field_info.pos_start}:{field_info.pos_end}]",
            "width": field_info.width,
            "encoding_type": field_info.encoding_type,
            "field_bits": field_bits,
            "raw_value": raw_value,
            "decoded_value": decoded_value,
            "match_rate": field_info.match_rate,
        }
        if field_info.value_mapping and field_bits:
            # Check if raw value maps to a register
            inv_map = {v: k for k, v in field_info.value_mapping.items()}
            mapped_name = inv_map.get(raw_value)
            if mapped_name:
                result["mapped_to"] = mapped_name
        if expected_text:
            result["expected_from_text"] = expected_text

        return _serialize(result)

    tools = [get_samples, get_column_values, search_kb, get_entry,
             get_instructions, get_cluster_kb_changes, verify_field]
    return tools
