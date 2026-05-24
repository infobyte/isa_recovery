"""V4 bootstrap node — parses inputs, clusters instructions, initializes blackboard.

Steps:
1. parse_objdump() → instruction list
2. cluster_instructions() → raw clusters
3. identify_fixed_bits() per cluster → bit masks
4. Convert to Cluster/ClusterMember objects with IDs
5. Write architecture traits to knowledge
6. Return v4 PipelineState
"""

from __future__ import annotations

import logging
import time

from agents.base import make_log_entry
from agents.config import PipelineConfig
from agents.checkpoint import (
    reconstruct_bit_mappings,
    reconstruct_iteration_summaries,
    reconstruct_text_analyses,
    reconstruct_v4_knowledge,
)
from agents.models import (
    Cluster,
    ClusterMember,
    ClusterStatus,
    KnowledgeCategory,
    TraitEntry,
)
from agents.state import PipelineState
from isatools.binary_utils import (
    compute_instruction_size_distribution,
    parse_objdump,
)
from isatools.bit_analysis import identify_fixed_bits
from isatools.bootstrap import cluster_instructions, tokenize_minimal
from isatools.cluster_subsplit import (
    SubSplitConfig as _SubSplitModuleConfig,
    subsplit_clusters,
)
from isatools.length_encoding import discover_length_encoding

logger = logging.getLogger(__name__)


def _build_clusters(
    raw_clusters: list[list[dict]],
) -> dict[str, Cluster]:
    """Convert raw cluster dicts to Cluster objects with IDs and bit masks."""
    clusters: dict[str, Cluster] = {}
    # Track index per byte size for readable IDs
    size_counters: dict[int, int] = {}

    for raw in raw_clusters:
        if not raw:
            continue

        # All members in a cluster share byte size
        first_bytes = bytes.fromhex(raw[0]["bytes"])
        size = len(first_bytes)

        idx = size_counters.get(size, 0)
        size_counters[size] = idx + 1
        cluster_id = f"c_{size}b_{idx:03d}"

        # Build members
        members: list[ClusterMember] = []
        bit_strings: list[str] = []
        for item in raw:
            tokens = tokenize_minimal(item["text"])
            members.append(ClusterMember(
                address=item["address"],
                raw_bytes=bytes.fromhex(item["bytes"]),
                text=item["text"],
                bits=item["bits"],
                tokens=tokens,
            ))
            bit_strings.append(item["bits"])

        # Derive type pattern from first member's tokens
        type_pattern = tuple(_token_type(t) for t in members[0].tokens)

        # Compute bit mask
        bit_mask = identify_fixed_bits(bit_strings) if bit_strings else ""

        clusters[cluster_id] = Cluster(
            id=cluster_id,
            size=size,
            type_pattern=type_pattern,
            bit_mask=bit_mask,
            member_count=len(members),
            members=members,
            status=ClusterStatus.PENDING,
        )

    return clusters


def _token_type(tok: str) -> str:
    """Classify token: NUM, WORD, or literal symbol. Mirrors isatools.bootstrap._token_type."""
    if tok == "NUM":
        return "NUM"
    if not any(c.isalnum() for c in tok):
        return tok
    return "WORD"


def next_cluster(
    clusters: dict[str, Cluster],
    priority_clusters: set[str] | None = None,
) -> str | None:
    """Pick next pending cluster. Priority: more members, then more fixed bits.

    If *priority_clusters* is non-empty and any of them are still PENDING,
    selects from that subset only.  Otherwise falls back to the full queue.

    Returns cluster ID or None if queue empty.
    """
    pending = [
        c for c in clusters.values()
        if c.status == ClusterStatus.PENDING
    ]
    if not pending:
        return None

    # Narrow to user-priority subset if any are still pending
    if priority_clusters:
        priority_pending = [c for c in pending if c.id in priority_clusters]
        if priority_pending:
            pending = priority_pending

    def _priority(c: Cluster) -> tuple[int, int]:
        fixed_count = sum(1 for b in c.bit_mask if b != "x")
        return (c.member_count, fixed_count)

    best = max(pending, key=_priority)
    return best.id


def bootstrap_node(config: PipelineConfig, resume_data: dict | None = None) -> PipelineState:
    """Initialize the v4 pipeline from config. Returns fully populated initial state."""
    # 1. Parse inputs
    instructions = parse_objdump(config.project.assembly_path)
    endianness = config.project.endianness if config.project.endianness != "auto" else "little"

    # 2. Cluster
    raw_clusters = cluster_instructions(instructions, endianness)
    clusters = _build_clusters(raw_clusters)

    logger.info(
        "Bootstrap: %d instructions → %d clusters",
        len(instructions), len(clusters),
    )

    # 3. Architecture traits → knowledge
    size_dist = compute_instruction_size_distribution(instructions)
    knowledge: dict[str, TraitEntry] = {}

    knowledge["trait:instruction_sizes"] = TraitEntry(
        id="trait:instruction_sizes",
        category=KnowledgeCategory.TRAIT,
        status="confirmed",
        confidence=1.0,
        evidence=["bootstrap"],
        created_iteration=0,
        last_updated=0,
        trait_type="instruction_sizes",
        value={
            "sizes": sorted(size_dist.keys()),
            "distribution": size_dist,
            "total_instructions": sum(c.member_count for c in clusters.values()),
            "total_raw_instructions": len(instructions),
        },
    )

    # ``trait:cluster_summary`` is set later, after the sub-split pass,
    # so the counts reflect the final cluster set.

    knowledge["trait:endianness"] = TraitEntry(
        id="trait:endianness",
        category=KnowledgeCategory.TRAIT,
        status="confirmed",
        confidence=1.0,
        evidence=["bootstrap"],
        created_iteration=0,
        last_updated=0,
        trait_type="endianness",
        value={"endianness": endianness},
    )

    # Length-encoding discovery: figure out the architecture's word size and
    # the byte/bit positions that distinguish instruction sizes. For fixed-
    # width architectures the rule is trivial (single size, always-match).
    # For variable-length architectures (pi32v2-style) it captures the size-
    # selector bits the decoder uses. The result is metadata only — downstream
    # consumers (notably the SLEIGH emitter, in a later phase) will use it.
    #
    # Filter out disassembler-failure samples ("<unknown instruction>") to
    # match what cluster_instructions does internally — they have no real
    # opcode bits and would just lower confidence without informing the rule.
    instructions_for_discovery = [
        inst for inst in instructions
        if "unknown" not in inst.text.lower()
    ]
    length_encoding = discover_length_encoding(
        instructions_for_discovery, endianness=endianness,
    )
    knowledge["trait:length_encoding"] = TraitEntry(
        id="trait:length_encoding",
        category=KnowledgeCategory.TRAIT,
        status="confirmed" if length_encoding.confidence == 1.0 else "hypothesis",
        confidence=length_encoding.confidence,
        evidence=["bootstrap"],
        created_iteration=0,
        last_updated=0,
        trait_type="length_encoding",
        value={
            "word_size": length_encoding.word_size,
            "endianness": length_encoding.endianness,
            "observed_sizes": list(length_encoding.observed_sizes),
            "rules": [
                {
                    "size": r.size,
                    "constraints": [
                        {"word_offset": c.word_offset, "mask": c.mask, "value": c.value}
                        for c in r.constraints
                    ],
                }
                for r in length_encoding.rules
            ],
            "n_examined": length_encoding.n_examined,
        },
    )
    logger.info(
        "Length encoding: word_size=%d, sizes=%s, %d rules, confidence=%.4f",
        length_encoding.word_size,
        list(length_encoding.observed_sizes),
        len(length_encoding.rules),
        length_encoding.confidence,
    )

    # Cluster sub-split: pre-emptively split clusters where bit-level
    # evidence indicates the cluster mixes multiple instruction encodings.
    # See ``isatools/cluster_subsplit.py`` for the algorithm. Default-on,
    # opt-out via ``config.subsplit.enabled = false``.
    cluster_list = list(clusters.values())
    subsplit_module_cfg = _SubSplitModuleConfig(
        enabled=config.subsplit.enabled,
        enable_approach1=config.subsplit.enable_approach1,
        enable_approach2=config.subsplit.enable_approach2,
        statistical_threshold=config.subsplit.statistical_threshold,
        contiguous_only=config.subsplit.contiguous_only,
        max_leaves=config.subsplit.max_leaves if config.subsplit.max_leaves > 0 else None,
        enable_pre_split_dedup=config.subsplit.enable_pre_split_dedup,
        enable_post_split_dedup=config.subsplit.enable_post_split_dedup,
    )
    new_cluster_list, subsplit_report = subsplit_clusters(
        cluster_list, length_encoding, subsplit_module_cfg,
    )
    # Rebuild the clusters dict from the (possibly modified) cluster list.
    clusters = {c.id: c for c in new_cluster_list}
    knowledge["trait:cluster_subsplit"] = TraitEntry(
        id="trait:cluster_subsplit",
        category=KnowledgeCategory.TRAIT,
        status="confirmed",
        confidence=1.0,
        evidence=["bootstrap"],
        created_iteration=0,
        last_updated=0,
        trait_type="cluster_subsplit",
        value=subsplit_report.to_dict(),
    )
    if subsplit_report.input_cluster_count != subsplit_report.output_cluster_count:
        logger.info(
            "Sub-split: %d → %d clusters (Approach 1: %d, Approach 2: %d, "
            "gated: %d, pre-split dedup: %d)",
            subsplit_report.input_cluster_count,
            subsplit_report.output_cluster_count,
            sum(1 for d in subsplit_report.decisions if d.n_leaves > 1 and d.approach1_hw0_bits),
            sum(
                1
                for d in subsplit_report.decisions
                if d.n_leaves > 1 and d.approach2_full_bits and not d.approach1_hw0_bits
            ),
            sum(1 for d in subsplit_report.decisions if d.gated_by_max_leaves),
            len(subsplit_report.pre_split_dedup),
        )

    # Cluster summary trait — set after sub-split so it reflects the
    # final cluster set seen by downstream agents.
    knowledge["trait:cluster_summary"] = TraitEntry(
        id="trait:cluster_summary",
        category=KnowledgeCategory.TRAIT,
        status="confirmed",
        confidence=1.0,
        evidence=["bootstrap"],
        created_iteration=0,
        last_updated=0,
        trait_type="cluster_summary",
        value={
            "total_clusters": len(clusters),
            "size_distribution": {
                size: sum(1 for c in clusters.values() if c.size == size)
                for size in sorted(size_dist.keys())
            },
        },
    )

    # 4. Build bootstrap log entry
    bootstrap_log = make_log_entry(
        agent="bootstrap",
        iteration=0,
        tools_called=[],
        reasoning="",
        knowledge_changes=[],
        output_summary=f"{len(instructions)} instructions → {len(clusters)} clusters",
    )

    # 5. Handle resume
    if resume_data is not None:
        logger.info(
            "Resuming from checkpoint (iteration %d, coverage %.1f%%)",
            resume_data.get("iteration", 0),
            resume_data.get("coverage", 0) * 100,
        )
        # Restore knowledge (saved entries overwrite bootstrap traits with same keys)
        if resume_data.get("knowledge"):
            saved_knowledge = reconstruct_v4_knowledge(resume_data["knowledge"])
            knowledge.update(saved_knowledge)

        # Restore text analyses and bit mappings
        text_analyses = {}
        if resume_data.get("text_analyses"):
            text_analyses = reconstruct_text_analyses(resume_data["text_analyses"])

        bit_mappings = {}
        if resume_data.get("bit_mappings"):
            bit_mappings = reconstruct_bit_mappings(resume_data["bit_mappings"])

        # Restore cluster statuses (ignore IDs that don't exist in current clusters)
        for cid, status_str in resume_data.get("cluster_statuses", {}).items():
            if cid in clusters:
                clusters[cid].status = ClusterStatus(status_str)

        # Synthetic-subset mode (opt-in via `_synthetic_subset: true` in the
        # checkpoint). When set, every cluster NOT explicitly listed in
        # `cluster_statuses` is dropped from the pipeline state entirely.
        # Used by `scripts/build_synthetic_snapshot.py` to build small,
        # focused resume targets for end-to-end BI testing without
        # polluting the checkpoint with hundreds of "done" markers.
        if resume_data.get("_synthetic_subset"):
            listed = set(resume_data.get("cluster_statuses", {}).keys())
            n_before = len(clusters)
            clusters = {cid: c for cid, c in clusters.items() if cid in listed}
            logger.info(
                "synthetic-subset mode: kept %d clusters listed in checkpoint, "
                "dropped %d",
                len(clusters), n_before - len(clusters),
            )

        # Restore iteration summaries (drive coverage chart + per-iteration table)
        iter_summaries = []
        if resume_data.get("iteration_summaries"):
            iter_summaries = reconstruct_iteration_summaries(
                resume_data["iteration_summaries"]
            )

        return PipelineState(
            instructions=instructions,
            endianness=resume_data.get("endianness", endianness),
            clusters=clusters,
            text_analyses=text_analyses,
            bit_mappings=bit_mappings,
            knowledge=knowledge,
            iteration=resume_data.get("iteration", 0),
            current_cluster=None,
            iteration_start_time=time.time(),
            supervisor_decision="continue",
            correction_target=None,
            correction_feedback=None,
            coverage=resume_data.get("coverage", 0.0),
            agent_logs=[bootstrap_log],
            iteration_summaries=iter_summaries,
            error_log=[],
            priority_clusters=set(resume_data.get("priority_clusters", [])),
        )

    # 6. Fresh start
    return PipelineState(
        instructions=instructions,
        endianness=endianness,
        clusters=clusters,
        text_analyses={},
        bit_mappings={},
        knowledge=knowledge,
        iteration=0,
        current_cluster=None,
        iteration_start_time=time.time(),
        supervisor_decision="continue",
        correction_target=None,
        correction_feedback=None,
        coverage=0.0,
        agent_logs=[bootstrap_log],
        iteration_summaries=[],
        error_log=[],
        priority_clusters=set(),
    )
