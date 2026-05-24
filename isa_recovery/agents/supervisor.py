"""V4 Supervisor agent — structural quality gate for cluster analysis.

The supervisor checks structural completeness of each cluster's analysis:
- Are all placeholders mapped to bit positions?
- Are match rates above threshold?
- Did the KM produce a mnemonic and category?
- Was a cluster split handled?

For clusters where all checks pass (the common case), it auto-continues
without an LLM call. The LLM is only invoked when there's a structural
problem that needs judgment.
"""

from __future__ import annotations

import json
import logging
import time

from agents.base import (
    invoke_with_retries,
    load_prompt,
    make_log_entry,
    parse_json_from_response,
)
from agents.config import PipelineConfig
from agents.models import (
    AddressingModeEntry,
    ClusterStatus,
    FlagModelEntry,
    InstructionEntry,
    KnowledgeEntryV4,
    RegisterEntry,
    RegisterFileEntry,
    SupervisorOutput,
)
from agents.state import PipelineState
from agents.tools import make_supervisor_tools
from isatools.models import IterationSummary

logger = logging.getLogger(__name__)

MAX_CORRECTIONS_PER_CLUSTER = 3
MATCH_RATE_THRESHOLD = 0.9


# ---------------------------------------------------------------------------
# Structural checks (deterministic, no LLM)
# ---------------------------------------------------------------------------


def _check_cluster(state: PipelineState) -> tuple[list[str], list[str]]:
    """Run structural checks on the current cluster's analysis.

    Returns (problems, warnings). Empty problems = auto-continue.
    """
    cluster_id = state.get("current_cluster")
    clusters = state.get("clusters", {})
    knowledge = state.get("knowledge", {})

    cluster = clusters.get(cluster_id)
    if not cluster:
        return ["No cluster selected"], []

    # SPLIT clusters — already handled, sub-clusters are pending
    if cluster.status == ClusterStatus.SPLIT:
        return [], []  # clean, auto-continue

    problems: list[str] = []
    warnings: list[str] = []

    # Check text analysis exists
    ta = state.get("text_analyses", {}).get(f"ta_{cluster_id}")
    if not ta:
        problems.append("Missing text analysis")
        return problems, warnings

    # Check bit mapping exists
    bm = state.get("bit_mappings", {}).get(f"bm_{cluster_id}")
    if not bm:
        problems.append("Missing bit mapping")
        return problems, warnings

    # Check: all placeholders mapped
    if bm.unmapped_placeholders:
        problems.append(
            f"Unmapped placeholders: {bm.unmapped_placeholders}"
        )

    # Check: match rates above threshold
    for f in bm.fields:
        if f.match_rate < MATCH_RATE_THRESHOLD:
            problems.append(
                f"Low match rate on {f.name}: {f.match_rate:.0%} (threshold {MATCH_RATE_THRESHOLD:.0%})"
            )

    # Check: KM produced an instruction entry
    instr_id = f"instruction:{cluster_id}"
    instr = knowledge.get(instr_id)
    if not isinstance(instr, InstructionEntry):
        # Check for split variants
        variants = [
            eid for eid in knowledge
            if eid.startswith(f"{instr_id}:")
            and isinstance(knowledge[eid], InstructionEntry)
        ]
        if not variants:
            problems.append("No instruction entry created by KM")
        else:
            instr = knowledge[variants[0]]

    if isinstance(instr, InstructionEntry):
        # Check: mnemonic set
        if not instr.mnemonic:
            warnings.append("Mnemonic not set")

        # Check: category set
        if not instr.instr_category:
            warnings.append("Instruction category not set")

        # Check: branch_info verification didn't fail.
        # KM verifies the branch_info formula against the cluster's
        # disassembly labels and, if it fails, attempts deterministic
        # correction by searching the (relative_to, signed, scale) grid.
        # If that search also fails, KM downgrades the entry to
        # `status="hypothesis"` and appends `branch_info_verify_fail:`
        # entries to `evidence`. Surface that as a supervisor problem
        # so the cluster doesn't auto-continue on a known-broken branch
        # formula. (If KM auto-corrected, status stays "confirmed" and
        # no verify_fail evidence is present — no problem flagged.)
        if instr.status == "hypothesis":
            verify_fails = [
                e for e in instr.evidence
                if isinstance(e, str) and e.startswith("branch_info_verify_fail")
            ]
            if verify_fails:
                bi = instr.branch_info or {}
                problems.append(
                    f"branch_info verification failed: "
                    f"{len(verify_fails)}+ sample mismatches, formula likely "
                    f"wrong (field={bi.get('field')}, "
                    f"relative_to={bi.get('relative_to')}, "
                    f"scale={bi.get('scale')}, signed={bi.get('signed')}); "
                    f"deterministic search of standard grid found nothing"
                )

    return problems, warnings


def _build_problem_context(
    state: PipelineState,
    problems: list[str],
    warnings: list[str],
) -> str:
    """Build LLM context only when there are problems to review."""
    cluster_id = state.get("current_cluster")
    clusters = state.get("clusters", {})
    knowledge = state.get("knowledge", {})
    iteration = state.get("iteration", 0)

    parts = [f"## Cluster: {cluster_id} — Iteration {iteration}"]

    cluster = clusters.get(cluster_id)
    if cluster:
        parts.append(f"- Members: {cluster.member_count}")
        parts.append(f"- Size: {cluster.size} bytes")

    # Problems
    parts.append("\n## Problems Detected")
    for p in problems:
        parts.append(f"- {p}")
    if warnings:
        parts.append("\n## Warnings")
        for w in warnings:
            parts.append(f"- {w}")

    # Text Analysis
    ta = state.get("text_analyses", {}).get(f"ta_{cluster_id}")
    if ta:
        parts.append(f"\n### Text Analysis")
        parts.append(f"- Pattern: `{ta.pattern}`")
        parts.append(f"- Placeholders: {ta.placeholders}")
        if ta.notes:
            parts.append(f"- Notes: {ta.notes}")

    # Bit Mapping
    bm = state.get("bit_mappings", {}).get(f"bm_{cluster_id}")
    if bm:
        parts.append(f"\n### Bit Mapping")
        for f in bm.fields:
            vm = f" mapping={len(f.value_mapping)} values" if f.value_mapping else ""
            enc = f" encoding={f.encoding_type}" if f.encoding_type != "direct" else ""
            parts.append(
                f"- {f.name}: [{f.pos_start}:{f.pos_end}] "
                f"w={f.width} match={f.match_rate:.0%}{vm}{enc}"
            )
        if bm.unmapped_placeholders:
            parts.append(f"- Unmapped: {bm.unmapped_placeholders}")
        if bm.notes:
            parts.append(f"- Notes: {bm.notes}")

    # KM output
    km_parts = _build_km_output_section(cluster_id, knowledge)
    if km_parts:
        parts.extend(km_parts)

    # Prior corrections
    prior_corrections = [
        s for s in state.get("iteration_summaries", [])
        if s.target_description == cluster_id and s.supervisor_decision == "correct"
    ]
    if prior_corrections:
        parts.append(f"\n### Prior Corrections ({len(prior_corrections)})")
        for s in prior_corrections[-3:]:
            parts.append(f"- {s.supervisor_reasoning[:150]}")

    parts.append(
        "\n## Your Task\n"
        "Decide how to handle these problems. Options:\n"
        "- `correct` — re-run an agent with feedback (specify which agent and what to fix)\n"
        "- `continue` — accept despite the issues (minor warnings, non-critical)\n"
        "- `escalate` — needs human judgment\n\n"
        "```json\n"
        '{"decision": "continue|correct|escalate", '
        '"reasoning": "...", '
        '"correction_target": "text_interpreter|bit_interpreter|knowledge_manager", '
        '"correction_feedback": "specific instruction for the agent"}\n'
        "```"
    )
    return "\n".join(parts)


def _build_context(state: PipelineState) -> str:
    """Build a generic state-summary for the HITL conversation flow.

    Distinct from _build_problem_context (which is focused on a specific
    cluster's problems for the automated decision loop). This one gives
    the supervisor a broad state snapshot when a human chats with it via
    the TUI bridge.
    """
    cluster_id = state.get("current_cluster")
    clusters = state.get("clusters", {})
    knowledge = state.get("knowledge", {})
    iteration = state.get("iteration", 0)

    parts = [f"## Pipeline State — Iteration {iteration}"]

    # Cluster progress
    total = len(clusters)
    done = sum(1 for c in clusters.values() if c.status == ClusterStatus.DONE)
    pending = sum(1 for c in clusters.values() if c.status == ClusterStatus.PENDING)
    split = sum(1 for c in clusters.values() if c.status == ClusterStatus.SPLIT)
    parts.append(f"Clusters: {done}/{total} done, {pending} pending, {split} split")
    parts.append(f"Coverage: {state.get('coverage', 0.0):.1%}")

    # Correction streak on current cluster
    if cluster_id:
        recent_corrections = 0
        for s in reversed(state.get("iteration_summaries", [])):
            if s.target_description == cluster_id and s.supervisor_decision == "correct":
                recent_corrections += 1
            else:
                break
        if recent_corrections > 0:
            parts.append(f"Corrections on current cluster: {recent_corrections}")

    # KB summary
    by_cat: dict[str, int] = {}
    for e in knowledge.values():
        by_cat[e.category.value] = by_cat.get(e.category.value, 0) + 1
    if by_cat:
        parts.append(f"\n### Knowledge Base ({sum(by_cat.values())} entries)")
        for cat, count in sorted(by_cat.items()):
            parts.append(f"- {cat}: {count}")

    # Current cluster + analysis results
    if cluster_id and cluster_id in clusters:
        cluster = clusters[cluster_id]
        parts.append(f"\n## Current Cluster: {cluster_id}")
        parts.append(f"- Members: {cluster.member_count}")
        parts.append(f"- Size: {cluster.size} bytes")
        parts.append(f"- Bit mask: `{cluster.bit_mask}`")

        ta = state.get("text_analyses", {}).get(f"ta_{cluster_id}")
        if ta:
            parts.append("\n### Text Analysis")
            parts.append(f"- Pattern: `{ta.pattern}`")
            parts.append(f"- Placeholders: {ta.placeholders}")
            parts.append(f"- Description: {ta.description}")
            if ta.notes:
                parts.append(f"- Notes: {ta.notes}")

        bm = state.get("bit_mappings", {}).get(f"bm_{cluster_id}")
        if bm:
            parts.append("\n### Bit Mapping *(string positions, 0=MSB)*")
            for f in bm.fields:
                vm = f" mapping={len(f.value_mapping)} values" if f.value_mapping else ""
                enc = f" encoding={f.encoding_type}" if f.encoding_type != "direct" else ""
                parts.append(
                    f"- {f.name}: [{f.pos_start}:{f.pos_end}] "
                    f"w={f.width} match={f.match_rate:.0%}{vm}{enc}"
                )
            if bm.unmapped_placeholders:
                parts.append(f"- Unmapped placeholders: {bm.unmapped_placeholders}")
            if bm.unmapped_bit_ranges:
                parts.append(f"- Unmapped bit ranges: {bm.unmapped_bit_ranges}")
            if bm.notes:
                parts.append(f"- Notes: {bm.notes}")

        km_parts = _build_km_output_section(cluster_id, knowledge)
        if km_parts:
            parts.extend(km_parts)

    # Prior corrections on this cluster
    if cluster_id:
        prior_corrections = [
            s for s in state.get("iteration_summaries", [])
            if s.target_description == cluster_id and s.supervisor_decision == "correct"
        ]
        if prior_corrections:
            parts.append("\n### Prior Correction Attempts on This Cluster")
            for s in prior_corrections[-3:]:
                parts.append(f"- {s.supervisor_reasoning[:150]}")

    parts.append(
        "\n## Your Task\n"
        "Review the work and decide: continue, correct, escalate, or terminate.\n"
        "Respond with a JSON block:\n"
        "```json\n"
        '{"decision": "continue|correct|escalate|terminate", '
        '"reasoning": "...", '
        '"correction_target": null, '
        '"correction_feedback": null}\n'
        "```"
    )
    return "\n".join(parts)


def _build_km_output_section(
    cluster_id: str,
    knowledge: dict[str, KnowledgeEntryV4],
) -> list[str]:
    """Build the 'Knowledge Manager Output' section."""
    instr_prefix = f"instruction:{cluster_id}"

    instructions = [
        e for eid, e in knowledge.items()
        if isinstance(e, InstructionEntry)
        and (eid == instr_prefix or eid.startswith(f"{instr_prefix}:"))
    ]
    if not instructions:
        return []

    parts = ["\n### Knowledge Manager Output"]

    for instr in instructions:
        parts.append(f"\n**{instr.id}** — {instr.status} (confidence={instr.confidence:.2f})")
        parts.append(f"- text_pattern: `{instr.text_pattern}`")
        parts.append(f"- mnemonic: {instr.mnemonic}")
        parts.append(f"- category: {instr.instr_category}")
        parts.append(f"- semantic: {instr.semantic}")
        parts.append(f"- affects_flags: {instr.affects_flags}")
        if instr.branch_info:
            parts.append(f"- branch_info: {json.dumps(instr.branch_info)}")

    return parts


# ---------------------------------------------------------------------------
# Supervisor node
# ---------------------------------------------------------------------------


def supervisor_node(state: PipelineState, config: PipelineConfig) -> dict:
    """Supervisor: structural quality gate.

    Auto-continues when all checks pass. Only invokes LLM when there
    are structural problems that need judgment.
    """
    cluster_id = state.get("current_cluster")
    clusters = state.get("clusters", {})
    knowledge = state.get("knowledge", {})
    iteration = state.get("iteration", 0)

    cluster = clusters.get(cluster_id) if cluster_id else None

    # ── Structural checks ──
    problems, warnings = _check_cluster(state)

    # ── SPLIT clusters: auto-continue ──
    if cluster and cluster.status == ClusterStatus.SPLIT:
        children = [
            cid for cid, c in clusters.items()
            if cid.startswith(f"{cluster_id}_b") and c.status == ClusterStatus.PENDING
        ]
        reason = f"Cluster split into {len(children)} sub-clusters: {', '.join(children)}"
        logger.info("Auto-continue SPLIT cluster %s → %s", cluster_id, children)
        return _make_result(
            state, "continue", reason, cluster_id, iteration,
            tool_log=[],
        )

    # ── No problems: auto-continue (no LLM call) ──
    if not problems:
        reason = "All structural checks passed"
        if warnings:
            reason += f" (warnings: {'; '.join(warnings)})"
        logger.info(
            "Auto-continue %s: %s", cluster_id, reason,
        )
        return _make_result(
            state, "continue", reason, cluster_id, iteration,
            tool_log=[],
        )

    # ── Problems found: invoke LLM for judgment ──
    logger.info(
        "Problems detected for %s, invoking supervisor LLM: %s",
        cluster_id, problems,
    )

    prompt = load_prompt("supervisor")

    bit_mapping = state.get("bit_mappings", {}).get(f"bm_{cluster_id}") if cluster_id else None
    if cluster:
        tools = make_supervisor_tools(cluster, knowledge, bit_mapping)
    else:
        tools = []

    context = _build_problem_context(state, problems, warnings)

    response_text, tool_log = invoke_with_retries(
        prompt, context, tools, config,
        agent="supervisor", iteration=iteration,
        cluster_id=cluster_id,
    )

    # Parse output
    parsed = parse_json_from_response(response_text)
    if parsed is None:
        logger.warning("Supervisor returned no valid JSON, defaulting to continue")
        parsed = {
            "decision": "continue",
            "reasoning": "Failed to parse supervisor output, continuing with warnings",
        }

    decision = parsed.get("decision", "continue")
    valid_decisions = ("continue", "correct", "escalate", "terminate")
    if decision not in valid_decisions:
        logger.warning("Invalid decision '%s', defaulting to continue", decision)
        decision = "continue"

    reasoning = parsed.get("reasoning", "")
    correction_target = parsed.get("correction_target") if decision == "correct" else None
    correction_feedback = parsed.get("correction_feedback") if decision == "correct" else None

    # Validate correction target
    if decision == "correct" and correction_target not in (
        "text_interpreter", "bit_interpreter", "knowledge_manager"
    ):
        logger.warning("Invalid correction target '%s', continuing", correction_target)
        decision = "continue"
        reasoning += f" (invalid correction target: {correction_target})"
        correction_target = None
        correction_feedback = None

    # Circuit breaker: cap corrections per cluster
    if decision == "correct" and cluster_id:
        summaries = state.get("iteration_summaries", [])
        recent_corrections = 0
        for s in reversed(summaries):
            if s.supervisor_decision == "correct" and s.target_description == cluster_id:
                recent_corrections += 1
            else:
                break
        if recent_corrections >= MAX_CORRECTIONS_PER_CLUSTER:
            logger.warning(
                "Correction limit (%d) reached for %s, forcing continue",
                MAX_CORRECTIONS_PER_CLUSTER, cluster_id,
            )
            decision = "continue"
            reasoning += f" (correction limit reached after {recent_corrections} attempts)"
            correction_target = None
            correction_feedback = None

    return _make_result(
        state, decision, reasoning, cluster_id, iteration,
        tool_log=tool_log,
        correction_target=correction_target,
        correction_feedback=correction_feedback,
    )


def _make_result(
    state: PipelineState,
    decision: str,
    reasoning: str,
    cluster_id: str | None,
    iteration: int,
    tool_log: list,
    correction_target: str | None = None,
    correction_feedback: str | None = None,
) -> dict:
    """Build the supervisor return dict."""
    new_iteration = iteration + 1 if decision == "continue" else iteration

    log_entry = make_log_entry(
        agent="supervisor",
        iteration=iteration,
        tools_called=tool_log,
        reasoning=reasoning,
        knowledge_changes=[],
        output_summary=(
            f"decision={decision}"
            + (f" → re-run {correction_target}" if decision == "correct" and correction_target else "")
            + (f": {reasoning[:100]}" if reasoning else "")
        ),
    )

    iter_logs = [l for l in state.get("agent_logs", []) if l.iteration == iteration]
    kb_changes = [c for l in iter_logs for c in l.knowledge_changes]

    # Real coverage_delta: use previous summary's coverage_after as the
    # pre-iteration baseline. (state["coverage"] has already been updated
    # by knowledge_manager by the time we run.)
    prev_summaries = state.get("iteration_summaries", [])
    coverage_after = state.get("coverage", 0.0)
    coverage_before = prev_summaries[-1].coverage_after if prev_summaries else 0.0
    coverage_delta = coverage_after - coverage_before

    # Real duration: wall-clock time since this iteration started.
    now = time.time()
    iteration_start = state.get("iteration_start_time")
    duration = (now - iteration_start) if iteration_start else 0.0

    iter_summary = IterationSummary(
        iteration=iteration,
        coverage_before=coverage_before,
        coverage_after=coverage_after,
        coverage_delta=coverage_delta,
        instructions_learned=[c for c in kb_changes if c.startswith("[ADD]")],
        knowledge_entries_created=sum(1 for c in kb_changes if c.startswith("[ADD]")),
        knowledge_entries_confirmed=sum(1 for c in kb_changes if "[CONFIRMED]" in c),
        knowledge_entries_revised=sum(1 for c in kb_changes if "[REVISED]" in c),
        knowledge_entries_deprecated=sum(1 for c in kb_changes if "[DEPRECATED]" in c),
        conflicts_resolved=0,
        target_description=cluster_id or "",
        supervisor_decision=decision,
        supervisor_reasoning=reasoning,
        duration_seconds=duration,
        agent_logs=iter_logs + [log_entry],
    )

    summaries = list(state.get("iteration_summaries", []))
    summaries.append(iter_summary)

    return {
        "supervisor_decision": decision,
        "correction_target": correction_target,
        "correction_feedback": correction_feedback,
        "iteration": new_iteration,
        "agent_logs": [log_entry],
        "iteration_summaries": summaries,
        "iteration_start_time": now,
    }
