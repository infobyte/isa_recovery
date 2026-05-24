"""Text Interpreter agent — analyzes cluster instruction texts to find structural patterns."""

from __future__ import annotations

import logging
import re

from agents.base import (
    invoke_with_retries,
    load_prompt,
    make_log_entry,
    parse_json_from_response,
)
from agents.config import PipelineConfig
from agents.models import Cluster, ClusterStatus, TextAnalysis
from agents.state import PipelineState
from agents.tools import compute_column_stats, make_text_interpreter_tools

logger = logging.getLogger(__name__)


# Matches a numeric literal that is NOT immediately preceded by a letter/digit/
# underscore — i.e. excludes the digits inside register names like `r10`, `a7`.
_NUM_LITERAL_RE = re.compile(r"(?<![A-Za-z_0-9])-?(?:0x[0-9a-fA-F]+|\d+)")


def _inline_constant_placeholders(
    pattern: str,
    placeholders: dict[str, int],
    cluster: Cluster,
) -> tuple[str, dict[str, int]]:
    """Fold IMM/NUM placeholders that have exactly 1 unique value across all
    cluster members into the pattern as a literal.

    The text tokenizer normalizes every numeric to ``NUM``, so the LLM
    cannot tell from the token stream whether a numeric position is
    operand-varying or mnemonic-implicit (e.g. ``beqz`` whose comparand
    is always 0, or pi32v2's ``ldr [REG2+REG3<<2]`` where the shift is
    hardcoded). The text-interpreter context already includes column
    value statistics, but the LLM doesn't always recognize the
    constant-value case. This deterministic pass fixes that after the
    fact: any placeholder whose column has exactly one distinct value
    becomes a literal in the pattern, and the placeholder is removed
    from the dict so downstream agents (BI, KM) don't try to map it.

    Returns updated ``(pattern, placeholders)``. Original input is not
    mutated.

    Only ``IMM*`` and ``NUM*`` placeholders are considered — register
    placeholders like ``REG1`` are not folded even if a cluster
    happens to have one register everywhere (rare; would be ambiguous
    with mnemonic-implicit semantics).
    """
    if not placeholders or not pattern:
        return pattern, dict(placeholders)

    new_placeholders = dict(placeholders)
    new_pattern = pattern

    for name, col in list(placeholders.items()):
        if not (name.startswith("IMM") or name.startswith("NUM")):
            continue
        if f"{{{name}}}" not in new_pattern:
            # Placeholder declared but absent from pattern — skip.
            continue
        # Collect this placeholder's literal value across all members.
        values: set[str] = set()
        for m in cluster.members:
            if col >= len(m.tokens) or m.tokens[col] != "NUM":
                # Either the token isn't a NUM here, or col is out of range.
                # Bail on this placeholder — the column isn't consistently
                # NUM, which means the LLM's column index may be wrong.
                values.add("__inconsistent__")
                break
            # Extract the n-th numeric literal from the raw text, where n is
            # the count of NUM tokens before this column.
            num_idx = sum(1 for t in m.tokens[:col] if t == "NUM")
            nums = _NUM_LITERAL_RE.findall(m.text)
            if num_idx >= len(nums):
                values.add("__no_match__")
                break
            values.add(nums[num_idx])
        if len(values) != 1 or "__inconsistent__" in values or "__no_match__" in values:
            continue
        literal = next(iter(values))
        # Replace the placeholder reference in the pattern, drop from dict.
        new_pattern = new_pattern.replace(f"{{{name}}}", literal)
        del new_placeholders[name]
        logger.info(
            "text_interpreter: inlined constant %s=%s (col=%d) in cluster %s",
            name, literal, col, cluster.id,
        )

    return new_pattern, new_placeholders


def _build_context(cluster: Cluster, correction_feedback: str | None = None) -> str:
    """Build the context message for the text interpreter."""
    lines = [
        f"## Cluster: {cluster.id}",
        f"- Byte size: {cluster.size}",
        f"- Members: {cluster.member_count}",
        f"- Token columns: {len(cluster.type_pattern)}",
        f"- Type pattern: {' '.join(cluster.type_pattern)}",
        "",
        "## Sample Instruction Texts (first 20)",
        "",
    ]

    for i, m in enumerate(cluster.members[:20]):
        lines.append(f"{i:3d}. {m.text}")
        lines.append(f"     tokens: {m.tokens}")

    # Precomputed column value statistics
    col_stats = compute_column_stats(cluster)
    lines.extend(["", "## Column Value Statistics", ""])
    for cs in col_stats:
        col = cs["column"]
        unique = cs["unique_count"]
        total = cs["total"]
        values = cs["values"]
        # Show up to 15 most frequent values
        top = dict(list(values.items())[:15])
        truncated = f" (showing top 15 of {unique})" if unique > 15 else ""
        lines.append(f"**Column {col}** — {unique} unique values, {total} total{truncated}")
        lines.append(f"  {top}")
        lines.append("")

    if correction_feedback:
        lines.extend([
            "## Supervisor Feedback (correction requested)",
            correction_feedback,
        ])

    return "\n".join(lines)


def text_interpreter_node(state: PipelineState, config: PipelineConfig) -> dict:
    """Text interpreter node — produces TextAnalysis for the current cluster."""
    cluster_id = state["current_cluster"]
    cluster = state["clusters"][cluster_id]
    iteration = state.get("iteration", 0)

    # Check for correction feedback
    correction_feedback = None
    if state.get("correction_target") == "text_interpreter":
        correction_feedback = state.get("correction_feedback")

    prompt = load_prompt("text_interpreter")
    context = _build_context(cluster, correction_feedback)
    tools = make_text_interpreter_tools(cluster)

    response_text, tool_log = invoke_with_retries(
        system_prompt=prompt,
        context_message=context,
        tools=tools,
        config=config,
        agent="text_interpreter",
        iteration=iteration,
        cluster_id=cluster_id,
    )

    # Parse output
    parsed = parse_json_from_response(response_text)
    if parsed is None:
        logger.warning("Text interpreter returned unparseable response for %s", cluster_id)
        parsed = {
            "pattern": " ".join(cluster.type_pattern),
            "placeholders": {},
            "description": "Failed to parse text interpreter response",
            "notes": ["ERROR: Could not parse LLM response"],
        }

    # Post-process: fold IMM/NUM placeholders whose value is constant across
    # all cluster members. Mnemonic-implicit operands (e.g. `beqz`'s zero
    # comparand) get tokenized as `NUM` and the LLM doesn't always recognize
    # them — this deterministic pass replaces them with literals before the
    # bit interpreter ever sees them.
    raw_pattern = parsed.get("pattern", "")
    raw_placeholders = parsed.get("placeholders", {})
    folded_pattern, folded_placeholders = _inline_constant_placeholders(
        raw_pattern, raw_placeholders, cluster,
    )

    ta_id = f"ta_{cluster_id}"
    text_analysis = TextAnalysis(
        id=ta_id,
        cluster_id=cluster_id,
        iteration=iteration,
        pattern=folded_pattern,
        placeholders=folded_placeholders,
        description=parsed.get("description", ""),
        notes=parsed.get("notes", []),
    )

    # Update cluster status
    updated_cluster = Cluster(
        id=cluster.id,
        size=cluster.size,
        type_pattern=cluster.type_pattern,
        bit_mask=cluster.bit_mask,
        member_count=cluster.member_count,
        members=cluster.members,
        status=ClusterStatus.TEXT_DONE,
    )

    log_entry = make_log_entry(
        agent="text_interpreter",
        iteration=iteration,
        tools_called=tool_log,
        reasoning=parsed.get("description", ""),
        knowledge_changes=[],
        output_summary=f"Pattern: {text_analysis.pattern}",
    )

    return {
        "text_analyses": {ta_id: text_analysis},
        "clusters": {cluster_id: updated_cluster},
        "agent_logs": [log_entry],
    }
