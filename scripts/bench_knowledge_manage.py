#!/usr/bin/env python3
"""Benchmark knowledge manager across models.

Runs the same set of clusters through multiple models with a fresh KB each time.
Scoring focuses on the KM's LLM output: mnemonic, category, semantic hint,
branch_info, register roles, and tool efficiency.

Usage:
    python scripts/bench_knowledge_manage.py <output_dir>
    python scripts/bench_knowledge_manage.py <output_dir> --models haiku sonnet opus
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Load .env
_env_file = Path(__file__).parent.parent / ".env"
if not os.environ.get("ANTHROPIC_API_KEY") and _env_file.exists():
    for line in _env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

sys.path.insert(0, str(Path(__file__).parent.parent / "isa_recovery"))

from agents.base import invoke_with_retries, load_prompt, parse_json_from_response
from agents.bit_interpreter import _resolve_fields_deterministic
from agents.config import ModelConfig, PipelineConfig, ProjectConfig
from agents.knowledge_manager import (
    _auto_build_instruction_entry,
    _auto_promote,
    _auto_register_registers,
    _build_context,
    _build_knowledge_entry,
    _build_register_file,
    _classify_value_mapped_fields,
    _detect_conflicts,
    _split_instruction_entry,
)
from agents.models import (
    BitMapping,
    Cluster,
    ClusterMember,
    FieldMapping,
    InstructionEntry,
    KnowledgeEntryV4,
    RegisterEntry,
    RegisterFileEntry,
    TextAnalysis,
)
from agents.tools import (
    make_bit_interpreter_tools,
    make_knowledge_manager_tools,
    make_text_interpreter_tools,
)
from agents.base import invoke_agent_loop
from agents.text_interpreter import _build_context as _ti_build_context


MODELS = {
    "haiku": "claude-haiku-4-5-20251001",
    "sonnet": "claude-sonnet-4-6",
    "opus": "claude-opus-4-6",
}


# ── Test cases with labels for scoring ──
# Each: (clusters_json, cluster_id, arch, expected_category, expected_mnemonic_hint,
#        expected_operation_symbols, is_branch, affects_flags, description)

DEFAULT_CLUSTERS = [
    ("integration_tests/legv8/legv8_clusters.json", "c_4b_024", "legv8",
     "alu", "add", ["+"], False, False, "LEGv8 add (R-type)"),
    ("integration_tests/legv8/legv8_clusters.json", "c_4b_032", "legv8",
     "load", "ldur", ["*", "ram"], False, False, "LEGv8 ldur (load)"),
    ("integration_tests/legv8/legv8_clusters.json", "c_4b_036", "legv8",
     "store", "stur", ["*", "ram"], False, False, "LEGv8 stur (store)"),
    ("integration_tests/legv8/legv8_clusters.json", "c_4b_010", "legv8",
     "branch", "cbz", ["goto"], True, False, "LEGv8 cbz (conditional branch)"),
    ("integration_tests/legv8/legv8_clusters.json", "c_4b_015", "legv8",
     "alu", "addi", ["+"], False, False, "LEGv8 addi (add immediate)"),
    ("integration_tests/legv8/legv8_clusters.json", "c_4b_031", "legv8",
     "alu", "subs", ["-"], False, True, "LEGv8 subs (sub with flags)"),
    ("integration_tests/pi32v2/clusters_le.json", "c_4b_141", "pi32v2",
     "alu", None, ["+"], False, False, "pi32v2 add (reg + reg + reg)"),
    ("integration_tests/pi32v2/clusters_le.json", "c_4b_012", "pi32v2",
     "branch", None, ["goto"], True, False, "pi32v2 bne (shifted branch)"),
]


# ── Loaders ──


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


def _run_text_interpreter(cluster: Cluster, model_name: str) -> TextAnalysis | None:
    """Run the text interpreter to produce a TextAnalysis."""
    config = PipelineConfig(
        project=ProjectConfig(name="bench", assembly_path=""),
        model=ModelConfig(name=model_name, temperature=0.0),
    )
    context = _ti_build_context(cluster)
    tools = make_text_interpreter_tools(cluster)
    prompt = load_prompt("text_interpreter")
    try:
        response_text, _ = invoke_agent_loop(
            system_prompt=prompt,
            context_message=context,
            tools=tools,
            config=config,
        )
    except Exception:
        return None
    parsed = parse_json_from_response(response_text)
    if not parsed:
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


def _run_bit_interpreter(
    cluster: Cluster, ta: TextAnalysis, model_name: str,
) -> BitMapping | None:
    """Run the bit interpreter (det + LLM merge) to produce a BitMapping."""
    from agents.bit_interpreter import _format_deterministic_context

    det = _resolve_fields_deterministic(cluster, ta)

    # If deterministic solves everything, skip LLM
    if det["all_resolved"] and not det.get("unassigned_bits"):
        return BitMapping(
            id=f"bm_{cluster.id}",
            cluster_id=cluster.id,
            iteration=0,
            fields=det["fields"],
        )

    # LLM fallback
    config = PipelineConfig(
        project=ProjectConfig(name="bench", assembly_path=""),
        model=ModelConfig(name=model_name, temperature=0.0),
    )
    context = _format_deterministic_context(cluster, ta, det)
    tools = make_bit_interpreter_tools(cluster)
    prompt = load_prompt("bit_interpreter")
    try:
        response_text, _ = invoke_agent_loop(
            system_prompt=prompt,
            context_message=context,
            tools=tools,
            config=config,
        )
    except Exception:
        return BitMapping(
            id=f"bm_{cluster.id}", cluster_id=cluster.id, iteration=0,
            fields=det["fields"],
        )
    parsed = parse_json_from_response(response_text)

    # Merge: det fields take precedence
    det_by_name = {f.name: f for f in det["fields"]}
    merged: list[FieldMapping] = list(det["fields"])
    if parsed and "fields" in parsed:
        for f in parsed["fields"]:
            if not isinstance(f, dict):
                continue
            name = f.get("name", "")
            if name and name not in det_by_name:
                try:
                    merged.append(FieldMapping(
                        name=name,
                        pos_start=int(f.get("pos_start", 0)),
                        pos_end=int(f.get("pos_end", 0)),
                        width=int(f.get("width", 0)),
                        match_rate=min(float(f.get("match_rate", 0.5)), 0.8),
                        value_mapping=f.get("value_mapping"),
                        encoding_type=f.get("encoding_type", "direct"),
                    ))
                except (ValueError, TypeError):
                    pass

    return BitMapping(
        id=f"bm_{cluster.id}", cluster_id=cluster.id, iteration=0,
        fields=merged,
    )


# ── Scoring ──


@dataclass
class Score:
    cluster_id: str
    arch: str
    description: str
    model: str
    parsed_ok: bool
    # Required semantic fields
    mnemonic_set: bool
    category_set: bool
    semantic_set: bool
    affects_flags_set: bool
    branch_info_set: bool  # only matters for branches
    # Quality checks
    mnemonic_correct: bool  # matches expected (if expected is set)
    category_correct: bool
    semantic_references_placeholders: bool  # semantic contains REG/IMM names
    semantic_has_operation: bool  # contains expected operation symbols
    affects_flags_correct: bool  # matches expected
    branch_info_complete: bool  # branch_info has field/relative_to/scale/signed
    branch_info_scale_correct: bool  # scale matches encoding_type
    # Role assignment
    register_roles_assigned: int
    # Efficiency
    tool_calls: int
    latency_s: float
    errors: list[str] = field(default_factory=list)


def _score_result(
    cluster: Cluster,
    ta: TextAnalysis,
    bm: BitMapping,
    knowledge_final: dict,
    instr_id: str,
    model: str,
    arch: str,
    expected_category: str,
    expected_mnemonic: str | None,
    expected_ops: list[str],
    is_branch: bool,
    expected_affects_flags: bool,
    description: str,
    tool_calls: int,
    latency: float,
    parsed_ok: bool,
) -> Score:
    errors: list[str] = []
    instr = knowledge_final.get(instr_id)

    if not isinstance(instr, InstructionEntry):
        return Score(
            cluster_id=cluster.id, arch=arch, description=description, model=model,
            parsed_ok=False,
            mnemonic_set=False, category_set=False, semantic_set=False,
            affects_flags_set=False, branch_info_set=False,
            mnemonic_correct=False, category_correct=False,
            semantic_references_placeholders=False, semantic_has_operation=False,
            affects_flags_correct=False,
            branch_info_complete=False, branch_info_scale_correct=False,
            register_roles_assigned=0,
            tool_calls=tool_calls, latency_s=latency,
            errors=["Instruction entry missing"],
        )

    # Field presence
    mnemonic_set = bool(instr.mnemonic)
    category_set = bool(instr.instr_category)
    semantic_set = bool(instr.semantic)
    affects_flags_set = instr.affects_flags is not None
    branch_info_set = instr.branch_info is not None

    # Mnemonic correctness
    mnemonic_correct = True
    if expected_mnemonic:
        if not mnemonic_set or instr.mnemonic != expected_mnemonic:
            mnemonic_correct = False
            errors.append(
                f"mnemonic: expected '{expected_mnemonic}', got '{instr.mnemonic}'"
            )

    # Category correctness
    category_correct = category_set and instr.instr_category == expected_category
    if not category_correct and category_set:
        errors.append(
            f"category: expected '{expected_category}', got '{instr.instr_category}'"
        )

    # Semantic quality
    semantic_references_placeholders = False
    semantic_has_operation = False
    if semantic_set:
        sem = instr.semantic or ""
        # Check placeholder references
        placeholder_refs = sum(
            1 for name in ta.placeholders if name in sem
        )
        semantic_references_placeholders = placeholder_refs >= min(
            2, len(ta.placeholders),
        )
        # Check operation symbols
        semantic_has_operation = any(op in sem for op in expected_ops)
        if not semantic_references_placeholders:
            errors.append(f"semantic missing placeholders: '{sem[:60]}'")
        if not semantic_has_operation:
            errors.append(
                f"semantic missing operation {expected_ops}: '{sem[:60]}'"
            )

    # affects_flags correctness
    affects_flags_correct = False
    if affects_flags_set:
        affects_flags_correct = instr.affects_flags == expected_affects_flags
        if not affects_flags_correct:
            errors.append(
                f"affects_flags: expected {expected_affects_flags}, "
                f"got {instr.affects_flags}"
            )

    # branch_info checks
    branch_info_complete = False
    branch_info_scale_correct = True  # skip if not a branch
    if is_branch:
        if branch_info_set:
            bi = instr.branch_info or {}
            branch_info_complete = all(
                k in bi for k in ("field", "relative_to", "scale", "signed")
            )
            if not branch_info_complete:
                errors.append(f"branch_info missing fields: {list(bi.keys())}")

            # Check scale matches encoding_type if present
            field_name = bi.get("field")
            scale = bi.get("scale")
            if field_name:
                fm = next((f for f in bm.fields if f.name == field_name), None)
                if fm and scale is not None:
                    expected_scale = 1
                    if fm.encoding_type == "shift_right_1":
                        expected_scale = 2
                    elif fm.encoding_type == "shift_right_2":
                        expected_scale = 4
                    if int(scale) != expected_scale:
                        branch_info_scale_correct = False
                        errors.append(
                            f"branch_info scale={scale} doesn't match "
                            f"encoding_type={fm.encoding_type} "
                            f"(expected {expected_scale})"
                        )
        else:
            errors.append("branch_info not set for branch instruction")

    # Register roles
    register_roles = sum(
        1 for e in knowledge_final.values()
        if isinstance(e, RegisterEntry) and e.role
    )

    return Score(
        cluster_id=cluster.id, arch=arch, description=description, model=model,
        parsed_ok=parsed_ok,
        mnemonic_set=mnemonic_set, category_set=category_set,
        semantic_set=semantic_set, affects_flags_set=affects_flags_set,
        branch_info_set=branch_info_set,
        mnemonic_correct=mnemonic_correct, category_correct=category_correct,
        semantic_references_placeholders=semantic_references_placeholders,
        semantic_has_operation=semantic_has_operation,
        affects_flags_correct=affects_flags_correct,
        branch_info_complete=branch_info_complete,
        branch_info_scale_correct=branch_info_scale_correct,
        register_roles_assigned=register_roles,
        tool_calls=tool_calls, latency_s=latency,
        errors=errors,
    )


# ── Run ──


def _run_km_once(
    cluster: Cluster,
    ta: TextAnalysis,
    bm: BitMapping,
    model_name: str,
) -> tuple[dict, str, int, float, bool]:
    """Run the KM LLM call on one cluster with a fresh KB.

    Returns: (final knowledge, instr_id, tool_calls, latency, parsed_ok)
    """
    iteration = 0
    knowledge: dict[str, KnowledgeEntryV4] = {}

    # Phase 1: deterministic
    auto_entry = _auto_build_instruction_entry(cluster, ta, bm, iteration)
    instr_id = auto_entry.id
    knowledge[instr_id] = auto_entry
    _auto_register_registers(bm, cluster.id, iteration, knowledge)
    config = PipelineConfig(
        project=ProjectConfig(name="bench", assembly_path=""),
        model=ModelConfig(name=model_name, temperature=0.0),
    )
    _auto_promote(knowledge, config)
    _build_register_file(knowledge, iteration)
    _, ambiguous_fields = _classify_value_mapped_fields(bm, knowledge)
    conflicts = _detect_conflicts(cluster, bm, knowledge)

    # Phase 2: LLM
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
            "iteration": iteration,
            "split_fn": _split_instruction_entry,
        }
    tools = make_knowledge_manager_tools(
        knowledge, actions_out, split_context=split_context,
    )

    t0 = time.time()
    parsed_ok = True
    try:
        response_text, tool_log = invoke_with_retries(
            system_prompt=prompt,
            context_message=context,
            tools=tools,
            config=config,
            agent="knowledge_manager",
            iteration=iteration,
        )
    except Exception:
        return knowledge, instr_id, 0, time.time() - t0, False
    latency = time.time() - t0

    parsed = parse_json_from_response(response_text)
    if parsed is None:
        parsed_ok = False

    # Phase 3: process actions
    for action in actions_out:
        act = action.get("action")
        if act == "add":
            entry = _build_knowledge_entry(action, cluster.id, iteration)
            if entry:
                knowledge[entry.id] = entry
        elif act == "update":
            eid = action.get("entry_id", "")
            updates = action.get("updates", {})
            existing = knowledge.get(eid)
            if existing is None:
                continue
            for key, val in updates.items():
                if key == "evidence" and isinstance(val, list):
                    existing.evidence = list(set(existing.evidence + val))
                elif hasattr(existing, key):
                    try:
                        setattr(existing, key, val)
                    except Exception:
                        pass

    return knowledge, instr_id, len(tool_log), latency, parsed_ok


def main():
    parser = argparse.ArgumentParser(description="Benchmark knowledge manager across models.")
    parser.add_argument("output_dir", help="Directory for results")
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS.keys()),
        default=["haiku", "sonnet", "opus"],
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-generate text analyses and bit mappings (once, shared across models)
    print("Preparing clusters (text analyses + bit mappings)...")
    prep_model = "claude-sonnet-4-6"
    prepared: list[tuple] = []
    for entry in DEFAULT_CLUSTERS:
        (clusters_json, cluster_id, arch, exp_cat, exp_mn, exp_ops,
         is_branch, exp_flags, desc) = entry
        cluster = _load_cluster(clusters_json, cluster_id)
        if cluster is None:
            print(f"  SKIP {cluster_id} (not found in {clusters_json})")
            continue
        sys.stdout.write(f"  {arch:>8} {cluster_id:<15} ")
        sys.stdout.flush()
        ta = _run_text_interpreter(cluster, prep_model)
        if ta is None:
            print("TI FAILED")
            continue
        bm = _run_bit_interpreter(cluster, ta, prep_model)
        if bm is None:
            print("BI FAILED")
            continue
        print(f"ok  pattern={ta.pattern}")
        prepared.append((
            cluster, ta, bm, arch, exp_cat, exp_mn, exp_ops,
            is_branch, exp_flags, desc,
        ))

    print(f"\n{len(prepared)} clusters × {len(args.models)} models = "
          f"{len(prepared) * len(args.models)} runs\n")

    # Run benchmark
    all_scores: list[Score] = []
    all_results: dict[str, dict] = {}

    for model_key in args.models:
        model_name = MODELS[model_key]
        print(f"{'='*70}")
        print(f"Model: {model_key} ({model_name})")
        print(f"{'='*70}")

        model_results = {}

        for (cluster, ta, bm, arch, exp_cat, exp_mn, exp_ops,
             is_branch, exp_flags, desc) in prepared:
            sys.stdout.write(f"  {arch:>8} {cluster.id:<15} ")
            sys.stdout.flush()

            knowledge, instr_id, tool_calls, latency, parsed_ok = _run_km_once(
                cluster, ta, bm, model_name,
            )
            score = _score_result(
                cluster, ta, bm, knowledge, instr_id, model_key, arch,
                exp_cat, exp_mn, exp_ops, is_branch, exp_flags, desc,
                tool_calls, latency, parsed_ok,
            )
            all_scores.append(score)

            # Serialize final instruction entry for inspection
            instr = knowledge.get(instr_id)
            model_results[cluster.id] = {
                "mnemonic": getattr(instr, "mnemonic", None),
                "instr_category": getattr(instr, "instr_category", None),
                "semantic": getattr(instr, "semantic", None),
                "affects_flags": getattr(instr, "affects_flags", None),
                "branch_info": getattr(instr, "branch_info", None),
                "tool_calls": tool_calls,
                "latency_s": round(latency, 1),
            }

            # Status line
            if score.parsed_ok:
                flags = []
                if not score.mnemonic_correct:
                    flags.append("MN!")
                if not score.category_correct:
                    flags.append("CAT!")
                if not score.semantic_references_placeholders:
                    flags.append("SEM_PH!")
                if not score.semantic_has_operation:
                    flags.append("SEM_OP!")
                if is_branch and not score.branch_info_complete:
                    flags.append("BI!")
                if is_branch and not score.branch_info_scale_correct:
                    flags.append("SCALE!")
                if not score.affects_flags_correct:
                    flags.append("FL!")
                status = " ".join(flags) if flags else "ok"
                print(
                    f"cat={instr.instr_category or '?':<6} "
                    f"mn={instr.mnemonic or '?':<8} "
                    f"tools={tool_calls:>2} {latency:>5.1f}s  {status}"
                )
            else:
                print(f"PARSE FAILED ({latency:.1f}s)")

        all_results[model_key] = model_results
        with open(out_dir / f"{model_key}_results.json", "w") as f:
            json.dump(model_results, f, indent=2, default=str)

    # ── Report ──
    print(f"\n{'='*70}")
    print("COMPARISON REPORT")
    print(f"{'='*70}\n")

    report_lines = []
    model_summaries = {}

    for model_key in args.models:
        scores = [s for s in all_scores if s.model == model_key]
        n = len(scores)
        parsed_ok = sum(1 for s in scores if s.parsed_ok)
        mn_correct = sum(1 for s in scores if s.mnemonic_correct)
        cat_correct = sum(1 for s in scores if s.category_correct)
        sem_ph = sum(1 for s in scores if s.semantic_references_placeholders)
        sem_op = sum(1 for s in scores if s.semantic_has_operation)
        flags_correct = sum(1 for s in scores if s.affects_flags_correct)
        # Branches only
        branch_scores = [s for s in scores if any(s.cluster_id == b[1] for b in [(None, c[1]) for c in DEFAULT_CLUSTERS if c[6]])]  # unused
        bi_complete = sum(1 for s in scores if s.branch_info_complete or True)
        bi_scale = sum(1 for s in scores if s.branch_info_scale_correct)
        total_tools = sum(s.tool_calls for s in scores)
        avg_latency = sum(s.latency_s for s in scores) / n if n else 0
        total_roles = sum(s.register_roles_assigned for s in scores) // n if n else 0

        summary = {
            "parsed_ok": f"{parsed_ok}/{n}",
            "mnemonic_correct": f"{mn_correct}/{n}",
            "category_correct": f"{cat_correct}/{n}",
            "semantic_has_placeholders": f"{sem_ph}/{n}",
            "semantic_has_operation": f"{sem_op}/{n}",
            "affects_flags_correct": f"{flags_correct}/{n}",
            "branch_info_scale_correct": f"{bi_scale}/{n}",
            "avg_register_roles": total_roles,
            "total_tool_calls": total_tools,
            "avg_latency_s": round(avg_latency, 1),
        }
        model_summaries[model_key] = summary

        line = (
            f"{model_key:>8}: parsed={parsed_ok}/{n}  "
            f"mn={mn_correct}/{n}  cat={cat_correct}/{n}  "
            f"sem_ph={sem_ph}/{n}  sem_op={sem_op}/{n}  "
            f"flags={flags_correct}/{n}  bi_scale={bi_scale}/{n}  "
            f"tools={total_tools}  avg_latency={avg_latency:.1f}s"
        )
        report_lines.append(line)
        print(line)

    # Per-cluster comparison
    print(f"\n{'─'*100}")
    header = f"{'Cluster':<16} {'Arch':<8}"
    for m in args.models:
        header += f" │ {m:<24}"
    print(header)
    print(f"{'─'*100}")

    cluster_order = [(c.id, a) for c, _, _, a, *_ in prepared]
    for cluster_id, arch in cluster_order:
        scores_for = [s for s in all_scores if s.cluster_id == cluster_id]
        if not scores_for:
            continue
        row = f"{cluster_id:<16} {arch:<8}"
        for model_key in args.models:
            s = next((s for s in scores_for if s.model == model_key), None)
            if s is None:
                row += f" │ {'—':<24}"
            elif not s.parsed_ok:
                row += f" │ {'PARSE FAIL':<24}"
            else:
                err_count = len(s.errors)
                cell = f"{s.tool_calls}t {s.latency_s:.0f}s"
                if err_count > 0:
                    cell += f" E{err_count}"
                row += f" │ {cell:<24}"
        print(row)

    # Error details
    errors_found = [s for s in all_scores if s.errors]
    if errors_found:
        print(f"\n{'─'*100}")
        print("ERROR DETAILS")
        print(f"{'─'*100}")
        for s in errors_found:
            print(f"\n  {s.model} / {s.cluster_id} ({s.arch}):")
            for e in s.errors:
                print(f"    - {e}")

    # Save reports
    report_data = {
        "models": args.models,
        "model_ids": {k: MODELS[k] for k in args.models},
        "summaries": model_summaries,
        "scores": [
            {
                "cluster_id": s.cluster_id, "arch": s.arch,
                "description": s.description, "model": s.model,
                "parsed_ok": s.parsed_ok,
                "mnemonic_set": s.mnemonic_set,
                "mnemonic_correct": s.mnemonic_correct,
                "category_set": s.category_set,
                "category_correct": s.category_correct,
                "semantic_set": s.semantic_set,
                "semantic_references_placeholders": s.semantic_references_placeholders,
                "semantic_has_operation": s.semantic_has_operation,
                "affects_flags_correct": s.affects_flags_correct,
                "branch_info_set": s.branch_info_set,
                "branch_info_complete": s.branch_info_complete,
                "branch_info_scale_correct": s.branch_info_scale_correct,
                "register_roles_assigned": s.register_roles_assigned,
                "tool_calls": s.tool_calls,
                "latency_s": round(s.latency_s, 1),
                "errors": s.errors,
            }
            for s in all_scores
        ],
    }

    with open(out_dir / "comparison_report.json", "w") as f:
        json.dump(report_data, f, indent=2, default=str)

    with open(out_dir / "comparison_report.txt", "w") as f:
        f.write("KNOWLEDGE MANAGER MODEL BENCHMARK\n")
        f.write(f"{'='*70}\n\n")
        for line in report_lines:
            f.write(line + "\n")

    print(f"\nResults saved to {out_dir}/")


if __name__ == "__main__":
    main()
