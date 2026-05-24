"""CLI entry point for the ISA Recovery pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from agents.checkpoint import checkpoint_path, load_checkpoint, save_checkpoint
from agents.config import load_config, validate_config
from agents.graph import build_graph
from agents.logging_config import (
    AgentConversationLogger,
    IterationSummaryLogger,
    LLMCallLogger,
    RunManifest,
    setup_pipeline_logging,
)


def _load_dotenv() -> None:
    """Load .env file from project root if it exists. No dependencies required."""
    env_path = Path(__file__).parent.parent / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:  # don't override explicit env vars
            os.environ[key] = value

logger = logging.getLogger("isa_recovery")


def _setup_logging(config, log_level_override: str | None = None, headless: bool = False) -> None:
    """Configure structured logging via logging_config module."""
    level = getattr(logging, (log_level_override or config.logging.level).upper(), logging.DEBUG)
    setup_pipeline_logging(config.logging.output_dir, level=level, headless=headless)


def _print_node_summary(node_name: str, state: dict) -> None:
    """Print a human-readable progress line after each node completes."""
    iteration = state.get("iteration", 0)
    coverage = state.get("coverage", 0.0)
    kb_count = len(state.get("knowledge", {}))
    decision = state.get("supervisor_decision", "")

    if node_name == "bootstrap":
        n_instr = len(state.get("instructions", []))
        n_clusters = len(state.get("clusters", {}))
        print(f"  [bootstrap] {n_instr} instructions → {n_clusters} clusters")
    elif node_name == "select_cluster":
        cluster_id = state.get("current_cluster")
        if cluster_id:
            clusters = state.get("clusters", {})
            c = clusters.get(cluster_id)
            members = c.member_count if c else "?"
            print(f"  [select_cluster] → {cluster_id} ({members} members)")
        else:
            print(f"  [select_cluster] queue empty")
    elif node_name == "text_interpreter":
        ta = state.get("text_analyses", {})
        cluster_id = state.get("current_cluster", "")
        ta_entry = ta.get(f"ta_{cluster_id}")
        pattern = ta_entry.pattern if ta_entry else "?"
        print(f"  [text_interpreter] pattern: {pattern[:60]}")
    elif node_name == "bit_interpreter":
        bm = state.get("bit_mappings", {})
        cluster_id = state.get("current_cluster", "")
        bm_entry = bm.get(f"bm_{cluster_id}")
        n_fields = len(bm_entry.fields) if bm_entry else 0
        print(f"  [bit_interpreter] {n_fields} fields mapped")
    elif node_name == "knowledge_manager":
        print(f"  [knowledge_manager] KB={kb_count} entries")
    elif node_name == "supervisor":
        correction = state.get("correction_target", "")
        extra = f" → {correction}" if decision == "correct" and correction else ""
        print(f"  [supervisor] decision={decision}{extra}")
    else:
        print(f"  [{node_name}]")


def _print_coverage_report(state: dict) -> None:
    """Print details on uncovered instructions and low-confidence entries."""
    from agents.models import ClusterStatus, InstructionEntry

    clusters = state.get("clusters", {})
    knowledge = state.get("knowledge", {})

    # Clusters not in DONE status
    not_done = [
        (cid, c) for cid, c in clusters.items()
        if c.status != ClusterStatus.DONE
    ]
    if not_done:
        print("\n── Uncovered Clusters ──")
        for cid, c in not_done:
            reason = f"status={c.status.value}"
            print(f"  {cid}: {c.member_count} instructions ({reason})")

    # Low-confidence instruction entries
    low_conf = [
        (eid, e) for eid, e in knowledge.items()
        if isinstance(e, InstructionEntry) and e.confidence < 0.5
    ]
    if low_conf:
        print("\n── Low-Confidence Instructions (< 0.5) ──")
        for eid, e in low_conf:
            print(f"  {eid}: confidence={e.confidence:.2f} pattern={e.text_pattern}")

    if not not_done and not low_conf:
        print("\n  All clusters covered with acceptable confidence.")


def run_headless(
    graph, graph_config: dict, output_dir: str,
    pipeline_config: PipelineConfig | None = None,
) -> None:
    """Stream graph execution with progress reporting."""
    from agents.events import EventMultiplexer, agent_event_callback
    from agents.transcript import TranscriptWriter

    writer = TranscriptWriter(output_dir)
    conv_logger = AgentConversationLogger(output_dir)
    llm_logger = LLMCallLogger(output_dir)
    manifest = RunManifest(output_dir, config=pipeline_config)
    iter_logger = IterationSummaryLogger(output_dir)

    manifest.start()
    agent_event_callback.set(EventMultiplexer(
        writer, conv_logger, llm_logger, manifest,
    ))

    print("Pipeline started")
    state: dict = {}
    current_iteration = -1
    seen_summaries: set[int] = set()

    for event in graph.stream({}, config=graph_config):
        if not isinstance(event, dict):
            continue
        for node_name, partial in event.items():
            if not isinstance(partial, dict):
                if node_name != "escalate_gate":
                    logger.warning("Node %s returned %s, expected dict", node_name, type(partial).__name__)
                continue
            state = {**state, **partial}

            iteration = state.get("iteration", current_iteration)
            if iteration != current_iteration:
                current_iteration = iteration
                print(f"\n── Iteration {current_iteration} ──")

            _print_node_summary(node_name, state)

            if node_name == "supervisor":
                save_checkpoint(state, output_dir)
                # Write any new iteration summaries to iterations.jsonl
                summaries = state.get("iteration_summaries", [])
                for s in summaries:
                    key = id(s)
                    if key not in seen_summaries:
                        iter_logger.write(s)
                        seen_summaries.add(key)

    if state:
        save_checkpoint(state, output_dir)
        _print_coverage_report(state)

    manifest.finalize(state)
    coverage = state.get("coverage", 0.0)
    print(f"\nPipeline finished. Final coverage: {coverage:.1%}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="isa-recovery",
        description="ISA Recovery System — AI pipeline for reverse-engineering unknown ISAs",
    )
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--headless", action="store_true", help="Run without TUI (log to stdout)")
    parser.add_argument("--sleigh", action="store_true",
                        help="Run SLEIGH spec generation (requires existing checkpoint)")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=None,
                        help="Override log level from config")
    return parser.parse_args(argv)


def run_sleigh_headless(config: PipelineConfig, output_dir: str) -> None:
    """Load checkpoint, reconstruct KB, run SLEIGH generation, print summary."""
    from agents.checkpoint import load_checkpoint, reconstruct_v4_knowledge
    from agents.events import EventMultiplexer, agent_event_callback
    from agents.logging_config import AgentConversationLogger

    cp = load_checkpoint(output_dir)
    if cp is None:
        print("ERROR: No checkpoint found. Run the recovery pipeline first.", file=sys.stderr)
        sys.exit(1)

    raw_kb = cp.get("knowledge", {})
    if not raw_kb:
        print("ERROR: Checkpoint has no knowledge entries.", file=sys.stderr)
        sys.exit(1)

    knowledge = reconstruct_v4_knowledge(raw_kb)
    print(f"Loaded {len(knowledge)} knowledge entries from checkpoint")

    from agents.sleigh_generator import run_sleigh_generation

    sleigh_output = os.path.join(output_dir, "sleigh")

    # Set up agent event logging
    conv_logger = AgentConversationLogger(output_dir)
    agent_event_callback.set(conv_logger)

    def _progress(state):
        status = "OK" if state.compiles else "errors"
        print(
            f"  [sleigh] tool_calls={state.tool_calls} "
            f"llm_calls={state.llm_calls} compile={status}",
            flush=True,
        )

    spec_text, state = run_sleigh_generation(
        knowledge=knowledge,
        config=config,
        output_dir=sleigh_output,
        progress_callback=_progress,
    )

    print(f"\nSLEIGH generation finished: status={state.status}")
    print(f"  Compiles: {state.compiles}")
    print(f"  Tool calls: {state.tool_calls}")
    print(f"  LLM calls: {state.llm_calls}")
    print(f"  Files written: {list(state.files_written.keys())}")

    if spec_text:
        print(f"  Spec size: {len(spec_text)} bytes")
    if state.agent_summary:
        print(f"\nAgent summary:\n{state.agent_summary[:500]}")


def cli(argv: list[str] | None = None) -> None:
    _load_dotenv()
    args = parse_args(argv)
    config = load_config(args.config)
    config = validate_config(config, config_dir=Path(args.config).parent)
    _setup_logging(config, args.log_level, headless=args.headless)

    if args.sleigh:
        run_sleigh_headless(config, config.logging.output_dir)
        return

    resume_data = None
    if args.resume:
        resume_data = load_checkpoint(config.logging.output_dir)
        if resume_data is None:
            logger.warning("--resume specified but no checkpoint found, starting fresh")
        else:
            from agents.token_ledger import get_ledger
            get_ledger().load(resume_data.get("token_usage") or {})
    else:
        cp = checkpoint_path(config.logging.output_dir)
        if cp.is_file():
            try:
                with open(cp) as f:
                    cp_data = json.load(f)
                cp_iter = cp_data.get("iteration", "?")
                cp_cov = cp_data.get("coverage", 0) * 100
            except Exception:
                cp_iter, cp_cov = "?", 0
            msg = (
                f"WARNING: Checkpoint exists (iter {cp_iter}, {cp_cov:.1f}% coverage). "
                f"Pass --resume to continue. Starting fresh."
            )
            logger.warning(msg)
            print(msg, file=sys.stderr)

    graph = build_graph(config, headless=args.headless, resume_data=resume_data)
    graph_config = {"configurable": {"thread_id": "cli"}}

    if args.headless:
        run_headless(graph, graph_config, config.logging.output_dir, pipeline_config=config)
    else:
        from tui.app import ISARecoveryApp  # lazy: textual is optional dep

        app = ISARecoveryApp(graph=graph, config=graph_config, pipeline_config=config)
        app.run()


if __name__ == "__main__":
    cli()
