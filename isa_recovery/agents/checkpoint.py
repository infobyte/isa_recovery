"""V4 pipeline state checkpoint — save/load for --resume support.

Saves progress-related state (clusters, knowledge, text_analyses, bit_mappings,
iteration, coverage) to JSON. Binary data and instructions are NOT saved —
they are re-derived from config on resume.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from enum import Enum
from pathlib import Path

from agents.models import (
    AddressingModeEntry,
    BitMapping,
    FlagModelEntry,
    FieldMapping,
    InstructionEntry,
    KnowledgeCategory,
    KnowledgeEntryV4,
    RegisterEntry,
    RegisterFileEntry,
    TextAnalysis,
    TraitEntry,
)
from isatools.models import AgentLogEntry, IterationSummary

logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = "checkpoint.json"


def _default_serializer(obj):
    """Handle enums, bytes, dataclasses, and other non-JSON types."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, tuple):
        return list(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    return str(obj)


def checkpoint_path(output_dir: str) -> Path:
    return Path(output_dir) / CHECKPOINT_FILENAME


def save_checkpoint(state: dict, output_dir: str) -> Path:
    """Save resumable state fields to JSON. Returns the checkpoint path.

    Preserves the ``sleigh`` section written by ``save_sleigh_checkpoint`` —
    SLEIGH generation and the main pipeline write to the same file.
    """
    path = checkpoint_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Preserve sleigh section that may have been written separately
    existing_sleigh: dict | None = None
    if path.is_file():
        try:
            with open(path) as f:
                existing_sleigh = json.load(f).get("sleigh")
        except (OSError, json.JSONDecodeError):
            existing_sleigh = None

    data = {
        "iteration": state.get("iteration", 0),
        "coverage": state.get("coverage", 0.0),
        "supervisor_decision": state.get("supervisor_decision", ""),
        "endianness": state.get("endianness", "little"),
    }

    # Serialize complex objects
    for key in ("knowledge", "text_analyses", "bit_mappings"):
        section = state.get(key, {})
        if section:
            data[key] = {
                k: asdict(v) if hasattr(v, "__dataclass_fields__") else v
                for k, v in section.items()
            }

    # Iteration summaries drive the coverage chart / per-iteration table
    summaries = state.get("iteration_summaries", [])
    if summaries:
        data["iteration_summaries"] = [
            asdict(s) if hasattr(s, "__dataclass_fields__") else s
            for s in summaries
        ]

    # Save cluster statuses (not full members — those are re-derived)
    clusters = state.get("clusters", {})
    if clusters:
        data["cluster_statuses"] = {
            cid: c.status.value if hasattr(c, "status") and hasattr(c.status, "value")
            else str(c.get("status", "pending") if isinstance(c, dict) else "pending")
            for cid, c in clusters.items()
        }

    # User priority overrides
    priority = state.get("priority_clusters")
    if priority:
        data["priority_clusters"] = sorted(priority)

    # Synthetic-subset sentinel (preserve through save/load cycles).
    # See `agents/bootstrap.py` for the resume-time handling.
    if state.get("_synthetic_subset"):
        data["_synthetic_subset"] = True

    # Token usage ledger snapshot
    from agents.token_ledger import get_ledger
    data["token_usage"] = get_ledger().to_dict()

    if existing_sleigh:
        data["sleigh"] = existing_sleigh

    with open(path, "w") as f:
        json.dump(data, f, default=_default_serializer, indent=2)

    logger.info("Checkpoint saved to %s (iteration %d)", path, data["iteration"])
    return path


def load_checkpoint(output_dir: str) -> dict | None:
    """Load checkpoint if it exists. Returns raw dict or None."""
    path = checkpoint_path(output_dir)
    if not path.is_file():
        logger.info("No checkpoint found at %s", path)
        return None

    with open(path) as f:
        data = json.load(f)

    if not data:
        return None

    logger.info(
        "Loaded checkpoint from %s (iteration %d, coverage %.1f%%)",
        path, data.get("iteration", 0), data.get("coverage", 0) * 100,
    )
    return data


def save_sleigh_checkpoint(state, output_dir: str) -> Path:
    """Patch the ``sleigh`` section of the unified checkpoint.

    Reads the existing ``checkpoint.json`` (if any), updates only the
    ``sleigh`` subtree, and writes it back. Preserves all pipeline fields so
    SLEIGH saves are safe to run concurrently with a suspended main pipeline.
    """
    from dataclasses import asdict as _asdict

    path = checkpoint_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    data: dict = {}
    if path.is_file():
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            data = {}

    sleigh_dict = _asdict(state)
    data["sleigh"] = sleigh_dict

    from agents.token_ledger import get_ledger
    data["token_usage"] = get_ledger().to_dict()

    with open(path, "w") as f:
        json.dump(data, f, default=_default_serializer, indent=2)

    logger.info(
        "Checkpoint sleigh section saved (status=%s, filled=%d/%d)",
        state.status, state.filled, state.total,
    )
    return path


def load_sleigh_checkpoint(output_dir: str) -> dict | None:
    """Return the sleigh sub-dict from the unified checkpoint, or None."""
    cp = load_checkpoint(output_dir)
    if cp is None:
        return None
    return cp.get("sleigh")


def reconstruct_text_analyses(raw: dict) -> dict[str, TextAnalysis]:
    """Rebuild TextAnalysis objects from checkpoint dicts."""
    result: dict[str, TextAnalysis] = {}
    for key, d in raw.items():
        result[key] = TextAnalysis(**d)
    return result


def reconstruct_bit_mappings(raw: dict) -> dict[str, BitMapping]:
    """Rebuild BitMapping objects from checkpoint dicts."""
    result: dict[str, BitMapping] = {}
    for key, d in raw.items():
        fields = [FieldMapping(**f) for f in d.get("fields", [])]
        unmapped_ranges = [tuple(r) for r in d.get("unmapped_bit_ranges", [])]
        result[key] = BitMapping(
            id=d["id"],
            cluster_id=d["cluster_id"],
            iteration=d["iteration"],
            fields=fields,
            unmapped_placeholders=d.get("unmapped_placeholders", []),
            unmapped_bit_ranges=unmapped_ranges,
            notes=d.get("notes", []),
        )
    return result


_KNOWLEDGE_CONSTRUCTORS: dict[str, type[KnowledgeEntryV4]] = {
    "register": RegisterEntry,
    "instruction": InstructionEntry,
    "addressing_mode": AddressingModeEntry,
    "trait": TraitEntry,
    "register_file": RegisterFileEntry,
    "flag_model": FlagModelEntry,
}


def reconstruct_iteration_summaries(raw: list) -> list[IterationSummary]:
    """Rebuild IterationSummary objects (with nested AgentLogEntry) from checkpoint."""
    result: list[IterationSummary] = []
    for d in raw:
        if not isinstance(d, dict):
            continue
        d = dict(d)
        d["agent_logs"] = [
            AgentLogEntry(**log) if isinstance(log, dict) else log
            for log in d.get("agent_logs", [])
        ]
        try:
            result.append(IterationSummary(**d))
        except TypeError as exc:
            logger.warning("Skipping malformed iteration summary: %s", exc)
    return result


def reconstruct_v4_knowledge(raw: dict) -> dict[str, KnowledgeEntryV4]:
    """Rebuild typed KnowledgeEntryV4 subclass objects from checkpoint dicts."""
    result: dict[str, KnowledgeEntryV4] = {}
    for key, d in raw.items():
        category_str = d.get("category", "trait")
        cls = _KNOWLEDGE_CONSTRUCTORS.get(category_str)
        if cls is None:
            logger.warning("Unknown knowledge category %r for key %r, skipping", category_str, key)
            continue

        # Coerce category string → enum
        d = dict(d)  # don't mutate checkpoint data
        d["category"] = KnowledgeCategory(category_str)

        # InstructionEntry has nested FieldMapping objects
        if cls is InstructionEntry and "fields" in d:
            d["fields"] = [FieldMapping(**f) for f in d["fields"]]

        result[key] = cls(**d)
    return result
