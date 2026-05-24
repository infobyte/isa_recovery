"""Token-column clustering for instruction set recovery.

Deterministic, zero-hyperparameter algorithm that groups disassembled
instructions into families sharing the same opcode/encoding.

Pipeline: byte size → dedup → tokenize → token count → column analysis → clusters

Usage:
    from isatools.binary_utils import parse_objdump
    from isatools.bootstrap import cluster_instructions, compute_token_stats

    instructions = parse_objdump("firmware.asm")
    clusters = cluster_instructions(instructions)
    global_stats, per_cluster_stats = compute_token_stats(clusters)
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict

from isatools.binary_utils import bytes_to_bits
from isatools.models import RawInstruction

logger = logging.getLogger(__name__)

DIGRAPHS = {"--", "++", ">>", "<<", "!=", "+=", "-=", "=="}
BRACKETS = set("{}()[]")


def tokenize_minimal(text: str) -> list[str]:
    """Split instruction text into atomic tokens for column analysis.

    Rules:
    1. Split by whitespace
    2. Separate known digraphs as single tokens
    3. Separate brackets as single tokens
    4. Accumulate remaining characters
    5. Split any token containing alphanumeric chars by non-alnum symbols
    """
    tokens: list[str] = []
    for part in text.split():
        i = 0
        while i < len(part):
            if i + 1 < len(part) and part[i : i + 2] in DIGRAPHS:
                tokens.append(part[i : i + 2])
                i += 2
            elif part[i] in BRACKETS:
                tokens.append(part[i])
                i += 1
            else:
                j = i
                while j < len(part):
                    if part[j] in BRACKETS:
                        break
                    if j + 1 < len(part) and part[j : j + 2] in DIGRAPHS:
                        break
                    j += 1
                if j > i:
                    tokens.append(part[i:j])
                i = j

    result: list[str] = []
    for tok in tokens:
        if any(c.isalnum() for c in tok):
            parts = re.split(r"([^a-zA-Z0-9])", tok)
            result.extend(p for p in parts if p)
        else:
            result.append(tok)

    # Merge sign + number when they were adjacent in the original text.
    # Prevents "-25356" (split into ['-', '25356']) from producing a different
    # type pattern than "21776", which would split the same instruction into
    # two clusters based solely on immediate sign.
    adjacent_sign: set[int] = set()
    for i in range(len(result) - 1):
        if result[i] == '-' and _normalize_number(result[i + 1]) == 'NUM':
            if (result[i] + result[i + 1]) in text:
                adjacent_sign.add(i)

    normalized = [_normalize_number(t) for t in result]
    merged: list[str] = []
    i = 0
    while i < len(normalized):
        if i in adjacent_sign:
            merged.append('NUM')
            i += 2
        else:
            merged.append(normalized[i])
            i += 1
    return merged


def _token_type(tok: str) -> str:
    """Classify a token: NUM, WORD, or the literal symbol itself."""
    if tok == "NUM":
        return "NUM"
    if not any(c.isalnum() for c in tok):
        return tok  # keep actual symbol — it's structural
    return "WORD"


def _normalize_number(tok: str) -> str:
    """Replace decimal and hex literals with 'NUM'."""
    if tok.isdigit():
        return "NUM"
    if tok.startswith("0x") and len(tok) > 2 and all(c in "0123456789abcdefABCDEF" for c in tok[2:]):
        return "NUM"
    return tok


def find_discriminating_columns(
    rows: list[list[str]],
    n_tokens: int,
    token_columns: dict[str, set[int]],
) -> list[int]:
    """Find columns that discriminate instruction families.

    A column is discriminating when:
    - Not fixed (more than 1 unique value)
    - Not all-unique (fewer unique values than rows)
    - Tokens in it have low average column span (≤1.5) — positional, not floating
    - Few unique values (≤50% of group size)
    """
    disc_cols: list[int] = []
    n = len(rows)
    for col in range(n_tokens):
        values = [row[col] for row in rows]
        unique = set(values)
        n_unique = len(unique)

        if n_unique == 1 or n_unique == n:
            continue

        spans = [len(token_columns[v]) for v in unique]
        avg_span = sum(spans) / len(spans)

        if avg_span <= 1.5 and n_unique <= n * 0.5:
            disc_cols.append(col)

    return disc_cols


def cluster_instructions(
    instructions: list[RawInstruction],
    endianness: str = "little",
) -> list[list[dict]]:
    """Cluster instructions by byte size → token count → discriminating columns.

    Full pipeline: groups by byte size, de-duplicates by raw bytes, tokenizes,
    groups by token count, performs column frequency + span analysis, and groups
    by discriminating column values.

    Returns a list of clusters. Each cluster is a list of dicts:
        {"address": int, "bytes": str, "text": str, "bits": str}
    """
    # Filter out instructions whose text contains "unknown" (case-insensitive).
    # These are disassembler failures: they share a single tokenized text
    # pattern but span every architectural opcode, so they pollute opcode masks
    # and token-frequency stats. Address gaps left by removed instructions are
    # acceptable — each surviving instruction carries its own address.
    n_before = len(instructions)
    instructions = [
        inst for inst in instructions
        if "unknown" not in inst.text.lower()
    ]
    n_filtered = n_before - len(instructions)
    if n_filtered:
        logger.info(
            "Filtered %d unknown-text instructions before clustering "
            "(%d → %d)",
            n_filtered, n_before, len(instructions),
        )

    # Group by byte size
    by_size: dict[int, list[RawInstruction]] = defaultdict(list)
    for inst in instructions:
        by_size[inst.size].append(inst)

    all_clusters: list[list[dict]] = []

    for size in sorted(by_size):
        # De-duplicate by raw bytes
        seen: dict[bytes, RawInstruction] = {}
        for inst in by_size[size]:
            if inst.raw_bytes not in seen:
                seen[inst.raw_bytes] = inst
        unique = list(seen.values())

        # Convert to bit strings
        items = [
            (inst, bytes_to_bits(inst.raw_bytes, endianness)) for inst in unique
        ]

        clusters = _cluster_single_size(items)
        all_clusters.extend(clusters)

    return all_clusters


def _cluster_single_size(
    items: list[tuple[RawInstruction, str]],
) -> list[list[dict]]:
    """Cluster instructions of a single byte size."""
    # Tokenize
    tokenized: list[tuple[RawInstruction, str, list[str]]] = []
    for inst, bits in items:
        toks = tokenize_minimal(inst.text)
        tokenized.append((inst, bits, toks))

    # Group by type pattern (structural shape)
    by_pattern: dict[
        tuple[str, ...], list[tuple[RawInstruction, str, list[str]]]
    ] = defaultdict(list)
    for inst, bits, toks in tokenized:
        pattern = tuple(_token_type(t) for t in toks)
        by_pattern[pattern].append((inst, bits, toks))

    # Global token → set of column positions (across ALL patterns in this size group).
    # This lets the span heuristic see that e.g. "x0" appears at columns {1,3,5}
    # even when evaluating a pattern where it only occupies column 1.
    global_token_columns: dict[str, set[int]] = defaultdict(set)
    for _, _, toks in tokenized:
        for col, tok in enumerate(toks):
            global_token_columns[tok].add(col)

    clusters: list[list[dict]] = []

    for pattern in sorted(by_pattern):
        members = by_pattern[pattern]
        n_tok = len(pattern)
        rows = [toks for _, _, toks in members]

        disc_cols = find_discriminating_columns(rows, n_tok, global_token_columns)

        # Group by discriminating column values
        sub_groups: dict[
            tuple[str, ...], list[tuple[RawInstruction, str, list[str]]]
        ] = defaultdict(list)
        for inst, bits, toks in members:
            key = tuple(toks[c] for c in disc_cols) if disc_cols else ("*",)
            sub_groups[key].append((inst, bits, toks))

        for key in sorted(sub_groups):
            group = sub_groups[key]
            cluster: list[dict] = []
            for inst, bits, _toks in group:
                cluster.append(
                    {
                        "address": inst.address,
                        "bytes": inst.raw_bytes.hex(),
                        "text": inst.text,
                        "bits": bits,
                    }
                )
            clusters.append(cluster)

    return clusters


def compute_token_stats(
    clusters: list[list[dict]],
) -> tuple[dict[str, dict], list[dict[str, dict]]]:
    """Compute global and per-cluster token statistics.

    Returns:
        global_stats: token → {clusters, column_span, column_occurrences}
            - clusters: how many clusters this token appears in
            - column_span: how many distinct column positions globally
            - column_occurrences: {col_index: count} across all clusters
        per_cluster_stats: list parallel to clusters, each is
            token → {column_occurrences, instruction_count}
            - column_occurrences: {col_index: count} within this cluster
            - instruction_count: how many instructions in the cluster contain this token
    """
    # ── Global pass ──
    cluster_membership: dict[str, set[int]] = {}
    global_col_counts: dict[str, Counter[int]] = {}
    for i, cluster in enumerate(clusters):
        seen: set[str] = set()
        for item in cluster:
            toks = tokenize_minimal(item["text"])
            for col, tok in enumerate(toks):
                global_col_counts.setdefault(tok, Counter())[col] += 1
                seen.add(tok)
        for tok in seen:
            cluster_membership.setdefault(tok, set()).add(i)

    all_tokens = sorted(
        global_col_counts.keys(),
        key=lambda t: sum(global_col_counts[t].values()),
        reverse=True,
    )
    global_stats = {
        tok: {
            "clusters": len(cluster_membership.get(tok, set())),
            "column_span": len(global_col_counts[tok]),
            "column_occurrences": dict(sorted(global_col_counts[tok].items())),
        }
        for tok in all_tokens
    }

    # ── Per-cluster pass ──
    per_cluster_stats: list[dict[str, dict]] = []
    for cluster in clusters:
        col_counts: dict[str, Counter[int]] = {}
        presence: dict[str, set[int]] = {}
        for idx, item in enumerate(cluster):
            toks = tokenize_minimal(item["text"])
            for col, tok in enumerate(toks):
                col_counts.setdefault(tok, Counter())[col] += 1
                presence.setdefault(tok, set()).add(idx)
        local_tokens = sorted(
            col_counts.keys(),
            key=lambda t: sum(col_counts[t].values()),
            reverse=True,
        )
        per_cluster_stats.append({
            tok: {
                "column_occurrences": dict(sorted(col_counts[tok].items())),
                "instruction_count": len(presence[tok]),
            }
            for tok in local_tokens
        })

    return global_stats, per_cluster_stats
