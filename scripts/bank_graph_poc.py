#!/usr/bin/env python3
"""Register-bank co-occurrence graph PoC.

Reads a pipeline checkpoint and derives register banks structurally from the
`FieldMapping.value_mapping` dicts, with no reliance on register-name
conventions or mnemonic context.

Design (see wiki/docs/future-work.md § Fixes):

  - Each (instruction, placeholder) with a non-empty `value_mapping` contributes
    one co-occurrence set — hardware guarantees those names are all from one
    bank, because a single operand slot can't be filled from two banks.

  - For each set of size k, add a clique of C(k,2) undirected edges. Edge
    weight = number of distinct (instruction, placeholder) contexts in which
    the two names co-occurred.

  - Connected components of the resulting graph (weight >= 1) are the
    candidate banks. Over-splitting is accepted as the safe default; no merge
    heuristics are applied here.

This is a reporting tool, not a pipeline component. Its job is to let us see
what the data says before committing to an algorithm.

Usage:
    python scripts/bank_graph_poc.py \
        [--checkpoint PATH] \
        [--output-json PATH]

Defaults: MIPS integration checkpoint; JSON dump next to the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Union-find
# ─────────────────────────────────────────────────────────────────────────────


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, x: str) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path compression
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


# ─────────────────────────────────────────────────────────────────────────────
# Data extraction
# ─────────────────────────────────────────────────────────────────────────────


def extract_sets(checkpoint: dict) -> list[dict]:
    """Extract one record per (instruction, placeholder) with a value_mapping.

    Each record:
        {
            "instr_id":   "instruction:c_4b_155",
            "mnemonic":   "addiu",
            "category":   "alu",
            "placeholder":"REG1",
            "width":      5,
            "mapping":    {"a0": 4, "a1": 5, ...},
        }
    """
    kb = checkpoint["knowledge"]
    records = []
    for k, v in kb.items():
        if not k.startswith("instruction:"):
            continue
        if v.get("status") == "rejected":
            continue
        for fm in v.get("fields") or []:
            vm = fm.get("value_mapping")
            if not isinstance(vm, dict) or not vm:
                continue
            records.append({
                "instr_id": k,
                "mnemonic": v.get("mnemonic") or "?",
                "category": v.get("instr_category") or "?",
                "placeholder": fm.get("name") or "?",
                "width": fm.get("width", 0),
                "mapping": dict(vm),
            })
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Graph build
# ─────────────────────────────────────────────────────────────────────────────


def build_graph(records: list[dict]) -> tuple[set, dict, UnionFind]:
    """Build the weighted co-occurrence graph.

    Returns:
        nodes:   set of all register names observed
        edges:   dict[(a, b) -> weight],  a < b lexicographically
        uf:      union-find over nodes, unioned across every edge
    """
    nodes: set[str] = set()
    edges: dict[tuple[str, str], int] = defaultdict(int)
    uf = UnionFind()

    for rec in records:
        names = sorted(rec["mapping"].keys())
        for n in names:
            nodes.add(n)
            uf.add(n)
        # Clique contribution
        for a, b in combinations(names, 2):
            key = (a, b) if a < b else (b, a)
            edges[key] += 1
            uf.union(a, b)

    return nodes, dict(edges), uf


# ─────────────────────────────────────────────────────────────────────────────
# Component analysis
# ─────────────────────────────────────────────────────────────────────────────


def components_of(nodes: set[str], uf: UnionFind) -> dict[str, list[str]]:
    comps: dict[str, list[str]] = defaultdict(list)
    for n in nodes:
        comps[uf.find(n)].append(n)
    # Canonical label: the lexicographically smallest name in each component
    relabeled: dict[str, list[str]] = {}
    for members in comps.values():
        members.sort()
        relabeled[members[0]] = members
    return relabeled


def component_encodings(
    component_names: list[str], records: list[dict],
) -> dict[int, set[str]]:
    """For each encoding slot used in this component, which names appear there."""
    name_set = set(component_names)
    enc_to_names: dict[int, set[str]] = defaultdict(set)
    for rec in records:
        for name, enc in rec["mapping"].items():
            if name in name_set:
                enc_to_names[enc].add(name)
    return dict(enc_to_names)


def internal_edge_weights(
    component_names: list[str], edges: dict[tuple[str, str], int],
) -> list[int]:
    name_set = set(component_names)
    return [w for (a, b), w in edges.items() if a in name_set and b in name_set]


# ─────────────────────────────────────────────────────────────────────────────
# Cross-component analysis
# ─────────────────────────────────────────────────────────────────────────────


def cross_component_summary(
    components: dict[str, list[str]], records: list[dict],
) -> list[dict]:
    """For each pair of components, summarize encoding overlap and contradictions.

    If two components share an encoding with DIFFERENT name sets, that is an
    encoding contradiction — the data forbids merging them.
    If their encoding sets are disjoint, the data does not contradict merging,
    but also does not prove it (see future-work.md).
    """
    comp_encs: dict[str, dict[int, set[str]]] = {
        label: component_encodings(members, records)
        for label, members in components.items()
    }

    summary = []
    labels = sorted(components.keys())
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            la, lb = labels[i], labels[j]
            ea, eb = comp_encs[la], comp_encs[lb]
            shared = set(ea.keys()) & set(eb.keys())
            contradictions = []
            for enc in sorted(shared):
                if ea[enc] != eb[enc]:
                    contradictions.append({
                        "encoding": enc,
                        "names_a": sorted(ea[enc]),
                        "names_b": sorted(eb[enc]),
                    })
            summary.append({
                "comp_a": la,
                "comp_a_size": len(components[la]),
                "comp_b": lb,
                "comp_b_size": len(components[lb]),
                "shared_encodings": len(shared),
                "contradictions": len(contradictions),
                "disjoint": len(shared) == 0,
                "contradiction_sample": contradictions[:5],
            })
    return summary


def detect_aliases(
    component_names: list[str], records: list[dict],
) -> list[dict]:
    """Encodings within one component that carry >1 distinct name → aliases."""
    enc_to_names = component_encodings(component_names, records)
    aliases = []
    for enc, names in sorted(enc_to_names.items()):
        if len(names) > 1:
            aliases.append({"encoding": enc, "names": sorted(names)})
    return aliases


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────


def _fmt_stats(values: list[int]) -> str:
    if not values:
        return "—"
    return (
        f"n={len(values)} "
        f"min={min(values)} "
        f"max={max(values)} "
        f"mean={statistics.mean(values):.1f} "
        f"median={int(statistics.median(values))}"
    )


def _histogram(values: list[int], buckets: list[tuple[int, int]]) -> list[tuple[str, int]]:
    rows = []
    for lo, hi in buckets:
        count = sum(1 for v in values if lo <= v <= hi)
        label = f"{lo}" if lo == hi else f"{lo}-{hi}"
        rows.append((label, count))
    return rows


def print_sets(records: list[dict], components: dict[str, list[str]]) -> None:
    """Dump every (instruction, placeholder) set used as graph input."""
    uf_by_name: dict[str, str] = {}
    for label, members in components.items():
        for n in members:
            uf_by_name[n] = label

    # Group by component so the bank structure is visible.
    grouped: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        names = sorted(rec["mapping"].keys())
        comp = uf_by_name.get(names[0]) if names else "∅"
        grouped[comp].append(rec)

    print("\n" + "═" * 72)
    print("  INPUT SETS (one per instruction, placeholder)")
    print("═" * 72)
    for comp_label in sorted(grouped.keys(), key=lambda l: -len(grouped[l])):
        recs = grouped[comp_label]
        print(f"\n── Component <{comp_label}>  ({len(recs)} sets) ──")
        for rec in sorted(recs, key=lambda r: (r["mnemonic"], r["instr_id"])):
            header = (
                f"  [{rec['instr_id']}]  {rec['mnemonic']:<10} "
                f"{rec['placeholder']:<6} w={rec['width']}  "
                f"({len(rec['mapping'])} names)"
            )
            print(header)
            items = sorted(rec["mapping"].items(), key=lambda kv: kv[1])
            # Wrap at ~6 per line for readability.
            line = "    "
            for i, (name, enc) in enumerate(items):
                chunk = f"{name}:{enc:<3}"
                line += f"{chunk:<10}"
                if (i + 1) % 6 == 0:
                    print(line)
                    line = "    "
            if line.strip():
                print(line)


def print_report(
    records: list[dict],
    nodes: set[str],
    edges: dict[tuple[str, str], int],
    components: dict[str, list[str]],
) -> None:
    print("═" * 72)
    print("  BANK CO-OCCURRENCE GRAPH — PoC REPORT")
    print("═" * 72)

    # ── Sets ──
    set_sizes = [len(r["mapping"]) for r in records]
    widths = Counter(r["width"] for r in records)
    print(f"\nSETS (one per (instruction, placeholder) with value_mapping):")
    print(f"  total: {len(records)}")
    print(f"  size:  {_fmt_stats(set_sizes)}")
    print(f"  widths (bits): {dict(widths)}")

    # ── Edges ──
    weights = sorted(edges.values())
    print(f"\nEDGES (unique name pairs with weight ≥ 1):")
    print(f"  total:   {len(edges)}")
    print(f"  weight:  {_fmt_stats(weights)}")
    buckets = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 10**9)]
    print(f"  histogram:")
    for label, count in _histogram(weights, buckets):
        bar = "█" * max(1, int(50 * count / max(1, len(edges))))
        print(f"    w={label:>8}  {count:>5}  {bar}")

    # ── Components ──
    print(f"\nCOMPONENTS (candidate banks): {len(components)}")
    for label in sorted(components.keys(), key=lambda l: -len(components[l])):
        members = components[label]
        enc_map = component_encodings(members, records)
        int_weights = internal_edge_weights(members, edges)
        aliases = detect_aliases(members, records)
        print(f"\n  ── Candidate bank <{label}>  "
              f"({len(members)} names, {len(enc_map)} encodings) ──")
        print(f"    internal edge weight: {_fmt_stats(int_weights)}")

        # Encoding → name table. This is the proposed bank set.
        field_width = max((r["width"] for r in records if set(r["mapping"]) & set(members)), default=5)
        slot_count = 2 ** field_width
        print(f"    proposed bank (width={field_width} bits, {slot_count} slots):")
        unused_runs: list[tuple[int, int]] = []
        run_start: int | None = None
        for enc in range(slot_count):
            if enc in enc_map:
                if run_start is not None:
                    unused_runs.append((run_start, enc - 1))
                    run_start = None
                names = sorted(enc_map[enc])
                marker = "  ALIAS" if len(names) > 1 else ""
                print(f"      enc {enc:>3} → {', '.join(names)}{marker}")
            else:
                if run_start is None:
                    run_start = enc
        if run_start is not None:
            unused_runs.append((run_start, slot_count - 1))
        if unused_runs:
            parts = [f"{a}" if a == b else f"{a}-{b}" for a, b in unused_runs]
            print(f"      (unused slots: {', '.join(parts)})")

        if aliases:
            print(f"    alias summary: {len(aliases)} slot(s) with multiple names")

        # What mnemonics contributed to this component
        contrib = Counter()
        name_set = set(members)
        for rec in records:
            if any(n in name_set for n in rec["mapping"].keys()):
                contrib[rec["mnemonic"]] += 1
        top_mnems = ", ".join(f"{m}({c})" for m, c in contrib.most_common(8))
        print(f"    contributing mnemonics: {top_mnems}")

    # ── Cross-component ──
    print(f"\nCROSS-COMPONENT ENCODING OVERLAP:")
    x = cross_component_summary(components, records)
    if not x:
        print("  (only one component — no cross-comparison)")
        return
    print(f"  {'A':>18}  {'B':>18}  {'|A|':>4}  {'|B|':>4}  {'share':>5}  {'contra':>6}  disjoint?")
    for row in x:
        print(
            f"  {row['comp_a']:>18}  {row['comp_b']:>18}  "
            f"{row['comp_a_size']:>4}  {row['comp_b_size']:>4}  "
            f"{row['shared_encodings']:>5}  {row['contradictions']:>6}  "
            f"{'Y' if row['disjoint'] else 'N'}"
        )
    interesting = [r for r in x if r["disjoint"]]
    if interesting:
        print(f"\n  DISJOINT pairs ({len(interesting)}) would be candidates for the optional")
        print(f"  bridging merge pass. They do NOT contradict each other at any")
        print(f"  observed encoding. We do not merge them here — PoC only reports.")
    contra_pairs = [r for r in x if r["contradictions"]]
    if contra_pairs:
        print(f"\n  CONTRADICTING pairs ({len(contra_pairs)}): cannot be merged.")
        for r in contra_pairs[:3]:
            print(f"    <{r['comp_a']}> vs <{r['comp_b']}>: "
                  f"{r['contradictions']} slot(s), sample:")
            for c in r["contradiction_sample"][:3]:
                print(f"      enc {c['encoding']}: {c['names_a']}  vs  {c['names_b']}")


# ─────────────────────────────────────────────────────────────────────────────
# JSON dump
# ─────────────────────────────────────────────────────────────────────────────


def build_json_output(
    records: list[dict],
    nodes: set[str],
    edges: dict[tuple[str, str], int],
    components: dict[str, list[str]],
) -> dict:
    comp_list = []
    for label in sorted(components.keys(), key=lambda l: -len(components[l])):
        members = components[label]
        enc_map = component_encodings(members, records)
        comp_list.append({
            "label": label,
            "size": len(members),
            "names": members,
            "encodings": {str(k): sorted(v) for k, v in enc_map.items()},
            "aliases": detect_aliases(members, records),
        })
    # Pre-compute which component each set belongs to, for easy grouping
    # in the JSON dump.
    uf_by_name: dict[str, str] = {}
    for label, members in components.items():
        for n in members:
            uf_by_name[n] = label
    sets_dump = []
    for rec in records:
        names = sorted(rec["mapping"].keys())
        comp_label = uf_by_name.get(names[0]) if names else None
        sets_dump.append({
            "instr_id":    rec["instr_id"],
            "mnemonic":    rec["mnemonic"],
            "category":    rec["category"],
            "placeholder": rec["placeholder"],
            "width":       rec["width"],
            "component":   comp_label,
            "size":        len(names),
            "mapping":     rec["mapping"],
        })
    return {
        "summary": {
            "sets": len(records),
            "nodes": len(nodes),
            "edges": len(edges),
            "components": len(components),
        },
        "nodes": sorted(nodes),
        "sets": sets_dump,
        "edges": [
            {"a": a, "b": b, "weight": w}
            for (a, b), w in sorted(edges.items(), key=lambda kv: -kv[1])
        ],
        "components": comp_list,
        "cross_component": cross_component_summary(components, records),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/Users/tantrum/Research/yooz/isa-recovery/"
            "integration_tests/mips/output/checkpoint.json"
        ),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path for JSON dump (default: <checkpoint-dir>/bank_graph.json)",
    )
    parser.add_argument(
        "--dump-sets",
        action="store_true",
        help="Print every (instruction, placeholder) set, grouped by component",
    )
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    out_path = args.output_json or args.checkpoint.parent / "bank_graph.json"

    with args.checkpoint.open() as fh:
        checkpoint = json.load(fh)

    records = extract_sets(checkpoint)
    if not records:
        raise SystemExit("no (instruction, placeholder) sets with value_mapping found")

    nodes, edges, uf = build_graph(records)
    components = components_of(nodes, uf)

    print_report(records, nodes, edges, components)

    if args.dump_sets:
        print_sets(records, components)

    dump = build_json_output(records, nodes, edges, components)
    out_path.write_text(json.dumps(dump, indent=2))
    print(f"\nJSON dump written to: {out_path}")


if __name__ == "__main__":
    main()
