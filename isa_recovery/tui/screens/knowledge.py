"""Knowledge base screen — tree view of v4 typed knowledge entries."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import Footer, Header, Static, Tree
from textual.widgets.tree import TreeNode

from agents.models import (
    AddressingModeEntry,
    BitMapping,
    FlagModelEntry,
    InstructionEntry,
    KnowledgeEntryV4,
    RegisterEntry,
    RegisterFileEntry,
    TextAnalysis,
    TraitEntry,
)


def _add_entry_details(node: TreeNode, entry: KnowledgeEntryV4) -> None:
    """Attach type-specific detail leaves (and sub-nodes) to a KB entry node."""
    if isinstance(entry, RegisterEntry):
        node.add_leaf(f"name: {entry.name}, encoding: {entry.encoding}")
        if entry.width is not None:
            node.add_leaf(f"width: {entry.width} bits")
        if entry.role:
            node.add_leaf(f"role: {entry.role}")
        node.add_leaf(f"file: {entry.file}")

    elif isinstance(entry, InstructionEntry):
        node.add_leaf(f"cluster: {entry.cluster_id}, size: {entry.size}B")
        if entry.text_pattern:
            node.add_leaf(f"pattern: {entry.text_pattern}")
        if entry.description:
            node.add_leaf(f"description: {entry.description}")
        if entry.opcode_mask:
            node.add_leaf(f"opcode: {entry.opcode_value} (mask {entry.opcode_mask})")
        if entry.sample_count:
            node.add_leaf(f"samples: {entry.sample_count}")
        # Semantic enrichment
        if entry.mnemonic:
            node.add_leaf(f"mnemonic: {entry.mnemonic}")
        if entry.instr_category:
            node.add_leaf(f"category: {entry.instr_category}")
        if entry.affects_flags is not None:
            node.add_leaf(f"affects flags: {entry.affects_flags}")
        if entry.semantic:
            node.add_leaf(f"semantic: {entry.semantic}")
        if entry.branch_info:
            node.add_leaf(f"branch: {entry.branch_info}")
        # Per-placeholder field mappings
        if entry.fields:
            fields_node = node.add(f"fields ({len(entry.fields)})")
            for f in entry.fields:
                vm = f"mapping={f.value_mapping}" if f.value_mapping else "direct numeric"
                fields_node.add_leaf(
                    f"{f.name}: [{f.pos_start}:{f.pos_end}] width={f.width} "
                    f"match={f.match_rate:.0%} enc={f.encoding_type} {vm}"
                )

    elif isinstance(entry, AddressingModeEntry):
        node.add_leaf(f"pattern: {entry.pattern}")
        if entry.components:
            node.add_leaf(f"components: {', '.join(entry.components)}")
        if entry.seen_in_instructions:
            node.add_leaf(f"seen in: {', '.join(entry.seen_in_instructions)}")
        if entry.calculation:
            node.add_leaf(f"calculation: {entry.calculation}")
        if entry.access_size is not None:
            node.add_leaf(f"access size: {entry.access_size}B")

    elif isinstance(entry, TraitEntry):
        node.add_leaf(f"type: {entry.trait_type}, value: {entry.value}")

    elif isinstance(entry, RegisterFileEntry):
        node.add_leaf(
            f"file: {entry.file_name}, count: {entry.register_count}, "
            f"encoding width: {entry.encoding_width}b, max encoding: {entry.max_encoding}"
        )
        if entry.data_width is not None:
            node.add_leaf(f"data width: {entry.data_width} bits")
        if entry.registers:
            value = (
                ", ".join(entry.registers)
                if isinstance(entry.registers, list)
                else str(entry.registers)
            )
            node.add_leaf(f"registers: {value}")
        if entry.special_roles:
            roles = ", ".join(f"{k}→{v}" for k, v in entry.special_roles.items())
            node.add_leaf(f"special roles: {roles}")

    elif isinstance(entry, FlagModelEntry):
        if entry.flags:
            node.add_leaf(f"flags: {', '.join(entry.flags)}")
        if entry.producers:
            node.add_leaf(f"producers ({len(entry.producers)}): {', '.join(entry.producers)}")
        if entry.consumers:
            node.add_leaf(f"consumers ({len(entry.consumers)}): {', '.join(entry.consumers)}")


class KnowledgeScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Tree("Knowledge Base", id="kb_tree")
        yield Static("", id="kb_detail")
        yield Footer()

    def _refresh_data(self) -> None:
        state = self.app.bridge.current_state  # type: ignore[attr-defined]
        self._render_tree(state)

    on_show = _refresh_data
    on_screen_resume = _refresh_data

    def _render_tree(self, state: dict) -> None:
        kb = state.get("knowledge", {})
        text_analyses = state.get("text_analyses", {})
        bit_mappings = state.get("bit_mappings", {})

        tree = self.query_one("#kb_tree", Tree)
        tree.clear()
        tree.root.expand()

        status_marks = {
            "confirmed": "+",
            "hypothesis": "~",
            "rejected": "-",
        }

        # ── Knowledge entries by category ──
        categories: dict[str, list] = {}
        for entry in kb.values():
            cat = entry.category.value if hasattr(entry.category, "value") else str(entry.category)
            categories.setdefault(cat, []).append(entry)

        for cat, entries in sorted(categories.items()):
            cat_node = tree.root.add(f"{cat} ({len(entries)})")
            for entry in sorted(entries, key=lambda e: e.id):
                mark = status_marks.get(entry.status, "?")
                entry_node = cat_node.add(
                    f"[{mark}] {entry.id} (conf={entry.confidence:.2f})"
                )

                # Type-specific details
                _add_entry_details(entry_node, entry)

                # Lifecycle line
                entry_node.add_leaf(
                    f"created: iter {entry.created_iteration}"
                    f" → last updated: iter {entry.last_updated}"
                )

                # Evidence
                if entry.evidence:
                    ev_node = entry_node.add(f"evidence ({len(entry.evidence)})")
                    for ev in entry.evidence:
                        ev_node.add_leaf(ev)

        # ── Cluster Analyses (interpreter observations) ──
        if text_analyses or bit_mappings:
            # Collect all cluster IDs that have analyses
            cluster_ids = sorted(
                {ta.cluster_id for ta in text_analyses.values()}
                | {bm.cluster_id for bm in bit_mappings.values()}
            )
            analyses_node = tree.root.add(
                f"cluster analyses ({len(cluster_ids)})"
            )
            for cid in cluster_ids:
                cluster_node = analyses_node.add(cid)
                ta = text_analyses.get(f"ta_{cid}")
                if ta:
                    _add_text_analysis_node(cluster_node, ta)
                bm = bit_mappings.get(f"bm_{cid}")
                if bm:
                    _add_bit_mapping_node(cluster_node, bm)

        # ── Summary bar ──
        by_status: dict[str, int] = {}
        total_conf = 0.0
        for entry in kb.values():
            by_status[entry.status] = by_status.get(entry.status, 0) + 1
            total_conf += entry.confidence
        avg_conf = total_conf / len(kb) if kb else 0.0
        hypotheses = by_status.get("hypothesis", 0)

        detail = self.query_one("#kb_detail", Static)
        detail.update(
            f"Total: {len(kb)} | "
            f"Avg conf: {avg_conf:.2f} | "
            f"Unconfirmed: {hypotheses} | "
            f"Analyses: {len(text_analyses)} text, {len(bit_mappings)} bit"
        )


def _add_text_analysis_node(parent: TreeNode, ta: TextAnalysis) -> None:
    """Add text analysis details as tree children."""
    ta_node = parent.add(f"text: {ta.pattern}")
    if ta.description:
        ta_node.add_leaf(f"description: {ta.description}")
    if ta.placeholders:
        ta_node.add_leaf(
            f"placeholders: {', '.join(f'{k}→col{v}' for k, v in ta.placeholders.items())}"
        )
    if ta.notes:
        for note in ta.notes:
            ta_node.add_leaf(f"note: {note}")
    ta_node.add_leaf(f"iteration: {ta.iteration}")


def _add_bit_mapping_node(parent: TreeNode, bm: BitMapping) -> None:
    """Add bit mapping details as tree children."""
    n_fields = len(bm.fields)
    bm_node = parent.add(f"bits: {n_fields} field{'s' if n_fields != 1 else ''}")
    for f in bm.fields:
        vm = f"mapping={f.value_mapping}" if f.value_mapping else "direct numeric"
        bm_node.add_leaf(
            f"{f.name}: [{f.pos_start}:{f.pos_end}] width={f.width} "
            f"match={f.match_rate:.0%} {vm}"
        )
    if bm.unmapped_placeholders:
        bm_node.add_leaf(f"unmapped: {', '.join(bm.unmapped_placeholders)}")
    if bm.unmapped_bit_ranges:
        bm_node.add_leaf(f"unmapped bits: {bm.unmapped_bit_ranges}")
    if bm.notes:
        for note in bm.notes:
            bm_node.add_leaf(f"note: {note}")
    bm_node.add_leaf(f"iteration: {bm.iteration}")
