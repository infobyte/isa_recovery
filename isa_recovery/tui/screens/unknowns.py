"""Cluster browser screen — replaces the v3 unknowns screen."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static


class UnknownsScreen(Screen):
    """Browse clusters and their processing status."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("p", "toggle_priority", "Toggle Priority"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("", id="unk_summary")
        yield DataTable(id="unk_table")
        yield Static("", id="unk_detail")
        yield Footer()

    def _get_priority_clusters(self) -> set[str]:
        state = self.app.bridge.current_state  # type: ignore[attr-defined]
        return state.get("priority_clusters", set())

    def _refresh_data(self) -> None:
        state = self.app.bridge.current_state  # type: ignore[attr-defined]
        clusters = state.get("clusters", {})
        priority = self._get_priority_clusters()

        by_status: dict[str, int] = {}
        for c in clusters.values():
            s = c.status.value if hasattr(c.status, "value") else str(c.status)
            by_status[s] = by_status.get(s, 0) + 1

        priority_count = sum(1 for cid in priority if cid in clusters)
        summary = (
            f"Clusters: {len(clusters)} total | "
            + " | ".join(f"{s}: {n}" for s, n in sorted(by_status.items()))
        )
        if priority_count:
            summary += f" | priority: {priority_count}"
        self.query_one("#unk_summary", Static).update(summary)

        table = self.query_one("#unk_table", DataTable)
        table.clear(columns=True)
        table.add_columns("P", "ID", "Size", "Pattern", "Members", "Status", "Sample")

        for c in sorted(clusters.values(), key=lambda x: (x.id not in priority, -x.member_count)):
            pattern = " ".join(c.type_pattern) if c.type_pattern else ""
            status = c.status.value if hasattr(c.status, "value") else str(c.status)
            sample = c.members[0].text if c.members else ""
            marker = "*" if c.id in priority else ""
            table.add_row(
                marker,
                c.id,
                str(c.size),
                pattern[:30],
                str(c.member_count),
                status,
                sample[:40],
            )

    on_show = _refresh_data
    on_screen_resume = _refresh_data

    def action_toggle_priority(self) -> None:
        """Toggle priority on the currently highlighted cluster row."""
        table = self.query_one("#unk_table", DataTable)
        if table.row_count == 0:
            return
        try:
            row_key = table.coordinate_to_cell_key(table.cursor_coordinate).row_key
            row_data = table.get_row(row_key)
        except Exception:
            return

        # Column 1 is cluster ID (column 0 is the priority marker)
        cluster_id = str(row_data[1])
        bridge = self.app.bridge  # type: ignore[attr-defined]
        state = bridge.current_state
        priority: set[str] = set(state.get("priority_clusters", set()))

        if cluster_id in priority:
            priority.discard(cluster_id)
        else:
            priority.add(cluster_id)

        bridge._state = {**state, "priority_clusters": priority}
        self._refresh_data()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        state = self.app.bridge.current_state  # type: ignore[attr-defined]
        clusters = state.get("clusters", {})
        table = self.query_one("#unk_table", DataTable)
        row_data = table.get_row(event.row_key)
        # Column 1 is cluster ID (column 0 is priority marker)
        cluster_id = str(row_data[1])

        if cluster_id not in clusters:
            return

        cluster = clusters[cluster_id]
        priority = self._get_priority_clusters()
        priority_str = " ★ PRIORITY" if cluster_id in priority else ""
        lines = [
            f"Cluster: {cluster.id}{priority_str}",
            f"Size: {cluster.size} bytes",
            f"Type pattern: {' '.join(cluster.type_pattern)}",
            f"Members: {cluster.member_count}",
            f"Status: {cluster.status.value}",
            f"Bit mask: {cluster.bit_mask}",
        ]

        # Text Analysis
        ta = state.get("text_analyses", {}).get(f"ta_{cluster_id}")
        if ta:
            lines.extend([
                "",
                "── Text Analysis ──",
                f"  Pattern: {ta.pattern}",
                f"  Placeholders: {ta.placeholders}",
                f"  Description: {ta.description}",
            ])

        # Bit Mapping
        bm = state.get("bit_mappings", {}).get(f"bm_{cluster_id}")
        if bm:
            lines.extend(["", "── Bit Mapping ──"])
            for f in bm.fields:
                vm = f"mapping={f.value_mapping}" if f.value_mapping else "direct numeric"
                lines.append(
                    f"  {f.name}: bits [{f.pos_start}:{f.pos_end}] "
                    f"width={f.width} match={f.match_rate:.0%} {vm}"
                )
            if bm.unmapped_placeholders:
                lines.append(f"  Unmapped: {bm.unmapped_placeholders}")

        lines.extend(["", "── Sample Members ──"])
        for m in cluster.members[:10]:
            lines.append(f"  0x{m.address:04x}: {m.text}")

        self.query_one("#unk_detail", Static).update("\n".join(lines))
