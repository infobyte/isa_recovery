"""Coverage screen — history chart and iteration summaries."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static


def _ascii_chart(values: list[float], width: int = 60, height: int = 10) -> str:
    """Simple ASCII line chart of coverage history."""
    if not values:
        return "No coverage data yet."

    min_v = 0.0
    max_v = max(max(values), 0.01)
    lines = []

    for row in range(height, -1, -1):
        threshold = min_v + (max_v - min_v) * row / height
        line = f"{threshold * 100:5.1f}% |"
        step = max(1, len(values) // width)
        for i in range(0, min(len(values), width)):
            idx = i * step if step > 1 else i
            if idx < len(values) and values[idx] >= threshold:
                line += "\u2588"
            else:
                line += " "
        lines.append(line)

    lines.append("       " + "-" * min(len(values), width))
    lines.append("       Iterations")
    return "\n".join(lines)


class CoverageScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static("", id="cov_chart")
        yield DataTable(id="cov_table")
        yield Static("", id="cov_detail")
        yield Footer()

    def _refresh_data(self) -> None:
        state = self.app.bridge.current_state  # type: ignore[attr-defined]
        summaries = state.get("iteration_summaries", [])

        # Derive coverage history from iteration summaries
        history = [s.coverage_after for s in summaries]
        chart = _ascii_chart(history)
        self.query_one("#cov_chart", Static).update(chart)

        table = self.query_one("#cov_table", DataTable)
        table.clear(columns=True)
        table.add_columns(
            "Iter", "Before", "After", "Delta", "Learned", "Decision"
        )

        for s in summaries:
            table.add_row(
                str(s.iteration),
                f"{s.coverage_before * 100:.1f}%",
                f"{s.coverage_after * 100:.1f}%",
                f"{s.coverage_delta * 100:+.1f}%",
                str(len(s.instructions_learned)),
                s.supervisor_decision,
            )

    on_show = _refresh_data
    on_screen_resume = _refresh_data

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        state = self.app.bridge.current_state  # type: ignore[attr-defined]
        summaries = state.get("iteration_summaries", [])

        table = self.query_one("#cov_table", DataTable)
        row_data = table.get_row(event.row_key)
        iter_num = int(row_data[0])

        match = next((s for s in summaries if s.iteration == iter_num), None)
        if match is None:
            return

        lines = [
            f"Iteration {match.iteration}",
            f"Target: {match.target_description}",
            f"Decision: {match.supervisor_decision}",
            f"Reasoning: {match.supervisor_reasoning}",
            f"Coverage: {match.coverage_before * 100:.1f}% → "
            f"{match.coverage_after * 100:.1f}% "
            f"(delta: {match.coverage_delta * 100:+.1f}%)",
            f"KB changes: +{match.knowledge_entries_created} created, "
            f"{match.knowledge_entries_confirmed} confirmed, "
            f"{match.knowledge_entries_revised} revised, "
            f"{match.knowledge_entries_deprecated} deprecated",
            f"Conflicts resolved: {match.conflicts_resolved}",
            f"Instructions learned: {len(match.instructions_learned)}",
        ]
        if match.instructions_learned:
            lines.append("  " + ", ".join(match.instructions_learned[:10]))
        lines.append(f"Agents active: {len(match.agent_logs)}")
        lines.append(f"Duration: {match.duration_seconds:.1f}s")

        self.query_one("#cov_detail", Static).update("\n".join(lines))
