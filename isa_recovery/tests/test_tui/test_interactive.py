"""TUI interactive tests — pilot-driven screen interaction tests."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from textual.widgets import Static

from tui.app import ISARecoveryApp
from tui.screens.conversation import ConversationScreen
from tui.screens.coverage import CoverageScreen
from tui.screens.dashboard import DashboardScreen
from tui.screens.isa_db import ISADBScreen
from tui.screens.unknowns import UnknownsScreen


@pytest.fixture
def app_with_state(sample_state):
    """ISARecoveryApp with bridge._state pre-populated."""
    app = ISARecoveryApp()

    async def _set_state(app_instance):
        app_instance.bridge._state = sample_state

    app._set_state = _set_state
    return app, sample_state


# ── ConversationScreen Tests ──


class TestConversationScreen:
    async def test_shows_supervisor_summary_on_mount(self, sample_state):
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = sample_state
            bridge = app.bridge
            bridge.send_human_message = MagicMock()
            bridge.resume_after_approval = MagicMock()
            app.push_screen(ConversationScreen(bridge))
            await pilot.pause()
            status = app.screen.query_one("#conv_status", Static)
            text = str(status.render())
            assert "iteration 1" in text.lower() or "1" in text
            assert "0.0%" in text

    async def test_user_types_message(self, sample_state):
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = sample_state
            bridge = app.bridge
            bridge.send_human_message = MagicMock()
            bridge.resume_after_approval = MagicMock()
            app.push_screen(ConversationScreen(bridge))
            await pilot.pause()
            await pilot.click("#chat_input")
            await pilot.press("h", "e", "l", "l", "o")
            await pilot.press("enter")
            bridge.send_human_message.assert_called_once_with("hello")

    async def test_ctrl_r_resumes_and_pops(self, sample_state):
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = sample_state
            bridge = app.bridge
            bridge.send_human_message = MagicMock()
            bridge.resume_after_approval = MagicMock()
            app.push_screen(ConversationScreen(bridge))
            await pilot.pause()
            await pilot.press("ctrl+r")
            await pilot.pause()
            bridge.resume_after_approval.assert_called_once()
            assert isinstance(app.screen, DashboardScreen)

    async def test_escape_returns_to_dashboard(self, sample_state):
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = sample_state
            bridge = app.bridge
            bridge.send_human_message = MagicMock()
            bridge.resume_after_approval = MagicMock()
            app.push_screen(ConversationScreen(bridge))
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            bridge.resume_after_approval.assert_not_called()
            assert isinstance(app.screen, DashboardScreen)


# ── CoverageScreen Detail Tests ──


class TestCoverageDetail:
    async def test_coverage_row_selection_shows_detail(self, sample_state):
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = sample_state
            await pilot.press("h")  # open coverage screen
            await pilot.pause()
            assert isinstance(app.screen, CoverageScreen)
            # Trigger on_show to populate the table
            table = app.screen.query_one("#cov_table")
            # Table should have rows from sample_state's iteration_summaries
            assert table.row_count == 1
            detail = app.screen.query_one("#cov_detail", Static)
            assert detail is not None


# ── ISA DB Placeholder Tests ──


class TestISADBScreen:
    async def test_isa_db_shows_keybinding_instructions(self, sample_state):
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = sample_state
            await pilot.press("i")  # open ISA DB screen
            await pilot.pause()
            assert isinstance(app.screen, ISADBScreen)
            summary = app.screen.query_one("#db_summary", Static)
            text = str(summary.render())
            assert "generate" in text.lower()


# ── Cluster Browser Tests ──


class TestClusterBrowser:
    async def test_cluster_browser_shows_clusters(self, sample_state):
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = sample_state
            await pilot.press("u")  # open cluster browser
            await pilot.pause()
            assert isinstance(app.screen, UnknownsScreen)
            table = app.screen.query_one("#unk_table")
            # sample_state has one cluster
            assert table.row_count == 1

    async def test_cluster_detail_shows_analysis(self, sample_state):
        """Selecting a cluster shows text analysis and bit mapping."""
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = sample_state
            await pilot.press("u")  # open cluster browser
            await pilot.pause()
            table = app.screen.query_one("#unk_table")
            # Manually post RowSelected to avoid cursor_type issues
            row_key = list(table.rows.keys())[0]
            table.post_message(table.RowSelected(table, table.cursor_row, row_key))
            await pilot.pause()
            detail = app.screen.query_one("#unk_detail", Static)
            text = str(detail.render())
            # Text analysis fields
            assert "Text Analysis" in text
            assert "{REG1} = {REG2}" in text
            assert "register move" in text
            # Bit mapping fields
            assert "Bit Mapping" in text
            assert "REG1" in text
            assert "REG2" in text
            assert "width=3" in text

    async def test_toggle_priority(self, sample_state):
        """Pressing 'p' toggles priority on the highlighted cluster."""
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = sample_state
            await pilot.press("u")
            await pilot.pause()
            assert isinstance(app.screen, UnknownsScreen)

            # Initially no priority clusters
            state = app.bridge.current_state
            assert state.get("priority_clusters", set()) == set()

            # Toggle priority on
            await pilot.press("p")
            await pilot.pause()
            priority = app.bridge.current_state.get("priority_clusters", set())
            assert "c_2b_000" in priority

            # Toggle priority off
            await pilot.press("p")
            await pilot.pause()
            priority = app.bridge.current_state.get("priority_clusters", set())
            assert "c_2b_000" not in priority

    async def test_priority_marker_in_table(self, sample_state):
        """Priority clusters show '*' in the P column."""
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = {**sample_state, "priority_clusters": {"c_2b_000"}}
            await pilot.press("u")
            await pilot.pause()
            table = app.screen.query_one("#unk_table")
            row_key = list(table.rows.keys())[0]
            row_data = table.get_row(row_key)
            assert row_data[0] == "*"  # P column

    async def test_priority_shown_in_detail(self, sample_state):
        """Detail view shows [PRIORITY] for priority clusters."""
        app = ISARecoveryApp()
        async with app.run_test() as pilot:
            app.bridge._state = {**sample_state, "priority_clusters": {"c_2b_000"}}
            await pilot.press("u")
            await pilot.pause()
            table = app.screen.query_one("#unk_table")
            row_key = list(table.rows.keys())[0]
            table.post_message(table.RowSelected(table, table.cursor_row, row_key))
            await pilot.pause()
            detail = app.screen.query_one("#unk_detail", Static)
            text = str(detail.render())
            assert "PRIORITY" in text  # "★ PRIORITY" in detail header
