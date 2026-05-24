"""Tests for tui.app — ISARecoveryApp navigation and key bindings."""

import pytest

from textual.widgets import Static

from tui.app import ISARecoveryApp
from tui.screens.dashboard import DashboardScreen
from tui.widgets.coverage_bar import CoverageBar


@pytest.fixture
def app():
    return ISARecoveryApp()


class TestAppStartup:
    async def test_dashboard_is_initial_screen(self, app):
        async with app.run_test() as pilot:
            assert isinstance(app.screen, DashboardScreen)

    async def test_bridge_exists(self, app):
        async with app.run_test() as pilot:
            bridge = app.bridge
            assert bridge is not None
            assert bridge.current_state == {}

    async def test_coverage_bar_present(self, app):
        async with app.run_test() as pilot:
            bar = app.screen.query_one("#coverage_bar", CoverageBar)
            assert bar is not None


class TestNavigation:
    async def test_push_agents_screen(self, app):
        async with app.run_test() as pilot:
            await pilot.press("a")
            from tui.screens.agent_conversations import AgentConversationsScreen
            assert isinstance(app.screen, AgentConversationsScreen)

    async def test_push_knowledge_screen(self, app):
        async with app.run_test() as pilot:
            await pilot.press("k")
            from tui.screens.knowledge import KnowledgeScreen
            assert isinstance(app.screen, KnowledgeScreen)

    async def test_push_isa_db_screen(self, app):
        async with app.run_test() as pilot:
            await pilot.press("i")
            from tui.screens.isa_db import ISADBScreen
            assert isinstance(app.screen, ISADBScreen)

    async def test_push_unknowns_screen(self, app):
        async with app.run_test() as pilot:
            await pilot.press("u")
            from tui.screens.unknowns import UnknownsScreen
            assert isinstance(app.screen, UnknownsScreen)

    async def test_push_coverage_screen(self, app):
        async with app.run_test() as pilot:
            await pilot.press("h")
            from tui.screens.coverage import CoverageScreen
            assert isinstance(app.screen, CoverageScreen)

    async def test_escape_returns_to_dashboard(self, app):
        async with app.run_test() as pilot:
            await pilot.press("a")
            await pilot.press("escape")
            assert isinstance(app.screen, DashboardScreen)

    async def test_round_trip_navigation(self, app):
        """Navigate to each screen and back."""
        async with app.run_test() as pilot:
            for key in ("a", "k", "i", "u", "h"):
                await pilot.press(key)
                assert not isinstance(app.screen, DashboardScreen)
                await pilot.press("escape")
                assert isinstance(app.screen, DashboardScreen)


class TestQuitConfirmation:
    async def test_q_pushes_confirm_modal(self, app):
        """Pressing 'q' must show the confirmation modal, not exit."""
        from tui.screens.quit_confirm import QuitConfirmScreen

        async with app.run_test() as pilot:
            await pilot.press("q")
            assert isinstance(app.screen, QuitConfirmScreen)

    async def test_n_cancels_quit(self, app):
        """'n' in the modal dismisses back to the dashboard."""
        async with app.run_test() as pilot:
            await pilot.press("q")
            await pilot.press("n")
            assert isinstance(app.screen, DashboardScreen)

    async def test_escape_cancels_quit(self, app):
        """'escape' in the modal dismisses back to the dashboard."""
        async with app.run_test() as pilot:
            await pilot.press("q")
            await pilot.press("escape")
            assert isinstance(app.screen, DashboardScreen)

    async def test_q_in_modal_dismisses_it(self, app):
        """'q' while the modal is up cancels rather than stacking a second modal."""
        async with app.run_test() as pilot:
            await pilot.press("q")
            await pilot.press("q")
            assert isinstance(app.screen, DashboardScreen)

    async def test_y_confirms_and_exits(self, app, monkeypatch):
        """'y' in the modal triggers app.exit()."""
        called: list[bool] = []
        monkeypatch.setattr(app, "exit", lambda *a, **kw: called.append(True))

        async with app.run_test() as pilot:
            await pilot.press("q")
            await pilot.press("y")
            # Give the dismiss callback a chance to run
            await pilot.pause()

        assert called == [True]
