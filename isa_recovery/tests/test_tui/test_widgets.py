"""Tests for tui.widgets — CoverageBar, LogStream, ChatWidget."""

from tui.widgets.coverage_bar import CoverageBar


class TestCoverageBar:
    def test_render_zero(self):
        bar = CoverageBar()
        result = bar.render()
        assert "0.0%" in result
        assert "\u2591" * 30 in result  # all empty

    def test_render_half(self):
        bar = CoverageBar()
        bar.coverage = 0.5
        result = bar.render()
        assert "50.0%" in result
        assert "\u2588" * 15 in result

    def test_render_full(self):
        bar = CoverageBar()
        bar.coverage = 1.0
        result = bar.render()
        assert "100.0%" in result
        assert "\u2588" * 30 in result

    def test_render_with_delta(self):
        bar = CoverageBar()
        bar.coverage = 0.42
        bar.delta = 0.012
        result = bar.render()
        assert "+1.2%" in result

    def test_render_no_delta_when_zero(self):
        bar = CoverageBar()
        bar.coverage = 0.42
        bar.delta = 0.0
        result = bar.render()
        assert "+" not in result
