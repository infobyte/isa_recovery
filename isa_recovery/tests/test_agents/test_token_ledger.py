"""Tests for agents.token_ledger — recording, aggregation, and serialization."""

from types import SimpleNamespace

from agents.events import (
    current_agent_iteration,
    current_agent_name,
    current_cluster_id,
)
from agents.token_ledger import ActivityCounters, TokenLedger, TokenUsage


def _usage(input_tokens=0, output_tokens=0, cache_creation=0, cache_read=0):
    return TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_tokens=cache_creation,
        cache_read_tokens=cache_read,
    )


class TestTokenUsage:
    def test_total_sums_all_fields(self):
        u = _usage(10, 20, 5, 3)
        assert u.total == 38

    def test_add_accumulates(self):
        a = _usage(10, 20)
        a.add(_usage(5, 7, 1, 2))
        assert a.input_tokens == 15
        assert a.output_tokens == 27
        assert a.cache_creation_tokens == 1
        assert a.cache_read_tokens == 2

    def test_from_metadata_parses_langchain_shape(self):
        meta = {
            "input_tokens": 100,
            "output_tokens": 50,
            "input_token_details": {"cache_creation": 20, "cache_read": 10},
        }
        u = TokenUsage.from_metadata(meta)
        assert u.input_tokens == 100
        assert u.output_tokens == 50
        assert u.cache_creation_tokens == 20
        assert u.cache_read_tokens == 10

    def test_from_metadata_handles_none(self):
        assert TokenUsage.from_metadata(None) == TokenUsage()
        assert TokenUsage.from_metadata({}) == TokenUsage()


class TestTokenLedgerRecording:
    def test_record_accumulates_across_calls(self):
        ledger = TokenLedger()
        ledger.record("text_interpreter", 0, _usage(100, 50))
        ledger.record("text_interpreter", 0, _usage(200, 75))
        snap = ledger.snapshot_for("text_interpreter", 0)
        assert snap.input_tokens == 300
        assert snap.output_tokens == 125

    def test_record_zero_total_is_noop(self):
        ledger = TokenLedger()
        ledger.record("agent", 0, TokenUsage())
        assert ledger.pipeline == {}

    def test_record_from_response_uses_contextvars(self):
        ledger = TokenLedger()
        response = SimpleNamespace(usage_metadata={"input_tokens": 42, "output_tokens": 7})
        tok_name = current_agent_name.set("bit_interpreter")
        tok_iter = current_agent_iteration.set(3)
        try:
            ledger.record_from_response(response)
        finally:
            current_agent_name.reset(tok_name)
            current_agent_iteration.reset(tok_iter)
        snap = ledger.snapshot_for("bit_interpreter", 3)
        assert snap.input_tokens == 42
        assert snap.output_tokens == 7

    def test_record_from_response_respects_overrides(self):
        ledger = TokenLedger()
        response = SimpleNamespace(usage_metadata={"input_tokens": 11, "output_tokens": 2})
        ledger.record_from_response(response, agent="supervisor", iteration=5)
        assert ledger.snapshot_for("supervisor", 5).input_tokens == 11

    def test_record_sleigh_goes_to_sleigh_bucket(self):
        ledger = TokenLedger()
        response = SimpleNamespace(usage_metadata={"input_tokens": 300, "output_tokens": 20})
        ledger.record_from_response(response, agent="sleigh_generator", sleigh=True)
        assert ledger.sleigh["sleigh_generator"].input_tokens == 300
        assert ledger.pipeline == {}

    def test_record_from_response_attributes_to_cluster_when_set(self):
        """Pipeline calls with a current_cluster_id populate both buckets."""
        ledger = TokenLedger()
        response = SimpleNamespace(usage_metadata={"input_tokens": 60, "output_tokens": 10})
        tok_name = current_agent_name.set("text_interpreter")
        tok_iter = current_agent_iteration.set(2)
        tok_cluster = current_cluster_id.set("cluster_abc")
        try:
            ledger.record_from_response(response)
        finally:
            current_agent_name.reset(tok_name)
            current_agent_iteration.reset(tok_iter)
            current_cluster_id.reset(tok_cluster)
        # Both axes see the same usage
        assert ledger.snapshot_for("text_interpreter", 2).total == 70
        assert ledger.cluster["cluster_abc"]["text_interpreter"].total == 70

    def test_record_from_response_skips_cluster_when_unset(self):
        """Empty cluster id = no cluster attribution (still records per-iteration)."""
        ledger = TokenLedger()
        response = SimpleNamespace(usage_metadata={"input_tokens": 40, "output_tokens": 10})
        ledger.record_from_response(response, agent="supervisor", iteration=0)
        assert ledger.snapshot_for("supervisor", 0).total == 50
        assert ledger.cluster == {}

    def test_record_sleigh_does_not_touch_cluster_bucket(self):
        """SLEIGH generation shouldn't leak into any cluster's tally."""
        ledger = TokenLedger()
        response = SimpleNamespace(usage_metadata={"input_tokens": 100, "output_tokens": 10})
        tok_cluster = current_cluster_id.set("cluster_xyz")
        try:
            ledger.record_from_response(response, agent="sleigh_generator", sleigh=True)
        finally:
            current_cluster_id.reset(tok_cluster)
        assert ledger.cluster == {}
        assert ledger.sleigh["sleigh_generator"].total == 110


class TestTokenLedgerViews:
    def test_totals_per_agent_sums_iterations(self):
        ledger = TokenLedger()
        ledger.record("text_interpreter", 0, _usage(100, 50))
        ledger.record("text_interpreter", 1, _usage(200, 75))
        ledger.record("bit_interpreter", 1, _usage(50, 25))
        totals = ledger.totals_per_agent()
        assert totals["text_interpreter"].total == 100 + 50 + 200 + 75
        assert totals["bit_interpreter"].total == 50 + 25

    def test_totals_per_iteration_sums_agents(self):
        ledger = TokenLedger()
        ledger.record("text_interpreter", 0, _usage(100, 50))
        ledger.record("bit_interpreter", 0, _usage(30, 20))
        ledger.record("text_interpreter", 1, _usage(200, 100))
        per_iter = ledger.totals_per_iteration()
        assert per_iter[0].total == 100 + 50 + 30 + 20
        assert per_iter[1].total == 200 + 100

    def test_cumulative_per_iteration(self):
        ledger = TokenLedger()
        ledger.record("a", 0, _usage(100, 0))
        ledger.record("a", 2, _usage(50, 0))  # skips iter 1
        ledger.record("b", 2, _usage(25, 0))
        curve = ledger.cumulative_per_iteration()
        assert curve == [(0, 100), (2, 175)]

    def test_grand_total_includes_sleigh(self):
        ledger = TokenLedger()
        ledger.record("a", 0, _usage(100, 50))
        ledger.record_sleigh("sleigh_generator", _usage(200, 100))
        assert ledger.grand_total().total == 450

    def test_totals_per_cluster_sums_agents(self):
        ledger = TokenLedger()
        ledger.record_cluster("text_interpreter", "cX", _usage(100, 50))
        ledger.record_cluster("bit_interpreter", "cX", _usage(30, 20))
        ledger.record_cluster("text_interpreter", "cY", _usage(10, 5))
        per_cluster = ledger.totals_per_cluster()
        assert per_cluster["cX"].total == 100 + 50 + 30 + 20
        assert per_cluster["cY"].total == 10 + 5

    def test_tokens_for_cluster_returns_per_agent(self):
        ledger = TokenLedger()
        ledger.record_cluster("a", "c1", _usage(10, 5))
        ledger.record_cluster("b", "c1", _usage(7, 3))
        breakdown = ledger.tokens_for_cluster("c1")
        assert breakdown["a"].total == 15
        assert breakdown["b"].total == 10
        assert ledger.tokens_for_cluster("nonexistent") == {}

    def test_grand_total_excludes_cluster_bucket(self):
        """Cluster bucket mirrors pipeline; summing both would double-count."""
        ledger = TokenLedger()
        response = SimpleNamespace(usage_metadata={"input_tokens": 100, "output_tokens": 50})
        tok_cluster = current_cluster_id.set("c1")
        try:
            ledger.record_from_response(response, agent="a", iteration=0)
        finally:
            current_cluster_id.reset(tok_cluster)
        # Both buckets have 150; grand_total must not double to 300.
        assert ledger.grand_total().total == 150


class TestTokenLedgerSerialization:
    def test_record_llm_call_bumps_agent_and_cluster(self):
        ledger = TokenLedger()
        tok_name = current_agent_name.set("text_interpreter")
        tok_cluster = current_cluster_id.set("cX")
        try:
            ledger.record_llm_call()
            ledger.record_llm_call()
        finally:
            current_agent_name.reset(tok_name)
            current_cluster_id.reset(tok_cluster)
        assert ledger.agent_activity["text_interpreter"].llm_calls == 2
        assert ledger.cluster_activity["cX"]["text_interpreter"].llm_calls == 2
        assert ledger.agent_activity["text_interpreter"].tool_calls == 0

    def test_record_tool_call_bumps_agent_and_cluster(self):
        ledger = TokenLedger()
        ledger.record_tool_call(agent="bit_interpreter", cluster_id="cY")
        ledger.record_tool_call(agent="bit_interpreter", cluster_id="cY")
        ledger.record_tool_call(agent="bit_interpreter", cluster_id="cY")
        assert ledger.agent_activity["bit_interpreter"].tool_calls == 3
        assert ledger.cluster_activity["cY"]["bit_interpreter"].tool_calls == 3

    def test_record_call_without_cluster_skips_cluster_bucket(self):
        ledger = TokenLedger()
        ledger.record_llm_call(agent="supervisor")  # no cluster context
        assert ledger.agent_activity["supervisor"].llm_calls == 1
        assert ledger.cluster_activity == {}

    def test_activity_totals_per_cluster(self):
        ledger = TokenLedger()
        ledger.record_llm_call(agent="a", cluster_id="c1")
        ledger.record_llm_call(agent="b", cluster_id="c1")
        ledger.record_tool_call(agent="a", cluster_id="c1")
        totals = ledger.activity_totals_per_cluster()
        assert totals["c1"].llm_calls == 2
        assert totals["c1"].tool_calls == 1

    def test_activity_roundtrip(self):
        ledger = TokenLedger()
        ledger.record_llm_call(agent="a", cluster_id="c1")
        ledger.record_tool_call(agent="a", cluster_id="c1")
        ledger.record_tool_call(agent="b")  # no cluster
        raw = ledger.to_dict()
        restored = TokenLedger()
        restored.load(raw)
        assert restored.activity_per_agent()["a"] == ActivityCounters(llm_calls=1, tool_calls=1)
        assert restored.activity_per_agent()["b"] == ActivityCounters(llm_calls=0, tool_calls=1)
        assert restored.activity_for_cluster("c1")["a"] == ActivityCounters(llm_calls=1, tool_calls=1)

    def test_roundtrip_preserves_data(self):
        ledger = TokenLedger()
        ledger.record("text_interpreter", 0, _usage(100, 50, 10, 5))
        ledger.record("bit_interpreter", 1, _usage(200, 75))
        ledger.record_cluster("text_interpreter", "cA", _usage(100, 50, 10, 5))
        ledger.record_cluster("bit_interpreter", "cB", _usage(200, 75))
        ledger.record_sleigh("sleigh_generator", _usage(300, 20))

        raw = ledger.to_dict()
        restored = TokenLedger()
        restored.load(raw)

        assert restored.snapshot_for("text_interpreter", 0) == _usage(100, 50, 10, 5)
        assert restored.snapshot_for("bit_interpreter", 1) == _usage(200, 75)
        assert restored.tokens_for_cluster("cA")["text_interpreter"] == _usage(100, 50, 10, 5)
        assert restored.tokens_for_cluster("cB")["bit_interpreter"] == _usage(200, 75)
        assert restored.sleigh["sleigh_generator"] == _usage(300, 20)

    def test_load_empty_is_noop(self):
        ledger = TokenLedger()
        ledger.record("a", 0, _usage(10, 5))
        ledger.load({})  # Must not clear existing data
        assert ledger.snapshot_for("a", 0).total == 15

    def test_load_drops_unknown_fields(self):
        ledger = TokenLedger()
        raw = {
            "pipeline": {
                "0": {"a": {"input_tokens": 10, "output_tokens": 5, "bogus": 999}}
            },
            "sleigh": {},
        }
        ledger.load(raw)
        assert ledger.snapshot_for("a", 0).input_tokens == 10

    def test_load_handles_non_integer_iteration_keys_gracefully(self):
        ledger = TokenLedger()
        raw = {
            "pipeline": {"bad": {"a": {"input_tokens": 10}}},
            "sleigh": {},
        }
        ledger.load(raw)
        assert ledger.pipeline == {}
