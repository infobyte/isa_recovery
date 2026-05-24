"""Tests for text interpreter agent node."""

import pytest

from agents.models import ClusterStatus, TextAnalysis
from agents.text_interpreter import text_interpreter_node, _build_context
from tests.conftest import _make_sample_cluster


@pytest.fixture
def state_with_cluster():
    cluster = _make_sample_cluster()
    return {
        "clusters": {cluster.id: cluster},
        "current_cluster": cluster.id,
        "iteration": 1,
        "text_analyses": {},
        "agent_logs": [],
    }


class TestBuildContext:
    def test_includes_cluster_info(self):
        cluster = _make_sample_cluster()
        ctx = _build_context(cluster)
        assert "c_2b_000" in ctx
        assert "Members: 5" in ctx
        assert "WORD" in ctx

    def test_includes_samples(self):
        cluster = _make_sample_cluster()
        ctx = _build_context(cluster)
        assert "r0 = r1" in ctx

    def test_includes_correction_feedback(self):
        cluster = _make_sample_cluster()
        ctx = _build_context(cluster, correction_feedback="Fix the pattern")
        assert "Fix the pattern" in ctx
        assert "Supervisor Feedback" in ctx


class TestTextInterpreterNode:
    def test_produces_text_analysis(self, state_with_cluster, pipeline_config, monkeypatch):
        def mock_invoke(*args, **kwargs):
            return (
                '{"pattern": "{REG1} = {REG2}", "placeholders": {"REG1": 0, "REG2": 2}, '
                '"description": "register move", "notes": []}',
                [],
            )
        monkeypatch.setattr("agents.text_interpreter.invoke_with_retries", mock_invoke)

        result = text_interpreter_node(state_with_cluster, pipeline_config)

        assert "text_analyses" in result
        ta = result["text_analyses"]["ta_c_2b_000"]
        assert isinstance(ta, TextAnalysis)
        assert ta.pattern == "{REG1} = {REG2}"
        assert ta.placeholders == {"REG1": 0, "REG2": 2}
        assert ta.cluster_id == "c_2b_000"

    def test_updates_cluster_status(self, state_with_cluster, pipeline_config, monkeypatch):
        def mock_invoke(*args, **kwargs):
            return ('{"pattern": "x", "placeholders": {}, "description": "x", "notes": []}', [])
        monkeypatch.setattr("agents.text_interpreter.invoke_with_retries", mock_invoke)

        result = text_interpreter_node(state_with_cluster, pipeline_config)
        updated = result["clusters"]["c_2b_000"]
        assert updated.status == ClusterStatus.TEXT_DONE

    def test_produces_log_entry(self, state_with_cluster, pipeline_config, monkeypatch):
        def mock_invoke(*args, **kwargs):
            return ('{"pattern": "x", "placeholders": {}, "description": "x", "notes": []}', [])
        monkeypatch.setattr("agents.text_interpreter.invoke_with_retries", mock_invoke)

        result = text_interpreter_node(state_with_cluster, pipeline_config)
        assert len(result["agent_logs"]) == 1
        assert result["agent_logs"][0].agent == "text_interpreter"

    def test_handles_parse_failure(self, state_with_cluster, pipeline_config, monkeypatch):
        def mock_invoke(*args, **kwargs):
            return ("This is not valid JSON at all", [])
        monkeypatch.setattr("agents.text_interpreter.invoke_with_retries", mock_invoke)

        result = text_interpreter_node(state_with_cluster, pipeline_config)
        ta = result["text_analyses"]["ta_c_2b_000"]
        assert "ERROR" in ta.notes[0]

    def test_reads_correction_feedback(self, pipeline_config, monkeypatch):
        cluster = _make_sample_cluster()
        state = {
            "clusters": {cluster.id: cluster},
            "current_cluster": cluster.id,
            "iteration": 1,
            "text_analyses": {},
            "agent_logs": [],
            "correction_target": "text_interpreter",
            "correction_feedback": "reconsider column 2",
        }

        captured_context = {}
        def mock_invoke(system_prompt, context_message, *args, **kwargs):
            captured_context["ctx"] = context_message
            return ('{"pattern": "x", "placeholders": {}, "description": "x", "notes": []}', [])
        monkeypatch.setattr("agents.text_interpreter.invoke_with_retries", mock_invoke)

        text_interpreter_node(state, pipeline_config)
        assert "reconsider column 2" in captured_context["ctx"]


class TestInlineConstantPlaceholders:
    """Group B fix: fold IMM placeholders whose column has 1 unique value
    across all cluster members into a pattern literal.

    Mnemonic-implicit operands (`beqz`'s `== 0`, pi32v2's `ldr <<2` shift,
    `tbnz` comparand) get tokenized as `NUM` but aren't really variable.
    """

    def _make_cluster_with_const_imm(self, const_value, n=5):
        from agents.models import Cluster, ClusterMember
        from isatools.bit_analysis import identify_fixed_bits
        members, bit_strs = [], []
        for i in range(n):
            hi, lo = 0x40 | i, 0x00
            bits = f"{hi:08b}{lo:08b}"
            bit_strs.append(bits)
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=bytes([hi, lo]),
                text=f"if (r{i} == {const_value}) goto target",
                bits=bits,
                tokens=["if", "(", f"r{i}", "==", "NUM", ")", "goto", "target"],
            ))
        return Cluster(
            id="c_2b_test", size=2,
            type_pattern=("if", "(", "WORD", "==", "NUM", ")", "goto", "WORD"),
            bit_mask=identify_fixed_bits(bit_strs),
            member_count=n, members=members,
        )

    def test_constant_imm_inlined(self):
        from agents.text_interpreter import _inline_constant_placeholders
        c = self._make_cluster_with_const_imm("0")
        pattern, placeholders = _inline_constant_placeholders(
            "if ({REG1} == {IMM1}) goto {IMM2}",
            {"REG1": 2, "IMM1": 4, "IMM2": 7},
            c,
        )
        assert pattern == "if ({REG1} == 0) goto {IMM2}"
        assert "IMM1" not in placeholders
        assert "REG1" in placeholders and "IMM2" in placeholders

    def test_constant_imm_with_nonzero_value(self):
        from agents.text_interpreter import _inline_constant_placeholders
        c = self._make_cluster_with_const_imm("2")
        pattern, placeholders = _inline_constant_placeholders(
            "if ({REG1} == {IMM1}) goto {IMM2}",
            {"REG1": 2, "IMM1": 4, "IMM2": 7},
            c,
        )
        assert " == 2)" in pattern
        assert "IMM1" not in placeholders

    def test_varying_imm_kept(self):
        from agents.models import Cluster, ClusterMember
        from agents.text_interpreter import _inline_constant_placeholders
        from isatools.bit_analysis import identify_fixed_bits
        members, bit_strs = [], []
        for i, val in enumerate(["0", "4", "8", "12"]):
            hi, lo = 0x40 | i, 0x00
            bits = f"{hi:08b}{lo:08b}"
            bit_strs.append(bits)
            members.append(ClusterMember(
                address=0x1000 + i * 2,
                raw_bytes=bytes([hi, lo]),
                text=f"if (r{i} == {val}) goto target",
                bits=bits,
                tokens=["if", "(", f"r{i}", "==", "NUM", ")", "goto", "target"],
            ))
        c = Cluster(
            id="c_2b_var", size=2,
            type_pattern=("if", "(", "WORD", "==", "NUM", ")", "goto", "WORD"),
            bit_mask=identify_fixed_bits(bit_strs),
            member_count=4, members=members,
        )
        pattern, placeholders = _inline_constant_placeholders(
            "if ({REG1} == {IMM1}) goto {IMM2}",
            {"REG1": 2, "IMM1": 4, "IMM2": 7},
            c,
        )
        assert "{IMM1}" in pattern
        assert "IMM1" in placeholders

    def test_reg_placeholders_not_folded(self):
        from agents.text_interpreter import _inline_constant_placeholders
        c = self._make_cluster_with_const_imm("0")
        pattern, placeholders = _inline_constant_placeholders(
            "{REG1} = nop",
            {"REG1": 0},
            c,
        )
        assert "{REG1}" in pattern
        assert "REG1" in placeholders
