"""Shared pytest fixtures and helpers."""

from __future__ import annotations

import pytest

from imm_recovery.types import Cluster, Solution


def assert_solution_round_trip(cluster: Cluster, sol: Solution) -> None:
    """Verify a solution reconstructs every sample's decoded_imm exactly."""
    for idx, s in enumerate(cluster.samples):
        pred = sol.reconstruct(s, cluster.size_bits)
        assert pred == s.decoded_imm, (
            f"sample {idx}: predicted {pred:#x} != actual {s.decoded_imm:#x}\n"
            f"  raw={s.raw_int:#x}  pc={s.pc}\n"
            f"  equation: {sol.format_equation()}"
        )


def assert_full_coverage(cluster: Cluster, sol: Solution) -> None:
    assert sol.coverage == len(cluster.samples), (
        f"coverage {sol.coverage}/{len(cluster.samples)}; "
        f"equation: {sol.format_equation()}"
    )
