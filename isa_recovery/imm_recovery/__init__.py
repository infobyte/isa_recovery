"""Immediate-encoding recovery.

See README.md for the framework overview and docs/design.md for type schemas.
"""

from imm_recovery.types import (
    Sample,
    Cluster,
    Solution,
    RecoveryResult,
    BitSource,
    to_msb_first,
)
from imm_recovery.solver import recover
from imm_recovery.sleigh_gen import SleighFragment, solution_to_sleigh
from imm_recovery.serialization import (
    solution_to_dict,
    solution_from_dict,
    solutions_equal_equation,
    sleigh_fragment_to_dict,
    sleigh_fragment_from_dict,
)

__all__ = [
    "Sample",
    "Cluster",
    "Solution",
    "RecoveryResult",
    "BitSource",
    "recover",
    "to_msb_first",
    "SleighFragment",
    "solution_to_sleigh",
    "solution_to_dict",
    "solution_from_dict",
    "solutions_equal_equation",
    "sleigh_fragment_to_dict",
    "sleigh_fragment_from_dict",
]
