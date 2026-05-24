"""Post-processor function library.

Each entry maps a string name to a callable plus metadata. Solutions
identify their f by name (Q2 choice). New ISAs add entries here.

For Stage 1 we ship "identity" only. Stage 4 adds MantissaShift_K.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from imm_recovery.types import BitSource, Sample, parity


@dataclass(frozen=True)
class FFunction:
    name: str
    arity: int                  # number of E inputs the f consumes (primary + extras)
    extra_input_names: tuple[str, ...]   # names of extra inputs (beyond the primary)
    priority: int               # lower = tried first in the search loop
    compute: Callable[..., int]
    # `inverse` is optional: given (output_value, extra_input_values), returns the
    # primary input value that would have produced `output_value`. None if no
    # closed-form inverse exists.
    inverse: Callable[..., int] | None = None


_REGISTRY: dict[str, FFunction] = {}


def register(fn: FFunction) -> None:
    _REGISTRY[fn.name] = fn


def get(name: str) -> FFunction:
    return _REGISTRY[name]


def known_names() -> list[str]:
    return sorted(_REGISTRY.keys(), key=lambda n: (_REGISTRY[n].priority, n))


# ---------------------------------------------------------------------------
# identity


def _identity_compute(v: int) -> int:
    return v


def _identity_inverse(out: int) -> int:
    return out


register(FFunction(
    name="identity",
    arity=1,
    extra_input_names=(),
    priority=0,
    compute=_identity_compute,
    inverse=_identity_inverse,
))


# ---------------------------------------------------------------------------
# MantissaShift_K (pi32v2 packedimm12 D/E/F)
#
#   value = ((0x80 | mantissa) << K) >> shift
#
# K is fixed per variant (8, 16, 24). `mantissa` is the primary E
# input; `shift` is an extra E input named "shr".


def _make_mantissa_shift(K: int) -> FFunction:
    def compute(mantissa: int, shr: int) -> int:
        return ((0x80 | (mantissa & 0x7F)) << K) >> (shr & 0x7)

    # No simple closed-form inverse (shift varies per sample), so leave None.
    return FFunction(
        name=f"MantissaShift_{K}",
        arity=2,
        extra_input_names=("shr",),
        priority=10,        # tried after identity
        compute=compute,
        inverse=None,
    )


for _K in (8, 16, 24):
    register(_make_mantissa_shift(_K))


# ---------------------------------------------------------------------------
# BitPosition  (pi32v2 `tbnz`/`tbeq` test-bit-and-branch)
#
#   value = 1 << packed
#
# `packed` is a small integer (the bit index, typically 5 bits to cover
# 0-31). The disassembler displays the resulting power-of-2 mask, so
# samples have decoded_imm in {1, 2, 4, 8, ..., 2^N}. The encoded bits
# store the index, not the value.


def _bit_position_compute(packed: int) -> int:
    # Cap shift at 31 to avoid undefined behavior on absurd inputs;
    # the solver gates by `inverse` so this is defensive.
    return 1 << (packed & 0x3F) if packed >= 0 else 0


def _bit_position_inverse(out: int) -> int | None:
    # Reject anything that isn't a power of 2 — the fit doesn't apply.
    # Also reject 0 (1<<x is never 0 for non-negative x).
    if out <= 0 or (out & (out - 1)) != 0:
        return None
    return out.bit_length() - 1


register(FFunction(
    name="BitPosition",
    arity=1,
    extra_input_names=(),
    # Priority higher than MantissaShift so it's tried first when the
    # solver iterates f_names — BitPosition fits a much narrower set of
    # samples (powers of 2), so detection is cheap and unambiguous.
    priority=5,
    compute=_bit_position_compute,
    inverse=_bit_position_inverse,
))


# ---------------------------------------------------------------------------
# Application helpers


def apply_f(
    name: str,
    primary_value: int,
    sample: Sample,
    E_extra: dict[str, tuple[BitSource, ...]],
    size_bits: int,
) -> int:
    """Compute f(primary_value, extra1, extra2, ...) for one sample."""
    fn = _REGISTRY[name]
    if fn.arity == 1:
        return fn.compute(primary_value)
    # Multi-arg f: extract each extra input from the sample.
    extras = []
    for ename in fn.extra_input_names:
        rows = E_extra.get(ename, ())
        v = 0
        for k_idx, row in enumerate(rows):
            v |= parity(row & sample.raw_int) << k_idx
        extras.append(v)
    return fn.compute(primary_value, *extras)


def f_arity(name: str) -> int:
    return _REGISTRY[name].arity
