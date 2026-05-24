"""Immediate-field encoding decoder — pre-SLEIGH pass.

Reframes `InstructionEntry.branch_info` so that the *encoding* facts
(`relative_to`, `scale`, `signed`) are derived deterministically from the
field's `encoding_type` tag, not from whatever the LLM happened to type.

Why this pass exists
--------------------
The bit interpreter empirically classifies each numeric field by trying three
transforms (direct, pc_relative_start, pc_relative_next) at every shift and
signedness, picking the one that matches ≥0.9 of the cluster's samples. The
winning combination is encoded into `FieldMapping.encoding_type`:

    direct                                        — value = bits, no shift
    twos_complement                               — value = signed(bits)
    shift_right_N                                 — value = bits << N
    pc_relative_next[_shift_N][_twos_complement]  — value = inst_next + bits<<N
    pc_relative_start[_shift_N][_twos_complement] — value = inst_start + bits<<N

Therefore `encoding_type` is a *stronger* statement than the LLM's eventual
`branch_info.relative_to` choice: by construction it implies the BI tested all
three bases and the winner won. If a field is tagged `shift_right_2`, then
`pc_relative_*` already failed empirically — it is NOT a valid choice for that
field's `relative_to`.

When the LLM-set `branch_info.relative_to` contradicts the tag, override with
the deterministic decoding. The LLM's only meaningful contribution to
`branch_info` is the binary "is this field a branch destination?" — encoded
as `branch_info != None`. Once we know it is, the encoding facts come from
the BI tag, not the LLM.

The pass is idempotent and token-free. Runs alongside `apply_role_inference`
and `apply_bank_partition` before SLEIGH generation.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


# ── Pure decoder ──────────────────────────────────────────────────────────────

# (relative_to, scale, signed) for each tag. relative_to == "absolute" means
# the field's bits decode directly to the target with no PC base added.
_TAG_LOOKUP_DIRECT = {
    "direct":           ("absolute", 1, False),
    "twos_complement":  ("absolute", 1, True),
}

_PC_REL_BASE = {
    "pc_relative_start": "inst_start",
    "pc_relative_next":  "inst_next",
}


def decode_encoding_type(encoding_type: str | None) -> dict | None:
    """Map a `FieldMapping.encoding_type` tag to (relative_to, scale, signed).

    Returns ``{"relative_to": ..., "scale": ..., "signed": ...}`` or ``None``
    if the tag isn't recognised. The mapping is exhaustive over the set of
    tags that `bit_interpreter._compose_mode` can actually emit.

    A trailing ``_xor_inv32`` suffix is recognised on any base tag and
    adds ``xor_mask: 0xFFFFFFFF`` to the result — meaning the
    disassembly value is the bitwise complement of the field's
    decoded integer. The base tag below the suffix is decoded
    normally (it controls the inner field's bits → integer step).

    Examples
    --------
    >>> decode_encoding_type("direct")
    {'relative_to': 'absolute', 'scale': 1, 'signed': False}
    >>> decode_encoding_type("shift_right_2")
    {'relative_to': 'absolute', 'scale': 4, 'signed': False}
    >>> decode_encoding_type("pc_relative_next_shift_2_twos_complement")
    {'relative_to': 'inst_next', 'scale': 4, 'signed': True}
    >>> decode_encoding_type("direct_xor_inv32")
    {'relative_to': 'absolute', 'scale': 1, 'signed': False, 'xor_mask': 4294967295}
    """
    if not encoding_type:
        return None

    et = encoding_type.strip()

    # `<base>_xor_inv32` — the Family B XOR-complement-32 transform.
    # Strip the suffix, decode the base, and tag the result.
    if et.endswith("_xor_inv32"):
        inner = decode_encoding_type(et[: -len("_xor_inv32")])
        if inner is None:
            return None
        inner["xor_mask"] = 0xFFFFFFFF
        return inner

    # `<base>_biased_<K>` — the Family A biased / +K transform.
    # Strip the suffix and add the constant offset to the decoding.
    m = re.fullmatch(r"(.+)_biased_(\d+)", et)
    if m:
        inner_tag, k_str = m.groups()
        inner = decode_encoding_type(inner_tag)
        if inner is None:
            return None
        inner["bias"] = int(k_str)
        return inner

    # `<base>_byte_replicate_4` — Family C byte-splat: value = byte * 0x01010101.
    if et.endswith("_byte_replicate_4"):
        inner = decode_encoding_type(et[: -len("_byte_replicate_4")])
        if inner is None:
            return None
        inner["replicate"] = ("byte", 4)
        return inner

    # `<base>_halfword_replicate_2` — Family C: value = (b<<24) | (b<<8).
    # Lanes 3 and 1 carry the byte; lanes 2 and 0 are zero.
    if et.endswith("_halfword_replicate_2"):
        inner = decode_encoding_type(et[: -len("_halfword_replicate_2")])
        if inner is None:
            return None
        inner["replicate"] = ("halfword", 2)
        return inner

    # `<base>_mantissa_shift_<K>` — Family D ARM-modified-immediate
    # pattern: value = ((0x80 | mantissa_bits) << K) >> shift_bits.
    # The mantissa field's bits sit at the primary range; the shift
    # field's bits are recorded separately on FieldMapping.composite_fields.
    m = re.fullmatch(r"(.+)_mantissa_shift_(\d+)", et)
    if m:
        inner_tag, k_str = m.groups()
        inner = decode_encoding_type(inner_tag)
        if inner is None:
            return None
        inner["mantissa_shift_k"] = int(k_str)
        return inner

    # Plain forms — no PC base.
    if et in _TAG_LOOKUP_DIRECT:
        rel, scale, signed = _TAG_LOOKUP_DIRECT[et]
        return {"relative_to": rel, "scale": scale, "signed": signed}

    # `shift_right_N` (no `pc_relative_` prefix). Per `_compose_mode`'s
    # docstring: the sign bit info is dropped at this stage, so signed=False.
    m = re.fullmatch(r"shift_right_(\d+)", et)
    if m:
        n = int(m.group(1))
        return {"relative_to": "absolute", "scale": 1 << n, "signed": False}

    # `pc_relative_(start|next)[_shift_N][_twos_complement]`.
    m = re.fullmatch(
        r"(pc_relative_(?:start|next))(?:_shift_(\d+))?(_twos_complement)?",
        et,
    )
    if m:
        prefix, shift_str, tc = m.groups()
        scale = 1 if shift_str is None else (1 << int(shift_str))
        return {
            "relative_to": _PC_REL_BASE[prefix],
            "scale": scale,
            "signed": tc is not None,
        }

    # Unknown tag — caller should treat as "no deterministic decoding".
    return None


# ── KB pass ──────────────────────────────────────────────────────────────────


def apply_imm_decoding(kb: dict[str, Any]) -> dict[str, Any]:
    """Override `branch_info` encoding facts with deterministic decoding.

    For every InstructionEntry that has a non-None `branch_info`:
      1. Find the field named in `branch_info["field"]`.
      2. Compute the deterministic decoding from `field.encoding_type`.
      3. If they disagree, overwrite `branch_info["relative_to"]`, `["scale"]`,
         `["signed"]` with the deterministic values. Preserve `field` and
         `isa_switch_bit`.
      4. If `branch_info["field"]` doesn't match any actual field, leave
         the entry alone (logged as a warning).
      5. If the field has no `encoding_type` (or an unrecognised one), leave
         the entry alone (the LLM's value is the best we have).

    Mutates and returns ``kb`` in place. Records corrections in
    ``kb["imm_decoding_corrections"]`` for diagnostic visibility.

    Idempotent: re-running on already-corrected entries is a no-op (the
    deterministic decoding agrees with the persisted values).
    """
    instructions = kb.get("instructions", [])
    corrections: list[dict[str, Any]] = []
    for instr in instructions:
        bi = getattr(instr, "branch_info", None)
        if not bi:
            continue
        field_name = bi.get("field")
        if not field_name:
            continue

        field = next(
            (f for f in instr.fields if f.name == field_name),
            None,
        )
        if field is None:
            logger.warning(
                "branch_info.field=%r not found in %s — leaving as-is",
                field_name, getattr(instr, "id", "?"),
            )
            continue

        decoded = decode_encoding_type(getattr(field, "encoding_type", None))
        if decoded is None:
            # Tag missing or unrecognised — nothing to override with.
            continue

        old = {
            "relative_to": bi.get("relative_to"),
            "scale": bi.get("scale"),
            "signed": bi.get("signed"),
        }
        if old == decoded:
            continue  # idempotent path

        instr_id = getattr(instr, "id", "?")
        mnemonic = getattr(instr, "mnemonic", None) or "?"
        corrections.append({
            "instruction_id": instr_id,
            "mnemonic": mnemonic,
            "field": field_name,
            "encoding_type": field.encoding_type,
            "old": old,
            "new": decoded,
        })
        bi["relative_to"] = decoded["relative_to"]
        bi["scale"] = decoded["scale"]
        bi["signed"] = decoded["signed"]
        logger.info(
            "imm_decoding: %s (%s) field=%s tag=%s — overrode "
            "relative_to %r→%r scale %r→%r signed %r→%r",
            instr_id, mnemonic, field_name, field.encoding_type,
            old["relative_to"], decoded["relative_to"],
            old["scale"], decoded["scale"],
            old["signed"], decoded["signed"],
        )

    kb["imm_decoding_corrections"] = corrections
    return kb
