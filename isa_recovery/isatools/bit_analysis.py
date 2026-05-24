"""Bit-level analysis, field correlation, and encoding validation."""

from isatools.exceptions import InsufficientDataError


def _validate_encodings(encodings: list[str]) -> None:
    """Common validation for encoding lists."""
    if not encodings:
        raise ValueError("Encodings list is empty")
    lengths = {len(e) for e in encodings}
    if len(lengths) > 1:
        raise ValueError(f"Mixed encoding lengths: {lengths}")



def identify_fixed_bits(encodings: list[str]) -> str:
    """Opcode mask: '0'=fixed 0, '1'=fixed 1, 'x'=varies.

    Strict semantics: a position is fixed iff ALL encodings agree at that
    position. A single disagreeing sample forces the position to 'x'. The
    mask is a lossless summary of observed variability — downstream phases
    can trust it as ground truth.

    Statistical reasoning about "mostly fixed" bits belongs to later phases
    (e.g. bit_interpreter) that have access to the raw per-sample bits and
    can compute their own distributions.
    """
    _validate_encodings(encodings)
    width = len(encodings[0])
    mask = []

    for bit_pos in range(width):
        first = encodings[0][bit_pos]
        if all(enc[bit_pos] == first for enc in encodings):
            mask.append(first)
        else:
            mask.append("x")

    return "".join(mask)


def extract_bit_range(
    encodings: list[str],
    high_bit: int,
    low_bit: int,
) -> list[int]:
    """Integer values for a bit range across all encodings.

    Bit numbering: MSB is bit 0 in the string (leftmost).
    high_bit and low_bit are inclusive, with high_bit >= low_bit.
    """
    _validate_encodings(encodings)
    result = []
    for enc in encodings:
        bits = enc[low_bit:high_bit + 1]
        result.append(int(bits, 2))
    return result



def field_correlator(
    encodings: list[str],
    operand_values: list[dict[str, str]],
    register_hypotheses: dict[str, int] | None = None,
) -> list[dict]:
    """Correlate bit ranges with text operand values.

    Converts registers via hypotheses, numbers via parsing.
    Scans all contiguous ranges, returns those with high correlation.

    Returns: [{"operand", "bit_range", "correlation", "exact_match",
               "mapping_type", "value_mapping"}]
    Raises: ValueError, InsufficientDataError (< 2 samples)
    """
    _validate_encodings(encodings)
    if len(encodings) < 2:
        raise InsufficientDataError(
            f"Need at least 2 samples for correlation, got {len(encodings)}"
        )
    if len(encodings) != len(operand_values):
        raise ValueError("Encodings and operand_values must have same length")

    width = len(encodings[0])
    reg_hyp = register_hypotheses or {}

    # Get all operand names from the first entry
    operand_names = set()
    for ov in operand_values:
        operand_names.update(ov.keys())

    results = []

    for operand in operand_names:
        # Convert operand values to integers
        int_values = []
        valid = True
        for ov in operand_values:
            val_str = ov.get(operand, "")
            if val_str in reg_hyp:
                int_values.append(reg_hyp[val_str])
            elif val_str.startswith("0x"):
                try:
                    int_values.append(int(val_str, 16))
                except ValueError:
                    valid = False
                    break
            elif val_str.isdigit():
                int_values.append(int(val_str))
            else:
                try:
                    int_values.append(int(val_str))
                except ValueError:
                    valid = False
                    break
        if not valid:
            continue

        # Skip operands where all values are identical — no variation means
        # any constant bit position would "match", producing spurious results.
        if len(set(int_values)) < 2:
            continue

        # Scan all contiguous bit ranges (width 1..width)
        best = None
        for field_width in range(1, width + 1):
            for start in range(width - field_width + 1):
                end = start + field_width - 1  # inclusive
                bit_values = extract_bit_range(encodings, end, start)

                # Check exact match rate (with two's complement for negatives)
                matches = 0
                for bv, iv in zip(bit_values, int_values):
                    if bv == iv:
                        matches += 1
                    elif iv < 0:
                        tc = (1 << field_width) + iv
                        if 0 <= tc and bv == tc:
                            matches += 1
                match_rate = matches / len(encodings)

                if match_rate >= 0.9:
                    # Build value mapping
                    value_mapping = {}
                    for bv, ov in zip(bit_values, operand_values):
                        val_str = ov.get(operand, "")
                        if val_str and bv not in value_mapping:
                            value_mapping[bv] = val_str

                    if best is None or match_rate > best["correlation"] or \
                       (match_rate == best["correlation"] and field_width < best["_width"]):
                        mapping_type = "register" if any(v in reg_hyp for v in value_mapping.values()) else "immediate"
                        best = {
                            "operand": operand,
                            "bit_range": (end, start),
                            "correlation": match_rate,
                            "exact_match": match_rate == 1.0,
                            "mapping_type": mapping_type,
                            "value_mapping": value_mapping,
                            "_width": field_width,
                        }

        if best is not None:
            del best["_width"]
            results.append(best)

    results.sort(key=lambda r: r["correlation"], reverse=True)
    return results


def detect_split_fields(
    encodings: list[str],
    operand_values: list[int],
    max_parts: int = 3,
) -> list[dict] | None:
    """Detect non-contiguous fields encoding a single operand.

    Tries combinations of 2..max_parts contiguous sub-ranges that,
    when concatenated, match the operand values.

    Returns part list or None if no split field found.
    """
    _validate_encodings(encodings)
    if len(encodings) < 5:
        raise InsufficientDataError(f"Need at least 5 samples, got {len(encodings)}")

    width = len(encodings[0])

    # Try 2-part split fields
    for hi_width in range(1, width):
        for hi_start in range(width - hi_width + 1):
            hi_end = hi_start + hi_width - 1
            for lo_width in range(1, width - hi_width + 1):
                for lo_start in range(hi_end + 1, width - lo_width + 1):
                    lo_end = lo_start + lo_width - 1

                    # Concatenate: hi bits are more significant
                    combined = []
                    for enc in encodings:
                        hi_bits = enc[hi_start:hi_end + 1]
                        lo_bits = enc[lo_start:lo_end + 1]
                        combined.append(int(hi_bits + lo_bits, 2))

                    matches = sum(1 for c, v in zip(combined, operand_values) if c == v)
                    if matches == len(encodings):
                        return [
                            {"bit_range": (hi_end, hi_start), "width": hi_width, "position": "high"},
                            {"bit_range": (lo_end, lo_start), "width": lo_width, "position": "low"},
                        ]

    return None


