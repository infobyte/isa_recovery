"""Main recovery entry point and stage orchestration.

The solver is structured so each stage adds capability without
modifying earlier stages' fitting logic:

  Stage 1: linear (identity, sign-ext, scaling, inversion, XOR mixing,
           replication, forced-MSB, multi-piece). Single GF(2) fit.
  Stage 2: integer bias c. Adds a residual-constant detection pass.
  Stage 3: PC-relative. Adds a pre-subtraction of pc_next per sample.
  Stage 4: non-identity f library (MantissaShift_K). Adds an f-loop.
  Stage 5: selector discovery. Adds an auto-partition pass on
           unexplained samples.

Stages 1+2 are fully implemented here. Stages 3+4 hook into the same
machinery via `recover(..., stage=...)`. Stage 5 calls `recover` on
partitioned sub-clusters.
"""

from __future__ import annotations

import math
from typing import Iterable

from imm_recovery.types import (
    BitSource,
    Cluster,
    RecoveryResult,
    Sample,
    Solution,
    bit_source_bits,
    bit_source_weight,
    parity,
)
from imm_recovery.gf2 import (
    column_all_zero,
    column_entropy_bits,
    column_for_imm_bit,
    column_for_instr_bit,
    fit_row_for_target,
)
from imm_recovery.f_library import apply_f, get as get_f, known_names as known_f_names


# ---------------------------------------------------------------------------
# Public entry point


def recover(
    cluster: Cluster,
    *,
    stage: int = 4,
    max_weight: int = 2,
    holdout_ratio: float = 0.0,
    min_partial_coverage: float = 0.05,
    min_partial_samples: int = 5,
) -> RecoveryResult:
    """Recover the immediate-encoding equation for a cluster.

    `stage` controls which features are enabled (1-4). Higher = more
    powerful, but also more search space. Defaults to 4 (full
    framework minus selector discovery).
    """
    if stage < 1 or stage > 5:
        raise ValueError(f"stage must be in 1..5, got {stage}")

    if len(cluster.samples) == 0:
        return RecoveryResult(cluster=cluster)

    candidates: list[Solution] = []

    # Build trial space. Order: cheap configs first.
    f_names: list[str] = ["identity"]
    if stage >= 4:
        f_names.extend([n for n in known_f_names() if n != "identity"])

    r_flags: list[bool] = [False]
    if stage >= 3:
        r_flags.append(True)

    c_seeds: list[int] = [0]
    if stage >= 2:
        c_seeds.extend(_default_c_seeds(cluster))

    for f_name in f_names:
        for r in r_flags:
            for c_seed in c_seeds:
                sol = _try_fit(
                    cluster,
                    f_name=f_name,
                    r=r,
                    c_seed=c_seed,
                    max_weight=max_weight,
                )
                if sol is not None:
                    # Re-score to absorb any residual integer constant
                    if stage >= 2:
                        sol = _absorb_residual_constant(cluster, sol)
                    _populate_coverage(cluster, sol)
                    _score(cluster, sol)
                    candidates.append(sol)

    # Stage 5: selector discovery.
    selector_hyp: tuple[int, ...] | None = None
    probed_partials: list[Solution] = []
    if stage >= 5:
        if candidates:
            selector_hyp = _suggest_selector(cluster, candidates)
        # If no candidate reached full coverage, actively probe each variable
        # bit as a possible selector and try to recover each half.
        best_cov = max((s.coverage_ratio for s in candidates), default=0.0)
        if best_cov < 0.99:
            probe_result = _probe_selectors(
                cluster, max_weight=max_weight,
                min_partial_coverage=min_partial_coverage,
                min_partial_samples=min_partial_samples,
            )
            if probe_result is not None:
                selector_bit_lsb, sub_solutions = probe_result
                probed_partials = sub_solutions
                # Surface selector hypothesis in pipeline (MSB-first) convention
                from imm_recovery.types import to_msb_first
                selector_hyp = (to_msb_first(selector_bit_lsb, cluster.size_bits),)

    return _build_result(
        cluster, candidates, selector_hyp,
        min_partial_coverage, min_partial_samples,
        extra_partials=probed_partials,
    )


# ---------------------------------------------------------------------------
# The core fitter (Stage 1 mechanics, parameterized for later stages)


def _try_fit(
    cluster: Cluster,
    *,
    f_name: str,
    r: bool,
    c_seed: int,
    max_weight: int,
) -> Solution | None:
    """Attempt to fit a single (f, r, c_seed) configuration.

    Returns a Solution candidate (coverage not yet computed), or None if
    the fit fails outright (no consistent solution).
    """
    n = len(cluster.samples)
    size_bits = cluster.size_bits
    samples_raw = [s.raw_int for s in cluster.samples]

    # Compute target_imm per sample after subtracting PC and c_seed.
    targets: list[int] = []
    size_bytes = size_bits // 8
    for s in cluster.samples:
        t = s.decoded_imm - c_seed
        if r:
            if s.pc is None:
                return None
            t -= s.pc + size_bytes
        f = get_f(f_name)
        if f.arity != 1:
            # Multi-arity f handled by Stage 4 special path below.
            break
        if f.inverse is not None:
            inv = f.inverse(t)
            # An inverse that returns None signals "this f doesn't fit
            # this sample" (e.g. BitPosition rejects non-power-of-2
            # targets). Abort: this entire f doesn't apply to the
            # cluster, the caller will move on to the next f_name.
            if inv is None:
                return None
            t = inv
        targets.append(t & ((1 << 64) - 1))   # interpret modulo 2^64

    # Multi-arity f (e.g. MantissaShift_K): Stage 4 special handling.
    if get_f(f_name).arity != 1:
        return _try_fit_multiarity(
            cluster, f_name=f_name, r=r, c_seed=c_seed, max_weight=max_weight
        )

    # Determine search width K for output.
    K = _imm_output_width(cluster, targets)
    if K == 0:
        # All targets zero — trivial. Emit a zero solution.
        return Solution(
            f_name=f_name, E=(), k=0, c=c_seed, r=r,
        )

    # Precompute instruction-bit columns for candidate bits.
    candidate_bits = cluster.candidate_imm_bits
    instr_cols = {b: column_for_instr_bit(samples_raw, b) for b in candidate_bits}

    # Solve each output bit independently with weight-bounded search.
    E_rows: list[int] = []
    k_bits = 0
    for k_out in range(K):
        target_col = column_for_imm_bit(targets, k_out)
        result = fit_row_for_target(
            target_col, instr_cols, candidate_bits, n, max_weight=max_weight,
        )
        if result is None:
            return None
        row, kb = result
        E_rows.append(row)
        if kb:
            k_bits |= 1 << k_out

    return Solution(
        f_name=f_name,
        E=tuple(E_rows),
        k=k_bits,
        c=c_seed,
        r=r,
    )


def _try_fit_multiarity(
    cluster: Cluster,
    *,
    f_name: str,
    r: bool,
    c_seed: int,
    max_weight: int,
) -> Solution | None:
    """Fit a multi-input f (e.g. MantissaShift_K).

    Strategy for MantissaShift: enumerate small candidate regions for
    the (mantissa, shr) field positions and check if the predicted
    output matches.
    """
    f = get_f(f_name)
    if f.name.startswith("MantissaShift_"):
        return _fit_mantissa_shift(cluster, f_name=f_name, r=r, c_seed=c_seed)
    # Unknown multi-arity f — not implemented.
    return None


def _fit_mantissa_shift(
    cluster: Cluster, *, f_name: str, r: bool, c_seed: int,
) -> Solution | None:
    """Search for (mantissa_field, shr_field) positions that explain the cluster.

    MantissaShift_K(mantissa, shr) = ((0x80 | mantissa) << K) >> shr.
    mantissa: 7 bits.  shr: 3 bits.  Searches over contiguous candidate slices
    within the cluster's imm search space.

    Performance: skips outright when the candidate space is too small for
    7+3 bits, and applies an early-exit per (mantissa, shr) pair as soon
    as enough mismatches have accumulated to rule out the 50% threshold.
    """
    candidate_bits = cluster.candidate_imm_bits
    if len(candidate_bits) < 10:    # need >= 7 + 3
        return None

    n = len(cluster.samples)
    size_bytes = cluster.size_bits // 8
    f = get_f(f_name)
    min_covered = max(5, n // 2)
    max_misses = n - min_covered   # if we see this many mismatches, abort early

    # Enumerate contiguous 7-bit slices for mantissa and 3-bit slices for shr.
    mantissa_slices = _contiguous_slices(candidate_bits, width=7)
    shr_slices = _contiguous_slices(candidate_bits, width=3)

    best: Solution | None = None
    best_cov = 0
    samples = cluster.samples   # local bind for speed
    for m_start, m_end in mantissa_slices:
        for sh_start, sh_end in shr_slices:
            # Mantissa and shr must not overlap
            if not (m_end < sh_start or sh_end < m_start):
                continue
            covered = 0
            misses = 0
            aborted = False
            for s in samples:
                mant = (s.raw_int >> m_start) & 0x7F
                shr = (s.raw_int >> sh_start) & 0x7
                pred = f.compute(mant, shr) + c_seed
                if r:
                    if s.pc is None:
                        aborted = True
                        break
                    pred += s.pc + size_bytes
                if pred == s.decoded_imm:
                    covered += 1
                else:
                    misses += 1
                    if misses > max_misses:
                        aborted = True
                        break
            if aborted or covered < min_covered:
                continue
            if covered > best_cov:
                E_primary = tuple(1 << b for b in range(m_start, m_end + 1))
                E_shr = tuple(1 << b for b in range(sh_start, sh_end + 1))
                best = Solution(
                    f_name=f_name,
                    E=E_primary,
                    k=0,
                    c=c_seed,
                    r=r,
                    E_extra={"shr": E_shr},
                    coverage=covered,
                )
                best_cov = covered
                if covered == n:
                    return best   # perfect fit — no need to keep searching
    return best


def _contiguous_slices(bits: list[int], width: int) -> list[tuple[int, int]]:
    """Return (start, end) inclusive pairs for every contiguous run of `width`
    bits within `bits`. Bits are assumed sorted ascending."""
    bits_sorted = sorted(bits)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < len(bits_sorted):
        j = i
        while j + 1 < len(bits_sorted) and bits_sorted[j + 1] == bits_sorted[j] + 1:
            j += 1
        # Run is bits_sorted[i..j]. Enumerate sub-windows of width `width`.
        run_len = j - i + 1
        if run_len >= width:
            for s in range(i, j - width + 2):
                runs.append((bits_sorted[s], bits_sorted[s] + width - 1))
        i = j + 1
    return runs


# ---------------------------------------------------------------------------
# Helpers


def _imm_output_width(cluster: Cluster, targets: list[int]) -> int:
    """Determine how many output bits we need to fit.

    Takes the max bit-length across all (interpreted-as-signed) targets,
    plus one extra bit of headroom in case sign-ext is needed.
    """
    if not targets:
        return 0
    max_pos = 0
    has_negative = False
    for t in targets:
        # Treat t as signed 64-bit
        if t & (1 << 63):
            has_negative = True
            magnitude = (1 << 64) - t
            max_pos = max(max_pos, magnitude.bit_length() + 1)
        else:
            max_pos = max(max_pos, t.bit_length())
    if has_negative:
        # Need full 32 (or wider) — heuristic: use 32 bits.
        return max(32, max_pos)
    return max(max_pos, 1)


def _default_c_seeds(cluster: Cluster) -> list[int]:
    """Candidate integer biases to seed Stage-2 search.

    Includes:
      - 0
      - small integers ±1..±16 (covers G21/G23 +1/+2/+3 style biases)
      - data-driven seeds: min/max of observed decoded_imm (handles cases
        where the bias shifts the imm range up or down)
      - powers of 2 (handles G31 +4096 and signed-via-XOR-mask -2^N)
    """
    seeds = [0]
    # Small integers
    for v in range(1, 17):
        seeds.append(v)
        seeds.append(-v)
    # Data-driven: if the immediate range is shifted, min/max give the bias
    imms = [s.decoded_imm for s in cluster.samples]
    if imms:
        m = min(imms)
        M = max(imms)
        seeds.append(m)
        seeds.append(-m)
        seeds.append(M)
    # Powers of 2 (G31-style, signed-via-XOR-mask reductions)
    for N in (8, 10, 12, 14, 16, 24, 32):
        if N <= cluster.size_bits + 16:
            seeds.append(1 << N)
            seeds.append(-(1 << N))
    # Deduplicate while preserving order (cheap configs first)
    seen = set()
    result = []
    for v in seeds:
        if v not in seen:
            seen.add(v)
            result.append(v)
    return result


def _absorb_residual_constant(cluster: Cluster, sol: Solution) -> Solution:
    """If the same integer offset is needed for every sample, fold it into c."""
    size_bytes = cluster.size_bits // 8
    residuals = []
    for s in cluster.samples:
        # Predict without c
        pred = _reconstruct_without_c(sol, s, cluster.size_bits)
        target = s.decoded_imm
        if sol.r and s.pc is not None:
            target -= s.pc + size_bytes
        residuals.append(target - pred)
    if not residuals:
        return sol
    # If all residuals identical, absorb into c.
    if len(set(residuals)) == 1:
        sol.c = sol.c + residuals[0]
        # Subtract the original c_seed since reconstruct_without_c skipped it.
        # Wait: _reconstruct_without_c already skipped c. So new c = residuals[0]
        # + old c. But old c was c_seed which already affected the fit. Re-derive:
        sol.c = residuals[0]
    return sol


def _reconstruct_without_c(sol: Solution, sample: Sample, size_bits: int) -> int:
    """Reconstruct imm using sol but with c set to 0 and r contribution removed."""
    value = 0
    for k_idx, row in enumerate(sol.E):
        bit = parity(row & sample.raw_int) ^ ((sol.k >> k_idx) & 1)
        value |= bit << k_idx
    if sol.f_name == "identity":
        out = value
    else:
        out = apply_f(sol.f_name, value, sample, sol.E_extra, size_bits)
    return out


def _populate_coverage(cluster: Cluster, sol: Solution) -> None:
    """Compute which samples this solution explains exactly."""
    size_bits = cluster.size_bits
    covered = set()
    residuals: dict[int, int] = {}
    for idx, s in enumerate(cluster.samples):
        try:
            pred = sol.reconstruct(s, size_bits)
        except Exception:
            residuals[idx] = -1
            continue
        if pred == s.decoded_imm:
            covered.add(idx)
        else:
            residuals[idx] = s.decoded_imm - pred
    sol.covered = frozenset(covered)
    sol.coverage = len(covered)
    sol.coverage_ratio = len(covered) / max(1, len(cluster.samples))
    sol.residuals = residuals


def _score(cluster: Cluster, sol: Solution) -> None:
    """Compute description_length, confidence, composite_score."""
    # Description length: sum over rows of (1 + log2(W) * weight)
    W = cluster.size_bits
    dl = 0
    for row in sol.E:
        w = bit_source_weight(row)
        if w == 0:
            dl += 1
        else:
            dl += 1 + w * max(1, int(math.ceil(math.log2(max(2, W)))))
    dl += bin(sol.k).count("1") * 2     # each forced k bit costs 2
    dl += int(math.ceil(math.log2(max(2, abs(sol.c) + 2)))) if sol.c else 0
    dl += 2 if sol.r else 0
    sol.description_length = dl

    # Confidence: 1 - (chance of fitting `coverage` samples randomly)
    # P(random affine map fits one sample) ~ 2^-K. P(fits cov samples) ~ 2^(-cov*K).
    K = len(sol.E)
    if sol.coverage > 0 and K > 0:
        sol.confidence = 1.0 - 2 ** (-sol.coverage * max(1, K) / 4.0)
    else:
        sol.confidence = 0.0

    # Composite score: coverage dominates, parsimony as tiebreaker.
    sol.composite_score = (
        sol.coverage_ratio
        - 0.001 * sol.description_length
        - 0.01 * (0 if sol.f_name == "identity" else 1)
    )


def _build_result(
    cluster: Cluster,
    candidates: list[Solution],
    selector_hyp: tuple[int, ...] | None,
    min_partial_coverage: float,
    min_partial_samples: int,
    extra_partials: list[Solution] | None = None,
) -> RecoveryResult:
    extra_partials = extra_partials or []
    if not candidates:
        # Pure selector-probed result: no full-coverage primary, but probed
        # partials may exist for each variant.
        unexplained = set(range(len(cluster.samples)))
        for p in extra_partials:
            unexplained -= p.covered
        return RecoveryResult(
            cluster=cluster,
            primary=None,
            partials=list(extra_partials),
            unexplained_samples=sorted(unexplained),
            selector_hypothesis=selector_hyp,
        )

    # Sort by composite score descending; break ties by coverage then by -dl
    candidates.sort(key=lambda s: (s.composite_score, s.coverage, -s.description_length), reverse=True)
    primary = candidates[0]

    # Partials: anything that covers a meaningful subset of samples,
    # but isn't semantically equivalent to the primary or another partial.
    # Semantic dedup: two solutions covering the *same exact* sample set
    # are functionally equivalent (both predict decoded_imm correctly on
    # those samples). Keep only the lowest-DL representative.
    n = len(cluster.samples)
    threshold = max(min_partial_samples, int(min_partial_coverage * n))
    seen_coverage_sets: set[frozenset[int]] = {primary.covered}
    partials: list[Solution] = []
    for sol in candidates[1:]:
        if sol.coverage < threshold:
            continue
        if sol.covered in seen_coverage_sets:
            continue
        seen_coverage_sets.add(sol.covered)
        partials.append(sol)

    # Append selector-probed partials (deduplicated against existing coverage sets)
    for sol in extra_partials:
        if sol.covered in seen_coverage_sets:
            continue
        seen_coverage_sets.add(sol.covered)
        partials.append(sol)

    # Unexplained: samples not covered by primary
    unexplained = sorted(set(range(n)) - primary.covered)

    return RecoveryResult(
        cluster=cluster,
        primary=primary,
        partials=partials,
        unexplained_samples=unexplained,
        selector_hypothesis=selector_hyp,
        diagnostics={
            "n_candidates_considered": len(candidates),
        },
    )


def _solution_signature(sol: Solution) -> tuple:
    """Stable identity key for de-duplication."""
    return (
        sol.f_name,
        sol.E,
        sol.k,
        sol.c,
        sol.r,
        tuple(sorted(sol.E_extra.items())),
    )


# ---------------------------------------------------------------------------
# Stage 5: selector discovery


def _suggest_selector(
    cluster: Cluster, candidates: list[Solution]
) -> tuple[int, ...] | None:
    """Look for a small instruction field that partitions samples between two
    high-coverage partial solutions. Returns the bit indices of the suggested
    selector field, or None.

    Operates only on partial solutions already in `candidates` (i.e. when the
    earlier-stage fits produced disjoint partial-coverage candidates). For the
    case where no candidate exists at all, see `_probe_selectors`.
    """
    n = len(cluster.samples)
    sorted_c = sorted(candidates, key=lambda s: s.coverage, reverse=True)
    for i in range(len(sorted_c)):
        for j in range(i + 1, len(sorted_c)):
            a, b = sorted_c[i], sorted_c[j]
            if a.covered & b.covered:
                continue
            if len(a.covered) + len(b.covered) < 0.8 * n:
                continue
            for bit_idx in cluster.candidate_imm_bits:
                a_vals = {(cluster.samples[s].raw_int >> bit_idx) & 1 for s in a.covered}
                b_vals = {(cluster.samples[s].raw_int >> bit_idx) & 1 for s in b.covered}
                if len(a_vals) == 1 and len(b_vals) == 1 and a_vals != b_vals:
                    from imm_recovery.types import to_msb_first
                    return (to_msb_first(bit_idx, cluster.size_bits),)
    return None


def _probe_selectors(
    cluster: Cluster,
    *,
    max_weight: int,
    min_partial_coverage: float,
    min_partial_samples: int,
) -> tuple[int, list[Solution]] | None:
    """Actively probe each variable bit as a candidate selector.

    Called when no full-coverage solution exists at stages 1-4. For each
    variable bit (excluding register fields), splits samples by that bit's
    value and tries to recover each half independently. If both halves
    recover with high coverage, returns (selector_bit_lsb_first, [sol0, sol1]).

    Recursion is capped at Stage 4 to avoid runaway depth — a selector
    sub-cluster doesn't probe its own selectors.
    """
    from imm_recovery.types import Sample

    n = len(cluster.samples)
    min_half = max(min_partial_samples, int(0.1 * n))   # each half needs ≥ 10%

    for bit_idx in cluster.candidate_imm_bits:
        samples_0: list[Sample] = []
        samples_1: list[Sample] = []
        for s in cluster.samples:
            if (s.raw_int >> bit_idx) & 1:
                samples_1.append(s)
            else:
                samples_0.append(s)
        if len(samples_0) < min_half or len(samples_1) < min_half:
            continue

        # Build sub-clusters: pin this bit into fixed_mask/value
        new_fixed_mask = cluster.fixed_mask | (1 << bit_idx)
        sub_0 = Cluster(
            size_bits=cluster.size_bits,
            fixed_mask=new_fixed_mask,
            fixed_value=cluster.fixed_value,             # bit_idx pinned to 0
            reg_field_masks=cluster.reg_field_masks,
            samples=tuple(samples_0),
            mnemonic_hint=cluster.mnemonic_hint,
        )
        sub_1 = Cluster(
            size_bits=cluster.size_bits,
            fixed_mask=new_fixed_mask,
            fixed_value=cluster.fixed_value | (1 << bit_idx),
            reg_field_masks=cluster.reg_field_masks,
            samples=tuple(samples_1),
            mnemonic_hint=cluster.mnemonic_hint,
        )

        r0 = recover(sub_0, stage=4,
                     max_weight=max_weight,
                     min_partial_coverage=min_partial_coverage,
                     min_partial_samples=min_partial_samples)
        if r0.primary is None or r0.primary.coverage_ratio < 0.95:
            continue
        r1 = recover(sub_1, stage=4,
                     max_weight=max_weight,
                     min_partial_coverage=min_partial_coverage,
                     min_partial_samples=min_partial_samples)
        if r1.primary is None or r1.primary.coverage_ratio < 0.95:
            continue

        # Both halves recovered. Lift their coverage sets back to parent-cluster
        # sample indices so the resulting Solutions are inspectable in the
        # parent's context.
        sub_0_indices = [i for i, s in enumerate(cluster.samples)
                         if (s.raw_int >> bit_idx) & 1 == 0]
        sub_1_indices = [i for i, s in enumerate(cluster.samples)
                         if (s.raw_int >> bit_idx) & 1 == 1]
        for sol, indices in ((r0.primary, sub_0_indices), (r1.primary, sub_1_indices)):
            mapped = frozenset(indices[i] for i in sol.covered)
            sol.covered = mapped
            sol.coverage = len(mapped)
            sol.coverage_ratio = len(mapped) / max(1, len(cluster.samples))
        return bit_idx, [r0.primary, r1.primary]
    return None
