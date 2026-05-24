# Multi-Variant Set-Cover Recovery — Future Work

A successor design for `imm_recovery` that generalizes the current
single-variant recovery to handle multi-encoding clusters natively.
Companion to `framework.md` (sibling document).

## Motivation

The current PoC fits a single equation tuple `(E, k, c, r, f)` per
cluster and demands ≥99% coverage. When a cluster hosts multiple
encoding variants (e.g., pi32v2 `packedimm12` with 4 selector values),
the single-tuple fit fails and we fall back to Stage-5 selector
probing — which only handles 2-variant cases with a single selector bit.

On the pi32v2 corpus, 2 of 39 clusters (the `and` family and a memory
`&=` cluster) have ≥ 3 sub-variants distinguished by multi-bit
selectors. The PoC returns `<no solution>` for these even though each
sub-variant is individually trivial to recover. The pipeline itself
only achieved `match_rate = 0.8` on these clusters — even the LLM-aided
pipeline couldn't fit them with a single rule.

The fundamental issue: **a single tuple isn't the right shape** for
these clusters. They're inherently multi-variant.

## The frame shift

**Current frame.** A recovery is a tuple `(E, k, c, r, f)` plus a
boolean: full coverage / not full coverage. Selector probing is a
fallback that fires only on failure.

**Proposed frame.** A recovery is a *set* of tuples `{S₁, ..., Sₙ}`
plus a selector predicate. The selector is **inferred from coverage
sets**, not searched for upfront. The degenerate case `n=1`,
selector=`true` reduces to the current frame, so this is a strict
generalization.

In this frame, "selector discovery" and "partial fitting" become the
same problem: find the smallest set of disjoint-coverage solutions whose
union explains the corpus.

## Algorithm shape

```
recover_multi(cluster):
    # 1. Generate candidate solutions (each with its covered sample set)
    candidates = []
    candidates += standard_search(cluster)         # current (f,r,c) sweep
    candidates += per_bit_split_search(cluster)    # split by each bit, fit halves
    candidates += per_bit_pair_split_search(cluster)  # split by bit pairs, fit quarters
    # Other generators are pluggable

    # 2. Greedy set cover over disjoint coverage sets
    variants = greedy_set_cover(candidates, all_samples)

    # 3. Infer the selector from how variants partition samples
    selector_field = infer_selector(variants, cluster)

    return MultiVariantResult(
        variants=variants,
        selector_field=selector_field,
        coverage=sum(v.coverage for v in variants),
        residual=samples - covered_by_any_variant,
    )
```

## Candidate generation strategies

Each generator returns a list of `(Solution, covered_set)` pairs.
Cheap generators run unconditionally; expensive ones only when cheap
ones leave coverage on the table.

| Generator | Output volume | Cost | Best for |
| --------- | ------------- | ---- | -------- |
| Standard `(f, r, c)` sweep | ~80 candidates, mostly full-coverage attempts | already paid in current solver | baseline |
| Per-bit split | `2W` candidates, each ~50% coverage | `W × Stage-4` | 2-variant clusters |
| Per-bit-pair split | `4·W²/2` candidates, each ~25% coverage | `W² × Stage-4` | 4-variant (pi32v2 `packedimm12`) |
| Seed-and-grow | One per sample seed; each defines maximal cover | `O(N · fit_cost)` | unknown variant count, expensive |
| Residual refit | Find one variant, remove its samples, refit | `O(K · fit_cost)` for K variants | iterative discovery |
| Random subset fitting | Many random ~50% subsets | `O(R · fit_cost)` per R subsets | low-confidence safety net |

Per-bit-split is what current Stage 5 does on-demand; lifting it to an
always-on candidate generator changes the algorithm from "fall back to
probing" to "probing contributes candidates from the start."

## Set cover

The optimization problem in `greedy_set_cover`:

> Given a universe `U` (the samples) and a family `F` of subsets, find
> the smallest sub-family `F' ⊆ F` such that `∪ F' = U`.

This is NP-hard in general. The **greedy approximation** (pick the
set covering the most yet-uncovered elements; repeat) is within
`ln(|U|)` of optimal and is the best polynomial algorithm known.

For our typical scale (≤ ~200 candidate solutions, ≤ ~10000 samples,
expected variant count ≤ 5), even exhaustive enumeration of small
variant sets is feasible. The hard part is *producing good candidates*,
not the set-cover step itself.

Suggested termination: stop adding variants when the marginal coverage
gain drops below a threshold (e.g., next variant adds < 5% of total
samples) **or** the total description length stops decreasing.

## Selector inference

Given variant coverage sets `{C₁, ..., Cₙ}`, find the smallest set of
instruction bits whose values jointly classify each sample into its
correct variant.

```
def infer_selector(variants, cluster):
    # Build per-variant label: sample s -> variant index i if s ∈ C_i
    labels = {s_idx: variant_idx for variant_idx, V in enumerate(variants)
              for s_idx in V.covered}

    # Find the smallest bit set B such that for each variant,
    # the projection of B's values onto V.covered is unique to that variant.

    # Strategy 1: greedy bit selection (information-gain based)
    selected = []
    while not classifies_correctly(selected, labels):
        next_bit = argmax_b information_gain(b | selected, labels)
        selected.append(next_bit)
        if len(selected) > MAX_SELECTOR_WIDTH: return None
    return selected
```

For a 1-bit selector this is trivial. For multi-bit selectors it's a
classification feature-selection problem with known good heuristics
(information gain, decision trees, mutual information).

The selector inference cost is bounded by `W × max_selector_width`
information-gain computations, each O(S). Cheap compared to candidate
generation.

## Why this is strictly better

**1. No single-variant assumption.** The solver doesn't keep trying to
find one equation. It accepts that some mnemonics are designed
multi-variant and reports the structure directly.

**2. Selector is a consequence, not a search target.** Currently:
"probe each bit and see if it splits cleanly." Proposed: cluster
samples by which equation fits them, then derive the selector from
cluster assignments. Handles arbitrary arity (1-bit, 2-bit, 3-bit) and
even discontinuous selector fields with no per-case code.

**3. `match_rate` becomes primary, not a quality metric.** In the
current frame, `coverage_ratio = 1.0` is the gold standard. In the
multi-variant frame, the question becomes whether `sum(v.coverage) ==
n_samples` — *is the variant set complete?* — and each variant
contributes its own match rate.

**4. Concrete output for hard clusters.** For pi32v2 `c_4b_106`
(`and` instruction), where the current PoC returns `<no solution>`,
the multi-variant frame produces:

```
variant 1: imm = i[16..27]                covers 446 samples (40%)
variant 2: imm = !i[16..27], sign-ext     covers 280 samples (25%)
variant 3: imm = i[16..27] << 12           covers 200 samples (18%)
variant 4: <other patterns>                covers 190 samples (17%)

Selector: MSB-first bits [4, 5]
  bit[4]=0, bit[5]=0 → variant 1
  bit[4]=1, bit[5]=0 → variant 2
  bit[4]=0, bit[5]=1 → variant 3
  bit[4]=1, bit[5]=1 → variant 4

Full coverage: yes (1116/1116)
```

That's directly useful for downstream tooling (SLEIGH gen, decoder
synthesis, audit) — even if no single equation explains everything,
the *structure* of the encoding is revealed.

## Honest tradeoffs

**Confidence becomes harder to reason about.** Currently `cov=1.0` is
the gold standard. In multi-variant land we need a *combined* metric:
are the variants disjoint? Do they jointly cover? Is the selector a
small field? A single 100%-coverage variant is still preferable to 4
variants of 25% each — the comparison needs careful MDL-style scoring.

**False positives in candidate generation.** A random 30% subset can
sometimes admit a spurious clean fit. The current approach is robust
because it demands universal coverage; the multi-variant approach
must filter coincidental partial fits aggressively. **Cross-validation
per variant** (hold out 10% of each variant's claimed samples and
check the fit holds) becomes mandatory rather than optional.

**Selector inference is its own problem.** For 1-bit selectors
trivial. For multi-bit selectors needs either greedy feature selection
(information gain) or full enumeration. Same combinatorial costs as
multi-bit selector probing — but the search is informed by variant
assignments, so it's much stronger.

**Ambiguous samples.** Some samples might fit multiple variants. Do we
assign them to the simplest? The most-covered? Both with weights?
This affects how disjoint we require variant coverage to be. Probably:
attribute each sample to exactly one variant (the one with lowest
description length), but track ambiguity for diagnostics.

**Different `f` across variants.** E.g., variant 1 uses `identity`,
variant 2 uses `MantissaShift_16`. Probably allow it — pi32v2's
`packedimm12` family is exactly this. But this complicates scoring
(different-`f` variants aren't directly comparable on DL).

## Phased implementation plan

Migrate without breaking existing behavior.

### Phase A — Add the type, behind a flag

- New return type: `MultiVariantResult` (or extend `RecoveryResult`).
- Add a `multi_variant: bool = False` kwarg to `recover()`. Default
  False keeps current behavior bit-identical.
- Keep all existing tests green.

### Phase B — Refactor `_try_fit` to support partial returns

The current fitter is all-or-nothing per output bit. Add a partial mode:

```
def _try_fit(cluster, ..., min_acceptable_coverage=1.0) -> Solution | None:
    ...
    for k_out in range(K):
        result = fit_row_for_target(...)
        if result is None:
            if min_acceptable_coverage < 1.0:
                # Find the BEST row even if not all samples fit;
                # mark its mismatching samples for the residual.
                result = fit_row_best_effort(...)
                if result is None:
                    return None
            else:
                return None
        E.append(result.row)
        k_bits |= result.k_bit << k_out
    ...
    # Compute actual coverage = samples where ALL rows fit
    covered = compute_covered_samples(E, k, samples)
    if len(covered) / len(samples) < min_acceptable_coverage:
        return None
    return Solution(..., covered=covered)
```

Add tests verifying the partial-mode fitter returns *only the samples
it actually predicts*, not a subset that happens to fit some bits.

### Phase C — Add the multi-variant pipeline

- `generate_candidates_multi(cluster)` runs the search loop and
  candidate generators above.
- `greedy_set_cover(candidates, samples)` picks variants.
- `infer_selector(variants, cluster)` derives the selector field.
- Wire all of this behind the `multi_variant=True` flag.

### Phase D — Flip the default

After enough testing, make `multi_variant=True` the default and treat
single-variant as the degenerate case. Existing tests still pass
(single-variant clusters produce `MultiVariantResult` with one
variant).

### Tests at each phase

- Phase A: type tests, regression on all 44 existing tests.
- Phase B: partial-fit unit tests + regression. The current full-fit
  path must still produce identical results when
  `min_acceptable_coverage=1.0`.
- Phase C: end-to-end synthetic tests with 2, 3, 4 variants. Real
  test on `c_4b_106` from the pi32v2 corpus.
- Phase D: regression on the full integration corpus. Expectation:
  37/39 → 39/39 (or close to it).

## Open design questions

1. **What's the right termination condition for greedy set cover?**
   Stop when remaining samples drop below 5%? When the next variant
   covers fewer than 20 samples? When marginal description-length cost
   of adding a variant exceeds the cost of leaving samples unexplained?
   Probably a combination — MDL-based, with absolute floors on
   per-variant sample count.

2. **Is selector inference always single-pass?** Or should it be
   iterative — find one bit that splits maximally, partition variants
   by it, recurse on each partition? Probably iterative for
   robustness against pathological selectors.

3. **How to score a multi-variant solution against a single-variant
   solution?** Naive: prefer fewer variants. Better: prefer fewer total
   description-length bits across all variants + selector. Best: MDL
   where the cost of "n variants with selector of size k" is
   `n × avg_dl + k × log2(W)`. The single-variant case
   (n=1, k=0) wins by default on simple data.

4. **What about ambiguous samples?** A sample may fit multiple
   variants. Probably attribute to the lowest-DL variant by default,
   but track ambiguity in diagnostics for human review.

5. **Should `f` be allowed to differ across variants?** Likely yes for
   pi32v2 (`packedimm12` mixes `identity` with `MantissaShift_K`).
   Complicates scoring slightly but doesn't break the algorithm.

6. **Should candidates from one generator be allowed to be a subset
   of candidates from another?** E.g., a per-bit-split partial that
   covers exactly half the samples versus a residual-refit partial
   that covers a different half. The set-cover step will dedup them
   on coverage set, but the candidate pool might inflate. Probably
   accept the inflation and let dedup handle it.

7. **What's the relationship to mixture models?** This problem is
   structurally similar to a Gaussian mixture model with EM:
   alternating assignment and fitting steps. Could borrow EM-style
   iteration: assign samples to current best variants, refit each
   variant on its assignment, repeat. Worth exploring whether it
   converges faster than greedy.

8. **Should the multi-variant result be exposed through SLEIGH
   generation?** The pi32v2 SLEIGH spec uses sub-tables and selector
   constructors precisely for this. Translating
   `MultiVariantResult` → SLEIGH constructors directly would be the
   ultimate output.

## Where to start when picking this up

1. Read `algorithm.md` (sibling document) for the current solver
   structure.
2. Look at `../poc/solver.py` — the candidate-generation loop and
   `_try_fit` are the points of extension.
3. Look at `../poc/gf2.py` — `fit_row_for_target` is the per-bit
   primitive that needs a "best-effort" variant.
4. Look at how `Stage 5` selector probing already does per-bit
   splitting in `_probe_selectors`. The multi-variant approach
   generalizes that to be always-on and integrated with the candidate
   pool.
5. The 2 pi32v2 clusters this would solve: `c_4b_106__IMM1` (and),
   `c_4b_361_b25v1__IMM2` (memory `&=`). Both at
   `integration_tests/pi32v2/imm_recovery_input.json`.

## Concrete first step

The smallest useful experiment:

1. Add `_try_fit_partial(cluster, min_coverage)` that returns
   `(Solution, covered_set)` where covered_set may be a strict subset.
2. Add `multi_variant_recover(cluster)` that:
   - Generates 1 candidate per per-bit split (40 candidates max for 32-bit)
   - Plus the standard candidates
   - Runs greedy set cover
   - Doesn't yet infer the selector — just reports the variants
3. Run on `c_4b_106__IMM1` and inspect the variants by hand.
4. If they look right (each variant is a clean encoding rule), proceed
   to Phase B-D.
5. If they're noisy (lots of overlap, spurious fits), revisit
   candidate generation before continuing.

That's a day of work, mostly. Worth doing when single-variant
limitations start to bite for real downstream consumers of the PoC's
output.
