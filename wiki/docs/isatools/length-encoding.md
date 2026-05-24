# Length Encoding Discovery

`isatools/length_encoding.py` discovers, deterministically and from data alone, the rule a variable-length architecture's hardware decoder uses to determine how many bytes each instruction occupies. The result is exposed as a `trait:length_encoding` metadata entry in the knowledge base — used downstream by SLEIGH spec emission, ignored by clustering / bit interpreter / knowledge manager.

For fixed-width architectures the discovery yields a trivial rule (single size, always-match). For variable-length architectures it captures the bits the decoder examines to choose between size classes.

## Why It's Needed

Variable-length ISAs encode instruction length in the first word the decoder reads. The pattern is consistent across nearly every variable-length architecture: a few bits in the first word distinguish "this is a short instruction, decoding done" from "this is a long instruction, fetch more." Discovering those discriminator bits from data — without architecture-specific input — gives the pipeline an architecturally-correct picture that downstream tools (notably SLEIGH spec emission) can use directly.

A typical hierarchical encoding looks like:

> The first 3 most significant bits of the first word specify a group. Groups 0–6 use the short instruction format (one word). Group 7 uses the medium format (two words) or long format (three words) depending on additional bits in the first word.

The discovery procedure handles this kind of structure without being told about it.

## What It Produces

A `LengthEncoding` containing:

- **`word_size`** — the architecture's fundamental fetch unit, in bytes (GCD of observed instruction sizes).
- **`endianness`** — `"little"` or `"big"`, used to interpret word values.
- **`observed_sizes`** — the distinct instruction sizes seen.
- **`rules`** — an ordered tuple of `SizeRule`s. Evaluated first-match-wins; the first matching rule's `size` is the prediction.
- **`confidence`** — fraction of training instructions classified correctly. Should be 1.0 for clean data; less means the discriminator wasn't fully recovered.
- **`n_examined`** — number of instructions used to derive the rule.

## Data Model

```python
@dataclass(frozen=True)
class WordConstraint:
    word_offset: int   # 0 = first word, 1 = second word, ...
    mask: int          # word-wide bitmask
    value: int         # word-wide expected value (under mask)

@dataclass(frozen=True)
class SizeRule:
    constraints: tuple[WordConstraint, ...]   # AND across constraints
    size: int                                  # bytes if rule matches

@dataclass(frozen=True)
class LengthEncoding:
    word_size: int
    endianness: str
    observed_sizes: tuple[int, ...]
    rules: tuple[SizeRule, ...]
    confidence: float
```

A rule with no constraints (or all `mask=0` constraints) is the **default rule** — always matches, used as the fallback at the end of the rule list.

The multi-`WordConstraint` data model supports rules whose discriminator spans multiple words (needed for architectures with multi-byte prefix encoding). The current discovery emits single-constraint rules only; multi-constraint rules can be authored manually if a future extension demands them.

## Discovery Algorithm

### Step 1 — Word size (`discover_word_size`)

GCD of observed instruction sizes, weighted by sample count to filter parsing noise.

```
sizes seen: {2, 4, 6}        →  word_size = GCD(2,4,6) = 2
sizes seen: {1, 2, 3, ...}   →  word_size = 1
sizes seen: {4}              →  word_size = 4   (fixed-width)
```

GCD is more principled than "min difference" because it correctly identifies the architectural word even when not all multiples are populated:

```
sizes seen: {4, 6, 10}   →  GCD = 2  (architecture has 2-byte words; 1-word
                                       instructions just don't appear in this
                                       firmware)
```

### Step 2 — Per-(size, word_offset) fingerprints

For each size class and each word offset reachable in every instruction (i.e. `0..(min_size // word_size) - 1`), collect the **set of word values seen** in that size class at that offset, and compute the bits universally fixed across that set.

For an architecture with sizes 2/4/6, word_size=2, at word offset 0:

```
size 2:  word values include {0x0000, 0x0040, 0x2040, ...}
         → mostly varying;  no useful universally-fixed bits
size 4:  word values in {0xeabf, 0xecd0, 0xe040, ...}
         → top 3 bits always 0b111  →  mask=0xe000 value=0xe000
size 6:  word values in {0xff80, 0xffc0, 0xffc1, ...}
         → top 8 bits always 0xff  →  mask=0xff?? value=0xff?? (extra bits if
                                       any are universally fixed)
```

Each non-zero-mask fingerprint becomes a candidate `SizeRule` with a single `WordConstraint`.

### Step 3 — Rule ordering

Candidates are sorted with a two-level key:

| primary | secondary |
|---|---|
| `highest_word_offset` ascending | `total_mask_popcount` descending |

**Why fewer-words-first.** The decoder fetches instruction words one at a time. A rule that examines only word 0 must be evaluated before a rule that needs word 1, because a short instruction needs to be classified before the decoder is asked to fetch what may be the *next* instruction's bytes.

**Why most-specific-within-same-word.** When two rules at the same word depth overlap (one's mask is a subset of another's), first-match-wins requires the more specific rule first. In a hierarchical encoding the longer-instruction marker (e.g. `byte 1 == 0xff`) is a strict sub-pattern of the medium-instruction marker (e.g. `top 3 bits == 0b111`), so the more specific rule must win the match.

### Step 4 — Greedy validation

Iterating candidates in sorted order, each candidate is accepted iff, with the rules already accepted in front, every instruction that matches *some* rule gets its correct size. Instructions matching no rule are tolerated (they fall to the default, added next).

```python
for candidate in sorted_candidates:
    if candidate.size in used_sizes:
        continue
    candidate_rules = accepted + [candidate]
    if every_instruction_correctly_classified(candidate_rules):
        accepted.append(candidate)
        used_sizes.add(candidate.size)
```

### Step 5 — Default rule (smallest uncovered size)

For any size not yet covered by an explicit rule, append a single default rule. The default's size is the **smallest** uncovered size, with a warning logged when more than one size is uncovered.

```python
remaining = sorted(s for s in sizes_seen if s not in used_sizes)
if remaining:
    fallback_size = remaining[0]   # smallest
    if len(remaining) > 1:
        logger.warning(...)
    rules.append(SizeRule(constraints=(), size=fallback_size))
```

**Why smallest.** Fail-fast: if the decoder misclassifies a longer instruction as shorter, the next instruction starts at the wrong byte and produces visible decoder errors. The opposite — misclassifying shorter as longer — silently consumes the next instruction's bytes, no error visible. "Smallest as default" also matches typical architectural design: variable-length ISAs almost always use *escape patterns* to opt INTO longer instructions. The default IS the shorter instruction class.

The choice is also deterministic — a single-firmware run picks the same default as a multi-firmware run, regardless of which sizes happen to be more or less common in any particular sample.

## Worked Example

A variable-length LE architecture with sizes 2/4/6 produces:

```
word[0] & 0xff10 == 0xff00  →  size = 6
word[0] & 0xe000 == 0xe000  →  size = 4
[default → size = 2]
confidence: 100.00%  (~465K instructions)
```

Reading the rules: first the decoder checks if the first word matches the most-specific pattern (size 6). If not, it tries the medium pattern (size 4). If neither, it falls through to the default (size 2). All three classes are correctly distinguished from the byte data alone.

A fixed-width architecture (e.g. only 4-byte instructions) produces a trivial encoding:

```
[default → size = 4]
confidence: 100.00%
```

## Over-Specification

The longer-instruction rule may end up tighter than strictly necessary. If every observed size-6 instruction in the training firmware happens to have a particular bit set to a specific value, that bit ends up in the mask too — even if it's not architecturally required.

Over-specification is **safe** — a more specific rule never misclassifies a training instruction. It can only fail if a hypothetical future instruction happens to have the over-specified bit at a different value. That risk is preferable to under-specification, which could cause the rule to spuriously match instructions of a different size.

## Pipeline Integration

`agents/bootstrap.py` runs the discovery after clustering and stores the result as a `TraitEntry`:

```python
length_encoding = discover_length_encoding(
    instructions_for_discovery,   # filtered to remove <unknown instruction> samples
    endianness=endianness,
)
knowledge["trait:length_encoding"] = TraitEntry(
    id="trait:length_encoding",
    category=KnowledgeCategory.TRAIT,
    status="confirmed" if length_encoding.confidence == 1.0 else "hypothesis",
    confidence=length_encoding.confidence,
    ...
    value={
        "word_size": length_encoding.word_size,
        "endianness": length_encoding.endianness,
        "observed_sizes": list(length_encoding.observed_sizes),
        "rules": [
            {
                "size": r.size,
                "constraints": [
                    {"word_offset": c.word_offset, "mask": c.mask, "value": c.value}
                    for c in r.constraints
                ],
            }
            for r in length_encoding.rules
        ],
        "n_examined": length_encoding.n_examined,
    },
)
```

The trait is **metadata-only** in the current pipeline — clustering, bit interpreter, and knowledge manager don't read it. SLEIGH spec emission is the intended consumer, gating constructor patterns on the discriminator bits to produce per-size constructor families that match the architecture's actual decode behavior.

## Limitations

- **Single-constraint discovery.** The candidate generator emits only single-`WordConstraint` rules. Architectures whose size discriminator genuinely requires AND across multiple words wouldn't be fully discovered, though the data model supports such rules if authored manually.
- **Fixed-position bits.** The algorithm assumes the discriminator is at fixed bit positions in the first word(s). State-machine length encoding (multi-byte prefix decoding) is out of scope.
- **No mask minimization.** Rules tend to over-specify when many bits happen to be universally fixed within a size class. Safe (never misclassifies training data) but may not generalize to firmwares with different bit patterns. A future refinement could prune unnecessary mask bits before emitting rules.
- **Discovery filters `<unknown instruction>`** the same way clustering does. Other parsing artifacts (e.g. mid-instruction misalignment) will lower confidence and surface as `status: hypothesis` in the resulting trait.

## Used By

- **[Cluster Sub-Split](cluster-subsplit.md)** consumes the discovered rules to derive per-size "free rule bits" used by its Approach 1 splitting logic.
- **SLEIGH spec emission** (planned) will use the trait to gate constructor patterns on the discriminator bits.
