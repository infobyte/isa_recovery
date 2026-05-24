# Usage

## Quick start

    from imm_recovery import Cluster, Sample, recover

    # 1. Build a Cluster from your disassembler output.
    samples = [
        Sample(raw_int=0x12345001, decoded_imm=1, pc=0x1000),
        Sample(raw_int=0x12345002, decoded_imm=2, pc=0x1004),
        Sample(raw_int=0x12345003, decoded_imm=3, pc=0x1008),
        # ... more samples ...
    ]
    cluster = Cluster(
        size_bits=32,
        fixed_mask=0xFFFFF000,   # bits that are constant across all samples
        fixed_value=0x12345000,  # the constant values
        reg_field_masks=(),      # no register fields in this example
        samples=tuple(samples),
        mnemonic_hint="addi-style",
    )

    # 2. Run recovery.
    result = recover(cluster, stage=4)
    print(result.summary())

    # 3. Use the primary solution.
    if result.primary:
        eq = result.primary.format_equation()
        print(f"Recovered: {eq}")
        for sample in samples[:3]:
            pred = result.primary.reconstruct(sample, cluster.size_bits)
            print(f"  raw={sample.raw_int:#x} -> predicted_imm={pred}")

## Building a Sample

`Sample` is a frozen dataclass. Two constructors:

    Sample(raw_int=0x12345001, decoded_imm=1, pc=0x1000)

    Sample.from_bytes(
        raw=b"\x01\x50\x34\x12",        # little-endian by default
        decoded_imm=1,
        pc=0x1000,
        endian="little",
    )

The `raw_int` is the canonical form the solver operates on. For
multi-word instructions (pi32v2 32/48-bit), pack all words into a
single int with word 0 in the low bits — that matches the SLEIGH
absolute-bit numbering convention.

## Building a Cluster

You need four things:

1. **`size_bits`** — total instruction width in bits.
2. **`fixed_mask` + `fixed_value`** — opcode mask and value. Determine
   these by ANDing all your raw_ints and looking at which bits are
   constant.
3. **`reg_field_masks`** — bit positions known to encode register
   operands. Pass as a tuple of bitmask ints, one per register field.
   These are *excluded* from the immediate search space.
4. **`samples`** — the actual instances.

The constructor validates that all samples share the declared
`fixed_value`. If they don't, you have either a mis-grouped cluster
or an off-by-one in your mask.

## Choosing a stage

| If your cluster might involve... | Use stage |
| -------------------------------- | --------- |
| Only direct field copies / sign-ext / scaling | 1 |
| Additionally, integer biases like `+1` | 2 |
| Additionally, PC-relative branches | 3 |
| Additionally, pi32v2 mantissa+shift | 4 (default) |
| Additionally, suspected multi-variant mnemonics | 5 |

Stage 5 is opt-in because it produces a selector hypothesis that
isn't directly part of the primary solution.

## Inspecting the result

    result.primary                    # the best Solution (or None)
    result.primary.format_equation()  # human-readable form
    result.primary.coverage_ratio     # 0.0..1.0
    result.primary.confidence         # 0.0..1.0
    result.primary.description_length # MDL bit-count

    result.partials                   # additional Solutions above threshold
    result.unexplained_samples        # sample indices not covered by primary
    result.selector_hypothesis        # tuple of bit indices, or None

## Reconstructing predicted immediates

For any sample (in or out of the cluster):

    pred = result.primary.reconstruct(sample, cluster.size_bits)

This evaluates the recovered equation. Useful for:

- Verifying the recovery against a held-out sample set
- Building a decoder for the recovered mnemonic
- Generating a SLEIGH spec from the recovered equation

## Custom `f` functions

To add a new post-processor for an ISA-specific encoding:

    from imm_recovery.f_library import register, FFunction

    def my_compute(primary_input, extra_input):
        return (primary_input * 5) + (extra_input << 4)

    register(FFunction(
        name="MyEncoding",
        arity=2,
        extra_input_names=("aux",),
        priority=20,             # higher = tried later
        compute=my_compute,
        inverse=None,            # if no closed-form inverse
    ))

The solver picks it up automatically at Stage 4. You'll also need to
extend the slice-enumeration logic in `_fit_mantissa_shift` (or write
a similar fitter for your function); generic multi-arity fitting
isn't implemented yet.

## Calling pattern for whole-ISA recovery

    from imm_recovery import recover

    results = {}
    for mnemonic, cluster in clusters.items():
        results[mnemonic] = recover(cluster, stage=4)

    # Aggregate: which mnemonics resolved cleanly?
    for mnem, r in results.items():
        if r.primary and r.primary.coverage_ratio >= 0.95:
            print(f"OK  {mnem}: {r.primary.format_equation()}")
        else:
            print(f"??? {mnem}: review needed")
