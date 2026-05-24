# ISA Recovery System

When you encounter a device running a proprietary processor — no documentation, no tooling, no Ghidra support — traditional reverse engineering stops cold. You can dump the firmware and run objdump against a close-enough architecture, but the output is structurally plausible and semantically wrong: operand fields don't match, branch targets point at nothing, and the decompiler is useless.

**ISA Recovery closes that gap.** Given the firmware binary and that (possibly-wrong) objdump, the system recovers the real instruction encodings — opcode masks, operand field positions, value mappings, addressing modes — and produces a Ghidra SLEIGH specification you can load directly into Ghidra to decompile the firmware.

## What It Is

An **agentic workflow** for ISA recovery: a fixed pipeline where each step is a large language model prompted for a narrow job (find text patterns, map text to bit fields, consolidate findings into an architecture model, generate p-code semantics). The workflow is orchestrated by deterministic Python — not by the LLMs themselves — and every SLEIGH constructor generated at the end is verified by compiling it with Ghidra's own `sleigh` binary before it is accepted. Failed compilations are fed back to the model for up to three repair attempts.

Designed as a **co-pilot for the analyst, not a replacement**: the TUI exposes every decision, the supervisor escalates ambiguous clusters to a human, and the full LLM conversation, tool-call, and token-usage history is written to disk.

## How It Works

```mermaid
flowchart TD
    A["Binary + Objdump"] --> B["<b>Bootstrap</b><br/><i>Deterministic clustering</i>"]
    B --> C["Select Cluster"]

    subgraph loop["Per-cluster pipeline"]
        C --> D["<b>Text Interpreter</b><br/><i>LLM — pattern extraction</i>"]
        D --> E["<b>Bit Interpreter</b><br/><i>LLM + field correlator</i>"]
        E -->|split| C
        E --> F["<b>Knowledge Manager</b><br/><i>LLM — KB integration</i>"]
        F --> G["<b>Supervisor</b><br/><i>Rule-based gate (LLM fallback)</i>"]
        G -->|next cluster| C
    end

    G -->|done| H["<b>SLEIGH Generator</b><br/><i>Skeleton + LLM p-code<br/>with compile-verify-retry</i>"]
    H --> I["Ghidra .slaspec"]
```

Instructions are first grouped into **clusters** by structure. Each cluster is then processed by a short chain of specialized LLM steps, each with its own prompt, context, and bounded tool set:

1. **[Bootstrap](agents/bootstrap.md)** — deterministic, no LLM. Parses objdump, tokenizes mnemonics and operands, groups instructions by `(byte size, token count, type pattern)`, and computes each cluster's fixed-bit mask.

2. **[Text Interpreter](agents/text-interpreter.md)** — LLM step. Given sample instruction texts and column statistics, emits a `TextAnalysis` with a placeholder pattern like `{REG1} = [{REG2} + {IMM1}]`.

3. **[Bit Interpreter](agents/bit-interpreter.md)** — LLM step with field-correlation tools. Maps each text placeholder to a bit range and encoding kind (direct, shift, signed, two's complement). Can request a split if a cluster mixes encodings.

4. **[Knowledge Manager](agents/knowledge-manager.md)** — LLM step. Integrates per-cluster evidence into a typed knowledge base (registers, instructions, register files, flag models, addressing modes, traits). Confidence accumulates as the same finding is confirmed across clusters.

5. **[Supervisor](agents/supervisor.md)** — primarily a deterministic gatekeeper. Runs structural checks (match rates, unmapped placeholders, opcode overlap); the LLM is only invoked on failures. Decides `continue` / `correct:<agent>` with feedback / `escalate` to human / `terminate`.

When the per-cluster loop finishes, a separate **[SLEIGH Generator](agents/sleigh-generator.md)** runs in two phases: a deterministic skeleton of all constructors marked `unimpl`, then an LLM fills in p-code one instruction at a time with a compile-verify-retry loop against Ghidra's `sleigh` binary.

## What You Get

From a firmware binary and its objdump, the system produces:

- **Register set** — names, encodings, widths, special roles (sp, pc, lr, …)
- **Instruction encodings** — opcode masks, operand field positions, value mappings
- **Addressing modes** — patterns like `[{REG} + {IMM}]` with component fields
- **SLEIGH specification** — a `.slaspec` file you can load directly into Ghidra

## Design Principles

- **Deterministic first, LLM second.** Clustering, bit-mask computation, and the supervisor's quality checks are all deterministic. LLMs are reserved for the steps that actually require judgment.
- **Compiler-verified output.** The final SLEIGH spec is never trusted as written. Every constructor is compiled; failures are repaired.
- **Human in the loop.** The supervisor escalates ambiguous clusters; the TUI lets an analyst inspect state and unblock the pipeline.
- **Full auditability.** Every prompt, response, tool call, and token count is written to disk.

## Honest Caveats

- **Requires a disassembly as input.** The tool does not solve the disassembly problem itself. Output quality scales with input disassembly quality.
- **"Agent" here means a constrained LLM step in a hand-authored workflow**, not an autonomous agent. Control flow is static Python; the LLM's only routing influence is the supervisor's four-way decision.
- **LLMs make mistakes.** The architecture is designed around *catching them* — structural checks, compile-verify, HITL pause — not around trusting them.

Tested on LEGv8, MIPS, pi32v2, and x86.

## Quick Links

- [Quickstart](getting-started/quickstart.md) — install, configure, run
- [Architecture Overview](architecture/overview.md) — how the pipeline fits together
- [Agent Details](agents/overview.md) — how each LLM step works under the hood
- [Configuration](getting-started/configuration.md) — every config key documented
