#!/usr/bin/env python3
"""Disassemble a binary using the recovered SLEIGH spec via Ghidra headless.

Generates the SLEIGH skeleton from a checkpoint, installs it as a Ghidra
processor module, runs Ghidra headless to disassemble, and exports the
assembly listing.

Usage:
    python scripts/ghidra_disasm.py <checkpoint> <binary> <output_asm> [options]

Example (local Ghidra):
    python scripts/ghidra_disasm.py \
        integration_tests/legv8/output/checkpoint.json \
        integration_tests/legv8/legv8.bin \
        /tmp/legv8_recovered.asm \
        --ghidra /Applications/Ghidra.app/Contents/Resources/ghidra_12.0.2_PUBLIC

Example (Docker):
    python scripts/ghidra_disasm.py \
        integration_tests/legv8/output/checkpoint.json \
        integration_tests/legv8/legv8.bin \
        /tmp/legv8_recovered.asm \
        --docker
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
ISA_RECOVERY_DIR = PROJECT_ROOT / "isa_recovery"

# Java script for Ghidra headless — disassembles everything and exports listing
GHIDRA_SCRIPT = """\
import ghidra.app.script.GhidraScript;
import ghidra.program.model.listing.*;
import ghidra.program.model.mem.*;
import ghidra.program.model.address.*;
import ghidra.app.cmd.disassemble.DisassembleCommand;
import java.io.*;

public class ExportDisassembly extends GhidraScript {
    @Override
    public void run() throws Exception {
        String outPath = getScriptArgs()[0];

        // Try to disassemble at every aligned address, not just from the start.
        // This way we decode what we can and skip what we can't.
        Memory mem = currentProgram.getMemory();
        int alignment = currentProgram.getLanguage().getInstructionAlignment();
        if (alignment < 1) alignment = 2;

        Listing listing = currentProgram.getListing();

        for (MemoryBlock block : mem.getBlocks()) {
            if (!block.isInitialized()) continue;
            Address addr = block.getStart();
            Address end = block.getEnd();

            while (addr.compareTo(end) <= 0) {
                // Skip if already disassembled
                if (listing.getInstructionAt(addr) == null) {
                    DisassembleCommand cmd = new DisassembleCommand(addr, null, true);
                    cmd.applyTo(currentProgram);
                }
                // Advance by alignment
                try {
                    Instruction instr = listing.getInstructionAt(addr);
                    if (instr != null) {
                        addr = addr.add(instr.getLength());
                    } else {
                        addr = addr.add(alignment);
                    }
                } catch (Exception e) {
                    addr = addr.add(alignment);
                }
            }
        }

        // Export listing
        PrintWriter pw = new PrintWriter(new FileWriter(outPath));

        int total = 0;
        int recognized = 0;
        int unrecognized = 0;

        // Walk every aligned address and report decoded vs not
        for (MemoryBlock block : mem.getBlocks()) {
            if (!block.isInitialized()) continue;
            Address addr = block.getStart();
            Address end = block.getEnd();

            while (addr.compareTo(end) <= 0) {
                Instruction instr = listing.getInstructionAt(addr);
                if (instr != null) {
                    StringBuilder raw = new StringBuilder();
                    for (int i = 0; i < instr.getLength(); i++) {
                        raw.append(String.format("%02x", getByte(addr.add(i)) & 0xff));
                    }

                    String mnemonic = instr.getMnemonicString();
                    String operands = "";
                    int numOps = instr.getNumOperands();
                    for (int i = 0; i < numOps; i++) {
                        if (i > 0) operands += ", ";
                        operands += instr.getDefaultOperandRepresentation(i);
                    }

                    pw.println(String.format("0x%08x  %s  %s %s",
                        addr.getOffset(), raw, mnemonic, operands).stripTrailing());

                    total++;
                    recognized++;
                    addr = addr.add(instr.getLength());
                } else {
                    // Show unrecognized bytes
                    StringBuilder raw = new StringBuilder();
                    for (int i = 0; i < alignment && addr.add(i).compareTo(end) <= 0; i++) {
                        raw.append(String.format("%02x", getByte(addr.add(i)) & 0xff));
                    }
                    pw.println(String.format("0x%08x  %s  ??",
                        addr.getOffset(), raw));

                    total++;
                    unrecognized++;
                    addr = addr.add(alignment);
                }
            }
        }

        pw.close();
        println(String.format("Exported %d total (%d decoded, %d unknown) to %s",
            total, recognized, unrecognized, outPath));
    }
}
"""


def find_sleigh_compiler(ghidra_path: str) -> str:
    """Find sleigh compiler in Ghidra installation, preferring native platform."""
    import platform
    machine = platform.machine().lower()
    system = platform.system().lower()

    # Order candidates by current platform first
    candidates = []
    if system == "darwin" and machine == "arm64":
        candidates.append("Ghidra/Features/Decompiler/os/mac_arm_64/sleigh")
    if system == "darwin":
        candidates.append("Ghidra/Features/Decompiler/os/mac_x86_64/sleigh")
    if system == "linux":
        candidates.append("Ghidra/Features/Decompiler/os/linux_x86_64/sleigh")
    # Fallback: try all
    candidates.extend([
        "Ghidra/Features/Decompiler/os/mac_arm_64/sleigh",
        "Ghidra/Features/Decompiler/os/mac_x86_64/sleigh",
        "Ghidra/Features/Decompiler/os/linux_x86_64/sleigh",
    ])

    seen = set()
    for sub in candidates:
        if sub in seen:
            continue
        seen.add(sub)
        p = os.path.join(ghidra_path, sub)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p

    on_path = shutil.which("sleigh")
    if on_path:
        return on_path
    raise FileNotFoundError(f"sleigh compiler not found in {ghidra_path}")


def run_local(
    checkpoint: str, binary: str, output_asm: str, ghidra_path: str,
    proc_name: str = "recovered",
    base_addr: str | None = None,
):
    """Run everything locally with a local Ghidra installation."""
    work_dir = Path(tempfile.mkdtemp(prefix="ghidra_disasm_"))

    try:
        # 1. Generate SLEIGH skeleton
        print("Step 1: Generating SLEIGH skeleton from checkpoint...")
        sleigh_dir = work_dir / "sleigh"
        sleigh_bin = find_sleigh_compiler(ghidra_path)

        cmd = [
            sys.executable, str(SCRIPT_DIR / "sleigh_skeleton.py"),
            checkpoint, str(sleigh_dir),
            "--compile", sleigh_bin,
            "--name", proc_name,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"FAILED: skeleton generation\n{result.stdout}\n{result.stderr}")
            sys.exit(1)
        print(result.stdout)

        # 2. Install as Ghidra processor
        print("Step 2: Installing processor module...")
        proc_dir = Path(ghidra_path) / "Ghidra" / "Extensions" / f"{proc_name}_disasm"
        if proc_dir.exists():
            shutil.rmtree(proc_dir)
        proc_dir.mkdir(parents=True)
        lang_dir = proc_dir / "data" / "languages"
        lang_dir.mkdir(parents=True)

        for f in sleigh_dir.iterdir():
            if f.suffix in (".slaspec", ".sla", ".pspec", ".cspec", ".ldefs"):
                shutil.copy2(f, lang_dir)

        (proc_dir / "Module.manifest").write_text("MODULE FILE LICENSE: Apache License 2.0\n")
        (proc_dir / "extension.properties").write_text(
            f"name={proc_name}_disasm\n"
            f"description=Recovered ISA (auto-generated)\n"
            f"version=1.0\n"
        )

        # Read ldefs to get the language ID
        ldefs_text = (lang_dir / f"{proc_name}.ldefs").read_text()
        import re
        m = re.search(r'id="([^"]+)"', ldefs_text)
        lang_id = m.group(1) if m else f"{proc_name}:LE:64:default"
        print(f"  Language ID: {lang_id}")

        # 3. Write Ghidra script
        print("Step 3: Running Ghidra headless disassembly...")
        script_dir = work_dir / "scripts"
        script_dir.mkdir()
        (script_dir / "ExportDisassembly.java").write_text(GHIDRA_SCRIPT)

        project_dir = work_dir / "project"
        project_dir.mkdir()

        output_path = Path(output_asm).resolve()

        analyze = Path(ghidra_path) / "support" / "analyzeHeadless"
        if not analyze.exists():
            print(f"ERROR: analyzeHeadless not found at {analyze}")
            sys.exit(1)

        # Import
        cmd_import = [
            str(analyze),
            str(project_dir), "disasm_project",
            "-import", str(Path(binary).resolve()),
            "-processor", lang_id,
            "-cspec", "default",
            "-noanalysis",
        ]
        if base_addr:
            cmd_import.extend(["-loader", "BinaryLoader", "-loader-baseAddr", base_addr])
        result = subprocess.run(cmd_import, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            print(f"FAILED: Ghidra import\n{result.stdout}\n{result.stderr}")
            sys.exit(1)

        # Disassemble + export
        binary_name = Path(binary).name
        cmd_disasm = [
            str(analyze),
            str(project_dir), "disasm_project",
            "-process", binary_name,
            "-noanalysis",
            "-scriptPath", str(script_dir),
            "-postScript", "ExportDisassembly.java", str(output_path),
        ]
        result = subprocess.run(cmd_disasm, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            print(f"FAILED: Ghidra disassembly\n{result.stdout}\n{result.stderr}")
            sys.exit(1)

        # Show result
        for line in result.stdout.splitlines():
            if "ExportDisassembly" in line and "Exported" in line:
                print(f"  {line.split('> ')[1] if '> ' in line else line}")

        if output_path.exists():
            line_count = sum(1 for _ in open(output_path))
            print(f"\nOutput: {output_path} ({line_count} lines)")
            print("\nFirst 20 lines:")
            with open(output_path) as f:
                for i, line in enumerate(f):
                    if i >= 20:
                        break
                    print(f"  {line.rstrip()}")
        else:
            print(f"ERROR: Output file not created at {output_path}")
            sys.exit(1)

    finally:
        # Clean up temp dir but leave the processor installed
        shutil.rmtree(work_dir, ignore_errors=True)


def run_docker(
    checkpoint: str, binary: str, output_asm: str,
    proc_name: str = "recovered",
):
    """Run inside Docker using the project's Dockerfile (has Ghidra)."""
    work_dir = Path(tempfile.mkdtemp(prefix="ghidra_disasm_docker_"))

    try:
        # 1. Generate skeleton locally (no Ghidra needed for generation)
        print("Step 1: Generating SLEIGH skeleton from checkpoint...")
        sleigh_dir = work_dir / "sleigh"

        cmd = [
            sys.executable, str(SCRIPT_DIR / "sleigh_skeleton.py"),
            checkpoint, str(sleigh_dir),
            "--name", proc_name,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"FAILED: skeleton generation\n{result.stdout}\n{result.stderr}")
            sys.exit(1)
        print(result.stdout.rstrip())

        # 2. Write Ghidra script
        script_dir = work_dir / "scripts"
        script_dir.mkdir()
        (script_dir / "ExportDisassembly.java").write_text(GHIDRA_SCRIPT)

        # 3. Write a shell script that runs inside Docker
        docker_script = work_dir / "run_disasm.sh"
        docker_script.write_text(f"""\
#!/bin/bash
set -euo pipefail

# Set JAVA_HOME — try JDK 21 first (Ghidra 12.x), fall back to 17
if [ -d /opt/jdk ]; then
    export JAVA_HOME=/opt/jdk
elif [ -d /usr/lib/jvm/java-21-openjdk-amd64 ]; then
    export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64
else
    export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
fi
export PATH="$JAVA_HOME/bin:$PATH"

GHIDRA=/opt/ghidra
PROC_DIR=$GHIDRA/Ghidra/Processors/{proc_name}
LANG_DIR=$PROC_DIR/data/languages
PROJECT=/tmp/ghidra_project

# Install processor module
mkdir -p "$LANG_DIR"
cp /data/sleigh/* "$LANG_DIR/"
echo "MODULE FILE LICENSE: Apache License 2.0" > "$PROC_DIR/Module.manifest"

# Compile the slaspec
sleigh "$LANG_DIR/{proc_name}.slaspec"

# Import binary
mkdir -p "$PROJECT"
$GHIDRA/support/analyzeHeadless \\
    "$PROJECT" disasm \\
    -import /data/binary \\
    -processor "$(grep -oP 'id="\\K[^"]+' "$LANG_DIR/{proc_name}.ldefs")" \\
    -cspec "default" \\
    -noanalysis

# Disassemble and export
BINARY_NAME=$(basename /data/binary)
$GHIDRA/support/analyzeHeadless \\
    "$PROJECT" disasm \\
    -process "$BINARY_NAME" \\
    -noanalysis \\
    -scriptPath /data/scripts \\
    -postScript ExportDisassembly.java /data/output/disassembly.asm
""")
        docker_script.chmod(0o755)

        # 4. Build Docker image (if not already built)
        image_tag = "isa-recovery:local"
        check = subprocess.run(
            ["docker", "image", "inspect", image_tag],
            capture_output=True, text=True,
        )
        if check.returncode != 0:
            print("\nStep 2: Building Docker image...")
            build_cmd = [
                "docker", "build",
                "-t", image_tag,
                "-f", str(PROJECT_ROOT / "docker" / "Dockerfile"),
                str(PROJECT_ROOT),
            ]
            result = subprocess.run(build_cmd, capture_output=True, text=True, timeout=600)
            if result.returncode != 0:
                print(f"FAILED: Docker build\n{result.stderr[-500:]}")
                sys.exit(1)
            print("  Docker image built.")
        else:
            print("\nStep 2: Docker image already exists, skipping build.")

        # 5. Run in Docker
        print("\nStep 3: Running Ghidra headless in Docker...")
        output_dir = work_dir / "output"
        output_dir.mkdir()

        docker_cmd = [
            "docker", "run", "--rm",
            "-e", "JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64",
            "-v", f"{sleigh_dir}:/data/sleigh:ro",
            "-v", f"{Path(binary).resolve()}:/data/binary:ro",
            "-v", f"{script_dir}:/data/scripts:ro",
            "-v", f"{output_dir}:/data/output",
            "-v", f"{docker_script}:/data/run_disasm.sh:ro",
            "--entrypoint", "/bin/bash",
            image_tag,
            "/data/run_disasm.sh",
        ]
        result = subprocess.run(docker_cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            print(f"FAILED: Docker run\n{result.stdout[-1000:]}\n{result.stderr[-1000:]}")
            sys.exit(1)

        # Show Ghidra output
        for line in result.stdout.splitlines():
            if "Exported" in line:
                print(f"  {line}")

        # 6. Copy output
        docker_asm = output_dir / "disassembly.asm"
        if docker_asm.exists():
            output_path = Path(output_asm)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(docker_asm, output_path)
            line_count = sum(1 for _ in open(output_path))
            print(f"\nOutput: {output_path} ({line_count} lines)")
            print("\nFirst 20 lines:")
            with open(output_path) as f:
                for i, line in enumerate(f):
                    if i >= 20:
                        break
                    print(f"  {line.rstrip()}")
        else:
            print(f"ERROR: Disassembly not produced")
            print(f"Docker stdout: {result.stdout[-500:]}")
            sys.exit(1)

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(
        description="Disassemble a binary using recovered SLEIGH spec via Ghidra",
    )
    parser.add_argument("checkpoint", help="Path to checkpoint.json")
    parser.add_argument("binary", help="Path to binary file")
    parser.add_argument("output", help="Output assembly file path")
    parser.add_argument("--ghidra", metavar="GHIDRA_PATH",
                        help="Path to local Ghidra installation")
    parser.add_argument("--docker", action="store_true",
                        help="Run Ghidra inside Docker (no local Ghidra needed)")
    parser.add_argument("--name", default="recovered",
                        help="Processor name (default: recovered)")
    parser.add_argument("--base-addr", metavar="ADDR",
                        help="Base address for raw binary import (e.g., 0x6000000)")
    args = parser.parse_args()

    if not args.ghidra and not args.docker:
        # Auto-detect
        if shutil.which("analyzeHeadless"):
            args.ghidra = str(Path(shutil.which("analyzeHeadless")).parent.parent)
        elif os.path.exists("/opt/ghidra"):
            args.ghidra = "/opt/ghidra"
        else:
            print("ERROR: Specify --ghidra <path> or --docker")
            sys.exit(1)

    if args.docker:
        run_docker(args.checkpoint, args.binary, args.output, args.name)
    else:
        run_local(args.checkpoint, args.binary, args.output, args.ghidra, args.name,
                  base_addr=args.base_addr)


if __name__ == "__main__":
    main()
