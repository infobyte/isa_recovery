"""Package a generated SLEIGH spec as an installable Ghidra extension zip."""

from __future__ import annotations

import datetime
import zipfile
from pathlib import Path

LANGUAGE_EXTENSIONS = (".slaspec", ".sla", ".pspec", ".cspec", ".ldefs")


def package_plugin(
    sleigh_dir: Path | str,
    output_dir: Path | str,
    proc_name: str,
    *,
    description: str = "Recovered ISA processor module (auto-generated)",
    author: str = "isa-recovery",
    version: str = "1.0",
) -> Path:
    """Bundle the SLEIGH output into a Ghidra-installable extension zip.

    Returns the absolute path of the zip. The zip's top-level directory is
    {proc_name}/ containing Module.manifest, extension.properties, and
    data/languages/ with whatever LANGUAGE_EXTENSIONS files were found.
    """
    sleigh_dir = Path(sleigh_dir)
    output_dir = Path(output_dir)
    if not sleigh_dir.is_dir():
        raise FileNotFoundError(f"SLEIGH directory not found: {sleigh_dir}")

    lang_files = [
        p for p in sorted(sleigh_dir.iterdir())
        if p.is_file() and p.suffix in LANGUAGE_EXTENSIONS
    ]
    if not lang_files:
        raise FileNotFoundError(
            f"No SLEIGH language files (*.slaspec/.sla/.pspec/.cspec/.ldefs) in {sleigh_dir}"
        )

    manifest = "MODULE FILE LICENSE: Apache License 2.0\n"
    properties = (
        f"name={proc_name}\n"
        f"description={description}\n"
        f"author={author}\n"
        f"createdOn={datetime.date.today().isoformat()}\n"
        f"version={version}\n"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / f"{proc_name}.zip"

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # Explicit directory entries must precede their children — Ghidra's
        # ExtensionUtils.unzipToInstallationFolder does not auto-create
        # parent dirs for file entries, and will fail with FileNotFoundException
        # when writing e.g. legv8/Module.manifest without legv8/ present.
        zf.writestr(f"{proc_name}/", "")
        zf.writestr(f"{proc_name}/data/", "")
        zf.writestr(f"{proc_name}/data/languages/", "")
        zf.writestr(f"{proc_name}/Module.manifest", manifest)
        zf.writestr(f"{proc_name}/extension.properties", properties)
        for f in lang_files:
            zf.write(f, f"{proc_name}/data/languages/{f.name}")

    return zip_path.resolve()
