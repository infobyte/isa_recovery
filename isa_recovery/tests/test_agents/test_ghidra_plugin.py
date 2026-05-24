"""Tests for agents.ghidra_plugin.package_plugin."""

import zipfile
from pathlib import Path

import pytest

from agents.ghidra_plugin import package_plugin


def _populate_sleigh_dir(d: Path, name: str, include_sla: bool = False) -> None:
    (d / f"{name}.slaspec").write_text("# slaspec content")
    (d / f"{name}.pspec").write_text("<pspec/>")
    (d / f"{name}.cspec").write_text("<cspec/>")
    (d / f"{name}.ldefs").write_text('<language id="x"/>')
    if include_sla:
        (d / f"{name}.sla").write_bytes(b"\x00\x01\x02")
    # Non-language files should not leak into the zip
    (d / "generation_report.txt").write_text("status: ok")


class TestPackagePlugin:
    def test_produces_zip_at_expected_path(self, tmp_path):
        sleigh = tmp_path / "sleigh"
        sleigh.mkdir()
        _populate_sleigh_dir(sleigh, "myproc")
        out = tmp_path / "plugin"

        zip_path = package_plugin(sleigh, out, "myproc")

        assert zip_path == (out / "myproc.zip").resolve()
        assert zip_path.exists()

    def test_zip_has_manifest_and_properties(self, tmp_path):
        sleigh = tmp_path / "sleigh"
        sleigh.mkdir()
        _populate_sleigh_dir(sleigh, "myproc")

        zip_path = package_plugin(sleigh, tmp_path / "plugin", "myproc")

        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            assert "myproc/Module.manifest" in names
            assert "myproc/extension.properties" in names
            props = zf.read("myproc/extension.properties").decode()
            assert "name=myproc" in props
            assert "version=" in props
            assert "createdOn=" in props

    def test_zip_includes_language_files(self, tmp_path):
        sleigh = tmp_path / "sleigh"
        sleigh.mkdir()
        _populate_sleigh_dir(sleigh, "myproc", include_sla=True)

        zip_path = package_plugin(sleigh, tmp_path / "plugin", "myproc")

        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            assert "myproc/data/languages/myproc.slaspec" in names
            assert "myproc/data/languages/myproc.sla" in names
            assert "myproc/data/languages/myproc.pspec" in names
            assert "myproc/data/languages/myproc.cspec" in names
            assert "myproc/data/languages/myproc.ldefs" in names

    def test_excludes_non_language_files(self, tmp_path):
        sleigh = tmp_path / "sleigh"
        sleigh.mkdir()
        _populate_sleigh_dir(sleigh, "myproc")

        zip_path = package_plugin(sleigh, tmp_path / "plugin", "myproc")

        with zipfile.ZipFile(zip_path) as zf:
            assert not any("generation_report.txt" in n for n in zf.namelist())

    def test_sla_optional(self, tmp_path):
        sleigh = tmp_path / "sleigh"
        sleigh.mkdir()
        _populate_sleigh_dir(sleigh, "myproc", include_sla=False)

        zip_path = package_plugin(sleigh, tmp_path / "plugin", "myproc")

        with zipfile.ZipFile(zip_path) as zf:
            assert not any(n.endswith(".sla") for n in zf.namelist())
            assert "myproc/data/languages/myproc.slaspec" in zf.namelist()

    def test_missing_sleigh_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="SLEIGH directory not found"):
            package_plugin(tmp_path / "nope", tmp_path / "plugin", "myproc")

    def test_empty_sleigh_dir_raises(self, tmp_path):
        sleigh = tmp_path / "sleigh"
        sleigh.mkdir()
        (sleigh / "readme.txt").write_text("nothing useful")

        with pytest.raises(FileNotFoundError, match="No SLEIGH language files"):
            package_plugin(sleigh, tmp_path / "plugin", "myproc")

    def test_creates_output_dir(self, tmp_path):
        sleigh = tmp_path / "sleigh"
        sleigh.mkdir()
        _populate_sleigh_dir(sleigh, "myproc")
        out = tmp_path / "does" / "not" / "exist"

        zip_path = package_plugin(sleigh, out, "myproc")
        assert out.is_dir()
        assert zip_path.exists()

    def test_custom_metadata(self, tmp_path):
        sleigh = tmp_path / "sleigh"
        sleigh.mkdir()
        _populate_sleigh_dir(sleigh, "myproc")

        zip_path = package_plugin(
            sleigh, tmp_path / "plugin", "myproc",
            description="Custom desc", author="alice", version="2.5",
        )

        with zipfile.ZipFile(zip_path) as zf:
            props = zf.read("myproc/extension.properties").decode()
            assert "description=Custom desc" in props
            assert "author=alice" in props
            assert "version=2.5" in props
