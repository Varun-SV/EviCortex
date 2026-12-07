"""Release metadata stays consistent so tagged releases archive cleanly on Zenodo."""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("evicortex_release_tool", ROOT / "tools" / "release.py")
assert _SPEC is not None and _SPEC.loader is not None
release = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(release)


class ReleaseMetadataTests(unittest.TestCase):
    def test_repository_metadata_agrees(self) -> None:
        version = release.check()
        import evicortex

        self.assertEqual(version, evicortex.__version__)

    def test_tag_must_match_version(self) -> None:
        version = release.check()
        self.assertEqual(release.check(f"v{version}"), version)
        with self.assertRaises(release.MetadataError):
            release.check("v999.0.0")

    def test_prerelease_detection(self) -> None:
        self.assertTrue(release.is_prerelease("0.3.0a0"))
        self.assertTrue(release.is_prerelease("1.0.0rc1"))
        self.assertFalse(release.is_prerelease("0.3.0"))
        self.assertFalse(release.is_prerelease("1.0.0.post1"))

    def test_prepare_updates_every_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "evicortex").mkdir(parents=True)
            for rel in ("pyproject.toml", "CITATION.cff", "src/evicortex/__init__.py"):
                shutil.copy(ROOT / rel, root / rel)
            with (
                mock.patch.object(release, "PYPROJECT", root / "pyproject.toml"),
                mock.patch.object(release, "CITATION", root / "CITATION.cff"),
                mock.patch.object(release, "INIT", root / "src/evicortex/__init__.py"),
            ):
                release.prepare("9.8.7", "2030-01-02")
                self.assertEqual(release.check("v9.8.7"), "9.8.7")
                citation = (root / "CITATION.cff").read_text(encoding="utf-8")
            self.assertIn('date-released: "2030-01-02"', citation)
            self.assertIn("version: 9.8.7", citation)

    def test_mismatch_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            citation = Path(tmp) / "CITATION.cff"
            text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
            citation.write_text(text.replace(f"version: {release.check()}", "version: 0.0.1"), encoding="utf-8")
            with mock.patch.object(release, "CITATION", citation), self.assertRaises(release.MetadataError):
                release.check()


if __name__ == "__main__":
    unittest.main()
