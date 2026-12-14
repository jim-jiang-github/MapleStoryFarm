# -*- coding: utf-8 -*-
"""Resource pack build/import regression tests."""
import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT / "packaging"))

DATA_TMP = tempfile.TemporaryDirectory()
os.environ["MAPLE_DATA_DIR"] = DATA_TMP.name

from infra import paths as apppaths
from infra import resources
import build_resources


class ResourcePackTest(unittest.TestCase):
    def _fake_project(self, root):
        models = root / "models"
        int8 = models / "best_int8_openvino_model"
        fp16 = models / "best_fp16_openvino_model"
        int8.mkdir(parents=True)
        fp16.mkdir(parents=True)
        (models / "best.pt").write_bytes(b"pt")
        (models / "best_ft3.pt").write_bytes(b"lie")
        (int8 / "best.xml").write_text("int8", encoding="utf-8")
        (fp16 / "best.xml").write_text("fp16", encoding="utf-8")
        mapdir = root / "mapdata" / "001000000"
        mapdir.mkdir(parents=True)
        (mapdir / "annotations.json").write_text("{}", encoding="utf-8")
        return root

    def test_build_resources_includes_only_expected_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fake_project(Path(tmp))
            output = root / "resources.zip"
            with patch.object(build_resources, "ROOT", root):
                build_resources.build(output)
            with zipfile.ZipFile(output) as archive:
                names = set(archive.namelist())
            self.assertIn("manifest.json", names)
            self.assertIn("models/best.pt", names)
            self.assertIn("models/best_ft3.pt", names)
            self.assertIn("models/best_int8_openvino_model/best.xml", names)
            self.assertIn("models/best_fp16_openvino_model/best.xml", names)
            self.assertIn("mapdata/001000000/annotations.json", names)
            self.assertNotIn("mapdata/other.txt", names)

    def test_import_zip_installs_models_and_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                archive.writestr("manifest.json", "{}")
                archive.writestr("models/best.pt", b"new-pt")
                archive.writestr("models/best_int8_openvino_model/best.xml", "new")
                archive.writestr("mapdata/001000000/annotations.json", "{}")
            buf.seek(0)
            with patch.object(apppaths, "RESOURCE_ROOT", target):
                installed = resources.import_zip(buf)
                self.assertEqual(installed["models"], ["best.pt", "best_int8_openvino_model/"])
                self.assertEqual(installed["mapdata"], ["001000000/"])
                self.assertEqual((target / "models" / "best.pt").read_bytes(), b"new-pt")
                self.assertTrue((target / "mapdata" / "001000000" / "annotations.json").is_file())
                self.assertEqual(apppaths.model_dir("best.pt"),
                                 str((target / "models" / "best.pt").resolve()))
                self.assertEqual(apppaths.model_dir("models/best.pt"),
                                 str((target / "models" / "best.pt").resolve()))
                self.assertEqual(
                    apppaths.model_dir("models/best_int8_openvino_model"),
                    str((target / "models" / "best_int8_openvino_model").resolve()),
                )

    def test_imported_model_falls_back_to_legacy_data_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            legacy = target / "resources" / "models"
            legacy.mkdir(parents=True)
            old = legacy / "best.pt"
            old.write_bytes(b"old")
            with patch.object(apppaths, "RESOURCE_ROOT", target), \
                 patch.object(apppaths, "LEGACY_RESOURCE_ROOT", target / "resources"):
                self.assertEqual(apppaths.model_dir("best.pt"), str(old.resolve()))

    def test_import_zip_rejects_traversal_and_unknown_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            for name in ("models/../evil.txt", "scripts/run.py"):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as archive:
                    archive.writestr(name, b"bad")
                buf.seek(0)
                with patch.object(apppaths, "RESOURCE_ROOT", target):
                    with self.assertRaises(ValueError):
                        resources.import_zip(buf)


if __name__ == "__main__":
    unittest.main()
