"""Ultralytics OpenVINO XML compatibility tests."""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from infra import yolo_compat


class YoloCompatTest(unittest.TestCase):
    def test_xml_requires_sibling_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            xml = Path(tmp) / "best.xml"
            xml.write_bytes(b"xml")
            self.assertFalse(yolo_compat.is_openvino_xml(xml))
            (Path(tmp) / "best.bin").write_bytes(b"bin")
            self.assertTrue(yolo_compat.is_openvino_xml(xml))

    def test_patch_selects_openvino_and_delegates_other_formats(self):
        ultralytics = types.ModuleType("ultralytics")
        ultralytics.__path__ = []
        nn = types.ModuleType("ultralytics.nn")
        nn.__path__ = []
        backend_module = types.ModuleType("ultralytics.nn.autobackend")

        class AutoBackend:
            @staticmethod
            def _model_type(path, dnn=False):
                return "original"

        backend_module.AutoBackend = AutoBackend
        modules = {
            "ultralytics": ultralytics,
            "ultralytics.nn": nn,
            "ultralytics.nn.autobackend": backend_module,
        }
        with tempfile.TemporaryDirectory() as tmp:
            xml = Path(tmp) / "best.xml"
            xml.write_bytes(b"xml")
            (Path(tmp) / "best.bin").write_bytes(b"bin")
            with patch.dict(sys.modules, modules):
                patched = yolo_compat.enable_xml_openvino_support()
            self.assertIs(patched, AutoBackend)
            self.assertEqual(AutoBackend._model_type(str(xml)), "openvino")
            self.assertEqual(AutoBackend._model_type("best.pt"), "original")
            self.assertTrue(getattr(AutoBackend, yolo_compat._FLAG, False))


if __name__ == "__main__":
    unittest.main()
