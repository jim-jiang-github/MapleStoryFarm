"""model.json 自动发现规则的单元测试。"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_TMP = tempfile.TemporaryDirectory()
os.environ["TIMESAVER_DATA_DIR"] = DATA_TMP.name
sys.path.insert(0, str(ROOT / "webui"))

from infra import model_catalog


def write_descriptor(directory, payload):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


class ModelCatalogTest(unittest.TestCase):
    def setUp(self):
        model_catalog.refresh()

    def test_discovers_descriptors_and_resolves_shared_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weight = root / "models" / "monster_detector" / "shared" / "best.pt"
            weight.parent.mkdir(parents=True)
            weight.write_bytes(b"pt")
            write_descriptor(root / "models" / "monster_detector" / "fast", {
                "id": "fast", "label": "速度档", "description": "384x672",
                "path": "../shared/best.pt", "device": "cpu", "imgsz": [384, 672],
                "order": 20, "default": True,
            })
            write_descriptor(root / "models" / "monster_detector" / "slow", {
                "id": "slow", "label": "标准档", "path": "../shared/best.pt",
                "device": "dml", "order": 10,
            })
            entries = model_catalog.discover("monster_detector", roots=(root,))
            self.assertEqual([entry["id"] for entry in entries], ["slow", "fast"])
            self.assertEqual(entries[0]["dir"], "monster_detector/shared/best.pt")
            self.assertEqual(entries[0]["path"], str(weight))
            self.assertTrue(entries[0]["available"])
            self.assertEqual(entries[1]["imgsz"], (384, 672))
            self.assertEqual(model_catalog.default_id(entries, preferred="slow"), "slow")
            self.assertEqual(model_catalog.default_id(entries, preferred="missing"), "fast")

    def test_skips_invalid_descriptor_and_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "models" / "lie_detector"
            write_descriptor(base / "bad", {
                "id": "bad", "label": "bad", "path": "../../../outside/best.pt",
                "device": "cpu",
            })
            (base / "broken").mkdir(parents=True)
            (base / "broken" / "model.json").write_text("{", encoding="utf-8")
            self.assertEqual(model_catalog.discover("lie_detector", roots=(root,)), [])

    def test_openvino_directory_requires_xml_and_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "models" / "lie_detector"
            model_dir = base / "shared" / "best_openvino_model"
            model_dir.mkdir(parents=True)
            (model_dir / "best.xml").write_bytes(b"xml")
            write_descriptor(base / "cpu", {
                "id": "cpu", "label": "CPU", "path": "../shared/best_openvino_model",
                "device": "cpu", "runtime": "openvino",
            })
            entries = model_catalog.discover("lie_detector", roots=(root,))
            self.assertFalse(entries[0]["available"])
            (model_dir / "best.bin").write_bytes(b"bin")
            model_catalog.refresh()
            entries = model_catalog.discover("lie_detector", roots=(root,))
            self.assertTrue(entries[0]["available"])
            self.assertEqual(entries[0]["runtime"], "openvino")
            mode = model_catalog.as_modes(entries)["cpu"]
            self.assertEqual(
                model_catalog.runtime_path(mode),
                model_dir / "best.xml",
            )

    def test_openvino_xml_descriptor_requires_companion_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "models" / "lie_detector" / "cpu"
            base.mkdir(parents=True)
            xml = base / "best.xml"
            xml.write_bytes(b"xml")
            write_descriptor(base, {
                "id": "cpu", "label": "CPU", "path": "best.xml",
                "device": "cpu", "runtime": "openvino",
            })
            entries = model_catalog.discover("lie_detector", roots=(root,))
            self.assertFalse(entries[0]["available"])
            (base / "best.bin").write_bytes(b"bin")
            model_catalog.refresh()
            entries = model_catalog.discover("lie_detector", roots=(root,))
            self.assertTrue(entries[0]["available"])
            self.assertEqual(entries[0]["path"], str(xml))
            self.assertEqual(entries[0]["dir"], "lie_detector/cpu/best.xml")
            mode = model_catalog.as_modes(entries)["cpu"]
            self.assertEqual(model_catalog.runtime_path(mode), xml)


if __name__ == "__main__":
    unittest.main()