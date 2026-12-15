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
sys.path.insert(0, str(ROOT / "scripts" / "packaging"))

DATA_TMP = tempfile.TemporaryDirectory()
os.environ["MAPLE_DATA_DIR"] = DATA_TMP.name

from infra import paths as apppaths
from infra import resources
import build_resources


def write_descriptor(directory, payload):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.json").write_text(
        __import__("json").dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


class ResourcePackTest(unittest.TestCase):
    def _fake_project(self, root):
        models = root / "models"
        gpu = models / "monster_detector" / "amd_nvidia_gpu"
        cpu = models / "monster_detector" / "cpu_int8"
        cpu_fast = models / "monster_detector" / "cpu_fast"
        intel = models / "monster_detector" / "intel_gpu_fp16"
        lie_gpu = models / "lie_detector" / "amd_nvidia_gpu"
        lie_cpu = models / "lie_detector" / "cpu_int8"
        lie_intel = models / "lie_detector" / "intel_gpu_fp16"
        for directory in (gpu, cpu, cpu_fast, intel, lie_gpu, lie_cpu, lie_intel,
                          models / "monster_species"):
            directory.mkdir(parents=True)
        (gpu / "best.pt").write_bytes(b"pt")
        for directory, tag in ((cpu, "int8"), (cpu_fast, "int8-fast"), (intel, "fp16"),
                               (lie_cpu, "lie-cpu"), (lie_intel, "lie-intel")):
            ov = directory / "best_openvino_model"
            ov.mkdir(parents=True)
            (ov / "best.xml").write_text(tag, encoding="utf-8")
            (ov / "best.bin").write_bytes(b"bin")
            (ov / "metadata.yaml").write_text("task: detect", encoding="utf-8")
        (lie_gpu / "best.pt").write_bytes(b"lie")
        monster_descriptors = (
            ("amd_gpu", "../amd_nvidia_gpu/best.pt", "dml"),
            ("nvidia_gpu", "../amd_nvidia_gpu/best.pt", "0"),
            ("cpu", "../cpu_int8/best_openvino_model", "cpu"),
            ("cpu_fast", "../cpu_fast/best_openvino_model", "cpu"),
            ("intel_gpu", "../intel_gpu_fp16/best_openvino_model", "xpu"),
        )
        for identifier, path, device in monster_descriptors:
            write_descriptor(models / "monster_detector" / identifier, {
                "id": identifier, "label": identifier, "path": path, "device": device,
                "imgsz": [736, 736], "order": 10, "default": identifier == "cpu",
            })
        lie_descriptors = (
            ("amd_gpu", "../amd_nvidia_gpu/best.pt", "dml"),
            ("nvidia_gpu", "../amd_nvidia_gpu/best.pt", "0"),
            ("cpu", "../cpu_int8/best_openvino_model", "cpu"),
            ("intel_gpu", "../intel_gpu_fp16/best_openvino_model", "xpu"),
        )
        for identifier, path, device in lie_descriptors:
            write_descriptor(models / "lie_detector" / identifier, {
                "id": identifier, "label": identifier, "path": path, "device": device,
                "imgsz": 640, "order": 10, "default": identifier == "cpu",
            })
        species = models / "monster_species"
        (species / "catalog.json").write_text("{}", encoding="utf-8")
        (species / "prototypes.npy").write_bytes(b"npy")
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
            self.assertIn("models/monster_detector/amd_nvidia_gpu/best.pt", names)
            self.assertIn("models/monster_detector/cpu_int8/best_openvino_model/best.xml", names)
            self.assertIn("models/monster_detector/cpu_fast/best_openvino_model/best.xml", names)
            self.assertIn("models/monster_detector/intel_gpu_fp16/best_openvino_model/best.xml", names)
            self.assertIn("models/lie_detector/amd_nvidia_gpu/best.pt", names)
            self.assertIn("models/lie_detector/cpu_int8/best_openvino_model/best.xml", names)
            self.assertIn("models/lie_detector/intel_gpu_fp16/best_openvino_model/best.xml", names)
            self.assertIn("mapdata/001000000/annotations.json", names)
            self.assertNotIn("mapdata/other.txt", names)

    def test_import_zip_installs_models_and_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                archive.writestr("manifest.json", "{}")
                archive.writestr("models/", b"")
                archive.writestr("mapdata/", b"")
                archive.writestr(
                    "models/monster_detector/amd_nvidia_gpu/best.pt", b"new-pt"
                )
                archive.writestr(
                    "models/monster_detector/cpu_int8/best_openvino_model/best.xml", "new"
                )
                archive.writestr("mapdata/001000000/annotations.json", "{}")
            buf.seek(0)
            with patch.object(apppaths, "RESOURCE_ROOT", target):
                installed = resources.import_zip(buf)
                self.assertEqual(installed["models"], ["monster_detector/"])
                self.assertEqual(installed["mapdata"], ["001000000/"])
                self.assertEqual(
                    (target / "models" / "monster_detector" / "amd_nvidia_gpu" / "best.pt").read_bytes(),
                    b"new-pt",
                )
                self.assertTrue((target / "mapdata" / "001000000" / "annotations.json").is_file())
                self.assertEqual(
                    apppaths.model_dir("monster_detector/amd_nvidia_gpu/best.pt"),
                    str((target / "models" / "monster_detector" / "amd_nvidia_gpu" / "best.pt").resolve()),
                )
                self.assertEqual(
                    apppaths.model_dir("models/monster_detector/cpu_int8"),
                    str((target / "models" / "monster_detector" / "cpu_int8").resolve()),
                )

    def test_import_zip_accepts_resources_folder_layout_and_nested_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "resources"
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                archive.writestr("resources/", b"")
                archive.writestr("resources/models/", b"")
                archive.writestr(
                    "resources/models/monster_detector/amd_nvidia_gpu/best.pt", b"pt"
                )
                archive.writestr(
                    "resources/models/monster_detector/intel_gpu_fp16/best_openvino_model/best.xml",
                    "fp16",
                )
                archive.writestr(
                    "resources/models/lie_detector/amd_nvidia_gpu/best.pt", b"lie"
                )
                archive.writestr(
                    "resources/models/lie_detector/cpu_int8/best_openvino_model/best.xml", "lie-cpu"
                )
                archive.writestr(
                    "resources/models/lie_detector/intel_gpu_fp16/best_openvino_model/best.xml", "lie-intel"
                )
                archive.writestr(
                    "resources/mapdata/001000000/annotations.json",
                    "{}",
                )
            buf.seek(0)
            events = []
            with patch.object(apppaths, "RESOURCE_ROOT", target):
                installed = resources.import_zip(buf, lambda *event: events.append(event))
                self.assertEqual(
                    installed["models"],
                    ["lie_detector/", "monster_detector/"],
                )
                self.assertTrue(
                    (target / "models" / "lie_detector" / "amd_nvidia_gpu" / "best.pt").is_file()
                )
                self.assertEqual(installed["mapdata"], ["001000000/"])
                self.assertEqual(
                    (target / "models" / "monster_detector" / "intel_gpu_fp16" / "best_openvino_model" / "best.xml").read_text(),
                    "fp16",
                )
                self.assertTrue(
                    (target / "mapdata" / "001000000" / "annotations.json").is_file()
                )
            stages = [event[0] for event in events]
            self.assertIn("inspect", stages)
            self.assertIn("extract", stages)
            self.assertIn("install", stages)
            extract = [(done, total) for stage, done, total in events if stage == "extract"]
            self.assertEqual(extract[0][0], 0)
            self.assertEqual(extract[-1][0], extract[-1][1])
            self.assertEqual([done for done, _total in extract], sorted(done for done, _total in extract))

    def test_import_route_accepts_resources_folder_and_reports_progress(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from web.routes import resources as resource_route

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "resources"
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                archive.writestr(
                    "resources/models/monster_detector/amd_nvidia_gpu/best.pt", b"pt"
                )
                archive.writestr(
                    "resources/mapdata/001000000/annotations.json",
                    "{}",
                )
            payload = buf.getvalue()
            events = []
            original_import = resources.import_zip

            def tracked_import(fileobj, progress=None):
                def relay(stage, done, total):
                    events.append((stage, done, total))
                    if progress is not None:
                        progress(stage, done, total)
                return original_import(fileobj, relay)

            app = FastAPI()
            app.include_router(resource_route.router)
            with patch.object(apppaths, "RESOURCE_ROOT", target), \
                 patch.object(resource_route.detector, "invalidate_models"), \
                 patch.object(resources, "import_zip", side_effect=tracked_import):
                with TestClient(app) as client:
                    before = client.get("/api/resources/import-progress")
                    response = client.post(
                        "/api/resources/import",
                        files={"file": ("resources.zip", payload, "application/zip")},
                    )
                    after = client.get("/api/resources/import-progress")

            self.assertEqual(before.status_code, 200)
            self.assertEqual(before.json()["stage"], "idle")
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["ok"])
            self.assertIn("extract", [stage for stage, _done, _total in events])
            self.assertEqual(after.json()["active"], False)
            self.assertEqual(after.json()["stage"], "done")
            self.assertEqual(after.json()["percent"], 100)

    def test_imported_model_falls_back_to_legacy_data_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            legacy = target / "resources" / "models"
            legacy.mkdir(parents=True)
            old = legacy / "monster_detector" / "amd_nvidia_gpu" / "best.pt"
            old.parent.mkdir(parents=True)
            old.write_bytes(b"old")
            with patch.object(apppaths, "RESOURCE_ROOT", target), \
                 patch.object(apppaths, "LEGACY_RESOURCE_ROOT", target / "resources"):
                self.assertEqual(
                    apppaths.model_dir("monster_detector/amd_nvidia_gpu/best.pt"),
                    str(old.resolve()),
                )

    def _complete_resource_root(self, root):
        models = root / "models"
        monster_model = models / "monster_detector" / "cpu" / "best_openvino_model"
        monster_model.mkdir(parents=True)
        (monster_model / "best.xml").write_bytes(b"xml")
        (monster_model / "best.bin").write_bytes(b"bin")
        write_descriptor(models / "monster_detector" / "cpu", {
            "id": "cpu", "label": "CPU", "path": "best_openvino_model",
            "device": "cpu", "imgsz": [736, 736], "default": True,
        })
        lie_model = models / "lie_detector" / "cpu" / "best_openvino_model"
        lie_model.mkdir(parents=True)
        (lie_model / "best.xml").write_bytes(b"xml")
        (lie_model / "best.bin").write_bytes(b"bin")
        write_descriptor(models / "lie_detector" / "cpu", {
            "id": "cpu", "label": "CPU", "path": "best_openvino_model",
            "device": "cpu", "imgsz": 640, "default": True,
        })
        for relative, _label in resources.REQUIRED_FILES:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"resource")
        mapdir = root / "mapdata" / "001000000"
        mapdir.mkdir(parents=True)
        (mapdir / "annotations.json").write_text("{}", encoding="utf-8")
        (mapdir / "minimap.png").write_bytes(b"png")
        (mapdir / "fullmap.png").write_bytes(b"png")
        return root

    def test_validate_checks_runtime_files_and_mapdata(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._complete_resource_root(Path(tmp) / "resources")
            legacy = Path(tmp) / "legacy"
            with patch.object(apppaths, "RESOURCE_ROOT", target), \
                 patch.object(apppaths, "LEGACY_RESOURCE_ROOT", legacy):
                result = resources.validate()
                self.assertTrue(result["ready"], result["issues"])
                self.assertEqual(result["missing"], [])
                self.assertTrue(all(result["references"]["models"].values()))
                self.assertTrue(result["references"]["mapdata"]["loaded"])

    def test_validate_reports_missing_model_and_maps(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = self._complete_resource_root(Path(tmp) / "resources")
            legacy = Path(tmp) / "legacy"
            (target / "models" / "lie_detector" / "cpu" / "best_openvino_model" / "best.bin").unlink()
            (target / "models" / "monster_detector" / "cpu" / "best_openvino_model" / "best.bin").unlink()
            for path in (target / "mapdata").iterdir():
                if path.is_dir():
                    (path / "annotations.json").unlink()
            with patch.object(apppaths, "RESOURCE_ROOT", target), \
                 patch.object(apppaths, "LEGACY_RESOURCE_ROOT", legacy):
                result = resources.validate()
                self.assertFalse(result["ready"])
                self.assertIn(
                    "models/lie_detector/cpu/model.json",
                    result["missing"],
                )
                self.assertIn("models/monster_detector/cpu/model.json", result["missing"])
                self.assertTrue(any(item.startswith("mapdata/") for item in result["missing"]))

    def test_import_zip_rejects_traversal_and_unknown_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            for name in (
                "models/../evil.txt",
                "scripts/run.py",
                "resources/../evil.txt",
                "resources/scripts/run.py",
            ):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as archive:
                    archive.writestr(name, b"bad")
                buf.seek(0)
                with patch.object(apppaths, "RESOURCE_ROOT", target):
                    with self.assertRaises(ValueError):
                        resources.import_zip(buf)


if __name__ == "__main__":
    unittest.main()
