"""测谎模型自动发现的单元测试。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_TMP = tempfile.TemporaryDirectory()
os.environ["TIMESAVER_DATA_DIR"] = DATA_TMP.name
sys.path.insert(0, str(ROOT / "webui"))

from runtime import lie


def descriptor(identifier, label, device, directory, model_path, order):
    directory_path = Path(DATA_TMP.name) / "models" / "lie_detector" / directory
    target = directory_path / model_path if model_path else directory_path
    return {
        "id": identifier,
        "label": label,
        "description": label + " 描述",
        "path": str(target),
        "dir": target.relative_to(Path(DATA_TMP.name) / "models").as_posix(),
        "runtime": "openvino" if device in ("cpu", "xpu") else "pytorch",
        "device": device,
        "imgsz": 640,
        "conf": None,
        "order": order,
        "default": identifier == "cpu",
        "available": True,
        "descriptor": "models/lie_detector/" + identifier + "/model.json",
        "source": DATA_TMP.name,
    }


MODELS = [
    descriptor("amd_gpu", "AMD 显卡", "dml", "amd_gpu", "best.pt", 10),
    descriptor("nvidia_gpu", "英伟达显卡", "0", "nvidia_gpu", "best.pt", 20),
    descriptor("cpu", "纯 CPU", "cpu", "cpu", "best.xml", 30),
    descriptor("intel_gpu", "英特尔 GPU", "xpu", "intel_gpu", "best.xml", 40),
]


class LieModelModeTest(unittest.TestCase):
    def setUp(self):
        discover = patch.object(lie.model_catalog, "discover", return_value=list(MODELS))
        discover.start()
        self.addCleanup(discover.stop)
        state = patch.dict(lie._state, {
            "model_mode": "cpu",
            "running": False,
            "error": "",
        })
        state.start()
        self.addCleanup(state.stop)
        save = patch.object(lie, "save_cfg")
        save.start()
        self.addCleanup(save.stop)
        lie.refresh_models(force=True)
        lie._models.clear()
        lie._model_devices.clear()

    def test_discovered_modes_are_exposed_in_order(self):
        self.assertEqual(
            list(lie.LIE_MODES),
            ["amd_gpu", "nvidia_gpu", "cpu", "intel_gpu"],
        )
        self.assertEqual(lie.LIE_MODES["amd_gpu"]["device"], "dml")
        self.assertEqual(lie.LIE_MODES["nvidia_gpu"]["device"], "0")
        self.assertEqual(lie.LIE_MODES["cpu"]["device"], "cpu")
        self.assertEqual(lie.LIE_MODES["intel_gpu"]["device"], "xpu")

    def test_set_config_persists_mode_and_exposes_it_in_status(self):
        result = lie.set_config({"model_mode": "intel_gpu"})
        self.assertEqual(result["model_mode"], "intel_gpu")
        self.assertEqual(lie._state["model_mode"], "intel_gpu")
        lie.save_cfg.assert_called_once()
        status = lie.status()
        self.assertEqual(status["model_mode"], "intel_gpu")
        self.assertEqual(
            [item["key"] for item in status["model_modes"]],
            ["amd_gpu", "nvidia_gpu", "cpu", "intel_gpu"],
        )
        self.assertEqual(
            status["model_path"],
            str(Path(lie.LIE_MODES["intel_gpu"]["path"])),
        )

    def test_missing_models_do_not_break_profile_switch(self):
        with patch.object(lie.model_catalog, "discover", return_value=[]):
            lie.refresh_models(force=True)
            lie.invalidate_model()
            status = lie.status()
        self.assertEqual(lie.LIE_MODES, {})
        self.assertEqual(status["model_modes"], [])
        self.assertFalse(status["weights_ok"])

    def test_unknown_mode_is_rejected(self):
        result = lie.set_config({"model_mode": "cpu_int8"})
        self.assertIn("未知", result["error"])
        self.assertEqual(lie._state["model_mode"], "cpu")
        lie.save_cfg.assert_not_called()

    def test_running_tracker_rejects_mode_change(self):
        with patch.dict(lie._state, {"running": True}):
            result = lie.set_config({"model_mode": "nvidia_gpu"})
        self.assertIn("运行中不能切换", result["error"])
        self.assertEqual(lie._state["model_mode"], "cpu")
        lie.save_cfg.assert_not_called()

    def test_load_model_uses_selected_openvino_xml_and_task(self):
        model = object()
        fake_yolo = Mock(return_value=model)
        fake_path = Path(lie.LIE_MODES["intel_gpu"]["path"])
        fake_path.parent.mkdir(parents=True, exist_ok=True)
        fake_path.write_bytes(b"xml")
        with (
            patch.dict(lie._state, {"model_mode": "intel_gpu"}),
            patch.object(lie, "resolve_model_device", return_value="xpu"),
            patch("ultralytics.YOLO", fake_yolo),
        ):
            loaded = lie._load_model()
        self.assertIs(loaded, model)
        self.assertEqual(fake_path.name, "best.xml")
        fake_yolo.assert_called_once_with(str(fake_path), task="detect")

    def test_predict_uses_resolved_device_instead_of_track_core_constant(self):
        fake_model = Mock()
        fake_model.predict.return_value = [object()]
        core = SimpleNamespace(MODEL_IMGSZ=640)
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        with (
            patch.object(lie, "_load_model", return_value=fake_model),
            patch.object(lie, "resolve_model_device", return_value="xpu") as resolve,
        ):
            lie._predict_lie(core, frame, 0.5)
        resolve.assert_called_once_with()
        kwargs = fake_model.predict.call_args.kwargs
        self.assertEqual(kwargs["device"], "xpu")
        self.assertEqual(kwargs["imgsz"], 640)
        self.assertEqual(kwargs["conf"], 0.5)


if __name__ == "__main__":
    unittest.main()