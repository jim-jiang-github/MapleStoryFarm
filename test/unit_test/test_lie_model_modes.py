"""测谎模型硬件模式选择的单元测试。"""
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
os.environ["MAPLE_DATA_DIR"] = DATA_TMP.name
sys.path.insert(0, str(ROOT / "webui"))

from runtime import lie


class LieModelModeTest(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(lie._state, {
            "model_mode": "cpu",
            "running": False,
            "error": "",
        })
        patcher.start()
        self.addCleanup(patcher.stop)
        save = patch.object(lie, "save_cfg")
        save.start()
        self.addCleanup(save.stop)
        lie._models.clear()
        lie._model_devices.clear()

    def test_four_modes_match_monster_detector_hardware_classes(self):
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
            lie.apppaths.model_dir("lie_detector/intel_gpu_fp16/best_openvino_model"),
        )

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

    def test_load_model_uses_selected_mode_path_and_task(self):
        model = object()
        fake_yolo = Mock(return_value=model)
        fake_path = Path(DATA_TMP.name) / "intel-model"
        fake_path.mkdir(parents=True, exist_ok=True)
        with (
            patch.dict(lie._state, {"model_mode": "intel_gpu"}),
            patch.object(lie, "_model_path", return_value=fake_path),
            patch.object(lie, "resolve_model_device", return_value="xpu"),
            patch("ultralytics.YOLO", fake_yolo),
        ):
            loaded = lie._load_model()
        self.assertIs(loaded, model)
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
