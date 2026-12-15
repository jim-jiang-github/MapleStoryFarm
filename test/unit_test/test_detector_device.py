"""detect.resolve_device 的设备解析测试。"""
import ast
import sys
import types
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "webui" / "vision" / "detector.py"
TEXT = SRC.read_text(encoding="utf-8")
TREE = ast.parse(TEXT)


def load_resolve_device(modes):
    resolve_src = None
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_device":
            resolve_src = ast.get_source_segment(TEXT, node)
            break
    if resolve_src is None:
        raise AssertionError("detector.py 缺少 resolve_device")
    namespace = {"MODES": modes, "refresh_models": lambda: None}
    exec(compile(resolve_src, str(SRC), "exec"), namespace)
    return namespace["resolve_device"]


class DetectorDeviceTests(unittest.TestCase):
    def setUp(self):
        self.modes = {
            "cpu": {"device": "cpu"},
            "cpu_fast": {"device": "cpu"},
            "intel_gpu": {"device": "xpu"},
            "amd_gpu": {"device": "dml"},
        }

    def test_openvino_modes_use_current_device_names(self):
        resolve_device = load_resolve_device(self.modes)
        self.assertEqual(resolve_device("cpu"), "cpu")
        self.assertEqual(resolve_device("cpu_fast"), "cpu")

    def test_unknown_mode_has_clear_error(self):
        resolve_device = load_resolve_device(self.modes)
        with self.assertRaisesRegex(RuntimeError, "未找到模型配置"):
            resolve_device("missing")

    def test_intel_gpu_validation_still_rejects_missing_gpu(self):
        resolve_device = load_resolve_device(self.modes)
        old = sys.modules.get("openvino")
        sys.modules["openvino"] = types.SimpleNamespace(
            Core=lambda: types.SimpleNamespace(available_devices=["CPU"])
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "需要 OpenVINO GPU"):
                resolve_device("intel_gpu")
        finally:
            if old is None:
                sys.modules.pop("openvino", None)
            else:
                sys.modules["openvino"] = old


if __name__ == "__main__":
    unittest.main()