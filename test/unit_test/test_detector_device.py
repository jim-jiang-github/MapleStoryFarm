import ast
import sys
import types
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "webui" / "vision" / "detector.py"
TEXT = SRC.read_text(encoding="utf-8")
TREE = ast.parse(TEXT)


def load_definitions():
    modes_src = None
    resolve_src = None
    for node in TREE.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MODES":
                    modes_src = ast.get_source_segment(TEXT, node)
        elif isinstance(node, ast.FunctionDef) and node.name == "resolve_device":
            resolve_src = ast.get_source_segment(TEXT, node)
    if modes_src is None or resolve_src is None:
        raise AssertionError("detector.py 缺少 MODES 或 resolve_device")
    namespace = {"DETECT_CONF": 0.85}
    exec(compile(modes_src, str(SRC), "exec"), namespace)
    modes = namespace["MODES"]
    exec(compile(resolve_src, str(SRC), "exec"), namespace)
    return modes, namespace["resolve_device"]


class DetectorDeviceTests(unittest.TestCase):
    def test_openvino_modes_use_current_device_names(self):
        modes, resolve_device = load_definitions()
        self.assertEqual(modes["cpu"]["device"], "cpu")
        self.assertEqual(modes["intel_gpu"]["device"], "xpu")
        self.assertEqual(resolve_device("cpu"), "cpu")

    def test_intel_gpu_validation_still_rejects_missing_gpu(self):
        _, resolve_device = load_definitions()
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
