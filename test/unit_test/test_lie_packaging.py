"""打包版测谎加载与取证顺序的回归测试。"""
import ast
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
DATA_TMP = tempfile.TemporaryDirectory()
os.environ["TIMESAVER_DATA_DIR"] = DATA_TMP.name
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT / "scripts" / "packaging"))

from runtime import lie
import build_exe


class LiePackagingTest(unittest.TestCase):
    def test_lie_flags_uses_runtime_directory_as_add_data_target(self):
        flags = build_exe.lie_flags()
        self.assertEqual(flags[0], "--add-data")
        src, dest = flags[1].rsplit(os.pathsep, 1)
        self.assertEqual(Path(src).name, "lie_track_core.py")
        self.assertEqual(dest, os.path.join("webui", "runtime"))

    def test_load_track_core_does_not_use_source_file_loader(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "lie_track_core.py"
            source.write_text("VALUE = 'loaded'\n", encoding="utf-8")
            with (
                patch.object(lie, "TRACK_CORE", source),
                patch.object(importlib.util, "spec_from_file_location",
                             side_effect=AssertionError("不该走 SourceFileLoader")),
            ):
                mod = lie._load_track_core()
            self.assertEqual(mod.VALUE, "loaded")
            self.assertFalse((Path(td) / "__pycache__").exists())

    def test_frame_saving_defaults_to_off(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.object(lie, "CONF_FILE", Path(td) / "lieconf.json"):
                self.assertFalse(lie._load_cfg()["save_frames"])

    def test_debug_replay_can_save_frames_when_enabled(self):
        with (
            patch.dict(lie._state, {"save_frames": True}),
            patch.object(lie, "_debug_replay_active", return_value=True),
        ):
            self.assertTrue(lie._save_frames_allowed())

    def test_set_config_keeps_frame_saving_in_debug_replay(self):
        with (
            patch.object(lie, "_debug_replay_active", return_value=True),
            patch.object(lie, "save_cfg"),
            patch.object(lie, "status", return_value={"save_frames": True}),
            patch.dict(lie._state, {"save_frames": False}),
        ):
            lie.set_config({"save_frames": True})
            self.assertTrue(lie._state["save_frames"])

    def test_recorder_starts_before_core_and_model_load(self):
        source = Path(lie.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        loop = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "_track_loop")

        def line_of(predicate):
            matches = [node.lineno for node in ast.walk(loop)
                       if isinstance(node, ast.Call) and predicate(node)]
            self.assertTrue(matches)
            return min(matches)

        recorder_ctor = line_of(lambda node:
            isinstance(node.func, ast.Name) and node.func.id == "_FrameRecorder")
        recorder_start = line_of(lambda node:
            isinstance(node.func, ast.Attribute) and node.func.attr == "start"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "recorder")
        core_load = line_of(lambda node:
            isinstance(node.func, ast.Name) and node.func.id == "_load_track_core")
        model_load = line_of(lambda node:
            isinstance(node.func, ast.Name) and node.func.id == "_load_model")

        self.assertLess(recorder_ctor, core_load)
        self.assertLess(recorder_start, core_load)
        self.assertLess(recorder_start, model_load)


if __name__ == "__main__":
    unittest.main()
