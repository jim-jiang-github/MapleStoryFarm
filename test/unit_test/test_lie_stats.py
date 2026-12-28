"""测谎成功/失败次数按角色保存的单元测试。"""
import json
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

from infra import jsonstore, paths as apppaths, profiles
from runtime import lie


class LieStatsTest(unittest.TestCase):
    def test_new_profile_enables_all_lie_checks(self):
        root = Path(DATA_TMP.name)
        profile_id = profiles.create(root, "默认勾选角色")
        cfg_path = profiles.directory(root, profile_id) / "lieconf.json"
        self.assertEqual(jsonstore.read_json(cfg_path), {
            "auto": True,
            "save_frames": True,
            "stop_bot_on_fail": True,
            "alarm": True,
            "release_hotkey": "Ctrl+Alt+F12",
        })

    def test_stats_follow_the_active_profile(self):
        root = Path(DATA_TMP.name)
        other_id = profiles.create(root, "二号角色")
        default_dir = profiles.directory(root, "default")
        other_dir = profiles.directory(root, other_id)
        jsonstore.write_json(default_dir / "liestats.json",
                             {"success": 3, "failure": 1})
        jsonstore.write_json(other_dir / "liestats.json",
                             {"success": 0, "failure": 2})

        try:
            apppaths.activate_profile("default")
            with patch.object(lie, "invalidate_model"):
                lie.reload_profile()
            self.assertEqual(lie.status()["stats"], {"success": 3, "failure": 1})

            apppaths.activate_profile(other_id)
            with patch.object(lie, "invalidate_model"):
                lie.reload_profile()
            self.assertEqual(lie.status()["stats"], {"success": 0, "failure": 2})

            lie._record_outcome("success")
            self.assertEqual(
                jsonstore.read_json(other_dir / "liestats.json"),
                {"success": 1, "failure": 2},
            )
            lie._record_outcome("stopped")
            self.assertEqual(lie.status()["stats"], {"success": 1, "failure": 2})
        finally:
            apppaths.activate_profile("default")
            with patch.object(lie, "invalidate_model"):
                lie.reload_profile()


if __name__ == "__main__":
    unittest.main()
