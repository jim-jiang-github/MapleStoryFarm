# -*- coding: utf-8 -*-
"""后台服务托盘控制和打包占用检测的回归测试。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
DATA_TMP = tempfile.TemporaryDirectory()
import os
os.environ.setdefault("TIMESAVER_DATA_DIR", DATA_TMP.name)
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT / "scripts" / "packaging"))

from infra import tray  # noqa: E402
import build_exe  # noqa: E402


class TrayControlTest(unittest.TestCase):
    def test_open_webui_menu_item(self):
        opened = []
        tray_service = tray.ServiceTray(
            "http://127.0.0.1:8765",
            lambda: self.fail("打开 WebUI 不应退出服务"),
            open_browser=opened.append,
        )
        tray_service._dispatch_command(tray.ID_OPEN)
        self.assertEqual(opened, ["http://127.0.0.1:8765"])

    def test_quit_menu_item_requests_exit(self):
        exits = []
        tray_service = tray.ServiceTray(
            "http://127.0.0.1:8765",
            lambda: exits.append(True),
            open_browser=lambda _url: self.fail("退出时不应打开浏览器"),
        )
        tray_service._dispatch_command(tray.ID_QUIT)
        self.assertEqual(exits, [True])

    def test_server_wires_tray_quit_to_graceful_shutdown(self):
        source = (ROOT / "webui" / "server.py").read_text(encoding="utf-8")
        self.assertIn("ServiceTray(local, quit_from_tray", source)
        self.assertIn("server.should_exit = True", source)
        self.assertIn("tray.stop()", source)
        self.assertIn("launcher.launch_mode_from_argv() != launcher.CHOOSER", source)


class PackagingGuardTest(unittest.TestCase):
    def test_server_and_start_script_only_open_browser_when_requested(self):
        source = (ROOT / "webui" / "server.py").read_text(encoding="utf-8")
        self.assertIn('want_open = "--open" in sys.argv', source)
        self.assertNotIn('getattr(sys, "frozen", False) and not mode_restart', source)

        start_script = (ROOT / "start.bat").read_text(encoding="utf-8")
        self.assertIn('"webui\\server.py" %*', start_script)
        self.assertNotIn('"webui\\server.py" --open %*', start_script)

    def test_running_old_version_is_reported_before_rename(self):
        with (
            patch.object(build_exe, "DIST", ROOT / "dist"),
            patch.object(Path, "exists", return_value=True),
            patch.object(
                build_exe, "_running_processes_under",
                return_value=[(42428, "TimeSaver.exe", "TimeSaver.exe --open")],
            ),
        ):
            with self.assertRaises(SystemExit) as error:
                build_exe.prepare_dist()
        self.assertIn("PID 42428", str(error.exception))
        self.assertIn("关闭浏览器页面不会结束它", str(error.exception))

    def test_unknown_lock_is_reported_without_traceback(self):
        with (
            patch.object(build_exe, "DIST", ROOT / "dist"),
            patch.object(Path, "exists", return_value=True),
            patch.object(build_exe, "_running_processes_under", return_value=[]),
            patch.object(Path, "rename", side_effect=PermissionError(13, "locked")),
        ):
            with self.assertRaises(SystemExit) as error:
                build_exe.prepare_dist()
        self.assertIn("其他程序占用", str(error.exception))


if __name__ == "__main__":
    unittest.main()
