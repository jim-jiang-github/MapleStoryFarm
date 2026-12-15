from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
TRAY_SOURCE = ROOT / "webui" / "infra" / "tray.py"
SPEC = importlib.util.spec_from_file_location("maplestoryfarm_tray", TRAY_SOURCE)
tray = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tray)


class FakeMenuItem:
    def __init__(self, text, action):
        self.text = text
        self.action = action


class FakeIcon:
    def __init__(self, name, image, title, menu):
        self.name = name
        self.image = image
        self.title = title
        self.menu = menu
        self.started = False
        self.stopped = False

    def run_detached(self):
        self.started = True

    def stop(self):
        self.stopped = True


class TrayTest(unittest.TestCase):
    def test_tray_menu_opens_webui_and_exits_gracefully(self):
        pystray = types.ModuleType("pystray")
        pystray.Icon = FakeIcon
        pystray.MenuItem = FakeMenuItem
        pystray.Menu = lambda *items: items
        request_exit = Mock()

        with patch.dict(sys.modules, {"pystray": pystray}), patch.object(
            tray.webbrowser, "open"
        ) as open_browser:
            icon = tray.start("http://127.0.0.1:8765", request_exit)
            items = {item.text: item for item in icon.menu}

            items["打开 WebUI"].action(icon, items["打开 WebUI"])
            open_browser.assert_called_once_with("http://127.0.0.1:8765", new=0)

            items["退出"].action(icon, items["退出"])
            request_exit.assert_called_once_with()
            self.assertTrue(icon.stopped)
            self.assertTrue(icon.started)
            self.assertEqual(icon.image.size, (256, 256))


if __name__ == "__main__":
    unittest.main()
