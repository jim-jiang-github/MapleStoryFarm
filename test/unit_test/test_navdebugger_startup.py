# -*- coding: utf-8 -*-
"""导航调试接口在服务尚未绑定抓屏器时必须安全返回。"""

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))
_TMP_DATA = tempfile.TemporaryDirectory(prefix="msf-nav-startup-")
os.environ.setdefault("MAPLE_DATA_DIR", _TMP_DATA.name)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from navui import debugger as navdebug  # noqa: E402


class NavDebuggerStartupTests(unittest.TestCase):
    def _unbound_debugger(self):
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.lock = threading.RLock()
        dbg.grabber = None
        dbg.nav = object()
        dbg.hwnd = 1
        dbg.err = ""
        dbg.last_beat = 0.0
        dbg._navdbg_page_t = 0.0
        dbg.setup_ready = Mock(return_value=(True, ""))
        dbg._build_nav = Mock()
        return dbg

    def test_ensure_does_not_initialize_navigation_without_grabber(self):
        dbg = self._unbound_debugger()

        self.assertFalse(dbg.ensure())
        dbg.setup_ready.assert_not_called()
        dbg._build_nav.assert_not_called()

    def test_navdbg_polling_routes_return_safely_before_navigation_starts(self):
        dbg = self._unbound_debugger()
        app = FastAPI()
        app.include_router(navdebug.router)

        with patch.object(navdebug, "dbg", dbg), \
             patch.object(navdebug, "HEADLESS", True), \
             patch.object(navdebug, "NO_ADMIN", False):
            with TestClient(app) as client:
                for path in (
                    "/api/navdbg/mini_dot",
                    "/api/navdbg/hud_mini",
                    "/api/navdbg/frame?raw=1",
                ):
                    with self.subTest(path=path):
                        response = client.get(path)
                        self.assertEqual(response.status_code, 200)
                        if path == "/api/navdbg/mini_dot":
                            self.assertEqual(response.json(), {"ok": False})
                        else:
                            self.assertEqual(response.content, b"")

        dbg._build_nav.assert_not_called()


if __name__ == "__main__":
    unittest.main()