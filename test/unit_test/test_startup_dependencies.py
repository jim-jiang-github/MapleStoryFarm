# -*- coding: utf-8 -*-
"""Startup smoke tests for the WebUI service."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INSTALL_SCRIPT = ROOT / "scripts" / "install_python.ps1"
ROUTE_DIR = ROOT / "webui" / "web" / "routes"
BUILD_EXE = ROOT / "scripts" / "packaging" / "build_exe.py"
BUILD_SIMULATOR = ROOT / "scripts" / "packaging" / "build_simulator.py"
sys.path.insert(0, str(ROOT / "scripts" / "packaging"))
import build_exe  # noqa: E402

DRY_RUN = r'''
import runpy
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "webui"))
sys.argv = [str(root / "webui" / "server.py"), "--open", "--debug-frames"]

import uvicorn
from infra import bootstrap

class FakeTimer:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        print("[dry] browser timer skipped")

def fake_popen(cmd, **kwargs):
    print("[dry] Popen " + " ".join(str(x) for x in cmd))
    return object()

def fake_uvicorn_run(self):
    print("[dry] uvicorn.Server.run")

bootstrap.stop_port_occupiers = lambda port: True
subprocess.Popen = fake_popen
uvicorn.Server.run = fake_uvicorn_run
threading.Timer = FakeTimer
webbrowser.open = lambda url: print("[dry] webbrowser.open " + url)

runpy.run_path(str(root / "webui" / "server.py"), run_name="__main__")
'''


class StartupDependencyTest(unittest.TestCase):
    def test_install_script_declares_multipart_for_upload_routes(self):
        script = INSTALL_SCRIPT.read_text(encoding="utf-8")
        route_sources = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted(ROUTE_DIR.glob("*.py"))
        )
        build_source = BUILD_EXE.read_text(encoding="utf-8")

        self.assertIn("UploadFile", route_sources)
        self.assertIn("multipart = 'python-multipart'", script)
        self.assertIn('"--collect-all", "multipart"', build_source)
        self.assertIn("websockets = 'websockets'", script)
        self.assertIn('"--collect-submodules", "websockets"', build_source)

    def test_simulator_drag_drop_dependency_is_installed_and_bundled(self):
        install_script = INSTALL_SCRIPT.read_text(encoding="utf-8")
        simulator_source = (ROOT / "tools" / "input_simulator.py").read_text(encoding="utf-8")
        build_script = BUILD_SIMULATOR.read_text(encoding="utf-8")

        self.assertIn("tkinterdnd2 = 'tkinterdnd2'", install_script)
        self.assertIn("from tkinterdnd2 import DND_FILES, TkinterDnD", simulator_source)
        self.assertIn('"--hidden-import", "tkinterdnd2"', build_script)

    def test_onedir_build_packages_the_simulator_beside_the_service(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            app_dir = root / "TimeSaver"
            simulator_dir = root / "TimeSaverSimulator"
            app_dir.mkdir()
            simulator_dir.mkdir()
            (simulator_dir / "TimeSaverSimulator.exe").write_bytes(b"exe")
            (simulator_dir / "_internal").mkdir()
            (simulator_dir / "_internal" / "runtime.dll").write_bytes(b"dll")

            packaged = build_exe.package_simulator(app_dir, simulator_dir)

            self.assertEqual(
                (packaged / "TimeSaverSimulator.exe").read_bytes(), b"exe")
            self.assertEqual(
                (packaged / "_internal" / "runtime.dll").read_bytes(), b"dll")

        build_source = BUILD_EXE.read_text(encoding="utf-8")
        self.assertIn("ensure_simulator(force=clean)", build_source)
        self.assertIn("package_simulator(out)", build_source)

    def test_build_scripts_set_application_icons_and_collect_tray_backend(self):
        build_source = BUILD_EXE.read_text(encoding="utf-8")
        simulator_build_source = BUILD_SIMULATOR.read_text(encoding="utf-8")
        install_script = INSTALL_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('"--icon", str(ASSETS / "timesaver.ico")', build_source)
        self.assertIn('"--hidden-import", "pystray._win32"', build_source)
        self.assertIn('"timesaver.ico"', simulator_build_source)
        self.assertIn("$packages['pystray'] = 'pystray'", install_script)

    def test_debug_startup_imports_without_starting_service(self):
        with tempfile.TemporaryDirectory(prefix="msfarm-startup-") as tmp:
            env = dict(os.environ)
            env["TIMESAVER_DATA_DIR"] = tmp
            env["TIMESAVER_HEADLESS"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            result = subprocess.run(
                [sys.executable, "-c", DRY_RUN, str(ROOT)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )

        output = (result.stdout or "") + (result.stderr or "")
        self.assertEqual(result.returncode, 0, output)
        self.assertIn("[dry] uvicorn.Server.run", output)
        self.assertIn("[dry] Popen ", output)
        self.assertTrue(
            "input_simulator.py" in output or "TimeSaverSimulator.exe" in output,
            output,
        )


if __name__ == "__main__":
    unittest.main()
