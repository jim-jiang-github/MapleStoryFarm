import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGES = {
    "mss": "mss",
    "cv2": "opencv-python",
    "fastapi": "fastapi",
    "multipart": "python-multipart",
    "uvicorn": "uvicorn",
    "win32gui": "pywin32",
    "numpy": "numpy",
    "scipy": "scipy",
    "serial": "pyserial",
    "ultralytics": "ultralytics",
    "openvino": "openvino",
    "PyInstaller": "pyinstaller",
    "torchvision": "torchvision",
}


@unittest.skipUnless(sys.platform == "win32", "Windows launcher test")
class EnvironmentSetupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        scripts = self.root / "scripts"
        scripts.mkdir()
        packaging = self.root / "packaging"
        packaging.mkdir()
        shutil.copy(ROOT / "scripts" / "install_python.ps1", scripts)
        shutil.copy(ROOT / "scripts" / "start.bat", scripts)
        shutil.copy(ROOT / "scripts" / "debug.bat", scripts)
        shutil.copy(ROOT / "packaging" / "build.bat", packaging)
        shutil.copy(ROOT / "\u542f\u52a8.bat", self.root / "launcher.bat")
        webui = self.root / "webui"
        webui.mkdir()
        (webui / "server.py").write_text(
            "import json, pathlib, sys\n"
            "pathlib.Path('server-args.json').write_text(json.dumps(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        (packaging / "build_exe.py").write_text(
            "from pathlib import Path\n"
            "Path('build-started').touch()\n",
            encoding="utf-8",
        )
        self.modules = self.root / "modules"
        self.modules.mkdir()
        for module in PACKAGES:
            (self.modules / f"{module}.py").touch()
        pip = self.modules / "pip"
        pip.mkdir()
        (pip / "__init__.py").touch()
        (pip / "__main__.py").write_text(
            "import json, os, pathlib, sys\n"
            "root = pathlib.Path(os.environ['FAKE_MODULES'])\n"
            "(root / 'pip-log.json').write_text(json.dumps(sys.argv[1:]))\n"
            "if os.environ.get('FAKE_PIP_FAIL'):\n"
            "    sys.exit(1)\n"
            f"packages = {PACKAGES!r}\n"
            "for module, package in packages.items():\n"
            "    if package in sys.argv[1:]:\n"
            "        (root / (module + '.py')).touch()\n",
            encoding="utf-8",
        )
        self.env = os.environ.copy()
        self.env["LOCALAPPDATA"] = str(self.root / "user A! 用户")
        self.env["PYTHONPATH"] = str(self.modules)
        self.env["FAKE_MODULES"] = str(self.modules)
        self.env.pop("FAKE_PIP_FAIL", None)
        self.venv = self.create_user_venv()

    def create_user_venv(self):
        result = self.run_setup("-PathOnly")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        venv = Path(result.stdout.strip()).parent.parent
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", str(venv)],
            check=True,
        )
        return venv

    def run_setup(self, *args):
        return subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(self.root / "scripts" / "install_python.ps1"),
                *args,
            ],
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_existing_environment_is_reused_without_installing(self):
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.modules / "pip-log.json").exists())
        self.assertFalse((self.root / ".python").exists())

    def test_only_missing_runtime_packages_are_installed(self):
        import json

        (self.modules / "serial.py").unlink()
        (self.modules / "PyInstaller.py").unlink()
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        installed = json.loads((self.modules / "pip-log.json").read_text())
        self.assertEqual(installed, ["install", "pyserial"])

    def test_build_installs_missing_build_dependency(self):
        import json

        (self.modules / "PyInstaller.py").unlink()
        result = self.run_setup("-Build")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        installed = json.loads((self.modules / "pip-log.json").read_text())
        self.assertEqual(installed, ["install", "pyinstaller"])

    def test_failed_installation_stops_setup(self):
        (self.modules / "serial.py").unlink()
        self.env["FAKE_PIP_FAIL"] = "1"
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Installing dependencies failed", result.stdout)

    def test_broken_dependency_is_reported_without_reinstalling(self):
        (self.modules / "serial.py").write_text(
            "raise RuntimeError('broken serial import')\n", encoding="utf-8"
        )
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("broken serial import", result.stderr)
        self.assertFalse((self.modules / "pip-log.json").exists())

    def test_incomplete_environment_is_not_overwritten(self):
        python = self.venv / "Scripts" / "python.exe"
        python.unlink()
        result = self.run_setup()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("existing virtual environment is incomplete", result.stdout)
        self.assertFalse((self.root / ".python").exists())

    def test_different_windows_users_have_separate_environments(self):
        legacy = self.root / ".venv"
        legacy.mkdir()
        (legacy / "keep").touch()
        first = self.venv
        self.env["LOCALAPPDATA"] = str(self.root / "user B")
        second = self.create_user_venv()

        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotEqual(first, second)
        self.assertTrue((first / "Scripts" / "python.exe").is_file())
        self.assertTrue((second / "Scripts" / "python.exe").is_file())
        self.assertTrue((legacy / "keep").exists())

    def test_missing_user_environment_is_created_from_user_python(self):
        self.env["LOCALAPPDATA"] = str(self.root / "new user")
        managed = Path(self.env["LOCALAPPDATA"]) / "Programs" / "MapleStoryFarm" / "Python313"
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", str(managed)],
            check=True,
        )
        shutil.copy(managed / "Scripts" / "python.exe", managed / "python.exe")
        result = self.run_setup()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        path = self.run_setup("-PathOnly")
        self.assertTrue(Path(path.stdout.strip()).is_file())

    def test_double_click_launcher_opens_webui_without_terminal_menu(self):
        import json

        result = subprocess.run(
            ["cmd.exe", "/c", "launcher.bat"],
            cwd=self.root,
            env=self.env,
            input="\n",
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        args = json.loads((self.root / "server-args.json").read_text())
        self.assertEqual(args, ["--open"])
        self.assertNotIn("== MapleStoryFarm ==", result.stdout)
    def test_debug_launcher_runs_source_without_pyinstaller(self):
        import json

        (self.modules / "PyInstaller.py").unlink()
        result = subprocess.run(
            ["cmd.exe", "/c", "launcher.bat", "3"],
            cwd=self.root,
            env=self.env,
            input="\n",
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        args = json.loads((self.root / "server-args.json").read_text())
        self.assertEqual(args, ["--open", "--debug-frames"])
        self.assertFalse((self.modules / "pip-log.json").exists())

    def test_normal_launcher_installs_missing_runtime_dependency(self):
        (self.modules / "serial.py").unlink()
        result = subprocess.run(
            ["cmd.exe", "/c", "launcher.bat", "1"],
            cwd=self.root,
            env=self.env,
            input="\n",
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.modules / "serial.py").exists())
        self.assertTrue((self.root / "server-args.json").exists())

    def test_debug_launcher_stops_if_setup_fails(self):
        (self.modules / "serial.py").unlink()
        self.env["FAKE_PIP_FAIL"] = "1"
        result = subprocess.run(
            ["cmd.exe", "/c", "launcher.bat", "3"],
            cwd=self.root,
            env=self.env,
            input="\n",
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "server-args.json").exists())

    def test_build_launcher_installs_pyinstaller_before_building(self):
        import json

        (self.modules / "PyInstaller.py").unlink()
        result = subprocess.run(
            ["cmd.exe", "/c", "launcher.bat", "4"],
            cwd=self.root,
            env=self.env,
            input="\n",
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        installed = json.loads((self.modules / "pip-log.json").read_text())
        self.assertEqual(installed, ["install", "pyinstaller"])
        self.assertTrue((self.root / "build-started").exists())

    def test_build_launcher_stops_if_setup_fails(self):
        (self.modules / "PyInstaller.py").unlink()
        self.env["FAKE_PIP_FAIL"] = "1"
        result = subprocess.run(
            ["cmd.exe", "/c", "launcher.bat", "4"],
            cwd=self.root,
            env=self.env,
            input="\n",
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "build-started").exists())


if __name__ == "__main__":
    unittest.main()
