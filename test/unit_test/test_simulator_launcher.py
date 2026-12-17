"""Input simulator launch without an extra console window."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from infra import simulator_launcher


class SimulatorLauncherTest(unittest.TestCase):
    def test_source_launch_prefers_pythonw(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "tools" / "input_simulator.py"
            source.parent.mkdir(parents=True)
            source.write_text("# simulator", encoding="utf-8")
            python = root / "venv" / "python.exe"
            pythonw = python.with_name("pythonw.exe")
            python.parent.mkdir(parents=True)
            python.write_bytes(b"")
            pythonw.write_bytes(b"")

            command = simulator_launcher.simulator_command(
                "http://127.0.0.1:8765",
                root=root,
                executable=python,
                frozen=False,
                platform_name="win32",
            )

        self.assertEqual(command, [
            str(pythonw), str(source), "http://127.0.0.1:8765",
        ])

    def test_current_packaged_simulator_is_preferred(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "tools" / "input_simulator.py"
            source.parent.mkdir(parents=True)
            source.write_text("# simulator", encoding="utf-8")
            exe = root / "dist" / simulator_launcher.SIMULATOR_DIR / simulator_launcher.SIMULATOR_EXE
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"")
            source.touch()
            exe.touch()

            command = simulator_launcher.simulator_command(
                "http://127.0.0.1:8765",
                root=root,
                executable=root / "python.exe",
                frozen=False,
                platform_name="win32",
            )

        self.assertEqual(command, [str(exe), "http://127.0.0.1:8765"])

    def test_frozen_service_prefers_sibling_simulator(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dist" / "MapleStoryFarm"
            root.mkdir(parents=True)
            exe = root / simulator_launcher.SIMULATOR_EXE
            exe.write_bytes(b"")
            legacy = root.parent / simulator_launcher.SIMULATOR_DIR / simulator_launcher.SIMULATOR_EXE
            legacy.parent.mkdir(parents=True)
            legacy.write_bytes(b"")

            command = simulator_launcher.simulator_command(
                "http://127.0.0.1:8765",
                root=root,
                frozen=True,
                platform_name="win32",
            )

        self.assertEqual(command, [str(exe), "http://127.0.0.1:8765"])

    def test_launch_hides_console_and_detaches_output(self):
        calls = []

        def fake_popen(command, **kwargs):
            calls.append((command, kwargs))
            return object()

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "tools" / "input_simulator.py"
            source.parent.mkdir(parents=True)
            source.write_text("# simulator", encoding="utf-8")
            simulator_launcher.launch_simulator(
                "http://127.0.0.1:8765",
                root=root,
                executable=root / "python.exe",
                frozen=False,
                platform_name="win32",
                popen=fake_popen,
            )

        _, kwargs = calls[0]
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stdout"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
        flags = kwargs["creationflags"]
        self.assertTrue(flags & getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def test_missing_simulator_reports_clear_error(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(simulator_launcher.SimulatorLaunchError):
                simulator_launcher.simulator_command(
                    "http://127.0.0.1:8765",
                    root=Path(temp),
                    frozen=True,
                    platform_name="win32",
                )


if __name__ == "__main__":
    unittest.main()
