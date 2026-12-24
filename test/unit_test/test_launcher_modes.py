"""WebUI 启动模式选择：参数解析与进程启动参数。"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))

from infra import bootstrap, launcher  # noqa: E402


class LauncherModeTests(unittest.TestCase):
    def _handoff_path(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        return Path(temp_dir.name) / "launcher_handoff.json"

    def test_plain_webui_start_shows_mode_chooser(self):
        self.assertEqual(
            launcher.launch_mode_from_argv(["webui/server.py", "--open"]),
            launcher.CHOOSER,
        )

    def test_debug_frames_argument_selects_debug_mode(self):
        self.assertEqual(
            launcher.launch_mode_from_argv(["webui/server.py", "--debug-frames"]),
            "debug",
        )

    def test_explicit_launch_mode_wins(self):
        self.assertEqual(
            launcher.launch_mode_from_argv(["server.py", "--launch-mode=admin"]),
            "admin",
        )
        self.assertEqual(
            launcher.launch_mode_from_argv(["server.py", "--launch-mode", "debug"]),
            "debug",
        )

    def test_unknown_launch_mode_falls_back_to_chooser(self):
        self.assertEqual(
            launcher.launch_mode_from_argv(["server.py", "--launch-mode=unknown"]),
            launcher.CHOOSER,
        )

    def test_normal_mode_does_not_start_another_process(self):
        result = launcher.activate_mode("normal")
        self.assertEqual(result, {"ok": True, "mode": "normal", "restart": False})

    def test_port_cleanup_does_not_kill_new_service_in_old_process_tree(self):
        completed = subprocess.CompletedProcess(["taskkill"], 0, "", "")
        with patch.object(bootstrap, "listener_pids", return_value={4242}), \
             patch.object(bootstrap, "port_busy", return_value=False), \
             patch.object(bootstrap, "_log"), \
             patch.object(bootstrap.sys, "platform", "win32"), \
             patch.object(bootstrap.subprocess, "run", return_value=completed) as run, \
             patch("builtins.print"):
            self.assertTrue(bootstrap.stop_port_occupiers(8765))

        command = run.call_args.args[0]
        self.assertEqual(command, ["taskkill", "/PID", "4242", "/F"])
        self.assertNotIn("/T", command)

    def test_normal_mode_can_restart_after_runtime_resource_import(self):
        calls = {}

        def fake_popen(command, **kwargs):
            calls["command"] = command
            calls["kwargs"] = kwargs
            return object()

        handoff_path = self._handoff_path()
        result = launcher.activate_mode(
            "normal",
            frozen=False,
            executable=Path("python.exe"),
            server_path=Path("webui/server.py"),
            cwd=Path("repo"),
            popen=fake_popen,
            platform_name="win32",
            force_restart=True,
            handoff_path=handoff_path,
        )
        self.assertTrue(result["restart"])
        self.assertTrue(handoff_path.is_file())
        self.assertEqual(calls["command"], [
            "python.exe",
            str(Path("webui/server.py")),
            "--launch-mode=normal",
            "--retire-parent-pid=" + str(os.getpid()),
        ])
        self.assertNotIn("--elevated", calls["command"])
        self.assertEqual(calls["kwargs"]["cwd"], "repo")

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(launcher.LaunchError):
            launcher.activate_mode("packaging")

    def test_input_device_probe_uses_configured_port_or_scans(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from web.routes import launcher as launcher_route

        app = FastAPI()
        app.include_router(launcher_route.router)
        with TestClient(app) as client:
            with patch.object(
                launcher_route.botrun.game_bot, "snapshot",
                return_value=({"hid_port": "COM5"}, {}),
            ), patch.object(launcher_route.hidinput, "probe", return_value=True) as probe:
                configured = client.get("/api/launcher/input-device").json()
            probe.assert_called_once_with("COM5")
            self.assertEqual(configured, {
                "ok": True, "available": True, "port": "COM5",
                "configured_port": "COM5",
            })

            with patch.object(
                launcher_route.botrun.game_bot, "snapshot",
                return_value=({"hid_port": ""}, {}),
            ), patch.object(launcher_route.hidinput, "find_port", return_value="COM7") as find:
                scanned = client.get("/api/launcher/input-device").json()
            find.assert_called_once_with()
            self.assertEqual(scanned, {
                "ok": True, "available": True, "port": "COM7",
                "configured_port": "",
            })

    def test_input_device_reuses_active_hardware_sender(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from web.routes import launcher as launcher_route

        class ActiveHid:
            port = "COM5"

            def __init__(self):
                self.info_calls = 0

            def info(self):
                self.info_calls += 1
                return "57 AB 01 00 00 00"

        active_hid = ActiveHid()
        sender = type("Sender", (), {"hid": active_hid})()
        app = FastAPI()
        app.include_router(launcher_route.router)
        with TestClient(app) as client, patch.object(
            launcher_route.botrun.game_bot, "snapshot",
            return_value=({}, {}),
        ), patch.object(
            launcher_route.botrun.game_bot, "sender", sender,
        ), patch.object(
            launcher_route.hidinput, "find_port",
        ) as find, patch.object(
            launcher_route.hidinput, "probe",
        ) as probe:
            got = client.get("/api/launcher/input-device").json()

        self.assertEqual(active_hid.info_calls, 1)
        find.assert_not_called()
        probe.assert_not_called()
        self.assertEqual(got, {
            "ok": True, "available": True, "port": "COM5",
            "configured_port": "",
        })

    def test_frame_snapshot_returns_current_jpeg(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from web.routes import status as status_route

        app = FastAPI()
        app.include_router(status_route.router)
        with patch.object(
            status_route.screen.grabber, "snapshot", return_value=object(),
        ), patch.object(
            status_route.render, "encode", return_value=b"jpeg",
        ) as encode, TestClient(app) as client:
            response = client.get("/api/frame.jpg")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.content, b"jpeg")
        encode.assert_called_once()

    def test_admin_mode_requests_uac_and_restarts_service(self):
        calls = {}

        def fake_shell(*args):
            calls["args"] = args
            return 42

        handoff_path = self._handoff_path()
        result = launcher.activate_mode(
            "admin",
            current_admin=False,
            frozen=False,
            executable=Path("python.exe"),
            server_path=Path("webui/server.py"),
            cwd=Path("repo"),
            shell=fake_shell,
            platform_name="win32",
            handoff_path=handoff_path,
        )
        self.assertTrue(result["restart"])
        self.assertTrue(handoff_path.is_file())
        self.assertEqual(calls["args"][1], "runas")
        self.assertEqual(calls["args"][2], "python.exe")
        params = calls["args"][3]
        self.assertIn(str(Path("webui/server.py")), params)
        self.assertIn("--launch-mode=admin", params)
        self.assertIn("--elevated", params)
        self.assertIn("--retire-parent-pid=" + str(os.getpid()), params)
        self.assertEqual(calls["args"][4], "repo")

    def test_admin_mode_skips_uac_when_already_elevated(self):
        def fail_shell(*args):
            raise AssertionError("已经提权时不应再次弹 UAC")

        result = launcher.activate_mode(
            "admin", current_admin=True, shell=fail_shell, platform_name="win32"
        )
        self.assertEqual(result, {"ok": True, "mode": "admin", "restart": False})

    def test_elevated_admin_restart_does_not_ask_for_uac_again(self):
        calls = {}

        def fake_popen(command, **kwargs):
            calls["command"] = command
            return object()

        handoff_path = self._handoff_path()
        result = launcher.activate_mode(
            "admin",
            current_admin=True,
            frozen=False,
            executable=Path("python.exe"),
            server_path=Path("webui/server.py"),
            cwd=Path("repo"),
            popen=fake_popen,
            platform_name="win32",
            force_restart=True,
            handoff_path=handoff_path,
        )
        self.assertTrue(result["restart"])
        self.assertTrue(handoff_path.is_file())
        self.assertIn("--launch-mode=admin", calls["command"])
        self.assertIn("--elevated", calls["command"])

    def test_cancelled_uac_is_reported_without_restart(self):
        handoff_path = self._handoff_path()
        with self.assertRaisesRegex(launcher.LaunchError, "UAC"):
            launcher.activate_mode(
                "admin",
                current_admin=False,
                executable=Path("python.exe"),
                server_path=Path("webui/server.py"),
                shell=lambda *args: 5,
                platform_name="win32",
                handoff_path=handoff_path,
            )
        self.assertFalse(handoff_path.exists())

    def test_normal_selection_initializes_services_only_after_choice(self):
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from infra.lifecycle import ApplicationServices
        from web.routes import launcher as launcher_route
        from web.routes import status as status_route

        events = []
        services = ApplicationServices((
            ("capture", lambda: events.append("capture+"), lambda: events.append("capture-")),
            ("detector", lambda: events.append("detector+"), lambda: events.append("detector-")),
        ))
        app = FastAPI()
        app.state.services = services
        app.state.launch_mode = launcher.CHOOSER
        app.state.resources_ready_at_boot = True
        app.include_router(status_route.router)
        app.include_router(launcher_route.router)

        with patch.object(launcher_route.resources, "validate", return_value={"ready": True}):
            with TestClient(app) as client:
                self.assertEqual(events, [])
                first = client.post("/api/launcher/start", json={"mode": "normal"})
                self.assertEqual(first.status_code, 200)
                self.assertEqual(events, ["capture+", "detector+"])
                self.assertEqual(
                    client.get("/api/startup").json()["launch_mode"], "normal")
                second = client.post("/api/launcher/start", json={"mode": "normal"})
                self.assertEqual(second.status_code, 200)
                self.assertEqual(events, ["capture+", "detector+"])
        services.stop()
        self.assertEqual(events, ["capture+", "detector+", "detector-", "capture-"])
    def test_incomplete_resources_block_service_start(self):
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from infra.lifecycle import ApplicationServices
        from web.routes import launcher as launcher_route

        events = []
        services = ApplicationServices((
            ("capture", lambda: events.append("capture+"), lambda: events.append("capture-")),
        ))
        app = FastAPI()
        app.state.services = services
        app.include_router(launcher_route.router)
        missing = {"ready": False, "missing": [
            "models/monster_detector/amd_gpu/best.pt",
        ], "issues": [
            {"path": "models/monster_detector/amd_gpu/best.pt",
             "label": "AMD 显卡怪物检测模型"},
        ]}

        with patch.object(launcher_route.resources, "validate", return_value=missing):
            with TestClient(app) as client:
                response = client.post("/api/launcher/start", json={"mode": "normal"})
        self.assertEqual(response.status_code, 409)
        self.assertFalse(response.json()["ok"])
        self.assertEqual(
            response.json()["resources"]["missing"],
            ["models/monster_detector/amd_gpu/best.pt"],
        )
        self.assertEqual(events, [])

    def test_normal_mode_restarts_after_resource_was_imported_at_runtime(self):
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from web.routes import launcher as launcher_route

        app = FastAPI()
        app.state.launch_mode = launcher.CHOOSER
        app.state.resources_ready_at_boot = False
        app.include_router(launcher_route.router)
        result = {"ok": True, "mode": "normal", "restart": True}

        with patch.object(launcher_route.resources, "validate", return_value={"ready": True}), \
             patch.object(launcher_route.launcher, "activate_mode", return_value=result) as activate:
            with TestClient(app) as client:
                response = client.post("/api/launcher/start", json={"mode": "normal"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["restart"])
        self.assertEqual(app.state.launch_mode, launcher.CHOOSER)
        activate.assert_called_once_with("normal", force_restart=True)

    def test_debug_mode_starts_detached_source_service(self):
        calls = {}

        def fake_popen(command, **kwargs):
            calls["command"] = command
            calls["kwargs"] = kwargs
            return object()

        handoff_path = self._handoff_path()
        result = launcher.activate_mode(
            "debug",
            frozen=False,
            executable=Path("python.exe"),
            server_path=Path("webui/server.py"),
            cwd=Path("repo"),
            popen=fake_popen,
            platform_name="win32",
            handoff_path=handoff_path,
        )
        self.assertTrue(result["restart"])
        self.assertTrue(handoff_path.is_file())
        self.assertEqual(
            calls["command"],
            [
                "python.exe",
                str(Path("webui/server.py")),
                "--launch-mode=debug",
                "--debug-frames",
                "--retire-parent-pid=" + str(os.getpid()),
            ],
        )
        self.assertEqual(calls["kwargs"]["cwd"], "repo")
        self.assertTrue(calls["kwargs"]["creationflags"] & 0x00000008)

    def test_frozen_build_restarts_itself_without_python_script(self):
        calls = {}

        def fake_popen(command, **kwargs):
            calls["command"] = command
            return object()

        handoff_path = self._handoff_path()
        launcher.activate_mode(
            "debug",
            frozen=True,
            executable=Path("MapleStoryFarm.exe"),
            popen=fake_popen,
            platform_name="win32",
            handoff_path=handoff_path,
        )
        self.assertTrue(handoff_path.is_file())
        self.assertEqual(
            calls["command"],
            [
                "MapleStoryFarm.exe",
                "--launch-mode=debug",
                "--debug-frames",
                "--retire-parent-pid=" + str(os.getpid()),
            ],
        )


    def test_frozen_build_hides_and_rejects_debug_mode(self):
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from web.routes import launcher as launcher_route
        from web.routes import status as status_route

        app = FastAPI()
        app.include_router(status_route.router)
        app.include_router(launcher_route.router)
        with patch.object(status_route.apppaths, "FROZEN", True), \
             patch.object(launcher_route.apppaths, "FROZEN", True), \
             patch.object(launcher_route.resources, "validate", return_value={"ready": True}):
            with TestClient(app) as client:
                status = client.get("/api/startup").json()
                self.assertFalse(status["debug_available"])
                response = client.post("/api/launcher/start", json={"mode": "debug"})
        self.assertEqual(response.status_code, 400)
        self.assertIn("打包版本", response.json()["error"])

        source_app = FastAPI()
        source_app.include_router(status_route.router)
        with patch.object(status_route.apppaths, "FROZEN", False):
            with TestClient(source_app) as client:
                self.assertTrue(client.get("/api/startup").json()["debug_available"])


if __name__ == "__main__":
    unittest.main()
