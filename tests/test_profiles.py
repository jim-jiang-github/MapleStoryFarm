"""角色配置隔离与重启加载。"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "webui"))

from fastapi import FastAPI
from infra import paths, profiles
from starlette.testclient import TestClient
from web.routes import profiles as routes


class ProfilesTest(unittest.TestCase):
    def test_create_select_and_restart_preserves_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "botconf.json").write_text('{"local": true}', encoding="utf-8")
            (root / "chartpl.png").write_bytes(b"old template")
            first = profiles.create(root, "角色一")
            second = profiles.create(root, "角色二")
            profiles.select(root, first)
            code = (
                "import json; from infra import paths; "
                "print(json.dumps([paths.ACTIVE_PROFILE, str(paths.DATA_DIR), "
                "paths.data_file('botconf.json').read_text(encoding='utf-8'), "
                "paths.data_file('chartpl.png').exists(), "
                "paths.data_file('chartpl.png').read_bytes().decode('latin1') "
                "if paths.data_file('chartpl.png').exists() else None, "
                "paths.data_file('charconf.json').read_text(encoding='utf-8') "
                "if paths.data_file('charconf.json').exists() else None]))"
            )
            env = dict(
                os.environ, MAPLE_DATA_DIR=str(root), PYTHONPATH=str(ROOT / "webui")
            )
            result = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            active, directory, bot, has_template = json.loads(result.stdout)
            self.assertEqual(active, first)
            self.assertEqual(Path(directory), root / "profiles" / first)
            self.assertFalse(has_template)
            self.assertFalse(json.loads(bot)["on"])
            first_dir = Path(directory)
            first_bot = {
                "skills": [{"key": "KeyA"}],
                "jump_key": "KeyQ",
                "pick_key": "KeyW",
            }
            first_char = {"thresh": 0.91, "roi": [0.1, 0.2, 0.8, 0.9]}
            (first_dir / "botconf.json").write_text(
                json.dumps(first_bot), encoding="utf-8"
            )
            (first_dir / "chartpl.png").write_bytes(b"first role nameplate")
            (first_dir / "charconf.json").write_text(
                json.dumps(first_char), encoding="utf-8"
            )
            second_dir = profiles.directory(root, second)
            second_bot = {
                "skills": [{"key": "KeyB"}],
                "jump_key": "KeyE",
                "pick_key": "KeyR",
            }
            second_char = {"thresh": 0.84, "roi": [0.2, 0.1, 0.9, 0.8]}
            (second_dir / "botconf.json").write_text(
                json.dumps(second_bot), encoding="utf-8"
            )
            (second_dir / "chartpl.png").write_bytes(b"second role nameplate")
            (second_dir / "charconf.json").write_text(
                json.dumps(second_char), encoding="utf-8"
            )
            profiles.select(root, second)
            result = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            active, _, other_bot, has_template, other_template, other_char = (
                json.loads(result.stdout)
            )
            self.assertEqual(active, second)
            self.assertEqual(json.loads(other_bot), second_bot)
            self.assertTrue(has_template)
            self.assertEqual(other_template.encode("latin1"), b"second role nameplate")
            self.assertEqual(json.loads(other_char), second_char)
            profiles.select(root, first)
            result = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            active, _, bot, has_template, template, char = json.loads(result.stdout)
            self.assertEqual(active, first)
            self.assertEqual(json.loads(bot), first_bot)
            self.assertTrue(has_template)
            self.assertEqual(template.encode("latin1"), b"first role nameplate")
            self.assertEqual(json.loads(char), first_char)
            profiles.select(root, "default")
            self.assertEqual(
                (root / "botconf.json").read_text(encoding="utf-8"), '{"local": true}'
            )
            self.assertEqual((root / "chartpl.png").read_bytes(), b"old template")

    def test_api_selection_is_pending_until_restart(self):
        app = FastAPI()
        app.include_router(routes.router)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paths, "DATA_ROOT", Path(tmp)),
            patch.object(paths, "ACTIVE_PROFILE", "default"),
        ):
            client = TestClient(app)
            response = client.post("/api/profiles", json={"name": "测试"})
            self.assertEqual(response.status_code, 200)
            profile_id = response.json()["profiles"][-1]["id"]
            result = client.post("/api/profiles/select", json={"id": profile_id}).json()
            self.assertEqual(result["active"], "default")
            self.assertEqual(result["selected"], profile_id)
            self.assertEqual(
                client.post("/api/profiles/select", json={"id": "../bad"}).status_code,
                400,
            )
            self.assertEqual(
                client.post("/api/profiles", json={"name": "测试"}).status_code, 400
            )

    def test_corrupt_registry_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "profiles.json").write_text("not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                profiles.read(tmp)

    def test_restart_rejects_running_automation(self):
        state = types.SimpleNamespace(restart_pending=False)
        request = types.SimpleNamespace(app=types.SimpleNamespace(state=state))
        bot = types.SimpleNamespace(snapshot=lambda: ({"on": True}, {}))
        runtime = types.ModuleType("runtime")
        runtime.botrun = types.SimpleNamespace(game_bot=bot)
        navui = types.ModuleType("navui")
        navui.feature = types.SimpleNamespace(available=False)
        calls = []
        with (
            patch.dict(sys.modules, {"runtime": runtime, "navui": navui}),
            patch.object(routes, "restart_service", lambda: calls.append(True)),
        ):
            response = asyncio.run(routes.restart(request))
            self.assertEqual(response.status_code, 409)
            self.assertFalse(state.restart_pending)
            self.assertFalse(calls)
            bot.snapshot = lambda: ({"on": False}, {})
            dbg = types.SimpleNamespace(
                lock=threading.RLock(),
                mode="running",
                auto_run=True,
                calib={"running": False},
            )
            navui.feature = types.SimpleNamespace(
                available=True, navdbg=types.SimpleNamespace(dbg=dbg)
            )
            response = asyncio.run(routes.restart(request))
            self.assertEqual(response.status_code, 409)
            self.assertFalse(state.restart_pending)
            dbg.mode = "idle"
            dbg.auto_run = False
            response = asyncio.run(routes.restart(request))
            self.assertEqual(response.status_code, 200)
            self.assertTrue(state.restart_pending)
            self.assertEqual(calls, [True])


if __name__ == "__main__":
    unittest.main()
