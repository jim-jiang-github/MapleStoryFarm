"""角色配置隔离与运行时切换。"""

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
TEST_DATA = tempfile.TemporaryDirectory()
os.environ["MAPLE_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(ROOT / "webui"))

from fastapi import FastAPI
from infra import paths, profile_runtime, profiles
from starlette.testclient import TestClient
from web.routes import profiles as routes


class ProfilesTest(unittest.TestCase):
    def test_legacy_config_conflict_is_preserved_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_dir = profiles.directory(root, "default")
            default_dir.mkdir(parents=True)
            (root / "botconf.json").write_text('{"legacy": true}', encoding="utf-8")
            (default_dir / "botconf.json").write_text(
                '{"current": true}', encoding="utf-8"
            )

            profiles.ensure_default_directory(root)

            self.assertEqual(
                (default_dir / "botconf.json").read_text(encoding="utf-8"),
                '{"current": true}',
            )
            self.assertEqual(
                (default_dir / "_legacy_root" / "botconf.json").read_text(
                    encoding="utf-8"
                ),
                '{"legacy": true}',
            )
            self.assertFalse((root / "botconf.json").exists())

    def test_create_select_and_restart_preserves_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "botconf.json").write_text('{"local": true}', encoding="utf-8")
            (root / "chartpl.png").write_bytes(b"old template")
            (root / "debug_frames").mkdir()
            (root / "debug_frames" / "frame.png").write_bytes(b"old frame")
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
            active, directory, bot, has_template, _, _ = json.loads(result.stdout)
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
            first_char = {"thresh": 0.91}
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
            second_char = {"thresh": 0.84}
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
            default_dir = profiles.directory(root, "default")
            self.assertEqual(
                (default_dir / "botconf.json").read_text(encoding="utf-8"),
                '{"local": true}',
            )
            self.assertEqual((default_dir / "chartpl.png").read_bytes(), b"old template")
            self.assertEqual(
                (default_dir / "debug_frames" / "frame.png").read_bytes(),
                b"old frame",
            )
            self.assertFalse((root / "botconf.json").exists())

    def test_api_create_and_select_hot_switch(self):
        app = FastAPI()
        app.include_router(routes.router)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paths, "DATA_ROOT", Path(tmp)),
            patch.object(paths, "ACTIVE_PROFILE", "default"),
            patch.object(paths, "DATA_DIR", Path(tmp) / "profiles" / "default"),
            patch.object(profile_runtime, "prepare_profile_switch", return_value=[]),
            patch.object(profile_runtime, "_reload_profile_state"),
        ):
            profiles.ensure_default_directory(tmp)
            client = TestClient(app)
            response = client.post("/api/profiles", json={"name": "测试"})
            self.assertEqual(response.status_code, 200, response.text)
            profile_id = response.json()["profiles"][-1]["id"]
            self.assertEqual(response.json()["active"], profile_id)
            self.assertEqual(response.json()["selected"], profile_id)
            result = client.post(
                "/api/profiles/select", json={"id": "default"}
            ).json()
            self.assertEqual(result["active"], "default")
            self.assertEqual(result["selected"], "default")
            self.assertEqual(
                client.post("/api/profiles/select", json={"id": "../bad"}).status_code,
                400,
            )
            self.assertEqual(
                client.post("/api/profiles", json={"name": "测试"}).status_code, 400
            )

    def test_runtime_switch_rolls_back_if_profile_reload_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiles.ensure_default_directory(root)
            profile_id = profiles.create(root, "测试")
            with (
                patch.object(paths, "DATA_ROOT", root),
                patch.object(paths, "ACTIVE_PROFILE", "default"),
                patch.object(paths, "DATA_DIR", profiles.directory(root, "default")),
                patch.object(profile_runtime, "prepare_profile_switch", return_value=[]),
                patch.object(
                    profile_runtime,
                    "_reload_profile_state",
                    side_effect=[RuntimeError("reload failed"), None],
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "已恢复原角色"):
                    profile_runtime.switch_profile(profile_id)
                self.assertEqual(paths.ACTIVE_PROFILE, "default")
                self.assertEqual(profiles.read(root)["selected"], "default")
                self.assertFalse(paths.PROFILE_SWITCHING)

    def test_delete_active_profile_switches_to_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiles.ensure_default_directory(root)
            profile_id = profiles.create(root, "待删除")
            profiles.select(root, profile_id)
            with (
                patch.object(paths, "DATA_ROOT", root),
                patch.object(paths, "ACTIVE_PROFILE", profile_id),
                patch.object(paths, "DATA_DIR", profiles.directory(root, profile_id)),
                patch.object(profile_runtime, "prepare_profile_switch", return_value=["挂机"]),
                patch.object(profile_runtime, "_reload_profile_state"),
            ):
                stopped = profile_runtime.delete_profile(profile_id)
                active = paths.ACTIVE_PROFILE
            self.assertEqual(stopped, ["挂机"])
            self.assertEqual(active, "default")
            data = profiles.read(root)
            self.assertEqual(data["selected"], "default")
            self.assertNotIn(profile_id, data["profiles"])
            self.assertFalse(profiles.directory(root, profile_id).exists())

    def test_prepare_profile_switch_stops_all_automation(self):
        calls = []
        lie = types.SimpleNamespace(
            _track_thread=None,
            stop_tracker=lambda reason: calls.append("lie"),
            _stop_all_movers=lambda: calls.append("movers"),
        )
        bot = types.SimpleNamespace(
            set_on=lambda on, save: calls.append(("bot", on, save)),
            set_auto_supplies=lambda on, save: calls.append(("supplies", on, save)),
            release_all=lambda: calls.append("release"),
        )
        navdbg = types.SimpleNamespace(
            dbg=types.SimpleNamespace(
                force_stop_for_profile_switch=lambda: calls.append("nav"),
            ),
        )
        runtime = types.ModuleType("runtime")
        runtime.lie = lie
        runtime.botrun = types.SimpleNamespace(game_bot=bot)
        navui = types.ModuleType("navui")
        navui.feature = types.SimpleNamespace(available=True, navdbg=navdbg)
        with patch.dict(sys.modules, {"runtime": runtime, "navui": navui}):
            stopped = profile_runtime.prepare_profile_switch()
        self.assertEqual(calls, [
            "lie", "movers", "nav", ("bot", False, False),
            ("supplies", False, False), "release",
        ])
        self.assertEqual(stopped, ["测谎接管", "寻路和标定", "自动补给", "挂机"])

    def test_hot_switch_reloads_character_settings_in_process(self):
        code = """
import json
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from infra import paths, profile_runtime, profiles
from runtime import botrun
from bot import config
botrun.game_bot.release_all = lambda: None
botrun.game_bot.sender.configure = lambda *args, **kwargs: None
profile_id = profiles.create(paths.DATA_ROOT, "热切换")
profile_dir = profiles.directory(paths.DATA_ROOT, profile_id)
cfg = config.load_cfg()
cfg["jump_key"] = "KeyQ"
(profile_dir / "botconf.json").write_text(json.dumps(cfg), encoding="utf-8")
(profile_dir / "charconf.json").write_text(
    json.dumps({"thresh": 0.91}), encoding="utf-8")
profile_runtime.switch_profile(profile_id)
from vision import charfinder
print(json.dumps({
    "active": paths.ACTIVE_PROFILE,
    "selected": profiles.read(paths.DATA_ROOT)["selected"],
    "jump_key": botrun.game_bot.cfg["jump_key"],
    "char_thresh": charfinder.char_state["thresh"],
    "template_path": str(charfinder.CHAR_TPL_FILE),
}))
"""
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(
                os.environ,
                MAPLE_DATA_DIR=tmp,
                PYTHONPATH=str(ROOT / "webui"),
            )
            result = subprocess.run(
                [sys.executable, "-c", code, str(ROOT / "webui")],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(result.stdout.splitlines()[-1])
            self.assertEqual(data["active"], data["selected"])
            self.assertEqual(data["jump_key"], "KeyQ")
            self.assertEqual(data["char_thresh"], 0.91)
            self.assertEqual(
                Path(data["template_path"]),
                Path(tmp) / "profiles" / data["active"] / "chartpl.png",
            )

    def test_api_creation_auto_stops_automation(self):
        app = FastAPI()
        app.include_router(routes.router)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paths, "DATA_ROOT", Path(tmp)),
            patch.object(paths, "ACTIVE_PROFILE", "default"),
            patch.object(paths, "DATA_DIR", Path(tmp) / "profiles" / "default"),
            patch.object(
                profile_runtime,
                "prepare_profile_switch",
                return_value=["挂机"],
            ),
            patch.object(profile_runtime, "_reload_profile_state"),
        ):
            profiles.ensure_default_directory(tmp)
            response = TestClient(app).post("/api/profiles", json={"name": "测试"})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["stopped"], ["挂机"])
            self.assertEqual(len(profiles.read(tmp)["profiles"]), 2)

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
