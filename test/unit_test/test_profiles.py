"""角色配置隔离与运行时切换。"""

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = tempfile.TemporaryDirectory()
os.environ["TIMESAVER_DATA_DIR"] = TEST_DATA.name
sys.path.insert(0, str(ROOT / "webui"))

from fastapi import FastAPI
from infra import paths, profile_runtime, profiles
from infra.profile_service import ProfileService, ProfileSwitchBusy
from infra.profile_wiring import build_profile_service
from starlette.testclient import TestClient
from web.routes import profiles as routes
from web.routes import pages
from web.routes import char as char_routes


class ProfilesTest(unittest.TestCase):
    def test_profile_thresholds_are_independent_and_preserve_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_dir = profiles.ensure_default_directory(root)
            profile_id = profiles.create(root, "Other")
            other_dir = profiles.directory(root, profile_id)
            other_conf = other_dir / "charconf.json"
            original = {"enabled": False, "thresh": 0.72, "scale": 1.2, "calib_w": 900, "extra": "keep"}
            other_conf.write_text(json.dumps(original), encoding="utf-8")
            app = FastAPI()
            app.include_router(char_routes.router)
            state = {"thresh": 0.83, "enabled": True, "scale": 1.1, "calib_w": 800, "misses": 2}
            with (
                patch.object(paths, "DATA_ROOT", root),
                patch.object(char_routes.charfinder, "char_state", state),
            ):
                service = build_profile_service()
                app.state.profile_service = service
                client = TestClient(app)
                other_url = f"/api/profiles/{profile_id}/char-threshold"
                default_url = "/api/profiles/default/char-threshold"
                with patch.object(service.context.__class__, "active", new_callable=unittest.mock.PropertyMock, return_value="default"):
                    self.assertEqual(client.get(default_url).json()["thresh"], 0.83)
                    self.assertEqual(client.get(other_url).json()["thresh"], 0.72)
                    self.assertEqual(client.post(other_url, json={"thresh": 0.65}).status_code, 200)
                    self.assertEqual(json.loads(other_conf.read_text(encoding="utf-8")), {**original, "thresh": 0.65})
                    self.assertEqual(state["thresh"], 0.83)
                    self.assertEqual(client.post(default_url, json={"thresh": 0.91}).status_code, 200)
                    self.assertEqual(state["thresh"], 0.91)
                    self.assertEqual(state["misses"], 0)
                    saved = json.loads((default_dir / "charconf.json").read_text(encoding="utf-8"))
                    self.assertEqual(saved, {"thresh": 0.91, "enabled": True, "scale": 1.1, "calib_w": 800})
                    for bad in (True, "0.8", 0.2, 0.98, None):
                        self.assertEqual(client.post(other_url, json={"thresh": bad}).status_code, 400)
                    self.assertEqual(client.get("/api/profiles/missing/char-threshold").status_code, 400)
                    self.assertEqual(json.loads(other_conf.read_text(encoding="utf-8"))["thresh"], 0.65)

    def test_threshold_write_failures_preserve_live_state_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_dir = profiles.ensure_default_directory(root)
            app = FastAPI()
            app.include_router(char_routes.router)
            state = {"thresh": 0.8, "enabled": True, "scale": 1.0, "calib_w": None, "misses": 0}
            with (
                patch.object(paths, "DATA_ROOT", root),
                patch.object(char_routes.charfinder, "char_state", state),
            ):
                service = build_profile_service()
                app.state.profile_service = service
                client = TestClient(app)
                with patch.object(service.context.__class__, "active", new_callable=unittest.mock.PropertyMock, return_value="default"):
                    path = default_dir / "charconf.json"
                    path.write_text("{bad", encoding="utf-8")
                    response = client.post("/api/profiles/default/char-threshold", json={"thresh": 0.9})
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(path.read_text(encoding="utf-8"), "{bad")
                    self.assertEqual(state["thresh"], 0.8)
                    path.write_text("{}", encoding="utf-8")
                    with patch.object(char_routes.charfinder.jsonstore, "write_json", side_effect=OSError("disk")):
                        response = client.post("/api/profiles/default/char-threshold", json={"thresh": 0.9})
                    self.assertEqual(response.status_code, 500)
                    self.assertEqual(state["thresh"], 0.8)

    def test_threshold_waits_for_profile_switch_before_updating_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chartpl.png"
            repo = types.SimpleNamespace(
                read=lambda: {"profiles": {"other": "Other"}},
                exists=lambda profile_id: True,
                template_path=lambda profile_id: path,
            )
            context = types.SimpleNamespace(active="default")
            service = ProfileService(repo, context, lambda: None, lambda: None)
            state = {"thresh": 0.8, "enabled": True, "scale": 1.0, "calib_w": None, "misses": 1}
            started = threading.Event()
            results = []

            def save():
                started.set()
                results.append(char_routes.set_profile_char_threshold("other", {"thresh": 0.71}, service))

            with patch.object(char_routes.charfinder, "char_state", state):
                with service.lock:
                    worker = threading.Thread(target=save)
                    worker.start()
                    self.assertTrue(started.wait(2))
                    worker.join(0.1)
                    self.assertTrue(worker.is_alive())
                    context.active = "other"
                worker.join(2)
                self.assertFalse(worker.is_alive())
                self.assertEqual(results[0].status_code, 200)
                self.assertEqual(state["thresh"], 0.71)
                self.assertEqual(json.loads(path.with_name("charconf.json").read_text(encoding="utf-8"))["thresh"], 0.71)

    def test_template_upload_validates_image(self):
        image = np.zeros((20, 100, 3), dtype=np.uint8)
        ok, png = cv2.imencode(".png", image)
        self.assertTrue(ok)
        data_url = "data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii")
        gray, encoded, width, height = char_routes._prepare_upload({"image": data_url})
        self.assertEqual((width, height), (100, 20))
        self.assertEqual(gray.shape, (20, 100))
        self.assertTrue(encoded.startswith(b"\x89PNG"))
        with self.assertRaises(ValueError):
            char_routes._prepare_upload({"image": "not an image"})

    def test_template_upload_waits_for_profile_switch_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chartpl.png"
            repo = types.SimpleNamespace(
                read=lambda: {"profiles": {"other": "Other"}},
                exists=lambda profile_id: True,
                template_path=lambda profile_id: path,
            )
            context = types.SimpleNamespace(active="default")
            service = ProfileService(repo, context, lambda: None, lambda: None)
            started = threading.Event()
            results = []

            def upload():
                started.set()
                results.append(char_routes.profile_upload_template("other", {}, service))

            with (
                patch.object(char_routes, "_prepare_upload", return_value=(None, b"png", 30, 10)),
                patch.object(char_routes.charfinder, "probe_char_template", return_value=(0.9, 1.0)),
                patch.object(char_routes.charfinder, "_install_char_tpl", return_value=(0.8, 1.0)) as install,
            ):
                with service.lock:
                    worker = threading.Thread(target=upload)
                    worker.start()
                    self.assertTrue(started.wait(2))
                    worker.join(0.1)
                    self.assertTrue(worker.is_alive())
                    self.assertFalse(path.exists())
                    context.active = "other"
                worker.join(2)
                self.assertFalse(worker.is_alive())
                self.assertEqual(results[0].status_code, 200)
                install.assert_called_once()

    def test_profile_templates_are_isolated_and_do_not_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_dir = profiles.ensure_default_directory(root)
            profile_id = profiles.create(root, "Other")
            other_dir = profiles.directory(root, profile_id)
            app = FastAPI()
            app.include_router(char_routes.router)
            with patch.object(paths, "DATA_ROOT", root):
                service = build_profile_service()
                app.state.profile_service = service
                client = TestClient(app)
                gray = object()
                with (
                    patch.object(char_routes, "_prepare_upload", return_value=(gray, b"png", 30, 10)),
                    patch.object(char_routes.charfinder, "probe_char_template", return_value=(0.9, 1.0)) as probe,
                    patch.object(char_routes.charfinder, "_install_char_tpl", return_value=(0.8, 1.0)) as install,
                    patch.object(char_routes.charfinder, "ensure_char_thread") as ensure_thread,
                    patch.object(service.context.__class__, "active", new_callable=unittest.mock.PropertyMock, return_value="default"),
                ):
                    url = f"/api/profiles/{profile_id}/template"
                    response = client.post(url, json={"image": "test"})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual((other_dir / "chartpl.png").read_bytes(), b"png")
                    self.assertFalse((default_dir / "chartpl.png").exists())
                    self.assertEqual(client.get(url + ".png").content, b"png")
                    install.assert_not_called()
                    probe.assert_not_called()
                    self.assertEqual(client.delete(url).status_code, 200)
                    ensure_thread.assert_not_called()
                    self.assertFalse((other_dir / "chartpl.png").exists())
                    self.assertEqual(client.get(url + ".png").status_code, 404)
                    self.assertEqual(client.post("/api/profiles/missing/template", json={"image": "test"}).status_code, 400)
                    self.assertEqual(client.get("/api/profiles/missing/template.png").status_code, 404)
                    self.assertEqual(client.delete("/api/profiles/missing/template").status_code, 404)
                    self.assertEqual(client.post("/api/profiles/default/template", json={"image": "test"}).status_code, 200)
                    install.assert_called_once_with(gray, preserve_existing=True)
                    probe.assert_called_once()
                    with patch.object(char_routes.charfinder, "char_state", {"tpl": gray}):
                        self.assertEqual(client.delete("/api/profiles/default/template").status_code, 200)
                        self.assertIsNone(char_routes.charfinder.char_state["tpl"])
                        ensure_thread.assert_called_once()

    def test_new_profile_masks_start_empty_and_existing_masks_are_preserved(self):
        from vision import masks

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_dir = profiles.ensure_default_directory(root)
            saved = [{"id": "m1", "x1": 0.1, "y1": 0.1, "x2": 0.4, "y2": 0.4}]
            (default_dir / "masks.json").write_text(
                json.dumps({"masks": saved}), encoding="utf-8"
            )
            profile_id = profiles.create(root, "新角色")
            old_file, old_masks = masks.MASK_FILE, masks.mask_snapshot()
            try:
                with (
                    patch.object(paths, "DATA_ROOT", root),
                    patch.object(paths, "DATA_DIR", default_dir),
                    patch.object(paths, "ACTIVE_PROFILE", "default"),
                ):
                    masks.reload_profile()
                    self.assertEqual(masks.mask_snapshot(), saved)
                    paths.activate_profile(profile_id)
                    masks.reload_profile()
                    self.assertEqual(masks.mask_snapshot(), [])
                    self.assertTrue(masks.fixed_mask_rects())
                    paths.activate_profile("default")
                    masks.reload_profile()
                    self.assertEqual(masks.mask_snapshot(), saved)
            finally:
                masks.MASK_FILE = old_file
                with masks.mask_lock:
                    masks.UI_MASKS[:] = old_masks

    def test_api_accepts_injected_profile_service(self):
        app = FastAPI()
        app.include_router(routes.router)
        fake = types.SimpleNamespace(
            select_calls=[],
            status=lambda instance: {
                "active": "new", "selected": "new", "instance": instance,
                "profiles": [{"id": "new", "name": "New"}],
            },
        )
        fake.switch = lambda profile_id: fake.select_calls.append(profile_id) or ["挂机"]
        app.dependency_overrides[routes.get_profile_service] = lambda: fake
        response = TestClient(app).post("/api/profiles/select", json={"id": "new"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake.select_calls, ["new"])
        self.assertEqual(response.json()["stopped"], ["挂机"])

    def test_profile_assets_and_version_include_extracted_files(self):
        app = FastAPI()
        app.include_router(pages.router)
        client = TestClient(app)
        for path, content_type, file in (
            ("/static/profiles.js", "application/javascript", pages.PROFILE_JS),
            ("/static/profiles.css", "text/css", pages.PROFILE_CSS),
        ):
            response = client.get(path)
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith(content_type))
            self.assertEqual(response.content, file.read_bytes())
            self.assertIn("no-store", response.headers["cache-control"])
        version = client.get("/api/ver").json()["ver"]
        for file in (pages.PROFILE_JS, pages.PROFILE_CSS):
            stat = file.stat()
            self.assertIn(f"{stat.st_mtime_ns}-{stat.st_size}", version)

    def test_injected_service_rolls_back_without_runtime_dependencies(self):
        events = []
        repository = types.SimpleNamespace(
            read=lambda: {"selected": "default", "profiles": {"default": "Default", "new": "New"}},
            exists=lambda profile_id: True,
            select=lambda profile_id: events.append(("select", profile_id)),
        )
        context = types.SimpleNamespace(active="default", set_switching=lambda value: None)
        context.activate = lambda profile_id: (
            events.append(("activate", profile_id)),
            setattr(context, "active", profile_id),
        )
        context.set_switching = lambda value: events.append(("switching", value))

        def reload_state():
            events.append(("reload", context.active))
            if context.active == "new":
                raise RuntimeError("reload failed")

        service = ProfileService(
            repository, context, lambda: events.append(("stop",)), reload_state
        )
        with self.assertRaisesRegex(RuntimeError, "已恢复原角色"):
            service.switch("new")
        self.assertEqual(
            events,
            [
                ("switching", True), ("stop",), ("activate", "new"),
                ("reload", "new"), ("activate", "default"),
                ("reload", "default"), ("switching", False),
            ],
        )

    def test_injected_service_reselect_stops_without_reload(self):
        events = []
        repository = types.SimpleNamespace(
            read=lambda: {"profiles": {"default": "Default"}},
            exists=lambda profile_id: True,
            select=lambda profile_id: events.append(("select", profile_id)),
        )
        context = types.SimpleNamespace(active="default", set_switching=lambda value: None)
        service = ProfileService(
            repository,
            context,
            lambda: events.append(("stop",)) or ["挂机"],
            lambda: events.append(("reload",)),
        )
        self.assertEqual(service.switch("default"), ["挂机"])
        self.assertEqual(events, [("stop",), ("select", "default")])

    def test_stop_failure_stops_other_participants_and_does_not_reload(self):
        events = []

        def stuck():
            events.append("lie")
            raise ProfileSwitchBusy("线程仍在运行")

        runtime = profile_runtime.ProfileRuntime(
            (("lie", stuck), ("nav", lambda: events.append("nav")),
             ("bot", lambda: events.append("bot"))),
            (lambda: events.append("reload"),),
        )
        repository = types.SimpleNamespace(
            read=lambda: {"profiles": {"default": "Default", "new": "New"}},
            exists=lambda profile_id: True,
            select=lambda profile_id: events.append("select"),
        )
        context = types.SimpleNamespace(
            active="default",
            set_switching=lambda value: events.append(("switching", value)),
            activate=lambda profile_id: events.append(("activate", profile_id)),
        )
        service = ProfileService(repository, context, runtime.stop, runtime.reload)
        with self.assertRaisesRegex(ProfileSwitchBusy, "线程仍在运行"):
            service.switch("new")
        self.assertEqual(
            events, [("switching", True), "lie", "nav", "bot", ("switching", False)]
        )

    def test_stop_timeout_returns_conflict_from_profile_api(self):
        app = FastAPI()
        app.include_router(routes.router)
        repository = types.SimpleNamespace(
            read=lambda: {"profiles": {"default": "Default", "new": "New"}},
            exists=lambda profile_id: True,
        )
        context = types.SimpleNamespace(
            active="default", set_switching=lambda value: None
        )

        def stop():
            raise ProfileSwitchBusy("标定尚未完全停止")

        app.state.profile_service = ProfileService(repository, context, stop, lambda: None)
        response = TestClient(app).post("/api/profiles/select", json={"id": "new"})
        self.assertEqual(response.status_code, 409)
        self.assertIn("尚未完全停止", response.json()["error"])

    def test_timed_out_switch_can_be_retried_after_stop(self):
        events = []
        repository = types.SimpleNamespace(
            read=lambda: {"profiles": {"default": "Default", "new": "New"}},
            exists=lambda profile_id: True,
            select=lambda profile_id: events.append(("select", profile_id)),
        )
        context = types.SimpleNamespace(active="default")
        context.activate = lambda profile_id: setattr(context, "active", profile_id)
        context.set_switching = lambda value: events.append(("switching", value))
        stop = Mock(side_effect=[ProfileSwitchBusy("stopping"), ["挂机"]])
        service = ProfileService(
            repository, context, stop, lambda: events.append("reload")
        )
        with self.assertRaises(ProfileSwitchBusy):
            service.switch("new")
        self.assertEqual(context.active, "default")
        self.assertEqual(service.switch("new"), ["挂机"])
        self.assertEqual(context.active, "new")
        self.assertEqual(
            events,
            [("switching", True), ("switching", False), ("switching", True),
             "reload", ("select", "new"), ("switching", False)],
        )

    def test_navigation_stop_rejects_live_calibration_thread(self):
        from navui.debugger import NavDebugger

        thread = Mock()
        thread.is_alive.return_value = True
        debugger = types.SimpleNamespace(
            lock=threading.RLock(),
            _halt=Mock(),
            calib_stop_evt=threading.Event(),
            calib={"running": True},
            calib_thread=thread,
        )
        with self.assertRaisesRegex(ProfileSwitchBusy, "标定尚未完全停止"):
            NavDebugger.force_stop_for_profile_switch(debugger)
        thread.join.assert_called_once_with(timeout=2.0)
        self.assertTrue(debugger.calib_stop_evt.is_set())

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
                os.environ, TIMESAVER_DATA_DIR=str(root), PYTHONPATH=str(ROOT / "webui")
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
        app.state.profile_service = build_profile_service()
        app.state.profile_service.stop = lambda: []
        app.state.profile_service.reload_state = lambda: None
        app.include_router(routes.router)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paths, "DATA_ROOT", Path(tmp)),
            patch.object(paths, "ACTIVE_PROFILE", "default"),
            patch.object(paths, "DATA_DIR", Path(tmp) / "profiles" / "default"),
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
                patch.object(profile_runtime.ProfileRuntime, "stop", return_value=[]),
                patch.object(
                    profile_runtime.ProfileRuntime,
                    "reload",
                    side_effect=[RuntimeError("reload failed"), None],
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "已恢复原角色"):
                    profile_runtime.switch_profile(profile_id)
                self.assertEqual(paths.ACTIVE_PROFILE, "default")
                self.assertEqual(profiles.read(root)["selected"], "default")
                self.assertFalse(paths.PROFILE_SWITCHING)

    def test_selected_profile_cannot_be_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiles.ensure_default_directory(root)
            profile_id = profiles.create(root, "当前角色")
            profiles.select(root, profile_id)
            with (
                patch.object(paths, "DATA_ROOT", root),
                patch.object(paths, "ACTIVE_PROFILE", profile_id),
                patch.object(paths, "DATA_DIR", profiles.directory(root, profile_id)),
                patch.object(profile_runtime.ProfileRuntime, "stop") as stop,
            ):
                with self.assertRaisesRegex(ValueError, "当前选中的角色不能删除"):
                    profile_runtime.delete_profile(profile_id)
            stop.assert_not_called()
            data = profiles.read(root)
            self.assertEqual(data["selected"], profile_id)
            self.assertIn(profile_id, data["profiles"])
            self.assertTrue(profiles.directory(root, profile_id).is_dir())

    def test_unselected_default_profile_can_be_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            default_dir = profiles.ensure_default_directory(root)
            profile_id = profiles.create(root, "当前角色")
            profiles.select(root, profile_id)
            with (
                patch.object(paths, "DATA_ROOT", root),
                patch.object(paths, "ACTIVE_PROFILE", profile_id),
                patch.object(paths, "DATA_DIR", profiles.directory(root, profile_id)),
                patch.object(profile_runtime.ProfileRuntime, "stop", return_value=["挂机"]),
                patch.object(profile_runtime.ProfileRuntime, "reload"),
            ):
                stopped = profile_runtime.delete_profile("default")
            self.assertEqual(stopped, ["挂机"])
            data = profiles.read(root)
            self.assertEqual(data["selected"], profile_id)
            self.assertNotIn("default", data["profiles"])
            self.assertFalse(default_dir.exists())
            profiles.ensure_default_directory(root)
            self.assertFalse(default_dir.exists())

    def test_prepare_profile_switch_stops_all_automation(self):
        calls = []
        lie = types.SimpleNamespace(
            stop_for_profile_switch=lambda: calls.extend(["lie", "movers"]),
        )
        runtime = types.ModuleType("runtime")
        runtime.lie = lie
        runtime.botrun = types.SimpleNamespace(
            stop_for_profile_switch=lambda: calls.append("bot")
        )
        navui = types.ModuleType("navui")
        navui.feature = types.SimpleNamespace(
            available=True, stop_for_profile_switch=lambda: calls.append("nav")
        )
        with patch.dict(sys.modules, {"runtime": runtime, "navui": navui}):
            stopped = profile_runtime.prepare_profile_switch()
        self.assertEqual(calls, [
            "lie", "movers", "nav", "bot",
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
                TIMESAVER_DATA_DIR=tmp,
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
        app.state.profile_service = build_profile_service()
        app.state.profile_service.stop = lambda: ["挂机"]
        app.state.profile_service.reload_state = lambda: None
        app.include_router(routes.router)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(paths, "DATA_ROOT", Path(tmp)),
            patch.object(paths, "ACTIVE_PROFILE", "default"),
            patch.object(paths, "DATA_DIR", Path(tmp) / "profiles" / "default"),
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
