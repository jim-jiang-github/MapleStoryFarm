# -*- coding: utf-8 -*-
"""导航调试接口在服务尚未绑定抓屏器时必须安全返回。"""

import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))
_TMP_DATA = tempfile.TemporaryDirectory(prefix="msf-nav-startup-")
os.environ.setdefault("TIMESAVER_DATA_DIR", _TMP_DATA.name)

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

    def test_calibration_physics_are_persisted_and_clamped_per_profile(self):
        base = dict(navdebug.dbg.cfg)
        got = navdebug._merge_saved(base, {
            "walk_speed": 245.0,
            "jump_gravity": 1800.0,
            "jump_takeoff_vy": 520.0,
        })
        self.assertEqual(got["walk_speed"], 245.0)
        self.assertEqual(got["jump_gravity"], 1800.0)
        self.assertEqual(got["jump_takeoff_vy"], 520.0)

        clamped = navdebug._clamp_cfg(dict(
            got, walk_speed=99999.0, jump_gravity=-1.0,
            jump_takeoff_vy=99999.0,
        ))
        self.assertEqual(clamped["walk_speed"], 1000.0)
        self.assertEqual(clamped["jump_gravity"], 0.0)
        self.assertEqual(clamped["jump_takeoff_vy"], 2000.0)

    def test_preload_initializes_navigation_during_service_start(self):
        from navui import feature as navfeature

        fake = SimpleNamespace(dbg=SimpleNamespace(ensure=Mock(return_value=True)))
        with (patch.object(navfeature, "available", True),
              patch.object(navfeature, "navdbg", fake)):
            self.assertTrue(navfeature.preload())
        fake.dbg.ensure.assert_called_once_with()

    def test_preload_fails_softly_when_setup_not_ready(self):
        from navui import feature as navfeature

        fake = SimpleNamespace(dbg=SimpleNamespace(ensure=Mock(return_value=False)))
        with (patch.object(navfeature, "available", True),
              patch.object(navfeature, "navdbg", fake)):
            self.assertFalse(navfeature.preload())
        fake.dbg.ensure.assert_called_once_with()

    def test_disabled_terrain_overlay_does_not_mark_stream_consumer(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        fake = SimpleNamespace(cfg={"nav_enabled": False}, mark_stream=Mock())
        with patch.object(navdebug, "dbg", fake):
            out = navdebug.nav_terrain_overlay(frame)
        self.assertIs(out, frame)
        fake.mark_stream.assert_not_called()

    def test_navdbg_state_poll_skips_localization_when_nav_disabled(self):
        fake = SimpleNamespace(
            cfg={"nav_enabled": False}, touch=Mock(), mark_page=Mock(),
            ensure=Mock(), state=Mock(return_value={"ok": True}))
        with patch.object(navdebug, "dbg", fake):
            response = asyncio.run(navdebug.state())
        self.assertEqual(response.status_code, 200)
        fake.touch.assert_called_once_with()
        fake.mark_page.assert_not_called()
        fake.ensure.assert_not_called()

    def test_navdbg_state_poll_keeps_localization_when_nav_enabled(self):
        fake = SimpleNamespace(
            cfg={"nav_enabled": True}, touch=Mock(), mark_page=Mock(),
            ensure=Mock(return_value=True), state=Mock(return_value={"ok": True}))
        with patch.object(navdebug, "dbg", fake):
            response = asyncio.run(navdebug.state())
        self.assertEqual(response.status_code, 200)
        fake.mark_page.assert_called_once_with()
        fake.ensure.assert_called_once_with()

    def test_auto_correct_anchor_uses_ground_residual_when_still(self):
        import time

        fake = SimpleNamespace(
            mode="idle",
            auto_run=False,
            calib={"running": False},
            cfg={"anchor_dy": 53.3, "mini_anchor_dy": 96.0},
            nav=SimpleNamespace(
                md=SimpleNamespace(ground_at=lambda x, y, tol=70.0, x_tol=0.0:
                                   ({"id": 28}, 485.0)),
                anchor_dy=96.0),
            graph=object(),
            _anchor_hist=[(time.monotonic() - 0.3 + i * 0.03,
                           342.4, 434.4) for i in range(8)],
            _log=Mock(),
            _cfg_file="unused.json",
        )
        st = {"ok": True, "mini": {"ok": True, "conf": 0.90}, "mode": "panorama",
              "player_source": "minimap", "nameplate": {"ok": False}}
        with patch.object(navdebug, "_save_cfg") as save:
            feet = navdebug.NavDebugger._auto_correct_anchor(
                fake, st, (342.4, 434.4), (342.4, 530.4))
        self.assertEqual(feet, (342.4, 485.0))
        self.assertEqual(fake.cfg["anchor_dy"], 53.3)
        self.assertEqual(fake.cfg["mini_anchor_dy"], 50.6)
        self.assertEqual(fake.nav.anchor_dy, 50.6)
        save.assert_called_once()

    def test_auto_correct_anchor_learns_nameplate_offset_separately(self):
        import time

        fake = SimpleNamespace(
            mode="idle",
            auto_run=False,
            calib={"running": False},
            cfg={"anchor_dy": 96.0, "mini_anchor_dy": 50.7},
            nav=SimpleNamespace(
                md=SimpleNamespace(ground_at=lambda x, y, tol=70.0, x_tol=0.0:
                                   ({"id": 516}, 1935.0)),
                anchor_dy=50.7),
            graph=object(),
            _anchor_hist=[(time.monotonic() - 0.3 + i * 0.03,
                           2017.5, 1881.7) for i in range(8)],
            _log=Mock(),
            _cfg_file="unused.json",
        )
        st = {"ok": True, "mini": {"ok": True, "conf": 0.86},
              "mode": "panorama", "player_source": "nameplate",
              "nameplate": {"ok": True}}
        with patch.object(navdebug, "_save_cfg") as save:
            feet = navdebug.NavDebugger._auto_correct_anchor(
                fake, st, (2017.5, 1881.7), (2017.5, 1977.7))

        self.assertAlmostEqual(feet[1], 1935.0, places=1)
        self.assertAlmostEqual(fake.cfg["anchor_dy"], 53.3, places=1)
        self.assertEqual(fake.cfg["mini_anchor_dy"], 50.7)
        self.assertEqual(fake.nav.anchor_dy, 50.7)
        save.assert_called_once()

    def test_grounded_minimap_fallback_repairs_low_nameplate_anchor(self):
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.cfg = {"anchor_dy": 53.3, "mini_anchor_dy": 40.7}
        dbg.nav = SimpleNamespace(md=SimpleNamespace(
            ground_at=lambda _x, y, tol=8.0, x_tol=0.0:
            ({"id": 15}, 125.0) if abs(y - 125.0) <= tol else None))
        st = {
            "ok": True,
            "player_source": "nameplate",
            "player_world": (923.156, 84.3),
            "mini": {"ok": True, "world": (920.3, 84.3)},
        }

        repaired, used = dbg._repair_grounded_source(st, "walk")

        self.assertTrue(used)
        self.assertEqual(repaired["player_source"], "minimap")
        self.assertEqual(repaired["player_world"], [920.3, 84.3])
        self.assertTrue(repaired["ground_fallback"])
        self.assertEqual(st["player_source"], "nameplate")

        _same, used_jump = dbg._repair_grounded_source(st, "jump")
        self.assertFalse(used_jump)

        st["player_world"] = (923.156, 71.7)
        _same, used_grounded = dbg._repair_grounded_source(st, "walk")
        self.assertFalse(used_grounded)

    def test_stabilizer_accepts_continuous_nameplate_when_mini_disagrees(self):
        from nav.stabilizer import ViewStabilizer

        def frame(pw, consistent):
            return {
                "player_world": [pw[0], pw[1]],
                "cam": {"M": [[1.0, 0.0, pw[0] - 500.0],
                               [0.0, 1.0, pw[1] - 300.0]], "ok": True},
                "mini": {"conf": 0.90},
                "consistent": consistent,
            }

        stab = ViewStabilizer()
        stab.update(frame((100.0, 200.0), True))
        pw, _M = stab.update(frame((105.0, 200.0), False))

        self.assertFalse(stab.last_rejected)
        self.assertGreater(pw[0], 100.0)

    def test_stabilizer_tracks_yellow_dot_when_nameplate_and_camera_are_lost(self):
        from nav.stabilizer import ViewStabilizer

        stab = ViewStabilizer()

        def minimap_only(x):
            return {
                "player_world": [x, 1995.0],
                "player_source": "minimap",
                "nameplate": {"ok": False},
                "cam": {"ok": False, "M": None},
                "mini": {"ok": True, "conf": 0.90},
            }

        pw, M = stab.update(minimap_only(-420.0))
        self.assertEqual(pw, (-420.0, 1995.0))
        self.assertIsNone(M)
        self.assertFalse(stab.last_rejected)

        pw, M = stab.update(minimap_only(-416.0))
        self.assertIsNone(M)
        self.assertFalse(stab.last_rejected)
        self.assertGreater(pw[0], -420.0)
        self.assertLess(pw[0], -416.0)

    def test_minimap_fallback_keeps_runtime_localization_gate_open(self):
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.info = {"loc_ok": False, "stab_bad": False,
                    "feet": [-420.0, 1995.0], "source": "minimap",
                    "dark": False}
        dbg._last_st = {"mini": {"ok": True},
                        "player_source": "minimap"}
        dbg._last_frame_at = 10.0
        dbg._last_localization_at = 0.0

        with patch("navui.debugger.time.monotonic", return_value=10.2):
            self.assertTrue(dbg._localization_safe())

        dbg._last_frame_at = 9.0
        with patch("navui.debugger.time.monotonic", return_value=10.2):
            self.assertFalse(dbg._localization_safe())

    def test_preview_goal_uses_resized_image_coordinates_and_starts_auto(self):
        class GoalDebugger:
            def __init__(self, to_world_result=(100.0, 200.0), view_m=None):
                self.lock = threading.RLock()
                self._frame_w = 1366.0
                self._last_st = ({"view_M": view_m} if view_m is not None
                                 else {})
                self.goal = None
                self.auto_run = False
                self.cfg = {"nav_enabled": False}
                self.world_points = []
                self.to_world_result = to_world_result
                self.auto_started = 0
                self.replanned = 0
                self.halted = 0
                self.err = ""
                self.replan_ok = True
                self.ov = SimpleNamespace(loc=SimpleNamespace(
                    to_world=lambda x, y: self.world_points.append((x, y))
                    or self.to_world_result))
                self.nav = SimpleNamespace(md=SimpleNamespace(
            ground_at=lambda x, y, tol=60.0, x_tol=0.0: None))

            def touch(self):
                pass

            def ensure(self):
                return True

            def refresh_localization(self, timeout=1.5):
                return True, ""

            def _log(self, _message):
                pass

            def _halt(self, _why):
                self.halted += 1
                self.auto_run = False

            def start_auto(self, refresh=True):
                self.auto_started += 1
                self.auto_run = True
                return True, "ok"

            def replan(self, preview=False):
                self.replanned += 1
                self.preview = preview
                return self.replan_ok

            def state(self):
                return {"goal": self.goal, "auto_run": self.auto_run}

        dbg = GoalDebugger()
        app = FastAPI()
        app.include_router(navdebug.router)
        with patch.object(navdebug, "dbg", dbg):
            with TestClient(app) as client:
                response = client.post("/api/navdbg/goal", json={
                    "x": 400, "y": 240,
                    "image_width": 800, "auto": True,
                })

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["ok"])
        # 800px 预览图上的 (400,240) 必须按原帧宽度 1366 换算。
        self.assertEqual(dbg.world_points, [(683.0, 409.8)])
        self.assertEqual(dbg.auto_started, 1)
        self.assertTrue(dbg.cfg["nav_enabled"])
        self.assertTrue(data["state"]["auto_run"])

    def test_auto_goal_clamps_nearby_edge_pixels_to_segment(self):
        class GoalDebugger:
            def __init__(self):
                self.lock = threading.RLock()
                self._frame_w = 1366.0
                self._last_st = {}
                self.goal = None
                self.auto_run = False
                self.err = ""
                self.cfg = {"nav_enabled": True}
                self.ground_calls = []
                self.ov = SimpleNamespace(loc=SimpleNamespace(
                    to_world=lambda _x, _y: (99.0, 120.0)))
                segment = {"id": 7, "x1": 100.0, "y1": 130.0,
                           "x2": 180.0, "y2": 130.0}

                def ground_at(x, y, tol=60.0, x_tol=0.0):
                    self.ground_calls.append((x, y, tol, x_tol))
                    return segment, 130.0

                self.nav = SimpleNamespace(md=SimpleNamespace(
                    ground_at=ground_at))

            def touch(self):
                pass

            def ensure(self):
                return True

            def refresh_localization(self, timeout=1.5):
                return True, ""

            def _log(self, _message):
                pass

            def _halt(self, _why):
                pass

            def start_auto(self, refresh=True):
                self.auto_run = True
                return True, "ok"

            def state(self):
                return {"goal": self.goal, "auto_run": self.auto_run}

        dbg = GoalDebugger()
        app = FastAPI()
        app.include_router(navdebug.router)
        with patch.object(navdebug, "dbg", dbg):
            with TestClient(app) as client:
                response = client.post("/api/navdbg/goal", json={
                    "x": 400, "y": 240,
                    "image_width": 800, "auto": True,
                })

        self.assertTrue(response.json()["ok"])
        self.assertEqual(dbg.ground_calls,
                         [(99.0, 120.0, 60.0, navdebug.GROUND_X_TOL)])
        self.assertEqual(dbg.goal, (100.0, 130.0))

    def test_preview_goal_plans_without_starting_auto_or_movement(self):
        class GoalDebugger:
            def __init__(self):
                self.lock = threading.RLock()
                self._frame_w = 1366.0
                self._last_st = {}
                self.goal = None
                self.auto_run = True
                self.err = ""
                self.replanned = 0
                self.halted = 0
                self.replan_ok = True
                self.preview = False
                self.ov = SimpleNamespace(loc=SimpleNamespace(
                    to_world=lambda _x, _y: (100.0, 200.0)))
                self.nav = SimpleNamespace(md=SimpleNamespace(
            ground_at=lambda x, y, tol=60.0, x_tol=0.0: None))

            def touch(self):
                pass

            def ensure(self):
                return True

            def _log(self, _message):
                pass

            def _halt(self, _why):
                self.halted += 1
                self.auto_run = False

            def replan(self, preview=False):
                self.replanned += 1
                self.preview = preview
                return self.replan_ok

            def start_auto(self, refresh=True):
                raise AssertionError("路线预览不能启动自动寻路")

            def state(self):
                return {"goal": self.goal, "auto_run": self.auto_run}

        dbg = GoalDebugger()
        app = FastAPI()
        app.include_router(navdebug.router)
        with patch.object(navdebug, "dbg", dbg):
            with TestClient(app) as client:
                response = client.post("/api/navdbg/goal", json={
                    "x": 400, "y": 240, "image_width": 800, "auto": False,
                })

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["ok"])
        self.assertTrue(data["reachable"])
        self.assertFalse(data["state"]["auto_run"])
        self.assertEqual(dbg.replanned, 1)
        self.assertEqual(dbg.halted, 1)
        self.assertTrue(dbg.preview)

        dbg.replan_ok = False
        dbg.err = "不可达：测试目标"
        with patch.object(navdebug, "dbg", dbg):
            with TestClient(app) as client:
                response = client.post("/api/navdbg/goal", json={
                    "x": 400, "y": 240, "image_width": 800, "auto": False,
                })
        data = response.json()
        self.assertFalse(data["ok"])
        self.assertFalse(data["reachable"])
        self.assertEqual(data["err"], "不可达：测试目标")

    def test_preview_goal_falls_back_to_minimap_view_camera(self):
        # Reuse the same endpoint contract when the panorama locator has no M
        # but the minimap already supplied a camera translation.
        class FallbackGoalDebugger:
            def __init__(self):
                self.lock = threading.RLock()
                self._frame_w = 1366.0
                self._last_st = {"view_M": [10.0, 20.0]}
                self.goal = None
                self.auto_run = False
                self.ov = SimpleNamespace(loc=SimpleNamespace(
                    to_world=lambda _x, _y: None))
                self.nav = SimpleNamespace(md=SimpleNamespace(
            ground_at=lambda x, y, tol=60.0, x_tol=0.0: None))

            def touch(self):
                pass

            def ensure(self):
                return True

            def refresh_localization(self, timeout=1.5):
                return True, ""

            def _log(self, _message):
                pass

            def _halt(self, _why):
                self.auto_run = False

            def start_auto(self, refresh=True):
                self.auto_run = True
                return True, "ok"

            def replan(self):
                return True

            def state(self):
                return {"goal": self.goal, "auto_run": self.auto_run}

        dbg = FallbackGoalDebugger()
        app = FastAPI()
        app.include_router(navdebug.router)
        with patch.object(navdebug, "dbg", dbg):
            with TestClient(app) as client:
                response = client.post("/api/navdbg/goal", json={
                    "x": 400, "y": 240,
                    "image_width": 800, "auto": True,
                })
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        self.assertEqual(dbg.goal, (693.0, 429.8))

    def test_unreachable_preview_keeps_reachable_prefix_and_red_tail(self):
        import collections

        walk = {"action": "walk", "from": [0.0, 0.0],
                "to": [10.0, 0.0], "dx": 10.0, "dy": 0.0, "dir": 1}
        blocked = {"from": [10.0, 0.0], "to": [100.0, 100.0]}
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.ensure = lambda: True
        dbg._localization_safe = lambda: True
        dbg.info = {"feet": [0.0, 0.0]}
        dbg.goal = (100.0, 100.0)
        dbg.graph = SimpleNamespace(
            path=lambda _start, _goal: (None, None, float("inf")),
            partial_path=lambda _start, _goal: (
                [0, 1], ["walk"], 1.0, blocked),
            steps=lambda _ids, _acts, start_xy=None, goal_xy=None,
                           continuous=False: [walk],
        )
        dbg._diagnose = lambda _pos: "不可达：测试目标"
        dbg._route_breakdown = lambda _ids, _acts: {
            "counts": {"walk": 1}}
        dbg.log = collections.deque(maxlen=20)
        dbg.ids = []
        dbg.steps = []
        dbg.step_i = 0
        dbg.cost = None
        dbg.route = None
        dbg.route_preview = False
        dbg.route_reachable = None
        dbg.route_blocked = None
        dbg._auto_plan_done = False
        dbg._cruise_active = True
        dbg._cruise_n = 3
        dbg._force_replan = True

        ok = dbg._replan_locked(preview=True)

        self.assertFalse(ok)
        self.assertEqual(dbg.steps, [walk])
        self.assertTrue(dbg.route_preview)
        self.assertFalse(dbg.route_reachable)
        self.assertEqual(dbg.route_blocked, blocked)
        self.assertFalse(dbg._cruise_active)
        self.assertTrue(any("绿色可达 1 步" in line for line in dbg.log))

    def test_replan_uses_fast_route_selected_by_astar(self):
        import collections

        route = {
            "action": "fast_route",
            "from": [1685.0, 1938.0],
            "to": [1975.0, 1665.0],
            "dx": 290.0, "dy": -273.0, "dir": 1,
            "route": {"rope_x": 2185.0},
        }
        path = Mock(return_value=([0, 1], ["fast_route"], 912.5))
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.ensure = lambda: True
        dbg._localization_safe = lambda: True
        dbg.info = {"feet": [1685.0, 1938.0]}
        dbg.goal = (1975.0, 1665.0)
        dbg.auto_run = False
        dbg.graph = SimpleNamespace(
            path=path,
            steps=Mock(return_value=[route]),
            edges=[{1: (912.5, "fast_route")}, {}],
            nodes=[(1685.0, 1938.0, 1), (1975.0, 1665.0, 2)],
            climb_cost=1.9,
        )
        dbg.log = collections.deque(maxlen=20)
        dbg.trail = collections.deque(maxlen=20)
        dbg.ids = []
        dbg.steps = []
        dbg.step_i = 9
        dbg.cost = None
        dbg.route = None
        dbg.route_preview = False
        dbg.route_reachable = None
        dbg.route_blocked = None
        dbg._auto_plan_done = False
        dbg._force_replan = True

        self.assertTrue(dbg._replan_locked(preview=True))
        self.assertEqual(dbg.steps, [route])
        self.assertEqual(dbg.step_i, 0)
        self.assertEqual(dbg.cost, 912.5)
        self.assertTrue(dbg.route_reachable)
        self.assertEqual(dbg.route["counts"], {"fast_route": 1})
        path.assert_called_once_with((1685.0, 1938.0), (1975.0, 1665.0))
        dbg.graph.steps.assert_called_once_with(
            [0, 1], ["fast_route"],
            start_xy=(1685.0, 1938.0), goal_xy=(1975.0, 1665.0),
            continuous=True)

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

    def test_main_preview_uses_view_camera_fallback_and_draws_next_action(self):
        real_loc = SimpleNamespace(
            M=None,
            md=SimpleNamespace(visible=lambda _rect: {
                "foothold": [
                    {"x1": 50, "y1": 80, "x2": 150, "y2": 80},
                    {"x1": 50, "y1": 50, "x2": 150, "y2": 50},
                ],
                "rope": [], "ladder": [],
            }),
        )
        dbg = SimpleNamespace(
            lock=threading.RLock(), cfg={
                "nav_enabled": True, "terrain_log_on": False,
                "hud_box_manual": None,
            },
            _last_st={"view_M": [10.0, 5.0], "mini": {}},
            _last_feet=None, _last_pw=None,
            ov=navdebug.Overlay(navdebug.StableLocator(real_loc)),
            nav=SimpleNamespace(loc=real_loc, mini=None),
            auto_run=True, mode="running",
            goal=[120.0, 75.0],
            steps=[{
                "from": [50.0, 50.0], "to": [150.0, 50.0],
                "action": "walk", "dx": 100.0,
            }],
            step_i=0,
            mark_stream=lambda: None,
            touch=lambda: None,
            ensure=lambda: True,
            _log=lambda _message: None,
        )
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        with patch.object(navdebug, "dbg", dbg):
            out = navdebug._nav_terrain_overlay_full(frame)
        self.assertTrue(np.any(out[75, 40:141] == (60, 235, 95)))
        self.assertTrue(np.any(out == (0, 210, 255)))
        self.assertTrue(np.any(out == (60, 130, 255)),
                        "预览应画出目标定位箭头")

        dbg.auto_run = False
        dbg.mode = "idle"
        with patch.object(navdebug, "dbg", dbg):
            idle = navdebug._nav_terrain_overlay_full(frame.copy())
        self.assertFalse(np.any(np.all(idle == (0, 210, 255), axis=2)))

    def test_view_stabilizer_camera_follows_normal_motion_without_ema_lag(self):
        from nav.stabilizer import ViewStabilizer

        v = ViewStabilizer()
        def frame(x, y):
            return {"player_world": [float(x), float(y)],
                    "cam": {"M": [[1, 0, x - 500], [0, 1, y - 300]],
                            "ok": True},
                    "mini": {"conf": 0.95}, "consistent": True}
        v.update(frame(100.0, 200.0))
        _, m = v.update(frame(104.0, 201.0))
        self.assertAlmostEqual(float(m[0, 2]), -396.0, places=3)
        self.assertAlmostEqual(float(m[1, 2]), -99.0, places=3)

    def test_jump_gate_uses_planned_shape_and_allows_small_position_noise(self):
        fake = SimpleNamespace(
            graph=SimpleNamespace(
                jump_up_for_link=lambda _dx: 75.0,
                jump_min_up=30.0),
            cfg={"jump_up": 90.0, "jump_up_dx": 75.0, "jump_dx": 105.0,
                 "jump_shape": True},
        )
        st = {"from": [340.5, 485.0], "to": [405.0, 425.0]}
        detail = navdebug.NavDebugger._jump_gate_detail(
            fake, (339.0, 482.0), st)
        self.assertTrue(detail["ok"], detail)
        self.assertEqual(detail["why"], "ok")
        far = navdebug.NavDebugger._jump_gate_detail(
            fake, (300.0, 482.0), st)
        self.assertFalse(far["ok"], far)

    def test_run_gate_tolerates_brief_panorama_loss_during_jump(self):
        import time
        fake = SimpleNamespace(
            _localization_safe=lambda: False,
            _last_st={"cam": {"ok": False}, "mini": {"ok": True}},
            info={"feet": [729.0, 362.3], "stab_bad": True},
            stab=SimpleNamespace(pw=(729.0, 312.3), teleport=False),
            _last_frame_at=time.monotonic(),
            _cam_lost_since=0.0,
            _last_loc_log=0.0,
            step_i=0,
            steps=[{"action": "jump"}],
            _log_loc_state=lambda *a, **kw: None,
        )
        gate = navdebug.NavDebugger._localization_safe_for_run
        self.assertTrue(gate(fake))
        self.assertTrue(gate(fake))
        fake._cam_lost_since -= 0.4
        self.assertFalse(gate(fake))
        fake._last_st["mini"]["ok"] = False
        fake._cam_lost_since = 0.0
        self.assertFalse(gate(fake))

    def test_run_gate_tolerates_brief_stabilizer_rejection_after_climb(self):
        import time
        fake = SimpleNamespace(
            _localization_safe=lambda: False,
            _last_st={"cam": {"ok": True}, "mini": {"ok": True}},
            info={"feet": [971.3, 134.2], "stab_bad": True},
            stab=SimpleNamespace(pw=(971.3, 83.6), teleport=False),
            _last_frame_at=time.monotonic(),
            _cam_lost_since=0.0,
            _last_loc_log=0.0,
            step_i=43,
            steps=[{"action": "walk"}],
            _log_loc_state=lambda *a, **kw: None,
        )
        gate = navdebug.NavDebugger._localization_safe_for_run
        self.assertTrue(gate(fake))
        fake._cam_lost_since -= 1.5
        self.assertTrue(gate(fake))
        fake._cam_lost_since -= 0.6
        self.assertFalse(gate(fake))

    def test_walk_brake_learns_from_overshoot_after_ladder_approach(self):
        import collections
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg._settle_step = {
            "action": "walk", "from": [1085.0, 365.0],
            "to": [1005.0, 365.0], "dx": -80.0,
        }
        dbg.pilot = SimpleNamespace(speed=120.0)
        dbg.cfg = {"speed_brake": 0.10}
        dbg._cfg_file = Path("unused.json")
        dbg.log = collections.deque(maxlen=10)
        with patch.object(navdebug, "_save_cfg") as save:
            dbg._learn_walk_brake((945.0, 362.0))
        self.assertGreater(dbg.cfg["speed_brake"], 0.20)
        self.assertLessEqual(dbg.cfg["speed_brake"], 0.50)
        self.assertTrue(any("[walk-brake]" in line for line in dbg.log))
        save.assert_called_once()

    def test_plan_reusable_keeps_reachable_jump_without_replan(self):
        jump = {"action": "jump", "from": [726.0, 360.0],
                "to": [795.0, 365.0], "dx": 69.0, "dy": 5.0}
        fake = SimpleNamespace(_jump_reach=lambda _feet, _st: None)
        self.assertTrue(
            navdebug.NavDebugger._plan_reusable(fake, (714.0, 362.0), jump))
        fake._jump_reach = lambda _feet, _st: (69.0, 5.0, 50.0)
        self.assertFalse(
            navdebug.NavDebugger._plan_reusable(fake, (714.0, 362.0), jump))

    def test_plan_reusable_keeps_climb_within_rope_approach_window(self):
        climb = {"action": "climb", "from": [975.0, 365.0],
                 "to": [975.0, 125.0], "rope_x": 975.0}
        fake = SimpleNamespace(cfg={"rope_jump_dx": 100.0})
        self.assertTrue(navdebug.NavDebugger._plan_reusable(
            fake, (1055.0, 362.0), climb))
        self.assertFalse(navdebug.NavDebugger._plan_reusable(
            fake, (1080.0, 362.0), climb))

    def test_fall_to_lower_floor_forces_replan_instead_of_reusing_route(self):
        jump = {"action": "jump", "from": [700.0, 365.0],
                "to": [760.0, 365.0]}
        self.assertFalse(navdebug.NavDebugger._left_planned_route(
            "jump", (758.0, 382.0), jump))
        self.assertTrue(navdebug.NavDebugger._left_planned_route(
            "jump", (758.0, 425.0), jump),
            "比计划落点低一层时必须丢弃旧路线并从实际位置重规划")
        self.assertTrue(navdebug.NavDebugger._left_planned_route(
            "jump", (840.0, 365.0), jump))

    def test_cruise_keeps_last_walk_before_climb_for_early_jump(self):
        def walk(x0, x1):
            return {"action": "walk", "dir": 1 if x1 > x0 else -1,
                    "from": [x0, 365.0], "to": [x1, 365.0]}

        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.steps = [walk(800.0, 840.0), walk(840.0, 900.0),
                     walk(900.0, 975.0),
                     {"action": "climb", "from": [975.0, 365.0],
                      "to": [975.0, 125.0], "rope_x": 975.0}]
        self.assertEqual(dbg._cruise_span(0), 3,
                         "抓绳前平路并入巡航，进入斜跳窗口后直接交给 climb")

    def test_cruise_merges_walk_grid_points_into_one_endpoint(self):
        def walk(x0, x1, *, precise=False):
            return {"action": "walk", "dir": 1 if x1 > x0 else -1,
                    "from": [x0, 125.0], "to": [x1, 125.0],
                    "dx": x1 - x0, "dy": 0.0, "precise": precise}

        seg = [walk(945.0, 975.0), walk(975.0, 1005.0),
               walk(1005.0, 1045.0, precise=True)]
        merged = navdebug.NavDebugger._merge_cruise_steps(seg)

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["from"], [945.0, 125.0])
        self.assertEqual(merged[0]["to"], [1045.0, 125.0])
        self.assertEqual(merged[0]["dx"], 100.0)
        self.assertEqual(merged[0]["merged_walk"], 3)
        self.assertTrue(merged[0]["precise"])

    def test_first_execution_step_does_not_call_short_cruise_head_a_noop(self):
        def walk(x0, x1):
            return {"action": "walk", "dir": -1 if x1 < x0 else 1,
                    "from": [x0, 485.0], "to": [x1, 485.0],
                    "dx": x1 - x0, "dy": 0.0}

        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.cfg = {"cruise": True}
        dbg.steps = [walk(325.2, 315.0), walk(315.0, 307.2),
                     walk(307.2, 299.8), walk(299.8, 31.0)]

        first = dbg._first_execution_step()

        self.assertEqual(first["from"], [325.2, 485.0])
        self.assertEqual(first["to"], [31.0, 485.0])
        self.assertEqual(first["dx"], -294.2)
        self.assertGreater(abs(first["dx"]), navdebug.CHAIN_ANY_DEV,
                           "连续巡航必须按整段位移判断，不能被首个8px网格误杀")

    def test_route_preview_draws_completed_and_planned_steps(self):
        overlay = SimpleNamespace(_p=lambda x, y: (float(x), float(y)))
        dbg = SimpleNamespace(step_i=1, steps=[
            {"action": "walk", "from": [10.0, 20.0], "to": [40.0, 20.0]},
            {"action": "walk", "from": [40.0, 20.0], "to": [70.0, 20.0]},
            {"action": "jump", "from": [70.0, 20.0], "to": [85.0, 55.0]},
        ])
        out = np.zeros((80, 100, 3), dtype=np.uint8)
        navdebug._draw_route_preview(out, dbg, overlay)
        self.assertTrue(np.any(out == navdebug.COLOR_DONE),
                        "已执行的预规划步骤应保留暗绿路线")
        self.assertTrue(np.any(out == navdebug.COLOR_REACHABLE),
                        "规划器确认可达的后续步骤应显示为绿色")
        self.assertTrue(np.any(out == navdebug.COLOR_NODE),
                        "后续节点应显示紫色点")

    def test_route_preview_includes_first_step_before_auto_starts(self):
        overlay = SimpleNamespace(_p=lambda x, y: (float(x), float(y)))
        dbg = SimpleNamespace(step_i=0, steps=[{
            "action": "walk", "from": [10.0, 20.0], "to": [60.0, 20.0],
        }])
        out = np.zeros((50, 80, 3), dtype=np.uint8)
        navdebug._draw_route_preview(out, dbg, overlay)
        self.assertTrue(np.any(out == navdebug.COLOR_REACHABLE))

    def test_route_preview_marks_unreachable_tail_in_red(self):
        overlay = SimpleNamespace(_p=lambda x, y: (float(x), float(y)))
        dbg = SimpleNamespace(
            step_i=0,
            steps=[{
                "action": "walk", "from": [5.0, 10.0],
                "to": [30.0, 10.0],
            }],
            route_preview=True,
            route_reachable=False,
            route_blocked={"from": [30.0, 10.0], "to": [70.0, 35.0]},
        )
        out = np.zeros((60, 90, 3), dtype=np.uint8)
        navdebug._draw_route_preview(out, dbg, overlay)
        self.assertTrue(np.any(out == navdebug.COLOR_REACHABLE),
                        "最远可达部分应保持绿色")
        self.assertTrue(np.any(out == navdebug.COLOR_REST),
                        "断开到目标的最后一段应显示为红色")

    def test_route_preview_merges_continuous_walk_steps_into_one_span(self):
        steps = [
            {"action": "walk", "dir": 1,
             "from": [0.0, 20.0], "to": [40.0, 20.0]},
            {"action": "walk", "dir": 1,
             "from": [40.0, 20.0], "to": [80.0, 20.0]},
            {"action": "walk", "dir": 1,
             "from": [80.0, 20.0], "to": [120.0, 20.0]},
            {"action": "jump", "dir": 1,
             "from": [120.0, 20.0], "to": [160.0, 0.0]},
        ]
        spans = list(navdebug._route_display_spans(steps, step_i=0))
        self.assertEqual([(a, b, first["action"], last["to"])
                          for a, b, first, last, _done in spans], [
            (0, 2, "walk", [120.0, 20.0]),
            (3, 3, "jump", [160.0, 0.0]),
        ])

    def test_route_preview_expands_continuous_route_children(self):
        outer = {
            "action": "continuous_route",
            "from": [10.0, 20.0], "to": [160.0, 0.0],
            "steps": [
                {"action": "walk", "dir": 1,
                 "from": [10.0, 20.0], "to": [70.0, 20.0]},
                {"action": "drop", "dir": 1,
                 "from": [70.0, 20.0], "to": [90.0, 60.0]},
                {"action": "fast_route", "dir": 1,
                 "from": [90.0, 60.0], "to": [160.0, 0.0]},
            ],
        }

        spans = list(navdebug._route_display_spans(
            [outer], step_i=0, active_child=1))

        self.assertEqual(
            [(first["action"], done) for _a, _b, first, _last, done in spans],
            [("walk", True), ("drop", False), ("fast_route", False)])
        self.assertEqual(spans[-1][3]["to"], [160.0, 0.0])

    def test_fast_route_preview_shows_rope_and_platform_segments(self):
        step = {
            "action": "fast_route",
            "from": [1685.0, 1938.0],
            "to": [1975.0, 1665.0],
            "route": {
                "ground_y": 1935.0,
                "approach_x": 2125.0,
                "rope_x": 2185.0,
                "rope_top_y": 1725.0,
                "platform_y": 1725.0,
            },
        }

        points = navdebug._fast_route_display_points(step)

        self.assertEqual(points, [
            [1685.0, 1938.0],
            [2125.0, 1935.0],
            [2185.0, 1845.0],
            [2185.0, 1725.0],
            [1975.0, 1665.0],
        ])

    def test_continuous_route_display_uses_active_child_index(self):
        steps = [{
            "action": "continuous_route",
            "steps": [
                {"action": "walk", "from": [0.0, 0.0], "to": [40.0, 0.0]},
                {"action": "drop", "from": [40.0, 0.0], "to": [60.0, 40.0]},
            ],
        }]
        dbg = SimpleNamespace(
            steps=steps, step_i=0,
            pilot=SimpleNamespace(
                step=steps[0],
                _continuous_route_state={"index": 1}),
        )

        shown, shown_i = navdebug._route_display_plan(
            steps, 0, navdebug._active_continuous_child(dbg))

        self.assertEqual([s["action"] for s in shown], ["walk", "drop"])
        self.assertEqual(shown_i, 1)

    def test_stop_request_releases_input_before_waiting_for_debug_lock(self):
        cancel = threading.Event()
        fake = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        fake.lock = threading.Lock()
        fake.lock.acquire()                 # 模拟后台 tick 仍持有总锁
        fake.mode = "running"
        fake.auto_run = True
        fake._auto_next = True
        fake._active_cancel = cancel
        fake._active_stop_reason = ""
        fake.cfg = {"nav_enabled": True}
        temp_dir = tempfile.TemporaryDirectory(prefix="nav-stop-config-")
        self.addCleanup(temp_dir.cleanup)
        fake._cfg_file = Path(temp_dir.name) / "navdbg.json"
        fake._log = Mock()
        fake._halt = Mock()
        fake.state = Mock(return_value={"mode": "idle"})
        fake.touch = Mock()
        fake.release = Mock()
        base_release = Mock()
        fake.sender = SimpleNamespace(sender=SimpleNamespace(
            release_all=base_release))
        fake.pilot = SimpleNamespace(release_all=Mock())
        result = []

        def call_stop():
            result.append(asyncio.run(navdebug.stop()))

        with patch.object(navdebug, "dbg", fake):
            worker = threading.Thread(target=call_stop)
            worker.start()
            try:
                self.assertTrue(cancel.wait(0.2),
                                "停止信号必须在等待总锁前立即置位")
                deadline = time.monotonic() + 0.2
                while (not fake.pilot.release_all.called
                       and time.monotonic() < deadline):
                    time.sleep(0.005)
                self.assertTrue(fake.pilot.release_all.called)
                self.assertTrue(fake.release.called)
                self.assertTrue(base_release.called)
                worker.join(0.2)
                self.assertFalse(worker.is_alive(),
                                 "停止接口不能在等待总锁时阻塞响应")
                self.assertTrue(result)
                self.assertEqual(result[0].status_code, 200)
            finally:
                if fake.lock.locked():
                    fake.lock.release()
                worker.join(1.0)

        self.assertFalse(worker.is_alive())
        deadline = time.monotonic() + 0.2
        while not fake._halt.called and time.monotonic() < deadline:
            time.sleep(0.005)
        fake._halt.assert_called_once_with("页面上点了急停")
        deadline = time.monotonic() + 0.5
        while (not fake._cfg_file.exists()
               and time.monotonic() < deadline):
            time.sleep(0.005)
        self.assertFalse(fake.cfg["nav_enabled"])
        saved = json.loads(fake._cfg_file.read_text(encoding="utf-8"))
        self.assertFalse(saved["nav_enabled"])

    def test_navigation_pages_expose_always_visible_stop_button(self):
        index = (ROOT / "webui" / "index.html").read_text(encoding="utf-8")
        nav = (ROOT / "webui" / "navdbg.html").read_text(encoding="utf-8")

        self.assertIn('id="navStopBtn"', index)
        self.assertIn('id="navFloatingStop"', index)
        self.assertIn('class="navStopButton"', index)
        self.assertIn("nav-path-active", index)
        self.assertIn('/api/navdbg/stop', index)
        preview = index[index.index('<div class="preview-controls">'):
                        index.index('<div class="lie-mobile-hud"')]
        self.assertLess(
            preview.index('id="navFloatingStop"'), preview.index('id="bgBtn"'))
        self.assertRegex(
            index,
            r"#navFloatingStop \{\s*display:none; width:26px; height:26px;"
            r"[\s\S]*?pointer-events:auto;[\s\S]*?\}")
        stop_start = index.index("async function stopNavigationNow")
        stop_source = index[stop_start:
                            index.index('document.addEventListener("keydown"',
                                        stop_start)]
        self.assertIn("window.setNavEnabledUi(false)", stop_source)
        self.assertIn("window.navEnabled = false", stop_source)
        self.assertIn('id="btnStopTop"', nav)
        self.assertIn("$('btnStopTop').onclick = stopNavigation", nav)

    def test_to_climb_walk_ends_at_early_jump_window(self):
        from nav.pilot import Pilot
        step = {"action": "walk", "from": [900.0, 365.0],
                "to": [975.0, 365.0], "dx": 75.0, "dy": 0.0,
                "dir": 1, "to_climb": True}
        pilot = Pilot(lambda _name, _down: None, tol={"rope_jump_dx": 100})
        pilot.set_plan([step])
        pilot._begin_step((920.0, 362.0))
        done, want = pilot._control(step, "walk", 920.0, 362.0, 0.05)
        self.assertTrue(done)
        self.assertEqual(want, set())

        far = Pilot(lambda _name, _down: None, tol={"rope_jump_dx": 100})
        far.set_plan([step])
        far._begin_step((850.0, 362.0))
        done, want = far._control(step, "walk", 850.0, 362.0, 0.05)
        self.assertFalse(done)
        self.assertEqual(want, {"right"},
                         "离绳 125px 时仍继续走，进入 100px 窗口就交给斜跳")

    def test_climb_inside_window_jumps_diagonally_to_rope(self):
        from nav.pilot import Pilot

        step = {"action": "climb", "from": [975.0, 365.0],
                "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
                "dir": 0, "rope_x": 975.0, "rope": [125.0, 365.0],
                "climb_dir": "up"}
        pilot = Pilot(lambda _name, _down: None,
                      tol={"rope_jump_dx": 100, "speed_brake": 0.30})
        pilot.set_plan([step])
        pilot._begin_step((920.0, 365.0))
        done, want = pilot._control(step, "climb", 920.0, 365.0, 0.05)
        self.assertFalse(done)
        self.assertEqual(want, {"right", "up"})
        self.assertTrue(pilot.jumped)
        self.assertIn("jumpgrab", pilot.note)

        exact = Pilot(lambda _name, _down: None,
                      tol={"rope_jump_dx": 100})
        exact.set_plan([step])
        exact._begin_step((975.0, 365.0))
        done, want = exact._control(step, "climb", 975.0, 365.0, 0.05)
        self.assertFalse(done)
        self.assertEqual(want, {"up"},
                         "已经停在绳子正下方时直接按上，不再横移或起跳")

    def test_auto_roll_continues_only_non_precision_action_chains(self):
        roll = navdebug.NavDebugger._auto_roll_continue
        feet = (100.0, 365.0)
        prev_jump = {"action": "jump", "from": [80.0, 365.0],
                     "to": [100.0, 365.0]}
        prev_drop = {"action": "drop", "from": [100.0, 300.0],
                     "to": [100.0, 365.0]}
        prev_climb = {"action": "climb", "from": [100.0, 180.0],
                      "to": [100.0, 365.0]}
        walk = {"action": "walk", "from": [100.0, 365.0],
                "to": [180.0, 365.0], "dir": 1}
        drop = {"action": "drop", "from": [100.0, 365.0],
                "to": [100.0, 480.0]}
        climb = {"action": "climb", "from": [100.0, 365.0],
                 "to": [100.0, 125.0], "rope_x": 100.0}
        walk_to_climb = {"action": "walk", "from": [100.0, 365.0],
                         "to": [180.0, 365.0], "dir": 1,
                         "to_climb": True}
        walk_to_jump = {"action": "walk", "from": [100.0, 365.0],
                        "to": [180.0, 365.0], "dir": 1,
                        "to_jump": True}
        walk_to_walk = {"action": "walk", "from": [100.0, 365.0],
                        "to": [180.0, 365.0], "dir": 1}
        jump = {"action": "jump", "from": [100.0, 365.0],
                "to": [160.0, 300.0], "dir": 1}

        self.assertFalse(roll(prev_jump, walk, feet),
                         "跳跃落地后必须先停稳，避免残余水平速度带入下一段")
        self.assertTrue(roll(prev_drop, walk, feet))
        self.assertTrue(roll(prev_climb, walk, feet))
        self.assertTrue(roll(walk, drop, feet))
        self.assertTrue(roll(walk, climb, feet))
        self.assertTrue(roll(walk, walk_to_climb, feet),
                        "抓绳前的最后一段平路应直接续跑，不滑到绳心附近")
        self.assertFalse(roll(walk, walk_to_jump, feet),
                         "跳板前对齐步必须先松键站稳，不能带着惯性续跑")
        self.assertTrue(roll(walk, walk_to_walk, feet),
                        "普通同向平路直接续跑，不在每个网格节点停顿")
        self.assertFalse(roll(walk, jump, feet),
                         "普通 walk 不能带着速度直接接向上跳")
        self.assertFalse(roll(prev_jump, walk, feet, force_replan=True))
        self.assertFalse(
            roll(prev_jump, walk, (60.0, 365.0)),
            "落地落后下一段起点太多必须重新规划，不能按旧短步续跑")
        reverse_walk = {"action": "walk", "from": [100.0, 365.0],
                        "to": [180.0, 365.0], "dir": 1}
        left_jump = {"action": "jump", "from": [140.0, 365.0],
                     "to": [100.0, 365.0], "dir": -1}
        self.assertFalse(
            roll(left_jump, reverse_walk, feet),
            "跳跃落地后方向反转必须站稳，不能带着残余惯性直接续跑")
        self.assertFalse(roll(walk, walk_to_walk, (20.0, 365.0)),
                         "上一段提前结束时，离下一段起点很远必须先校对/重规划")
        self.assertFalse(
            roll(walk, drop, (70.0, 365.0)),
            "离下穿起点还差30px时不能抢跑，否则下落途中会错过目标平台")

    def test_plan_is_not_reused_after_jump_when_landing_misses_next_walk(self):
        prev = {"action": "jump", "from": [741.6, 485.0],
                "to": [694.2, 425.0]}
        nxt = {"action": "walk", "from": [694.2, 425.0],
               "to": [714.0, 425.0], "dir": 1}
        fake = SimpleNamespace(
            steps=[prev, nxt], step_i=1,
            cfg={"rope_jump_dx": 100.0},
        )
        self.assertFalse(navdebug.NavDebugger._plan_reusable(
            fake, (661.0, 425.0), nxt))
        self.assertTrue(navdebug.NavDebugger._plan_reusable(
            fake, (700.0, 425.0), nxt))

    def test_webui_polling_is_not_an_execution_safety_gate(self):
        import inspect

        source = inspect.getsource(navdebug.NavDebugger._tick)
        self.assertNotIn("HEARTBEAT_SEC", source)
        self.assertNotIn("last_beat", source)
        self.assertIn("WebUI 只是观察器", source)

    def test_finish_arrival_clears_route_goal_and_trail_and_releases_keys(self):
        import collections
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.lock = threading.RLock()
        dbg.pilot = Mock()
        dbg.release = Mock()
        dbg.mode = "settling"
        dbg.auto_run = True
        dbg._auto_next = True
        dbg.err = "old"
        dbg.steps = [{"action": "walk"}]
        dbg.ids = [1]
        dbg.step_i = 1
        dbg.cost = 10.0
        dbg.route = {"walk": 1}
        dbg.route_preview = True
        dbg.route_reachable = False
        dbg.route_blocked = {"from": [0, 0], "to": [1, 1]}
        dbg.goal = (100.0, 365.0)
        dbg.trail = collections.deque([(100.0, 365.0)])
        dbg._cruise_active = True
        dbg._cruise_n = 3
        dbg._auto_plan_done = False
        dbg._settle_step = {"action": "walk"}
        dbg._pilot_trace_prev = ["trace"]
        dbg._force_replan = True
        dbg._settle_hist = collections.deque([(100.0, 365.0)])
        dbg.settle_until = 999.0
        dbg.settle_deadline = 999.0
        dbg.cfg = {"nav_enabled": True}
        dbg._cfg_file = None
        dbg.info = {}
        dbg.log = collections.deque(maxlen=20)

        dbg._finish_arrival()

        self.assertFalse(dbg.auto_run)
        self.assertFalse(dbg._auto_next)
        self.assertEqual(dbg.mode, "idle")
        self.assertIsNone(dbg.goal)
        self.assertEqual(dbg.steps, [])
        self.assertEqual(dbg.ids, [])
        self.assertEqual(dbg.step_i, 0)
        self.assertFalse(dbg.route_preview)
        self.assertIsNone(dbg.route_reachable)
        self.assertIsNone(dbg.route_blocked)
        self.assertEqual(len(dbg.trail), 0)
        self.assertIsNone(dbg.pilot)
        self.assertFalse(dbg.cfg["nav_enabled"],
                         "到达后必须立即停止地形和路线标注")
        dbg.release.assert_called_once_with()
        self.assertTrue(dbg._auto_plan_done)

    def test_goal_snaps_vertically_to_first_surface_below_click(self):
        from navui import debugger as navdebug

        class Md:
            footholds = [
                {"x1": 0.0, "y1": 100.0, "x2": 100.0, "y2": 100.0},
                {"x1": 0.0, "y1": 200.0, "x2": 100.0, "y2": 200.0},
            ]
            ropes = [{"x": 60.0, "y1": 120.0, "y2": 260.0}]
            ladders = []

            @staticmethod
            def seg_y_at(seg, x):
                return seg["y1"] if seg["x1"] <= x <= seg["x2"] else None

        md = Md()
        self.assertEqual(navdebug.snap_goal_downward(md, 40.0, 40.0),
                         (40.0, 100.0, "ground"))
        self.assertEqual(navdebug.snap_goal_downward(md, 40.0, 140.0),
                         (40.0, 200.0, "ground"),
                         "只能向下找当前点击后的第一个地面")
        self.assertEqual(navdebug.snap_goal_downward(md, 62.0, 150.0),
                         (60.0, 150.0, "rope"),
                         "点到绳子附近应优先落在第一处绳身")
        self.assertIsNone(navdebug.snap_goal_downward(md, 40.0, 500.0),
                          "下方无表面时不能保留半空目标")

    def test_goal_snap_corrects_low_resolution_minimap_click_error(self):
        from navui import debugger as navdebug

        class Md:
            footholds = [
                {"x1": 0.0, "y1": 100.0, "x2": 100.0, "y2": 100.0},
                {"x1": 0.0, "y1": 300.0, "x2": 100.0, "y2": 300.0},
            ]
            ropes = []
            ladders = []

            @staticmethod
            def seg_y_at(seg, x):
                return seg["y1"] if seg["x1"] <= x <= seg["x2"] else None

        md = Md()
        self.assertEqual(
            navdebug.snap_goal_downward(
                md, 40.0, 112.0, fallback_x_tol=48.0, ground_y_tol=18.0),
            (40.0, 100.0, "ground"),
            "点击稍微落在可见平台线下方时，应修正回最近的平台",
        )
        self.assertEqual(
            navdebug.snap_goal_downward(
                md, 120.0, 80.0, fallback_x_tol=48.0, ground_y_tol=18.0),
            (100.0, 100.0, "ground"),
            "点击落在小地图平台边缘外侧时，应吸附到附近平台",
        )
        self.assertIsNone(
            navdebug.snap_goal_downward(
                md, 200.0, 80.0, fallback_x_tol=48.0, ground_y_tol=18.0),
            "超出合理像素误差后仍不能悬空生成目标",
        )

    def test_navigation_on_rope_exits_toward_goal_height(self):
        from nav.navgraph import NavGraph

        graph = NavGraph.__new__(NavGraph)
        rope = {"x": 246.0, "ya": 1579.0, "yb": 2078.0, "kind": "rope"}
        graph.on_rope = lambda x, y: rope
        graph.step_len = 40.0
        starts = []
        graph.nearest = lambda x, y: starts.append((x, y)) or 10

        self.assertEqual(
            graph._path_start_node((238.0, 1614.0), goal_xy=(594.0, 942.0)),
            10,
        )
        self.assertEqual(starts[-1], (246.0, 1579.0),
                         "目标在上方时应从绳顶地面节点开始规划")

        graph._path_start_node((238.0, 1800.0), goal_xy=(594.0, 2200.0))
        self.assertEqual(starts[-1], (246.0, 2078.0),
                         "目标在下方时应从绳底地面节点开始规划")

        steps = graph.steps(
            [], [], start_xy=(238.0, 1614.0), goal_xy=(594.0, 942.0),
        )
        self.assertEqual(steps[0]["action"], "climb")
        self.assertEqual(steps[0]["climb_dir"], "up")
        self.assertEqual(steps[0]["to"], [246.0, 1579.0])

    def test_goal_minimap_point_is_converted_on_backend(self):
        from navui import debugger as navdebug

        class Frame:
            shape = (768, 1366, 3)

        class Grabber:
            @staticmethod
            def snapshot():
                return Frame()

        class Locator:
            cw = 127.0
            ch = 118.0
            last = {
                "canvas": [22.5, 155.5],
                "world": [238.0, 1918.0],
                "win": [0.0, 0.0],
            }

            @staticmethod
            def _hud_crop(frame, normalize=True):
                return object(), [9.0, 82.0, 136.0, 200.0], 1.0, 1.0

            @staticmethod
            def canvas_to_world(px, py):
                return px * 16.0, py * 16.0

        class Nav:
            mini = Locator()

        class Debugger:
            grabber = Grabber()
            nav = Nav()

        point = navdebug._goal_world_from_minimap(
            Debugger(), 62.5 / 1366.0, 98.0 / 768.0)
        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 734.0, places=4)
        self.assertAlmostEqual(point[1], -314.0, places=4)

    def test_new_goal_always_clears_previous_settling_before_start_auto(self):
        class GoalDebugger:
            def __init__(self):
                self.lock = threading.RLock()
                self._frame_w = 1366.0
                self._last_st = {}
                self.goal = None
                self.auto_run = False
                self._auto_next = True
                self.mode = "settling"
                self.settle_until = 123.0
                self.settle_deadline = 456.0
                self._settle_step = {"action": "walk"}
                self.halted = 0
                self.auto_started = 0
                self.ncalls = []
                self.ov = SimpleNamespace(loc=SimpleNamespace(
                    to_world=lambda _x, _y: (100.0, 200.0)))
                self.nav = SimpleNamespace(md=SimpleNamespace(
            ground_at=lambda x, y, tol=60.0, x_tol=0.0: ({"id": 1}, 365.0)))

            def touch(self):
                pass

            def ensure(self):
                return True

            def refresh_localization(self, timeout=1.5):
                return True, ""

            def _log(self, _message):
                pass

            def _halt(self, _why):
                self.halted += 1
                self.mode = "idle"
                self._auto_next = False

            def start_auto(self, refresh=True):
                self.auto_started += 1
                self.auto_run = True
                return True, "ok"

            def state(self):
                return {"goal": self.goal, "auto_run": self.auto_run,
                        "mode": self.mode}

        dbg = GoalDebugger()
        app = FastAPI()
        app.include_router(navdebug.router)
        with patch.object(navdebug, "dbg", dbg):
            with TestClient(app) as client:
                response = client.post("/api/navdbg/goal", json={
                    "x": 400, "y": 240,
                    "image_width": 800, "auto": True,
                })

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])
        self.assertEqual(dbg.halted, 1)
        self.assertEqual(dbg.mode, "idle")
        self.assertEqual(dbg.settle_until, 0.0)
        self.assertEqual(dbg.settle_deadline, 0.0)
        self.assertIsNone(dbg._settle_step)
        self.assertFalse(dbg._auto_next)
        self.assertEqual(dbg.auto_started, 1)

    def test_new_goal_interrupts_running_route_before_refresh(self):
        class GoalDebugger:
            def __init__(self):
                self.lock = threading.RLock()
                self._frame_w = 1366.0
                self._last_st = {}
                self.goal = (10.0, 20.0)
                self.auto_run = True
                self._auto_next = False
                self.mode = "running"
                self._still_n = 4
                self.halted = 0
                self.started = 0
                self.refresh_seen = None

            def touch(self):
                pass

            def refresh_localization(self, timeout=0.8):
                self.refresh_seen = (self.auto_run, self.mode,
                                     self.halted)
                return False, "定位刷新失败"

            def _halt(self, _why):
                self.halted += 1
                self.mode = "idle"

            def start_auto(self, refresh=True):
                self.started += 1
                return True, ""

            def state(self):
                return {"goal": self.goal, "mode": self.mode}

        dbg = GoalDebugger()
        app = FastAPI()
        app.include_router(navdebug.router)
        with patch.object(navdebug, "dbg", dbg):
            with TestClient(app) as client:
                response = client.post("/api/navdbg/goal", json={
                    "x": 400, "y": 240,
                    "image_width": 800, "auto": True,
                })

        data = response.json()
        self.assertFalse(data["ok"])
        self.assertEqual(data["err"], "定位刷新失败")
        self.assertEqual(dbg.refresh_seen, (False, "idle", 1))
        self.assertEqual(dbg.halted, 1)
        self.assertEqual(dbg.started, 0)


    def test_refresh_localization_clears_minimap_cache_and_waits_for_fresh_frame(self):
        import time
        from navui import debugger as navdebug

        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.lock = threading.RLock()
        dbg.last_beat = 0.0
        dbg.err = ""
        dbg._force_refresh_t = 0.0
        dbg._last_localization_at = 0.0
        dbg.info = {"loc_ok": True, "stab_bad": False,
                    "mini_ok": False, "mini_conf": 0.3, "dark": False}
        reset = Mock()
        dbg.nav = SimpleNamespace(mini=SimpleNamespace(
            reset_match_cache=reset))
        dbg.ov = SimpleNamespace(loc=SimpleNamespace(M=np.eye(2, 3)))
        dbg.ensure = Mock(return_value=True)
        dbg._localization_safe = Mock(return_value=True)

        def fresh_frame(_delay):
            dbg._last_localization_at = time.monotonic()

        with patch.object(navdebug.time, "sleep", side_effect=fresh_frame):
            ok, msg = dbg.refresh_localization(timeout=0.5)

        self.assertTrue(ok, msg)
        reset.assert_called_once_with()
        self.assertEqual(dbg._force_refresh_t, 0.0)

        # 已新鲜且可靠的定位不能再次清缓存或等待下一帧。
        dbg._last_localization_at = time.monotonic()
        dbg.info = {"loc_ok": True, "stab_bad": False,
                    "mini_ok": True, "mini_conf": 0.9, "dark": False}
        reset.reset_mock()
        with patch.object(navdebug.time, "sleep",
                          side_effect=AssertionError("unexpected wait")):
            ok, msg = dbg.refresh_localization()
        self.assertTrue(ok, msg)
        reset.assert_not_called()

    def test_exact_goal_requires_ground_and_rejects_midair_pass(self):
        from navui import debugger as navdebug

        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.goal = (640.0, 425.0)
        dbg.nav = SimpleNamespace(md=SimpleNamespace(
            ground_at=lambda _x, y, tol=8.0, x_tol=0.0: ("ground", 425.0)
            if abs(y - 425.0) <= tol else None))

        self.assertTrue(dbg._at_goal((640.0, 425.0)))
        self.assertTrue(dbg._at_goal((645.0, 426.0)))
        self.assertTrue(dbg._at_goal((658.0, 425.0)), "20px 验收带内应算到达")
        self.assertFalse(dbg._at_goal((661.0, 425.0)), "横向超过 20px")
        self.assertFalse(dbg._at_goal((640.0, 446.0)),
                         "下落途中擦过目标高度不能算到达")

    def test_goal_arrival_requires_consecutive_still_frames(self):
        dbg = navdebug.NavDebugger.__new__(navdebug.NavDebugger)
        dbg.goal = (640.0, 425.0)
        dbg.nav = SimpleNamespace(md=SimpleNamespace(
            ground_at=lambda _x, y, tol=8.0, x_tol=0.0: ("ground", 425.0)
            if abs(y - 425.0) <= tol else None))

        dbg._still_n = navdebug.GOAL_SETTLE_FRAMES - 1
        self.assertFalse(dbg._settled_at_goal((641.0, 425.0)),
                         "静止帧数不够时，滑行中经过目标圈不算到达")
        dbg._still_n = navdebug.GOAL_SETTLE_FRAMES
        self.assertTrue(dbg._settled_at_goal((641.0, 425.0)))
        dbg._still_n = navdebug.GOAL_SETTLE_FRAMES
        self.assertFalse(dbg._settled_at_goal((665.0, 425.0)))


if __name__ == "__main__":
    unittest.main()
