# -*- coding: utf-8 -*-
"""导航调试接口在服务尚未绑定抓屏器时必须安全返回。"""

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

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

    def test_auto_correct_anchor_uses_ground_residual_when_still(self):
        import time

        fake = SimpleNamespace(
            mode="idle",
            auto_run=False,
            calib={"running": False},
            cfg={"anchor_dy": 96.0},
            nav=SimpleNamespace(
                md=SimpleNamespace(ground_at=lambda x, y, tol=70.0:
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
        self.assertEqual(fake.cfg["anchor_dy"], 50.6)
        self.assertEqual(fake.nav.anchor_dy, 50.6)
        save.assert_called_once()

    def test_preview_goal_uses_resized_image_coordinates_and_starts_auto(self):
        class GoalDebugger:
            def __init__(self, to_world_result=(100.0, 200.0), view_m=None):
                self.lock = threading.RLock()
                self._frame_w = 1366.0
                self._last_st = ({"view_M": view_m} if view_m is not None
                                 else {})
                self.goal = None
                self.auto_run = False
                self.world_points = []
                self.to_world_result = to_world_result
                self.auto_started = 0
                self.ov = SimpleNamespace(loc=SimpleNamespace(
                    to_world=lambda x, y: self.world_points.append((x, y))
                    or self.to_world_result))
                self.nav = SimpleNamespace(md=SimpleNamespace(
                    ground_at=lambda x, y, tol=60.0: None))

            def touch(self):
                pass

            def ensure(self):
                return True

            def refresh_localization(self, timeout=1.5):
                return True, ""

            def _log(self, _message):
                pass

            def start_auto(self, refresh=True):
                self.auto_started += 1
                self.auto_run = True
                return True, "ok"

            def replan(self):
                return True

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
        self.assertTrue(data["state"]["auto_run"])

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
                    ground_at=lambda x, y, tol=60.0: None))

            def touch(self):
                pass

            def ensure(self):
                return True

            def refresh_localization(self, timeout=1.5):
                return True, ""

            def _log(self, _message):
                pass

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
            "action": "walk", "from": [1005.0, 365.0],
            "to": [975.0, 365.0], "dx": -30.0,
        }
        dbg.pilot = SimpleNamespace(speed=120.0)
        dbg.cfg = {"speed_brake": 0.10}
        dbg._cfg_file = Path("unused.json")
        dbg.log = collections.deque(maxlen=10)
        with patch.object(navdebug, "_save_cfg") as save:
            dbg._learn_walk_brake((947.0, 362.0))
        self.assertGreater(dbg.cfg["speed_brake"], 0.20)
        self.assertLessEqual(dbg.cfg["speed_brake"], 0.30)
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


if __name__ == "__main__":
    unittest.main()
