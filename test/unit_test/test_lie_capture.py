"""DPI-independent frame capture for lie-detector tracking."""
import ast
import gc
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_TMP = tempfile.TemporaryDirectory(prefix="msfarm-lie-capture-test-")
os.environ.setdefault("TIMESAVER_DATA_DIR", DATA_TMP.name)
sys.path.insert(0, str(ROOT / "webui"))

from runtime import lie
from runtime import lie_live_fusion
from infra.profile_service import ProfileSwitchBusy
from vision import detector


class _FakeSender:
    def __init__(self, route="soft"):
        self.mode = route
        self.route = route
        self.calls = []

    def active_route(self):
        return self.route

    def mouse_move_abs(self, x, y, width, height):
        self.calls.append((x, y, width, height))


class _FakePoint:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class LieCaptureTest(unittest.TestCase):
    def test_lie_weights_preload_and_warm_without_changing_detector_threads(self):
        model = Mock()
        original = dict(lie._preload_state)
        self.addCleanup(lambda: lie._preload_state.update(original))
        lie._preload_state.update(started=True, done=False, ready=False,
                                  elapsed_ms=0.0, error="")
        with (
            patch.object(lie, "_load_model", return_value=model),
            patch.object(lie, "_model_mode", return_value="cpu"),
            patch.object(lie, "resolve_model_device", return_value="cpu"),
            patch.object(lie.lie_live_fusion, "preload_models") as preload,
            patch.object(lie.lie_live_fusion, "warm_up_models") as warm,
            patch.object(lie, "_log"),
        ):
            lie._preload_runtime()
        model.predict.assert_called_once()
        preload.assert_called_once_with(configure_cpu=False)
        warm.assert_called_once_with()
        self.assertTrue(lie._preload_state["done"])
        self.assertTrue(lie._preload_state["ready"])
        self.assertEqual(lie._preload_state["error"], "")

    def test_lie_preload_failure_is_nonfatal_and_reported(self):
        original = dict(lie._preload_state)
        self.addCleanup(lambda: lie._preload_state.update(original))
        lie._preload_state.update(started=True, done=False, ready=True,
                                  elapsed_ms=0.0, error="")
        with (
            patch.object(lie, "_load_model", side_effect=RuntimeError("坏权重")),
            patch.object(lie, "_log"),
        ):
            lie._preload_runtime()
        self.assertTrue(lie._preload_state["done"])
        self.assertFalse(lie._preload_state["ready"])
        self.assertIn("坏权重", lie._preload_state["error"])

    def test_lie_preload_waits_for_detector_module_import(self):
        model = Mock()
        order = []
        original = dict(lie._preload_state)
        self.addCleanup(lambda: lie._preload_state.update(original))

        def finish_detector_preload():
            time.sleep(0.05)
            order.append("detector_done")
            detector.det_state["preload_done"] = True

        def load_lie_model():
            order.append("lie_load")
            return model

        with (
            patch.dict(detector.det_state, {
                "preload_started": True, "preload_done": False,
            }),
            patch.object(lie, "_load_model", side_effect=load_lie_model),
            patch.object(lie, "_model_mode", return_value="cpu"),
            patch.object(lie, "resolve_model_device", return_value="cpu"),
            patch.object(lie.lie_live_fusion, "preload_models"),
            patch.object(lie.lie_live_fusion, "warm_up_models"),
            patch.object(lie, "_log"),
        ):
            thread = threading.Thread(target=finish_detector_preload)
            thread.start()
            lie._preload_runtime()
            thread.join(timeout=1)
        self.assertEqual(order, ["detector_done", "lie_load"])

    def test_service_start_schedules_lie_preload_worker(self):
        escape = Mock()
        escape.is_alive.return_value = True
        with (
            patch.dict(os.environ, {"TIMESAVER_HEADLESS": "0"}),
            patch.object(lie, "_escape_watch_thread", escape),
            patch.object(lie._watch_thread, "start") as watch,
            patch.object(lie._preload_thread, "is_alive", return_value=False),
            patch.object(lie._preload_thread, "start") as preload,
        ):
            lie.start()
        watch.assert_called_once_with(lie._watch_loop)
        preload.assert_called_once_with(lie._preload_runtime)

    def test_lie_suspends_and_resumes_injected_background_services(self):
        calls = []
        original_state = dict(lie._background_resource_state)
        self.addCleanup(lambda: lie._background_resource_state.update(original_state))
        self.addCleanup(lie.set_background_resource_control, None, None)
        lie._background_resource_state.update(suspended=False,
                                               resources=[], error="")
        lie.set_background_resource_control(
            lambda: calls.append("suspend") or ["navigation", "detector"],
            lambda: calls.append("resume") or ["navigation", "detector"],
        )
        lie._suspend_background_resources()
        self.assertTrue(lie._background_resource_state["suspended"])
        lie._resume_background_resources()
        self.assertFalse(lie._background_resource_state["suspended"])
        self.assertEqual(calls, ["suspend", "resume"])

    def test_suspend_background_resources_does_not_reenter_state_lock(self):
        calls = []
        original_state = dict(lie._background_resource_state)
        self.addCleanup(lambda: lie._background_resource_state.update(original_state))
        self.addCleanup(lie.set_background_resource_control, None, None)
        self.addCleanup(lie.priority.release, "lie")
        lie._background_resource_state.update(suspended=False,
                                               resources=[], error="")
        lie.set_background_resource_control(
            lambda: calls.append("suspend") or ["detector"],
            lambda: calls.append("resume") or ["detector"],
        )
        with (
            patch.dict(lie._state, {
                "bot_was_on": False,
                "auto_supply_was_on": False,
                "pick_was_on": False,
                "detector_was_on": False,
            }),
            patch.dict(detector.det_state, {"enabled": False}),
            patch.object(lie.botrun.game_bot, "snapshot", return_value=({}, {})),
            patch.object(lie, "_log"),
        ):
            thread = threading.Thread(
                target=lie._suspend_bot_and_detector, daemon=True)
            thread.start()
            thread.join(timeout=1.0)
            self.assertFalse(thread.is_alive(), "挂起流程在 _state_lock 上自锁")
            self.assertEqual(calls, ["suspend"])
            self.assertTrue(lie._background_resource_state["suspended"])
            lie._resume_background_resources()
        self.assertEqual(calls, ["suspend", "resume"])

    def test_gc_pause_decorator_restores_collection(self):
        self.assertTrue(gc.isenabled())

        @lie_live_fusion.pause_gc_collection
        def collect_state():
            return gc.isenabled()

        self.assertFalse(collect_state())
        self.assertTrue(gc.isenabled())

    def test_cpu_thread_limit_is_restored_after_lie_session(self):
        threads = [16]
        fake_torch = types.ModuleType("torch")
        fake_torch.get_num_threads = lambda: threads[0]
        fake_torch.set_num_threads = lambda value: threads.__setitem__(0, int(value))
        fake_torch_utils = types.ModuleType("ultralytics.utils.torch_utils")
        fake_torch_utils.NUM_THREADS = 16
        fake_utils = types.ModuleType("ultralytics.utils")
        fake_utils.torch_utils = fake_torch_utils
        fake_ultralytics = types.ModuleType("ultralytics")
        fake_ultralytics.utils = fake_utils
        old_state = (
            lie_live_fusion._CPU_INFERENCE_CONFIGURED,
            lie_live_fusion._CPU_INFERENCE_PREVIOUS,
        )
        lie_live_fusion._CPU_INFERENCE_CONFIGURED = False
        lie_live_fusion._CPU_INFERENCE_PREVIOUS = None
        try:
            with patch.dict(sys.modules, {
                "torch": fake_torch,
                "ultralytics": fake_ultralytics,
                "ultralytics.utils": fake_utils,
                "ultralytics.utils.torch_utils": fake_torch_utils,
            }):
                lie_live_fusion._configure_cpu_inference()
                self.assertEqual(threads[0], lie_live_fusion.LIVE_CPU_THREADS)
                self.assertEqual(fake_torch_utils.NUM_THREADS,
                                 lie_live_fusion.LIVE_CPU_THREADS)
                lie_live_fusion.restore_cpu_inference()
                self.assertEqual(threads[0], 16)
                self.assertEqual(fake_torch_utils.NUM_THREADS, 16)
        finally:
            lie_live_fusion._CPU_INFERENCE_CONFIGURED = old_state[0]
            lie_live_fusion._CPU_INFERENCE_PREVIOUS = old_state[1]

    def test_monster_detector_resume_is_idempotent_and_wakes_worker(self):
        old_state = lie._state["detector_was_on"]
        old_enabled = detector.det_state["enabled"]
        try:
            lie._state["detector_was_on"] = True
            detector.det_state["enabled"] = False
            with patch.object(lie, "_log"), \
                 patch.object(detector, "ensure_enabled") as ensure:
                self.assertTrue(lie._resume_monster_detector())
                ensure.assert_called_once_with()
                detector.det_state["enabled"] = True
                self.assertFalse(lie._resume_monster_detector())
                ensure.assert_called_once_with()
        finally:
            lie._state["detector_was_on"] = old_state
            detector.det_state["enabled"] = old_enabled

    def test_focus_for_lie_retries_once(self):
        with (
            patch.object(lie.window, "bring_to_front",
                         side_effect=[(False, "denied"), (True, "已前置")]) as bring,
            patch.object(lie.screen.grabber, "stamp", return_value=10.0),
            patch.object(lie.screen.grabber, "wait_fresh") as fresh,
            patch.object(lie.time, "sleep"),
        ):
            ok, message = lie._focus_game_for_lie()
        self.assertTrue(ok)
        self.assertEqual(message, "已前置")
        self.assertEqual(bring.call_count, 2)
        fresh.assert_called_once_with(10.0, 1.0)

    def test_start_tracker_refuses_mouse_capture_when_focus_fails(self):
        with (
            patch.dict(os.environ, {"TIMESAVER_HEADLESS": "0"}),
            patch.object(lie.apppaths, "PROFILE_SWITCHING", False),
            patch.dict(lie._state, {"running": False}),
            patch.object(lie, "_focus_game_for_lie",
                         return_value=(False, "被系统拒绝")),
            patch.object(lie, "_log") as log,
        ):
            result = lie.start_tracker()
        self.assertFalse(result["ok"])
        self.assertIn("被系统拒绝", result["msg"])
        self.assertFalse(lie._state["running"])
        log.assert_called_once()

    def test_tracking_cannot_start_during_profile_switch(self):
        with patch.object(lie.apppaths, "PROFILE_SWITCHING", True):
            result = lie.start_tracker()
        self.assertFalse(result["ok"])
        self.assertIn("切换角色", result["msg"])

    def test_profile_switch_rejects_live_tracker_and_prevents_bot_restore(self):
        tracker = Mock()
        tracker.is_alive.return_value = True
        with (
            patch.object(lie, "_track_thread", tracker),
            patch.object(lie, "_movers", set()),
            patch.object(lie, "stop_tracker"),
            patch.object(lie, "_stop_all_movers"),
            patch.dict(lie._state, {"bot_was_on": True}),
        ):
            with self.assertRaises(ProfileSwitchBusy):
                lie.stop_for_profile_switch()
            self.assertFalse(lie._state["bot_was_on"])
            tracker.join.assert_called_once_with(timeout=2.0)

    def test_profile_switch_serializes_with_an_in_progress_restore(self):
        restoring = threading.Event()
        release = threading.Event()
        stopped = threading.Event()

        def restore_supply(value):
            restoring.set()
            self.assertTrue(release.wait(2))

        with (
            patch.dict(lie._state, {"bot_was_on": False, "auto_supply_was_on": True,
                                    "detector_was_on": False, "pick_was_on": False}),
            patch.object(lie.botrun.game_bot, "set_auto_supplies", side_effect=restore_supply) as supply,
            patch.object(lie.botrun.game_bot, "snapshot", return_value=({"pick": False}, {})),
            patch.object(lie, "_log"),
            patch.object(lie, "stop_tracker", side_effect=lambda *args: stopped.set()),
            patch.object(lie, "_track_thread", None),
            patch.object(lie, "_movers", set()),
        ):
            restore = threading.Thread(target=lie._restore_bot_and_detector)
            switch = threading.Thread(target=lie.stop_for_profile_switch)
            restore.start()
            try:
                self.assertTrue(restoring.wait(2))
                switch.start()
                self.assertFalse(stopped.wait(0.1))
            finally:
                release.set()
                restore.join(2)
                if switch.ident is not None:
                    switch.join(2)
            self.assertFalse(restore.is_alive())
            self.assertFalse(switch.is_alive())
            self.assertTrue(stopped.is_set())
            self.assertFalse(lie._state["auto_supply_was_on"])
            lie._restore_bot_and_detector()
            supply.assert_called_once_with(True)

    def test_profile_switch_keeps_timed_out_mouse_mover_visible(self):
        mover = lie._SmoothMouse.__new__(lie._SmoothMouse)
        mover._stop = Mock()
        mover._thread = Mock()
        mover._thread.is_alive.return_value = True
        with (
            patch.object(lie, "_movers", {mover}),
            patch.object(lie.time, "monotonic", side_effect=[0, 3]),
        ):
            mover.stop()
            self.assertIn(mover, lie._movers)

    def test_smooth_mouse_uses_ch9329_safe_rate(self):
        mover = lie._SmoothMouse.__new__(lie._SmoothMouse)
        mover._base_hz = 150.0
        self.assertEqual(mover._rate_for_route("hid"), lie.HID_MOUSE_HZ)
        self.assertLessEqual(mover._rate_for_route("hid"), 60.0)
        self.assertGreaterEqual(mover._rate_for_route("hid"), 30.0)
        self.assertEqual(mover._rate_for_route("soft"), 150.0)

    def test_hid_target_update_sends_latest_position_immediately(self):
        sender = _FakeSender("hid")
        thread = Mock()
        thread.is_alive.return_value = False
        with (
            patch.object(lie, "_input_sender", return_value=sender),
            patch.object(lie, "_hardware_mouse", return_value=None),
            patch.object(lie, "_primary_screen_size", return_value=(1920, 1080)),
            patch.object(lie._SmoothMouse, "_read_cursor",
                         return_value=_FakePoint(0, 0)),
            patch.object(lie, "_mouse_release_was_requested", return_value=False),
            patch.object(lie, "_release_hotkey_pressed", return_value=False),
            patch.object(lie, "_log"),
            patch.object(lie.threading, "Thread", return_value=thread),
            patch.object(lie, "_movers", set()),
        ):
            mover = lie._SmoothMouse(100, 50, 1.5, 1.5)
            mover.set_target(200, 100)
            self.assertTrue(mover._wake.is_set())
            with patch.object(mover._stop, "is_set",
                              side_effect=[False, False, True]):
                mover._loop()
            self.assertEqual(sender.calls[-1], (400, 200, 1920, 1080))
            mover.set_target(200, 100)
            with patch.object(mover._stop, "is_set",
                              side_effect=[False, False, True]):
                mover._loop()
            self.assertEqual(len(sender.calls), 1)
            mover.stop()

    def test_start_box_snaps_cursor_before_tracking(self):
        sender = _FakeSender()
        thread = Mock()
        thread.is_alive.return_value = False
        with (
            patch.object(lie, "_input_sender", return_value=sender),
            patch.object(lie, "_hardware_mouse", return_value=None),
            patch.object(lie, "_primary_screen_size", return_value=(1920, 1080)),
            patch.object(lie._SmoothMouse, "_read_cursor",
                         return_value=_FakePoint(0, 0)),
            patch.object(lie, "_mouse_release_was_requested", return_value=False),
            patch.object(lie, "_log"),
            patch.object(lie.threading, "Thread", return_value=thread),
            patch.object(lie, "_movers", set()),
        ):
            mover = lie._SmoothMouse(100, 50, 1.5, 1.5,
                                     initial_target=(200, 100))
            mover.stop()
        self.assertEqual(sender.calls, [(400, 200, 1920, 1080)])
        self.assertEqual(mover.start_pos, (0, 0))
        self.assertEqual(mover.last_set, (400, 200))
        self.assertTrue(mover._initial_snap)
        thread.start.assert_called_once_with()

    def test_first_target_snap_sends_immediate_move(self):
        sender = _FakeSender()
        thread = Mock()
        thread.is_alive.return_value = False
        with (
            patch.object(lie, "_input_sender", return_value=sender),
            patch.object(lie, "_hardware_mouse", return_value=None),
            patch.object(lie, "_primary_screen_size", return_value=(1920, 1080)),
            patch.object(lie._SmoothMouse, "_read_cursor",
                         return_value=_FakePoint(0, 0)),
            patch.object(lie, "_mouse_release_was_requested", return_value=False),
            patch.object(lie, "_log"),
            patch.object(lie.threading, "Thread", return_value=thread),
            patch.object(lie, "_movers", set()),
        ):
            mover = lie._SmoothMouse(100, 50, 1.5, 1.5)
            self.assertEqual(sender.calls, [])
            self.assertTrue(mover.snap_to(200, 100))
            mover.stop()
        self.assertEqual(sender.calls, [(400, 200, 1920, 1080)])
        self.assertEqual((mover.x, mover.y), (200.0, 100.0))
        self.assertEqual(mover._target.value(), (200.0, 100.0))
        self.assertEqual((mover._mouse.x, mover._mouse.y), (200.0, 100.0))

    def test_first_target_snap_respects_escape_release(self):
        sender = _FakeSender()
        thread = Mock()
        thread.is_alive.return_value = False
        with (
            patch.object(lie, "_input_sender", return_value=sender),
            patch.object(lie, "_hardware_mouse", return_value=None),
            patch.object(lie, "_primary_screen_size", return_value=(1920, 1080)),
            patch.object(lie._SmoothMouse, "_read_cursor",
                         return_value=_FakePoint(0, 0)),
            patch.object(lie, "_mouse_release_was_requested", return_value=True),
            patch.object(lie, "_log"),
            patch.object(lie.threading, "Thread", return_value=thread),
            patch.object(lie, "_movers", set()),
        ):
            mover = lie._SmoothMouse(100, 50, 1.5, 1.5)
            self.assertFalse(mover.snap_to(200, 100))
            mover.stop()
        self.assertEqual(sender.calls, [])

    def test_track_loop_snaps_first_selected_target(self):
        source = Path(lie.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        loop = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "_track_loop")
        snap_calls = [
            node for node in ast.walk(loop)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "snap_to"
        ]
        self.assertTrue(snap_calls)
        self.assertTrue(any(
            isinstance(node, ast.Name) and node.id == "first_target_pending"
            for node in ast.walk(loop)
        ))

    def test_status_exposes_frame_roi_for_webui_overlay(self):
        with (
            patch.object(lie, "refresh_models"),
            patch.object(lie, "recent_log", return_value=[]),
            patch.dict(lie._state, {"roi_frame": [308, 116, 750, 500]}),
        ):
            status = lie.status()
        self.assertEqual(status["roi_frame"], [308, 116, 750, 500])

    def test_native_preview_frame_maps_roi_to_physical_screen(self):
        source = np.zeros((768, 1366, 3), dtype=np.uint8)
        region = {"left": 100, "top": 200, "width": 2049, "height": 1152}
        with (
            patch.object(lie.screen.grabber, "prefer", "game_shot"),
            patch.object(lie.screen.grabber, "mode", "game_shot"),
            patch.object(lie.window, "game_client_region", return_value=region),
        ):
            model_frame, frame_roi, screen_roi = lie._tracking_capture(
                source, None, lie.window.screen_region())

        self.assertEqual(model_frame.shape, (500, 750, 3))
        self.assertEqual(frame_roi, (308, 116, 750, 500))
        self.assertEqual(screen_roi, {
            "left": 562.0, "top": 374.0, "width": 1125.0, "height": 750.0,
        })

    def test_tracking_capture_requests_only_scaled_screen_roi(self):
        source_shape = (768, 1366, 3)
        frame_roi = (308, 138, 750, 500)
        region = {"left": 100, "top": 200, "width": 2049, "height": 1152}
        sct = Mock()
        sct.grab.return_value = np.zeros((750, 1125, 4), dtype=np.uint8)
        with (
            patch.object(lie.screen.grabber, "prefer", "screen"),
            patch.object(lie.screen.grabber, "mode", "screen"),
            patch.object(lie.window, "screen_region", return_value=region),
        ):
            frame = lie._capture_tracking_frame(
                frame_roi, source_shape, region, sct)

        sct.grab.assert_called_once_with({
            "left": 562, "top": 407, "width": 1125, "height": 750,
        })
        self.assertEqual(frame.shape, (500, 750, 3))

    def test_tracking_capture_uses_partial_game_window_dc(self):
        frame_roi = (308, 138, 750, 500)
        crop = np.zeros((500, 750, 3), dtype=np.uint8)
        with (
            patch.object(lie.screen.grabber, "prefer", "game_shot"),
            patch.object(lie.screen.grabber, "mode", "game_shot"),
            patch.object(lie.window, "find_game_window", return_value=123),
            patch.object(lie.screen, "grab_window", return_value=crop) as grab,
        ):
            frame = lie._capture_tracking_frame(
                frame_roi, (768, 1366, 3), None, Mock())

        grab.assert_called_once_with(123, frame_roi)
        self.assertEqual(frame.shape, (500, 750, 3))

    def test_start_box_maps_to_initial_track_target(self):
        target = lie._track_target_from_frame_box(
            [400, 200, 100, 100], (300, 100, 750, 500))
        self.assertEqual(target, (150.0, 150.0))

    def test_start_box_target_is_clamped_to_track_roi(self):
        target = lie._track_target_from_frame_box(
            [2000, -500, 100, 100], (300, 100, 750, 500))
        self.assertEqual(target, (float(lie.TRACK_W), 0.0))

    def test_track_loop_keeps_live_selector_initialized(self):
        source = Path(lie.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        loop = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "_track_loop")
        assignments = [
            node for node in ast.walk(loop)
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "selected"
                    for t in node.targets)
        ]
        self.assertTrue(assignments)
        self.assertFalse([
            node for node in assignments
            if isinstance(node.value, ast.Constant) and node.value.value is None
        ])
        fusion_updates = [
            node for node in ast.walk(loop)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "fusion"
        ]
        self.assertTrue(fusion_updates)
        self.assertEqual(len(fusion_updates[0].args), 2)

    def test_default_confirm_hits_keeps_no_argument_behavior(self):
        with patch.object(lie, "_start_detector", lambda frame: (0.9, [0, 0, 1, 1])):
            self.assertEqual(lie._start_confirm_hits(), 1)
        with (
            patch.object(lie, "_start_detector", None),
            patch.object(lie, "_debug_replay_active", return_value=False),
        ):
            self.assertEqual(lie._start_confirm_hits(), lie.CONFIRM_HITS)

    def test_shape_source_requires_two_confirmations(self):
        self.assertEqual(lie._start_confirm_hits("shape"), lie.SHAPE_CONFIRM_HITS)
        self.assertEqual(lie._start_confirm_hits("template"), lie.CONFIRM_HITS)

    def test_start_detector_falls_back_to_template_when_shape_confidence_is_low(self):
        frame = object()
        with (
            patch.object(lie, "_start_detector", lambda f: (0.41, [1, 2, 3, 4])),
            patch.object(lie, "_match_start", return_value=(0.88, [5, 6, 7, 8])) as match,
        ):
            score, box, source = lie._detect_start_with_source(frame)
        match.assert_called_once_with(frame)
        self.assertEqual((score, box, source), (0.88, [5, 6, 7, 8], "template"))

    def test_start_detector_prefers_high_confidence_shape(self):
        frame = object()
        with (
            patch.object(lie, "_start_detector", lambda f: (0.91, [1, 2, 3, 4])),
            patch.object(lie, "_match_start") as match,
        ):
            score, box, source = lie._detect_start_with_source(frame)
        match.assert_not_called()
        self.assertEqual((score, box, source), (0.91, [1, 2, 3, 4], "shape"))

    def test_detect_start_keeps_two_value_api(self):
        with patch.object(lie, "_detect_start_with_source",
                          return_value=(0.9, [1, 2, 3, 4], "shape")):
            self.assertEqual(lie._detect_start(object()), (0.9, [1, 2, 3, 4]))

    def test_record_crop_keeps_full_game_frame_at_1366x768(self):
        source = np.zeros((768, 1366, 3), dtype=np.uint8)
        record = lie._prepare_record_crop(source)
        self.assertEqual(record.shape, (768, 1366, 3))

    def test_record_crop_rescales_dpi_scaled_full_game_frame(self):
        source = np.zeros((1152, 2049, 3), dtype=np.uint8)
        record = lie._prepare_record_crop(source)
        self.assertEqual(record.shape, (768, 1366, 3))

    def test_high_resolution_source_is_resized_without_aspect_distortion(self):
        source = np.zeros((910, 1147, 3), dtype=np.uint8)
        region = {"left": 0, "top": 0, "width": 1366, "height": 768}
        with (
            patch.object(lie.screen.grabber, "prefer", "game_shot"),
            patch.object(lie.screen.grabber, "mode", "game_shot"),
            patch.object(lie.window, "game_client_region", return_value=region),
        ):
            model_frame, frame_roi, _ = lie._tracking_capture(
                source, None, lie.window.screen_region())

        self.assertEqual(model_frame.shape, (500, 750, 3))
        self.assertAlmostEqual(frame_roi[2] / frame_roi[3], 1.5, places=2)

    def test_white_blob_fallback_detects_large_center_shape(self):
        frame = np.zeros((500, 750, 3), dtype=np.uint8)
        frame[180:320, 300:430] = 255
        score, box = lie._detect_white_blob_shape(frame)
        self.assertGreater(score, 0)
        self.assertIsNotNone(box)
        self.assertAlmostEqual(box[0] + box[2] / 2, 365, delta=4)
        self.assertAlmostEqual(box[1] + box[3] / 2, 250, delta=4)

    def test_white_blob_fallback_rejects_thin_bar_and_intro_panel(self):
        thin = np.zeros((500, 750, 3), dtype=np.uint8)
        thin[120:132, 160:600] = 255
        self.assertEqual(lie._detect_white_blob_shape(thin)[0], 0.0)
        panel = np.zeros((500, 750, 3), dtype=np.uint8)
        panel[90:350, 120:630] = 255
        self.assertEqual(lie._detect_white_blob_shape(panel)[0], 0.0)

    def test_wait_lie_shape_uses_blob_fallback_when_model_misses(self):
        blank = np.zeros((500, 750, 3), dtype=np.uint8)
        shape = blank.copy()
        shape[180:320, 300:430] = 255
        lie._stop_track.clear()
        self.addCleanup(lie._stop_track.clear)
        with (
            patch.object(lie, "_capture_tracking_frame",
                         side_effect=[blank, shape]),
            patch.object(lie, "_detect_lie_shape_start",
                         return_value=(0.0, None)),
            patch.object(lie, "_match_fail_screen_frame", return_value=0.0),
        ):
            waited = lie._wait_lie_shape(
                (308, 116, 750, 500), (768, 1366, 3), None, None)
        self.assertEqual(waited, "found")
        self.assertIsNotNone(lie._wait_shape_box)
        self.assertEqual(len(lie._wait_shape_box), 4)

    def test_game_window_capture_reuses_shared_snapshot_crop(self):
        source = np.full((768, 1366, 3), 80, dtype=np.uint8)
        roi = (308, 116, 750, 500)
        with (
            patch.object(lie.screen.grabber, "snapshot", return_value=source),
            patch.object(lie.screen, "grab_window",
                         side_effect=AssertionError("应复用共享帧")),
        ):
            got = lie._tracking_frame_from_game_window(
                roi, source.shape, None, None)
        np.testing.assert_array_equal(got, source[116:616, 308:1058])


if __name__ == "__main__":
    unittest.main()
