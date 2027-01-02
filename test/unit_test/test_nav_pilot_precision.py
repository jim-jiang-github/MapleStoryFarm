# -*- coding: utf-8 -*-
import unittest

from nav.pilot import Pilot


class PrecisionNudgeTest(unittest.TestCase):
    def _pilot(self, step, events):
        def send(name, down):
            events.append((name, bool(down)))
        pilot = Pilot(send)
        pilot.set_plan([step])
        pilot.begin((100.0, 200.0))
        return pilot

    def test_to_jump_pulses_once_and_waits_for_visible_response(self):
        events = []
        pilot = self._pilot({
            "action": "walk", "from": [100.0, 200.0],
            "to": [120.0, 200.0], "dx": 20.0, "dy": 0.0,
            "dir": 1, "to_jump": True,
        }, events)

        pilot.tick((100.0, 200.0), 0.05)
        pilot.tick((100.0, 200.0), 0.05)
        self.assertIn(("right", True), events)
        self.assertEqual(events[-1], ("right", False))

        # 输入/画面响应还没出现时，不能因为“看起来没动”立刻连点。
        for _ in range(3):
            pilot.tick((100.0, 200.0), 0.05)
        down_count = sum(1 for e in events if e == ("right", True))
        self.assertEqual(down_count, 1)

        # 画面开始动后等待滑行结束，再允许下一次点按。
        pilot.tick((108.0, 200.0), 0.05)
        for _ in range(4):
            pilot.tick((108.0, 200.0), 0.05)
        self.assertGreaterEqual(
            sum(1 for e in events if e == ("right", True)), 2)

    def test_jump_steering_uses_actual_remaining_distance_and_calibrated_speed(self):
        pilot = Pilot(
            lambda _name, _down: None,
            tol={"walk_speed": 138.3, "jump_air_speed": 120.6,
                 "jump_lead": 22.0},
        )
        pilot.set_plan([{
            "action": "jump", "from": [0.0, 0.0],
            "to": [100.0, -60.0], "dx": 100.0, "dy": -60.0,
            "dir": 1,
        }])
        # 上一跳落点偏了 20px：实际还剩 20px。标定后的 29px 滑行提前量
        # 已覆盖这一段，空中应停止加方向，由剩余惯性落到目标附近。
        pilot.begin((80.0, 0.0))
        pilot.tick((80.0, 0.0), 0.05)

        status = pilot.tick((80.0, -20.0), 0.05)

        self.assertEqual(pilot.speed, 138.3)
        self.assertEqual(pilot.jump_air_speed, 120.6)
        self.assertIn("right", status["keys"],
                      "剩余20px时应保留短促转向区，避免整段跳跃完全不打方向")

    def test_short_jump_does_not_force_six_pixels_of_extra_steering(self):
        events = []

        def send(name, down):
            events.append((name, bool(down)))

        pilot = Pilot(send, tol={"walk_speed": 138.3,
                                 "jump_air_speed": 120.6,
                                 "jump_lead": 22.0,
                                 "jump_lead_trim": 30.0})
        pilot.set_plan([{
            "action": "jump", "from": [0.0, 0.0],
            "to": [35.0, -55.0], "dx": 35.0, "dy": -55.0,
            "dir": 1,
        }])
        # 走到规划起跳点时因惯性只剩 8px；制动滑行量已覆盖这 8px，
        # 正确动作是等待起跳并保持原地垂直跳，不能强行朝右再飞一段。
        pilot.begin((27.0, -10.0))
        status = pilot.tick((27.0, -10.0), 0.05)
        self.assertNotIn("right", status["keys"])
        self.assertIn(("jump", True), events)
        self.assertNotIn(("right", True), events)

    def test_jump_active_brakes_after_crossing_target(self):
        events = []

        def send(name, down):
            events.append((name, bool(down)))

        pilot = Pilot(send, tol={"jump_air_speed": 131.0})
        pilot.set_plan([{
            "action": "jump", "from": [0.0, 0.0],
            "to": [35.0, -55.0], "dx": 35.0, "dy": -55.0,
            "dir": 1,
        }])
        # 已经冲过目标 5px：应主动按左制动，而不是继续等惯性漂移。
        pilot.begin((40.0, -10.0))
        status = pilot.tick((40.0, -10.0), 0.05)
        self.assertIn("left", status["keys"])
        self.assertNotIn("right", status["keys"])

    def test_jump_waits_for_frozen_localization_instead_of_1_2s_stuck(self):
        pilot = Pilot(lambda _name, _down: None)
        pilot.set_plan([{
            "action": "jump", "from": [0.0, 0.0],
            "to": [0.0, -55.0], "dx": 0.0, "dy": -55.0,
            "dir": 0,
        }])
        pilot.begin((0.0, 0.0))
        status = None
        # 起跳后定位冻结 1.5s，仍不应在旧 1.2s 停滞窗被误判。
        for _ in range(30):
            status = pilot.tick((0.0, 0.0), 0.05)
            self.assertEqual(status["state"], "running")
        self.assertGreater(status["t"], 1.2)

    def test_long_merged_walk_timeout_scales_with_calibrated_speed(self):
        pilot = Pilot(lambda _name, _down: None,
                      tol={"walk_speed": 120.0})
        pilot.set_plan([{
            "action": "walk", "from": [0.0, 0.0],
            "to": [600.0, 0.0], "dx": 600.0, "dy": 0.0,
            "dir": 1, "merged_walk": 15,
        }])
        pilot.begin((0.0, 0.0))
        # 正常以 120px/s 走了 4.2s，不应因固定 4s 上限被判超时。
        for _ in range(84):
            x = min(504.0, pilot.t * 120.0)
            status = pilot.tick((x, 0.0), 0.05)
            self.assertEqual(status["state"], "running")

    def test_to_jump_accepts_small_overshoot_instead_of_reversing(self):
        events = []
        pilot = self._pilot({
            "action": "walk", "from": [100.0, 200.0],
            "to": [120.0, 200.0], "dx": 20.0, "dy": 0.0,
            "dir": 1, "to_jump": True,
        }, events)
        pilot.tick((100.0, 200.0), 0.05)
        pilot.tick((100.0, 200.0), 0.05)
        status = pilot.tick((125.0, 200.0), 0.05)
        # 刚松键时画面还在惯性滑行，不能立刻切到下一步的 jump。
        self.assertEqual(status["state"], "running")
        for _ in range(8):
            status = pilot.tick((125.0, 200.0), 0.05)
            if status["state"] == "plan_done":
                break
        self.assertEqual(status["state"], "plan_done")
        self.assertNotIn(("left", True), events)

    def test_precise_tail_stops_within_four_pixels(self):
        events = []
        pilot = self._pilot({
            "action": "walk", "from": [100.0, 200.0],
            "to": [112.0, 200.0], "dx": 12.0, "dy": 0.0,
            "dir": 1, "precise": True,
        }, events)
        pilot.precision_goal_eps = 4.0
        pilot.tick((100.0, 200.0), 0.05)
        pilot.tick((100.0, 200.0), 0.05)
        status = pilot.tick((110.0, 200.0), 0.05)
        self.assertEqual(status["state"], "running")
        for _ in range(8):
            status = pilot.tick((110.0, 200.0), 0.05)
            if status["state"] == "plan_done":
                break
        self.assertEqual(status["state"], "plan_done")
        self.assertEqual([e for e in events if e == ("right", True)],
                         [("right", True)])

    def test_far_merged_precise_step_still_cruises_at_full_speed(self):
        events = []
        pilot = self._pilot({
            "action": "walk", "from": [100.0, 200.0],
            "to": [400.0, 200.0], "dx": 300.0, "dy": 0.0,
            "dir": 1, "precise": True, "merged_walk": 8,
        }, events)

        for x in (100.0, 105.0, 110.0):
            status = pilot.tick((x, 200.0), 0.05)
            self.assertEqual(status["keys"], ["right"])
        self.assertNotIn(("right", False), events)

    def test_precision_uses_short_pulse_instead_of_whole_control_tick(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append(("set", name, bool(down)))

            def pulse(self, name, ms):
                events.append(("pulse", name, float(ms)))
                return True, "hid"

            def release_all(self):
                pass

        pilot = Pilot(PulseSender(),
                      tol={"goal_eps": 4.0, "speed_brake": 0.344})
        pilot.set_plan([{
            "action": "walk", "from": [100.0, 200.0],
            "to": [112.0, 200.0], "dx": 12.0, "dy": 0.0,
            "dir": 1, "precise": True,
        }])
        pilot.begin((100.0, 200.0))

        status = pilot.tick((100.0, 200.0), 0.05)
        self.assertEqual(status["state"], "running")
        self.assertEqual(events, [("pulse", "right", 40.0)])

    def test_slow_real_pulse_convergence_is_not_misread_as_stuck(self):
        """真机上 40ms 脉冲常只推进 1px，不能在 1.2s 时误判卡住。"""
        class SlowPulseSender:
            def __init__(self):
                self.pulses = 0

            def __call__(self, name, down):
                return None

            def pulse(self, name, ms):
                self.pulses += 1
                return True, "hid"

            def release_all(self):
                return None

        sender = SlowPulseSender()
        pilot = Pilot(sender, tol={"goal_eps": 4.0})
        pilot.set_plan([{
            "action": "walk", "from": [100.0, 200.0],
            "to": [112.0, 200.0], "dx": 12.0, "dy": 0.0,
            "dir": 1, "precise": True,
        }])
        pilot.begin((100.0, 200.0))

        status = None
        saw_slow_running = False
        for _ in range(240):  # 最多 12 秒
            x = min(108.0, 100.0 + sender.pulses)
            status = pilot.tick((x, 200.0), 0.05)
            if pilot.t >= 1.2 and status["state"] == "running":
                saw_slow_running = True
            if status["state"] == "plan_done":
                break

        self.assertTrue(saw_slow_running)
        self.assertEqual(status["state"], "plan_done")
        self.assertGreaterEqual(sender.pulses, 8)

    def test_ordinary_goal_tail_uses_predictive_braking_before_final_pulses(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append(("set", name, bool(down)))

            def pulse(self, name, ms):
                events.append(("pulse", name, float(ms)))
                return True, "hid"

        pilot = Pilot(PulseSender(), tol={"goal_eps": 6.0,
                                           "speed_brake": 0.333})
        pilot.set_plan([{
            "action": "walk", "from": [100.0, 200.0],
            "to": [160.0, 200.0], "dx": 60.0, "dy": 0.0,
            "dir": 1, "precise": True,
        }])
        pilot.begin((100.0, 200.0))

        status = pilot.tick((100.0, 200.0), 0.05)

        self.assertEqual(status["state"], "running")
        self.assertEqual(status["keys"], ["right"],
                         "60px 的普通终点应继续连续走，由测速预测刹车，不做逐格点按")
        self.assertNotIn("pulse", [event[0] for event in events])

    def test_precision_waits_for_motion_to_slow_before_first_pulse(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append((name, bool(down)))

            def pulse(self, name, ms):
                events.append(("pulse-" + name, float(ms)))
                return True, "hid"

        pilot = Pilot(PulseSender(), tol={"goal_eps": 8.0})
        pilot.set_plan([{
            "action": "walk", "from": [100.0, 200.0],
            "to": [120.0, 200.0], "dx": 20.0, "dy": 0.0,
            "dir": 1, "precise": True,
        }])
        pilot.begin((100.0, 200.0))
        pilot.current_speed = 120.0

        status = pilot.tick((100.0, 200.0), 0.05)

        self.assertEqual(status["keys"], [])
        self.assertIn("precision brake", pilot.note)
        self.assertEqual(events, [],
                         "滑行速度还高时不能先点一下，否则会冲过终点")

        pilot.current_speed = 8.0
        pilot.tick((100.0, 200.0), 0.05)
        self.assertEqual(events, [("pulse-right", 40.0)])

    def test_jump_plateau_tail_only_starts_short_pulse_near_takeoff_point(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append(("set", name, bool(down)))

            def pulse(self, name, ms):
                events.append(("pulse", name, float(ms)))
                return True, "hid"

        pilot = Pilot(PulseSender())
        pilot.set_plan([{
            "action": "walk", "from": [100.0, 200.0],
            "to": [160.0, 200.0], "dx": 60.0, "dy": 0.0,
            "dir": 1, "to_jump": True,
        }])
        pilot.begin((100.0, 200.0))

        pilot.tick((100.0, 200.0), 0.05)

        self.assertEqual(events, [("set", "right", True)],
                         "离起跳点还有 60px 时应继续正常巡航，不能过早逐次点按")
        self.assertEqual(pilot._control(
            pilot.step, "walk", 131.0, 200.0, 0.05)[1], {"right"})
        pilot.current_speed = 0.0
        pilot.tick((132.0, 200.0), 0.05)
        self.assertIn(("pulse", "right", 40.0), events,
                      "进入最后 28px 后才改用短脉冲精定位")

    def test_speed_estimator_ignores_one_frame_position_spike(self):
        pilot = Pilot(lambda _name, _down: None)
        pilot.set_plan([{
            "action": "walk", "from": [0.0, 200.0],
            "to": [500.0, 200.0], "dx": 500.0, "dy": 0.0, "dir": 1,
        }])
        pilot.begin((0.0, 200.0))

        # 正常约 136px/s，中间一帧定位多跳 13px，会形成 260px/s 尖峰。
        for t, x in ((0.05, 6.8), (0.10, 13.6), (0.15, 20.4),
                     (0.20, 46.4), (0.25, 53.2), (0.30, 60.0),
                     (0.35, 66.8)):
            pilot.total_t = t
            pilot._track_speed(x, "walk", {"right"})

        self.assertLess(pilot.current_speed, 160.0)
        self.assertLess(pilot.speed, 160.0)
        self.assertGreater(pilot.current_speed, 110.0)

    def test_speed_estimator_does_not_turn_stationary_jitter_into_motion(self):
        pilot = Pilot(lambda _name, _down: None)
        pilot.set_plan([{
            "action": "walk", "from": [0.0, 200.0],
            "to": [100.0, 200.0], "dx": 100.0, "dy": 0.0, "dir": 1,
        }])
        pilot.begin((0.0, 200.0))

        jitter = (0.0, 2.7, -1.8, 2.4, -2.6, 1.4, 0.3, -2.2,
                  2.9, -1.2, 1.8, -2.7, 2.0, -0.8, 1.1, -1.9)
        for index, x in enumerate(jitter):
            pilot.total_t = (index + 1) * 0.04
            pilot._track_speed(x, "walk", {"right"})

        self.assertLess(pilot.current_speed, 30.0,
                        "原地定位来回抖动不能被估成高速，否则精定位会空等刹车")

    def test_downward_jump_approach_also_uses_precision_pulses(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append(("set", name, bool(down)))

            def pulse(self, name, ms):
                events.append(("pulse", name, float(ms)))
                return True, "hid"

        pilot = Pilot(PulseSender())
        pilot.set_plan([{
            "action": "walk", "from": [100.0, 200.0],
            "to": [160.0, 200.0], "dx": 60.0, "dy": 0.0,
            "dir": 1, "to_jump": True, "to_jump_up": False,
        }])
        pilot.begin((134.0, 200.0))

        status = pilot.tick((134.0, 200.0), 0.05)

        self.assertEqual(status["state"], "running")
        self.assertEqual(status["keys"], [])
        self.assertEqual(events, [("pulse", "right", 40.0)],
                         "离起跳点 26px 时，向下跳同样进入短脉冲精定位")

    def test_to_climb_walk_stops_when_early_jump_window_is_reached(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append(("set", name, bool(down)))

            def pulse(self, name, ms):
                events.append(("pulse", name, float(ms)))
                return True, "hid"

        pilot = Pilot(PulseSender(), tol={"rope_jump_dx": 100.0})
        pilot.set_plan([{
            "action": "walk", "from": [100.0, 200.0],
            "to": [260.0, 200.0], "dx": 160.0, "dy": 0.0,
            "dir": 1, "to_climb": True,
        }])
        pilot.begin((100.0, 200.0))

        status = pilot.tick((100.0, 200.0), 0.05)
        self.assertEqual(status["keys"], ["right"])
        self.assertNotIn("pulse", [event[0] for event in events])

        done, want = pilot._control(
            pilot.step, "walk", 170.0, 200.0, 0.05)
        self.assertTrue(done)
        self.assertEqual(want, set(),
                         "离绳 90px 已进入斜跳窗口，停止继续走到绳心")

    def test_rope_jumps_diagonally_before_reaching_center(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append(("set", name, bool(down)))

            def pulse(self, name, ms):
                events.append(("pulse", name, float(ms)))
                return True, "hid"

        pilot = Pilot(PulseSender(), tol={"rope_jump_dx": 100.0,
                                          "speed_brake": 0.30})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 365.0],
            "climb_dir": "up", "need_jump": False,
        }
        pilot.set_plan([step])
        pilot.begin((1000.0, 365.0))

        status = pilot.tick((1000.0, 365.0), 0.05)
        self.assertEqual(status["state"], "running")
        self.assertIn(("set", "left", True), events)
        self.assertIn(("set", "up", True), events)
        self.assertIn(("set", "jump", True), events)
        self.assertFalse(any(name == "right" for _, name, _ in events))
        self.assertIn("jumpgrab", pilot.note)
        self.assertNotIn("backoff", pilot.note)

    def test_fast_rope_approach_jumps_diagonally_inside_window(self):
        events = []

        def send(name, down):
            events.append((name, bool(down)))

        pilot = Pilot(send, tol={"rope_jump_dx": 100.0,
                                 "speed_brake": 0.30})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 365.0],
            "climb_dir": "up", "need_jump": False,
        }
        pilot.set_plan([step])
        pilot.begin((1060.0, 365.0))
        pilot.current_speed = 120.0

        status = pilot.tick((1060.0, 365.0), 0.05)

        self.assertEqual(status["state"], "running")
        self.assertEqual(status["keys"], ["left", "up"],
                         "离绳 85px 已在窗口内，应直接朝绳斜跳")
        self.assertIn(("left", True), events)
        self.assertIn(("up", True), events)
        self.assertIn(("jump", True), events)
        self.assertIn("jumpgrab", pilot.note)

    def test_failed_diagonal_rope_jump_approaches_before_retrying(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append((name, bool(down)))

        pilot = Pilot(PulseSender(), tol={"rope_jump_dx": 100.0})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 365.0],
            "climb_dir": "up", "need_jump": False,
        }
        pilot.set_plan([step])
        pilot.begin((1050.0, 365.0))

        positions = [
            (1050.0, 365.0), (1050.0, 350.0), (1048.0, 330.0),
            (1046.0, 315.0), (1044.0, 320.0), (1042.0, 340.0),
            (1040.0, 360.0),
        ]
        for x, y in positions:
            pilot.tick((x, y), 0.05)
        for _ in range(7):
            status = pilot.tick((1040.0, 365.0), 0.05)

        self.assertEqual(pilot._rope_grab_phase, "approach")
        self.assertEqual(pilot._grab_n, 1, "抓空前不能原地反复起跳")
        self.assertEqual(status["keys"], ["left"])
        self.assertNotIn("up", status["keys"])

        for x in (1036.0, 1032.0, 1028.0, 1024.0):
            pilot.tick((x, 365.0), 0.05)
        for _ in range(3):
            status = pilot.tick((1020.0, 365.0), 0.05)

        self.assertEqual(pilot._rope_grab_phase, "air")
        self.assertEqual(pilot._grab_n, 2)
        self.assertEqual(status["keys"], ["left", "up"],
                         "站稳后应从已经靠近绳子的位置再次斜跳")
        self.assertGreaterEqual(
            sum(1 for name, down in events if name == "jump" and down), 2)

    def test_midair_rope_jump_does_not_latch_at_sixteen_pixels(self):
        """跳起后横移到绳旁 16px 不能立刻锁存对齐，否则会松开方向飞过绳。"""
        pilot = Pilot(lambda _name, _down: None,
                      tol={"rope_jump_dx": 100.0})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 365.0],
            "climb_dir": "up", "need_jump": False,
        }
        pilot.set_plan([step])
        pilot.begin((1000.0, 365.0))
        pilot.tick((1000.0, 365.0), 0.05)
        self.assertTrue(pilot.jumped)

        status = pilot.tick((990.0, 365.0), 0.05)

        self.assertEqual(status["state"], "running")
        self.assertFalse(pilot._rope_aligned,
                         "还在空中，不应把进入 16px 当成已经抓住绳")
        self.assertIn("left", status["keys"],
                      "空中继续朝绳修正，直到真正升上绳")
        self.assertIn("up", status["keys"])

        # 先越过绳子落到另一侧时仍要反向修正，不能只剩 Up 原地等待。
        status = pilot.tick((960.0, 330.0), 0.05)
        self.assertIn("right", status["keys"])
        self.assertIn("up", status["keys"])

    def test_side_rope_step_approaches_its_closer_launch_window(self):
        pilot = Pilot(lambda _name, _down: None,
                      tol={"rope_jump_dx": 100.0})
        step = {
            "action": "climb", "from": [1030.0, 365.0],
            "to": [975.0, 125.0], "dx": -55.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 365.0],
            "climb_dir": "up", "need_jump": False,
            "side_launch_dx": 25.0,
        }
        pilot.set_plan([step])
        pilot.begin((1030.0, 365.0))

        done, want = pilot._control(step, "climb", 1030.0, 365.0, 0.05)
        self.assertFalse(done)
        self.assertEqual(want, {"left"})
        self.assertEqual(pilot._grab_n, 0,
                         "尚未进入导航图给出的近距起跳窗，不能提前跳")

    def test_false_rope_grip_is_cleared_and_retried(self):
        pilot = Pilot(lambda _name, _down: None,
                      tol={"rope_jump_dx": 100.0})
        step = {
            "action": "climb", "from": [516.0, 1263.0],
            "to": [491.0, 934.0], "dx": -25.0, "dy": -329.0,
            "rope_x": 495.0, "rope": [935.0, 1197.0],
            "climb_dir": "up", "need_jump": True,
            "side_launch_dx": 21.0,
        }
        pilot.set_plan([step])
        pilot.begin((516.0, 1263.0))
        pilot._rope_aligned = True
        pilot._rope_started_on = True
        pilot._rope_y0 = 1263.0
        pilot._rope_best_y = 1172.0
        pilot._rope_launch_y = 1263.0

        done, want = pilot._control(step, "climb", 544.0, 1263.0, 0.05)

        self.assertFalse(done)
        self.assertFalse(pilot._rope_started_on,
                         "落回起跳地面必须解除误判抓绳，不能只按上原地停住")
        self.assertEqual(pilot._rope_grab_phase, "approach")
        self.assertIn("left", want)

    def test_rope_walks_only_until_entering_early_jump_window(self):
        pilot = Pilot(lambda _name, _down: None,
                      tol={"rope_jump_dx": 100.0})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 365.0],
            "climb_dir": "up", "need_jump": False,
        }
        pilot.set_plan([step])
        pilot.begin((1080.0, 365.0))

        done, want = pilot._control(
            step, "climb", 1080.0, 365.0, 0.05)
        self.assertFalse(done)
        self.assertEqual(want, {"left"})
        self.assertIn("rope approach", pilot.note)
        self.assertFalse(pilot.jumped)

    def test_rope_bottom_jumps_only_after_direct_alignment(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append((name, bool(down)))

            def pulse(self, name, ms):
                events.append(("pulse", name, float(ms)))
                return True, "hid"

        pilot = Pilot(PulseSender(), tol={"rope_jump_dx": 100.0})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 345.0],
            "climb_dir": "up", "need_jump": True,
        }
        pilot.set_plan([step])
        pilot.begin((976.0, 365.0))

        status = pilot.tick((976.0, 365.0), 0.05)

        self.assertEqual(status["state"], "running")
        self.assertIn("up", status["keys"])
        self.assertIn(("jump", True), events)
        self.assertNotIn(("left", True), events)
        self.assertNotIn(("right", True), events)

    def test_grabbed_rope_does_not_rejump_when_x_localization_drifts(self):
        events = []

        class PulseSender:
            def __call__(self, name, down):
                events.append((name, bool(down)))

            def pulse(self, name, ms):
                events.append(("pulse-" + name, float(ms)))
                return True, "hid"

            def release_all(self):
                pass

        pilot = Pilot(PulseSender(), tol={"rope_jump_dx": 100.0})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 365.0],
            "climb_dir": "up", "need_jump": False,
        }
        pilot.set_plan([step])
        pilot.begin((1000.0, 365.0))

        # 斜跳、上升并确认抓绳。
        pilot.tick((1000.0, 365.0), 0.05)
        self.assertEqual(pilot._grab_n, 1)
        for i in range(1, 16):
            x = 1000.0 - i * 2.5
            y = 365.0 - i * 8.0
            pilot.tick((x, y), 0.05)
        self.assertTrue(pilot._rope_aligned)
        self.assertTrue(pilot._rope_started_on)
        jumps_before = pilot._grab_n

        # 抓住以后定位 x 噪声偏到 20px 外并持续超过 0.5s，人物实际还在绳上
        # 缓慢上升。旧逻辑会 unlatch 并重新发送 Jump，把人物震下绳。
        for k in range(20):
            status = pilot.tick((995.0, 245.0 - 2.0 * k), 0.05)
        self.assertEqual(status["state"], "running")
        self.assertEqual(pilot._grab_n, jumps_before,
                         "已确认抓绳后不得因为 x 定位抖动再次发送 Jump")
        self.assertNotIn(("pulse-jump", 40.0), events[-5:])

    def test_near_rope_position_climbs_up_without_jump(self):
        events = []

        def send(name, down):
            events.append((name, bool(down)))

        pilot = Pilot(send, tol={"rope_jump_dx": 100.0})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 363.0],
            "climb_dir": "up", "need_jump": False,
        }
        pilot.set_plan([step])
        pilot.begin((965.0, 365.0))

        status = pilot.tick((965.0, 365.0), 0.05)

        self.assertEqual(status["state"], "running")
        self.assertEqual(status["keys"], ["up"])
        self.assertNotIn(("jump", True), events)

    def test_climb_top_confirm_survives_large_upward_frame_steps(self):
        """快速上升跳过绳顶窄带时也必须及时松上键，不能继续冲高。"""
        pilot = Pilot(lambda _name, _down: None,
                      tol={"rope_jump_dx": 100.0})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 365.0],
            "climb_dir": "up", "need_jump": False,
        }
        pilot.set_plan([step])
        pilot.begin((975.0, 140.0))
        done = False
        for y in (150.0, 120.0, 105.0, 90.0):
            done, want = pilot._control(step, "climb", 975.0, y, 0.05)
            self.assertEqual(want, {"up"})
        self.assertTrue(done, "连续 3 帧越过绳顶应完成，而不是继续按上冲过头")

    def test_drop_through_releases_down_after_leaving_current_platform(self):
        events = []

        def send(name, down):
            events.append((name, bool(down)))

        pilot = Pilot(send)
        pilot.set_plan([{
            "action": "drop", "from": [1245.0, 125.0],
            "to": [1245.0, 365.0], "dx": 0.0, "dy": 240.0,
            "dir": 0, "through": True,
        }])
        pilot.begin((1245.0, 125.0))
        pilot.jumped = True
        pilot._y0 = 125.0
        pilot.fall = 15.0

        status = pilot.tick((1245.0, 140.0), 0.05)

        self.assertEqual(status["state"], "running")
        self.assertNotIn("down", status["keys"])
        self.assertNotIn(("down", True), events)


if __name__ == "__main__":
    unittest.main()
