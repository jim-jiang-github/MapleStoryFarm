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

    def test_rope_backoff_enters_jump_grab_instead_of_oscillating(self):
        events = []

        def send(name, down):
            events.append((name, bool(down)))

        pilot = Pilot(send, tol={"rope_jump_dx": 100.0,
                                 "speed_brake": 0.344})
        step = {
            "action": "climb", "from": [975.0, 365.0],
            "to": [975.0, 125.0], "dx": 0.0, "dy": -240.0,
            "rope_x": 975.0, "rope": [125.0, 365.0],
            "climb_dir": "up", "need_jump": False,
        }
        pilot.set_plan([step])
        pilot.begin((989.0, 365.0))

        status = pilot.tick((989.0, 365.0), 0.05)
        self.assertEqual(status["state"], "running")
        self.assertTrue(status["keys"] == ["right"])

        pilot.tick((995.0, 365.0), 0.05)
        # 退过 28px 回差后，不能再被“慢速接近”推回阈值内。
        for _ in range(5):
            status = pilot.tick((1004.0, 365.0), 0.05)
        self.assertEqual(status["state"], "running")
        self.assertIn(("jump", True), events)
        self.assertIn(("left", True), events)
        self.assertIn(("up", True), events)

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
