# -*- coding: utf-8 -*-
"""已验证连续路线的规划与状态机回归。"""
import unittest
from types import SimpleNamespace

from nav.driver import AutoRunner
from nav.fast_route import build_fast_route_step
from nav.navgraph import NavGraph
from nav.pilot import Pilot


class Recorder:
    def __init__(self):
        self.held = set()
        self.events = []

    def __call__(self, name, down, force=False):
        self.events.append((name, bool(down), bool(force)))
        if down:
            self.held.add(name)
        else:
            self.held.discard(name)


class FastRouteTest(unittest.TestCase):
    def test_route_only_matches_verified_region(self):
        step = build_fast_route_step(
            102000000, (1685.0, 1938.0), (1975.0, 1665.0))
        self.assertIsNotNone(step)
        self.assertEqual(step["action"], "fast_route")
        self.assertIsNone(build_fast_route_step(
            100000000, (1685.0, 1938.0), (1975.0, 1665.0)))
        self.assertIsNone(build_fast_route_step(
            102000000, (1685.0, 1938.0), (2300.0, 1605.0)))

    def test_navgraph_exposes_route_before_astar(self):
        graph = NavGraph.__new__(NavGraph)
        graph.md = SimpleNamespace(map_id=102000000)
        steps = graph.fast_route((1685.0, 1938.0), (1975.0, 1665.0))
        self.assertEqual(['fast_route' for _ in steps], ["fast_route"])

    def test_autorunner_uses_fast_route_without_calling_astar(self):
        route = build_fast_route_step(
            102000000, (1685.0, 1938.0), (1975.0, 1665.0))

        class Graph:
            def fast_route(self, start, goal):
                return [route]

            def path(self, start, goal):
                raise AssertionError("命中已验证路线时不应回退 A*")

        runner = AutoRunner(Graph(), lambda: None, lambda *_: None,
                            goal=(1975.0, 1665.0))
        steps, info = runner._plan_from((1685.0, 1938.0))
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["action"], "fast_route")
        self.assertTrue(info["verified"])

    def test_autorunner_does_not_finish_while_fast_route_is_still_active(self):
        route = build_fast_route_step(
            102000000, (1685.0, 1938.0), (1975.0, 1665.0))

        class Graph:
            def fast_route(self, start, goal):
                return [route]

        sender = Recorder()
        runner = AutoRunner(Graph(), lambda: None, sender,
                            goal=(1975.0, 1665.0))
        runner.pilot.set_plan([route])
        runner.pilot.begin((1685.0, 1938.0))
        runner.pilot._fast_route_state["stage"] = "jump"

        # CLI 的宽松目标带在这里本来会命中，但组合动作未完成时不能停下。
        state = runner.step_once(pw=(2075.0, 1660.0), dt=0.033)
        self.assertNotEqual(state["state"], "reached")
        self.assertIn("left", sender.held)

    def test_pilot_runs_whole_route_without_stopping(self):
        route = build_fast_route_step(
            102000000, (1700.0, 1938.0), (1975.0, 1665.0))
        sender = Recorder()
        pilot = Pilot(sender, clock=lambda: pilot.total_t,
                      sleeper=lambda _seconds: None)
        pilot.set_plan([route])
        pilot.begin((1700.0, 1938.0))
        dt = 0.033

        def tick(x, y):
            return pilot.tick((x, y), dt)

        x = 1700.0
        while True:
            x = min(2125.0, x + 3.3)
            tick(x, 1938.0)
            if pilot._fast_route_state["stage"] == "rope_jump":
                break
        self.assertEqual(sender.held, {"right", "up", "jump"})
        # 跳跃键按住期间必须有强制状态重发，覆盖 CH9329 偶发漏帧。
        self.assertTrue(any(name == "jump" and down and force
                            for name, down, force in sender.events))
        self.assertTrue(any(name == "right" and down and force
                            for name, down, force in sender.events))

        for x, y in ((2140.0, 1900.0), (2170.0, 1875.0),
                     (2181.0, 1845.0)):
            tick(x, y)
        self.assertEqual(pilot._fast_route_state["stage"], "climb")

        for y in (1800.0, 1760.0, 1745.0, 1731.0, 1728.0):
            tick(2180.0, y)
        self.assertEqual(pilot._fast_route_state["stage"], "platform")
        self.assertEqual(sender.held, {"left"})

        x = 2177.0
        while pilot._fast_route_state["stage"] != "jump":
            x -= 4.5
            tick(x, 1728.0)
            self.assertLess(pilot.total_t, 8.0)
        self.assertEqual(sender.held, {"left", "jump"})

        # 模拟完整跳跃、真正落到上层平台，再沿平台走到点击位置。
        for x, y in ((2135, 1710), (2120, 1680), (2105, 1652),
                     (2090, 1650), (2078, 1667)):
            tick(x, y)
        for x in range(2074, 1994, -4):
            tick(float(x), 1667.0)
        self.assertEqual(pilot._fast_route_state["stage"], "jump")
        self.assertIn("left", sender.held)
        result = None
        while pilot.step is not None:
            x -= 4.0
            result = tick(x, 1667.0)
            if pilot.step is not None:
                self.assertEqual(result["state"], "running")
            self.assertLess(pilot.total_t, 9.0)
        self.assertEqual(result["state"], "plan_done")
        self.assertLessEqual(x, 1983.0)
        self.assertEqual(pilot.i, 1)
        self.assertEqual(sender.held, set())

    def test_pilot_stops_and_releases_keys_when_crossing_lands_low(self):
        route = build_fast_route_step(
            102000000, (1700.0, 1938.0), (1975.0, 1665.0))
        sender = Recorder()
        pilot = Pilot(sender, clock=lambda: pilot.total_t)
        pilot.set_plan([route])
        pilot.begin((1700.0, 1938.0))
        pilot._fast_route_state.update({
            "stage": "jump",
            "jump_started": -1.3,
            "jump_until": 0.0,
            "y_peak": 1650.0,
        })
        sender.held.update({"left", "jump"})
        pilot._held = {"left", "jump"}

        status = pilot.tick((1900.0, 1800.0), 0.033)

        self.assertEqual(status["state"], "stuck")
        self.assertIn("落地失败", status["why"])
        self.assertEqual(sender.held, set())
        self.assertFalse(pilot.released)


if __name__ == "__main__":
    unittest.main()
