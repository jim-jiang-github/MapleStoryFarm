# -*- coding: utf-8 -*-
"""已验证连续路线的规划与状态机回归。"""
import unittest
import threading
import time
from types import SimpleNamespace

from nav.driver import AutoRunner
from nav.fast_route import (build_fast_route_step, fast_route_cost,
                            iter_fast_route_edges)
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

    def test_verified_route_is_a_costed_graph_edge(self):
        nodes = [(1685.0, 1938.0, 1), (1975.0, 1665.0, 2),
                 (500.0, 1938.0, 3), (1975.0, 1700.0, 4)]
        edges = list(iter_fast_route_edges(102000000, nodes, 1.9))
        self.assertEqual(len(edges), 1)
        source, target, step, cost = edges[0]
        self.assertEqual((source, target), (0, 1))
        self.assertEqual(step["action"], "fast_route")
        self.assertEqual(cost, fast_route_cost(step, 1.9))
        self.assertGreater(cost, 0.0)

    def test_graph_returns_an_inward_target_when_character_leaves_network(self):
        graph = NavGraph.__new__(NavGraph)
        graph.nodes = [(-200.0, 1995.0, 1), (-100.0, 1995.0, 2),
                       (0.0, 1995.0, 3), (200.0, 1995.0, 4)]

        left = graph.edge_recovery((-350.0, 1995.0), margin=60.0)
        self.assertEqual(left[0], 1)
        self.assertGreaterEqual(left[1][0], -140.0)
        self.assertIsNone(graph.edge_recovery((0.0, 1995.0), margin=60.0))

        right = graph.edge_recovery((350.0, 1995.0), margin=60.0)
        self.assertEqual(right[0], -1)
        self.assertLessEqual(right[1][0], 140.0)

    def test_autorunner_plans_to_safe_node_before_original_goal_at_edge(self):
        calls = []

        class Graph:
            def edge_recovery(self, _start):
                return 1, (0.0, 1995.0)

            def path(self, start, goal):
                calls.append(goal)
                return [0, 1], ["walk"], 100.0

            def steps(self, ids, acts, start_xy=None, goal_xy=None,
                      continuous=False):
                self.goal = goal_xy
                return [{"action": "continuous_route"}]

        runner = AutoRunner(Graph(), lambda: None, lambda *_: None,
                            goal=(688.0, 1667.0))
        _steps, info = runner._plan_from((-350.0, 1995.0))

        self.assertEqual(calls, [(0.0, 1995.0)])
        self.assertEqual(info["recovery"], [0.0, 1995.0])

    def test_autorunner_uses_fast_route_returned_by_astar(self):
        route = build_fast_route_step(
            102000000, (1685.0, 1938.0), (1975.0, 1665.0))

        class Graph:
            def path(self, start, goal):
                return [0, 1], ["fast_route"], 912.5

            def steps(self, ids, acts, start_xy=None, goal_xy=None,
                      continuous=False):
                self.assert_path(ids, acts, start_xy, goal_xy, continuous)
                return [route]

            @staticmethod
            def assert_path(ids, acts, start_xy, goal_xy, continuous):
                assert ids == [0, 1]
                assert acts == ["fast_route"]
                assert start_xy == (1685.0, 1938.0)
                assert goal_xy == (1975.0, 1665.0)
                assert continuous is True

        runner = AutoRunner(Graph(), lambda: None, lambda *_: None,
                            goal=(1975.0, 1665.0))
        steps, info = runner._plan_from((1685.0, 1938.0))
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["action"], "fast_route")
        self.assertEqual(info["raw"], 1)
        self.assertEqual(info["cost"], 912.5)

    def test_autorunner_does_not_finish_while_fast_route_is_still_active(self):
        route = build_fast_route_step(
            102000000, (1685.0, 1938.0), (1975.0, 1665.0))

        class Graph:
            def path(self, start, goal):
                return [0, 1], ["fast_route"], 912.5

            def steps(self, ids, acts, start_xy=None, goal_xy=None,
                      continuous=False):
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

    def test_autorunner_finishes_when_fast_child_has_handed_off_to_final_walk(self):
        route = build_fast_route_step(
            102000000, (1685.0, 1938.0), (1975.0, 1665.0))

        class Graph:
            def path(self, start, goal):
                return [0, 1], ["walk"], 10.0

            def steps(self, ids, acts, start_xy=None, goal_xy=None,
                      continuous=False):
                return [route]

        sender = Recorder()
        runner = AutoRunner(Graph(), lambda: None, sender,
                            goal=(1975.0, 1665.0),
                            goal_tolerance=(8.0, 8.0))
        outer = {"action": "continuous_route", "steps": [route]}
        runner.pilot.set_plan([outer])
        runner.pilot._continuous_route_state.update({
            "current_action": "walk", "primed": True,
        })

        state = runner.step_once(pw=(1975.0, 1667.0), dt=0.033)

        self.assertEqual(state["state"], "reached")
        self.assertEqual(sender.held, set())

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
        coast_frames = 1
        while pilot.step is not None:
            if "left" in sender.held:
                x -= 4.0
            elif coast_frames:
                x -= 4.0                 # 松键后的自然惯性
                coast_frames -= 1
            result = tick(x, 1667.0)
            if pilot.step is not None:
                self.assertEqual(result["state"], "running")
            self.assertLess(pilot.total_t, 9.0)
        self.assertEqual(result["state"], "plan_done")
        self.assertLessEqual(x, 1990.0)
        self.assertEqual(pilot.i, 1)
        self.assertEqual(sender.held, set())

    def test_fast_route_releases_before_target_so_inertia_finishes_route(self):
        route = build_fast_route_step(
            102000000, (1700.0, 1938.0), (1975.0, 1665.0))
        sender = Recorder()
        pilot = Pilot(sender, clock=lambda: pilot.total_t)
        pilot.set_plan([route])
        pilot.begin((1700.0, 1938.0))
        pilot._fast_route_state.update({
            "stage": "jump", "jump_started": -1.0,
            "jump_until": 0.0, "y_peak": 1650.0,
        })

        # 30Hz 真机跨平台时约每帧移动 10px。到目标前 18px 就应松左键，
        # 后续自然滑行到验收带内；不能越过目标再触发外层碎步修正。
        for x in (2030.0, 2020.0, 2010.0):
            status = pilot.tick((x, 1667.0), 0.033)
            self.assertEqual(status["state"], "running")
        self.assertFalse(pilot._fast_route_state["cross_released"])
        self.assertIn("left", sender.held)

        status = pilot.tick((1990.0, 1667.0), 0.033)
        self.assertEqual(status["state"], "running")
        self.assertNotIn("left", sender.held)
        for x in (1982.0, 1978.0, 1978.0, 1978.0):
            status = pilot.tick((x, 1667.0), 0.033)
        self.assertEqual(status["state"], "plan_done")

    def test_fast_route_brakes_late_rightward_momentum_at_rope(self):
        route = build_fast_route_step(
            102000000, (1700.0, 1938.0), (1975.0, 1665.0))
        sender = Recorder()
        pilot = Pilot(sender, clock=lambda: pilot.total_t)
        pilot.set_plan([route])
        pilot.begin((1700.0, 1938.0))
        pilot._fast_route_state.update({
            "stage": "rope_jump", "rope_y0": 1938.0,
            "rope_best_y": 1860.0, "jump_until": 0.0,
            "rope_prev_x": 2165.0, "rope_vx": 300.0,
        })

        status = pilot.tick((2175.0, 1860.0), 0.033)

        self.assertEqual(status["state"], "running")
        self.assertIn("up", sender.held)
        self.assertIn("left", sender.held)
        self.assertNotIn("right", sender.held)

    def test_cancel_interrupts_fast_route_platform_wait_and_releases_keys(self):
        route = build_fast_route_step(
            102000000, (1700.0, 1938.0), (1975.0, 1665.0))
        cancel = threading.Event()
        sender = Recorder()
        pilot = Pilot(sender, cancel=cancel)
        pilot.set_plan([route])
        pilot.begin((2180.0, 1725.0))
        pilot._apply({"left"})
        pilot._fast_route_state.update({
            "stage": "platform",
            "platform_started": time.monotonic(),
            "jump_until": 0.0,
        })
        timer = threading.Timer(0.035, cancel.set)
        timer.start()

        started = time.monotonic()
        status = pilot.tick((2180.0, 1725.0), 0.033)
        elapsed = time.monotonic() - started
        timer.cancel()

        self.assertEqual(status["state"], "cancelled")
        self.assertLess(elapsed, 0.15)
        self.assertEqual(sender.held, set())
        pilot.tick((2180.0, 1725.0), 0.033)
        self.assertEqual(sender.held, set())

    def test_continuous_route_chains_precise_walks_without_releasing(self):
        first = {
            "action": "walk", "from": [0.0, 1938.0],
            "to": [10.0, 1938.0], "dx": 10.0, "dy": 0.0,
            "dir": 1, "precise": True,
        }
        second = {
            "action": "walk", "from": [10.0, 1938.0],
            "to": [80.0, 1938.0], "dx": 70.0, "dy": 0.0,
            "dir": 1,
        }
        route = {
            "action": "continuous_route", "from": [0.0, 1938.0],
            "to": [80.0, 1938.0], "dx": 80.0, "dy": 0.0,
            "dir": 1, "steps": [first, second],
        }
        sender = Recorder()
        pilot = Pilot(sender, clock=lambda: pilot.total_t)
        pilot.set_plan([route])
        pilot.begin((0.0, 1938.0))

        status = pilot.tick((0.0, 1938.0), 0.033)

        self.assertEqual(status["state"], "running")
        self.assertEqual(sender.held, {"right"})
        self.assertFalse(pilot._precision_active)
        self.assertEqual(pilot._continuous_route_state["index"], 0)
        self.assertEqual(pilot.step["action"], "continuous_route")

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
