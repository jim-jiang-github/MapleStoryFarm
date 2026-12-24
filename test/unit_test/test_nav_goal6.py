# -*- coding: utf-8 -*-
"""蘑菇村西入口：任意可站立起点到用户标注 6 点的闭环回归。

截图中的红圈换算到地图世界坐标后，吸附到各自真实地面线：
  (963,125) (1246,125) (640,425) (31,485) (1172,485) (25,605)。
测试使用真实 NavGraph / Pilot / AutoRunner，只把输入输出换成 SimWorld；
连续空中物理按左右键逐帧移动，不做“起跳瞬间选落点”的捷径。
"""
from __future__ import annotations

import unittest

from nav import AutoRunner, SimWorld
from nav.mapdata import MapData
from nav.navgraph import NavGraph


MAP_ID = "000000000"
TARGETS = (
    (963.0, 125.0),
    (1246.0, 125.0),
    (640.0, 425.0),
    (31.0, 485.0),
    (1172.0, 485.0),
    (25.0, 605.0),
)

PRODUCTION = dict(
    jump_up=74.0, jump_up_dx=77.5, jump_dx=74.9,
    jump_air_speed=124.9, jump_airtime=0.599,
    jump_min_up=30.0, land_inset=24.0, step_len=40.0,
    climb_cost=1.9, rope_anchor=True, rope_jump_dx=100.0,
    drop_dx=90.0, drop_through=True, jump_safety=0.0,
    takeoff_inset=0.0, jump_shape=True,
)

CALIBRATED = dict(
    PRODUCTION,
)

EXPANDED = dict(
    PRODUCTION,
    jump_min_up=24.0, land_inset=16.0, step_len=32.0,
    climb_cost=1.5, rope_anchor=True, rope_jump_dx=100.0,
    drop_dx=110.0, drop_through=True, jump_safety=0.0,
    takeoff_inset=0.0, jump_shape=False,
)


class GoalSixNavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = MapData(MAP_ID)
        cls.graphs = {
            "production": NavGraph(cls.md, **PRODUCTION),
            "calibrated": NavGraph(cls.md, **CALIBRATED),
            "expanded": NavGraph(cls.md, **EXPANDED),
        }
        vertical = {
            int(s["id"]) for s in cls.md.footholds
            if abs(s["x2"] - s["x1"]) <= 1.0
            and abs(s["y2"] - s["y1"]) > 10.0
        }
        seen = set()
        cls.starts = []
        for x, y, fid in cls.graphs["calibrated"].nodes:
            if int(fid) in vertical:
                continue
            point = (round(float(x), 3), round(float(y), 3))
            if point not in seen:
                seen.add(point)
                cls.starts.append(point)

    def _run(self, graph, start, goal, *, noise=0.0, mutate=None,
             max_frames=2500):
        world = SimWorld(self.md, start=start, noise=noise,
                         air_physics=True, walk_inertia=True)
        frame = [0]

        def clock():
            world.advance(0.033)
            frame[0] += 1
            if mutate is not None:
                mutate(world, frame[0])
            return world.player_world(), None

        runner = AutoRunner(
            graph,
            observe=lambda: world.player_world(),
            send=world,
            goal=goal,
            fg=lambda: True,
            focus=lambda: True,
            tick=0.033,
            max_seconds=0,
            goal_tolerance=(8.0, 8.0),
            speed_brake=0.348,
            # 与正在运行的真机 profile 一致：直路连续巡航，不把每个 40px
            # 采样点都刹停；起跳点不强制对齐到规划节点，由空中控制决定
            # 实际落点，落地后重新规划。
            cruise=True,
            jump_align=0.0,
        )
        try:
            result = runner.run(clock=clock, max_frames=max_frames)
        finally:
            runner.pilot.release_all()
        return result, world.feet()

    def test_all_marked_pairs_are_planned_and_physically_valid(self):
        for name in ("production", "expanded"):
            graph = self.graphs[name]
            with self.subTest(profile=name):
                for start in TARGETS:
                    for goal in TARGETS:
                        ids, acts, _cost = graph.path(start, goal)
                        self.assertIsNotNone(ids, (name, start, goal))
                        self.assertTrue(graph.path_ok(ids, acts),
                                        (name, start, goal))

    def test_all_marked_pairs_reach_clicked_point_within_8px(self):
        for name in ("production", "calibrated", "expanded"):
            graph = self.graphs[name]
            for start in TARGETS:
                for goal in TARGETS:
                    if start == goal:
                        continue
                    result, feet = self._run(graph, start, goal)
                    self.assertEqual(result["state"], "reached",
                                     (name, start, goal, result, feet))
                    self.assertLessEqual(abs(feet[0] - goal[0]), 8.0,
                                         (name, start, goal, feet))
                    self.assertLessEqual(abs(feet[1] - goal[1]), 8.0,
                                         (name, start, goal, feet))

    def test_every_standable_sampled_start_reaches_every_marked_point(self):
        graph = self.graphs["production"]
        failures = []
        for start in self.starts:
            for goal in TARGETS:
                if (abs(start[0] - goal[0]) <= 8.0
                        and abs(start[1] - goal[1]) <= 8.0):
                    continue
                result, feet = self._run(graph, start, goal)
                exact = (abs(feet[0] - goal[0]) <= 8.0
                         and abs(feet[1] - goal[1]) <= 8.0)
                if result["state"] != "reached" or not exact:
                    failures.append((start, goal, result["state"], feet,
                                     result.get("replans"),
                                     result.get("frames")))
                    if len(failures) >= 20:
                        break
            if len(failures) >= 20:
                break
        self.assertEqual(failures, [])

    def test_edge_walkoff_separates_exit_and_air_drift_directions(self):
        graph = self.graphs["calibrated"]
        left_edge = graph.steps(*graph.path(
            (726.0, 125.0), (1172.0, 485.0))[:2],
            goal_xy=(1172.0, 485.0))[0]
        self.assertEqual(left_edge["action"], "drop")
        self.assertEqual(left_edge["edge_dir"], -1)
        self.assertEqual(left_edge["air_dir"], 1)

        right_edge = graph.steps(*graph.path(
            (1305.0, 125.0), (1172.0, 485.0))[:2],
            goal_xy=(1172.0, 485.0))[0]
        self.assertEqual(right_edge["action"], "drop")
        self.assertEqual(right_edge["edge_dir"], 1)
        self.assertEqual(right_edge["air_dir"], -1)

    def test_precise_tail_is_added_when_both_ends_snap_to_same_node(self):
        graph = self.graphs["calibrated"]
        start, goal = (57.5, 485.0), (31.0, 485.0)
        ids, acts, _cost = graph.path(start, goal)
        self.assertEqual(len(acts), 0)
        steps = graph.steps(ids, acts, start_xy=start, goal_xy=goal)
        self.assertEqual(len(steps), 1)
        self.assertTrue(steps[0]["precise"])
        self.assertEqual(steps[0]["to"], [31.0, 485.0])

    def test_walk_before_jump_is_marked_as_precision_approach(self):
        graph = self.graphs["calibrated"]
        start, goal = (420.0, 425.0), (640.0, 425.0)
        ids, acts, _cost = graph.path(start, goal)
        steps = graph.steps(ids, acts, start_xy=start, goal_xy=goal)
        self.assertEqual(steps[0]["action"], "walk")
        self.assertEqual(steps[1]["action"], "jump")
        self.assertTrue(steps[0]["to_jump"])
        self.assertTrue(steps[0]["to_jump_up"])
        self.assertAlmostEqual(steps[0]["to"][0], steps[1]["from"][0], places=1)

    def test_walk_before_downward_jump_is_not_marked_as_upward_precision(self):
        graph = self.graphs["calibrated"]
        steps = graph.steps(
            [1, 0, 58], ["walk", "jump"],
            start_xy=(726.0, 330.0), goal_xy=(675.0, 365.0),
        )
        self.assertEqual([step["action"] for step in steps],
                         ["walk", "jump"])
        self.assertTrue(steps[0]["to_jump"])
        self.assertFalse(steps[0]["to_jump_up"])
        self.assertLessEqual(abs(float(steps[0]["dx"])), 20.0)

    def test_grounded_allows_small_edge_localization_error(self):
        md = self.md
        exact = md.ground_at(365.0, 425.0, tol=8.0)
        tolerant = md.ground_at(365.0, 425.0, tol=8.0, x_tol=8.0)
        self.assertIsNone(exact, "严格寻路吸附仍须留在平台 x 区间内")
        self.assertIsNotNone(tolerant)
        self.assertAlmostEqual(float(tolerant[1]), 425.0)

    def test_wall_side_start_never_snaps_into_wall_collision(self):
        graph = self.graphs["calibrated"]
        ids, acts, _cost = graph.path((356.0, 484.0), (640.0, 425.0))
        steps = graph.steps(ids, acts, start_xy=(356.0, 484.0),
                            goal_xy=(640.0, 425.0))
        self.assertEqual(steps[0]["action"], "drop")
        self.assertTrue(steps[0]["through"])
        self.assertLess(float(steps[0]["from"][0]), 366.0 - 22.0 + 1.0)

    def test_localization_noise_still_converges_to_target_region(self):
        graph = self.graphs["calibrated"]
        starts = [
            TARGETS[0], TARGETS[2], TARGETS[3], TARGETS[5],
            self.starts[len(self.starts) // 4],
            self.starts[len(self.starts) // 2],
            self.starts[3 * len(self.starts) // 4],
            self.starts[-1],
        ]
        for index, start in enumerate(starts):
            goal = TARGETS[(index + 1) % len(TARGETS)]
            result, feet = self._run(graph, start, goal, noise=3.0)
            self.assertEqual(result["state"], "reached",
                             (start, goal, result, feet))
            self.assertLessEqual(abs(feet[0] - goal[0]), 13.0,
                                 (start, goal, feet))
            self.assertLessEqual(abs(feet[1] - goal[1]), 8.0,
                                 (start, goal, feet))

    def test_displaced_character_replans_and_recovers(self):
        graph = self.graphs["calibrated"]

        def displace(world, frame):
            if frame == 20:
                world.x, world.y = 600.0, 545.0
                world.mode, world.air = "ground", None
                world.vy = 0.0
                world._standing_layer = 4

        result, feet = self._run(
            graph, (963.0, 125.0), (25.0, 605.0), mutate=displace,
        )
        self.assertEqual(result["state"], "reached", (result, feet))
        self.assertGreaterEqual(result["replans"], 1)
        self.assertLessEqual(abs(feet[0] - 25.0), 8.0)
        self.assertLessEqual(abs(feet[1] - 605.0), 8.0)


if __name__ == "__main__":
    unittest.main()
