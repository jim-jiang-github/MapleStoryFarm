# -*- coding: utf-8 -*-
"""当前地图（000000000 蘑菇村西入口）离线自动寻路回归。

对应真机现象：从起点向右走时既不能穿过竖直碰撞边，也不能停在平台端点起跳。
这里用与 WebUI 相同的导航参数，对右侧地面目标做规划 + 闭环模拟，验证：
  - 路径不含竖直 walk 边；
  - 跳/落点都在平台内缩安全区；
  - SimWorld 闭环能走到目标并真的发出 jump 按键。

不发真键、不连 CH9329、不依赖游戏窗口。
"""
import unittest

from nav import AutoRunner, SimWorld
from nav.mapdata import MapData
from nav.navgraph import NavGraph

MAP_ID = "000000000"
START = (340.5, 485.0)
GOAL = (919.0, 365.0)
ANCHOR_DY = 50.6
CFG = dict(jump_up=78.0, jump_up_dx=58.0, jump_dx=105.0,
           jump_min_up=30.0, land_inset=20.0, step_len=40.0,
           jump_safety=12.0, takeoff_inset=12.0, jump_shape=True)


class Map000000000NavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = MapData(MAP_ID)
        if getattr(cls.md, "body_half_w", 0.0) <= 0:
            cls.md.body_half_w = 22.0
        cls.graph = NavGraph(cls.md, **CFG)

    def test_right_ground_path_has_safe_jumps_and_no_vertical_walk(self):
        ids, acts, cost = self.graph.path(START, GOAL)
        self.assertIsNotNone(ids, "无法从起点规划到右侧地面目标")
        self.assertLess(cost, float("inf"))
        steps = self.graph.steps(ids, acts)
        vertical_walk = [s for s in steps
                         if s["action"] == "walk"
                         and abs(s["dx"]) < 1.0 and abs(s["dy"]) > 10.0]
        self.assertEqual(vertical_walk, [], "不应该把竖直碰撞边当 walk 坡面")
        jumps = [s for s in steps if s["action"] == "jump"]
        self.assertGreaterEqual(len(jumps), 2, "平台爬升应生成跳跃步骤")
        for s in jumps:
            self.assertTrue(s["feasible"], s)
            self.assertTrue(s["land_safe"], s)
            self.assertGreaterEqual(s["land_inset"], 0.0, s)
        self.assertTrue(self.graph.path_ok(ids, acts))

    def test_closed_loop_reaches_right_ground_and_presses_jump(self):
        world = SimWorld(self.md, start=START, anchor_dy=ANCHOR_DY)
        runner = AutoRunner(self.graph, observe=lambda: world.player_world(),
                            send=world, goal=GOAL, fg=lambda: True,
                            focus=lambda: True, tick=0.033, max_seconds=0,
                            anchor_dy=ANCHOR_DY)

        def clock():
            world.advance(0.033)
            return world.player_world(), None

        try:
            res = runner.run(clock=clock, max_frames=1500)
        finally:
            runner.pilot.release_all()
        self.assertEqual(res["state"], "reached", res)
        jump_presses = [ev for ev in world.events
                        if ev[1] == "jump" and ev[2]]
        self.assertGreaterEqual(len(jump_presses), 2,
                                "闭环必须实际发出跳跃按键")
        self.assertLessEqual(abs(world.feet()[0] - GOAL[0]), 260.0)
        self.assertLessEqual(world.feet()[1], GOAL[1] + 55.0)

    def test_ladder_goal_path_clears_walls_and_uses_safe_jumps(self):
        target = (1055.0, 125.0)
        ids, acts, cost = self.graph.path(START, target)
        self.assertIsNotNone(ids, "无法规划到右侧梯子顶端")
        self.assertLess(cost, float("inf"))
        steps = self.graph.steps(ids, acts)
        vertical_walk = [s for s in steps
                         if s["action"] == "walk"
                         and abs(s["dx"]) < 1.0 and abs(s["dy"]) > 10.0]
        self.assertEqual(vertical_walk, [])
        climbs = [s for s in steps if s["action"] == "climb"]
        self.assertEqual(len(climbs), 1, "应通过右侧梯子爬上顶层")
        self.assertAlmostEqual(climbs[0]["from"][0], 975.0, places=1)
        climb_jumps = [s for s in steps
                       if s["action"] == "jump" and s["dy"] <= -50.0]
        self.assertEqual(len(climb_jumps), 2, "两级 60px 台阶各需要一次安全跳")
        for s in climb_jumps:
            self.assertTrue(s["feasible"], s)
            self.assertTrue(s["land_safe"], s)
            self.assertGreaterEqual(s["land_inset"], 0.0, s)
        # 第二级跳从墙前安全站位起跳，防止提前跳撞墙
        self.assertTrue(climb_jumps[1].get("takeoff_wall"), climb_jumps[1])
        self.assertTrue(self.graph.path_ok(ids, acts))

    def test_background_wall_on_other_layer_does_not_force_flat_jump(self):
        """上层(0)的竖直墙不应挡住中层(2)平台的水平行走。"""
        ids, acts, _cost = self.graph.path((826.0, 362.0), (70.0, 485.0))
        self.assertIsNotNone(ids)
        steps = self.graph.steps(ids, acts, start_xy=(826.0, 362.0))
        flat_jumps = [
            s for s in steps
            if s["action"] == "jump" and abs(float(s["dy"])) < 5.0
            and abs(float(s["from"][0]) - 765.0) < 5.0
            and abs(float(s["to"][0]) - 694.2) < 5.0
        ]
        self.assertEqual(flat_jumps, [], "不应为了跨过另一层的竖墙而平跳")
        crossings = [
            s for s in steps
            if s["action"] == "walk" and abs(float(s["dy"])) < 1.0
            and min(float(s["from"][0]), float(s["to"][0])) <= 720.0
            <= max(float(s["from"][0]), float(s["to"][0]))
        ]
        self.assertTrue(crossings, "中层平台应连续走过 x=726 的背景墙线")

    def test_segmented_platform_seams_are_not_fake_drop_endpoints(self):
        seam = self.graph.nearest(765.0, 365.0)
        self.assertNotIn(
            seam, self.graph._endpoint_nodes,
            "x=765 是 WZ 平台接缝，不能生成走到这里就掉落的 drop")

    def test_bottom_left_can_reach_top_right_and_reach_uses_clicked_goal(self):
        graph = NavGraph(
            self.md, jump_up=90.0, jump_up_dx=75.0, jump_dx=105.0,
            jump_min_up=30.0, land_inset=24.0, step_len=40.0,
            climb_cost=1.9, rope_anchor=True, rope_jump_dx=100.0,
            drop_dx=90.0, drop_through=True, jump_safety=0.0,
            takeoff_inset=0.0, jump_shape=True)
        start, goal = (57.0, 602.3), (1094.0, 125.0)
        ids, acts, cost = graph.path(start, goal)
        self.assertIsNotNone(ids, "左下角应能通过分段台阶和右侧梯子到达右上平台")
        self.assertLess(cost, float("inf"))
        steps = graph.steps(ids, acts, start_xy=start)
        climbs = [s for s in steps if s["action"] == "climb"]
        self.assertTrue(climbs)
        self.assertTrue(any(s.get("to_climb") for s in steps))
        diag = graph.reach(start, goal)
        self.assertTrue(diag["goal_reachable"])
        self.assertAlmostEqual(diag["goal_y"], 125.0, delta=2.0,
                               msg="诊断必须使用实际点击目标，不能拿默认顶端代替")

    def test_down_through_drop_is_marked_through_on_continuous_platform(self):
        graph = NavGraph(
            self.md, jump_up=90.0, jump_up_dx=75.0, jump_dx=105.0,
            jump_min_up=30.0, land_inset=24.0, step_len=40.0,
            climb_cost=1.9, rope_anchor=True, rope_jump_dx=100.0,
            drop_dx=90.0, drop_through=True, jump_safety=0.0,
            takeoff_inset=0.0, jump_shape=True)
        ids, acts, _cost = graph.path((121.0, 482.0), (1091.0, 485.0))
        self.assertIsNotNone(ids)
        steps = graph.steps(ids, acts, start_xy=(121.0, 482.0))
        drops = [s for s in steps if s["action"] == "drop"]
        self.assertTrue(any(s.get("through") for s in drops))
        bad = [s for s in drops
               if not s.get("through") and abs(s["from"][0] - 765.0) < 2.0]
        self.assertEqual(bad, [], "不能把平台接缝当成普通平台边缘下跳")

    def test_partial_path_returns_reachable_prefix_and_blocked_segment(self):
        graph = NavGraph.__new__(NavGraph)
        graph.nodes = [(0.0, 0.0, 1), (10.0, 0.0, 1),
                       (100.0, 100.0, 2)]
        graph.edges = [{1: (1.0, "walk")},
                       {0: (1.0, "walk")}, {}]
        graph.nearest = lambda wx, wy: min(
            range(len(graph.nodes)),
            key=lambda i: ((graph.nodes[i][0] - wx) ** 2
                           + (graph.nodes[i][1] - wy) ** 2))
        graph.on_rope = lambda _x, _y: None

        ids, acts, cost, blocked = graph.partial_path(
            (0.0, 0.0), (100.0, 100.0))

        self.assertEqual(ids, [0, 1])
        self.assertEqual(acts, ["walk"])
        self.assertAlmostEqual(cost, 1.0)
        self.assertEqual(blocked, {
            "from": [10.0, 0.0], "to": [100.0, 100.0],
        })


if __name__ == "__main__":
    unittest.main()
