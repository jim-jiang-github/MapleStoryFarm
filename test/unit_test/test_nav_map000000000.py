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


if __name__ == "__main__":
    unittest.main()
